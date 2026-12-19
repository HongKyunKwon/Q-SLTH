"""Iterative global mask search, QNG score updates and validation selection."""

import argparse
import csv
import math
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader

from .data import DATASET_CHOICES, build_amplitude_dataloaders, normalize_dataset_name
from .qng import estimate_diagonal_qng_metric
from .dense import (
    compute_model_loss,
    resolve_optional_seed,
    cuda_index,
    maybe_synchronize,
    move_batch,
    parse_dtype,
    resolve_diff_method,
    resolve_torch_device,
    set_seed,
)
from .edge_popup import (
    FIXED_INIT_METHODS,
    SCORE_INIT_METHODS,
    EdgePopupDenseAmplitude10QNN,
    describe_fixed_init,
    estimate_effective_forward_flops_per_sample,
    parse_entropy_wires,
)
from .stats import (
    clone_state_dict_to_cpu,
    build_slth_parameter_report,
    resolve_stats_path,
    save_report_json,
    slth_entry,
)


class IterativeEdgePopupDenseAmplitude10QNN(EdgePopupDenseAmplitude10QNN):
    """Edge-popup model with iterative mask selection.

    ``selection_mode="monotone"`` uses

        active_mask OR top-k inactive scores.

    The active part is a fixed binary mask. The inactive top-k part uses a
    straight-through estimator so all inactive score coordinates receive a
    score gradient. After score training, the current top inactive candidates
    are committed into active_mask.

    ``selection_mode="retopk"`` instead uses a global top-k straight-through
    mask over every score coordinate. Previously active edges can drop if their
    score falls below the current budget.
    """

    def __init__(self, *args, selection_mode: str = "monotone", **kwargs):
        kwargs["sparsity_scope"] = "global"
        super().__init__(*args, **kwargs)
        if selection_mode not in {"monotone", "retopk"}:
            raise ValueError("selection_mode must be one of {'monotone', 'retopk'}.")
        self.selection_mode = selection_mode
        self.register_buffer("active_mask", torch.zeros_like(self.fixed_weights, dtype=torch.bool))
        self.candidate_keep = 0

    def set_candidate_keep(self, keep: int) -> None:
        total = self.fixed_weights.numel()
        self.candidate_keep = max(0, min(total, int(keep)))

    @torch.no_grad()
    def set_active_from_top_scores(self, keep: int) -> None:
        keep = max(0, min(self.fixed_weights.numel(), int(keep)))
        self.active_mask.zero_()
        if keep <= 0:
            self.set_candidate_keep(0)
            return
        selected = torch.topk(self.score_weights.detach().flatten(), k=keep, sorted=False).indices
        self.active_mask.flatten()[selected] = True
        self.set_candidate_keep(keep)

    def _inactive_topk_mask(self, keep: int, hard: bool) -> torch.Tensor:
        active_bool = self.active_mask.to(device=self.score_weights.device, dtype=torch.bool)
        active_count = int(active_bool.sum().item())
        inactive_count = active_bool.numel() - active_count
        extra_keep = max(0, min(int(keep) - active_count, inactive_count))
        active_float = active_bool.to(dtype=self.score_weights.dtype)
        if extra_keep <= 0:
            return active_float

        flat_scores = self.score_weights.flatten()
        flat_active = active_bool.flatten()
        candidate_scores = flat_scores.clone()
        candidate_scores[flat_active] = -float("inf")
        selected = torch.topk(candidate_scores, k=extra_keep, sorted=False).indices

        hard_candidate = torch.zeros_like(flat_scores)
        hard_candidate[selected] = 1.0
        hard_candidate = hard_candidate.view_as(self.score_weights)
        if hard:
            return (active_bool | hard_candidate.to(torch.bool)).to(dtype=self.score_weights.dtype)

        inactive_float = (~active_bool).to(dtype=self.score_weights.dtype)
        # Forward value is the hard inactive candidate mask; backward is identity
        # on inactive scores. Active gates are fixed and do not consume score grad.
        candidate_ste = (
            hard_candidate.detach()
            - (self.score_weights * inactive_float).detach()
            + self.score_weights * inactive_float
        )
        return active_float + candidate_ste

    def _global_topk_mask(self, keep: int, hard: bool) -> torch.Tensor:
        keep = max(0, min(self.score_weights.numel(), int(keep)))
        if keep <= 0:
            return torch.zeros_like(self.score_weights, dtype=self.score_weights.dtype)

        flat_scores = self.score_weights.flatten()
        selected = torch.topk(flat_scores, k=keep, sorted=False).indices
        hard_mask = torch.zeros_like(flat_scores)
        hard_mask[selected] = 1.0
        hard_mask = hard_mask.view_as(self.score_weights)
        if hard:
            return hard_mask

        # Forward is hard top-k; backward is identity on all score entries.
        return hard_mask.detach() - self.score_weights.detach() + self.score_weights

    def masks(self) -> torch.Tensor:
        if self.selection_mode == "retopk":
            return self._global_topk_mask(self.candidate_keep, hard=False)
        return self._inactive_topk_mask(self.candidate_keep, hard=False)

    @torch.no_grad()
    def hard_masks(self) -> List[torch.Tensor]:
        if self.selection_mode == "retopk":
            return [self._global_topk_mask(self.candidate_keep, hard=True).to(torch.bool)]
        return [self._inactive_topk_mask(self.candidate_keep, hard=True).to(torch.bool)]

    @torch.no_grad()
    def hard_mask_stats(self) -> Tuple[int, int, float]:
        mask = self.hard_masks()[0]
        kept = int(mask.sum().item())
        total = mask.numel()
        return kept, total, 1.0 - kept / max(1, total)

    @torch.no_grad()
    def commit_top_inactive(
        self,
        keep: int,
        selection_scores: torch.Tensor,
        selection_order: torch.Tensor,
        selection_count: int,
    ) -> Tuple[torch.Tensor, int]:
        active = self.active_mask.flatten()
        active_count = int(active.sum().item())
        keep = max(active_count, min(active.numel(), int(keep)))
        add_count = keep - active_count
        if add_count <= 0:
            self.set_candidate_keep(active_count)
            return active.new_empty(0, dtype=torch.long), selection_count

        flat_scores = self.score_weights.detach().flatten()
        candidate_scores = flat_scores.clone()
        candidate_scores[active] = -float("inf")
        selected = torch.topk(candidate_scores, k=add_count, sorted=False).indices
        active[selected] = True
        flat_selection_scores = selection_scores.flatten()
        flat_selection_order = selection_order.flatten()
        flat_selection_scores[selected] = flat_scores[selected].to(dtype=flat_selection_scores.dtype)
        flat_selection_order[selected] = torch.arange(
            selection_count,
            selection_count + add_count,
            device=selection_order.device,
            dtype=selection_order.dtype,
        )
        selection_count += add_count
        self.set_candidate_keep(keep)
        return selected.detach().clone(), selection_count

    @torch.no_grad()
    def commit_global_topk(
        self,
        keep: int,
        selection_scores: torch.Tensor,
        selection_order: torch.Tensor,
        selection_count: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, int]:
        keep = max(0, min(self.active_mask.numel(), int(keep)))
        previous = self.active_mask.flatten().clone()
        self.active_mask.zero_()
        if keep <= 0:
            self.set_candidate_keep(0)
            return previous.new_empty(0, dtype=torch.long), previous.nonzero(as_tuple=False).flatten(), selection_count

        flat_scores = self.score_weights.detach().flatten()
        selected = torch.topk(flat_scores, k=keep, sorted=False).indices
        active = self.active_mask.flatten()
        active[selected] = True
        current = active.clone()
        added = (~previous & current).nonzero(as_tuple=False).flatten()
        dropped = (previous & ~current).nonzero(as_tuple=False).flatten()

        flat_selection_scores = selection_scores.flatten()
        flat_selection_order = selection_order.flatten()
        flat_selection_scores[selected] = flat_scores[selected].to(dtype=flat_selection_scores.dtype)
        if added.numel() > 0:
            flat_selection_order[added] = torch.arange(
                selection_count,
                selection_count + added.numel(),
                device=selection_order.device,
                dtype=selection_order.dtype,
            )
            selection_count += int(added.numel())
        self.set_candidate_keep(keep)
        return added.detach().clone(), dropped.detach().clone(), selection_count


def limited_sample_count(loader: DataLoader, max_batches: int) -> int:
    if max_batches <= 0:
        return len(loader.dataset)
    total = 0
    for batch_idx, (_x, y) in enumerate(loader, start=1):
        total += int(y.size(0))
        if batch_idx >= max_batches:
            break
    return total


def cycle_next(iterator: Iterable, loader: DataLoader):
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        return next(iterator), iterator


def algorithm_name(args: argparse.Namespace) -> str:
    if args.score_update_geometry == "qng_diag" and args.optimizer == "qng":
        return "iterative_edge_popup_qng_diag_pure"
    if args.score_update_geometry == "qng_diag":
        return "iterative_edge_popup_qng_diag"
    return "iterative_edge_popup"


def build_optimizer(
    args: argparse.Namespace,
    model: IterativeEdgePopupDenseAmplitude10QNN,
) -> Optional[torch.optim.Optimizer]:
    if args.optimizer == "qng":
        return None
    params = model.optim_tensors()
    if args.optimizer == "adamw":
        return torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    return torch.optim.Adam(params, lr=args.lr, weight_decay=args.weight_decay)


@torch.no_grad()
def precondition_score_gradient_with_qng(
    model: IterativeEdgePopupDenseAmplitude10QNN,
    x: torch.Tensor,
    args: argparse.Namespace,
) -> Dict[str, float]:
    grad = model.score_weights.grad
    if grad is None:
        return {
            "qng_metric_mean": float("nan"),
            "qng_metric_min": float("nan"),
            "qng_metric_max": float("nan"),
        }

    metric = estimate_diagonal_qng_metric(
        model=model,
        x=x,
        max_samples=args.qng_metric_samples,
    ).to(device=grad.device, dtype=grad.dtype)
    original_norm = torch.linalg.vector_norm(grad.detach()).clamp_min(torch.finfo(grad.dtype).eps)

    if args.qng_score_geometry == "score_pullback":
        fixed_scale = model.fixed_weights.detach().to(device=grad.device, dtype=grad.dtype).square()
        denominator = metric * fixed_scale + args.qng_damping
    else:
        denominator = metric + args.qng_damping

    preconditioned = grad / denominator
    if args.qng_preserve_grad_norm:
        new_norm = torch.linalg.vector_norm(preconditioned.detach()).clamp_min(torch.finfo(grad.dtype).eps)
        preconditioned = preconditioned * (original_norm / new_norm)
    grad.copy_(preconditioned)
    return {
        "qng_metric_mean": float(metric.mean().detach().cpu()),
        "qng_metric_min": float(metric.min().detach().cpu()),
        "qng_metric_max": float(metric.max().detach().cpu()),
    }


def zero_score_gradients(
    model: IterativeEdgePopupDenseAmplitude10QNN,
    optimizer: Optional[torch.optim.Optimizer],
) -> None:
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
        return
    for param in model.optim_tensors():
        param.grad = None


@torch.no_grad()
def manual_score_gradient_step(
    model: IterativeEdgePopupDenseAmplitude10QNN,
    lr: float,
) -> None:
    for param in model.score_tensors():
        if param.grad is not None:
            param.add_(param.grad, alpha=-lr)


def train_score_batches(
    model: IterativeEdgePopupDenseAmplitude10QNN,
    loader: DataLoader,
    iterator: Iterable,
    optimizer: Optional[torch.optim.Optimizer],
    args: argparse.Namespace,
    score_batches: int,
    label_smoothing: float,
    reject_lambda: float,
    grad_clip: float,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[Iterable, float, float, int]:
    model.train()
    total = 0
    correct = torch.zeros((), device=device, dtype=torch.long)
    loss_sum = torch.zeros((), device=device, dtype=torch.float64)

    for _ in range(max(1, score_batches)):
        (x, y), iterator = cycle_next(iterator, loader)
        x, y = move_batch(x, y, device=device, dtype=dtype)
        zero_score_gradients(model, optimizer)
        outputs, label_probs = model(x)
        loss, _task_loss, _reject_prob = compute_model_loss(
            model=model,
            outputs=outputs,
            label_probs=label_probs,
            targets=y,
            label_smoothing=label_smoothing,
            reject_lambda=reject_lambda,
        )
        loss.backward()
        if args.score_update_geometry == "qng_diag":
            precondition_score_gradient_with_qng(model, x, args)
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.optim_tensors(), grad_clip)
        if args.optimizer == "qng":
            manual_score_gradient_step(model, args.lr)
        elif optimizer is not None:
            optimizer.step()

        batch_size = y.size(0)
        total += batch_size
        correct += (outputs.argmax(dim=1) == y).sum()
        loss_sum += loss.detach().to(torch.float64) * batch_size

    return iterator, float((loss_sum / total).cpu()), float((correct / total).cpu()), total


@torch.no_grad()
def evaluate_limited(
    model: IterativeEdgePopupDenseAmplitude10QNN,
    loader: DataLoader,
    label_smoothing: float,
    reject_lambda: float,
    device: torch.device,
    dtype: torch.dtype,
    max_batches: int,
) -> Tuple[float, float, float, float]:
    model.eval()
    total = 0
    correct = torch.zeros((), device=device, dtype=torch.long)
    loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    task_loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    reject_sum = torch.zeros((), device=device, dtype=torch.float64)

    for batch_idx, (x, y) in enumerate(loader, start=1):
        x, y = move_batch(x, y, device=device, dtype=dtype)
        outputs, label_probs = model(x)
        loss, task_loss, reject_prob = compute_model_loss(
            model=model,
            outputs=outputs,
            label_probs=label_probs,
            targets=y,
            label_smoothing=label_smoothing,
            reject_lambda=reject_lambda,
        )
        batch_size = y.size(0)
        total += batch_size
        correct += (outputs.argmax(dim=1) == y).sum()
        loss_sum += loss.detach().to(torch.float64) * batch_size
        task_loss_sum += task_loss.to(torch.float64) * batch_size
        reject_sum += reject_prob.to(torch.float64) * batch_size
        if max_batches > 0 and batch_idx >= max_batches:
            break

    return (
        float((loss_sum / total).cpu()),
        float((correct / total).cpu()),
        float((task_loss_sum / total).cpu()),
        float((reject_sum / total).cpu()),
    )


def metric_score(metric: str, val_loss: float, val_acc: float, test_loss: float, test_acc: float) -> Tuple[float, bool]:
    if metric == "val_acc":
        return val_acc, True
    if metric == "test_acc":
        return test_acc, True
    if metric == "test_loss":
        return test_loss, False
    return val_loss, False


def improves(candidate: float, best: float, higher_is_better: bool, min_delta: float) -> bool:
    if math.isnan(best):
        return True
    if higher_is_better:
        return candidate > best + min_delta
    return candidate < best - min_delta


def append_csv_row(path: Path, row: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def save_search_checkpoint(
    path_text: str,
    checkpoint_kind: str,
    model: IterativeEdgePopupDenseAmplitude10QNN,
    args: argparse.Namespace,
    iteration: int,
    kept: int,
    total: int,
    val_loss: float,
    val_acc: float,
    val_task: float,
    val_reject: float,
    test_loss: float,
    test_acc: float,
    test_task: float,
    test_reject: float,
    auto_score: float,
    best_auto_score: float,
    best_iteration: int,
    best_kept: int,
    selection_scores: torch.Tensor,
    selection_order: torch.Tensor,
    cumulative_search_gradient_flops: float,
    cumulative_eval_inference_flops: float,
) -> None:
    if not path_text:
        return
    output_path = Path(path_text)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    effective_forward_flops = estimate_effective_forward_flops_per_sample(
        n_qubits=args.n_qubits,
        n_layers=args.n_layers,
        active_rotations=kept,
        readout_mode=args.readout_mode,
        readout_dim=model.readout_dim,
        n_classes=model.n_classes,
    )
    torch.save(
        {
            "model_state_dict": clone_state_dict_to_cpu(model),
            "args": vars(args),
            "dataset": args.dataset,
            "checkpoint_kind": checkpoint_kind,
            "algorithm": algorithm_name(args),
            "selection_mode": args.selection_mode,
            "search_direction": args.search_direction,
            "iteration": iteration,
            "kept": kept,
            "total": total,
            "keep_ratio": kept / max(1, total),
            "sparsity": 1.0 - kept / max(1, total),
            "effective_forward_flops_per_sample": effective_forward_flops,
            "effective_forward_flops_per_batch": effective_forward_flops * args.batch_size,
            "cumulative_search_gradient_flops": cumulative_search_gradient_flops,
            "cumulative_eval_inference_flops": cumulative_eval_inference_flops,
            "total_accounting_flops": cumulative_search_gradient_flops + cumulative_eval_inference_flops,
            "gradient_flops_multiplier": args.gradient_flops_multiplier,
            "score_batches": args.score_batches,
            "score_samples_per_iter": args.score_samples_per_iter,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_task": val_task,
            "val_reject": val_reject,
            "test_loss": test_loss,
            "test_acc": test_acc,
            "test_task": test_task,
            "test_reject": test_reject,
            "auto_score": auto_score,
            "best_auto_score": best_auto_score,
            "best_iteration": best_iteration,
            "best_kept": best_kept,
            "best_val_acc": val_acc if checkpoint_kind == "best" else float("nan"),
            "test_snapshot_acc": test_acc,
            "hard_mask": model.active_mask.detach().cpu().flatten(),
            "selection_scores": selection_scores.detach().cpu(),
            "selection_order": selection_order.detach().cpu(),
        },
        output_path,
    )
    print(
        f"[Checkpoint:{checkpoint_kind}] iter={iteration}, kept={kept}/{total}, path={output_path}",
        flush=True,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Iterative edge-popup / SLTH mask search for dense no-reupload QNNs "
            "with optional diagonal quantum natural-gradient score updates."
        )
    )
    parser.add_argument("--dataset", type=str, default="MNIST", choices=DATASET_CHOICES)
    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument("--train_per_class", type=int, default=500)
    parser.add_argument("--test_per_class", type=int, default=100)
    parser.add_argument("--val_ratio", type=float, default=0.1666666667)
    parser.add_argument("--feature_cache_dir", type=str, default="./feature_cache")
    parser.add_argument("--amplitude_transform", type=str, default="sqrt", choices=["sqrt", "raw"])

    parser.add_argument("--n_qubits", type=int, default=10)
    parser.add_argument("--n_label_qubits", type=int, default=4)
    parser.add_argument("--n_layers", type=int, default=128)
    parser.add_argument("--entangler", type=str, default="CNOT", choices=["CNOT", "CZ"])
    parser.add_argument("--init_method", type=str, default="uniform", choices=FIXED_INIT_METHODS)
    parser.add_argument("--init_range", type=float, default=0.175)
    parser.add_argument("--init_std", type=float, default=0.1)
    parser.add_argument("--init_clip", type=float, default=0.0)
    parser.add_argument("--simulator", type=str, default="auto", choices=["auto", "default.qubit", "lightning.qubit", "lightning.gpu"])
    parser.add_argument("--diff_method", type=str, default="auto", choices=["auto", "best", "backprop", "adjoint", "parameter-shift", "finite-diff"])
    parser.add_argument("--readout_mode", type=str, default="qubit_marginal", choices=["direct_probs", "linear", "qubit_marginal"])

    parser.add_argument("--target_sparsity", type=float, default=0.5)
    parser.add_argument("--start_sparsity", type=float, default=1.0, help="Initial sparsity. 1.0 starts from an empty active mask.")
    parser.add_argument(
        "--search_direction",
        type=str,
        default="forward",
        choices=["forward", "backward"],
        help=(
            "forward grows from --start_sparsity toward --target_sparsity; "
            "backward starts from the full supernet and iteratively prunes down "
            "to --target_sparsity."
        ),
    )
    parser.add_argument(
        "--selection_mode",
        type=str,
        default="monotone",
        choices=["monotone", "retopk"],
        help=(
            "monotone keeps previously activated edges fixed and only adds "
            "inactive top-score edges; retopk recomputes the full top-k mask "
            "each iteration so active edges can be replaced."
        ),
    )
    parser.add_argument("--add_per_iter", type=int, default=0, help="Number of inactive gates committed per iteration. 0 derives from --max_iters.")
    parser.add_argument("--max_iters", type=int, default=10)
    parser.add_argument("--score_batches", type=int, default=1)
    parser.add_argument("--score_init_range", type=float, default=1e-3)
    parser.add_argument("--score_init_method", type=str, default="kaiming", choices=SCORE_INIT_METHODS)
    parser.add_argument("--reset_optimizer_each_iter", action="store_true")
    parser.add_argument(
        "--post_target_iters",
        type=int,
        default=0,
        help=(
            "After the target sparsity is reached, keep the target budget fixed "
            "and continue score updates for this many iterations. This mimics "
            "Edge-popup training at the discovered sparsity."
        ),
    )
    parser.add_argument(
        "--post_target_score_batches",
        type=int,
        default=0,
        help="Score-update batches per post-target iteration. 0 reuses --score_batches.",
    )
    parser.add_argument(
        "--post_target_selection_mode",
        type=str,
        default="retopk",
        choices=["retopk", "monotone"],
        help=(
            "Mask rule used during post-target score updates. retopk is the "
            "Edge-popup-like choice because the fixed-size mask can be reshuffled."
        ),
    )

    parser.add_argument("--lr", type=float, default=0.0015)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--label_smoothing", type=float, default=0.0)
    parser.add_argument("--reject_lambda", type=float, default=0.0)
    parser.add_argument(
        "--optimizer",
        type=str,
        default="adamw",
        choices=["adam", "adamw", "qng"],
        help=(
            "adam/adamw use the selected optimizer after any score-gradient "
            "preconditioning. qng applies a pure manual step score -= lr * "
            "preconditioned_grad and requires --score_update_geometry qng_diag."
        ),
    )
    parser.add_argument(
        "--score_update_geometry",
        type=str,
        default="qng_diag",
        choices=["qng_diag", "euclidean"],
        help=(
            "qng_diag preconditions the score gradient by a diagonal quantum "
            "natural-gradient metric in the effective rotation-angle space. "
            "euclidean recovers the original update."
        ),
    )
    parser.add_argument(
        "--qng_score_geometry",
        type=str,
        default="score_pullback",
        choices=["score_pullback", "angle"],
        help=(
            "score_pullback uses the pullback metric J^T F J for scores "
            "(J=d angle/d score ~= fixed weight under STE); angle divides only "
            "by the angle-space metric and is less aggressive."
        ),
    )
    parser.add_argument(
        "--qng_metric_samples",
        type=int,
        default=16,
        help="Number of samples from each score batch used to estimate the diagonal QNG metric. 0 uses the full batch.",
    )
    parser.add_argument(
        "--qng_damping",
        type=float,
        default=1e-3,
        help="Tikhonov damping added to the diagonal QNG denominator.",
    )
    parser.add_argument(
        "--qng_preserve_grad_norm",
        action="store_true",
        help="Rescale the preconditioned score gradient back to the original score-gradient norm before clipping.",
    )

    parser.add_argument("--eval_every", type=int, default=1)
    parser.add_argument("--eval_train_batches", type=int, default=1)
    parser.add_argument("--eval_val_batches", type=int, default=0)
    parser.add_argument("--eval_test_batches", type=int, default=0)
    parser.add_argument("--auto_metric", type=str, default="val_loss", choices=["val_loss", "val_acc", "test_loss", "test_acc"])
    parser.add_argument("--auto_min_delta", type=float, default=0.0)
    parser.add_argument(
        "--auto_best_min_keep",
        type=int,
        default=0,
        help="Minimum active gates required before a checkpoint can become best. 0 disables this filter.",
    )

    parser.add_argument("--gradient_flops_multiplier", type=float, default=3.0)
    parser.add_argument("--dtype", type=str, default="float32", choices=["float32", "float64"])
    parser.add_argument("--torch_device", type=str, default="auto")
    parser.add_argument("--matmul_precision", type=str, default="high", choices=["highest", "high", "medium"])
    parser.add_argument("--preload_device", dest="preload_device", action="store_true", default=True)
    parser.add_argument("--no_preload_device", dest="preload_device", action="store_false")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--prefetch_factor", type=int, default=2)
    parser.add_argument("--torch_threads", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data_seed", type=int, default=-1)
    parser.add_argument("--model_seed", type=int, default=-1)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--log_every", type=int, default=1)
    parser.add_argument("--entropy_wires", type=str, default="0,1")

    parser.add_argument("--save_best_path", type=str, default="checkpoints/search_best.pt")
    parser.add_argument("--save_latest_path", type=str, default="")
    parser.add_argument("--eval_history_csv", type=str, default="")
    parser.add_argument("--save_param_stats_path", type=str, default="auto")
    parser.add_argument("--param_hist_bins", type=int, default=60)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not 0.0 <= args.target_sparsity < 1.0:
        raise ValueError("--target_sparsity must be in [0, 1).")
    if not 0.0 <= args.start_sparsity <= 1.0:
        raise ValueError("--start_sparsity must be in [0, 1].")
    if args.score_batches < 1:
        raise ValueError("--score_batches must be >= 1.")
    if args.max_iters < 1:
        raise ValueError("--max_iters must be >= 1.")
    if args.post_target_iters < 0:
        raise ValueError("--post_target_iters must be non-negative.")
    if args.post_target_score_batches < 0:
        raise ValueError("--post_target_score_batches must be non-negative.")
    if args.eval_every < 1:
        raise ValueError("--eval_every must be >= 1.")
    if args.auto_best_min_keep < 0:
        raise ValueError("--auto_best_min_keep must be non-negative.")
    if args.add_per_iter < 0:
        raise ValueError("--add_per_iter must be non-negative.")
    if args.qng_metric_samples < 0:
        raise ValueError("--qng_metric_samples must be non-negative.")
    if args.qng_damping <= 0.0:
        raise ValueError("--qng_damping must be positive.")
    if args.optimizer == "qng" and args.score_update_geometry != "qng_diag":
        raise ValueError("--optimizer qng requires --score_update_geometry qng_diag.")
    if args.optimizer == "qng" and args.weight_decay != 0.0:
        raise ValueError("--optimizer qng is a pure manual QNG step and does not support --weight_decay.")
    if args.search_direction == "backward" and args.selection_mode != "retopk":
        print(
            "--search_direction backward uses full-supernet retopk pruning; "
            "switching --selection_mode to retopk.",
            flush=True,
        )
        args.selection_mode = "retopk"

    args.dataset = normalize_dataset_name(args.dataset)
    args.data_seed_effective = resolve_optional_seed(args.seed, args.data_seed)
    args.model_seed_effective = resolve_optional_seed(args.seed, args.model_seed)
    args.sparsity_scope = "global"
    args.keep_per_layer = 0
    args.effective_target_sparsity = args.target_sparsity
    args.entropy_wires_list = parse_entropy_wires(args.entropy_wires, args.n_qubits)

    dtype = parse_dtype(args.dtype)
    torch_device = resolve_torch_device(args.torch_device)
    if torch_device.type == "cuda":
        torch.cuda.set_device(cuda_index(torch_device))
    if args.torch_threads > 0:
        torch.set_num_threads(args.torch_threads)
    torch.set_default_dtype(dtype)
    torch.set_float32_matmul_precision(args.matmul_precision)
    set_seed(args.data_seed_effective, deterministic=args.deterministic)

    train_per_class = None if args.train_per_class <= 0 else args.train_per_class
    test_per_class = None if args.test_per_class <= 0 else args.test_per_class
    print(
        f"Preparing {args.dataset} amplitude data: train_per_class={train_per_class}, "
        f"test_per_class={test_per_class}, val_ratio={args.val_ratio}, "
        f"transform={args.amplitude_transform}",
        flush=True,
    )
    loader_kwargs = {
        "data_root": args.data_root,
        "train_per_class": train_per_class,
        "test_per_class": test_per_class,
        "val_ratio": args.val_ratio,
        "batch_size": args.batch_size,
        "seed": args.data_seed_effective,
        "n_qubits": args.n_qubits,
        "amplitude_transform": args.amplitude_transform,
        "dtype": dtype,
        "device": torch_device,
        "preload_to_device": args.preload_device,
        "num_workers": args.num_workers,
        "prefetch_factor": args.prefetch_factor,
        "feature_cache_dir": args.feature_cache_dir,
    }
    train_loader, val_loader, test_loader = build_amplitude_dataloaders(
        dataset=args.dataset, **loader_kwargs
    )

    set_seed(args.model_seed_effective, deterministic=args.deterministic)
    model = IterativeEdgePopupDenseAmplitude10QNN(
        n_qubits=args.n_qubits,
        n_label_qubits=args.n_label_qubits,
        n_layers=args.n_layers,
        n_classes=10,
        entangler=args.entangler,
        simulator=args.simulator,
        diff_method=args.diff_method,
        readout_mode=args.readout_mode,
        target_sparsity=args.target_sparsity,
        sparsity_scope="global",
        init_method=args.init_method,
        init_range=args.init_range,
        init_std=args.init_std,
        init_clip=args.init_clip,
        score_init_range=args.score_init_range,
        score_init_method=args.score_init_method,
        selection_mode=args.selection_mode,
        entropy_wires=args.entropy_wires_list,
        dtype=dtype,
    ).to(torch_device)
    model.diff_method = resolve_diff_method(model.simulator, args.diff_method)
    if args.optimizer == "qng" and model.classifier_tensors():
        raise ValueError(
            "--optimizer qng currently supports score-only models. "
            "Use readout_mode direct_probs/qubit_marginal, or use adam/adamw for linear readout."
        )

    fixed_params = model.fixed_total_param_count()
    target_keep = max(1, min(fixed_params, int(round(fixed_params * (1.0 - args.target_sparsity)))))
    if args.search_direction == "backward":
        start_keep = fixed_params
        budget_delta = start_keep - target_keep
    else:
        start_keep = max(0, min(target_keep, int(round(fixed_params * (1.0 - args.start_sparsity)))))
        budget_delta = target_keep - start_keep
    add_per_iter = args.add_per_iter if args.add_per_iter > 0 else max(1, math.ceil(max(0, budget_delta) / args.max_iters))
    model.set_active_from_top_scores(start_keep)
    model.set_candidate_keep(start_keep)

    optimizer = build_optimizer(args, model)
    train_iterator = iter(train_loader)
    selection_scores = torch.zeros_like(model.score_weights.detach())
    selection_order = torch.full_like(model.score_weights.detach(), -1.0)
    with torch.no_grad():
        if start_keep > 0:
            active_indices = model.active_mask.flatten().nonzero(as_tuple=False).flatten()
            flat_scores = selection_scores.flatten()
            flat_order = selection_order.flatten()
            flat_model_scores = model.score_weights.detach().flatten()
            flat_scores[active_indices] = flat_model_scores[active_indices]
            flat_order[active_indices] = torch.arange(
                active_indices.numel(),
                device=selection_order.device,
                dtype=selection_order.dtype,
            )
    selection_count = start_keep

    dense_forward_flops = estimate_effective_forward_flops_per_sample(
        n_qubits=args.n_qubits,
        n_layers=args.n_layers,
        active_rotations=fixed_params,
        readout_mode=args.readout_mode,
        readout_dim=model.readout_dim,
        n_classes=model.n_classes,
    )
    args.score_samples_per_iter = limited_sample_count(train_loader, args.score_batches)
    score_gradient_flops_per_iter = (
        dense_forward_flops * args.score_samples_per_iter * args.gradient_flops_multiplier
    )
    cumulative_search_gradient_flops = 0.0
    cumulative_eval_inference_flops = 0.0

    init_description = describe_fixed_init(args.init_method, args.init_range, args.init_std, args.init_clip)
    print("Starting iterative edge-popup SLTH search...")
    print(
        f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)} | Test batches: {len(test_loader)}",
        flush=True,
    )
    print(
        f"Qubits: {args.n_qubits}, Label qubits: {args.n_label_qubits}, "
        f"layers={args.n_layers}, readout={args.readout_mode}",
        flush=True,
    )
    print(f"Torch device: {torch_device} | dtype={args.dtype} | preload_device={args.preload_device}")
    if torch_device.type == "cuda":
        print(f"CUDA: {torch.cuda.get_device_name(cuda_index(torch_device))}")
    print(f"PennyLane simulator: {model.simulator} | diff_method: {model.diff_method}")
    print(
        f"Fixed params={fixed_params}, start_keep={start_keep}, target_keep={target_keep}, "
        f"add_per_iter={add_per_iter}, score_batches={args.score_batches}, "
        f"search_direction={args.search_direction}, selection_mode={args.selection_mode}",
        flush=True,
    )
    print(
        "Search FLOPs accounting: "
        f"dense_forward={dense_forward_flops:.3e}/sample, "
        f"score_samples/iter={args.score_samples_per_iter}, "
        f"gradient_multiplier={args.gradient_flops_multiplier:g}, "
        f"score_gradient={score_gradient_flops_per_iter:.3e}/iter",
        flush=True,
    )
    print(f"Init: {init_description} | Score init: {args.score_init_method}({args.score_init_range})")
    print(
        "Score update geometry: "
        f"{args.score_update_geometry}, qng_score_geometry={args.qng_score_geometry}, "
        f"qng_metric_samples={args.qng_metric_samples}, qng_damping={args.qng_damping:g}, "
        f"qng_preserve_grad_norm={args.qng_preserve_grad_norm}",
        flush=True,
    )
    print(f"Optimizer/update rule: {args.optimizer} | lr={args.lr:g} | grad_clip={args.grad_clip:g}")
    if args.post_target_iters > 0:
        post_batches = args.post_target_score_batches if args.post_target_score_batches > 0 else args.score_batches
        print(
            "Post-target Edge-popup stage: "
            f"iters={args.post_target_iters}, score_batches={post_batches}, "
            f"selection_mode={args.post_target_selection_mode}, fixed_keep={target_keep}",
            flush=True,
        )

    if not args.eval_history_csv and args.save_best_path:
        save_path = Path(args.save_best_path)
        args.eval_history_csv = str(save_path.with_name(f"{save_path.stem}_eval_history.csv"))
    eval_history_path = Path(args.eval_history_csv) if args.eval_history_csv else None
    if eval_history_path:
        print(f"Eval history CSV: {eval_history_path}", flush=True)

    best_state = clone_state_dict_to_cpu(model)
    best_mask = model.active_mask.detach().clone()
    best_scores = selection_scores.detach().clone()
    best_order = selection_order.detach().clone()
    best_auto_score = float("nan")
    best_iteration = 0
    best_kept = start_keep
    best_metrics = {
        "val_loss": float("nan"),
        "val_acc": float("nan"),
        "val_task": float("nan"),
        "val_reject": float("nan"),
        "test_loss": float("nan"),
        "test_acc": float("nan"),
        "test_task": float("nan"),
        "test_reject": float("nan"),
        "train_loss": float("nan"),
        "train_acc": float("nan"),
    }
    last_metrics = {
        "val_loss": float("nan"),
        "val_acc": float("nan"),
        "val_task": float("nan"),
        "val_reject": float("nan"),
        "test_loss": float("nan"),
        "test_acc": float("nan"),
        "test_task": float("nan"),
        "test_reject": float("nan"),
        "train_loss": float("nan"),
        "train_acc": float("nan"),
    }

    iteration = 0

    def should_continue_search() -> bool:
        current_keep = int(model.active_mask.sum().item())
        if args.search_direction == "backward":
            return current_keep > target_keep and iteration < args.max_iters
        return current_keep < target_keep and iteration < args.max_iters

    while should_continue_search():
        iteration += 1
        if args.reset_optimizer_each_iter and iteration > 1:
            optimizer = build_optimizer(args, model)

        active_before = int(model.active_mask.sum().item())
        if args.search_direction == "backward":
            train_keep = active_before
            candidate_keep = max(target_keep, active_before - add_per_iter)
        else:
            candidate_keep = min(target_keep, active_before + add_per_iter)
            train_keep = candidate_keep
        model.set_candidate_keep(train_keep)
        maybe_synchronize(torch_device)
        iter_start = time.perf_counter()
        train_iterator, score_loss, score_acc, score_samples = train_score_batches(
            model=model,
            loader=train_loader,
            iterator=train_iterator,
            optimizer=optimizer,
            args=args,
            score_batches=args.score_batches,
            label_smoothing=args.label_smoothing,
            reject_lambda=args.reject_lambda,
            grad_clip=args.grad_clip,
            device=torch_device,
            dtype=dtype,
        )
        cumulative_search_gradient_flops += (
            dense_forward_flops * score_samples * args.gradient_flops_multiplier
        )
        if args.selection_mode == "retopk":
            selected, dropped, selection_count = model.commit_global_topk(
                keep=candidate_keep,
                selection_scores=selection_scores,
                selection_order=selection_order,
                selection_count=selection_count,
            )
        else:
            selected, selection_count = model.commit_top_inactive(
                keep=candidate_keep,
                selection_scores=selection_scores,
                selection_order=selection_order,
                selection_count=selection_count,
            )
            dropped = selected.new_empty(0)
        kept = int(model.active_mask.sum().item())
        maybe_synchronize(torch_device)
        iter_seconds = time.perf_counter() - iter_start

        reached_target = kept <= target_keep if args.search_direction == "backward" else kept >= target_keep
        should_eval = iteration % args.eval_every == 0 or reached_target
        if should_eval:
            active_forward_flops = estimate_effective_forward_flops_per_sample(
                n_qubits=args.n_qubits,
                n_layers=args.n_layers,
                active_rotations=kept,
                readout_mode=args.readout_mode,
                readout_dim=model.readout_dim,
                n_classes=model.n_classes,
            )
            train_loss, train_acc, train_task, train_reject = evaluate_limited(
                model, train_loader, args.label_smoothing, args.reject_lambda,
                torch_device, dtype, args.eval_train_batches,
            )
            val_loss, val_acc, val_task, val_reject = evaluate_limited(
                model, val_loader, args.label_smoothing, args.reject_lambda,
                torch_device, dtype, args.eval_val_batches,
            )
            test_loss, test_acc, test_task, test_reject = evaluate_limited(
                model, test_loader, args.label_smoothing, args.reject_lambda,
                torch_device, dtype, args.eval_test_batches,
            )
            eval_samples = (
                limited_sample_count(train_loader, args.eval_train_batches)
                + limited_sample_count(val_loader, args.eval_val_batches)
                + limited_sample_count(test_loader, args.eval_test_batches)
            )
            eval_inference_flops = active_forward_flops * eval_samples
            cumulative_eval_inference_flops += eval_inference_flops
            auto_score, higher_is_better = metric_score(
                args.auto_metric, val_loss, val_acc, test_loss, test_acc
            )
            best_eligible = kept >= max(0, args.auto_best_min_keep)
            if best_eligible and improves(auto_score, best_auto_score, higher_is_better, args.auto_min_delta):
                best_auto_score = auto_score
                best_iteration = iteration
                best_kept = kept
                best_state = clone_state_dict_to_cpu(model)
                best_mask = model.active_mask.detach().clone()
                best_scores = selection_scores.detach().clone()
                best_order = selection_order.detach().clone()
                best_metrics = {
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "val_task": val_task,
                    "val_reject": val_reject,
                    "test_loss": test_loss,
                    "test_acc": test_acc,
                    "test_task": test_task,
                    "test_reject": test_reject,
                    "train_loss": train_loss,
                    "train_acc": train_acc,
                }
                save_search_checkpoint(
                    args.save_best_path,
                    "best",
                    model,
                    args,
                    iteration,
                    kept,
                    fixed_params,
                    val_loss,
                    val_acc,
                    val_task,
                    val_reject,
                    test_loss,
                    test_acc,
                    test_task,
                    test_reject,
                    auto_score,
                    best_auto_score,
                    best_iteration,
                    best_kept,
                    selection_scores,
                    selection_order,
                    cumulative_search_gradient_flops,
                    cumulative_eval_inference_flops,
                )

            if args.save_latest_path:
                save_search_checkpoint(
                    args.save_latest_path,
                    "latest",
                    model,
                    args,
                    iteration,
                    kept,
                    fixed_params,
                    val_loss,
                    val_acc,
                    val_task,
                    val_reject,
                    test_loss,
                    test_acc,
                    test_task,
                    test_reject,
                    auto_score,
                    best_auto_score,
                    best_iteration,
                    best_kept,
                    selection_scores,
                    selection_order,
                    cumulative_search_gradient_flops,
                    cumulative_eval_inference_flops,
                )

            last_metrics = {
                "val_loss": val_loss,
                "val_acc": val_acc,
                "val_task": val_task,
                "val_reject": val_reject,
                "test_loss": test_loss,
                "test_acc": test_acc,
                "test_task": test_task,
                "test_reject": test_reject,
                "train_loss": train_loss,
                "train_acc": train_acc,
            }
            if eval_history_path:
                append_csv_row(
                    eval_history_path,
                    {
                        "iteration": iteration,
                        "kept": kept,
                        "added": int(selected.numel()),
                        "dropped": int(dropped.numel()),
                        "selection_mode": args.selection_mode,
                        "search_direction": args.search_direction,
                        "score_loss": score_loss,
                        "score_acc": score_acc,
                        "train_loss": train_loss,
                        "train_acc": train_acc,
                        "val_loss": val_loss,
                        "val_acc": val_acc,
                        "test_loss": test_loss,
                        "test_acc": test_acc,
                        "effective_forward_flops_per_sample": active_forward_flops,
                        "score_gradient_flops_since_last_eval": dense_forward_flops * score_samples * args.gradient_flops_multiplier,
                        "cumulative_search_gradient_flops": cumulative_search_gradient_flops,
                        "eval_inference_flops": eval_inference_flops,
                        "cumulative_eval_inference_flops": cumulative_eval_inference_flops,
                        "total_accounting_flops": cumulative_search_gradient_flops + cumulative_eval_inference_flops,
                        "auto_score": auto_score,
                        "is_best": int(iteration == best_iteration),
                    },
                )
            print(
                f"[Iter {iteration:03d}] score_loss={score_loss:.4f}, score_acc={score_acc:.4f}, "
                f"added={selected.numel()}, dropped={dropped.numel()}, kept={kept}/{fixed_params}, "
                f"train_acc={train_acc:.4f}, val_acc={val_acc:.4f}, test_acc={test_acc:.4f}, "
                f"auto_score={auto_score:.6f}, "
                f"search_grad_flops_cum={cumulative_search_gradient_flops:.3e}, "
                f"time={iter_seconds:.2f}s",
                flush=True,
            )
        elif args.log_every > 0 and iteration % args.log_every == 0:
            print(
                f"[Iter {iteration:03d}] score_loss={score_loss:.4f}, score_acc={score_acc:.4f}, "
                f"added={selected.numel()}, dropped={dropped.numel()}, kept={kept}/{fixed_params}, "
                f"search_grad_flops_cum={cumulative_search_gradient_flops:.3e}, "
                f"time={iter_seconds:.2f}s",
                flush=True,
            )

    if args.post_target_iters > 0:
        post_score_batches = (
            args.post_target_score_batches
            if args.post_target_score_batches > 0
            else args.score_batches
        )
        previous_selection_mode = model.selection_mode
        model.selection_mode = args.post_target_selection_mode
        model.set_candidate_keep(target_keep)
        print(
            f"Starting post-target Edge-popup score updates at kept={int(model.active_mask.sum().item())}/{fixed_params} "
            f"with fixed_keep={target_keep}, selection_mode={model.selection_mode}",
            flush=True,
        )
        for post_iter in range(1, args.post_target_iters + 1):
            iteration += 1
            if args.reset_optimizer_each_iter and iteration > 1:
                optimizer = build_optimizer(args, model)

            model.set_candidate_keep(target_keep)
            maybe_synchronize(torch_device)
            iter_start = time.perf_counter()
            train_iterator, score_loss, score_acc, score_samples = train_score_batches(
                model=model,
                loader=train_loader,
                iterator=train_iterator,
                optimizer=optimizer,
                args=args,
                score_batches=post_score_batches,
                label_smoothing=args.label_smoothing,
                reject_lambda=args.reject_lambda,
                grad_clip=args.grad_clip,
                device=torch_device,
                dtype=dtype,
            )
            cumulative_search_gradient_flops += (
                dense_forward_flops * score_samples * args.gradient_flops_multiplier
            )
            if args.post_target_selection_mode == "retopk":
                selected, dropped, selection_count = model.commit_global_topk(
                    keep=target_keep,
                    selection_scores=selection_scores,
                    selection_order=selection_order,
                    selection_count=selection_count,
                )
            else:
                selected, selection_count = model.commit_top_inactive(
                    keep=target_keep,
                    selection_scores=selection_scores,
                    selection_order=selection_order,
                    selection_count=selection_count,
                )
                dropped = selected.new_empty(0)
            kept = int(model.active_mask.sum().item())
            maybe_synchronize(torch_device)
            iter_seconds = time.perf_counter() - iter_start

            should_eval = post_iter % args.eval_every == 0 or post_iter == args.post_target_iters
            if should_eval:
                active_forward_flops = estimate_effective_forward_flops_per_sample(
                    n_qubits=args.n_qubits,
                    n_layers=args.n_layers,
                    active_rotations=kept,
                    readout_mode=args.readout_mode,
                    readout_dim=model.readout_dim,
                    n_classes=model.n_classes,
                )
                train_loss, train_acc, train_task, train_reject = evaluate_limited(
                    model, train_loader, args.label_smoothing, args.reject_lambda,
                    torch_device, dtype, args.eval_train_batches,
                )
                val_loss, val_acc, val_task, val_reject = evaluate_limited(
                    model, val_loader, args.label_smoothing, args.reject_lambda,
                    torch_device, dtype, args.eval_val_batches,
                )
                test_loss, test_acc, test_task, test_reject = evaluate_limited(
                    model, test_loader, args.label_smoothing, args.reject_lambda,
                    torch_device, dtype, args.eval_test_batches,
                )
                eval_samples = (
                    limited_sample_count(train_loader, args.eval_train_batches)
                    + limited_sample_count(val_loader, args.eval_val_batches)
                    + limited_sample_count(test_loader, args.eval_test_batches)
                )
                eval_inference_flops = active_forward_flops * eval_samples
                cumulative_eval_inference_flops += eval_inference_flops
                auto_score, higher_is_better = metric_score(
                    args.auto_metric, val_loss, val_acc, test_loss, test_acc
                )
                best_eligible = kept >= max(0, args.auto_best_min_keep)
                if best_eligible and improves(auto_score, best_auto_score, higher_is_better, args.auto_min_delta):
                    best_auto_score = auto_score
                    best_iteration = iteration
                    best_kept = kept
                    best_state = clone_state_dict_to_cpu(model)
                    best_mask = model.active_mask.detach().clone()
                    best_scores = selection_scores.detach().clone()
                    best_order = selection_order.detach().clone()
                    best_metrics = {
                        "val_loss": val_loss,
                        "val_acc": val_acc,
                        "val_task": val_task,
                        "val_reject": val_reject,
                        "test_loss": test_loss,
                        "test_acc": test_acc,
                        "test_task": test_task,
                        "test_reject": test_reject,
                        "train_loss": train_loss,
                        "train_acc": train_acc,
                    }
                    save_search_checkpoint(
                        args.save_best_path,
                        "best",
                        model,
                        args,
                        iteration,
                        kept,
                        fixed_params,
                        val_loss,
                        val_acc,
                        val_task,
                        val_reject,
                        test_loss,
                        test_acc,
                        test_task,
                        test_reject,
                        auto_score,
                        best_auto_score,
                        best_iteration,
                        best_kept,
                        selection_scores,
                        selection_order,
                        cumulative_search_gradient_flops,
                        cumulative_eval_inference_flops,
                    )

                if args.save_latest_path:
                    save_search_checkpoint(
                        args.save_latest_path,
                        "latest",
                        model,
                        args,
                        iteration,
                        kept,
                        fixed_params,
                        val_loss,
                        val_acc,
                        val_task,
                        val_reject,
                        test_loss,
                        test_acc,
                        test_task,
                        test_reject,
                        auto_score,
                        best_auto_score,
                        best_iteration,
                        best_kept,
                        selection_scores,
                        selection_order,
                        cumulative_search_gradient_flops,
                        cumulative_eval_inference_flops,
                    )

                last_metrics = {
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "val_task": val_task,
                    "val_reject": val_reject,
                    "test_loss": test_loss,
                    "test_acc": test_acc,
                    "test_task": test_task,
                    "test_reject": test_reject,
                    "train_loss": train_loss,
                    "train_acc": train_acc,
                }
                if eval_history_path:
                    append_csv_row(
                        eval_history_path,
                        {
                            "iteration": iteration,
                            "kept": kept,
                            "added": int(selected.numel()),
                            "dropped": int(dropped.numel()),
                            "selection_mode": model.selection_mode,
                            "search_direction": f"{args.search_direction}+post_target",
                            "score_loss": score_loss,
                            "score_acc": score_acc,
                            "train_loss": train_loss,
                            "train_acc": train_acc,
                            "val_loss": val_loss,
                            "val_acc": val_acc,
                            "test_loss": test_loss,
                            "test_acc": test_acc,
                            "effective_forward_flops_per_sample": active_forward_flops,
                            "score_gradient_flops_since_last_eval": dense_forward_flops * score_samples * args.gradient_flops_multiplier,
                            "cumulative_search_gradient_flops": cumulative_search_gradient_flops,
                            "eval_inference_flops": eval_inference_flops,
                            "cumulative_eval_inference_flops": cumulative_eval_inference_flops,
                            "total_accounting_flops": cumulative_search_gradient_flops + cumulative_eval_inference_flops,
                            "auto_score": auto_score,
                            "is_best": int(iteration == best_iteration),
                        },
                    )
                print(
                    f"[PostTarget {post_iter:03d}/{args.post_target_iters:03d} | Iter {iteration:03d}] "
                    f"score_loss={score_loss:.4f}, score_acc={score_acc:.4f}, "
                    f"added={selected.numel()}, dropped={dropped.numel()}, kept={kept}/{fixed_params}, "
                    f"train_acc={train_acc:.4f}, val_acc={val_acc:.4f}, test_acc={test_acc:.4f}, "
                    f"auto_score={auto_score:.6f}, "
                    f"search_grad_flops_cum={cumulative_search_gradient_flops:.3e}, "
                    f"time={iter_seconds:.2f}s",
                    flush=True,
                )
            elif args.log_every > 0 and post_iter % args.log_every == 0:
                print(
                    f"[PostTarget {post_iter:03d}/{args.post_target_iters:03d} | Iter {iteration:03d}] "
                    f"score_loss={score_loss:.4f}, score_acc={score_acc:.4f}, "
                    f"added={selected.numel()}, dropped={dropped.numel()}, kept={kept}/{fixed_params}, "
                    f"search_grad_flops_cum={cumulative_search_gradient_flops:.3e}, "
                    f"time={iter_seconds:.2f}s",
                    flush=True,
                )
        model.selection_mode = previous_selection_mode
        model.set_candidate_keep(int(model.active_mask.sum().item()))

    if math.isnan(best_auto_score):
        best_state = clone_state_dict_to_cpu(model)
        best_mask = model.active_mask.detach().clone()
        best_scores = selection_scores.detach().clone()
        best_order = selection_order.detach().clone()
        best_iteration = iteration
        best_kept = int(best_mask.sum().item())
        best_auto_score = float("nan")
        best_metrics = dict(last_metrics)

    model.load_state_dict(best_state, strict=False)
    model.active_mask.copy_(best_mask.to(device=model.active_mask.device))
    model.set_candidate_keep(int(model.active_mask.sum().item()))
    kept = int(model.active_mask.sum().item())
    test_loss, test_acc, test_task, test_reject = evaluate_limited(
        model, test_loader, args.label_smoothing, args.reject_lambda, torch_device, dtype, 0
    )
    final_forward_flops = estimate_effective_forward_flops_per_sample(
        n_qubits=args.n_qubits,
        n_layers=args.n_layers,
        active_rotations=kept,
        readout_mode=args.readout_mode,
        readout_dim=model.readout_dim,
        n_classes=model.n_classes,
    )
    save_search_checkpoint(
        args.save_best_path,
        "best",
        model,
        args,
        best_iteration,
        kept,
        fixed_params,
        best_metrics["val_loss"],
        best_metrics["val_acc"],
        best_metrics["val_task"],
        best_metrics["val_reject"],
        test_loss,
        test_acc,
        test_task,
        test_reject,
        best_auto_score,
        best_auto_score,
        best_iteration,
        best_kept,
        best_scores,
        best_order,
        cumulative_search_gradient_flops,
        cumulative_eval_inference_flops,
    )

    param_stats_path = resolve_stats_path(args.save_param_stats_path, args.save_best_path)
    if param_stats_path:
        report = build_slth_parameter_report(
            entries=[
                slth_entry(
                    name="weights",
                    fixed=model.fixed_weights,
                    score=model.score_weights,
                    mask=best_mask,
                )
            ],
            metadata={
                "script": "qslth/search.py",
                "dataset": args.dataset,
                "algorithm": algorithm_name(args),
                "selection_mode": args.selection_mode,
                "search_direction": args.search_direction,
                "best_auto_score": best_auto_score,
                "best_iteration": best_iteration,
                "best_kept": kept,
                "test_loss": test_loss,
                "test_acc": test_acc,
                "test_task": test_task,
                "test_reject": test_reject,
                "final_sparsity": 1.0 - kept / max(1, fixed_params),
                "final_kept": kept,
                "final_total": fixed_params,
                "effective_forward_flops_per_sample": final_forward_flops,
                "cumulative_search_gradient_flops": cumulative_search_gradient_flops,
                "cumulative_eval_inference_flops": cumulative_eval_inference_flops,
                "total_accounting_flops": cumulative_search_gradient_flops + cumulative_eval_inference_flops,
                "args": vars(args),
            },
            hist_bins=args.param_hist_bins,
        )
        output_path = save_report_json(report, param_stats_path)
        print(f"Saved parameter distribution report: {output_path}")

    print("=" * 80)
    print(
        f"Best iter={best_iteration}, kept={kept}/{fixed_params}, "
        f"sparsity={1.0 - kept / max(1, fixed_params):.4f}, "
        f"search_direction={args.search_direction}, selection_mode={args.selection_mode}, "
        f"auto_score={best_auto_score:.6f}"
    )
    print(
        f"Test loss={test_loss:.4f}, Test acc={test_acc:.4f}, "
        f"Test task={test_task:.4f}, Test reject={test_reject:.4f}"
    )
    print(
        "Final effective forward FLOPs: "
        f"{final_forward_flops:.3e}/sample, {final_forward_flops * args.batch_size:.3e}/batch"
    )
    print(
        "FLOPs accounting: "
        f"search_gradient={cumulative_search_gradient_flops:.3e}, "
        f"eval_inference={cumulative_eval_inference_flops:.3e}, "
        f"total={cumulative_search_gradient_flops + cumulative_eval_inference_flops:.3e}"
    )


if __name__ == "__main__":
    main()
