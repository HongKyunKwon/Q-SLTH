"""Fine-tune retained rotations with the selected gate mask held fixed."""

import argparse
import json
import time
from pathlib import Path

import torch
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from .dense import (
    DenseAmplitude10QNN,
    build_parameter_distribution_report,
    cuda_index,
    maybe_synchronize,
    move_batch,
    compute_model_loss,
    parse_dtype,
    resolve_torch_device,
    set_seed,
)
from .data import build_amplitude_dataloaders, normalize_dataset_name
from .qng import estimate_diagonal_qng_metric
from .stats import clone_state_dict_to_cpu


def resolve_optional_int(override: int, fallback: int) -> int:
    return fallback if override < 0 else override


def resolve_optional_float(override: float, fallback: float) -> float:
    return fallback if override < 0.0 else override


def resolve_feature_cache_dir(override: str, fallback: str) -> str:
    cleaned = override.strip()
    if not cleaned:
        return fallback
    if cleaned.lower() in {"none", "off", "disable", "disabled"}:
        return ""
    return cleaned


def estimate_effective_forward_flops_per_sample(
    n_qubits: int,
    n_layers: int,
    active_rotations: int,
    readout_mode: str,
    readout_dim: int,
    n_classes: int,
    head_hidden_dim: int,
) -> float:
    state_dim = 2**n_qubits
    single_qubit_flops = 14 * state_dim
    two_qubit_flops = 30 * state_dim
    entanglers = n_layers * n_qubits
    quantum_flops = active_rotations * single_qubit_flops + entanglers * two_qubit_flops
    head_flops = 0
    if readout_mode == "linear":
        head_flops = 2 * readout_dim * n_classes
    elif readout_mode == "mlp":
        hidden_dim = head_hidden_dim if head_hidden_dim > 0 else 64
        head_flops = 2 * readout_dim * hidden_dim + 2 * hidden_dim * n_classes
    return float(quantum_flops + head_flops)


class MaskedDenseAmplitude10QNN(DenseAmplitude10QNN):
    def __init__(self, mask: torch.Tensor, **kwargs):
        super().__init__(**kwargs)
        if mask.shape != self.weights.shape:
            raise ValueError(
                f"Mask shape {tuple(mask.shape)} does not match weights "
                f"shape {tuple(self.weights.shape)}."
            )
        self.register_buffer("train_mask", mask.to(dtype=self.weights.dtype))
        self.project_inactive_weights_()

    def project_inactive_weights_(self) -> None:
        with torch.no_grad():
            self.weights.mul_(self.train_mask)

    def masked_weights(self) -> torch.Tensor:
        return self.weights * self.train_mask

    def forward(self, x: torch.Tensor):
        if x.ndim == 1:
            x = x.unsqueeze(0)

        readout = self.qnode(x, self.masked_weights())
        if isinstance(readout, (list, tuple)):
            readout = torch.stack(list(readout), dim=-1)
        if readout.ndim == 1:
            readout = readout.unsqueeze(0)

        if self.readout_mode == "qubit_marginal":
            eps = torch.finfo(readout.dtype).eps
            qubit_probs = (0.5 * (1.0 - readout)).clamp(eps, 1.0 - eps)
            logits = torch.logit(qubit_probs)
            return logits, qubit_probs

        if self.readout_mode == "direct_probs":
            label_probs = readout
            class_probs = label_probs[:, : self.n_classes]
            normalizer = class_probs.sum(dim=1, keepdim=True).clamp_min(
                torch.finfo(class_probs.dtype).eps
            )
            log_probs = torch.log(
                (class_probs / normalizer).clamp_min(torch.finfo(class_probs.dtype).eps)
            )
            return log_probs, label_probs

        first_param = next(self.classifier.parameters())
        label_probs = readout
        label_probs = label_probs.to(device=first_param.device, dtype=first_param.dtype)
        logits = self.classifier(label_probs)
        return logits, label_probs


@torch.no_grad()
def precondition_weight_gradient_with_qng(
    model: MaskedDenseAmplitude10QNN,
    x: torch.Tensor,
    qng_metric_samples: int,
    qng_damping: float,
    qng_preserve_grad_norm: bool,
) -> dict[str, float]:
    grad = model.weights.grad
    if grad is None:
        return {
            "qng_metric_mean": float("nan"),
            "qng_metric_min": float("nan"),
            "qng_metric_max": float("nan"),
            "qng_grad_norm": float("nan"),
        }

    active_mask = model.train_mask.to(device=grad.device, dtype=grad.dtype)
    active_grad = grad * active_mask
    metric = estimate_diagonal_qng_metric(
        model=model,
        x=x,
        max_samples=qng_metric_samples,
    ).to(device=grad.device, dtype=grad.dtype)
    denominator = metric + qng_damping
    preconditioned = (active_grad / denominator) * active_mask

    if qng_preserve_grad_norm:
        eps = torch.finfo(grad.dtype).eps
        original_norm = torch.linalg.vector_norm(active_grad.detach()).clamp_min(eps)
        new_norm = torch.linalg.vector_norm(preconditioned.detach()).clamp_min(eps)
        preconditioned = preconditioned * (original_norm / new_norm)

    grad.copy_(preconditioned)
    active_metric = metric[model.train_mask.to(device=metric.device, dtype=torch.bool)]
    if active_metric.numel() == 0:
        active_metric = metric.reshape(-1)
    return {
        "qng_metric_mean": float(active_metric.mean().detach().cpu()),
        "qng_metric_min": float(active_metric.min().detach().cpu()),
        "qng_metric_max": float(active_metric.max().detach().cpu()),
        "qng_grad_norm": float(torch.linalg.vector_norm(preconditioned.detach()).cpu()),
    }


@torch.no_grad()
def evaluate(
    model: MaskedDenseAmplitude10QNN,
    loader: DataLoader,
    label_smoothing: float,
    reject_lambda: float,
    device: torch.device,
    dtype: torch.dtype,
):
    model.eval()
    total = 0
    correct = torch.zeros((), device=device, dtype=torch.long)
    loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    task_loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    reject_sum = torch.zeros((), device=device, dtype=torch.float64)

    for x, y in loader:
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
        pred = outputs.argmax(dim=1)
        total += batch_size
        correct += (pred == y).sum()
        loss_sum += loss.detach().to(torch.float64) * batch_size
        task_loss_sum += task_loss.to(torch.float64) * batch_size
        reject_sum += reject_prob.to(torch.float64) * batch_size

    return (
        float((loss_sum / total).cpu()),
        float((correct / total).cpu()),
        float((task_loss_sum / total).cpu()),
        float((reject_sum / total).cpu()),
    )


def train_one_epoch(
    model: MaskedDenseAmplitude10QNN,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    label_smoothing: float,
    reject_lambda: float,
    grad_clip: float,
    weight_update_geometry: str,
    qng_metric_samples: int,
    qng_damping: float,
    qng_preserve_grad_norm: bool,
    device: torch.device,
    dtype: torch.dtype,
    epoch: int,
    log_every: int,
    batch_checkpoint_dir: str,
    batch_checkpoint_every: int,
    batch_checkpoint_prefix: str,
    checkpoint_metadata: dict,
    effective_forward_flops_per_sample: float,
):
    model.train()
    total = 0
    correct = torch.zeros((), device=device, dtype=torch.long)
    loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    task_loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    reject_sum = torch.zeros((), device=device, dtype=torch.float64)

    for batch_idx, (x, y) in enumerate(loader, start=1):
        x, y = move_batch(x, y, device=device, dtype=dtype)
        optimizer.zero_grad(set_to_none=True)

        outputs, label_probs = model(x)
        loss, task_loss, reject_prob = compute_model_loss(
            model=model,
            outputs=outputs,
            label_probs=label_probs,
            targets=y,
            label_smoothing=label_smoothing,
            reject_lambda=reject_lambda,
        )
        loss.backward()

        qng_stats = {}
        if weight_update_geometry == "qng_diag":
            qng_stats = precondition_weight_gradient_with_qng(
                model=model,
                x=x,
                qng_metric_samples=qng_metric_samples,
                qng_damping=qng_damping,
                qng_preserve_grad_norm=qng_preserve_grad_norm,
            )

        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()
        model.project_inactive_weights_()

        batch_size = y.size(0)
        pred = outputs.argmax(dim=1)
        batch_correct = (pred == y).sum()
        batch_acc = float((batch_correct / batch_size).detach().cpu())
        batch_loss = float(loss.detach().cpu())
        total += batch_size
        correct += batch_correct
        loss_sum += loss.detach().to(torch.float64) * batch_size
        task_loss_sum += task_loss.to(torch.float64) * batch_size
        reject_sum += reject_prob.to(torch.float64) * batch_size

        should_save_batch_checkpoint = (
            batch_checkpoint_every > 0
            and batch_checkpoint_dir
            and (batch_idx % batch_checkpoint_every == 0 or batch_idx == len(loader))
        )
        if should_save_batch_checkpoint:
            running_loss = float((loss_sum / total).cpu())
            running_acc = float((correct / total).cpu())
            checkpoint_dir = Path(batch_checkpoint_dir)
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            checkpoint_path = checkpoint_dir / (
                f"{batch_checkpoint_prefix}_epoch{epoch:03d}_batch{batch_idx:04d}.pt"
            )
            torch.save(
                {
                    "model_state_dict": clone_state_dict_to_cpu(model),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "metadata": checkpoint_metadata,
                    "checkpoint_kind": "fixed_mask_ft_batch",
                    "epoch": epoch,
                    "batch_idx": batch_idx,
                    "batches_per_epoch": len(loader),
                    "samples_seen_epoch": total,
                    "batch_loss": batch_loss,
                    "batch_acc": batch_acc,
                    "running_train_loss": running_loss,
                    "running_train_acc": running_acc,
                    "effective_forward_flops_per_sample": effective_forward_flops_per_sample,
                    "train_mask": model.train_mask.detach().cpu().to(torch.bool),
                },
                checkpoint_path,
            )
            print(f"  [BatchCheckpoint] path={checkpoint_path}", flush=True)

        if log_every > 0 and (batch_idx % log_every == 0 or batch_idx == len(loader)):
            running_loss = float((loss_sum / total).cpu())
            running_acc = float((correct / total).cpu())
            qng_message = ""
            if qng_stats:
                qng_message = (
                    f", qng_metric_mean={qng_stats['qng_metric_mean']:.3e}, "
                    f"qng_grad_norm={qng_stats['qng_grad_norm']:.3e}"
                )
            print(
                f"  [Epoch {epoch:03d}] batch {batch_idx}/{len(loader)} "
                f"batch_loss={batch_loss:.4f}, batch_acc={batch_acc:.4f}, "
                f"train_loss={running_loss:.4f}, train_acc={running_acc:.4f}"
                f"{qng_message}",
                flush=True,
            )

    return (
        float((loss_sum / total).cpu()),
        float((correct / total).cpu()),
        float((task_loss_sum / total).cpu()),
        float((reject_sum / total).cpu()),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Fine-tune a fixed hard mask found by SLTH. "
            "Supports warm-start from the SLTH effective weights or "
            "a control run with the same mask but reinitialized active weights."
        )
    )
    parser.add_argument("--checkpoint_path", type=str, required=True)
    parser.add_argument(
        "--init_mode",
        type=str,
        default="warm_start",
        choices=["warm_start", "reinit_active"],
        help=(
            "'warm_start' initializes active weights with fixed_weights * mask from the "
            "SLTH checkpoint. 'reinit_active' uses a fresh dense init but keeps the same mask."
        ),
    )
    parser.add_argument(
        "--reinit_range",
        type=float,
        default=-1.0,
        help="For --init_mode reinit_active, override the active-weight init range.",
    )

    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument("--train_per_class", type=int, default=-1)
    parser.add_argument("--test_per_class", type=int, default=-1)
    parser.add_argument("--val_ratio", type=float, default=-1.0)
    parser.add_argument("--feature_cache_dir", type=str, default="")
    parser.add_argument("--amplitude_transform", type=str, default="")

    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--label_smoothing", type=float, default=0.0)
    parser.add_argument("--reject_lambda", type=float, default=0.0)
    parser.add_argument(
        "--training_flops_multiplier",
        type=float,
        default=3.0,
        help=(
            "Accounting multiplier for one fine-tuning train sample relative to "
            "one forward inference pass. 3.0 approximates forward + backward."
        ),
    )
    parser.add_argument("--optimizer", type=str, default="adamw", choices=["adam", "adamw"])
    parser.add_argument(
        "--weight_update_geometry",
        type=str,
        default="euclidean",
        choices=["euclidean", "qng_diag"],
        help=(
            "Gradient geometry for fine-tuned active quantum weights. "
            "'qng_diag' divides the active weight gradient by a diagonal "
            "Fubini-Study metric before the Adam/AdamW update."
        ),
    )
    parser.add_argument(
        "--qng_metric_samples",
        type=int,
        default=8,
        help="Number of batch samples used to estimate the diagonal QNG metric. 0 uses the full batch.",
    )
    parser.add_argument("--qng_damping", type=float, default=1e-3)
    parser.add_argument(
        "--qng_preserve_grad_norm",
        action="store_true",
        help="Rescale the QNG-preconditioned active-weight gradient back to the original active gradient norm.",
    )
    parser.add_argument("--scheduler", type=str, default="cosine", choices=["none", "cosine"])
    parser.add_argument("--scheduler_eta_min", type=float, default=0.0)
    parser.add_argument("--val_every", type=int, default=1)
    parser.add_argument("--patience", type=int, default=10)

    parser.add_argument("--dtype", type=str, default="")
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
    parser.add_argument("--log_every", type=int, default=0)

    parser.add_argument("--save_best_path", type=str, default="")
    parser.add_argument(
        "--save_batch_checkpoint_every",
        type=int,
        default=0,
        help=(
            "If >0, save a fixed-mask FT checkpoint after every N training batches, "
            "plus the last batch of each epoch."
        ),
    )
    parser.add_argument(
        "--save_batch_checkpoint_dir",
        type=str,
        default="",
        help=(
            "Directory for fixed-mask FT batch checkpoints. If empty and "
            "--save_batch_checkpoint_every >0, derive it from --save_best_path."
        ),
    )
    parser.add_argument(
        "--save_batch_checkpoint_prefix",
        type=str,
        default="",
        help="Filename prefix for fixed-mask FT batch checkpoints.",
    )
    parser.add_argument("--save_param_stats_path", type=str, default="auto")
    parser.add_argument("--param_hist_bins", type=int, default=60)

    args = parser.parse_args()
    if args.val_every < 1:
        raise ValueError("val_every must be at least 1.")
    if args.save_batch_checkpoint_every < 0:
        raise ValueError("--save_batch_checkpoint_every must be non-negative.")
    if args.training_flops_multiplier < 0.0:
        raise ValueError("--training_flops_multiplier must be non-negative.")
    if args.qng_metric_samples < 0:
        raise ValueError("--qng_metric_samples must be non-negative.")
    if args.qng_damping <= 0.0:
        raise ValueError("--qng_damping must be positive.")

    ckpt = torch.load(args.checkpoint_path, map_location="cpu", weights_only=True)
    ckpt_args = ckpt.get("args", ckpt.get("metadata"))
    if ckpt_args is None:
        raise ValueError("Checkpoint must contain 'args' or 'metadata'.")
    model_state_dict = ckpt["model_state_dict"]
    fixed_weights = model_state_dict["fixed_weights"].clone()
    hard_mask = ckpt["hard_mask"].to(torch.bool).reshape_as(fixed_weights)
    dataset_name = normalize_dataset_name(ckpt.get("dataset") or "MNIST")
    source_val_acc = ckpt.get("best_val_acc", ckpt.get("val_acc", float("nan")))
    source_test_acc = ckpt.get("test_acc", float("nan"))

    dtype_name = args.dtype or ckpt_args["dtype"]
    if args.save_batch_checkpoint_every > 0:
        if not args.save_batch_checkpoint_dir:
            if args.save_best_path:
                save_best = Path(args.save_best_path)
                args.save_batch_checkpoint_dir = str(
                    save_best.parent / f"{save_best.stem}_batch_checkpoints"
                )
            else:
                args.save_batch_checkpoint_dir = "checkpoints/fixed_mask_ft_batch"
        if not args.save_batch_checkpoint_prefix:
            if args.save_best_path:
                args.save_batch_checkpoint_prefix = Path(args.save_best_path).stem
            else:
                args.save_batch_checkpoint_prefix = "fixed_mask_ft_batch"

    dtype = parse_dtype(dtype_name)
    torch_device = resolve_torch_device(args.torch_device)
    if torch_device.type == "cuda":
        torch.cuda.set_device(cuda_index(torch_device))
    if args.torch_threads > 0:
        torch.set_num_threads(args.torch_threads)
    torch.set_default_dtype(dtype)
    torch.set_float32_matmul_precision(args.matmul_precision)

    data_seed = resolve_optional_int(args.data_seed, ckpt_args["data_seed_effective"])
    model_seed = resolve_optional_int(
        args.model_seed,
        ckpt_args.get("model_seed_effective", args.seed),
    )
    set_seed(data_seed, deterministic=args.deterministic)

    train_per_class = None if resolve_optional_int(args.train_per_class, ckpt_args["train_per_class"]) <= 0 else resolve_optional_int(args.train_per_class, ckpt_args["train_per_class"])
    test_per_class = None if resolve_optional_int(args.test_per_class, ckpt_args["test_per_class"]) <= 0 else resolve_optional_int(args.test_per_class, ckpt_args["test_per_class"])
    val_ratio = resolve_optional_float(args.val_ratio, ckpt_args["val_ratio"])
    amplitude_transform = args.amplitude_transform or ckpt_args["amplitude_transform"]
    feature_cache_dir = resolve_feature_cache_dir(
        args.feature_cache_dir,
        ckpt_args.get("feature_cache_dir", "./feature_cache"),
    )

    print(
        f"Loading SLTH checkpoint: {args.checkpoint_path}\n"
        f"  source dataset={dataset_name}, source_val_acc={source_val_acc:.4f}, "
        f"source test_acc={source_test_acc:.4f}\n"
        f"  source layers={ckpt_args['n_layers']}, readout={ckpt_args['readout_mode']}, "
        f"sparsity_scope={ckpt_args.get('sparsity_scope', ckpt.get('selection_mode', 'global'))}, "
        f"target_sparsity={ckpt_args['target_sparsity']:.4f}",
        flush=True,
    )
    print(
        f"Fixed-mask fine-tuning setup: init_mode={args.init_mode}, "
        f"kept={int(hard_mask.to(torch.int).sum().item())}/{hard_mask.numel()}",
        flush=True,
    )
    cache_label = feature_cache_dir if feature_cache_dir else "<disabled>"
    print(f"Feature cache dir: {cache_label}", flush=True)

    train_loader, val_loader, test_loader = build_amplitude_dataloaders(
        dataset=dataset_name,
        data_root=args.data_root,
        train_per_class=train_per_class,
        test_per_class=test_per_class,
        val_ratio=val_ratio,
        batch_size=args.batch_size,
        seed=data_seed,
        n_qubits=ckpt_args["n_qubits"],
        amplitude_transform=amplitude_transform,
        dtype=dtype,
        device=torch_device,
        preload_to_device=args.preload_device,
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor,
        feature_cache_dir=feature_cache_dir,
    )

    set_seed(model_seed, deterministic=args.deterministic)
    model = MaskedDenseAmplitude10QNN(
        mask=hard_mask,
        n_qubits=ckpt_args["n_qubits"],
        n_label_qubits=ckpt_args["n_label_qubits"],
        n_layers=ckpt_args["n_layers"],
        n_classes=10,
        entangler=ckpt_args["entangler"],
        simulator=ckpt_args["simulator"],
        diff_method=ckpt_args["diff_method"],
        readout_mode=ckpt_args["readout_mode"],
        head_hidden_dim=ckpt_args.get("head_hidden_dim", 64),
        head_dropout=ckpt_args.get("head_dropout", 0.0),
        init_range=ckpt_args["init_range"],
        dtype=dtype,
    ).to(torch_device)

    if args.init_mode == "warm_start":
        with torch.no_grad():
            model.weights.copy_((fixed_weights * hard_mask.to(dtype=fixed_weights.dtype)).to(dtype=model.weights.dtype))
    else:
        reinit_range = ckpt_args["init_range"] if args.reinit_range <= 0.0 else args.reinit_range
        with torch.no_grad():
            model.weights.uniform_(-reinit_range, reinit_range)
            model.project_inactive_weights_()
    model.project_inactive_weights_()

    if args.optimizer == "adamw":
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
    else:
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )

    scheduler = None
    if args.scheduler == "cosine":
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=max(1, args.epochs),
            eta_min=args.scheduler_eta_min,
        )

    quantum_params = int(hard_mask.to(torch.int).sum().item())
    effective_forward_flops = estimate_effective_forward_flops_per_sample(
        n_qubits=ckpt_args["n_qubits"],
        n_layers=ckpt_args["n_layers"],
        active_rotations=quantum_params,
        readout_mode=ckpt_args["readout_mode"],
        readout_dim=model.readout_dim,
        n_classes=model.n_classes,
        head_hidden_dim=ckpt_args.get("head_hidden_dim", 64),
    )
    train_samples = len(train_loader.dataset)
    val_samples = len(val_loader.dataset)
    test_samples = len(test_loader.dataset)
    train_accounting_flops_per_epoch = (
        effective_forward_flops * train_samples * args.training_flops_multiplier
    )
    eval_accounting_flops_per_validation = effective_forward_flops * (val_samples + test_samples)
    initial_eval_accounting_flops = eval_accounting_flops_per_validation
    final_test_accounting_flops = effective_forward_flops * test_samples
    planned_validation_runs = sum(
        1 for epoch in range(1, args.epochs + 1) if epoch % args.val_every == 0 or epoch == args.epochs
    )
    planned_train_accounting_flops = train_accounting_flops_per_epoch * args.epochs
    planned_eval_accounting_flops = (
        initial_eval_accounting_flops
        + eval_accounting_flops_per_validation * planned_validation_runs
        + final_test_accounting_flops
    )
    cumulative_train_accounting_flops = 0.0
    cumulative_eval_accounting_flops = 0.0
    print("Starting fixed-mask fine-tuning...")
    print(
        f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)} | Test batches: {len(test_loader)}"
    )
    print(
        f"Dataset: {dataset_name} | "
        f"Qubits: {ckpt_args['n_qubits']}, Label qubits: {ckpt_args['n_label_qubits']}, "
        f"State dim: {2 ** ckpt_args['n_qubits']}, Data re-uploads: 0"
    )
    print(
        f"Dense layers: {ckpt_args['n_layers']}, Entangler: {ckpt_args['entangler']}, "
        f"Readout mode: {ckpt_args['readout_mode']}"
    )
    print(f"Torch device: {torch_device} | dtype: {dtype_name} | preload_device: {args.preload_device}")
    if torch_device.type == "cuda":
        print(f"CUDA: {torch.cuda.get_device_name(cuda_index(torch_device))}")
    print(
        f"Seeds: seed={args.seed}, data_seed={data_seed}, model_seed={model_seed}"
    )
    print(
        f"Trainable active params: {quantum_params} | "
        f"Optimizer: {args.optimizer} | LR: {args.lr} | Scheduler: {args.scheduler}"
    )
    if args.weight_update_geometry == "qng_diag":
        print(
            "Weight update geometry: qng_diag "
            f"(metric_samples={args.qng_metric_samples}, damping={args.qng_damping:g}, "
            f"preserve_grad_norm={args.qng_preserve_grad_norm})"
        )
    else:
        print("Weight update geometry: euclidean")
    print(
        "Effective forward FLOPs: "
        f"{effective_forward_flops:.3e}/sample, "
        f"{effective_forward_flops * args.batch_size:.3e}/batch"
    )
    print(
        "FT FLOPs accounting: "
        f"multiplier={args.training_flops_multiplier:g}, "
        f"train={train_accounting_flops_per_epoch:.3e}/epoch, "
        f"eval={eval_accounting_flops_per_validation:.3e}/validation, "
        f"planned_total={(planned_train_accounting_flops + planned_eval_accounting_flops):.3e}"
    )
    if args.save_batch_checkpoint_every > 0:
        print(
            "Batch checkpoints: "
            f"every={args.save_batch_checkpoint_every}, "
            f"dir={args.save_batch_checkpoint_dir}, "
            f"prefix={args.save_batch_checkpoint_prefix}"
        )

    best_state = clone_state_dict_to_cpu(model)
    best_val_acc = -1.0
    bad_epochs = 0

    initial_val_loss, initial_val_acc, initial_val_task, initial_val_reject = evaluate(
        model=model,
        loader=val_loader,
        label_smoothing=args.label_smoothing,
        reject_lambda=args.reject_lambda,
        device=torch_device,
        dtype=dtype,
    )
    initial_test_loss, initial_test_acc, initial_test_task, initial_test_reject = evaluate(
        model=model,
        loader=test_loader,
        label_smoothing=args.label_smoothing,
        reject_lambda=args.reject_lambda,
        device=torch_device,
        dtype=dtype,
    )
    cumulative_eval_accounting_flops += initial_eval_accounting_flops
    print(
        f"[Initial] val_loss={initial_val_loss:.4f}, val_acc={initial_val_acc:.4f}, "
        f"val_task={initial_val_task:.4f}, val_reject={initial_val_reject:.4f}"
    )
    print(
        f"[Initial] test_loss={initial_test_loss:.4f}, test_acc={initial_test_acc:.4f}, "
        f"test_task={initial_test_task:.4f}, test_reject={initial_test_reject:.4f}"
    )
    if initial_val_acc > best_val_acc:
        best_val_acc = initial_val_acc
        best_state = clone_state_dict_to_cpu(model)

    last_val_loss = initial_val_loss
    last_val_acc = initial_val_acc
    last_val_task = initial_val_task
    last_val_reject = initial_val_reject
    last_test_loss = initial_test_loss
    last_test_acc = initial_test_acc
    last_test_task = initial_test_task
    last_test_reject = initial_test_reject

    for epoch in range(1, args.epochs + 1):
        maybe_synchronize(torch_device)
        epoch_start = time.perf_counter()

        train_loss, train_acc, train_task, train_reject = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            label_smoothing=args.label_smoothing,
            reject_lambda=args.reject_lambda,
            grad_clip=args.grad_clip,
            weight_update_geometry=args.weight_update_geometry,
            qng_metric_samples=args.qng_metric_samples,
            qng_damping=args.qng_damping,
            qng_preserve_grad_norm=args.qng_preserve_grad_norm,
            device=torch_device,
            dtype=dtype,
            epoch=epoch,
            log_every=args.log_every,
            batch_checkpoint_dir=args.save_batch_checkpoint_dir,
            batch_checkpoint_every=args.save_batch_checkpoint_every,
            batch_checkpoint_prefix=args.save_batch_checkpoint_prefix,
            checkpoint_metadata=dict(vars(args)),
            effective_forward_flops_per_sample=effective_forward_flops,
        )
        cumulative_train_accounting_flops += train_accounting_flops_per_epoch

        run_validation = epoch % args.val_every == 0 or epoch == args.epochs
        if run_validation:
            val_loss, val_acc, val_task, val_reject = evaluate(
                model=model,
                loader=val_loader,
                label_smoothing=args.label_smoothing,
                reject_lambda=args.reject_lambda,
                device=torch_device,
                dtype=dtype,
            )
            last_val_loss = val_loss
            last_val_acc = val_acc
            last_val_task = val_task
            last_val_reject = val_reject
            test_loss_epoch, test_acc_epoch, test_task_epoch, test_reject_epoch = evaluate(
                model=model,
                loader=test_loader,
                label_smoothing=args.label_smoothing,
                reject_lambda=args.reject_lambda,
                device=torch_device,
                dtype=dtype,
            )
            last_test_loss = test_loss_epoch
            last_test_acc = test_acc_epoch
            last_test_task = test_task_epoch
            last_test_reject = test_reject_epoch
            cumulative_eval_accounting_flops += eval_accounting_flops_per_validation
        else:
            val_loss = last_val_loss
            val_acc = last_val_acc
            val_task = last_val_task
            val_reject = last_val_reject
            test_loss_epoch = last_test_loss
            test_acc_epoch = last_test_acc
            test_task_epoch = last_test_task
            test_reject_epoch = last_test_reject

        if scheduler is not None:
            scheduler.step()

        maybe_synchronize(torch_device)
        epoch_seconds = time.perf_counter() - epoch_start
        processed_samples = len(train_loader.dataset) + len(val_loader.dataset)
        if run_validation:
            processed_samples += len(test_loader.dataset)
        samples_per_second = processed_samples / epoch_seconds

        if run_validation:
            val_message = (
                f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}, "
                f"val_task={val_task:.4f}, val_reject={val_reject:.4f}"
            )
            test_message = (
                f"test_loss={test_loss_epoch:.4f}, test_acc={test_acc_epoch:.4f}, "
                f"test_task={test_task_epoch:.4f}, test_reject={test_reject_epoch:.4f}"
            )
        else:
            val_message = f"val=skipped(last_acc={val_acc:.4f})"
            test_message = f"test=skipped(last_acc={test_acc_epoch:.4f})"

        print(
            f"[Epoch {epoch:03d}/{args.epochs:03d}] "
            f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
            f"train_task={train_task:.4f}, train_reject={train_reject:.4f}, "
            f"{val_message}, {test_message}, "
            f"train_flops_cum={cumulative_train_accounting_flops:.3e}, "
            f"eval_flops_cum={cumulative_eval_accounting_flops:.3e}, "
            f"time={epoch_seconds:.2f}s, samples/s={samples_per_second:.1f}",
            flush=True,
        )

        if run_validation:
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = clone_state_dict_to_cpu(model)
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= args.patience:
                    print("Early stopping triggered.", flush=True)
                    break

    model.load_state_dict(best_state)
    model.to(torch_device)
    model.project_inactive_weights_()

    test_loss, test_acc, test_task, test_reject = evaluate(
        model=model,
        loader=test_loader,
        label_smoothing=args.label_smoothing,
        reject_lambda=args.reject_lambda,
        device=torch_device,
        dtype=dtype,
    )
    cumulative_eval_accounting_flops += final_test_accounting_flops
    total_accounting_flops = cumulative_train_accounting_flops + cumulative_eval_accounting_flops

    if args.save_best_path:
        save_path = Path(args.save_best_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": best_state,
                "args": vars(args),
                "dataset": dataset_name,
                "architecture": {key: ckpt_args[key] for key in (
                    "n_qubits", "n_label_qubits", "n_layers", "entangler", "readout_mode",
                    "simulator", "diff_method", "head_hidden_dim", "head_dropout",
                ) if key in ckpt_args},
                "source_checkpoint_path": args.checkpoint_path,
                "source_dataset": dataset_name,
                "source_best_val_acc": source_val_acc,
                "source_test_acc": source_test_acc,
                "best_val_acc": best_val_acc,
                "test_loss": test_loss,
                "test_acc": test_acc,
                "test_task": test_task,
                "test_reject": test_reject,
                "train_mask": hard_mask.detach().cpu(),
                "effective_forward_flops_per_sample": effective_forward_flops,
                "training_flops_multiplier": args.training_flops_multiplier,
                "train_accounting_flops": cumulative_train_accounting_flops,
                "eval_accounting_flops": cumulative_eval_accounting_flops,
                "total_ft_accounting_flops": total_accounting_flops,
            },
            save_path,
        )
        print(f"Saved best checkpoint: {save_path}")

    param_stats_path = args.save_param_stats_path
    if param_stats_path == "auto":
        if args.save_best_path:
            save_path = Path(args.save_best_path)
            param_stats_path = str(save_path.with_name(f"{save_path.stem}_param_stats.json"))
        else:
            param_stats_path = ""

    if param_stats_path:
        stats_path = Path(param_stats_path)
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        report = build_parameter_distribution_report(
            model=model,
            args=args,
            best_val_acc=best_val_acc,
            test_loss=test_loss,
            test_acc=test_acc,
            test_task=test_task,
            test_reject=test_reject,
            hist_bins=args.param_hist_bins,
        )
        report["metadata"]["script"] = "qslth/finetune.py"
        report["metadata"]["source_checkpoint_path"] = args.checkpoint_path
        report["metadata"]["dataset"] = dataset_name
        report["metadata"]["source_dataset"] = dataset_name
        report["metadata"]["source_best_val_acc"] = source_val_acc
        report["metadata"]["source_test_acc"] = source_test_acc
        report["metadata"]["init_mode"] = args.init_mode
        with stats_path.open("w", encoding="utf-8") as fp:
            json.dump(report, fp, indent=2)
        print(f"Saved parameter distribution report: {stats_path}")

    print("=" * 80)
    print(f"Best val_acc={best_val_acc:.4f}")
    print(
        "Total FT FLOPs accounting: "
        f"train={cumulative_train_accounting_flops:.3e}, "
        f"eval={cumulative_eval_accounting_flops:.3e}, "
        f"total={total_accounting_flops:.3e}"
    )
    print(
        f"Test loss={test_loss:.4f}, Test acc={test_acc:.4f}, "
        f"Test task={test_task:.4f}, Test reject={test_reject:.4f}"
    )


if __name__ == "__main__":
    main()
