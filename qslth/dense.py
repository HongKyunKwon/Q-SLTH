"""Dense circuit, shared loss, device helpers and baseline training."""

import argparse
import json
import random
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import pennylane as qml
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from .data import DATASET_CHOICES, build_amplitude_dataloaders
from .stats import build_trainable_parameter_report, clone_state_dict_to_cpu


def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def resolve_optional_seed(seed: int, override: int) -> int:
    return seed if override < 0 else override


def parse_dtype(name: str) -> torch.dtype:
    if name == "float32":
        return torch.float32
    if name == "float64":
        return torch.float64
    raise ValueError("dtype must be one of {'float32', 'float64'}.")


def complex_dtype_for(dtype: torch.dtype):
    return np.complex64 if dtype == torch.float32 else np.complex128


def resolve_torch_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")
    return device


def cuda_index(device: torch.device) -> int:
    return 0 if device.index is None else device.index


def maybe_synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(cuda_index(device))


def estimate_dense_forward_flops_per_sample(
    n_qubits: int,
    n_layers: int,
    readout_mode: str,
    readout_dim: int,
    n_classes: int,
    head_hidden_dim: int,
) -> float:
    """Rough dense statevector forward FLOPs for one sample."""
    state_dim = 2**n_qubits
    rotations = n_layers * n_qubits * 3
    entanglers = n_layers * n_qubits
    single_qubit_flops = 14 * state_dim
    two_qubit_flops = 30 * state_dim
    quantum_flops = rotations * single_qubit_flops + entanglers * two_qubit_flops

    head_flops = 0
    if readout_mode == "linear":
        head_flops = 2 * readout_dim * n_classes
    elif readout_mode == "mlp":
        hidden_dim = head_hidden_dim if head_hidden_dim > 0 else 64
        head_flops = 2 * readout_dim * hidden_dim + 2 * hidden_dim * n_classes

    return float(quantum_flops + head_flops)


def build_parameter_distribution_report(
    model: nn.Module,
    args: argparse.Namespace,
    best_val_acc: float,
    test_loss: float,
    test_acc: float,
    test_task: float,
    test_reject: float,
    hist_bins: int,
) -> dict:
    classifier = getattr(model, "classifier", None)
    return build_trainable_parameter_report(
        model=model,
        metadata={
            "script": "qslth/dense.py",
            "best_val_acc": best_val_acc,
            "test_loss": test_loss,
            "test_acc": test_acc,
            "test_task": test_task,
            "test_reject": test_reject,
            "args": vars(args),
        },
        groups={
            "quantum_weights": [model.weights],
            "classifier": [] if classifier is None else list(classifier.parameters()),
        },
        hist_bins=hist_bins,
    )


def create_quantum_device(simulator: str, n_qubits: int, dtype: torch.dtype):
    candidates = ["default.qubit"] if simulator == "auto" else [simulator]
    errors = []

    for name in candidates:
        try:
            try:
                dev = qml.device(
                    name,
                    wires=n_qubits,
                    c_dtype=complex_dtype_for(dtype),
                )
            except TypeError:
                dev = qml.device(name, wires=n_qubits)
            return dev, name
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")

    joined_errors = "\n  - ".join(errors)
    raise RuntimeError(f"Could not create a PennyLane device:\n  - {joined_errors}")


def resolve_diff_method(simulator: str, requested: str) -> str:
    if requested != "auto":
        return requested
    if simulator == "default.qubit":
        return "backprop"
    return "adjoint"


def move_batch(
    x: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    x = x.to(device=device, dtype=dtype, non_blocking=True)
    y = y.to(device=device, dtype=torch.long, non_blocking=True)
    return x, y


class DenseAmplitude10QNN(nn.Module):
    """
    Dense amplitude-encoded QNN with no data re-uploading.

    Data enters once as a normalized amplitude state of dimension 2 ** n_qubits.
    All following layers are trainable quantum layers.
    """

    def __init__(
        self,
        n_qubits: int = 10,
        n_label_qubits: int = 4,
        n_layers: int = 12,
        n_classes: int = 10,
        entangler: str = "CNOT",
        simulator: str = "auto",
        diff_method: str = "auto",
        readout_mode: str = "direct_probs",
        head_hidden_dim: int = 0,
        head_dropout: float = 0.0,
        init_range: float = 0.1,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()

        if not 1 <= n_label_qubits <= n_qubits:
            raise ValueError("n_label_qubits must be between 1 and n_qubits.")
        if 2 ** n_label_qubits < n_classes:
            raise ValueError("2 ** n_label_qubits must be >= n_classes.")
        if n_layers < 1:
            raise ValueError("n_layers must be at least 1.")
        if readout_mode not in ("direct_probs", "linear", "mlp", "qubit_marginal"):
            raise ValueError(
                "readout_mode must be one of "
                "{'direct_probs', 'linear', 'mlp', 'qubit_marginal'}."
            )
        if entangler.upper() not in ("CNOT", "CZ"):
            raise ValueError("entangler must be one of {'CNOT', 'CZ'}.")
        if head_hidden_dim < 0:
            raise ValueError("head_hidden_dim must be non-negative.")
        if not 0.0 <= head_dropout < 1.0:
            raise ValueError("head_dropout must be in [0, 1).")

        self.n_qubits = n_qubits
        self.n_label_qubits = n_label_qubits
        self.n_classes = n_classes
        self.n_layers = n_layers
        self.readout_mode = readout_mode
        self.entangler = entangler.upper()
        self.readout_dim = n_qubits if readout_mode == "qubit_marginal" else 2 ** n_label_qubits
        self.state_dim = 2 ** n_qubits
        self.output_is_log_probs = readout_mode == "direct_probs"
        self.label_wires = list(range(n_label_qubits))

        dev, self.simulator = create_quantum_device(
            simulator=simulator,
            n_qubits=n_qubits,
            dtype=dtype,
        )
        self.diff_method = resolve_diff_method(self.simulator, diff_method)

        @qml.qnode(dev, interface="torch", diff_method=self.diff_method)
        def circuit(x, weights):
            qml.StatePrep(x, wires=range(self.n_qubits), validate_norm=False)

            for layer in range(self.n_layers):
                for qubit in range(self.n_qubits):
                    qml.RZ(weights[layer, qubit, 0], wires=qubit)
                    qml.RY(weights[layer, qubit, 1], wires=qubit)
                    qml.RZ(weights[layer, qubit, 2], wires=qubit)

                for qubit in range(self.n_qubits):
                    next_qubit = (qubit + 1) % self.n_qubits
                    if self.entangler == "CZ":
                        qml.CZ(wires=[qubit, next_qubit])
                    else:
                        qml.CNOT(wires=[qubit, next_qubit])

            if self.readout_mode == "qubit_marginal":
                return [
                    qml.expval(qml.PauliZ(wires=qubit))
                    for qubit in range(self.n_qubits)
                ]

            return qml.probs(wires=self.label_wires)

        self.qnode = circuit
        self.weights = nn.Parameter(
            torch.empty(n_layers, n_qubits, 3, dtype=dtype).uniform_(
                -init_range,
                init_range,
            )
        )

        if readout_mode in ("direct_probs", "qubit_marginal"):
            self.classifier = None
        elif readout_mode == "linear":
            self.classifier = nn.Linear(self.readout_dim, n_classes, dtype=dtype)
        else:
            hidden_dim = head_hidden_dim if head_hidden_dim > 0 else 64
            self.classifier = nn.Sequential(
                nn.Linear(self.readout_dim, hidden_dim, dtype=dtype),
                nn.GELU(),
                nn.Dropout(p=head_dropout),
                nn.Linear(hidden_dim, n_classes, dtype=dtype),
            )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.ndim == 1:
            x = x.unsqueeze(0)

        readout = self.qnode(x, self.weights)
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


def nll_loss_with_smoothing(
    log_probs: torch.Tensor,
    targets: torch.Tensor,
    label_smoothing: float,
) -> torch.Tensor:
    if label_smoothing <= 0.0:
        return F.nll_loss(log_probs, targets)

    n_classes = log_probs.shape[-1]
    true_dist = torch.full_like(log_probs, label_smoothing / n_classes)
    true_dist.scatter_(
        1,
        targets.unsqueeze(1),
        1.0 - label_smoothing + label_smoothing / n_classes,
    )
    return -(true_dist * log_probs).sum(dim=1).mean()


def compute_model_loss(
    model: nn.Module,
    outputs: torch.Tensor,
    label_probs: torch.Tensor,
    targets: torch.Tensor,
    label_smoothing: float,
    reject_lambda: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if model.output_is_log_probs:
        task_loss = nll_loss_with_smoothing(outputs, targets, label_smoothing)
    else:
        task_loss = F.cross_entropy(
            outputs,
            targets,
            label_smoothing=label_smoothing,
        )

    if label_probs.shape[1] > model.n_classes:
        reject_prob = label_probs[:, model.n_classes :].sum(dim=1).mean()
    else:
        reject_prob = outputs.new_zeros(())
    loss = task_loss + reject_lambda * reject_prob
    return loss, task_loss.detach(), reject_prob.detach()


@torch.no_grad()
def evaluate(
    model: DenseAmplitude10QNN,
    loader: DataLoader,
    label_smoothing: float,
    reject_lambda: float,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[float, float, float, float]:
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
    model: DenseAmplitude10QNN,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    label_smoothing: float,
    reject_lambda: float,
    grad_clip: float,
    device: torch.device,
    dtype: torch.dtype,
    epoch: int,
    log_every: int,
    batch_checkpoint_dir: str,
    batch_checkpoint_every: int,
    batch_checkpoint_prefix: str,
    checkpoint_metadata: dict,
    effective_forward_flops_per_sample: float,
) -> Tuple[float, float, float, float]:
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

        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()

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
                    "checkpoint_kind": "batch",
                    "epoch": epoch,
                    "batch_idx": batch_idx,
                    "batches_per_epoch": len(loader),
                    "samples_seen_epoch": total,
                    "batch_loss": batch_loss,
                    "batch_acc": batch_acc,
                    "running_train_loss": running_loss,
                    "running_train_acc": running_acc,
                    "effective_forward_flops_per_sample": effective_forward_flops_per_sample,
                },
                checkpoint_path,
            )
            print(f"  [BatchCheckpoint] path={checkpoint_path}", flush=True)

        if log_every > 0 and (batch_idx % log_every == 0 or batch_idx == len(loader)):
            running_loss = float((loss_sum / total).cpu())
            running_acc = float((correct / total).cpu())
            print(
                f"  [Epoch {epoch:03d}] batch {batch_idx}/{len(loader)} "
                f"batch_loss={batch_loss:.4f}, batch_acc={batch_acc:.4f}, "
                f"train_loss={running_loss:.4f}, train_acc={running_acc:.4f}",
                flush=True,
            )

    return (
        float((loss_sum / total).cpu()),
        float((correct / total).cpu()),
        float((task_loss_sum / total).cpu()),
        float((reject_sum / total).cpu()),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a dense amplitude-encoded QNN.")
    parser.add_argument("--dataset", default="MNIST", choices=DATASET_CHOICES)

    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument("--train_per_class", type=int, default=500)
    parser.add_argument("--test_per_class", type=int, default=100)
    parser.add_argument("--val_ratio", type=float, default=0.1666666667)
    parser.add_argument("--feature_cache_dir", type=str, default="./feature_cache")
    parser.add_argument("--amplitude_transform", type=str, default="sqrt", choices=["sqrt", "raw"])

    parser.add_argument("--n_qubits", type=int, default=10)
    parser.add_argument("--n_label_qubits", type=int, default=4)
    parser.add_argument("--n_layers", type=int, default=12)
    parser.add_argument("--entangler", type=str, default="CNOT", choices=["CNOT", "CZ"])
    parser.add_argument("--init_range", type=float, default=0.1)
    parser.add_argument(
        "--simulator",
        type=str,
        default="auto",
        choices=["auto", "default.qubit", "lightning.qubit", "lightning.gpu"],
    )
    parser.add_argument(
        "--diff_method",
        type=str,
        default="auto",
        choices=["auto", "best", "backprop", "adjoint", "parameter-shift", "finite-diff"],
    )
    parser.add_argument(
        "--readout_mode",
        type=str,
        default="direct_probs",
        choices=["direct_probs", "linear", "mlp", "qubit_marginal"],
    )
    parser.add_argument("--head_hidden_dim", type=int, default=64)
    parser.add_argument("--head_dropout", type=float, default=0.0)

    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--label_smoothing", type=float, default=0.0)
    parser.add_argument("--reject_lambda", type=float, default=0.2)
    parser.add_argument("--optimizer", type=str, default="adam", choices=["adam", "adamw"])
    parser.add_argument("--scheduler", type=str, default="none", choices=["none", "cosine"])
    parser.add_argument("--scheduler_eta_min", type=float, default=0.0)
    parser.add_argument("--val_every", type=int, default=1)
    parser.add_argument("--patience", type=int, default=50)

    parser.add_argument("--dtype", type=str, default="float32", choices=["float32", "float64"])
    parser.add_argument("--torch_device", type=str, default="auto")
    parser.add_argument("--matmul_precision", type=str, default="high", choices=["highest", "high", "medium"])
    parser.add_argument("--preload_device", dest="preload_device", action="store_true", default=True)
    parser.add_argument("--no_preload_device", dest="preload_device", action="store_false")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--prefetch_factor", type=int, default=2)
    parser.add_argument("--torch_threads", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--data_seed",
        type=int,
        default=-1,
        help="Seed for MNIST subsampling/splitting and DataLoader order. -1 reuses --seed.",
    )
    parser.add_argument(
        "--model_seed",
        type=int,
        default=-1,
        help="Seed for dense quantum/classical parameter initialization. -1 reuses --seed.",
    )
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--log_every", type=int, default=0)
    parser.add_argument("--save_best_path", type=str, default="")
    parser.add_argument(
        "--save_batch_checkpoint_every",
        type=int,
        default=0,
        help=(
            "If >0, save a checkpoint after every N training batches, plus the "
            "last batch of each epoch. Useful for inspecting batch-only training progress."
        ),
    )
    parser.add_argument(
        "--save_batch_checkpoint_dir",
        type=str,
        default="",
        help=(
            "Directory for batch checkpoints. If empty and --save_batch_checkpoint_every "
            ">0, derive it from --save_best_path."
        ),
    )
    parser.add_argument(
        "--save_batch_checkpoint_prefix",
        type=str,
        default="",
        help="Filename prefix for batch checkpoints. Empty derives from --save_best_path.",
    )
    parser.add_argument(
        "--save_param_stats_path",
        type=str,
        default="auto",
        help=(
            "Path for a JSON parameter-distribution report. "
            "Use 'auto' to save next to --save_best_path, or '' to disable."
        ),
    )
    parser.add_argument("--param_hist_bins", type=int, default=60)

    args = parser.parse_args()
    if args.val_every < 1:
        raise ValueError("val_every must be at least 1.")
    if args.save_batch_checkpoint_every < 0:
        raise ValueError("--save_batch_checkpoint_every must be non-negative.")
    args.data_seed_effective = resolve_optional_seed(args.seed, args.data_seed)
    args.model_seed_effective = resolve_optional_seed(args.seed, args.model_seed)
    if args.save_batch_checkpoint_every > 0:
        if not args.save_batch_checkpoint_dir:
            if args.save_best_path:
                save_best = Path(args.save_best_path)
                args.save_batch_checkpoint_dir = str(
                    save_best.parent / f"{save_best.stem}_batch_checkpoints"
                )
            else:
                args.save_batch_checkpoint_dir = "checkpoints/dense_batch"
        if not args.save_batch_checkpoint_prefix:
            if args.save_best_path:
                args.save_batch_checkpoint_prefix = Path(args.save_best_path).stem
            else:
                args.save_batch_checkpoint_prefix = "dense_batch"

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
    train_loader, val_loader, test_loader = build_amplitude_dataloaders(
        dataset=args.dataset,
        data_root=args.data_root,
        train_per_class=train_per_class,
        test_per_class=test_per_class,
        val_ratio=args.val_ratio,
        batch_size=args.batch_size,
        seed=args.data_seed_effective,
        n_qubits=args.n_qubits,
        amplitude_transform=args.amplitude_transform,
        dtype=dtype,
        device=torch_device,
        preload_to_device=args.preload_device,
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor,
        feature_cache_dir=args.feature_cache_dir,
    )

    set_seed(args.model_seed_effective, deterministic=args.deterministic)

    model = DenseAmplitude10QNN(
        n_qubits=args.n_qubits,
        n_label_qubits=args.n_label_qubits,
        n_layers=args.n_layers,
        n_classes=10,
        entangler=args.entangler,
        simulator=args.simulator,
        diff_method=args.diff_method,
        readout_mode=args.readout_mode,
        head_hidden_dim=args.head_hidden_dim,
        head_dropout=args.head_dropout,
        init_range=args.init_range,
        dtype=dtype,
    ).to(torch_device)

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

    quantum_params = model.weights.numel()
    head_params = (
        0
        if model.classifier is None
        else sum(param.numel() for param in model.classifier.parameters())
    )
    total_params = sum(param.numel() for param in model.parameters() if param.requires_grad)
    effective_forward_flops = estimate_dense_forward_flops_per_sample(
        n_qubits=args.n_qubits,
        n_layers=args.n_layers,
        readout_mode=args.readout_mode,
        readout_dim=model.readout_dim,
        n_classes=model.n_classes,
        head_hidden_dim=args.head_hidden_dim,
    )

    print("Starting dense amplitude no-reupload training...")
    print(
        f"Train batches: {len(train_loader)} | "
        f"Val batches: {len(val_loader)} | Test batches: {len(test_loader)}"
    )
    print(
        f"Qubits: {args.n_qubits}, Label qubits: {args.n_label_qubits}, "
        f"State dim: {2 ** args.n_qubits}, Data re-uploads: 0"
    )
    print(
        f"Dense layers: {args.n_layers}, Entangler: {args.entangler}, "
        f"Readout mode: {args.readout_mode}"
    )
    print(f"Torch device: {torch_device} | dtype: {args.dtype} | preload_device: {args.preload_device}")
    if torch_device.type == "cuda":
        print(f"CUDA: {torch.cuda.get_device_name(cuda_index(torch_device))}")
    print(
        f"Seeds: seed={args.seed}, data_seed={args.data_seed_effective}, "
        f"model_seed={args.model_seed_effective}"
    )
    print(f"PennyLane simulator: {model.simulator} | diff_method: {model.diff_method}")
    print(
        f"Trainable params: {total_params} | "
        f"Dense quantum params: {quantum_params} | Head params: {head_params}"
    )
    print(
        "Effective forward FLOPs: "
        f"{effective_forward_flops:.3e}/sample, "
        f"{effective_forward_flops * args.batch_size:.3e}/batch"
    )
    if args.save_batch_checkpoint_every > 0:
        print(
            "Batch checkpoints: "
            f"every={args.save_batch_checkpoint_every}, "
            f"dir={args.save_batch_checkpoint_dir}, "
            f"prefix={args.save_batch_checkpoint_prefix}"
        )
    print(
        f"Optimizer: {args.optimizer} | LR: {args.lr} | "
        f"Scheduler: {args.scheduler} | Reject lambda: {args.reject_lambda}"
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

    test_loss, test_acc, test_task, test_reject = evaluate(
        model=model,
        loader=test_loader,
        label_smoothing=args.label_smoothing,
        reject_lambda=args.reject_lambda,
        device=torch_device,
        dtype=dtype,
    )

    if args.save_best_path:
        save_path = Path(args.save_best_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": best_state,
                "dataset": args.dataset,
                "args": vars(args),
                "best_val_acc": best_val_acc,
                "test_loss": test_loss,
                "test_acc": test_acc,
                "test_task": test_task,
                "test_reject": test_reject,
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
        with stats_path.open("w", encoding="utf-8") as fp:
            json.dump(report, fp, indent=2)

        all_stats = report["groups"]["all_trainable"]
        quantum_stats = report["groups"]["quantum_weights"]
        print(f"Saved parameter distribution report: {stats_path}")
        print(
            "Parameter stats: "
            f"all_mean={all_stats['mean']:.4e}, all_std={all_stats['std']:.4e}, "
            f"all_min={all_stats['min']:.4e}, all_max={all_stats['max']:.4e}, "
            f"quantum_std={quantum_stats['std']:.4e}"
        )

    print("=" * 80)
    print(f"Best val_acc={best_val_acc:.4f}")
    print(
        f"Test loss={test_loss:.4f}, Test acc={test_acc:.4f}, "
        f"Test task={test_task:.4f}, Test reject={test_reject:.4f}"
    )


if __name__ == "__main__":
    main()
