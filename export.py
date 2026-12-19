#!/usr/bin/env python3
"""Export a masked dense10 QNN checkpoint as an actually gate-pruned model.

The SLTH and fixed-mask FT code stores a dense weight tensor plus a binary mask.
That is mathematically equivalent to removing inactive single-qubit rotation
gates, but the QNode still calls RZ/RY/RZ with zero angles. This script converts
such checkpoints into a compact topology:

    active_indices: [n_active, 3] integer tensor of (layer, qubit, rotation)
    active_weights: [n_active] tensor used by a QNode that only emits active
                    RZ/RY gates.

Entanglers are intentionally kept unchanged.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import pennylane as qml
import torch
import torch.nn as nn

from .dense import (
    DenseAmplitude10QNN,
    create_quantum_device,
    parse_dtype,
    resolve_diff_method,
    resolve_torch_device,
)
from .edge_popup import estimate_effective_forward_flops_per_sample


def dtype_name(dtype: torch.dtype) -> str:
    if dtype == torch.float64:
        return "float64"
    return "float32"


def tensor_to_dtype(tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return tensor.detach().clone().to(dtype=dtype)


def get_state_dict(ckpt: Dict) -> Dict[str, torch.Tensor]:
    state = ckpt.get("model_state_dict")
    if not isinstance(state, dict):
        raise ValueError("Checkpoint must contain a dict 'model_state_dict'.")
    return state


def resolve_source_checkpoint_path(path_text: str | None, checkpoint_path: Path) -> Path | None:
    if not path_text:
        return None
    path = Path(path_text)
    if path.exists():
        return path
    relative = checkpoint_path.parent / path
    if relative.exists():
        return relative
    cwd_relative = Path.cwd() / path
    if cwd_relative.exists():
        return cwd_relative
    return None


def load_source_args_if_needed(ckpt: Dict, checkpoint_path: Path) -> Dict:
    args = dict(ckpt.get("args") or ckpt.get("metadata") or {})
    args.update(ckpt.get("architecture") or {})
    if all(key in args for key in ("n_qubits", "n_label_qubits", "n_layers", "entangler", "readout_mode")):
        return args

    source_path = resolve_source_checkpoint_path(ckpt.get("source_checkpoint_path"), checkpoint_path)
    if source_path is not None:
        source = torch.load(source_path, map_location="cpu", weights_only=True)
        source_args = dict(source.get("args") or source.get("metadata") or {})
        source_args.update(args)
        return source_args

    return args


def infer_arch_args(ckpt: Dict, checkpoint_path: Path, full_weights: torch.Tensor) -> Dict:
    args = load_source_args_if_needed(ckpt, checkpoint_path)
    n_layers, n_qubits, rotations = full_weights.shape
    if rotations != 3:
        raise ValueError(f"Expected weights with 3 rotations per qubit, got {tuple(full_weights.shape)}.")

    arch = {
        "n_qubits": int(args.get("n_qubits", n_qubits)),
        "n_label_qubits": int(args.get("n_label_qubits", min(4, n_qubits))),
        "n_layers": int(args.get("n_layers", n_layers)),
        "n_classes": int(args.get("n_classes", 10)),
        "entangler": str(args.get("entangler", "CNOT")),
        "simulator": str(args.get("simulator", "default.qubit")),
        "diff_method": str(args.get("diff_method", "backprop")),
        "readout_mode": str(args.get("readout_mode", "qubit_marginal")),
        "head_hidden_dim": int(args.get("head_hidden_dim", 64)),
        "head_dropout": float(args.get("head_dropout", 0.0)),
    }
    if arch["n_layers"] != n_layers or arch["n_qubits"] != n_qubits:
        raise ValueError(
            "Architecture args do not match checkpoint weights: "
            f"args n_layers/n_qubits={arch['n_layers']}/{arch['n_qubits']}, "
            f"weights={n_layers}/{n_qubits}."
        )
    return arch


def extract_full_weights_and_mask(
    ckpt: Dict,
    checkpoint_path: Path,
    *,
    allow_dense_full_mask: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, str]:
    state = get_state_dict(ckpt)

    if "weights" in state:
        source_kind = "fixed_mask_ft"
        full_weights = state["weights"].detach().clone()
    elif "fixed_weights" in state:
        source_kind = str(ckpt.get("algorithm", "slth"))
        full_weights = state["fixed_weights"].detach().clone()
    else:
        raise ValueError("Could not find 'weights' or 'fixed_weights' in model_state_dict.")

    if "train_mask" in ckpt:
        mask = ckpt["train_mask"].to(torch.bool)
    elif "hard_mask" in ckpt:
        mask = ckpt["hard_mask"].to(torch.bool)
    elif "train_mask" in state:
        mask = state["train_mask"].to(torch.bool)
    elif "active_mask" in state:
        mask = state["active_mask"].to(torch.bool)
    elif allow_dense_full_mask:
        mask = torch.ones_like(full_weights, dtype=torch.bool)
        source_kind = "dense_full"
    else:
        raise ValueError(
            "Checkpoint must contain 'hard_mask', 'train_mask', or a mask in "
            "model_state_dict. Pass --allow_dense_full_mask to export a dense "
            "checkpoint with every rotation gate active."
        )

    mask = mask.reshape_as(full_weights)
    full_weights = full_weights * mask.to(dtype=full_weights.dtype)
    return full_weights, mask, source_kind


def classifier_state_from_checkpoint(ckpt: Dict) -> Dict[str, torch.Tensor]:
    state = get_state_dict(ckpt)
    classifier_state: Dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if key.startswith("classifier.") and torch.is_tensor(value):
            classifier_state[key.removeprefix("classifier.")] = value.detach().clone()
    return classifier_state


def build_classifier(
    readout_mode: str,
    readout_dim: int,
    n_classes: int,
    head_hidden_dim: int,
    head_dropout: float,
    dtype: torch.dtype,
) -> nn.Module | None:
    if readout_mode in ("direct_probs", "qubit_marginal"):
        return None
    if readout_mode == "linear":
        return nn.Linear(readout_dim, n_classes, dtype=dtype)
    if readout_mode == "mlp":
        hidden_dim = head_hidden_dim if head_hidden_dim > 0 else 64
        return nn.Sequential(
            nn.Linear(readout_dim, hidden_dim, dtype=dtype),
            nn.GELU(),
            nn.Dropout(p=head_dropout),
            nn.Linear(hidden_dim, n_classes, dtype=dtype),
        )
    raise ValueError(f"Unsupported readout_mode: {readout_mode!r}")


class PrunedDenseAmplitude10QNN(nn.Module):
    """Dense no-reupload QNN whose inactive rotation gates are absent."""

    def __init__(
        self,
        *,
        active_indices: torch.Tensor,
        active_weights: torch.Tensor,
        n_qubits: int,
        n_label_qubits: int,
        n_layers: int,
        n_classes: int = 10,
        entangler: str = "CNOT",
        simulator: str = "default.qubit",
        diff_method: str = "backprop",
        readout_mode: str = "qubit_marginal",
        head_hidden_dim: int = 64,
        head_dropout: float = 0.0,
        classifier_state: Dict[str, torch.Tensor] | None = None,
        trainable_active_weights: bool = False,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        if active_indices.ndim != 2 or active_indices.shape[1] != 3:
            raise ValueError("active_indices must have shape [n_active, 3].")
        if active_weights.ndim != 1:
            active_weights = active_weights.flatten()
        if active_indices.shape[0] != active_weights.numel():
            raise ValueError(
                f"active_indices has {active_indices.shape[0]} rows but "
                f"active_weights has {active_weights.numel()} entries."
            )
        if entangler.upper() not in {"CNOT", "CZ"}:
            raise ValueError("entangler must be one of {'CNOT', 'CZ'}.")
        if readout_mode not in {"direct_probs", "linear", "mlp", "qubit_marginal"}:
            raise ValueError("Unsupported readout_mode.")

        self.n_qubits = int(n_qubits)
        self.n_label_qubits = int(n_label_qubits)
        self.n_layers = int(n_layers)
        self.n_classes = int(n_classes)
        self.entangler = entangler.upper()
        self.readout_mode = readout_mode
        self.readout_dim = self.n_qubits if readout_mode == "qubit_marginal" else 2**self.n_label_qubits
        self.state_dim = 2**self.n_qubits
        self.output_is_log_probs = readout_mode == "direct_probs"
        self.label_wires = list(range(self.n_label_qubits))
        self.head_hidden_dim = int(head_hidden_dim)
        self.head_dropout = float(head_dropout)

        active_indices = active_indices.detach().clone().to(dtype=torch.long)
        active_weights = active_weights.detach().clone().to(dtype=dtype).flatten()
        self.register_buffer("active_indices", active_indices)
        self.active_weights = nn.Parameter(active_weights, requires_grad=trainable_active_weights)

        active_by_layer: List[List[Tuple[int, int, int]]] = [[] for _ in range(self.n_layers)]
        for position, (layer, qubit, rotation) in enumerate(active_indices.tolist()):
            if not (0 <= layer < self.n_layers):
                raise ValueError(f"Active index layer {layer} is outside [0, {self.n_layers}).")
            if not (0 <= qubit < self.n_qubits):
                raise ValueError(f"Active index qubit {qubit} is outside [0, {self.n_qubits}).")
            if rotation not in (0, 1, 2):
                raise ValueError(f"Active index rotation {rotation} must be 0, 1, or 2.")
            active_by_layer[layer].append((qubit, rotation, position))
        self.active_by_layer = active_by_layer

        dev, self.simulator = create_quantum_device(simulator, self.n_qubits, dtype)
        self.diff_method = resolve_diff_method(self.simulator, diff_method)

        @qml.qnode(dev, interface="torch", diff_method=self.diff_method)
        def circuit(x, active_weights_param):
            qml.StatePrep(x, wires=range(self.n_qubits), validate_norm=False)

            for layer in range(self.n_layers):
                for qubit, rotation, position in self.active_by_layer[layer]:
                    angle = active_weights_param[position]
                    if rotation == 1:
                        qml.RY(angle, wires=qubit)
                    else:
                        qml.RZ(angle, wires=qubit)

                for qubit in range(self.n_qubits):
                    next_qubit = (qubit + 1) % self.n_qubits
                    if self.entangler == "CZ":
                        qml.CZ(wires=[qubit, next_qubit])
                    else:
                        qml.CNOT(wires=[qubit, next_qubit])

            if self.readout_mode == "qubit_marginal":
                return [qml.expval(qml.PauliZ(wires=qubit)) for qubit in range(self.n_qubits)]
            return qml.probs(wires=self.label_wires)

        self.qnode = circuit
        self.classifier = build_classifier(
            readout_mode=readout_mode,
            readout_dim=self.readout_dim,
            n_classes=self.n_classes,
            head_hidden_dim=self.head_hidden_dim,
            head_dropout=self.head_dropout,
            dtype=dtype,
        )
        if self.classifier is not None and classifier_state:
            self.classifier.load_state_dict(classifier_state, strict=False)

    def full_weight_tensor(self) -> torch.Tensor:
        weights = self.active_weights.new_zeros((self.n_layers, self.n_qubits, 3))
        if self.active_indices.numel() > 0:
            idx = self.active_indices.to(device=self.active_weights.device)
            weights[idx[:, 0], idx[:, 1], idx[:, 2]] = self.active_weights
        return weights

    def hard_mask(self) -> torch.Tensor:
        mask = torch.zeros((self.n_layers, self.n_qubits, 3), dtype=torch.bool)
        if self.active_indices.numel() > 0:
            idx = self.active_indices.cpu()
            mask[idx[:, 0], idx[:, 1], idx[:, 2]] = True
        return mask

    def forward(self, x: torch.Tensor):
        if x.ndim == 1:
            x = x.unsqueeze(0)

        readout = self.qnode(x, self.active_weights)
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
            normalizer = class_probs.sum(dim=1, keepdim=True).clamp_min(torch.finfo(class_probs.dtype).eps)
            log_probs = torch.log((class_probs / normalizer).clamp_min(torch.finfo(class_probs.dtype).eps))
            return log_probs, label_probs

        first_param = next(self.classifier.parameters())
        label_probs = readout.to(device=first_param.device, dtype=first_param.dtype)
        logits = self.classifier(label_probs)
        return logits, label_probs


def build_pruned_model_from_checkpoint(
    checkpoint_path: Path,
    *,
    simulator: str | None,
    diff_method: str | None,
    dtype: torch.dtype | None,
    torch_device: torch.device,
    trainable_active_weights: bool,
    allow_dense_full_mask: bool,
) -> Tuple[PrunedDenseAmplitude10QNN, Dict, Dict]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    full_weights, mask, source_kind = extract_full_weights_and_mask(
        ckpt,
        checkpoint_path,
        allow_dense_full_mask=allow_dense_full_mask,
    )
    dtype = dtype or full_weights.dtype
    full_weights = tensor_to_dtype(full_weights, dtype)
    mask = mask.to(torch.bool)
    arch = infer_arch_args(ckpt, checkpoint_path, full_weights)
    if simulator:
        arch["simulator"] = simulator
    if diff_method:
        arch["diff_method"] = diff_method

    active_indices = mask.nonzero(as_tuple=False).to(torch.long)
    active_weights = full_weights[mask].flatten()
    classifier_state = classifier_state_from_checkpoint(ckpt)

    model = PrunedDenseAmplitude10QNN(
        active_indices=active_indices,
        active_weights=active_weights,
        classifier_state=classifier_state,
        trainable_active_weights=trainable_active_weights,
        dtype=dtype,
        **arch,
    ).to(torch_device)

    metadata = {
        "format": "pruned_dense10_no_reupload_qnn_v1",
        "source_checkpoint_path": str(checkpoint_path),
        "source_kind": source_kind,
        "dataset": ckpt.get("dataset", ckpt.get("source_dataset", "MNIST")),
        "arch": arch,
        "dtype": dtype_name(dtype),
        "total_rotation_gates_original": int(mask.numel()),
        "active_rotation_gates": int(mask.sum().item()),
        "removed_rotation_gates": int(mask.numel() - mask.sum().item()),
        "entangler_gates": int(arch["n_layers"] * arch["n_qubits"]),
        "sparsity": float(1.0 - mask.float().mean().item()),
        "effective_forward_flops_per_sample": estimate_effective_forward_flops_per_sample(
            n_qubits=arch["n_qubits"],
            n_layers=arch["n_layers"],
            active_rotations=int(mask.sum().item()),
            readout_mode=arch["readout_mode"],
            readout_dim=model.readout_dim,
            n_classes=arch["n_classes"],
        ),
    }
    return model, ckpt, metadata


def copy_classifier_to_dense(reference: DenseAmplitude10QNN, classifier_state: Dict[str, torch.Tensor]) -> None:
    if reference.classifier is None or not classifier_state:
        return
    reference.classifier.load_state_dict(classifier_state, strict=False)


@torch.no_grad()
def verify_pruned_equivalence(
    pruned_model: PrunedDenseAmplitude10QNN,
    full_weights: torch.Tensor,
    classifier_state: Dict[str, torch.Tensor],
    arch: Dict,
    *,
    samples: int,
    seed: int,
    dtype: torch.dtype,
    torch_device: torch.device,
) -> Dict[str, float]:
    if samples <= 0:
        return {}

    generator = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(samples, 2 ** arch["n_qubits"], generator=generator, dtype=dtype)
    x = x / x.norm(dim=1, keepdim=True).clamp_min(torch.finfo(dtype).eps)
    x = x.to(torch_device)

    reference = DenseAmplitude10QNN(
        n_qubits=arch["n_qubits"],
        n_label_qubits=arch["n_label_qubits"],
        n_layers=arch["n_layers"],
        n_classes=arch["n_classes"],
        entangler=arch["entangler"],
        simulator=arch["simulator"],
        diff_method=arch["diff_method"],
        readout_mode=arch["readout_mode"],
        head_hidden_dim=arch["head_hidden_dim"],
        head_dropout=arch["head_dropout"],
        dtype=dtype,
    ).to(torch_device)
    reference.eval()
    pruned_model.eval()
    with torch.no_grad():
        reference.weights.copy_(full_weights.to(device=torch_device, dtype=dtype))
    copy_classifier_to_dense(reference, classifier_state)

    ref_outputs, ref_probs = reference(x)
    pruned_outputs, pruned_probs = pruned_model(x)
    return {
        "verify_samples": float(samples),
        "max_abs_output_diff": float((ref_outputs - pruned_outputs).abs().max().detach().cpu()),
        "max_abs_label_prob_diff": float((ref_probs - pruned_probs).abs().max().detach().cpu()),
        "mean_abs_output_diff": float((ref_outputs - pruned_outputs).abs().mean().detach().cpu()),
        "mean_abs_label_prob_diff": float((ref_probs - pruned_probs).abs().mean().detach().cpu()),
    }


def save_pruned_checkpoint(
    path: Path,
    model: PrunedDenseAmplitude10QNN,
    source_ckpt: Dict,
    metadata: Dict,
    verification: Dict[str, float],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    hard_mask = model.hard_mask()
    active_indices = model.active_indices.detach().cpu()
    if active_indices.numel() > 0:
        active_flat_indices = (
            active_indices[:, 0] * (model.n_qubits * 3)
            + active_indices[:, 1] * 3
            + active_indices[:, 2]
        ).to(torch.long)
    else:
        active_flat_indices = torch.empty(0, dtype=torch.long)
    payload = {
        "model_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "active_indices": active_indices,
        "active_flat_indices": active_flat_indices,
        "active_weights": model.active_weights.detach().cpu(),
        "hard_mask": hard_mask,
        "metadata": metadata,
        "verification": verification,
        "source_metrics": {
            key: source_ckpt[key]
            for key in (
                "best_val_acc",
                "val_acc",
                "test_acc",
                "test_loss",
                "auto_score",
                "iteration",
                "kept",
                "sparsity",
            )
            if key in source_ckpt
        },
    }
    torch.save(payload, path)


def load_pruned_checkpoint(
    path: str | Path,
    *,
    torch_device: str | torch.device = "cpu",
    simulator: str | None = None,
    diff_method: str | None = None,
    dtype: torch.dtype | None = None,
    trainable_active_weights: bool = False,
) -> Tuple[PrunedDenseAmplitude10QNN, Dict]:
    """Load a checkpoint produced by this script.

    ``simulator`` and ``diff_method`` can be overridden at load time, which is
    useful for running the same pruned topology under a noisy or alternative
    PennyLane device in later experiments.
    """
    path = Path(path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    metadata = dict(payload["metadata"])
    arch = dict(metadata["arch"])
    if simulator:
        arch["simulator"] = simulator
    if diff_method:
        arch["diff_method"] = diff_method
    dtype = dtype or parse_dtype(metadata.get("dtype", "float32"))
    device = torch.device(torch_device) if isinstance(torch_device, str) else torch_device

    state = payload["model_state_dict"]
    active_weights = state.get("active_weights", payload.get("active_weights"))
    if active_weights is None:
        raise ValueError("Pruned checkpoint does not contain active_weights.")

    model = PrunedDenseAmplitude10QNN(
        active_indices=payload["active_indices"],
        active_weights=active_weights,
        trainable_active_weights=trainable_active_weights,
        dtype=dtype,
        **arch,
    ).to(device)
    model.load_state_dict(state, strict=False)
    model.to(device)
    return model, payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert a masked SLTH/fixed-mask FT checkpoint into a gate-pruned QNN checkpoint."
    )
    parser.add_argument("--checkpoint_path", type=Path, required=True)
    parser.add_argument("--save_path", type=Path, required=True)
    parser.add_argument("--simulator", type=str, default="", help="Override simulator for the exported pruned model.")
    parser.add_argument("--diff_method", type=str, default="", help="Override diff_method for the exported pruned model.")
    parser.add_argument("--dtype", type=str, default="", choices=["", "float32", "float64"])
    parser.add_argument("--torch_device", type=str, default="cpu")
    parser.add_argument("--trainable_active_weights", action="store_true")
    parser.add_argument(
        "--allow_dense_full_mask",
        action="store_true",
        help="Allow exporting a dense checkpoint by treating every rotation gate as active.",
    )
    parser.add_argument("--verify_samples", type=int, default=4)
    parser.add_argument("--verify_seed", type=int, default=1234)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    torch_device = resolve_torch_device(args.torch_device)
    dtype = parse_dtype(args.dtype) if args.dtype else None

    model, source_ckpt, metadata = build_pruned_model_from_checkpoint(
        args.checkpoint_path,
        simulator=args.simulator or None,
        diff_method=args.diff_method or None,
        dtype=dtype,
        torch_device=torch_device,
        trainable_active_weights=args.trainable_active_weights,
        allow_dense_full_mask=args.allow_dense_full_mask,
    )

    full_weights, _mask, _source_kind = extract_full_weights_and_mask(
        source_ckpt,
        args.checkpoint_path,
        allow_dense_full_mask=args.allow_dense_full_mask,
    )
    dtype = parse_dtype(metadata["dtype"])
    full_weights = tensor_to_dtype(full_weights, dtype)
    classifier_state = classifier_state_from_checkpoint(source_ckpt)
    verification = verify_pruned_equivalence(
        model,
        full_weights,
        classifier_state,
        metadata["arch"],
        samples=args.verify_samples,
        seed=args.verify_seed,
        dtype=dtype,
        torch_device=torch_device,
    )
    metadata["verification"] = verification
    save_pruned_checkpoint(args.save_path, model, source_ckpt, metadata, verification)

    print(f"Loaded: {args.checkpoint_path}")
    print(
        "Pruned rotations: "
        f"active={metadata['active_rotation_gates']}/"
        f"{metadata['total_rotation_gates_original']} "
        f"(removed={metadata['removed_rotation_gates']}, sparsity={metadata['sparsity']:.4f})"
    )
    print(f"Entanglers kept: {metadata['entangler_gates']}")
    print(f"Effective forward FLOPs/sample: {metadata['effective_forward_flops_per_sample']:.3e}")
    if verification:
        print(
            "Equivalence check: "
            f"max_output_diff={verification['max_abs_output_diff']:.3e}, "
            f"max_label_prob_diff={verification['max_abs_label_prob_diff']:.3e}"
        )
    print(f"Saved pruned checkpoint: {args.save_path}")


if __name__ == "__main__":
    main()
