"""Frozen random circuits with learnable gate scores and top-k masks."""

import math
from typing import List, Tuple

import pennylane as qml
import torch
import torch.nn as nn

from .dense import create_quantum_device, resolve_diff_method


FIXED_INIT_METHODS = (
    "uniform",
    "normal",
    "trunc_normal",
    "xavier_uniform",
    "xavier_normal",
    "kaiming_uniform",
    "kaiming_normal",
    "he_uniform",
    "he_normal",
)

SCORE_INIT_METHODS = (
    "uniform",
    "kaiming",
    "he",
)


def initialize_fixed_weights_(
    tensor: torch.Tensor,
    init_method: str,
    init_range: float,
    init_std: float,
    init_clip: float,
) -> None:
    if init_method == "uniform":
        tensor.uniform_(-init_range, init_range)
        return

    if init_method == "normal":
        tensor.normal_(mean=0.0, std=init_std)
    elif init_method == "trunc_normal":
        trunc_bound = init_clip if init_clip > 0.0 else init_range
        nn.init.trunc_normal_(tensor, mean=0.0, std=init_std, a=-trunc_bound, b=trunc_bound)
        return
    else:
        flat = tensor.view(-1, tensor.shape[-1])
        if init_method == "xavier_uniform":
            nn.init.xavier_uniform_(flat)
        elif init_method == "xavier_normal":
            nn.init.xavier_normal_(flat)
        elif init_method in ("kaiming_uniform", "he_uniform"):
            nn.init.kaiming_uniform_(flat, a=math.sqrt(5))
        elif init_method in ("kaiming_normal", "he_normal"):
            nn.init.kaiming_normal_(flat, a=math.sqrt(5))
        else:
            raise ValueError(f"Unsupported init_method {init_method!r}.")

    if init_clip > 0.0:
        tensor.clamp_(min=-init_clip, max=init_clip)


def describe_fixed_init(
    init_method: str,
    init_range: float,
    init_std: float,
    init_clip: float,
) -> str:
    if init_method == "uniform":
        return f"uniform(range={init_range})"
    if init_method == "normal":
        clip_description = "none" if init_clip <= 0.0 else str(init_clip)
        return f"normal(std={init_std}, clip={clip_description})"
    if init_method == "trunc_normal":
        trunc_bound = init_clip if init_clip > 0.0 else init_range
        return f"trunc_normal(std={init_std}, bound={trunc_bound})"
    clip_description = "none" if init_clip <= 0.0 else str(init_clip)
    return f"{init_method}(clip={clip_description})"


def ste_threshold_mask(scores: torch.Tensor, threshold: torch.Tensor) -> torch.Tensor:
    hard_mask = (scores >= threshold).to(dtype=scores.dtype)
    return hard_mask.detach() - scores.detach() + scores


def ste_topk_mask(scores: torch.Tensor, keep_ratio: float) -> torch.Tensor:
    flat = scores.flatten()
    keep = max(1, min(flat.numel(), int(round(flat.numel() * keep_ratio))))
    threshold = torch.topk(flat, keep, sorted=True).values[-1]
    return ste_threshold_mask(scores, threshold)


def hard_topk_mask(scores: torch.Tensor, keep_ratio: float) -> torch.Tensor:
    flat = scores.flatten()
    keep = max(1, min(flat.numel(), int(round(flat.numel() * keep_ratio))))
    threshold = torch.topk(flat, keep, sorted=True).values[-1]
    return scores >= threshold


def estimate_effective_forward_flops_per_sample(
    n_qubits: int,
    n_layers: int,
    active_rotations: int,
    readout_mode: str,
    readout_dim: int,
    n_classes: int,
) -> float:
    """Rough statevector forward FLOPs using only active rotation gates."""
    state_dim = 2**n_qubits
    single_qubit_flops = 14 * state_dim
    two_qubit_flops = 30 * state_dim
    entanglers = n_layers * n_qubits
    quantum_flops = active_rotations * single_qubit_flops + entanglers * two_qubit_flops
    head_flops = 0
    if readout_mode == "linear":
        head_flops = 2 * readout_dim * n_classes
    return float(quantum_flops + head_flops)


def parse_entropy_wires(spec: str, n_qubits: int) -> List[int]:
    wires = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        wire = int(item)
        if wire < 0 or wire >= n_qubits:
            raise ValueError(f"Entropy wire {wire} is outside [0, {n_qubits - 1}].")
        if wire in wires:
            raise ValueError(f"Duplicate entropy wire: {wire}.")
        wires.append(wire)
    if not wires:
        raise ValueError("--entropy_wires must contain at least one wire.")
    return wires


class EdgePopupDenseAmplitude10QNN(nn.Module):
    """
    SLTH / edge-popup version of qslth/dense.py.

    Data enters once as a 2 ** n_qubits-dimensional amplitude state. Quantum weights are
    fixed random values, and only score tensors are optimized. The forward pass
    keeps the top (1 - target_sparsity) scores with a straight-through mask.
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
        target_sparsity: float = 0.5,
        sparsity_scope: str = "global",
        init_method: str = "uniform",
        init_range: float = 0.1,
        init_std: float = 0.1,
        init_clip: float = 0.0,
        score_init_range: float = 1e-3,
        score_init_method: str = "kaiming",
        entropy_wires: List[int] | None = None,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()

        if not 1 <= n_label_qubits <= n_qubits:
            raise ValueError("n_label_qubits must be between 1 and n_qubits.")
        if 2 ** n_label_qubits < n_classes:
            raise ValueError("2 ** n_label_qubits must be >= n_classes.")
        if n_layers < 1:
            raise ValueError("n_layers must be at least 1.")
        if entangler.upper() not in ("CNOT", "CZ"):
            raise ValueError("entangler must be one of {'CNOT', 'CZ'}.")
        if readout_mode not in ("direct_probs", "linear", "qubit_marginal"):
            raise ValueError(
                "readout_mode must be one of {'direct_probs', 'linear', 'qubit_marginal'}."
            )
        if not 0.0 <= target_sparsity < 1.0:
            raise ValueError("target_sparsity must be in [0, 1).")
        if sparsity_scope not in ("global", "layer"):
            raise ValueError("sparsity_scope must be one of {'global', 'layer'}.")
        if init_method not in FIXED_INIT_METHODS:
            raise ValueError(f"init_method must be one of {FIXED_INIT_METHODS}.")
        if init_range <= 0.0:
            raise ValueError("init_range must be positive.")
        if init_std <= 0.0:
            raise ValueError("init_std must be positive.")
        if init_clip < 0.0:
            raise ValueError("init_clip must be non-negative.")
        if score_init_method not in SCORE_INIT_METHODS:
            raise ValueError(f"score_init_method must be one of {SCORE_INIT_METHODS}.")

        self.n_qubits = n_qubits
        self.n_label_qubits = n_label_qubits
        self.n_classes = n_classes
        self.n_layers = n_layers
        self.entangler = entangler.upper()
        self.readout_mode = readout_mode
        self.readout_dim = n_qubits if readout_mode == "qubit_marginal" else 2 ** n_label_qubits
        self.state_dim = 2 ** n_qubits
        self.label_wires = list(range(n_label_qubits))
        self.target_sparsity = target_sparsity
        self.keep_ratio = 1.0 - target_sparsity
        self.sparsity_scope = sparsity_scope
        self.init_method = init_method
        self.init_range = init_range
        self.init_std = init_std
        self.init_clip = init_clip
        self.output_is_log_probs = readout_mode == "direct_probs"
        self.entropy_wires = list(entropy_wires) if entropy_wires is not None else [0, 1]
        if len(self.entropy_wires) >= n_qubits:
            raise ValueError("Entropy wires must be a proper subsystem, not all qubits.")
        self.max_entropy = float(min(len(self.entropy_wires), n_qubits - len(self.entropy_wires)))
        for wire in self.entropy_wires:
            if wire < 0 or wire >= n_qubits:
                raise ValueError(f"Entropy wire {wire} is outside [0, {n_qubits - 1}].")

        dev, self.simulator = create_quantum_device(
            simulator=simulator,
            n_qubits=n_qubits,
            dtype=dtype,
        )
        self.diff_method = resolve_diff_method(self.simulator, diff_method)

        @qml.qnode(dev, interface="torch", diff_method=self.diff_method)
        def circuit(x, masked_weights):
            qml.StatePrep(x, wires=range(self.n_qubits), validate_norm=False)

            for layer in range(self.n_layers):
                for qubit in range(self.n_qubits):
                    qml.RZ(masked_weights[layer, qubit, 0], wires=qubit)
                    qml.RY(masked_weights[layer, qubit, 1], wires=qubit)
                    qml.RZ(masked_weights[layer, qubit, 2], wires=qubit)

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

        @qml.qnode(dev, interface="torch", diff_method=self.diff_method)
        def entropy_circuit(x, masked_weights):
            qml.StatePrep(x, wires=range(self.n_qubits), validate_norm=False)

            for layer in range(self.n_layers):
                for qubit in range(self.n_qubits):
                    qml.RZ(masked_weights[layer, qubit, 0], wires=qubit)
                    qml.RY(masked_weights[layer, qubit, 1], wires=qubit)
                    qml.RZ(masked_weights[layer, qubit, 2], wires=qubit)

                for qubit in range(self.n_qubits):
                    next_qubit = (qubit + 1) % self.n_qubits
                    if self.entangler == "CZ":
                        qml.CZ(wires=[qubit, next_qubit])
                    else:
                        qml.CNOT(wires=[qubit, next_qubit])

            return qml.vn_entropy(wires=self.entropy_wires, log_base=2)

        self.qnode = circuit
        self.entropy_qnode = entropy_circuit
        fixed_weights = torch.empty(n_layers, n_qubits, 3, dtype=dtype)
        initialize_fixed_weights_(
            tensor=fixed_weights,
            init_method=init_method,
            init_range=init_range,
            init_std=init_std,
            init_clip=init_clip,
        )
        self.register_buffer("fixed_weights", fixed_weights)

        score_weights = torch.empty_like(fixed_weights)
        if score_init_method in ("kaiming", "he"):
            nn.init.kaiming_uniform_(score_weights, a=math.sqrt(5))
        else:
            nn.init.uniform_(score_weights, -score_init_range, score_init_range)
        self.score_weights = nn.Parameter(score_weights)

        if readout_mode == "linear":
            self.classifier = nn.Linear(self.readout_dim, n_classes, dtype=dtype)
        else:
            self.classifier = None

    def score_tensors(self) -> List[torch.Tensor]:
        return [self.score_weights]

    def classifier_tensors(self) -> List[torch.Tensor]:
        if self.classifier is None:
            return []
        return [param for param in self.classifier.parameters() if param.requires_grad]

    def optim_tensors(self) -> List[torch.Tensor]:
        return self.score_tensors() + self.classifier_tensors()

    def fixed_total_param_count(self) -> int:
        return self.fixed_weights.numel()

    def prunable_param_count(self) -> int:
        return self.score_weights.numel()

    def layer_masks(self, hard: bool = False) -> List[torch.Tensor]:
        masks = []
        for layer_scores in self.score_weights:
            if hard:
                masks.append(hard_topk_mask(layer_scores, self.keep_ratio))
            else:
                masks.append(ste_topk_mask(layer_scores, self.keep_ratio))
        return masks

    def global_mask(self, hard: bool = False) -> torch.Tensor:
        if hard:
            return hard_topk_mask(self.score_weights, self.keep_ratio)
        return ste_topk_mask(self.score_weights, self.keep_ratio)

    def masks(self) -> torch.Tensor:
        if self.sparsity_scope == "layer":
            return torch.stack(self.layer_masks(hard=False), dim=0)
        return self.global_mask(hard=False)

    @torch.no_grad()
    def hard_masks(self) -> List[torch.Tensor]:
        if self.sparsity_scope == "layer":
            return self.layer_masks(hard=True)
        return [self.global_mask(hard=True)]

    @torch.no_grad()
    def hard_mask_stats(self) -> Tuple[int, int, float]:
        hard_masks = self.hard_masks()
        kept = sum(int(mask.sum().item()) for mask in hard_masks)
        total = sum(mask.numel() for mask in hard_masks)
        sparsity = 1.0 - kept / total
        return kept, total, sparsity

    def masked_weights(self) -> torch.Tensor:
        return self.fixed_weights * self.masks()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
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

        if self.readout_mode == "linear":
            first_param = next(self.classifier.parameters())
            label_probs = readout.to(device=first_param.device, dtype=first_param.dtype)
            logits = self.classifier(label_probs)
            return logits, label_probs

        label_probs = readout
        class_probs = label_probs[:, : self.n_classes]
        normalizer = class_probs.sum(dim=1, keepdim=True).clamp_min(
            torch.finfo(class_probs.dtype).eps
        )
        log_probs = torch.log(
            (class_probs / normalizer).clamp_min(torch.finfo(class_probs.dtype).eps)
        )
        return log_probs, label_probs

    def entanglement_entropy(self, x: torch.Tensor, samples: int) -> torch.Tensor:
        if samples <= 0:
            return x.new_zeros(())
        if x.ndim == 1:
            x = x.unsqueeze(0)

        num_samples = min(samples, x.size(0))
        if num_samples <= 0:
            return x.new_zeros(())

        if num_samples < x.size(0):
            indices = torch.randperm(x.size(0), device=x.device)[:num_samples]
            sampled_x = x.index_select(0, indices)
        else:
            sampled_x = x

        masked_weights = self.masked_weights()
        entropy_values = self.entropy_qnode(sampled_x, masked_weights)
        if entropy_values.ndim == 0:
            return entropy_values
        return entropy_values.mean()
