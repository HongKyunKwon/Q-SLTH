#!/usr/bin/env python3
"""Compare masked vs actually gate-pruned QNNs under PennyLane noise.

The masked SLTH model keeps every rotation operation in the QNode and sets
inactive angles to zero. The exported pruned model omits inactive rotations.
Those two circuits are equivalent without noise, but can differ once noise is
inserted after gate applications because a zero-angle gate can still consume a
noisy operation. The default applies noise after each rotation. Use
``--noise_granularity layer`` for a faster layer-level approximation.
Supported noise model names include depolarizing, decoherence, amplitude-only
damping, phase-only damping, bit/phase flip, and a depolarizing-entangler
stress test.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import multiprocessing as mp
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import pennylane as qml
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from .data import build_amplitude_dataloaders
from .dense import (
    move_batch,
    parse_dtype,
    resolve_optional_seed,
    set_seed,
)
from .edge_popup import estimate_effective_forward_flops_per_sample
from .export import (
    build_classifier,
    classifier_state_from_checkpoint,
    extract_full_weights_and_mask,
)


@dataclass(frozen=True)
class NoiseConfig:
    model: str
    depol_p: float = 0.0
    amp_gamma: float = 0.0
    phase_gamma: float = 0.0
    flip_p: float = 0.0
    noise_on_rotations: bool = True
    noise_on_entanglers: bool = False
    noise_granularity: str = "layer"

    def site_suffix(self) -> str:
        if self.noise_on_rotations and self.noise_on_entanglers:
            return "_rot_ent"
        if self.noise_on_entanglers:
            return "_ent"
        if not self.noise_on_rotations:
            return "_no_rot"
        return ""

    def label(self) -> str:
        if self.model == "none":
            return "none"
        if self.model == "depolarizing":
            return f"depolarizing_p{self.depol_p:g}{self.site_suffix()}"
        if self.model == "amplitude_damping":
            return f"amplitude_damping_gamma{self.amp_gamma:g}{self.site_suffix()}"
        if self.model == "phase_damping":
            return f"phase_damping_gamma{self.phase_gamma:g}{self.site_suffix()}"
        if self.model == "bit_flip":
            return f"bit_flip_p{self.flip_p:g}{self.site_suffix()}"
        if self.model == "phase_flip":
            return f"phase_flip_p{self.flip_p:g}{self.site_suffix()}"
        return f"decoherence_amp{self.amp_gamma:g}_phase{self.phase_gamma:g}{self.site_suffix()}"


@dataclass
class PreparedNoiseEvaluation:
    dataset: str
    pruned_path: Path
    arch: Dict
    active_indices: torch.Tensor
    active_weights: torch.Tensor
    hard_mask: torch.Tensor
    full_weights: torch.Tensor | None
    classifier_state: Dict[str, torch.Tensor]
    source_path: Path | None
    loader: DataLoader
    selected_samples: int
    total_rotations: int
    active_rotations: int
    removed_rotations: int
    sparsity: float
    masked_forward_flops: float
    pruned_forward_flops: float


def check_probability(name: str, value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value}.")


def parse_float_list(spec: str) -> List[float]:
    values = [float(item.strip()) for item in spec.split(",") if item.strip()]
    if not values:
        raise ValueError("Expected at least one float value.")
    return values


def parse_noise_models(spec: str) -> List[str]:
    models = [item.strip() for item in spec.split(",") if item.strip()]
    valid = {
        "none",
        "depolarizing",
        "depolarizing_entanglers",
        "decoherence",
        "amplitude_damping",
        "phase_damping",
        "bit_flip",
        "phase_flip",
    }
    invalid = [model for model in models if model not in valid]
    if invalid:
        raise ValueError(f"Unsupported noise model(s): {invalid}. Valid values: {sorted(valid)}.")
    return models


def expand_pair(left: List[float], right: List[float], left_name: str, right_name: str) -> Iterable[Tuple[float, float]]:
    count = max(len(left), len(right))
    if len(left) not in {1, count}:
        raise ValueError(f"{left_name} must have length 1 or match {right_name}.")
    if len(right) not in {1, count}:
        raise ValueError(f"{right_name} must have length 1 or match {left_name}.")
    for idx in range(count):
        yield left[idx if len(left) > 1 else 0], right[idx if len(right) > 1 else 0]


def build_noise_configs(args: argparse.Namespace) -> List[NoiseConfig]:
    configs: List[NoiseConfig] = []
    noise_models = parse_noise_models(args.noise_models)
    depol_values = parse_float_list(args.depol_p)
    amp_values = parse_float_list(args.amp_gamma)
    phase_values = parse_float_list(args.phase_gamma)
    flip_values = parse_float_list(args.flip_p)

    for model in noise_models:
        if model == "none":
            configs.append(
                NoiseConfig(
                    model="none",
                    noise_on_rotations=args.noise_on_rotations,
                    noise_on_entanglers=args.noise_on_entanglers,
                    noise_granularity=args.noise_granularity,
                )
            )
        elif model in {"depolarizing", "depolarizing_entanglers"}:
            for depol_p in depol_values:
                check_probability("--depol_p", depol_p)
                configs.append(
                    NoiseConfig(
                        model="depolarizing",
                        depol_p=depol_p,
                        noise_on_rotations=True if model == "depolarizing_entanglers" else args.noise_on_rotations,
                        noise_on_entanglers=True if model == "depolarizing_entanglers" else args.noise_on_entanglers,
                        noise_granularity=args.noise_granularity,
                    )
                )
        elif model == "decoherence":
            for amp_gamma, phase_gamma in expand_pair(
                amp_values,
                phase_values,
                "--amp_gamma",
                "--phase_gamma",
            ):
                check_probability("--amp_gamma", amp_gamma)
                check_probability("--phase_gamma", phase_gamma)
                configs.append(
                    NoiseConfig(
                        model="decoherence",
                        amp_gamma=amp_gamma,
                        phase_gamma=phase_gamma,
                        noise_on_rotations=args.noise_on_rotations,
                        noise_on_entanglers=args.noise_on_entanglers,
                        noise_granularity=args.noise_granularity,
                    )
                )
        elif model == "amplitude_damping":
            for amp_gamma in amp_values:
                check_probability("--amp_gamma", amp_gamma)
                configs.append(
                    NoiseConfig(
                        model="amplitude_damping",
                        amp_gamma=amp_gamma,
                        phase_gamma=0.0,
                        noise_on_rotations=args.noise_on_rotations,
                        noise_on_entanglers=args.noise_on_entanglers,
                        noise_granularity=args.noise_granularity,
                    )
                )
        elif model == "phase_damping":
            for phase_gamma in phase_values:
                check_probability("--phase_gamma", phase_gamma)
                configs.append(
                    NoiseConfig(
                        model="phase_damping",
                        amp_gamma=0.0,
                        phase_gamma=phase_gamma,
                        noise_on_rotations=args.noise_on_rotations,
                        noise_on_entanglers=args.noise_on_entanglers,
                        noise_granularity=args.noise_granularity,
                    )
                )
        elif model in {"bit_flip", "phase_flip"}:
            for flip_p in flip_values:
                check_probability("--flip_p", flip_p)
                configs.append(
                    NoiseConfig(
                        model=model,
                        flip_p=flip_p,
                        noise_on_rotations=args.noise_on_rotations,
                        noise_on_entanglers=args.noise_on_entanglers,
                        noise_granularity=args.noise_granularity,
                    )
                )
    return configs


def repeated_depolarizing_probability(p: float, repeat_count: int) -> float:
    if repeat_count <= 0 or p <= 0.0:
        return 0.0
    # PennyLane's one-qubit depolarizing channel scales Bloch vectors by
    # (1 - 4p/3). Repeating the channel m times gives the effective p below.
    scale = (1.0 - 4.0 * p / 3.0) ** repeat_count
    return max(0.0, min(1.0, 0.75 * (1.0 - scale)))


def repeated_damping_probability(gamma: float, repeat_count: int) -> float:
    if repeat_count <= 0 or gamma <= 0.0:
        return 0.0
    return max(0.0, min(1.0, 1.0 - (1.0 - gamma) ** repeat_count))


def repeated_flip_probability(p: float, repeat_count: int) -> float:
    if repeat_count <= 0 or p <= 0.0:
        return 0.0
    # Repeated Pauli flip channels compose as parity of an odd number of flips.
    return max(0.0, min(1.0, 0.5 * (1.0 - (1.0 - 2.0 * p) ** repeat_count)))


def apply_single_qubit_noise(noise: NoiseConfig, wire: int) -> None:
    if noise.model == "none":
        return
    if noise.model == "depolarizing":
        if noise.depol_p > 0.0:
            qml.DepolarizingChannel(noise.depol_p, wires=wire)
        return
    if noise.model == "bit_flip":
        if noise.flip_p > 0.0:
            qml.BitFlip(noise.flip_p, wires=wire)
        return
    if noise.model == "phase_flip":
        if noise.flip_p > 0.0:
            qml.PhaseFlip(noise.flip_p, wires=wire)
        return
    if noise.amp_gamma > 0.0:
        qml.AmplitudeDamping(noise.amp_gamma, wires=wire)
    if noise.phase_gamma > 0.0:
        qml.PhaseDamping(noise.phase_gamma, wires=wire)


def apply_repeated_single_qubit_noise(noise: NoiseConfig, wire: int, repeat_count: int) -> None:
    if repeat_count <= 0 or noise.model == "none":
        return
    if noise.model == "depolarizing":
        p_eff = repeated_depolarizing_probability(noise.depol_p, repeat_count)
        if p_eff > 0.0:
            qml.DepolarizingChannel(p_eff, wires=wire)
        return
    if noise.model == "bit_flip":
        p_eff = repeated_flip_probability(noise.flip_p, repeat_count)
        if p_eff > 0.0:
            qml.BitFlip(p_eff, wires=wire)
        return
    if noise.model == "phase_flip":
        p_eff = repeated_flip_probability(noise.flip_p, repeat_count)
        if p_eff > 0.0:
            qml.PhaseFlip(p_eff, wires=wire)
        return
    amp_eff = repeated_damping_probability(noise.amp_gamma, repeat_count)
    phase_eff = repeated_damping_probability(noise.phase_gamma, repeat_count)
    if amp_eff > 0.0:
        qml.AmplitudeDamping(amp_eff, wires=wire)
    if phase_eff > 0.0:
        qml.PhaseDamping(phase_eff, wires=wire)


def load_pruned_payload(path: Path, dtype: torch.dtype) -> Tuple[Dict, Dict, torch.Tensor, torch.Tensor, torch.Tensor]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    metadata = dict(payload.get("metadata") or {})
    arch = dict(metadata.get("arch") or {})
    required = {"n_qubits", "n_label_qubits", "n_layers", "n_classes", "entangler", "readout_mode"}
    missing = sorted(required - set(arch))
    if missing:
        raise ValueError(f"Pruned checkpoint metadata.arch is missing: {missing}.")

    active_indices = payload.get("active_indices")
    active_weights = payload.get("active_weights")
    hard_mask = payload.get("hard_mask")
    if not torch.is_tensor(active_indices) or not torch.is_tensor(active_weights) or not torch.is_tensor(hard_mask):
        raise ValueError("Pruned checkpoint must contain active_indices, active_weights, and hard_mask tensors.")

    active_indices = active_indices.detach().clone().to(dtype=torch.long)
    active_weights = active_weights.detach().clone().to(dtype=dtype).flatten()
    hard_mask = hard_mask.detach().clone().to(dtype=torch.bool)
    return payload, arch, active_indices, active_weights, hard_mask


def resolve_checkpoint_path(path_text: str | None, anchor: Path | None = None) -> Path | None:
    if not path_text:
        return None
    candidates = [Path(path_text)]
    if anchor is not None:
        candidates.append(anchor.parent / path_text)
    candidates.append(Path.cwd() / path_text)
    for path in candidates:
        if path.exists():
            return path
    return None


def classifier_state_from_pruned_payload(payload: Dict) -> Dict[str, torch.Tensor]:
    state = payload.get("model_state_dict") or {}
    classifier_state: Dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if key.startswith("classifier.") and torch.is_tensor(value):
            classifier_state[key.removeprefix("classifier.")] = value.detach().clone()
    return classifier_state


def load_masked_reference(
    *,
    pruned_payload: Dict,
    pruned_path: Path,
    masked_checkpoint_path: str,
    active_indices: torch.Tensor,
    active_weights: torch.Tensor,
    hard_mask: torch.Tensor,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict, Path | None]:
    metadata = dict(pruned_payload.get("metadata") or {})
    source_text = masked_checkpoint_path or metadata.get("source_checkpoint_path")
    source_path = resolve_checkpoint_path(source_text, anchor=pruned_path)

    if source_path is not None:
        source_ckpt = torch.load(source_path, map_location="cpu", weights_only=True)
        full_weights, source_mask, _source_kind = extract_full_weights_and_mask(
            source_ckpt, source_path, allow_dense_full_mask=metadata.get("source_kind") == "dense_full"
        )
        classifier_state = classifier_state_from_checkpoint(source_ckpt)
        source_args = dict(source_ckpt.get("args") or source_ckpt.get("metadata") or {})
        if source_mask.reshape_as(full_weights).sum().item() != hard_mask.sum().item():
            print(
                "Warning: source mask active count differs from pruned hard_mask; "
                "using source checkpoint mask for the masked reference.",
                flush=True,
            )
        return full_weights.to(dtype=dtype), classifier_state, source_args, source_path

    full_weights = torch.zeros_like(hard_mask, dtype=dtype)
    if active_indices.numel() > 0:
        full_weights[active_indices[:, 0], active_indices[:, 1], active_indices[:, 2]] = active_weights
    return full_weights, classifier_state_from_pruned_payload(pruned_payload), {}, None


class NoisyMaskedDenseAmplitude10QNN(nn.Module):
    """Masked circuit that still emits all rotation gates, including zero gates."""

    def __init__(
        self,
        *,
        full_weights: torch.Tensor,
        arch: Dict,
        classifier_state: Dict[str, torch.Tensor],
        noise: NoiseConfig,
        diff_method: str,
        qnode_interface: str | None,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.n_qubits = int(arch["n_qubits"])
        self.n_label_qubits = int(arch["n_label_qubits"])
        self.n_layers = int(arch["n_layers"])
        self.n_classes = int(arch.get("n_classes", 10))
        self.entangler = str(arch.get("entangler", "CNOT")).upper()
        self.readout_mode = str(arch.get("readout_mode", "qubit_marginal"))
        self.head_hidden_dim = int(arch.get("head_hidden_dim", 64))
        self.head_dropout = float(arch.get("head_dropout", 0.0))
        self.readout_dim = self.n_qubits if self.readout_mode == "qubit_marginal" else 2**self.n_label_qubits
        self.output_is_log_probs = self.readout_mode == "direct_probs"
        self.label_wires = list(range(self.n_label_qubits))
        self.noise = noise
        self.register_buffer("weights", full_weights.detach().clone().to(dtype=dtype))

        dev = qml.device("default.mixed", wires=self.n_qubits)

        @qml.qnode(dev, interface=qnode_interface, diff_method=diff_method)
        def circuit(x, weights):
            qml.StatePrep(x, wires=range(self.n_qubits), validate_norm=False)
            for layer in range(self.n_layers):
                for qubit in range(self.n_qubits):
                    qml.RZ(weights[layer, qubit, 0], wires=qubit)
                    if self.noise.noise_on_rotations and self.noise.noise_granularity == "gate":
                        apply_single_qubit_noise(self.noise, qubit)
                    qml.RY(weights[layer, qubit, 1], wires=qubit)
                    if self.noise.noise_on_rotations and self.noise.noise_granularity == "gate":
                        apply_single_qubit_noise(self.noise, qubit)
                    qml.RZ(weights[layer, qubit, 2], wires=qubit)
                    if self.noise.noise_on_rotations and self.noise.noise_granularity == "gate":
                        apply_single_qubit_noise(self.noise, qubit)
                    if self.noise.noise_on_rotations and self.noise.noise_granularity == "layer":
                        apply_repeated_single_qubit_noise(self.noise, qubit, repeat_count=3)

                for qubit in range(self.n_qubits):
                    next_qubit = (qubit + 1) % self.n_qubits
                    if self.entangler == "CZ":
                        qml.CZ(wires=[qubit, next_qubit])
                    else:
                        qml.CNOT(wires=[qubit, next_qubit])
                    if self.noise.noise_on_entanglers:
                        apply_single_qubit_noise(self.noise, qubit)
                        apply_single_qubit_noise(self.noise, next_qubit)

            if self.readout_mode == "qubit_marginal":
                return [qml.expval(qml.PauliZ(wires=qubit)) for qubit in range(self.n_qubits)]
            return qml.probs(wires=self.label_wires)

        self.qnode = circuit
        self.classifier = build_classifier(
            readout_mode=self.readout_mode,
            readout_dim=self.readout_dim,
            n_classes=self.n_classes,
            head_hidden_dim=self.head_hidden_dim,
            head_dropout=self.head_dropout,
            dtype=dtype,
        )
        if self.classifier is not None and classifier_state:
            self.classifier.load_state_dict(classifier_state, strict=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return finalize_readout(self, self.qnode(x, self.weights))


class NoisyPrunedDenseAmplitude10QNN(nn.Module):
    """Pruned circuit that omits inactive rotation gates entirely."""

    def __init__(
        self,
        *,
        active_indices: torch.Tensor,
        active_weights: torch.Tensor,
        arch: Dict,
        classifier_state: Dict[str, torch.Tensor],
        noise: NoiseConfig,
        diff_method: str,
        qnode_interface: str | None,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.n_qubits = int(arch["n_qubits"])
        self.n_label_qubits = int(arch["n_label_qubits"])
        self.n_layers = int(arch["n_layers"])
        self.n_classes = int(arch.get("n_classes", 10))
        self.entangler = str(arch.get("entangler", "CNOT")).upper()
        self.readout_mode = str(arch.get("readout_mode", "qubit_marginal"))
        self.head_hidden_dim = int(arch.get("head_hidden_dim", 64))
        self.head_dropout = float(arch.get("head_dropout", 0.0))
        self.readout_dim = self.n_qubits if self.readout_mode == "qubit_marginal" else 2**self.n_label_qubits
        self.output_is_log_probs = self.readout_mode == "direct_probs"
        self.label_wires = list(range(self.n_label_qubits))
        self.noise = noise

        active_indices = active_indices.detach().clone().to(dtype=torch.long)
        active_weights = active_weights.detach().clone().to(dtype=dtype).flatten()
        self.register_buffer("active_indices", active_indices)
        self.register_buffer("active_weights", active_weights)

        active_by_layer: List[List[Tuple[int, int, int]]] = [[] for _ in range(self.n_layers)]
        rotation_counts = [[0 for _ in range(self.n_qubits)] for _ in range(self.n_layers)]
        for position, (layer, qubit, rotation) in enumerate(active_indices.tolist()):
            active_by_layer[layer].append((qubit, rotation, position))
            rotation_counts[layer][qubit] += 1
        self.active_by_layer = active_by_layer
        self.rotation_counts = rotation_counts

        dev = qml.device("default.mixed", wires=self.n_qubits)

        @qml.qnode(dev, interface=qnode_interface, diff_method=diff_method)
        def circuit(x, active_weights_param):
            qml.StatePrep(x, wires=range(self.n_qubits), validate_norm=False)
            for layer in range(self.n_layers):
                for qubit, rotation, position in self.active_by_layer[layer]:
                    if rotation == 1:
                        qml.RY(active_weights_param[position], wires=qubit)
                    else:
                        qml.RZ(active_weights_param[position], wires=qubit)
                    if self.noise.noise_on_rotations and self.noise.noise_granularity == "gate":
                        apply_single_qubit_noise(self.noise, qubit)
                if self.noise.noise_on_rotations and self.noise.noise_granularity == "layer":
                    for qubit in range(self.n_qubits):
                        apply_repeated_single_qubit_noise(
                            self.noise,
                            qubit,
                            repeat_count=self.rotation_counts[layer][qubit],
                        )

                for qubit in range(self.n_qubits):
                    next_qubit = (qubit + 1) % self.n_qubits
                    if self.entangler == "CZ":
                        qml.CZ(wires=[qubit, next_qubit])
                    else:
                        qml.CNOT(wires=[qubit, next_qubit])
                    if self.noise.noise_on_entanglers:
                        apply_single_qubit_noise(self.noise, qubit)
                        apply_single_qubit_noise(self.noise, next_qubit)

            if self.readout_mode == "qubit_marginal":
                return [qml.expval(qml.PauliZ(wires=qubit)) for qubit in range(self.n_qubits)]
            return qml.probs(wires=self.label_wires)

        self.qnode = circuit
        self.classifier = build_classifier(
            readout_mode=self.readout_mode,
            readout_dim=self.readout_dim,
            n_classes=self.n_classes,
            head_hidden_dim=self.head_hidden_dim,
            head_dropout=self.head_dropout,
            dtype=dtype,
        )
        if self.classifier is not None and classifier_state:
            self.classifier.load_state_dict(classifier_state, strict=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return finalize_readout(self, self.qnode(x, self.active_weights))


class TorchDensityPrunedLayerNoise10QNN(nn.Module):
    """Torch density-matrix evaluator for common pruned rotation-noise cases.

    This avoids PennyLane tape/QNode overhead for evaluation-only experiments. It is
    intentionally narrow: pruned model only, qubit_marginal readout, rotation noise
    applied either after every active rotation or folded per qubit/layer, and no
    entangler noise.
    """

    def __init__(
        self,
        *,
        active_indices: torch.Tensor,
        active_weights: torch.Tensor,
        arch: Dict,
        classifier_state: Dict[str, torch.Tensor],
        noise: NoiseConfig,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.n_qubits = int(arch["n_qubits"])
        self.n_label_qubits = int(arch["n_label_qubits"])
        self.n_layers = int(arch["n_layers"])
        self.n_classes = int(arch.get("n_classes", 10))
        self.entangler = str(arch.get("entangler", "CNOT")).upper()
        self.readout_mode = str(arch.get("readout_mode", "qubit_marginal"))
        self.readout_dim = self.n_qubits
        self.output_is_log_probs = False
        self.noise = noise
        self.state_dim = 2**self.n_qubits
        self.complex_dtype = torch.complex64 if dtype == torch.float32 else torch.complex128

        if self.readout_mode != "qubit_marginal":
            raise ValueError("Torch density backend currently supports only readout_mode=qubit_marginal.")
        if classifier_state:
            raise ValueError("Torch density backend does not support classifier heads.")
        if self.entangler not in {"CNOT", "CZ"}:
            raise ValueError("Torch density backend supports only CNOT/CZ entanglers.")

        active_indices = active_indices.detach().clone().to(dtype=torch.long)
        active_weights = active_weights.detach().clone().to(dtype=dtype).flatten()
        self.register_buffer("active_indices", active_indices)
        self.register_buffer("active_weights", active_weights)

        gates_by_layer: List[List[Tuple[int, int]]] = [[] for _ in range(self.n_layers)]
        rotation_counts = [[0 for _ in range(self.n_qubits)] for _ in range(self.n_layers)]
        unitaries: List[torch.Tensor] = []
        for position, (layer, qubit, rotation) in enumerate(active_indices.tolist()):
            angle = active_weights[position]
            gates_by_layer[layer].append((qubit, position))
            rotation_counts[layer][qubit] += 1
            unitaries.append(self._rotation_matrix(int(rotation), angle, dtype))
        self.gates_by_layer = gates_by_layer
        self.rotation_counts = rotation_counts
        if unitaries:
            self.register_buffer("unitaries", torch.stack(unitaries).to(self.complex_dtype))
        else:
            self.register_buffer("unitaries", torch.empty((0, 2, 2), dtype=self.complex_dtype))

        basis = torch.arange(self.state_dim, dtype=torch.long)
        for qubit in range(self.n_qubits):
            bit = 1 << (self.n_qubits - 1 - qubit)
            i0 = basis[(basis & bit) == 0]
            i1 = i0 | bit
            self.register_buffer(f"pair_i0_{qubit}", i0)
            self.register_buffer(f"pair_i1_{qubit}", i1)
            z_sign = torch.where((basis & bit) == 0, 1.0, -1.0).to(dtype=dtype)
            self.register_buffer(f"z_sign_{qubit}", z_sign)
            self.register_buffer(f"x_perm_{qubit}", basis ^ bit)

        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            if self.entangler == "CNOT":
                self.register_buffer(f"entangler_perm_{qubit}", self._cnot_permutation(qubit, next_qubit))
            else:
                self.register_buffer(f"entangler_phase_{qubit}", self._cz_phase(qubit, next_qubit, dtype))

    def _rotation_matrix(self, rotation: int, angle: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        if rotation == 1:
            half = 0.5 * angle
            c = torch.cos(half)
            s = torch.sin(half)
            return torch.stack(
                (
                    torch.stack((c, -s)),
                    torch.stack((s, c)),
                )
            ).to(dtype=torch.complex64 if dtype == torch.float32 else torch.complex128)

        half = 0.5 * angle
        phase0 = torch.exp((-1j * half).to(torch.complex64 if dtype == torch.float32 else torch.complex128))
        phase1 = torch.exp((1j * half).to(torch.complex64 if dtype == torch.float32 else torch.complex128))
        zero = torch.zeros((), dtype=phase0.dtype)
        return torch.stack(
            (
                torch.stack((phase0, zero)),
                torch.stack((zero, phase1)),
            )
        )

    def _cnot_permutation(self, control: int, target: int) -> torch.Tensor:
        basis = torch.arange(self.state_dim, dtype=torch.long)
        control_bit = 1 << (self.n_qubits - 1 - control)
        target_bit = 1 << (self.n_qubits - 1 - target)
        return torch.where((basis & control_bit) != 0, basis ^ target_bit, basis)

    def _cz_phase(self, control: int, target: int, dtype: torch.dtype) -> torch.Tensor:
        basis = torch.arange(self.state_dim, dtype=torch.long)
        control_bit = 1 << (self.n_qubits - 1 - control)
        target_bit = 1 << (self.n_qubits - 1 - target)
        phase = torch.where(((basis & control_bit) != 0) & ((basis & target_bit) != 0), -1.0, 1.0)
        return phase.to(dtype=dtype)

    def _apply_unitary(self, rho: torch.Tensor, qubit: int, unitary: torch.Tensor) -> torch.Tensor:
        i0 = getattr(self, f"pair_i0_{qubit}")
        i1 = getattr(self, f"pair_i1_{qubit}")
        row0 = rho.index_select(1, i0)
        row1 = rho.index_select(1, i1)
        rho[:, i0, :] = unitary[0, 0] * row0 + unitary[0, 1] * row1
        rho[:, i1, :] = unitary[1, 0] * row0 + unitary[1, 1] * row1

        col0 = rho.index_select(2, i0)
        col1 = rho.index_select(2, i1)
        rho[:, :, i0] = unitary[0, 0].conj() * col0 + unitary[0, 1].conj() * col1
        rho[:, :, i1] = unitary[1, 0].conj() * col0 + unitary[1, 1].conj() * col1
        return rho

    def _apply_layer_depolarizing(self, rho: torch.Tensor, qubit: int, repeat_count: int) -> torch.Tensor:
        if repeat_count <= 0 or self.noise.depol_p <= 0.0:
            return rho
        # Repeating PennyLane's one-qubit depolarizing channel scales local
        # Bloch components by lambda = (1 - 4p/3) ** repeat_count.
        lam = (1.0 - 4.0 * self.noise.depol_p / 3.0) ** repeat_count
        if lam == 1.0:
            return rho
        i0 = getattr(self, f"pair_i0_{qubit}")
        i1 = getattr(self, f"pair_i1_{qubit}")
        b00 = rho[:, i0[:, None], i0[None, :]]
        b01 = rho[:, i0[:, None], i1[None, :]]
        b10 = rho[:, i1[:, None], i0[None, :]]
        b11 = rho[:, i1[:, None], i1[None, :]]
        mixed = 0.5 * (1.0 - lam) * (b00 + b11)
        rho[:, i0[:, None], i0[None, :]] = lam * b00 + mixed
        rho[:, i0[:, None], i1[None, :]] = lam * b01
        rho[:, i1[:, None], i0[None, :]] = lam * b10
        rho[:, i1[:, None], i1[None, :]] = lam * b11 + mixed
        return rho

    def _apply_layer_bit_flip(self, rho: torch.Tensor, qubit: int, repeat_count: int) -> torch.Tensor:
        p_eff = repeated_flip_probability(self.noise.flip_p, repeat_count)
        if p_eff <= 0.0:
            return rho
        perm = getattr(self, f"x_perm_{qubit}")
        flipped = rho.index_select(1, perm).index_select(2, perm)
        return (1.0 - p_eff) * rho + p_eff * flipped

    def _apply_layer_phase_flip(self, rho: torch.Tensor, qubit: int, repeat_count: int) -> torch.Tensor:
        p_eff = repeated_flip_probability(self.noise.flip_p, repeat_count)
        if p_eff <= 0.0:
            return rho
        sign = getattr(self, f"z_sign_{qubit}").to(dtype=rho.dtype)
        flipped = rho * sign.view(1, -1, 1) * sign.view(1, 1, -1)
        return (1.0 - p_eff) * rho + p_eff * flipped

    def _apply_layer_noise(self, rho: torch.Tensor, qubit: int, repeat_count: int) -> torch.Tensor:
        if repeat_count <= 0 or self.noise.model == "none":
            return rho
        if self.noise.model == "depolarizing":
            return self._apply_layer_depolarizing(rho, qubit, repeat_count)
        if self.noise.model == "bit_flip":
            return self._apply_layer_bit_flip(rho, qubit, repeat_count)
        if self.noise.model == "phase_flip":
            return self._apply_layer_phase_flip(rho, qubit, repeat_count)
        raise ValueError(f"Torch density backend does not support noise model: {self.noise.model}")

    def _apply_entangler(self, rho: torch.Tensor, qubit: int) -> torch.Tensor:
        if self.entangler == "CNOT":
            perm = getattr(self, f"entangler_perm_{qubit}")
            return rho.index_select(1, perm).index_select(2, perm)
        phase = getattr(self, f"entangler_phase_{qubit}").to(dtype=rho.real.dtype)
        phase = phase.to(dtype=rho.dtype)
        return rho * phase.view(1, -1, 1) * phase.view(1, 1, -1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.ndim == 1:
            x = x.unsqueeze(0)
        x = x.to(dtype=self.active_weights.dtype)
        state = x.to(dtype=self.complex_dtype)
        rho = state.unsqueeze(2) * state.conj().unsqueeze(1)

        for layer in range(self.n_layers):
            for qubit, position in self.gates_by_layer[layer]:
                rho = self._apply_unitary(rho, qubit, self.unitaries[position])
                if self.noise.noise_on_rotations and self.noise.noise_granularity == "gate":
                    rho = self._apply_layer_noise(rho, qubit, repeat_count=1)
            if self.noise.noise_on_rotations and self.noise.noise_granularity == "layer":
                for qubit in range(self.n_qubits):
                    rho = self._apply_layer_noise(rho, qubit, self.rotation_counts[layer][qubit])
            for qubit in range(self.n_qubits):
                rho = self._apply_entangler(rho, qubit)

        diag = rho.diagonal(dim1=1, dim2=2).real
        z_signs = torch.stack([getattr(self, f"z_sign_{qubit}") for qubit in range(self.n_qubits)], dim=0)
        readout = diag.matmul(z_signs.t())
        eps = torch.finfo(readout.dtype).eps
        qubit_probs = (0.5 * (1.0 - readout)).clamp(eps, 1.0 - eps)
        logits = torch.logit(qubit_probs)
        return logits, qubit_probs


def finalize_readout(model: nn.Module, readout) -> Tuple[torch.Tensor, torch.Tensor]:
    if isinstance(readout, (list, tuple)):
        readout = torch.stack([torch.as_tensor(item) for item in readout], dim=-1)
    else:
        readout = torch.as_tensor(readout)
    if readout.ndim == 1:
        readout = readout.unsqueeze(0)

    if model.readout_mode == "qubit_marginal":
        eps = torch.finfo(readout.dtype).eps
        qubit_probs = (0.5 * (1.0 - readout)).clamp(eps, 1.0 - eps)
        logits = torch.logit(qubit_probs)
        return logits, qubit_probs

    if model.readout_mode == "direct_probs":
        label_probs = readout
        class_probs = label_probs[:, : model.n_classes]
        eps = torch.finfo(class_probs.dtype).eps
        normalizer = class_probs.sum(dim=1, keepdim=True).clamp_min(eps)
        log_probs = torch.log((class_probs / normalizer).clamp_min(eps))
        return log_probs, label_probs

    first_param = next(model.classifier.parameters())
    label_probs = readout.to(device=first_param.device, dtype=first_param.dtype)
    logits = model.classifier(label_probs)
    return logits, label_probs


def compute_task_loss(model: nn.Module, outputs: torch.Tensor, targets: torch.Tensor, label_smoothing: float) -> torch.Tensor:
    if model.output_is_log_probs:
        if label_smoothing > 0.0:
            n_classes = outputs.shape[-1]
            true_dist = torch.full_like(outputs, label_smoothing / n_classes)
            true_dist.scatter_(1, targets.unsqueeze(1), 1.0 - label_smoothing + label_smoothing / n_classes)
            return -(true_dist * outputs).sum(dim=1).mean()
        return F.nll_loss(outputs, targets)
    return F.cross_entropy(outputs, targets, label_smoothing=label_smoothing)


def can_use_torch_density_backend(args: argparse.Namespace, arch: Dict, noise: NoiseConfig) -> bool:
    return (
        args.eval_mode == "pruned"
        and noise.model in {"none", "depolarizing", "bit_flip", "phase_flip"}
        and noise.noise_granularity in {"layer", "gate"}
        and noise.noise_on_rotations
        and not noise.noise_on_entanglers
        and str(arch.get("readout_mode")) == "qubit_marginal"
        and int(arch.get("n_qubits", 0)) <= 10
    )


@torch.no_grad()
def evaluate_single(
    model: nn.Module,
    loader: DataLoader,
    *,
    device: torch.device,
    dtype: torch.dtype,
    max_batches: int,
    label_smoothing: float,
) -> Dict[str, float]:
    model.eval()
    total = 0
    batches = 0
    correct = torch.zeros((), device=device, dtype=torch.long)
    loss_sum = torch.zeros((), device=device, dtype=torch.float64)

    for batch_idx, (x, y) in enumerate(loader, start=1):
        x, y = move_batch(x, y, device=device, dtype=dtype)
        outputs, _label_probs = model(x)
        loss = compute_task_loss(model, outputs, y, label_smoothing)

        batch_size = y.numel()
        total += int(batch_size)
        batches += 1
        correct += (outputs.argmax(dim=1) == y).sum()
        loss_sum += loss.detach().to(torch.float64) * batch_size

        if max_batches > 0 and batch_idx >= max_batches:
            break

    if total == 0:
        raise RuntimeError("No samples were evaluated.")

    return {
        "batches": float(batches),
        "samples": float(total),
        "masked_loss": float("nan"),
        "masked_acc": float("nan"),
        "pruned_loss": float((loss_sum / total).cpu()),
        "pruned_acc": float((correct / total).cpu()),
        "pred_agreement": float("nan"),
        "max_abs_output_diff": float("nan"),
        "mean_abs_output_diff": float("nan"),
        "max_abs_label_prob_diff": float("nan"),
        "mean_abs_label_prob_diff": float("nan"),
    }


@torch.no_grad()
def evaluate_pair(
    masked_model: nn.Module,
    pruned_model: nn.Module,
    loader: DataLoader,
    *,
    device: torch.device,
    dtype: torch.dtype,
    max_batches: int,
    label_smoothing: float,
) -> Dict[str, float]:
    masked_model.eval()
    pruned_model.eval()
    total = 0
    batches = 0
    masked_correct = torch.zeros((), device=device, dtype=torch.long)
    pruned_correct = torch.zeros((), device=device, dtype=torch.long)
    agreement = torch.zeros((), device=device, dtype=torch.long)
    masked_loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    pruned_loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    output_abs_sum = torch.zeros((), device=device, dtype=torch.float64)
    label_abs_sum = torch.zeros((), device=device, dtype=torch.float64)
    output_count = 0
    label_count = 0
    max_output_diff = 0.0
    max_label_diff = 0.0

    for batch_idx, (x, y) in enumerate(loader, start=1):
        x, y = move_batch(x, y, device=device, dtype=dtype)
        masked_outputs, masked_label_probs = masked_model(x)
        pruned_outputs, pruned_label_probs = pruned_model(x)
        masked_loss = compute_task_loss(masked_model, masked_outputs, y, label_smoothing)
        pruned_loss = compute_task_loss(pruned_model, pruned_outputs, y, label_smoothing)

        batch_size = y.numel()
        total += int(batch_size)
        batches += 1
        masked_pred = masked_outputs.argmax(dim=1)
        pruned_pred = pruned_outputs.argmax(dim=1)
        masked_correct += (masked_pred == y).sum()
        pruned_correct += (pruned_pred == y).sum()
        agreement += (masked_pred == pruned_pred).sum()
        masked_loss_sum += masked_loss.detach().to(torch.float64) * batch_size
        pruned_loss_sum += pruned_loss.detach().to(torch.float64) * batch_size

        output_diff = (masked_outputs - pruned_outputs).abs()
        label_diff = (masked_label_probs - pruned_label_probs).abs()
        output_abs_sum += output_diff.to(torch.float64).sum()
        label_abs_sum += label_diff.to(torch.float64).sum()
        output_count += output_diff.numel()
        label_count += label_diff.numel()
        max_output_diff = max(max_output_diff, float(output_diff.max().detach().cpu()))
        max_label_diff = max(max_label_diff, float(label_diff.max().detach().cpu()))

        if max_batches > 0 and batch_idx >= max_batches:
            break

    if total == 0:
        raise RuntimeError("No samples were evaluated.")

    return {
        "batches": float(batches),
        "samples": float(total),
        "masked_loss": float((masked_loss_sum / total).cpu()),
        "masked_acc": float((masked_correct / total).cpu()),
        "pruned_loss": float((pruned_loss_sum / total).cpu()),
        "pruned_acc": float((pruned_correct / total).cpu()),
        "pred_agreement": float((agreement / total).cpu()),
        "max_abs_output_diff": max_output_diff,
        "mean_abs_output_diff": float((output_abs_sum / max(1, output_count)).cpu()),
        "max_abs_label_prob_diff": max_label_diff,
        "mean_abs_label_prob_diff": float((label_abs_sum / max(1, label_count)).cpu()),
    }


def append_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    fieldnames = list(rows[0].keys())
    if exists:
        with path.open("r", newline="") as f:
            existing_header = next(csv.reader(f), [])
        if existing_header != fieldnames:
            raise ValueError(
                f"Existing CSV header at {path} does not match this run. "
                "Use a new --output_csv path or remove the old file."
            )
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def select_loader(args: argparse.Namespace, train_loader: DataLoader, val_loader: DataLoader, test_loader: DataLoader) -> DataLoader:
    if args.split == "train":
        return train_loader
    if args.split == "val":
        return val_loader
    return test_loader


def labels_from_dataset(dataset) -> torch.Tensor:
    if hasattr(dataset, "tensors") and len(dataset.tensors) >= 2:
        return dataset.tensors[1].detach().cpu().to(dtype=torch.long)

    if isinstance(dataset, Subset):
        parent_labels = labels_from_dataset(dataset.dataset)
        return parent_labels[torch.as_tensor(dataset.indices, dtype=torch.long)]

    labels = []
    for idx in range(len(dataset)):
        _x, y = dataset[idx]
        labels.append(int(y.item() if torch.is_tensor(y) else y))
    return torch.tensor(labels, dtype=torch.long)


def interleaved_indices_by_label(labels: torch.Tensor) -> List[int]:
    groups: Dict[int, List[int]] = {}
    for idx, label in enumerate(labels.tolist()):
        groups.setdefault(int(label), []).append(idx)

    ordered: List[int] = []
    max_group = max((len(indices) for indices in groups.values()), default=0)
    for pos in range(max_group):
        for label in sorted(groups):
            if pos < len(groups[label]):
                ordered.append(groups[label][pos])
    return ordered


def reorder_eval_loader(loader: DataLoader, args: argparse.Namespace, seed: int) -> Tuple[DataLoader, torch.Tensor]:
    labels = labels_from_dataset(loader.dataset)
    if args.eval_order == "original":
        return loader, labels

    if args.eval_order == "shuffle":
        generator = torch.Generator().manual_seed(seed)
        ordered_indices = torch.randperm(len(labels), generator=generator).tolist()
    else:
        ordered_indices = interleaved_indices_by_label(labels)

    ordered_dataset = Subset(loader.dataset, ordered_indices)
    ordered_labels = labels[torch.as_tensor(ordered_indices, dtype=torch.long)]
    return (
        DataLoader(
            ordered_dataset,
            batch_size=loader.batch_size,
            shuffle=False,
            num_workers=0,
        ),
        ordered_labels,
    )


def eval_sample_count(loader: DataLoader, max_batches: int) -> int:
    if max_batches <= 0:
        return len(loader.dataset)
    return min(len(loader.dataset), int(loader.batch_size or 1) * max_batches)


def class_count_text(labels: torch.Tensor, samples: int) -> str:
    if labels.numel() == 0 or samples <= 0:
        return "{}"
    selected = labels[:samples]
    counts = torch.bincount(selected, minlength=max(10, int(labels.max().item()) + 1))
    return "{" + ", ".join(
        f"{idx}:{int(count.item())}"
        for idx, count in enumerate(counts)
        if int(count.item()) > 0
    ) + "}"


def prepare_noise_evaluation(
    args: argparse.Namespace,
    *,
    dtype: torch.dtype,
    device: torch.device,
    data_seed: int,
    verbose: bool,
) -> PreparedNoiseEvaluation:
    pruned_path = Path(args.pruned_checkpoint_path)
    pruned_payload, arch, active_indices, active_weights, hard_mask = load_pruned_payload(pruned_path, dtype)
    full_weights = None
    source_path = None
    if args.eval_mode == "both":
        full_weights, classifier_state, _source_args, source_path = load_masked_reference(
            pruned_payload=pruned_payload,
            pruned_path=pruned_path,
            masked_checkpoint_path=args.masked_checkpoint_path,
            active_indices=active_indices,
            active_weights=active_weights,
            hard_mask=hard_mask,
            dtype=dtype,
        )
    else:
        classifier_state = classifier_state_from_pruned_payload(pruned_payload)
        metadata = dict(pruned_payload.get("metadata") or {})
        source_path = resolve_checkpoint_path(metadata.get("source_checkpoint_path"), anchor=pruned_path)

    dataset = (pruned_payload.get("metadata") or {}).get("dataset", "MNIST")
    n_qubits = int(arch["n_qubits"])
    train_per_class = None if args.train_per_class <= 0 else args.train_per_class
    test_per_class = None if args.test_per_class <= 0 else args.test_per_class
    if verbose:
        print(
            "Preparing amplitude data for noisy evaluation: "
            f"split={args.split}, train_per_class={train_per_class}, "
            f"test_per_class={test_per_class}, max_batches={args.max_batches}",
            flush=True,
        )
    train_loader, val_loader, test_loader = build_amplitude_dataloaders(
        dataset=dataset,
        data_root=args.data_root,
        train_per_class=train_per_class,
        test_per_class=test_per_class,
        val_ratio=args.val_ratio,
        batch_size=args.batch_size,
        seed=data_seed,
        n_qubits=n_qubits,
        amplitude_transform=args.amplitude_transform,
        dtype=dtype,
        device=device,
        preload_to_device=args.preload_device,
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor,
        feature_cache_dir=args.feature_cache_dir,
    )
    loader = select_loader(args, train_loader, val_loader, test_loader)
    loader, eval_labels = reorder_eval_loader(loader, args, seed=data_seed)
    selected_samples = eval_sample_count(loader, args.max_batches)
    if verbose:
        print(
            "Evaluation subset: "
            f"order={args.eval_order}, selected_samples={selected_samples}/{len(loader.dataset)}, "
            f"class_counts={class_count_text(eval_labels, selected_samples)}",
            flush=True,
        )
        if args.max_batches > 0 and selected_samples < len(loader.dataset):
            print(
                "Note: --max_batches truncates the selected split. Use --max_batches 0 "
                "to evaluate every selected sample.",
                flush=True,
            )

    total_rotations = int(hard_mask.numel())
    active_rotations = int(hard_mask.sum().item())
    removed_rotations = total_rotations - active_rotations
    sparsity = removed_rotations / max(1, total_rotations)
    pruned_forward_flops = estimate_effective_forward_flops_per_sample(
        n_qubits=n_qubits,
        n_layers=int(arch["n_layers"]),
        active_rotations=active_rotations,
        readout_mode=str(arch["readout_mode"]),
        readout_dim=n_qubits if arch["readout_mode"] == "qubit_marginal" else 2 ** int(arch["n_label_qubits"]),
        n_classes=int(arch.get("n_classes", 10)),
    )
    masked_forward_flops = estimate_effective_forward_flops_per_sample(
        n_qubits=n_qubits,
        n_layers=int(arch["n_layers"]),
        active_rotations=total_rotations,
        readout_mode=str(arch["readout_mode"]),
        readout_dim=n_qubits if arch["readout_mode"] == "qubit_marginal" else 2 ** int(arch["n_label_qubits"]),
        n_classes=int(arch.get("n_classes", 10)),
    )
    if verbose:
        print(
            "Noise comparison setup: "
            f"active_rotations={active_rotations}/{total_rotations}, "
            f"sparsity={sparsity:.4f}, removed_rotations={removed_rotations}",
            flush=True,
        )
        if args.eval_mode == "both":
            print(
                "Masked reference keeps zero-angle inactive gates; pruned model omits them. "
                f"source={source_path if source_path else 'reconstructed from pruned checkpoint'}",
                flush=True,
            )
        else:
            print(
                "Pruned-only evaluation: inactive rotation gates are omitted and "
                "the masked reference circuit is not evaluated.",
                flush=True,
            )

    return PreparedNoiseEvaluation(
        dataset=dataset,
        pruned_path=pruned_path,
        arch=arch,
        active_indices=active_indices,
        active_weights=active_weights,
        hard_mask=hard_mask,
        full_weights=full_weights,
        classifier_state=classifier_state,
        source_path=source_path,
        loader=loader,
        selected_samples=selected_samples,
        total_rotations=total_rotations,
        active_rotations=active_rotations,
        removed_rotations=removed_rotations,
        sparsity=sparsity,
        masked_forward_flops=masked_forward_flops,
        pruned_forward_flops=pruned_forward_flops,
    )


def evaluate_noise_config(
    prepared: PreparedNoiseEvaluation,
    args: argparse.Namespace,
    *,
    dtype: torch.dtype,
    device: torch.device,
    noise: NoiseConfig,
) -> Dict[str, object]:
    print(
        f"Evaluating {noise.label()} "
        f"(noise_on_rotations={noise.noise_on_rotations}, "
        f"noise_on_entanglers={noise.noise_on_entanglers}, "
        f"granularity={noise.noise_granularity})...",
        flush=True,
    )
    backend = args.backend
    if backend == "auto":
        backend = "torch_density" if can_use_torch_density_backend(args, prepared.arch, noise) else "pennylane"
    if backend == "torch_density" and not can_use_torch_density_backend(args, prepared.arch, noise):
        raise ValueError(
            "--backend torch_density currently requires --eval_mode pruned, "
            "--noise_models none/depolarizing/bit_flip/phase_flip, "
            "--noise_granularity layer/gate, rotation-only supported noise, no entangler noise, "
            "and readout_mode=qubit_marginal."
        )

    eval_device = device
    if backend == "torch_density":
        print("  backend=torch_density", flush=True)
        pruned_model = TorchDensityPrunedLayerNoise10QNN(
            active_indices=prepared.active_indices,
            active_weights=prepared.active_weights,
            arch=prepared.arch,
            classifier_state=prepared.classifier_state,
            noise=noise,
            dtype=dtype,
        ).to(device)
    else:
        if device.type != "cpu":
            eval_device = torch.device("cpu")
            print(
                "  backend=pennylane (using CPU because PennyLane default.mixed "
                "cannot consume CUDA tensors)",
                flush=True,
            )
        else:
            print("  backend=pennylane", flush=True)
        pruned_model = NoisyPrunedDenseAmplitude10QNN(
            active_indices=prepared.active_indices,
            active_weights=prepared.active_weights,
            arch=prepared.arch,
            classifier_state=prepared.classifier_state,
            noise=noise,
            diff_method=None if args.diff_method == "none" else args.diff_method,
            qnode_interface=None if args.qnode_interface == "none" else args.qnode_interface,
            dtype=dtype,
        ).to(eval_device)
    if args.eval_mode == "both":
        if prepared.full_weights is None:
            raise RuntimeError("Internal error: full_weights was not loaded for --eval_mode both.")
        masked_model = NoisyMaskedDenseAmplitude10QNN(
            full_weights=prepared.full_weights,
            arch=prepared.arch,
            classifier_state=prepared.classifier_state,
            noise=noise,
            diff_method=None if args.diff_method == "none" else args.diff_method,
            qnode_interface=None if args.qnode_interface == "none" else args.qnode_interface,
            dtype=dtype,
        ).to(eval_device)
        metrics = evaluate_pair(
            masked_model,
            pruned_model,
            prepared.loader,
            device=eval_device,
            dtype=dtype,
            max_batches=args.max_batches,
            label_smoothing=args.label_smoothing,
        )
    else:
        metrics = evaluate_single(
            pruned_model,
            prepared.loader,
            device=eval_device,
            dtype=dtype,
            max_batches=args.max_batches,
            label_smoothing=args.label_smoothing,
        )

    row: Dict[str, object] = {
        "run_id": noise.label(),
        "dataset": prepared.dataset,
        "backend": backend,
        "noise_model": noise.model,
        "depol_p": noise.depol_p,
        "amp_gamma": noise.amp_gamma,
        "phase_gamma": noise.phase_gamma,
        "flip_p": noise.flip_p,
        "noise_on_rotations": int(noise.noise_on_rotations),
        "noise_on_entanglers": int(noise.noise_on_entanglers),
        "noise_granularity": noise.noise_granularity,
        "split": args.split,
        "eval_order": args.eval_order,
        "batch_size": args.batch_size,
        "max_batches": args.max_batches,
        "active_rotations": prepared.active_rotations,
        "total_rotations": prepared.total_rotations,
        "removed_rotations": prepared.removed_rotations,
        "sparsity": prepared.sparsity,
        "masked_forward_flops_per_sample": prepared.masked_forward_flops,
        "pruned_forward_flops_per_sample": prepared.pruned_forward_flops,
        "pruned_checkpoint_path": str(prepared.pruned_path),
        "masked_checkpoint_path": str(prepared.source_path) if prepared.source_path else "",
    }
    row.update(metrics)
    if args.eval_mode == "both":
        print(
            f"  masked_acc={metrics['masked_acc']:.4f}, "
            f"pruned_acc={metrics['pruned_acc']:.4f}, "
            f"agreement={metrics['pred_agreement']:.4f}, "
            f"max|logit diff|={metrics['max_abs_output_diff']:.3e}",
            flush=True,
        )
    else:
        print(
            f"  pruned_acc={metrics['pruned_acc']:.4f}, "
            f"pruned_loss={metrics['pruned_loss']:.4f}",
            flush=True,
        )
    return row


def evaluate_noise_config_worker(args_dict: Dict[str, object], noise: NoiseConfig) -> Dict[str, object]:
    args = argparse.Namespace(**args_dict)
    dtype = parse_dtype(args.dtype)
    device = torch.device(args.torch_device)
    if args.parallel_worker_threads > 0:
        torch.set_num_threads(args.parallel_worker_threads)
    data_seed = resolve_optional_seed(args.seed, args.data_seed)
    set_seed(data_seed, deterministic=args.deterministic)
    prepared = prepare_noise_evaluation(
        args,
        dtype=dtype,
        device=device,
        data_seed=data_seed,
        verbose=False,
    )
    return evaluate_noise_config(prepared, args, dtype=dtype, device=device, noise=noise)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate masked vs gate-pruned dense10 QNNs under default.mixed noise."
    )
    parser.add_argument("--pruned_checkpoint_path", type=str, required=True)
    parser.add_argument(
        "--masked_checkpoint_path",
        type=str,
        default="",
        help="Optional source masked checkpoint. Defaults to metadata.source_checkpoint_path from the pruned checkpoint.",
    )
    parser.add_argument(
        "--eval_mode",
        type=str,
        default="pruned",
        choices=["both", "pruned"],
        help=(
            "both evaluates masked and gate-pruned circuits for comparison; "
            "pruned evaluates only the exported gate-pruned circuit."
        ),
    )
    parser.add_argument("--output_csv", type=str, default="logs/noise/pruned_noise_eval.csv")

    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument("--train_per_class", type=int, default=0)
    parser.add_argument("--test_per_class", type=int, default=0)
    parser.add_argument("--val_ratio", type=float, default=0.1666666667)
    parser.add_argument("--feature_cache_dir", type=str, default="./feature_cache_noise_eval")
    parser.add_argument("--amplitude_transform", type=str, default="sqrt", choices=["sqrt", "raw"])
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--max_batches", type=int, default=1, help="0 evaluates the full split.")
    parser.add_argument(
        "--eval_order",
        type=str,
        default="interleave",
        choices=["interleave", "shuffle", "original"],
        help=(
            "Order used before applying --max_batches. interleave cycles labels "
            "0,1,2,... for balanced subsets so small evaluations are not class-biased."
        ),
    )
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--prefetch_factor", type=int, default=2)
    parser.add_argument("--preload_device", dest="preload_device", action="store_true", default=True)
    parser.add_argument("--no_preload_device", dest="preload_device", action="store_false")

    parser.add_argument(
        "--noise_models",
        type=str,
        default="depolarizing,decoherence",
        help=(
            "Comma-separated noise models. Valid values: none, depolarizing, "
            "depolarizing_entanglers, decoherence, amplitude_damping, phase_damping, "
            "bit_flip, phase_flip. "
            "depolarizing_entanglers applies depolarizing noise to rotations and "
            "entangler wires."
        ),
    )
    parser.add_argument("--depol_p", type=str, default="0.001")
    parser.add_argument("--amp_gamma", type=str, default="0.001")
    parser.add_argument("--phase_gamma", type=str, default="0.001")
    parser.add_argument("--flip_p", type=str, default="0.001")
    parser.add_argument(
        "--noise_granularity",
        type=str,
        default="gate",
        choices=["layer", "gate"],
        help=(
            "layer applies one effective channel per qubit/layer based on the number of rotation gates; "
            "gate applies a channel after every rotation and is exact but much slower."
        ),
    )
    parser.add_argument(
        "--parallel_configs",
        type=int,
        default=1,
        help=(
            "Evaluate independent noise configurations in this many worker processes. "
            "Use with --eval_mode pruned and --noise_granularity gate to reduce wall-clock time."
        ),
    )
    parser.add_argument(
        "--parallel_worker_threads",
        type=int,
        default=1,
        help="Torch/OMP/MKL threads per worker when --parallel_configs > 1. Use 0 to leave unchanged.",
    )
    parser.add_argument("--noise_on_rotations", dest="noise_on_rotations", action="store_true", default=True)
    parser.add_argument("--no_noise_on_rotations", dest="noise_on_rotations", action="store_false")
    parser.add_argument(
        "--noise_on_entanglers",
        action="store_true",
        help=(
            "Also apply the same single-qubit channel to each entangler wire after every entangler. "
            "Leave off to isolate the effect of deleting rotation gates."
        ),
    )

    parser.add_argument("--label_smoothing", type=float, default=0.0)
    parser.add_argument(
        "--backend",
        type=str,
        default="auto",
        choices=["auto", "pennylane", "torch_density"],
        help=(
            "Simulation backend. auto uses a Torch density-matrix fast path for "
            "pruned depolarizing/bit_flip/phase_flip qubit_marginal evaluations "
            "with rotation-only layer or gate noise, and falls back to PennyLane otherwise."
        ),
    )
    parser.add_argument(
        "--diff_method",
        type=str,
        default="none",
        choices=["none", "backprop", "best"],
        help="QNode differentiation method. none is fastest for evaluation because no gradients are needed.",
    )
    parser.add_argument(
        "--qnode_interface",
        type=str,
        default="none",
        choices=["none", "auto", "torch"],
        help="PennyLane QNode interface. none avoids autograd overhead for evaluation-only noise tests.",
    )
    parser.add_argument("--dtype", type=str, default="float32", choices=["float32", "float64"])
    parser.add_argument("--torch_device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data_seed", type=int, default=-1)
    parser.add_argument("--deterministic", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.parallel_configs < 1:
        raise ValueError("--parallel_configs must be >= 1.")
    if args.parallel_worker_threads < 0:
        raise ValueError("--parallel_worker_threads must be >= 0.")
    if args.parallel_configs > 1 and args.parallel_worker_threads > 0:
        os.environ.setdefault("OMP_NUM_THREADS", str(args.parallel_worker_threads))
        os.environ.setdefault("MKL_NUM_THREADS", str(args.parallel_worker_threads))
        torch.set_num_threads(args.parallel_worker_threads)
    dtype = parse_dtype(args.dtype)
    device = torch.device(args.torch_device)
    if device.type != "cpu" and args.backend == "pennylane":
        print(
            "Warning: PennyLane default.mixed is usually CPU-bound; use --torch_device cpu if CUDA causes issues.",
            flush=True,
        )
    elif device.type != "cpu" and args.backend == "auto":
        print(
            "Note: CUDA is used by the torch_density fast path; PennyLane fallback paths may still be CPU-bound.",
            flush=True,
        )
    data_seed = resolve_optional_seed(args.seed, args.data_seed)
    set_seed(data_seed, deterministic=args.deterministic)

    noise_configs = build_noise_configs(args)
    output_csv = Path(args.output_csv)

    if args.parallel_configs > 1 and len(noise_configs) > 1:
        prepare_noise_evaluation(
            args,
            dtype=dtype,
            device=device,
            data_seed=data_seed,
            verbose=True,
        )
        print(
            f"Parallel noise evaluation: workers={args.parallel_configs}, configs={len(noise_configs)}",
            flush=True,
        )
        args_dict = vars(args)
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.parallel_configs,
            mp_context=mp.get_context("spawn"),
        ) as executor:
            futures = [
                executor.submit(evaluate_noise_config_worker, args_dict, noise)
                for noise in noise_configs
            ]
            for future in concurrent.futures.as_completed(futures):
                row = future.result()
                append_csv(output_csv, [row])
    else:
        prepared = prepare_noise_evaluation(
            args,
            dtype=dtype,
            device=device,
            data_seed=data_seed,
            verbose=True,
        )
        for noise in noise_configs:
            row = evaluate_noise_config(prepared, args, dtype=dtype, device=device, noise=noise)
            append_csv(output_csv, [row])

    print(f"Saved noise evaluation CSV: {output_csv}", flush=True)


if __name__ == "__main__":
    main()
