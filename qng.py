"""State-vector operations and the diagonal quantum natural gradient metric."""

import torch


def _wire_axis(wire: int) -> int:
    return wire + 1


def _wire_bit(n_qubits: int, wire: int) -> int:
    return n_qubits - 1 - wire


def apply_single_qubit_matrix(
    state: torch.Tensor,
    matrix: torch.Tensor,
    wire: int,
    n_qubits: int,
) -> torch.Tensor:
    shaped = state.reshape((state.shape[0],) + (2,) * n_qubits)
    shaped = shaped.movedim(_wire_axis(wire), -1)
    shaped = torch.matmul(shaped, matrix.transpose(-2, -1))
    shaped = shaped.movedim(-1, _wire_axis(wire))
    return shaped.reshape_as(state)


def apply_rz_state(state: torch.Tensor, angle: torch.Tensor, wire: int, n_qubits: int) -> torch.Tensor:
    phases = torch.stack(
        [
            torch.exp(-0.5j * angle.to(device=state.device, dtype=state.real.dtype)),
            torch.exp(0.5j * angle.to(device=state.device, dtype=state.real.dtype)),
        ]
    ).to(dtype=state.dtype)
    return apply_single_qubit_matrix(state, torch.diag(phases), wire, n_qubits)


def apply_ry_state(state: torch.Tensor, angle: torch.Tensor, wire: int, n_qubits: int) -> torch.Tensor:
    half = 0.5 * angle.to(device=state.device, dtype=state.real.dtype)
    c = torch.cos(half).to(dtype=state.dtype)
    s = torch.sin(half).to(dtype=state.dtype)
    matrix = torch.stack(
        [
            torch.stack([c, -s]),
            torch.stack([s, c]),
        ]
    )
    return apply_single_qubit_matrix(state, matrix, wire, n_qubits)


def apply_cnot_state(state: torch.Tensor, control: int, target: int, n_qubits: int) -> torch.Tensor:
    dim = state.shape[1]
    indices = torch.arange(dim, device=state.device)
    control_mask = ((indices >> _wire_bit(n_qubits, control)) & 1).to(torch.bool)
    target_flip = 1 << _wire_bit(n_qubits, target)
    perm = torch.where(control_mask, indices ^ target_flip, indices)
    return state.index_select(dim=1, index=perm)


def apply_cz_state(state: torch.Tensor, control: int, target: int, n_qubits: int) -> torch.Tensor:
    dim = state.shape[1]
    indices = torch.arange(dim, device=state.device)
    control_on = ((indices >> _wire_bit(n_qubits, control)) & 1).to(torch.bool)
    target_on = ((indices >> _wire_bit(n_qubits, target)) & 1).to(torch.bool)
    phase = torch.where(control_on & target_on, -torch.ones_like(state[0]), torch.ones_like(state[0]))
    return state * phase.unsqueeze(0)


def pauli_z_expectation(state: torch.Tensor, wire: int, n_qubits: int) -> torch.Tensor:
    shaped = state.reshape((state.shape[0],) + (2,) * n_qubits).movedim(_wire_axis(wire), -1)
    probs0 = shaped[..., 0].abs().square().reshape(state.shape[0], -1).sum(dim=1)
    probs1 = shaped[..., 1].abs().square().reshape(state.shape[0], -1).sum(dim=1)
    return probs0 - probs1


def pauli_y_expectation(state: torch.Tensor, wire: int, n_qubits: int) -> torch.Tensor:
    shaped = state.reshape((state.shape[0],) + (2,) * n_qubits).movedim(_wire_axis(wire), -1)
    amp0 = shaped[..., 0].reshape(state.shape[0], -1)
    amp1 = shaped[..., 1].reshape(state.shape[0], -1)
    return (2.0 * (amp0.conj() * amp1).imag).sum(dim=1)


@torch.no_grad()
def estimate_diagonal_qng_metric(
    model: torch.nn.Module,
    x: torch.Tensor,
    max_samples: int,
) -> torch.Tensor:
    """Estimate diagonal Fubini-Study metric for all effective rotation angles.

    For a Pauli rotation exp(-i theta P / 2), the diagonal QGT entry is

        Var(P / 2) = (1 - <P>^2) / 4

    evaluated on the state immediately before that rotation. This is the
    diagonal QNG approximation used to precondition the score gradient.
    """
    if x.ndim == 1:
        x = x.unsqueeze(0)
    if max_samples > 0 and x.size(0) > max_samples:
        x = x[:max_samples]

    complex_dtype = torch.complex128 if x.dtype == torch.float64 else torch.complex64
    state = x.detach().to(dtype=complex_dtype)
    weights = model.masked_weights().detach().to(device=x.device, dtype=x.dtype)
    metric = torch.empty_like(weights)

    for layer in range(model.n_layers):
        for qubit in range(model.n_qubits):
            z_exp = pauli_z_expectation(state, qubit, model.n_qubits).clamp(-1.0, 1.0)
            metric[layer, qubit, 0] = 0.25 * (1.0 - z_exp.square()).mean()
            state = apply_rz_state(state, weights[layer, qubit, 0], qubit, model.n_qubits)

            y_exp = pauli_y_expectation(state, qubit, model.n_qubits).clamp(-1.0, 1.0)
            metric[layer, qubit, 1] = 0.25 * (1.0 - y_exp.square()).mean()
            state = apply_ry_state(state, weights[layer, qubit, 1], qubit, model.n_qubits)

            z_exp = pauli_z_expectation(state, qubit, model.n_qubits).clamp(-1.0, 1.0)
            metric[layer, qubit, 2] = 0.25 * (1.0 - z_exp.square()).mean()
            state = apply_rz_state(state, weights[layer, qubit, 2], qubit, model.n_qubits)

        for qubit in range(model.n_qubits):
            next_qubit = (qubit + 1) % model.n_qubits
            if model.entangler == "CZ":
                state = apply_cz_state(state, qubit, next_qubit, model.n_qubits)
            else:
                state = apply_cnot_state(state, qubit, next_qubit, model.n_qubits)

    return metric.clamp_min(0.0)
