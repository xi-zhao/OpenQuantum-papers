"""Active classical feed-forward and adaptive measurement-based photonic protocols.

Implements causal quantum-instrument simulations (CPTP branch ensembles) with realistic
electronic latency vs. optical fiber delay buffer timing, Pockels-cell switching efficiency,
classical trigger bit-flip errors, and fiber buffer attenuation across three canonical
protocols:
  1. Unconditional Quantum Teleportation (6 cardinal states + arbitrary Bloch vectors)
  2. Active Entanglement Swapping (two Bell pairs -> unconditional outer Bell pair)
  3. 4-Qubit Linear Cluster MBQC (adaptive measurement angles + Pauli byproduct correction)

All operators follow the standard computational / polarization basis {|0> = |H>, |1> = |V>}.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from liangguang.core.types import BenchState, ComponentType, SimulationResult

# Speed of light in standard single-mode optical fiber (n_eff ≈ 1.4682 at 810/1550 nm)
_C_FIBER_M_PER_NS = 0.299792458 / 1.4682

_I2 = np.eye(2, dtype=np.complex128)
_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
_XZ = _X @ _Z
_H_GATE = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)

_PAULI_BY_LABEL: dict[str, np.ndarray] = {
    "I": _I2,
    "Z": _Z,
    "X": _X,
    "XZ": _XZ,
}

_CARDINAL_STATES = ("H", "V", "D", "A", "R", "L")


class FeedForwardRule(BaseModel):
    """Declarative classical feed-forward rule attached to BenchState.graph_metadata['feedforward']."""

    rule_id: str = "ff_rule_1"
    protocol: Literal["teleportation", "entanglement_swapping", "mbqc_cluster"] = "teleportation"
    trigger_detectors: list[str] = Field(default_factory=list)
    target_component_ids: list[str] = Field(default_factory=list)
    buffer_component_id: str | None = None
    outcome_actions: dict[str, dict[str, dict[str, Any]]] | None = None
    electronic_latency_ns: float = Field(default=50.0, ge=0.0)
    fiber_buffer_delay_ns: float = Field(default=75.0, ge=0.0)
    trigger_optical_delay_ns: float = Field(default=0.0, ge=0.0)
    target_optical_overhead_ns: float = Field(default=0.0, ge=0.0)
    stage_buffer_delays_ns: list[float] | None = None
    fiber_loss_db_per_km: float = Field(default=0.2, ge=0.0)
    buffer_loss_db: float | None = Field(default=None, ge=0.0)
    switching_efficiency: float = Field(default=1.0, ge=0.0, le=1.0)
    trigger_error_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    enabled: bool = True
    input_state: str = "D"
    input_bloch: list[float] | None = None
    bell_state: Literal["phi_plus", "phi_minus", "psi_plus", "psi_minus"] = "phi_plus"
    mbqc_angles_deg: list[float] = Field(default_factory=lambda: [30.0, 45.0, 60.0])


class FeedForwardBranchResult(BaseModel):
    """Per-outcome quantum-instrument branch result."""

    outcome_id: str
    click_signature: str
    probability: float
    correction_label: str
    applied_actions: dict[str, dict[str, Any]] = Field(default_factory=dict)
    commanded_actions: dict[str, dict[str, Any]] = Field(default_factory=dict)
    branch_fidelity: float
    branch_concurrence: float | None = None
    branch_purity: float


class FeedForwardSummary(BaseModel):
    """Complete feed-forward quantum-instrument evaluation summary."""

    protocol: str
    rule_id: str
    enabled: bool
    causal_on_time: bool
    evaluation_scope: Literal["ideal_protocol", "bench_gated_protocol"] = "ideal_protocol"
    bench_ready: bool = True
    bench_diagnostics: list[str] = Field(default_factory=list)
    trigger_signal_hz: float | None = None
    output_signal_hz: float | None = None
    resolved_buffer_id: str | None = None
    stage_causal_margins_ns: list[float] | None = None
    ideal_protocol: dict[str, Any] | None = None
    electronic_latency_ns: float
    fiber_buffer_delay_ns: float
    trigger_optical_delay_ns: float = 0.0
    target_arrival_ns: float | None = None
    trigger_arrival_ns: float | None = None
    timing_margin_ns: float
    buffer_length_m: float
    buffer_loss_db: float
    buffer_transmission: float
    switching_efficiency: float
    trigger_error_prob: float
    unconditional_fidelity: float
    no_feedforward_fidelity: float
    postselected_single_branch_prob: float
    unconditional_success_prob: float
    unconditional_concurrence: float | None = None
    no_feedforward_concurrence: float | None = None
    unconditional_purity: float
    target_bloch: list[float] | None = None
    output_bloch: list[float] | None = None
    cardinal_avg_fidelity: float | None = None
    beats_classical_limit: bool | None = None
    branches: list[FeedForwardBranchResult] = Field(default_factory=list)


def _state_ket(label: str) -> np.ndarray:
    inv = 1.0 / math.sqrt(2.0)
    mapping = {
        "H": np.array([1.0, 0.0], dtype=np.complex128),
        "V": np.array([0.0, 1.0], dtype=np.complex128),
        "D": np.array([inv, inv], dtype=np.complex128),
        "A": np.array([inv, -inv], dtype=np.complex128),
        "R": np.array([inv, 1.0j * inv], dtype=np.complex128),
        "L": np.array([inv, -1.0j * inv], dtype=np.complex128),
    }
    key = label.upper()
    if key not in mapping:
        raise ValueError(f"Unsupported polarization state '{label}'. Use H/V/D/A/R/L.")
    return mapping[key]


def _bloch_to_rho(bloch: list[float]) -> np.ndarray:
    if len(bloch) != 3:
        raise ValueError("input_bloch must have exactly 3 coordinates [sx, sy, sz].")
    sx, sy, sz = (float(v) for v in bloch)
    norm = math.sqrt(sx * sx + sy * sy + sz * sz)
    if norm > 1.0 + 1e-9:
        sx, sy, sz = sx / norm, sy / norm, sz / norm
    return 0.5 * (_I2 + sx * _X + sy * _Y + sz * _Z)


def _rho_to_bloch(rho: np.ndarray) -> list[float]:
    return [
        round(float(np.real(np.trace(rho @ _X))), 9),
        round(float(np.real(np.trace(rho @ _Y))), 9),
        round(float(np.real(np.trace(rho @ _Z))), 9),
    ]


def _pure_state_fidelity(ket: np.ndarray, rho: np.ndarray) -> float:
    return float(np.clip(np.real(np.vdot(ket, rho @ ket)), 0.0, 1.0))


def _density_fidelity(rho_target: np.ndarray, rho: np.ndarray) -> float:
    eigvals, eigvecs = np.linalg.eigh(0.5 * (rho_target + rho_target.conj().T))
    eigvals = np.maximum(eigvals, 0.0)
    sqrt_t = (eigvecs * np.sqrt(eigvals)) @ eigvecs.conj().T
    prod = sqrt_t @ rho @ sqrt_t
    prod = 0.5 * (prod + prod.conj().T)
    s_vals = np.linalg.eigvalsh(prod)
    return float(np.clip(np.sum(np.sqrt(np.maximum(s_vals, 0.0))) ** 2, 0.0, 1.0))


def _bell_ket(name: str) -> np.ndarray:
    inv = 1.0 / math.sqrt(2.0)
    return {
        "phi_plus": np.array([inv, 0.0, 0.0, inv], dtype=np.complex128),
        "phi_minus": np.array([inv, 0.0, 0.0, -inv], dtype=np.complex128),
        "psi_plus": np.array([0.0, inv, inv, 0.0], dtype=np.complex128),
        "psi_minus": np.array([0.0, inv, -inv, 0.0], dtype=np.complex128),
    }[name]


def _wootters_concurrence(rho: np.ndarray) -> float:
    sy_sy = np.kron(_Y, _Y)
    rho_tilde = sy_sy @ rho.conj() @ sy_sy
    eigvals, eigvecs = np.linalg.eigh(0.5 * (rho + rho.conj().T))
    eigvals = np.maximum(eigvals, 0.0)
    sqrt_rho = (eigvecs * np.sqrt(eigvals)) @ eigvecs.conj().T
    r_mat = sqrt_rho @ rho_tilde @ sqrt_rho
    r_mat = 0.5 * (r_mat + r_mat.conj().T)
    lambdas = np.sqrt(np.maximum(np.linalg.eigvalsh(r_mat), 0.0))
    lambdas = np.sort(lambdas)[::-1]
    return float(max(0.0, lambdas[0] - lambdas[1] - lambdas[2] - lambdas[3]))


def _rz(angle_rad: float) -> np.ndarray:
    return np.array(
        [
            [np.exp(-0.5j * angle_rad), 0.0],
            [0.0, np.exp(0.5j * angle_rad)],
        ],
        dtype=np.complex128,
    )


def _validate_physical_ff_params(
    *,
    electronic_latency_ns: float,
    fiber_buffer_delay_ns: float,
    fiber_loss_db_per_km: float,
    buffer_loss_db: float | None,
    switching_efficiency: float,
    trigger_error_prob: float,
) -> None:
    if electronic_latency_ns < 0.0:
        raise ValueError(f"electronic_latency_ns must be >= 0, got {electronic_latency_ns}")
    if fiber_buffer_delay_ns < 0.0:
        raise ValueError(f"fiber_buffer_delay_ns must be >= 0, got {fiber_buffer_delay_ns}")
    if fiber_loss_db_per_km < 0.0:
        raise ValueError(f"fiber_loss_db_per_km must be >= 0, got {fiber_loss_db_per_km}")
    if buffer_loss_db is not None and buffer_loss_db < 0.0:
        raise ValueError(f"buffer_loss_db must be >= 0, got {buffer_loss_db}")
    if not (0.0 <= switching_efficiency <= 1.0):
        raise ValueError(f"switching_efficiency must be in [0, 1], got {switching_efficiency}")
    if not (0.0 <= trigger_error_prob <= 1.0):
        raise ValueError(f"trigger_error_prob must be in [0, 1], got {trigger_error_prob}")


def _buffer_optics(
    fiber_buffer_delay_ns: float,
    electronic_latency_ns: float,
    fiber_loss_db_per_km: float,
    buffer_loss_db: float | None,
    *,
    trigger_optical_delay_ns: float = 0.0,
    target_optical_overhead_ns: float = 0.0,
) -> tuple[bool, float, float, float, float]:
    target_arrival_ns = fiber_buffer_delay_ns + target_optical_overhead_ns
    command_arrival_ns = trigger_optical_delay_ns + electronic_latency_ns
    timing_margin_ns = target_arrival_ns - command_arrival_ns
    causal_on_time = timing_margin_ns >= -1e-12
    buffer_length_m = fiber_buffer_delay_ns * _C_FIBER_M_PER_NS
    loss_db = (
        float(buffer_loss_db)
        if buffer_loss_db is not None
        else (buffer_length_m / 1000.0) * float(fiber_loss_db_per_km)
    )
    transmission = float(10.0 ** (-loss_db / 10.0))
    return causal_on_time, timing_margin_ns, buffer_length_m, loss_db, transmission


def _modulator_unitary(hwp_deg: float, phase_deg: float) -> tuple[str, np.ndarray]:
    hwp_rad = math.radians(2.0 * hwp_deg)
    phase_rad = math.radians(phase_deg)
    ux = math.cos(hwp_rad) * _I2 - 1.0j * math.sin(hwp_rad) * _X
    uz = np.array(
        [[1.0, 0.0], [0.0, complex(math.cos(phase_rad), math.sin(phase_rad))]],
        dtype=np.complex128,
    )
    u = ux @ uz
    for lbl, op in _PAULI_BY_LABEL.items():
        if abs(np.trace(op.conj().T @ u)) * 0.5 > 1.0 - 1e-9:
            return lbl, op
    return f"U(hwp={hwp_deg:g},phase={phase_deg:g})", u


def _resolve_outcome_action(
    outcome_actions: dict[str, dict[str, dict[str, Any]]] | None,
    outcome_id: str,
    target_comp_ids: list[str],
    default_label: str,
) -> tuple[str, np.ndarray, str | None]:
    if outcome_actions is None:
        return default_label, _PAULI_BY_LABEL[default_label], None
    spec_by_comp = outcome_actions.get(outcome_id)
    if not isinstance(spec_by_comp, dict) or not spec_by_comp:
        return (
            "INVALID(I)",
            _I2,
            f"INVALID_OUTCOME_ACTION: Outcome '{outcome_id}' has no target modulator action.",
        )
    unknown_targets = [cid for cid in spec_by_comp if cid not in target_comp_ids]
    matched_targets = [
        cid
        for cid in target_comp_ids
        if cid in spec_by_comp and isinstance(spec_by_comp[cid], dict)
    ]
    if not matched_targets:
        return (
            "INVALID(I)",
            _I2,
            f"INVALID_OUTCOME_ACTION: Outcome '{outcome_id}' references unresolved target(s) {list(spec_by_comp.keys())}.",
        )
    entry = spec_by_comp[matched_targets[0]]
    warn = (
        f"INVALID_OUTCOME_ACTION: Outcome '{outcome_id}' also references unknown target(s) {unknown_targets}."
        if unknown_targets
        else None
    )
    if "pauli" in entry:
        label = str(entry["pauli"])
        if label not in _PAULI_BY_LABEL:
            raise ValueError(f"Unsupported Pauli action '{label}' for outcome '{outcome_id}'.")
        return label, _PAULI_BY_LABEL[label], warn
    if "hwp_deg" in entry or "phase_deg" in entry:
        hwp_deg = float(entry.get("hwp_deg", 0.0))
        phase_deg = float(entry.get("phase_deg", 0.0))
        lbl, u = _modulator_unitary(hwp_deg, phase_deg)
        return lbl, u, warn
    return (
        "INVALID(I)",
        _I2,
        f"INVALID_OUTCOME_ACTION: Outcome '{outcome_id}' action on '{matched_targets[0]}' lacks 'pauli' or modulator angles.",
    )


def _branch_action_labels(
    label: str,
    actions: dict[str, dict[str, Any]],
    *,
    active: bool,
    switching_efficiency: float,
    valid: bool = True,
) -> tuple[str, dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    if not valid:
        return label, {}, actions
    if not active:
        return f"MISSED({label})", {}, actions
    if switching_efficiency <= 0.0:
        return f"UNSWITCHED({label})", {}, actions
    return label, actions, actions


def _apply_noisy_pauli_correction(
    rho: np.ndarray,
    correct_label: str,
    *,
    active: bool,
    switching_efficiency: float,
    trigger_error_prob: float,
    on_qubit: Literal["single", "second_of_two"] = "single",
    correction_unitary: np.ndarray | None = None,
) -> np.ndarray:
    """Apply conditional Pauli or modulator correction with switching efficiency & trigger error CPTP map."""
    def lift(op: np.ndarray) -> np.ndarray:
        return op if on_qubit == "single" else np.kron(_I2, op)

    if not active:
        return rho.copy()

    op_ok = correction_unitary if correction_unitary is not None else _PAULI_BY_LABEL[correct_label]
    u_ok = lift(op_ok)
    p_ok = switching_efficiency * (1.0 - trigger_error_prob)
    p_miss = 1.0 - switching_efficiency
    p_err = switching_efficiency * trigger_error_prob

    out = p_ok * (u_ok @ rho @ u_ok.conj().T) + p_miss * rho
    if p_err > 0.0:
        wrong_labels = [k for k in _PAULI_BY_LABEL if k != correct_label]
        w = p_err / len(wrong_labels)
        for lbl in wrong_labels:
            u_w = lift(_PAULI_BY_LABEL[lbl])
            out = out + w * (u_w @ rho @ u_w.conj().T)
    return 0.5 * (out + out.conj().T)


def _pauli_eom_action(comp_ids: list[str], label: str) -> dict[str, dict[str, Any]]:
    target = comp_ids[0] if comp_ids else "ff_mod"
    spec = {
        "I": {"pauli": "I", "hwp_deg": 0.0, "phase_deg": 0.0},
        "Z": {"pauli": "Z", "hwp_deg": 0.0, "phase_deg": 180.0},
        "X": {"pauli": "X", "hwp_deg": 45.0, "phase_deg": 0.0},
        "XZ": {"pauli": "XZ", "hwp_deg": 45.0, "phase_deg": 180.0},
    }[label]
    return {target: spec}


def _teleportation_single(
    rho_in: np.ndarray,
    bell_state: str,
    *,
    active: bool,
    switching_efficiency: float,
    trigger_error_prob: float,
    target_comp_ids: list[str],
    outcome_actions: dict[str, dict[str, dict[str, Any]]] | None,
) -> tuple[np.ndarray, np.ndarray, list[FeedForwardBranchResult], list[str]]:
    """Exact 3-qubit CPTP teleportation on (in, Alice, Bob)."""
    bell_ab = _bell_ket(bell_state)
    rho_ab = np.outer(bell_ab, bell_ab.conj())
    rho_123 = np.kron(rho_in, rho_ab)

    # Bell basis for BSM on qubits (1, 2)
    bell_outcomes = [
        ("Phi+", "D1_H & D2_H", _bell_ket("phi_plus")),
        ("Phi-", "D1_H & D2_V", _bell_ket("phi_minus")),
        ("Psi+", "D1_V & D2_H", _bell_ket("psi_plus")),
        ("Psi-", "D1_V & D2_V", _bell_ket("psi_minus")),
    ]

    # Exact Pauli recovery map depends on shared Bell resource |bell_ab>
    # For |Phi+>: Phi+->I, Phi-->Z, Psi+->X, Psi-->XZ
    # For |Phi->: Phi+->Z, Phi-->I, Psi+->XZ, Psi-->X
    # For |Psi+>: Phi+->X, Phi-->XZ, Psi+->I, Psi-->Z
    # For |Psi->: Phi+->XZ, Phi-->X, Psi+->Z, Psi-->I
    recovery_table = {
        "phi_plus": {"Phi+": "I", "Phi-": "Z", "Psi+": "X", "Psi-": "XZ"},
        "phi_minus": {"Phi+": "Z", "Phi-": "I", "Psi+": "XZ", "Psi-": "X"},
        "psi_plus": {"Phi+": "X", "Phi-": "XZ", "Psi+": "I", "Psi-": "Z"},
        "psi_minus": {"Phi+": "XZ", "Phi-": "X", "Psi+": "Z", "Psi-": "I"},
    }[bell_state]

    rho_uncond = np.zeros((2, 2), dtype=np.complex128)
    rho_no_ff = np.zeros((2, 2), dtype=np.complex128)
    branches: list[FeedForwardBranchResult] = []
    action_diagnostics: list[str] = []

    for outcome_id, click_sig, b_ket in bell_outcomes:
        proj = np.kron(b_ket.conj()[None, :], _I2)
        rho_bob_unnorm = proj @ rho_123 @ proj.conj().T
        prob = float(np.real(np.trace(rho_bob_unnorm)))
        rho_bob_raw = rho_bob_unnorm / max(prob, 1e-15)

        default_label = recovery_table[outcome_id]
        corr_label, corr_u, diag = _resolve_outcome_action(
            outcome_actions, outcome_id, target_comp_ids, default_label
        )
        if diag is not None:
            action_diagnostics.append(diag)
        valid_action = not corr_label.startswith("INVALID(")
        rho_bob_corr = _apply_noisy_pauli_correction(
            rho_bob_raw,
            corr_label,
            active=active and valid_action,
            switching_efficiency=switching_efficiency,
            trigger_error_prob=trigger_error_prob,
            on_qubit="single",
            correction_unitary=corr_u,
        )
        rho_uncond += prob * rho_bob_corr
        rho_no_ff += prob * rho_bob_raw

        fid = _density_fidelity(rho_in, rho_bob_corr)
        pur = float(np.real(np.trace(rho_bob_corr @ rho_bob_corr)))
        actions = (
            outcome_actions.get(outcome_id, {})
            if outcome_actions is not None
            else _pauli_eom_action(target_comp_ids, corr_label)
        )
        disp_label, applied, commanded = _branch_action_labels(
            corr_label,
            actions,
            active=active,
            switching_efficiency=switching_efficiency,
            valid=valid_action,
        )
        branches.append(
            FeedForwardBranchResult(
                outcome_id=outcome_id,
                click_signature=click_sig,
                probability=round(prob, 9),
                correction_label=disp_label,
                applied_actions=applied,
                commanded_actions=commanded,
                branch_fidelity=round(fid, 9),
                branch_purity=round(pur, 9),
            )
        )

    return rho_uncond, rho_no_ff, branches, action_diagnostics


def simulate_teleportation_ff(
    input_state: str = "D",
    input_bloch: list[float] | None = None,
    bell_state: Literal["phi_plus", "phi_minus", "psi_plus", "psi_minus"] = "phi_plus",
    electronic_latency_ns: float = 50.0,
    fiber_buffer_delay_ns: float = 75.0,
    trigger_optical_delay_ns: float = 0.0,
    target_optical_overhead_ns: float = 0.0,
    buffer_loss_db: float | None = None,
    fiber_loss_db_per_km: float = 0.2,
    switching_efficiency: float = 1.0,
    trigger_error_prob: float = 0.0,
    enabled: bool = True,
    target_component_ids: list[str] | None = None,
    outcome_actions: dict[str, dict[str, dict[str, Any]]] | None = None,
    rule_id: str = "ff_teleportation",
) -> FeedForwardSummary:
    """Simulate active classical feed-forward quantum teleportation."""
    _validate_physical_ff_params(
        electronic_latency_ns=electronic_latency_ns,
        fiber_buffer_delay_ns=fiber_buffer_delay_ns,
        fiber_loss_db_per_km=fiber_loss_db_per_km,
        buffer_loss_db=buffer_loss_db,
        switching_efficiency=switching_efficiency,
        trigger_error_prob=trigger_error_prob,
    )
    causal_on_time, margin_ns, buf_len_m, loss_db, trans = _buffer_optics(
        fiber_buffer_delay_ns,
        electronic_latency_ns,
        fiber_loss_db_per_km,
        buffer_loss_db,
        trigger_optical_delay_ns=trigger_optical_delay_ns,
        target_optical_overhead_ns=target_optical_overhead_ns,
    )
    active = bool(enabled and causal_on_time)

    if input_bloch is not None:
        rho_in = _bloch_to_rho(input_bloch)
    else:
        ket = _state_ket(input_state)
        rho_in = np.outer(ket, ket.conj())

    rho_uncond, rho_no_ff, branches, action_diagnostics = _teleportation_single(
        rho_in,
        bell_state,
        active=active,
        switching_efficiency=switching_efficiency,
        trigger_error_prob=trigger_error_prob,
        target_comp_ids=target_component_ids or ["ff_mod"],
        outcome_actions=outcome_actions,
    )

    f_uncond = _density_fidelity(rho_in, rho_uncond)
    f_no_ff = _density_fidelity(rho_in, rho_no_ff)
    purity = float(np.real(np.trace(rho_uncond @ rho_uncond)))

    cardinal_fids = []
    for lbl in _CARDINAL_STATES:
        k = _state_ket(lbl)
        r_c = np.outer(k, k.conj())
        r_out, _, _, _ = _teleportation_single(
            r_c,
            bell_state,
            active=active,
            switching_efficiency=switching_efficiency,
            trigger_error_prob=trigger_error_prob,
            target_comp_ids=target_component_ids or ["ff_mod"],
            outcome_actions=outcome_actions,
        )
        cardinal_fids.append(_pure_state_fidelity(k, r_out))
    avg_cardinal = float(np.mean(cardinal_fids))

    return FeedForwardSummary(
        protocol="teleportation",
        rule_id=rule_id,
        enabled=enabled,
        causal_on_time=causal_on_time,
        bench_ready=not action_diagnostics and causal_on_time,
        bench_diagnostics=action_diagnostics,
        electronic_latency_ns=electronic_latency_ns,
        fiber_buffer_delay_ns=fiber_buffer_delay_ns,
        trigger_optical_delay_ns=round(trigger_optical_delay_ns, 6),
        target_arrival_ns=round(fiber_buffer_delay_ns + target_optical_overhead_ns, 6),
        trigger_arrival_ns=round(trigger_optical_delay_ns, 6),
        timing_margin_ns=round(margin_ns, 6),
        buffer_length_m=round(buf_len_m, 6),
        buffer_loss_db=round(loss_db, 6),
        buffer_transmission=round(trans, 9),
        switching_efficiency=switching_efficiency,
        trigger_error_prob=trigger_error_prob,
        unconditional_fidelity=round(f_uncond, 9),
        no_feedforward_fidelity=round(f_no_ff, 9),
        postselected_single_branch_prob=round(0.25 * trans, 9),
        unconditional_success_prob=round(trans, 9),
        unconditional_purity=round(purity, 9),
        target_bloch=_rho_to_bloch(rho_in),
        output_bloch=_rho_to_bloch(rho_uncond),
        cardinal_avg_fidelity=round(avg_cardinal, 9),
        beats_classical_limit=bool(avg_cardinal > (2.0 / 3.0) + 1e-9),
        branches=branches,
    )


def simulate_entanglement_swapping_ff(
    bell_state: Literal["phi_plus", "phi_minus", "psi_plus", "psi_minus"] = "phi_plus",
    electronic_latency_ns: float = 50.0,
    fiber_buffer_delay_ns: float = 75.0,
    trigger_optical_delay_ns: float = 0.0,
    target_optical_overhead_ns: float = 0.0,
    buffer_loss_db: float | None = None,
    fiber_loss_db_per_km: float = 0.2,
    switching_efficiency: float = 1.0,
    trigger_error_prob: float = 0.0,
    enabled: bool = True,
    target_component_ids: list[str] | None = None,
    outcome_actions: dict[str, dict[str, dict[str, Any]]] | None = None,
    rule_id: str = "ff_swapping",
) -> FeedForwardSummary:
    """Simulate 4-photon active feed-forward entanglement swapping: (1,2) & (3,4) -> (1,4)."""
    _validate_physical_ff_params(
        electronic_latency_ns=electronic_latency_ns,
        fiber_buffer_delay_ns=fiber_buffer_delay_ns,
        fiber_loss_db_per_km=fiber_loss_db_per_km,
        buffer_loss_db=buffer_loss_db,
        switching_efficiency=switching_efficiency,
        trigger_error_prob=trigger_error_prob,
    )
    causal_on_time, margin_ns, buf_len_m, loss_db, trans = _buffer_optics(
        fiber_buffer_delay_ns,
        electronic_latency_ns,
        fiber_loss_db_per_km,
        buffer_loss_db,
        trigger_optical_delay_ns=trigger_optical_delay_ns,
        target_optical_overhead_ns=target_optical_overhead_ns,
    )
    active = bool(enabled and causal_on_time)

    pair = _bell_ket(bell_state)
    psi_1234 = np.kron(pair, pair).reshape(2, 2, 2, 2)
    target_ket = _bell_ket("phi_plus")

    bell_outcomes = [
        ("Phi+", "Swap_H & Swap_H'", _bell_ket("phi_plus")),
        ("Phi-", "Swap_H & Swap_V'", _bell_ket("phi_minus")),
        ("Psi+", "Swap_V & Swap_H'", _bell_ket("psi_plus")),
        ("Psi-", "Swap_V & Swap_V'", _bell_ket("psi_minus")),
    ]

    rho_uncond = np.zeros((4, 4), dtype=np.complex128)
    rho_no_ff = np.zeros((4, 4), dtype=np.complex128)
    branches: list[FeedForwardBranchResult] = []
    action_diagnostics: list[str] = []
    comp_ids = target_component_ids or ["swap_eom"]
    actions_map = outcome_actions

    for outcome_id, click_sig, b_ket in bell_outcomes:
        b_mat = b_ket.reshape(2, 2)
        psi_14_unnorm = np.einsum("jk,ijkl->il", b_mat.conj(), psi_1234).reshape(4)
        prob = float(np.real(np.vdot(psi_14_unnorm, psi_14_unnorm)))
        psi_14 = psi_14_unnorm / math.sqrt(max(prob, 1e-15))
        rho_14_raw = np.outer(psi_14, psi_14.conj())

        best_label = "I"
        best_fid = -1.0
        for lbl, op in _PAULI_BY_LABEL.items():
            cand = np.kron(_I2, op) @ psi_14
            f = float(abs(np.vdot(target_ket, cand)) ** 2)
            if f > best_fid:
                best_fid = f
                best_label = lbl

        corr_label, corr_u, diag = _resolve_outcome_action(
            actions_map, outcome_id, comp_ids, best_label
        )
        if diag is not None:
            action_diagnostics.append(diag)
        valid_action = not corr_label.startswith("INVALID(")
        rho_14_corr = _apply_noisy_pauli_correction(
            rho_14_raw,
            corr_label,
            active=active and valid_action,
            switching_efficiency=switching_efficiency,
            trigger_error_prob=trigger_error_prob,
            on_qubit="second_of_two",
            correction_unitary=corr_u,
        )
        rho_uncond += prob * rho_14_corr
        rho_no_ff += prob * rho_14_raw

        fid = _pure_state_fidelity(target_ket, rho_14_corr)
        conc = _wootters_concurrence(rho_14_corr)
        pur = float(np.real(np.trace(rho_14_corr @ rho_14_corr)))
        actions = (
            actions_map.get(outcome_id, {})
            if actions_map is not None
            else _pauli_eom_action(comp_ids, corr_label)
        )
        disp_label, applied, commanded = _branch_action_labels(
            corr_label,
            actions,
            active=active,
            switching_efficiency=switching_efficiency,
            valid=valid_action,
        )
        branches.append(
            FeedForwardBranchResult(
                outcome_id=outcome_id,
                click_signature=click_sig,
                probability=round(prob, 9),
                correction_label=disp_label,
                applied_actions=applied,
                commanded_actions=commanded,
                branch_fidelity=round(fid, 9),
                branch_concurrence=round(conc, 9),
                branch_purity=round(pur, 9),
            )
        )

    f_uncond = _pure_state_fidelity(target_ket, rho_uncond)
    f_no_ff = _pure_state_fidelity(target_ket, rho_no_ff)
    conc_uncond = _wootters_concurrence(rho_uncond)
    conc_no_ff = _wootters_concurrence(rho_no_ff)
    purity = float(np.real(np.trace(rho_uncond @ rho_uncond)))

    return FeedForwardSummary(
        protocol="entanglement_swapping",
        rule_id=rule_id,
        enabled=enabled,
        causal_on_time=causal_on_time,
        bench_ready=not action_diagnostics and causal_on_time,
        bench_diagnostics=action_diagnostics,
        electronic_latency_ns=electronic_latency_ns,
        fiber_buffer_delay_ns=fiber_buffer_delay_ns,
        trigger_optical_delay_ns=round(trigger_optical_delay_ns, 6),
        target_arrival_ns=round(fiber_buffer_delay_ns + target_optical_overhead_ns, 6),
        trigger_arrival_ns=round(trigger_optical_delay_ns, 6),
        timing_margin_ns=round(margin_ns, 6),
        buffer_length_m=round(buf_len_m, 6),
        buffer_loss_db=round(loss_db, 6),
        buffer_transmission=round(trans, 9),
        switching_efficiency=switching_efficiency,
        trigger_error_prob=trigger_error_prob,
        unconditional_fidelity=round(f_uncond, 9),
        no_feedforward_fidelity=round(f_no_ff, 9),
        postselected_single_branch_prob=round(0.25 * trans, 9),
        unconditional_success_prob=round(trans, 9),
        unconditional_concurrence=round(conc_uncond, 9),
        no_feedforward_concurrence=round(conc_no_ff, 9),
        unconditional_purity=round(purity, 9),
        beats_classical_limit=bool(conc_uncond > 1e-6),
        branches=branches,
    )


def simulate_mbqc_cluster_ff(
    angles_deg: tuple[float, float, float] | list[float] = (30.0, 45.0, 60.0),
    electronic_latency_ns: float = 50.0,
    fiber_buffer_delay_ns: float = 75.0,
    stage_buffer_delays_ns: tuple[float, float, float] | list[float] | None = None,
    buffer_loss_db: float | None = None,
    fiber_loss_db_per_km: float = 0.2,
    switching_efficiency: float = 1.0,
    trigger_error_prob: float = 0.0,
    enabled: bool = True,
    target_component_ids: list[str] | None = None,
    rule_id: str = "ff_mbqc_cluster",
) -> FeedForwardSummary:
    """Simulate 4-qubit linear cluster MBQC executing H Rz(gamma) H Rz(beta) H Rz(alpha) |+>."""
    if len(angles_deg) != 3:
        raise ValueError("angles_deg must specify exactly 3 Euler angles [alpha, beta, gamma].")
    alpha, beta, gamma = (math.radians(float(a)) for a in angles_deg)

    if stage_buffer_delays_ns is not None:
        if len(stage_buffer_delays_ns) != 3:
            raise ValueError("stage_buffer_delays_ns must specify exactly 3 per-stage delays.")
        stage_delays = [float(d) for d in stage_buffer_delays_ns]
        for idx, d in enumerate(stage_delays, start=1):
            if d < 0.0:
                raise ValueError(f"stage_buffer_delays_ns[{idx}] must be >= 0, got {d}")
        eff_delay_ns = min(stage_delays)
        _validate_physical_ff_params(
            electronic_latency_ns=electronic_latency_ns,
            fiber_buffer_delay_ns=eff_delay_ns,
            fiber_loss_db_per_km=fiber_loss_db_per_km,
            buffer_loss_db=buffer_loss_db,
            switching_efficiency=switching_efficiency,
            trigger_error_prob=trigger_error_prob,
        )
        stage_margins = [round(d - electronic_latency_ns, 6) for d in stage_delays]
        stage_on = tuple(bool(enabled and m >= -1e-12) for m in stage_margins)
        causal_on_time = all(m >= -1e-12 for m in stage_margins)
        margin_ns = min(stage_margins)
        buf_len_m = sum(stage_delays) * _C_FIBER_M_PER_NS
        loss_db = (
            float(buffer_loss_db)
            if buffer_loss_db is not None
            else (buf_len_m / 1000.0) * float(fiber_loss_db_per_km)
        )
        trans = float(10.0 ** (-loss_db / 10.0))
        reported_delay_ns = eff_delay_ns
    else:
        _validate_physical_ff_params(
            electronic_latency_ns=electronic_latency_ns,
            fiber_buffer_delay_ns=fiber_buffer_delay_ns,
            fiber_loss_db_per_km=fiber_loss_db_per_km,
            buffer_loss_db=buffer_loss_db,
            switching_efficiency=switching_efficiency,
            trigger_error_prob=trigger_error_prob,
        )
        causal_on_time, margin_ns, buf_len_m, loss_db, trans = _buffer_optics(
            fiber_buffer_delay_ns,
            electronic_latency_ns,
            fiber_loss_db_per_km,
            buffer_loss_db,
        )
        stage_margins = [round(margin_ns, 6)] * 3
        active = bool(enabled and causal_on_time)
        stage_on = (active, active, active)
        reported_delay_ns = fiber_buffer_delay_ns

    plus = np.array([1.0, 1.0], dtype=np.complex128) / math.sqrt(2.0)
    psi_c4 = plus
    for _ in range(3):
        psi_c4 = np.kron(psi_c4, plus)
    psi_c4 = psi_c4.reshape(2, 2, 2, 2)
    for i0, i1, i2, i3 in np.ndindex(2, 2, 2, 2):
        parity = (i0 & i1) + (i1 & i2) + (i2 & i3)
        if parity % 2 == 1:
            psi_c4[i0, i1, i2, i3] *= -1.0

    target_ket = _H_GATE @ _rz(gamma) @ _H_GATE @ _rz(beta) @ _H_GATE @ _rz(alpha) @ plus

    def xy_bra(phi: float, outcome: int) -> np.ndarray:
        sign = -1.0 if outcome else 1.0
        return np.array([1.0, sign * np.exp(1.0j * phi)], dtype=np.complex128) / math.sqrt(2.0)

    def run_ensemble(
        stage_flags: tuple[bool, bool, bool],
    ) -> tuple[np.ndarray, list[FeedForwardBranchResult]]:
        s2_active, s3_active, out_active = stage_flags
        rho_acc = np.zeros((2, 2), dtype=np.complex128)
        branch_rows: list[FeedForwardBranchResult] = []
        comp_ids = target_component_ids or ["mbqc_eom"]
        for s1 in (0, 1):
            phi1 = alpha
            b1 = xy_bra(phi1, s1)
            v234 = np.einsum("i,ijkl->jkl", b1, psi_c4)
            for s2 in (0, 1):
                phi2 = ((-1.0) ** s1) * beta if s2_active else beta
                b2 = xy_bra(phi2, s2)
                v34 = np.einsum("j,jkl->kl", b2, v234)
                for s3 in (0, 1):
                    phi3 = ((-1.0) ** s2) * gamma if s3_active else gamma
                    b3 = xy_bra(phi3, s3)
                    v4 = np.einsum("k,kl->l", b3, v34)
                    prob = float(np.real(np.vdot(v4, v4)))
                    ket4 = v4 / math.sqrt(max(prob, 1e-15))
                    rho4_raw = np.outer(ket4, ket4.conj())

                    x_pow = s3 ^ s1
                    z_pow = s2
                    if x_pow and z_pow:
                        corr_lbl = "XZ"
                    elif x_pow:
                        corr_lbl = "X"
                    elif z_pow:
                        corr_lbl = "Z"
                    else:
                        corr_lbl = "I"

                    rho4_corr = _apply_noisy_pauli_correction(
                        rho4_raw,
                        corr_lbl,
                        active=out_active,
                        switching_efficiency=switching_efficiency,
                        trigger_error_prob=trigger_error_prob,
                        on_qubit="single",
                    )
                    rho_acc += prob * rho4_corr

                    fid = _pure_state_fidelity(target_ket, rho4_corr)
                    pur = float(np.real(np.trace(rho4_corr @ rho4_corr)))
                    cmd = {
                        comp_ids[0]: {
                            "phi2_deg": round(math.degrees(phi2), 3),
                            "phi3_deg": round(math.degrees(phi3), 3),
                            "pauli": corr_lbl,
                        }
                    }
                    disp_lbl, applied, commanded = _branch_action_labels(
                        corr_lbl,
                        cmd,
                        active=out_active,
                        switching_efficiency=switching_efficiency,
                    )
                    branch_rows.append(
                        FeedForwardBranchResult(
                            outcome_id=f"s={s1}{s2}{s3}",
                            click_signature=f"M1={s1}, M2={s2}, M3={s3}",
                            probability=round(prob, 9),
                            correction_label=disp_lbl,
                            applied_actions=applied,
                            commanded_actions=commanded,
                            branch_fidelity=round(fid, 9),
                            branch_purity=round(pur, 9),
                        )
                    )
        return rho_acc, branch_rows

    rho_uncond, branches = run_ensemble(stage_on)
    rho_no_ff, _ = run_ensemble((False, False, False))

    f_uncond = _pure_state_fidelity(target_ket, rho_uncond)
    f_no_ff = _pure_state_fidelity(target_ket, rho_no_ff)
    purity = float(np.real(np.trace(rho_uncond @ rho_uncond)))

    return FeedForwardSummary(
        protocol="mbqc_cluster",
        rule_id=rule_id,
        enabled=enabled,
        causal_on_time=causal_on_time,
        stage_causal_margins_ns=stage_margins,
        electronic_latency_ns=electronic_latency_ns,
        fiber_buffer_delay_ns=reported_delay_ns,
        timing_margin_ns=round(margin_ns, 6),
        buffer_length_m=round(buf_len_m, 6),
        buffer_loss_db=round(loss_db, 6),
        buffer_transmission=round(trans, 9),
        switching_efficiency=switching_efficiency,
        trigger_error_prob=trigger_error_prob,
        unconditional_fidelity=round(f_uncond, 9),
        no_feedforward_fidelity=round(f_no_ff, 9),
        postselected_single_branch_prob=round(0.125 * trans, 9),
        unconditional_success_prob=round(trans, 9),
        unconditional_purity=round(purity, 9),
        target_bloch=_rho_to_bloch(np.outer(target_ket, target_ket.conj())),
        output_bloch=_rho_to_bloch(rho_uncond),
        beats_classical_limit=bool(f_uncond > 0.99),
        branches=branches,
    )


def simulate_feedforward_protocol(rule: FeedForwardRule) -> FeedForwardSummary:
    """Dispatch a FeedForwardRule to its exact causal quantum-instrument solver."""
    if rule.protocol == "entanglement_swapping":
        return simulate_entanglement_swapping_ff(
            bell_state=rule.bell_state,
            electronic_latency_ns=rule.electronic_latency_ns,
            fiber_buffer_delay_ns=rule.fiber_buffer_delay_ns,
            trigger_optical_delay_ns=rule.trigger_optical_delay_ns,
            target_optical_overhead_ns=rule.target_optical_overhead_ns,
            buffer_loss_db=rule.buffer_loss_db,
            fiber_loss_db_per_km=rule.fiber_loss_db_per_km,
            switching_efficiency=rule.switching_efficiency,
            trigger_error_prob=rule.trigger_error_prob,
            enabled=rule.enabled,
            target_component_ids=rule.target_component_ids,
            outcome_actions=rule.outcome_actions,
            rule_id=rule.rule_id,
        )
    if rule.protocol == "mbqc_cluster":
        return simulate_mbqc_cluster_ff(
            angles_deg=rule.mbqc_angles_deg,
            electronic_latency_ns=rule.electronic_latency_ns,
            fiber_buffer_delay_ns=rule.fiber_buffer_delay_ns,
            stage_buffer_delays_ns=rule.stage_buffer_delays_ns,
            buffer_loss_db=rule.buffer_loss_db,
            fiber_loss_db_per_km=rule.fiber_loss_db_per_km,
            switching_efficiency=rule.switching_efficiency,
            trigger_error_prob=rule.trigger_error_prob,
            enabled=rule.enabled,
            target_component_ids=rule.target_component_ids,
            rule_id=rule.rule_id,
        )
    if rule.protocol == "teleportation":
        return simulate_teleportation_ff(
            input_state=rule.input_state,
            input_bloch=rule.input_bloch,
            bell_state=rule.bell_state,
            electronic_latency_ns=rule.electronic_latency_ns,
            fiber_buffer_delay_ns=rule.fiber_buffer_delay_ns,
            trigger_optical_delay_ns=rule.trigger_optical_delay_ns,
            target_optical_overhead_ns=rule.target_optical_overhead_ns,
            buffer_loss_db=rule.buffer_loss_db,
            fiber_loss_db_per_km=rule.fiber_loss_db_per_km,
            switching_efficiency=rule.switching_efficiency,
            trigger_error_prob=rule.trigger_error_prob,
            enabled=rule.enabled,
            target_component_ids=rule.target_component_ids,
            outcome_actions=rule.outcome_actions,
            rule_id=rule.rule_id,
        )
    raise ValueError(f"Unsupported feed-forward protocol '{rule.protocol}'.")


def _delay_line_delay_ns(comp: Any) -> float:
    if "delay_ns" in comp.params and int(comp.params.get("delay_bins", 1)) == 0:
        return float(comp.params["delay_ns"])
    if "delay_ps" in comp.params:
        return float(comp.params["delay_ps"]) / 1000.0
    if "delay_ns" in comp.params:
        return float(comp.params["delay_ns"])
    return 1.0


def _node_arrival_bounds_ns(
    bench: BenchState,
    fwd_adj: dict[str, set[str]],
    source_ids: list[str],
    comps_by_id: dict[str, Any],
) -> tuple[dict[str, float], dict[str, float]]:
    from liangguang.physics.optical_path import material_paths_mm, mirror_delay_mm

    c_mm_per_ns = 299.792458
    pitch_mm = float(bench.grid_pitch_mm)

    def _transit_bounds_ns(comp: Any) -> tuple[float, float]:
        _, group_mm = material_paths_mm(comp, False)
        base = group_mm / c_mm_per_ns
        if comp.type == ComponentType.MIRROR:
            base += mirror_delay_mm(comp) / c_mm_per_ns
        if comp.type == ComponentType.DELAY_LINE:
            d_ns = _delay_line_delay_ns(comp)
            pol_sel = str(comp.params.get("pol_selective", "all")).lower()
            lo = base + (d_ns if pol_sel == "all" else 0.0)
            hi = base + d_ns
            return lo, hi
        return base, base

    min_arr: dict[str, float] = {}
    max_arr: dict[str, float] = {}

    def _dfs(node: str, lo_t: float, hi_t: float, visited: set[str]) -> None:
        if node not in min_arr or lo_t < min_arr[node]:
            min_arr[node] = lo_t
        if node not in max_arr or hi_t > max_arr[node]:
            max_arr[node] = hi_t
        comp_u = comps_by_id.get(node)
        if comp_u is None:
            return
        d_lo, d_hi = _transit_bounds_ns(comp_u)
        for nxt in fwd_adj.get(node, ()):
            if nxt in visited or nxt not in comps_by_id:
                continue
            comp_v = comps_by_id[nxt]
            air_ns = (
                math.hypot((comp_v.x - comp_u.x) * pitch_mm, (comp_v.y - comp_u.y) * pitch_mm)
                * 1.00027
                / c_mm_per_ns
            )
            visited.add(nxt)
            _dfs(nxt, lo_t + d_lo + air_ns, hi_t + d_hi + air_ns, visited)
            visited.remove(nxt)

    for sid in source_ids:
        if sid in comps_by_id:
            _dfs(sid, 0.0, 0.0, {sid})

    return min_arr, max_arr


def resolve_feedforward_bench_config(bench: BenchState) -> dict[str, Any] | None:
    """Resolve live bench hardware bindings and validate feed-forward parameters as one source of truth."""
    raw = bench.graph_metadata.get("feedforward")
    if not raw:
        return None
    base_rule = FeedForwardRule.model_validate(raw)
    merged = base_rule.model_dump()

    from liangguang.core.optical_graph import bench_to_optical_graph

    comps_by_id = {c.id: c for c in bench.components}
    present_triggers = [
        cid for cid in base_rule.trigger_detectors if cid in comps_by_id and comps_by_id[cid].type == ComponentType.APD
    ]
    missing_triggers = [cid for cid in base_rule.trigger_detectors if cid not in present_triggers]
    present_targets = [
        cid for cid in base_rule.target_component_ids if cid in comps_by_id and comps_by_id[cid].type == ComponentType.EOM
    ]
    missing_targets = [cid for cid in base_rule.target_component_ids if cid not in present_targets]

    sources = [c for c in bench.components if c.type == ComponentType.PPKTP]
    entangled_states = ("phi_plus", "phi_minus", "psi_plus", "psi_minus")
    entangled_source_ok = any(
        str(c.params.get("spdc_mode", "entangled")) == "entangled"
        and str(c.params.get("entangled_state", "phi_plus")) in entangled_states
        for c in sources
    )

    graph = bench_to_optical_graph(bench)
    fwd_adj: dict[str, set[str]] = {}
    rev_adj: dict[str, set[str]] = {}
    for edge in graph.edges:
        fwd_adj.setdefault(edge.src_node, set()).add(edge.dst_node)
        rev_adj.setdefault(edge.dst_node, set()).add(edge.src_node)

    def _reachable(starts: list[str], adj: dict[str, set[str]]) -> set[str]:
        seen: set[str] = set()
        stack = list(starts)
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            stack.extend(adj.get(node, ()))
        return seen

    source_ids = [c.id for c in sources]
    from_sources = _reachable(source_ids, fwd_adj)
    target_arm_reachable = bool(present_targets) and all(t in from_sources for t in present_targets)

    upstream_of_targets = _reachable(present_targets, rev_adj)
    downstream_of_targets = _reachable(present_targets, fwd_adj)
    strictly_upstream_of_targets = (from_sources & upstream_of_targets) - set(present_targets)
    upstream_buffers = [
        comp
        for comp in bench.components
        if comp.type == ComponentType.DELAY_LINE and comp.id in strictly_upstream_of_targets
    ]
    resolved_buffer_id: str | None = None
    if base_rule.buffer_component_id and base_rule.buffer_component_id in strictly_upstream_of_targets:
        cand = comps_by_id[base_rule.buffer_component_id]
        if cand.type == ComponentType.DELAY_LINE:
            resolved_buffer_id = cand.id
    if resolved_buffer_id is None and upstream_buffers:
        resolved_buffer_id = upstream_buffers[0].id

    has_active_buffer = resolved_buffer_id is not None
    min_arr_ns, max_arr_ns = _node_arrival_bounds_ns(bench, fwd_adj, source_ids, comps_by_id)

    if has_active_buffer and resolved_buffer_id is not None:
        buf_comp = comps_by_id[resolved_buffer_id]
        merged["fiber_buffer_delay_ns"] = sum(
            _delay_line_delay_ns(b)
            for b in upstream_buffers
            if str(b.params.get("pol_selective", "all")).lower() == "all"
        )
        if "buffer_loss_db" in buf_comp.params:
            merged["buffer_loss_db"] = float(buf_comp.params["buffer_loss_db"])
    else:
        merged["fiber_buffer_delay_ns"] = 0.0

    reachable_triggers = [cid for cid in present_triggers if cid in max_arr_ns]
    reachable_targets = [cid for cid in present_targets if cid in min_arr_ns]
    trigger_arrival_ns = max((max_arr_ns[cid] for cid in reachable_triggers), default=0.0)
    target_arrival_ns = min((min_arr_ns[cid] for cid in reachable_targets), default=0.0)
    merged["trigger_optical_delay_ns"] = round(trigger_arrival_ns, 6)
    merged["target_optical_overhead_ns"] = round(
        max(0.0, target_arrival_ns - float(merged["fiber_buffer_delay_ns"])), 6
    )

    for cid in present_targets:
        comp = comps_by_id[cid]
        if "electronic_latency_ns" in comp.params:
            merged["electronic_latency_ns"] = float(comp.params["electronic_latency_ns"])
        if "switching_efficiency" in comp.params:
            merged["switching_efficiency"] = float(comp.params["switching_efficiency"])
        if "trigger_error_prob" in comp.params:
            merged["trigger_error_prob"] = float(comp.params["trigger_error_prob"])
        if "ff_enabled" in comp.params:
            merged["enabled"] = bool(comp.params["ff_enabled"])

    for src in sources:
        if "teleport_input_state" in src.params:
            merged["input_state"] = str(src.params["teleport_input_state"])
        state = str(src.params.get("entangled_state", ""))
        if state in entangled_states:
            merged["bell_state"] = state

    validated_rule = FeedForwardRule.model_validate(merged)

    upstream_of_triggers = _reachable(present_triggers, rev_adj)
    trigger_arm_nodes = from_sources & upstream_of_triggers
    trigger_has_splitter = any(
        comps_by_id[nid].type in (ComponentType.PBS, ComponentType.BS)
        for nid in trigger_arm_nodes
        if nid in comps_by_id
    )
    trigger_hwps = [
        comps_by_id[nid]
        for nid in trigger_arm_nodes
        if nid in comps_by_id and comps_by_id[nid].type == ComponentType.HWP
    ]
    trigger_basis_ok = bool(trigger_hwps) and any(
        math.sin(4.0 * math.radians(float(h.params.get("angle_deg", 0.0)))) ** 2 > 1e-6
        for h in trigger_hwps
    )
    output_detectors = [
        nid
        for nid in downstream_of_targets
        if nid in comps_by_id and comps_by_id[nid].type == ComponentType.APD and nid not in present_triggers
    ]

    return {
        "rule": validated_rule,
        "resolved_buffer_id": resolved_buffer_id,
        "has_active_buffer": has_active_buffer,
        "target_arrival_ns": round(target_arrival_ns, 6),
        "trigger_arrival_ns": round(trigger_arrival_ns, 6),
        "present_triggers": present_triggers,
        "missing_triggers": missing_triggers,
        "present_targets": present_targets,
        "missing_targets": missing_targets,
        "output_detectors": output_detectors,
        "has_source": bool(sources),
        "entangled_source_ok": entangled_source_ok,
        "target_arm_reachable": target_arm_reachable,
        "trigger_has_splitter": trigger_has_splitter,
        "trigger_basis_ok": trigger_basis_ok,
    }


def attach_feedforward_to_result(
    bench: BenchState, sim: SimulationResult
) -> SimulationResult:
    """Evaluate bench.graph_metadata['feedforward'] gated on live bench optics without overwriting physical bench metrics."""
    cfg = resolve_feedforward_bench_config(bench)
    if cfg is None:
        return sim

    rule: FeedForwardRule = cfg["rule"]
    ideal_summary = simulate_feedforward_protocol(rule)
    ideal_payload = ideal_summary.model_dump(mode="json")

    apd_by_id = {a.detector_id: a for a in sim.apds}
    present_triggers: list[str] = cfg["present_triggers"]
    output_detectors: list[str] = cfg["output_detectors"]
    trigger_rates = [
        float(apd_by_id[cid].signal_rate_hz) if cid in apd_by_id else 0.0
        for cid in present_triggers
    ]
    trigger_signal_hz = float(sum(trigger_rates))
    output_signal_hz = float(
        sum(float(apd_by_id[cid].signal_rate_hz) for cid in output_detectors if cid in apd_by_id)
    )

    hard_faults: list[str] = []
    control_faults: list[str] = []

    if not cfg["has_source"]:
        hard_faults.append("MISSING_SOURCE: No PPKTP source on the bench.")
    elif not cfg["entangled_source_ok"]:
        control_faults.append("UNENTANGLED_RESOURCE: PPKTP source is not in an entangled Bell state.")

    if cfg["missing_triggers"] or not present_triggers:
        hard_faults.append(
            f"MISSING_TRIGGER_DETECTOR: Unresolved trigger detectors {cfg['missing_triggers'] or rule.trigger_detectors}."
        )
    elif trigger_signal_hz <= 1e-9:
        hard_faults.append("ZERO_TRIGGER_SIGNAL: Trigger detectors receive zero optical signal.")
    elif any(rate <= 1e-9 for rate in trigger_rates):
        control_faults.append("INCOMPLETE_TRIGGER_PORTS: At least one trigger APD receives zero optical signal.")

    if cfg["missing_targets"] or not cfg["present_targets"]:
        control_faults.append(
            f"MISSING_TARGET_MODULATOR: Unresolved target modulators {cfg['missing_targets'] or rule.target_component_ids}."
        )
    elif not cfg["target_arm_reachable"] or (output_detectors and output_signal_hz <= 1e-9):
        hard_faults.append("UNREACHABLE_TARGET_ARM: Target feed-forward arm receives zero optical signal.")

    if not cfg["trigger_has_splitter"]:
        control_faults.append("MISSING_TRIGGER_SPLITTER: No PBS/BS analyzer on the trigger arm.")
    if not cfg["trigger_basis_ok"]:
        control_faults.append("NON_DIAGONAL_TRIGGER_BASIS: Trigger arm lacks a rotated HWP diagonal Bell analyzer.")
    if not cfg["has_active_buffer"]:
        control_faults.append(
            "MISSING_BUFFER_DELAY_LINE: No active upstream DELAY_LINE before the target modulator."
        )
    if ideal_summary.bench_diagnostics:
        control_faults.extend(ideal_summary.bench_diagnostics)
    if not ideal_summary.causal_on_time:
        control_faults.append(
            f"CAUSAL_TIMING_VIOLATION: Target arrival {cfg['target_arrival_ns']:.3f} ns < "
            f"trigger {cfg['trigger_arrival_ns']:.3f} ns + electronics {rule.electronic_latency_ns:.3f} ns "
            f"(margin {ideal_summary.timing_margin_ns:+.3f} ns)."
        )

    diagnostics = hard_faults + control_faults
    if hard_faults:
        summary = ideal_summary.model_copy(
            update={
                "evaluation_scope": "bench_gated_protocol",
                "bench_ready": False,
                "bench_diagnostics": diagnostics,
                "causal_on_time": False,
                "trigger_signal_hz": round(trigger_signal_hz, 6),
                "output_signal_hz": round(output_signal_hz, 6),
                "resolved_buffer_id": cfg["resolved_buffer_id"],
                "unconditional_fidelity": 0.0,
                "unconditional_success_prob": 0.0,
                "postselected_single_branch_prob": 0.0,
                "unconditional_concurrence": 0.0 if rule.protocol == "entanglement_swapping" else None,
                "unconditional_purity": 0.0,
                "output_bloch": None,
                "cardinal_avg_fidelity": 0.0 if rule.protocol == "teleportation" else None,
                "beats_classical_limit": False,
                "branches": [],
                "ideal_protocol": ideal_payload,
            }
        )
    elif control_faults:
        degraded_rule = rule.model_copy(update={"enabled": False})
        degraded = simulate_feedforward_protocol(degraded_rule)
        summary = degraded.model_copy(
            update={
                "evaluation_scope": "bench_gated_protocol",
                "bench_ready": False,
                "bench_diagnostics": diagnostics,
                "trigger_signal_hz": round(trigger_signal_hz, 6),
                "output_signal_hz": round(output_signal_hz, 6),
                "resolved_buffer_id": cfg["resolved_buffer_id"],
                "beats_classical_limit": False,
                "ideal_protocol": ideal_payload,
            }
        )
    else:
        summary = ideal_summary.model_copy(
            update={
                "evaluation_scope": "bench_gated_protocol",
                "bench_ready": True,
                "bench_diagnostics": [],
                "trigger_signal_hz": round(trigger_signal_hz, 6),
                "output_signal_hz": round(output_signal_hz, 6),
                "resolved_buffer_id": cfg["resolved_buffer_id"],
                "ideal_protocol": ideal_payload,
            }
        )

    if "feedforward" not in sim.active_dofs:
        sim.active_dofs.append("feedforward")
    sim.multidof["feedforward"] = summary.model_dump(mode="json")
    return sim
