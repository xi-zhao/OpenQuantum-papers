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
    protocol: Literal[
        "teleportation", "entanglement_swapping", "mbqc_cluster", "custom"
    ] = "teleportation"
    trigger_detectors: list[str] = Field(default_factory=list)
    target_component_ids: list[str] = Field(default_factory=list)
    outcome_actions: dict[str, dict[str, dict[str, Any]]] = Field(default_factory=dict)
    electronic_latency_ns: float = Field(default=50.0, ge=0.0)
    fiber_buffer_delay_ns: float = Field(default=75.0, ge=0.0)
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
    branch_fidelity: float
    branch_concurrence: float | None = None
    branch_purity: float


class FeedForwardSummary(BaseModel):
    """Complete feed-forward quantum-instrument evaluation summary."""

    protocol: str
    rule_id: str
    enabled: bool
    causal_on_time: bool
    electronic_latency_ns: float
    fiber_buffer_delay_ns: float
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


def _buffer_optics(
    fiber_buffer_delay_ns: float,
    electronic_latency_ns: float,
    fiber_loss_db_per_km: float,
    buffer_loss_db: float | None,
) -> tuple[bool, float, float, float, float]:
    causal_on_time = fiber_buffer_delay_ns >= electronic_latency_ns - 1e-12
    timing_margin_ns = fiber_buffer_delay_ns - electronic_latency_ns
    buffer_length_m = fiber_buffer_delay_ns * _C_FIBER_M_PER_NS
    loss_db = (
        float(buffer_loss_db)
        if buffer_loss_db is not None
        else (buffer_length_m / 1000.0) * float(fiber_loss_db_per_km)
    )
    transmission = float(10.0 ** (-loss_db / 10.0))
    return causal_on_time, timing_margin_ns, buffer_length_m, loss_db, transmission


def _apply_noisy_pauli_correction(
    rho: np.ndarray,
    correct_label: str,
    *,
    active: bool,
    switching_efficiency: float,
    trigger_error_prob: float,
    on_qubit: Literal["single", "second_of_two"] = "single",
) -> np.ndarray:
    """Apply conditional Pauli correction with switching efficiency & trigger error CPTP map."""
    def lift(op: np.ndarray) -> np.ndarray:
        return op if on_qubit == "single" else np.kron(_I2, op)

    if not active:
        return rho.copy()

    u_ok = lift(_PAULI_BY_LABEL[correct_label])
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
    outcome_actions: dict[str, dict[str, dict[str, Any]]],
) -> tuple[np.ndarray, np.ndarray, list[FeedForwardBranchResult]]:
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

    for outcome_id, click_sig, b_ket in bell_outcomes:
        # Kraus projection K_m = (<b_ket|_12 ⊗ I_3)
        proj = np.kron(b_ket.conj()[None, :], _I2)  # shape (2, 8)
        rho_bob_unnorm = proj @ rho_123 @ proj.conj().T
        prob = float(np.real(np.trace(rho_bob_unnorm)))
        rho_bob_raw = rho_bob_unnorm / max(prob, 1e-15)

        corr_label = recovery_table[outcome_id]
        rho_bob_corr = _apply_noisy_pauli_correction(
            rho_bob_raw,
            corr_label,
            active=active,
            switching_efficiency=switching_efficiency,
            trigger_error_prob=trigger_error_prob,
            on_qubit="single",
        )
        rho_uncond += prob * rho_bob_corr
        rho_no_ff += prob * rho_bob_raw

        fid = _density_fidelity(rho_in, rho_bob_corr)
        pur = float(np.real(np.trace(rho_bob_corr @ rho_bob_corr)))
        actions = outcome_actions.get(
            outcome_id, _pauli_eom_action(target_comp_ids, corr_label)
        )
        branches.append(
            FeedForwardBranchResult(
                outcome_id=outcome_id,
                click_signature=click_sig,
                probability=round(prob, 9),
                correction_label=corr_label if active else f"MISSED({corr_label})",
                applied_actions=actions if active else {},
                branch_fidelity=round(fid, 9),
                branch_purity=round(pur, 9),
            )
        )

    return rho_uncond, rho_no_ff, branches


def simulate_teleportation_ff(
    input_state: str = "D",
    input_bloch: list[float] | None = None,
    bell_state: Literal["phi_plus", "phi_minus", "psi_plus", "psi_minus"] = "phi_plus",
    electronic_latency_ns: float = 50.0,
    fiber_buffer_delay_ns: float = 75.0,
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
    causal_on_time, margin_ns, buf_len_m, loss_db, trans = _buffer_optics(
        fiber_buffer_delay_ns,
        electronic_latency_ns,
        fiber_loss_db_per_km,
        buffer_loss_db,
    )
    active = bool(enabled and causal_on_time)

    if input_bloch is not None:
        rho_in = _bloch_to_rho(input_bloch)
    else:
        ket = _state_ket(input_state)
        rho_in = np.outer(ket, ket.conj())

    rho_uncond, rho_no_ff, branches = _teleportation_single(
        rho_in,
        bell_state,
        active=active,
        switching_efficiency=switching_efficiency,
        trigger_error_prob=trigger_error_prob,
        target_comp_ids=target_component_ids or ["ff_mod"],
        outcome_actions=outcome_actions or {},
    )

    f_uncond = _density_fidelity(rho_in, rho_uncond)
    f_no_ff = _density_fidelity(rho_in, rho_no_ff)
    purity = float(np.real(np.trace(rho_uncond @ rho_uncond)))

    # 6-cardinal-state average fidelity vs. 2/3 classical measure-and-prepare bound
    cardinal_fids = []
    for lbl in _CARDINAL_STATES:
        k = _state_ket(lbl)
        r_c = np.outer(k, k.conj())
        r_out, _, _ = _teleportation_single(
            r_c,
            bell_state,
            active=active,
            switching_efficiency=switching_efficiency,
            trigger_error_prob=trigger_error_prob,
            target_comp_ids=target_component_ids or ["ff_mod"],
            outcome_actions=outcome_actions or {},
        )
        cardinal_fids.append(_pure_state_fidelity(k, r_out))
    avg_cardinal = float(np.mean(cardinal_fids))

    return FeedForwardSummary(
        protocol="teleportation",
        rule_id=rule_id,
        enabled=enabled,
        causal_on_time=causal_on_time,
        electronic_latency_ns=electronic_latency_ns,
        fiber_buffer_delay_ns=fiber_buffer_delay_ns,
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
    causal_on_time, margin_ns, buf_len_m, loss_db, trans = _buffer_optics(
        fiber_buffer_delay_ns,
        electronic_latency_ns,
        fiber_loss_db_per_km,
        buffer_loss_db,
    )
    active = bool(enabled and causal_on_time)

    # Initial 4-qubit state |bell>_12 ⊗ |bell>_34 -> reshape to (q1, q2, q3, q4)
    pair = _bell_ket(bell_state)
    psi_1234 = np.kron(pair, pair).reshape(2, 2, 2, 2)
    target_ket = _bell_ket("phi_plus")

    bell_outcomes = [
        ("Phi+", "Swap_H & Swap_H'", _bell_ket("phi_plus")),
        ("Phi-", "Swap_H & Swap_V'", _bell_ket("phi_minus")),
        ("Psi+", "Swap_V & Swap_H'", _bell_ket("psi_plus")),
        ("Psi-", "Swap_V & Swap_V'", _bell_ket("psi_minus")),
    ]

    # Since two identical Bell pairs swap to |Phi+>, |Phi->, |Psi+>, |Psi-> matching BSM outcome!
    # Verify exact correction dynamically from the projected branch so every bell_state is exact.
    rho_uncond = np.zeros((4, 4), dtype=np.complex128)
    rho_no_ff = np.zeros((4, 4), dtype=np.complex128)
    branches: list[FeedForwardBranchResult] = []
    comp_ids = target_component_ids or ["swap_eom"]
    actions_map = outcome_actions or {}

    for outcome_id, click_sig, b_ket in bell_outcomes:
        b_mat = b_ket.reshape(2, 2)
        # Contract middle qubits (q2, q3) with <b_ket|
        psi_14_unnorm = np.einsum("jk,ijkl->il", b_mat.conj(), psi_1234).reshape(4)
        prob = float(np.real(np.vdot(psi_14_unnorm, psi_14_unnorm)))
        psi_14 = psi_14_unnorm / math.sqrt(max(prob, 1e-15))
        rho_14_raw = np.outer(psi_14, psi_14.conj())

        # Determine exact local Pauli on qubit 4 that maps psi_14 -> |Phi+>_14
        best_label = "I"
        best_fid = -1.0
        for lbl, op in _PAULI_BY_LABEL.items():
            cand = np.kron(_I2, op) @ psi_14
            f = float(abs(np.vdot(target_ket, cand)) ** 2)
            if f > best_fid:
                best_fid = f
                best_label = lbl

        rho_14_corr = _apply_noisy_pauli_correction(
            rho_14_raw,
            best_label,
            active=active,
            switching_efficiency=switching_efficiency,
            trigger_error_prob=trigger_error_prob,
            on_qubit="second_of_two",
        )
        rho_uncond += prob * rho_14_corr
        rho_no_ff += prob * rho_14_raw

        fid = _pure_state_fidelity(target_ket, rho_14_corr)
        conc = _wootters_concurrence(rho_14_corr)
        pur = float(np.real(np.trace(rho_14_corr @ rho_14_corr)))
        actions = actions_map.get(outcome_id, _pauli_eom_action(comp_ids, best_label))
        branches.append(
            FeedForwardBranchResult(
                outcome_id=outcome_id,
                click_signature=click_sig,
                probability=round(prob, 9),
                correction_label=best_label if active else f"MISSED({best_label})",
                applied_actions=actions if active else {},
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
        electronic_latency_ns=electronic_latency_ns,
        fiber_buffer_delay_ns=fiber_buffer_delay_ns,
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

    causal_on_time, margin_ns, buf_len_m, loss_db, trans = _buffer_optics(
        fiber_buffer_delay_ns,
        electronic_latency_ns,
        fiber_loss_db_per_km,
        buffer_loss_db,
    )
    active = bool(enabled and causal_on_time)

    # Construct exact 4-qubit linear cluster state |C_4> = CZ_12 CZ_23 CZ_34 |+>^4
    plus = np.array([1.0, 1.0], dtype=np.complex128) / math.sqrt(2.0)
    psi_c4 = plus
    for _ in range(3):
        psi_c4 = np.kron(psi_c4, plus)
    psi_c4 = psi_c4.reshape(2, 2, 2, 2)
    # Apply CZ between adjacent pairs (0,1), (1,2), (2,3)
    for i0, i1, i2, i3 in np.ndindex(2, 2, 2, 2):
        parity = (i0 & i1) + (i1 & i2) + (i2 & i3)
        if parity % 2 == 1:
            psi_c4[i0, i1, i2, i3] *= -1.0

    # Target single-qubit state: H Rz(gamma) H Rz(beta) H Rz(alpha) |+>
    target_ket = _H_GATE @ _rz(gamma) @ _H_GATE @ _rz(beta) @ _H_GATE @ _rz(alpha) @ plus

    def xy_bra(phi: float, outcome: int) -> np.ndarray:
        # |s>_phi = (|0> + (-1)^s e^{-i phi} |1>) / sqrt(2)  =>  <s|_phi has +e^{+i phi}
        sign = -1.0 if outcome else 1.0
        return np.array([1.0, sign * np.exp(1.0j * phi)], dtype=np.complex128) / math.sqrt(2.0)

    def run_ensemble(use_adaptive: bool) -> tuple[np.ndarray, list[FeedForwardBranchResult]]:
        rho_acc = np.zeros((2, 2), dtype=np.complex128)
        branch_rows: list[FeedForwardBranchResult] = []
        comp_ids = target_component_ids or ["mbqc_eom"]
        for s1 in (0, 1):
            phi1 = alpha
            b1 = xy_bra(phi1, s1)
            # Contract qubit 0 -> shape (2, 2, 2)
            v234 = np.einsum("i,ijkl->jkl", b1, psi_c4)
            for s2 in (0, 1):
                phi2 = ((-1.0) ** s1) * beta if use_adaptive else beta
                b2 = xy_bra(phi2, s2)
                v34 = np.einsum("j,jkl->kl", b2, v234)
                for s3 in (0, 1):
                    phi3 = ((-1.0) ** s2) * gamma if use_adaptive else gamma
                    b3 = xy_bra(phi3, s3)
                    v4 = np.einsum("k,kl->l", b3, v34)
                    prob = float(np.real(np.vdot(v4, v4)))
                    ket4 = v4 / math.sqrt(max(prob, 1e-15))
                    rho4_raw = np.outer(ket4, ket4.conj())

                    # Exact Pauli byproduct on qubit 4: B = X^(s3 xor s1) Z^s2
                    # Correction U_corr = Z^s2 X^(s3 xor s1) (up to global phase)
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
                        active=use_adaptive,
                        switching_efficiency=switching_efficiency,
                        trigger_error_prob=trigger_error_prob,
                        on_qubit="single",
                    )
                    rho_acc += prob * rho4_corr

                    fid = _pure_state_fidelity(target_ket, rho4_corr)
                    pur = float(np.real(np.trace(rho4_corr @ rho4_corr)))
                    branch_rows.append(
                        FeedForwardBranchResult(
                            outcome_id=f"s={s1}{s2}{s3}",
                            click_signature=f"M1={s1}, M2={s2}, M3={s3}",
                            probability=round(prob, 9),
                            correction_label=corr_lbl if use_adaptive else f"MISSED({corr_lbl})",
                            applied_actions=(
                                {
                                    comp_ids[0]: {
                                        "phi2_deg": round(math.degrees(phi2), 3),
                                        "phi3_deg": round(math.degrees(phi3), 3),
                                        "pauli": corr_lbl,
                                    }
                                }
                                if use_adaptive
                                else {}
                            ),
                            branch_fidelity=round(fid, 9),
                            branch_purity=round(pur, 9),
                        )
                    )
        return rho_acc, branch_rows

    rho_uncond, branches = run_ensemble(active)
    rho_no_ff, _ = run_ensemble(False)

    f_uncond = _pure_state_fidelity(target_ket, rho_uncond)
    f_no_ff = _pure_state_fidelity(target_ket, rho_no_ff)
    purity = float(np.real(np.trace(rho_uncond @ rho_uncond)))

    return FeedForwardSummary(
        protocol="mbqc_cluster",
        rule_id=rule_id,
        enabled=enabled,
        causal_on_time=causal_on_time,
        electronic_latency_ns=electronic_latency_ns,
        fiber_buffer_delay_ns=fiber_buffer_delay_ns,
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
            buffer_loss_db=rule.buffer_loss_db,
            fiber_loss_db_per_km=rule.fiber_loss_db_per_km,
            switching_efficiency=rule.switching_efficiency,
            trigger_error_prob=rule.trigger_error_prob,
            enabled=rule.enabled,
            target_component_ids=rule.target_component_ids,
            rule_id=rule.rule_id,
        )
    # teleportation or custom (defaults to teleportation instrument)
    return simulate_teleportation_ff(
        input_state=rule.input_state,
        input_bloch=rule.input_bloch,
        bell_state=rule.bell_state,
        electronic_latency_ns=rule.electronic_latency_ns,
        fiber_buffer_delay_ns=rule.fiber_buffer_delay_ns,
        buffer_loss_db=rule.buffer_loss_db,
        fiber_loss_db_per_km=rule.fiber_loss_db_per_km,
        switching_efficiency=rule.switching_efficiency,
        trigger_error_prob=rule.trigger_error_prob,
        enabled=rule.enabled,
        target_component_ids=rule.target_component_ids,
        outcome_actions=rule.outcome_actions,
        rule_id=rule.rule_id,
    )


def attach_feedforward_to_result(
    bench: BenchState, sim: SimulationResult
) -> SimulationResult:
    """Evaluate bench.graph_metadata['feedforward'] with live bench overrides and attach to SimulationResult."""
    raw = bench.graph_metadata.get("feedforward")
    if not raw:
        return sim
    rule = FeedForwardRule.model_validate(raw)

    # Allow live optical-bench component parameters to override feed-forward hardware settings
    for comp in bench.components:
        if comp.type == ComponentType.DELAY_LINE and "delay_ns" in comp.params:
            rule.fiber_buffer_delay_ns = float(comp.params["delay_ns"])
            if "buffer_loss_db" in comp.params:
                rule.buffer_loss_db = float(comp.params["buffer_loss_db"])
        elif comp.type == ComponentType.EOM and comp.id in rule.target_component_ids:
            if "electronic_latency_ns" in comp.params:
                rule.electronic_latency_ns = float(comp.params["electronic_latency_ns"])
            if "switching_efficiency" in comp.params:
                rule.switching_efficiency = float(comp.params["switching_efficiency"])
            if "trigger_error_prob" in comp.params:
                rule.trigger_error_prob = float(comp.params["trigger_error_prob"])
            if "ff_enabled" in comp.params:
                rule.enabled = bool(comp.params["ff_enabled"])
        elif comp.type == ComponentType.PPKTP:
            if "teleport_input_state" in comp.params:
                rule.input_state = str(comp.params["teleport_input_state"])
            if "entangled_state" in comp.params and comp.params["entangled_state"] in (
                "phi_plus",
                "phi_minus",
                "psi_plus",
                "psi_minus",
            ):
                rule.bell_state = str(comp.params["entangled_state"])  # type: ignore[assignment]

    summary = simulate_feedforward_protocol(rule)
    if "feedforward" not in sim.active_dofs:
        sim.active_dofs.append("feedforward")
    sim.multidof["feedforward"] = summary.model_dump(mode="json")
    if summary.protocol == "entanglement_swapping" and summary.unconditional_concurrence is not None:
        sim.concurrence = summary.unconditional_concurrence
        sim.bell_fidelity_phi_plus = summary.unconditional_fidelity
    return sim
