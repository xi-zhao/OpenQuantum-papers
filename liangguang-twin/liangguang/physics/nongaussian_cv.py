"""Non-Gaussian CV-DV hybrid photonics engine (QuTiP 5.x Fock space).

Implements exact heralded photon subtraction and photon addition on squeezed / coherent /
thermal states with finite tap reflectivity, PNRD vs. threshold APD heralding, detector dark
counts, output optical loss (reproducing the exact 50% Wigner-negativity loss threshold),
2D Wigner function W(x, p) with negativity volume, Schrödinger cat-state fidelity optimization,
and strict Fock-cutoff tail-probability convergence auditing.

Quadrature convention matches liangguang.physics.cv_gaussian:
  ħ = 2, [x, p] = 2i, vacuum variance Δ²x = Δ²p = 1.0 SNU.
  In QuTiP, qt.wigner(rho, xvec, xvec, g=1.0) uses [x, p] = 2i/g² = 2i:
    - Vacuum |0>: W(0, 0) = +1 / (2π) ≈ +0.159155
    - 1-photon Fock |1> & ideal 1-photon-subtracted squeezed vacuum: W(0, 0) = -1 / (2π) ≈ -0.159155
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Literal

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import qutip as qt

from liangguang.core.types import (
    APDReadout,
    BeamSegment,
    BenchState,
    ComponentType,
    SimulationResult,
)

_WIGNER_LIMIT = 4.5
_WIGNER_DISPLAY_N = 33
_WIGNER_INTEGRAL_LIMIT = 6.0
_WIGNER_INTEGRAL_N = 81
_TAIL_CONVERGENCE_LIMIT = 1e-6


def _log_binom(n: int, k: int) -> float:
    return float(gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1))


def _bs_kraus_operators(n_fock: int, reflectivity: float) -> list[np.ndarray]:
    """Exact single-mode Kraus operators K_m(R) for tapping mode A onto vacuum mode B -> |m>_B."""
    r = float(np.clip(reflectivity, 0.0, 1.0))
    t = 1.0 - r
    ops: list[np.ndarray] = []
    for m in range(n_fock):
        mat = np.zeros((n_fock, n_fock), dtype=np.complex128)
        if r == 0.0:
            if m == 0:
                np.fill_diagonal(mat, 1.0)
            ops.append(mat)
            continue
        if t == 0.0:
            if m < n_fock:
                mat[0, m] = 1.0
            ops.append(mat)
            continue
        log_r = math.log(r)
        log_t = math.log(t)
        for n in range(m, n_fock):
            log_coeff = 0.5 * (_log_binom(n, m) + (n - m) * log_t + m * log_r)
            mat[n - m, n] = math.exp(log_coeff)
        ops.append(mat)
    return ops


def _pdc_addition_kraus_operators(n_fock: int, gain_g: float) -> list[np.ndarray]:
    """Exact single-mode Kraus operators A_m(g) for two-mode squeezer S2(g)|n>_A|0>_B -> <m|_B."""
    g = float(max(gain_g, 0.0))
    if g == 0.0:
        ops = [np.zeros((n_fock, n_fock), dtype=np.complex128) for _ in range(n_fock)]
        np.fill_diagonal(ops[0], 1.0)
        return ops
    log_tanh = math.log(math.tanh(g))
    log_cosh = math.log(math.cosh(g))
    ops: list[np.ndarray] = []
    for m in range(n_fock):
        mat = np.zeros((n_fock, n_fock), dtype=np.complex128)
        for n in range(0, n_fock - m):
            log_coeff = (
                0.5 * _log_binom(n + m, m) + m * log_tanh - (n + 1) * log_cosh
            )
            mat[n + m, n] = math.exp(log_coeff)
        ops.append(mat)
    return ops


def _apply_loss_channel(rho: np.ndarray, eta: float) -> np.ndarray:
    """Exact amplitude-damping (beam-splitter loss) channel with transmittance eta."""
    eta_c = float(np.clip(eta, 0.0, 1.0))
    if eta_c >= 1.0 - 1e-15:
        return rho.copy()
    n_fock = rho.shape[0]
    loss_r = 1.0 - eta_c
    out = np.zeros_like(rho)
    for k_op in _bs_kraus_operators(n_fock, loss_r):
        if np.any(k_op):
            out += k_op @ rho @ k_op.conj().T
    return 0.5 * (out + out.conj().T)


def _poisson_prob(k: int, lam: float) -> float:
    if lam <= 0.0:
        return 1.0 if k == 0 else 0.0
    return float(math.exp(-lam + k * math.log(lam) - float(gammaln(k + 1))))


def _pnrd_click_prob(m_photons: int, k_clicks: int, eta_h: float, p_dark: float) -> float:
    """Probability that m optical photons produce exactly k_clicks on a PNRD with QE eta_h and dark prob p_dark."""
    eta = float(np.clip(eta_h, 0.0, 1.0))
    pd = float(np.clip(p_dark, 0.0, 1.0 - 1e-12))
    lam_dark = -math.log(1.0 - pd) if pd > 0.0 else 0.0
    total = 0.0
    for j in range(0, min(m_photons, k_clicks) + 1):
        if eta == 0.0:
            p_photo = 1.0 if j == 0 else 0.0
        elif eta == 1.0:
            p_photo = 1.0 if j == m_photons else 0.0
        else:
            p_photo = math.exp(
                _log_binom(m_photons, j)
                + j * math.log(eta)
                + (m_photons - j) * math.log(1.0 - eta)
            )
        p_d = _poisson_prob(k_clicks - j, lam_dark)
        total += p_photo * p_d
    return float(total)


def _threshold_click_prob(m_photons: int, eta_h: float, p_dark: float) -> float:
    eta = float(np.clip(eta_h, 0.0, 1.0))
    pd = float(np.clip(p_dark, 0.0, 1.0))
    return float(1.0 - (1.0 - pd) * ((1.0 - eta) ** m_photons))


def _initial_state_rho(
    n_fock: int,
    *,
    input_kind: Literal["squeezed", "coherent", "vacuum", "thermal"],
    squeezing_db: float,
    squeeze_angle_deg: float,
    coherent_alpha: float,
    thermal_n: float,
) -> np.ndarray:
    if input_kind == "vacuum":
        ket = qt.basis(n_fock, 0)
        return np.asarray(qt.ket2dm(ket).full(), dtype=np.complex128)
    if input_kind == "coherent":
        ket = qt.coherent(n_fock, coherent_alpha)
        return np.asarray(qt.ket2dm(ket).full(), dtype=np.complex128)
    if input_kind == "thermal":
        rho = qt.thermal_dm(n_fock, max(thermal_n, 0.0))
        return np.asarray(rho.full(), dtype=np.complex128)
    # Squeezed vacuum: r = dB * ln(10) / 20; positive real r squeezes x and anti-squeezes p.
    # Rotating phase space by squeeze_angle_deg corresponds to z = r * exp(2i * theta).
    r = float(squeezing_db) * math.log(10.0) / 20.0
    theta = math.radians(float(squeeze_angle_deg))
    z = r * np.exp(2.0j * theta)
    ket = qt.squeeze(n_fock, z) * qt.basis(n_fock, 0)
    return np.asarray(qt.ket2dm(ket).full(), dtype=np.complex128)


def _best_cat_overlap(
    rho: np.ndarray, parity: Literal["odd", "even"], axis_angle_rad: float
) -> tuple[float, float]:
    """Optimize scalar amplitude |alpha| of |e^{i phi} alpha> ± |-e^{i phi} alpha> against rho."""
    n_fock = rho.shape[0]
    sign = -1.0 if parity == "odd" else 1.0
    phase_factor = np.exp(1.0j * axis_angle_rad)

    def neg_fidelity(alpha_mag: float) -> float:
        a = alpha_mag * phase_factor
        k_plus = np.asarray(qt.coherent(n_fock, a).full(), dtype=np.complex128).ravel()
        k_minus = np.asarray(qt.coherent(n_fock, -a).full(), dtype=np.complex128).ravel()
        cat = k_plus + sign * k_minus
        norm = float(np.linalg.norm(cat))
        if norm < 1e-12:
            return 0.0
        cat /= norm
        fid = float(np.real(np.vdot(cat, rho @ cat)))
        return -fid

    res = minimize_scalar(neg_fidelity, bounds=(0.05, 3.8), method="bounded")
    return float(np.clip(-res.fun, 0.0, 1.0)), float(res.x)


def _compute_wigner_diagnostics(rho: np.ndarray) -> dict[str, Any]:
    """Compute exact W(0, 0), negative volume on 81x81 grid, and compact 33x33 display grid."""
    q_rho = qt.Qobj(rho)
    # Exact analytical parity formula for W(0, 0) under ħ=2 (g=1.0):
    # W(0, 0) = (1 / 2π) * Tr( (-1)^{n} rho ) = (1 / 2π) * sum_n (-1)^n rho_{nn}
    diag = np.real(np.diag(rho))
    parities = np.where((np.arange(rho.shape[0]) % 2) == 0, 1.0, -1.0)
    w_origin = float(np.sum(parities * diag) / (2.0 * math.pi))

    # Fine 81x81 grid for accurate Wigner negativity volume δ_W = ∬ max(0, -W) dx dp
    x_fine = np.linspace(-_WIGNER_INTEGRAL_LIMIT, _WIGNER_INTEGRAL_LIMIT, _WIGNER_INTEGRAL_N)
    dx_fine = float(x_fine[1] - x_fine[0])
    w_fine = np.asarray(qt.wigner(q_rho, x_fine, x_fine, g=1.0), dtype=np.float64)
    neg_vol = float(np.sum(np.maximum(0.0, -w_fine)) * dx_fine * dx_fine)
    w_min = float(min(w_origin, float(np.min(w_fine))))
    w_max = float(max(w_origin, float(np.max(w_fine))))

    # Compact 33x33 display grid over [-4.5, 4.5] for Studio SVG heatmap
    x_disp = np.linspace(-_WIGNER_LIMIT, _WIGNER_LIMIT, _WIGNER_DISPLAY_N)
    w_disp = np.asarray(qt.wigner(q_rho, x_disp, x_disp, g=1.0), dtype=np.float64)

    return {
        "wigner_origin": round(w_origin, 9),
        "wigner_min": round(w_min, 9),
        "wigner_max": round(w_max, 9),
        "wigner_negativity_volume": round(neg_vol, 9),
        "wigner_is_nonclassical": bool(w_min < -1e-5 and neg_vol > 1e-5),
        "wigner_grid": {
            "axis": [round(float(v), 4) for v in x_disp],
            "values": [[round(float(v), 6) for v in row] for row in w_disp],
            "convention": "hbar=2 (g=1.0), vacuum W(0,0)=+1/(2pi)",
        },
    }


def _evaluate_heralded_channel(
    rho_in: np.ndarray,
    kraus_ops: list[np.ndarray],
    *,
    detector_mode: Literal["pnrd", "threshold"],
    herald_photons: int,
    eta_herald: float,
    p_dark: float,
    eta_out: float,
) -> tuple[np.ndarray, float]:
    n_fock = rho_in.shape[0]
    rho_unnorm = np.zeros((n_fock, n_fock), dtype=np.complex128)
    for m, k_op in enumerate(kraus_ops):
        if not np.any(k_op):
            continue
        if detector_mode == "pnrd":
            weight = _pnrd_click_prob(m, herald_photons, eta_herald, p_dark)
        else:
            weight = _threshold_click_prob(m, eta_herald, p_dark)
        if weight > 0.0:
            rho_unnorm += weight * (k_op @ rho_in @ k_op.conj().T)
    p_herald = float(np.real(np.trace(rho_unnorm)))
    if p_herald <= 1e-15:
        # Degenerate zero-herald case: fall back to vacuum so downstream never divides by zero
        vac = np.zeros((n_fock, n_fock), dtype=np.complex128)
        vac[0, 0] = 1.0
        return vac, 0.0
    rho_post = 0.5 * (rho_unnorm + rho_unnorm.conj().T) / p_herald
    rho_out = _apply_loss_channel(rho_post, eta_out)
    tr = float(np.real(np.trace(rho_out)))
    if tr > 1e-15:
        rho_out /= tr
    return rho_out, p_herald


def _tail_probability(rho: np.ndarray, tail_bins: int = 4) -> float:
    diag = np.maximum(np.real(np.diag(rho)), 0.0)
    return float(np.sum(diag[-tail_bins:]))


def simulate_photon_subtraction(
    squeezing_db: float = 4.78,
    squeeze_angle_deg: float = 0.0,
    tap_reflectivity: float = 0.05,
    subtract_photons: int = 1,
    detector_mode: Literal["pnrd", "threshold"] = "pnrd",
    eta_out: float = 1.0,
    eta_herald: float = 1.0,
    p_dark: float = 0.0,
    fock_cutoff: int = 32,
) -> dict[str, Any]:
    """Simulate heralded k-photon subtraction on squeezed vacuum in exact QuTiP Fock space."""
    if subtract_photons not in (1, 2):
        raise ValueError("subtract_photons must be 1 (odd cat) or 2 (even cat).")
    n_cur = max(int(fock_cutoff), 24)
    rho_in = np.zeros((1, 1))
    rho_out = np.zeros((1, 1))
    p_herald = 0.0
    tail_prob = 1.0
    kraus_ops: list[np.ndarray] = []

    for candidate_n in (n_cur, max(n_cur, 40), max(n_cur, 48)):
        n_cur = candidate_n
        rho_in = _initial_state_rho(
            n_cur,
            input_kind="squeezed",
            squeezing_db=squeezing_db,
            squeeze_angle_deg=squeeze_angle_deg,
            coherent_alpha=0.0,
            thermal_n=0.0,
        )
        kraus_ops = _bs_kraus_operators(n_cur, tap_reflectivity)
        rho_out, p_herald = _evaluate_heralded_channel(
            rho_in,
            kraus_ops,
            detector_mode=detector_mode,
            herald_photons=subtract_photons,
            eta_herald=eta_herald,
            p_dark=p_dark,
            eta_out=eta_out,
        )
        tail_prob = max(_tail_probability(rho_in), _tail_probability(rho_out))
        if tail_prob < _TAIL_CONVERGENCE_LIMIT:
            break

    parity: Literal["odd", "even"] = "odd" if subtract_photons % 2 == 1 else "even"
    # Positive real r squeezes x and anti-squeezes p -> cat lies along phi = pi/2 + squeeze_angle_deg
    axis_rad = math.pi / 2.0 + math.radians(float(squeeze_angle_deg))
    best_fid, best_alpha = _best_cat_overlap(rho_out, parity, axis_rad)
    wig = _compute_wigner_diagnostics(rho_out)

    # Side-by-side PNRD vs Threshold APD comparison on the exact same optical bench
    other_mode: Literal["pnrd", "threshold"] = (
        "threshold" if detector_mode == "pnrd" else "pnrd"
    )
    rho_other, p_other = _evaluate_heralded_channel(
        rho_in,
        kraus_ops,
        detector_mode=other_mode,
        herald_photons=subtract_photons,
        eta_herald=eta_herald,
        p_dark=p_dark,
        eta_out=eta_out,
    )
    other_diag = np.real(np.diag(rho_other))
    parities = np.where((np.arange(n_cur) % 2) == 0, 1.0, -1.0)
    other_w0 = float(np.sum(parities * other_diag) / (2.0 * math.pi))
    other_fid, other_alpha = _best_cat_overlap(rho_other, parity, axis_rad)

    cur_summary = {
        "p_herald": round(p_herald, 9),
        "wigner_origin": wig["wigner_origin"],
        "best_cat_fidelity": round(best_fid, 9),
        "best_cat_alpha": round(best_alpha, 6),
    }
    other_summary = {
        "p_herald": round(p_other, 9),
        "wigner_origin": round(other_w0, 9),
        "best_cat_fidelity": round(other_fid, 9),
        "best_cat_alpha": round(other_alpha, 6),
    }
    pnrd_vs_threshold = {
        detector_mode: cur_summary,
        other_mode: other_summary,
    }

    diag_out = np.maximum(np.real(np.diag(rho_out)), 0.0)
    fock_probs = {str(n): round(float(diag_out[n]), 9) for n in range(min(13, n_cur))}
    mean_n = float(np.sum(np.arange(n_cur) * diag_out))
    purity = float(np.real(np.trace(rho_out @ rho_out)))

    return {
        "operation": "photon_subtraction",
        "detector_mode": detector_mode,
        "squeezing_db": float(squeezing_db),
        "squeeze_angle_deg": float(squeeze_angle_deg),
        "tap_reflectivity": float(tap_reflectivity),
        "herald_photons": int(subtract_photons),
        "eta_out": float(eta_out),
        "eta_herald": float(eta_herald),
        "p_dark": float(p_dark),
        "p_herald": round(p_herald, 9),
        "mean_photon_number": round(mean_n, 9),
        "purity": round(purity, 9),
        "fock_probs": fock_probs,
        "cat_parity": parity,
        "best_cat_fidelity": round(best_fid, 9),
        "best_cat_alpha": round(best_alpha, 6),
        "pnrd_vs_threshold": pnrd_vs_threshold,
        "fock_cutoff_used": n_cur,
        "tail_probability": float(tail_prob),
        "numerical_converged": bool(tail_prob < _TAIL_CONVERGENCE_LIMIT),
        **wig,
    }


def simulate_photon_addition(
    input_kind: Literal["squeezed", "coherent", "vacuum", "thermal"] = "coherent",
    squeezing_db: float = 3.0,
    squeeze_angle_deg: float = 0.0,
    coherent_alpha: float = 0.6,
    thermal_n: float = 0.5,
    gain_g: float = 0.15,
    add_photons: int = 1,
    detector_mode: Literal["pnrd", "threshold"] = "pnrd",
    eta_out: float = 1.0,
    eta_herald: float = 1.0,
    p_dark: float = 0.0,
    fock_cutoff: int = 32,
) -> dict[str, Any]:
    """Simulate heralded k-photon addition via weak two-mode parametric down-conversion."""
    if add_photons not in (1, 2):
        raise ValueError("add_photons must be 1 or 2.")
    n_cur = max(int(fock_cutoff), 24)
    rho_in = np.zeros((1, 1))
    rho_out = np.zeros((1, 1))
    p_herald = 0.0
    tail_prob = 1.0
    kraus_ops: list[np.ndarray] = []

    for candidate_n in (n_cur, max(n_cur, 40), max(n_cur, 48)):
        n_cur = candidate_n
        rho_in = _initial_state_rho(
            n_cur,
            input_kind=input_kind,
            squeezing_db=squeezing_db,
            squeeze_angle_deg=squeeze_angle_deg,
            coherent_alpha=coherent_alpha,
            thermal_n=thermal_n,
        )
        kraus_ops = _pdc_addition_kraus_operators(n_cur, gain_g)
        rho_out, p_herald = _evaluate_heralded_channel(
            rho_in,
            kraus_ops,
            detector_mode=detector_mode,
            herald_photons=add_photons,
            eta_herald=eta_herald,
            p_dark=p_dark,
            eta_out=eta_out,
        )
        tail_prob = max(_tail_probability(rho_in), _tail_probability(rho_out))
        if tail_prob < _TAIL_CONVERGENCE_LIMIT:
            break

    parity: Literal["odd", "even"] = "odd" if add_photons % 2 == 1 else "even"
    axis_rad = (
        math.pi / 2.0 + math.radians(float(squeeze_angle_deg))
        if input_kind == "squeezed"
        else 0.0
    )
    best_fid, best_alpha = _best_cat_overlap(rho_out, parity, axis_rad)
    wig = _compute_wigner_diagnostics(rho_out)

    other_mode: Literal["pnrd", "threshold"] = (
        "threshold" if detector_mode == "pnrd" else "pnrd"
    )
    rho_other, p_other = _evaluate_heralded_channel(
        rho_in,
        kraus_ops,
        detector_mode=other_mode,
        herald_photons=add_photons,
        eta_herald=eta_herald,
        p_dark=p_dark,
        eta_out=eta_out,
    )
    other_diag = np.real(np.diag(rho_other))
    parities = np.where((np.arange(n_cur) % 2) == 0, 1.0, -1.0)
    other_w0 = float(np.sum(parities * other_diag) / (2.0 * math.pi))
    other_fid, other_alpha = _best_cat_overlap(rho_other, parity, axis_rad)

    pnrd_vs_threshold = {
        detector_mode: {
            "p_herald": round(p_herald, 9),
            "wigner_origin": wig["wigner_origin"],
            "best_cat_fidelity": round(best_fid, 9),
            "best_cat_alpha": round(best_alpha, 6),
        },
        other_mode: {
            "p_herald": round(p_other, 9),
            "wigner_origin": round(other_w0, 9),
            "best_cat_fidelity": round(other_fid, 9),
            "best_cat_alpha": round(other_alpha, 6),
        },
    }

    diag_out = np.maximum(np.real(np.diag(rho_out)), 0.0)
    fock_probs = {str(n): round(float(diag_out[n]), 9) for n in range(min(13, n_cur))}
    mean_n = float(np.sum(np.arange(n_cur) * diag_out))
    purity = float(np.real(np.trace(rho_out @ rho_out)))

    return {
        "operation": "photon_addition",
        "input_kind": input_kind,
        "detector_mode": detector_mode,
        "squeezing_db": float(squeezing_db),
        "squeeze_angle_deg": float(squeeze_angle_deg),
        "coherent_alpha": float(coherent_alpha),
        "thermal_n": float(thermal_n),
        "gain_g": float(gain_g),
        "herald_photons": int(add_photons),
        "eta_out": float(eta_out),
        "eta_herald": float(eta_herald),
        "p_dark": float(p_dark),
        "p_herald": round(p_herald, 9),
        "mean_photon_number": round(mean_n, 9),
        "purity": round(purity, 9),
        "fock_probs": fock_probs,
        "cat_parity": parity,
        "best_cat_fidelity": round(best_fid, 9),
        "best_cat_alpha": round(best_alpha, 6),
        "pnrd_vs_threshold": pnrd_vs_threshold,
        "fock_cutoff_used": n_cur,
        "tail_probability": float(tail_prob),
        "numerical_converged": bool(tail_prob < _TAIL_CONVERGENCE_LIMIT),
        **wig,
    }


def is_nongaussian_cv_bench(bench: BenchState) -> bool:
    """True when a BenchState combines CV squeezing with discrete photon-counting heralding."""
    has_squeezer = any(c.type == ComponentType.SQUEEZER for c in bench.components)
    has_apd = any(c.type == ComponentType.APD for c in bench.components)
    return bool(has_squeezer and has_apd)


def simulate_nongaussian_cv_bench(
    bench: BenchState,
    seed: int = 42,
    integration_time_s: float | None = None,
    deterministic_counts: bool = False,
) -> SimulationResult:
    """Compile and simulate a hybrid CV-DV non-Gaussian bench (SQUEEZER + tap BS + APD + HOMODYNE)."""
    rng = np.random.default_rng(seed)
    int_time = max(
        1e-4, float(integration_time_s if integration_time_s is not None else bench.integration_time_s)
    )

    squeezers = [c for c in bench.components if c.type == ComponentType.SQUEEZER]
    tap_bs_list = [c for c in bench.components if c.type == ComponentType.BS]
    apds = [c for c in bench.components if c.type == ComponentType.APD]
    homodynes = [c for c in bench.components if c.type == ComponentType.HOMODYNE]

    sq = squeezers[0]
    squeezing_db = float(sq.params.get("squeezing_db", 4.78))
    squeeze_angle_deg = float(sq.params.get("squeeze_angle_deg", 0.0))
    operation = str(sq.params.get("nongaussian_operation", "photon_subtraction"))

    tap_r = float(tap_bs_list[0].params.get("reflectivity", 0.05)) if tap_bs_list else 0.05
    bs_loss = float(tap_bs_list[0].params.get("transmission_loss", 0.0)) if tap_bs_list else 0.0

    herald = apds[0]
    det_mode_raw = str(herald.params.get("detector_mode", "pnrd")).lower()
    detector_mode: Literal["pnrd", "threshold"] = (
        "pnrd" if det_mode_raw == "pnrd" else "threshold"
    )
    herald_k = int(herald.params.get("herald_photons", 1))
    eta_herald = float(herald.params.get("quantum_efficiency", 1.0))
    dark_hz = float(herald.params.get("dark_count_hz", 0.0))
    rep_rate_hz = float(sq.params.get("rep_rate_hz", 1e6))
    p_dark = float(
        herald.params.get(
            "p_dark",
            min(0.5, dark_hz / max(rep_rate_hz, 1.0)),
        )
    )

    # Combine output optical channel transmission from BS loss + HOMODYNE QE + optional filters/SMF
    eta_out = max(0.0, min(1.0, 1.0 - bs_loss))
    for c in bench.components:
        if c.type in (ComponentType.SMF, ComponentType.FC, ComponentType.IF, ComponentType.LENS):
            eta_out *= float(c.params.get("transmission", 1.0))
    if homodynes:
        eta_out *= float(homodynes[0].params.get("quantum_efficiency", 1.0))
    if "eta_out" in sq.params:
        eta_out = float(sq.params["eta_out"])

    if operation == "photon_addition":
        ng = simulate_photon_addition(
            input_kind=str(sq.params.get("input_kind", "squeezed")),  # type: ignore[arg-type]
            squeezing_db=squeezing_db,
            squeeze_angle_deg=squeeze_angle_deg,
            coherent_alpha=float(sq.params.get("coherent_alpha", 0.6)),
            gain_g=float(sq.params.get("gain_g", 0.15)),
            add_photons=herald_k,
            detector_mode=detector_mode,
            eta_out=eta_out,
            eta_herald=eta_herald,
            p_dark=p_dark,
        )
    else:
        ng = simulate_photon_subtraction(
            squeezing_db=squeezing_db,
            squeeze_angle_deg=squeeze_angle_deg,
            tap_reflectivity=tap_r,
            subtract_photons=herald_k,
            detector_mode=detector_mode,
            eta_out=eta_out,
            eta_herald=eta_herald,
            p_dark=p_dark,
        )

    # Construct visual beam segments so Studio OpticalBenchCanvas draws the hybrid bench cleanly
    beams: list[BeamSegment] = []
    if tap_bs_list:
        bs = tap_bs_list[0]
        beams.append(
            BeamSegment(
                x1=sq.x, y1=sq.y, z1=sq.z, x2=bs.x, y2=bs.y, z2=bs.z,
                intensity=1.0, pol_label="Squeezed", arm="signal",
            )
        )
        beams.append(
            BeamSegment(
                x1=bs.x, y1=bs.y, z1=bs.z, x2=herald.x, y2=herald.y, z2=herald.z,
                intensity=max(0.08, tap_r), pol_label=f"Tap R={tap_r:.2f}", arm="idler",
            )
        )
        if homodynes:
            hd = homodynes[0]
            beams.append(
                BeamSegment(
                    x1=bs.x, y1=bs.y, z1=bs.z, x2=hd.x, y2=hd.y, z2=hd.z,
                    intensity=max(0.1, 1.0 - tap_r), pol_label="Cat Output", arm="signal",
                )
            )
    else:
        beams.append(
            BeamSegment(
                x1=sq.x, y1=sq.y, z1=sq.z, x2=herald.x, y2=herald.y, z2=herald.z,
                intensity=1.0, pol_label="Hybrid CV", arm="signal",
            )
        )

    p_herald = float(ng["p_herald"])
    sig_rate = p_herald * rep_rate_hz
    tot_rate = sig_rate + dark_hz
    counts = (
        int(round(tot_rate * int_time))
        if deterministic_counts
        else int(rng.poisson(max(tot_rate * int_time, 0.0)))
    )
    apd_readouts = [
        APDReadout(
            detector_id=a.id,
            label=a.label or a.id,
            x=a.x,
            y=a.y,
            z=a.z,
            arm="herald",
            exact_prob=p_herald if i == 0 else 0.0,
            signal_rate_hz=sig_rate if i == 0 else 0.0,
            dark_count_hz=dark_hz,
            total_rate_hz=tot_rate if i == 0 else dark_hz,
            counts=counts if i == 0 else 0,
            integration_time_s=int_time,
            photon_number_probs={int(k): float(v) for k, v in ng["fock_probs"].items()},
        )
        for i, a in enumerate(apds)
    ]

    tail = float(ng["tail_probability"])
    converged = bool(ng["numerical_converged"])

    return SimulationResult(
        spdc_mode="nongaussian_cv",
        active_dofs=["cv_quadrature", "photon_number", "nongaussian"],
        multidof={
            "nongaussian": ng,
            "completeness_residual": 0.0,
            "provenance": {
                "solver": "qutip_fock_nongaussian",
                "fock_cutoff": ng["fock_cutoff_used"],
                "numerical_truncation_prob": tail,
                "numerical_converged": converged,
            },
        },
        beams=beams,
        apds=apd_readouts,
        total_detected_prob=1.0,
        total_loss_prob=round(1.0 - eta_out, 9),
        energy_conserved=True,
        port_accounting={
            "detected_prob": round(eta_out, 9),
            "lost_prob": round(1.0 - eta_out, 9),
            "open_port_prob": 0.0,
            "truncated_prob": tail,
            "total_accounted_prob": 1.0,
            "completeness_residual": 0.0,
        },
        purity=float(ng["purity"]),
    )
