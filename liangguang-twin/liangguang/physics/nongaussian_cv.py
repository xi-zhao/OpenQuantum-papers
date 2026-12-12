"""Non-Gaussian CV-DV hybrid photonics engine (QuTiP 5.x Fock space).

Quadrature convention matches liangguang.physics.cv_gaussian:
  ħ = 2, [x, p] = 2i, vacuum variance Δ²x = Δ²p = 1.0 SNU.
  In QuTiP, qt.wigner(rho, xvec, xvec, g=1.0) uses [x, p] = 2i:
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
    ComponentSpec,
    ComponentType,
    Direction,
    SimulationResult,
)

_WIGNER_LIMIT = 4.5
_WIGNER_DISPLAY_N = 33
_WIGNER_INTEGRAL_LIMIT = 6.0
_WIGNER_INTEGRAL_N = 81
_TAIL_CONVERGENCE_LIMIT = 1e-6
_ADAPTIVE_CUTOFFS = (40, 48, 64, 88, 112)
_WIGNER_CONVENTION = "hbar=2 (g=1.0), vacuum W(0,0)=+1/(2pi)"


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


def _herald_tap_distributions(
    rho_in: np.ndarray,
    kraus_ops: list[np.ndarray],
    *,
    eta_herald: float,
    p_dark: float,
    max_bins: int = 12,
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute pre-selection herald tap photon distribution P_tap(m) and PNRD click distribution P_click(k)."""
    raw_tap = np.zeros(len(kraus_ops), dtype=np.float64)
    for m, k_op in enumerate(kraus_ops):
        if np.any(k_op):
            raw_tap[m] = max(0.0, float(np.real(np.trace(k_op @ rho_in @ k_op.conj().T))))
    s = float(np.sum(raw_tap))
    if s > 1e-15:
        raw_tap /= s

    n_show = min(max_bins, len(kraus_ops))
    tap_probs = {str(m): round(float(raw_tap[m]), 9) for m in range(n_show)}

    click_probs: dict[str, float] = {}
    nonzero_m = np.flatnonzero(raw_tap > 1e-15)
    for k in range(n_show):
        pk = sum(
            float(raw_tap[m]) * _pnrd_click_prob(int(m), k, eta_herald, p_dark)
            for m in nonzero_m
        )
        click_probs[str(k)] = round(float(pk), 9)
    return tap_probs, click_probs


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
    """Compute exact W(0, 0), principal-axis aligned negative volume, and compact 33x33 display grid."""
    q_rho = qt.Qobj(rho)
    n_fock = rho.shape[0]
    diag = np.maximum(np.real(np.diag(rho)), 0.0)
    parities = np.where((np.arange(n_fock) % 2) == 0, 1.0, -1.0)
    w_origin = float(np.sum(parities * diag) / (2.0 * math.pi))

    a_op = np.diag(np.sqrt(np.arange(1, n_fock, dtype=np.float64)), 1).astype(np.complex128)
    x_op = a_op + a_op.conj().T
    p_op = -1.0j * (a_op - a_op.conj().T)
    mean_x = float(np.real(np.trace(rho @ x_op)))
    mean_p = float(np.real(np.trace(rho @ p_op)))
    dx_op = x_op - mean_x * np.eye(n_fock, dtype=np.complex128)
    dp_op = p_op - mean_p * np.eye(n_fock, dtype=np.complex128)
    vxx = max(0.05, float(np.real(np.trace(rho @ (dx_op @ dx_op)))))
    vpp = max(0.05, float(np.real(np.trace(rho @ (dp_op @ dp_op)))))
    vxp = 0.5 * float(np.real(np.trace(rho @ (dx_op @ dp_op + dp_op @ dx_op))))

    theta_pca = 0.5 * math.atan2(2.0 * vxp, vxx - vpp)
    if abs(theta_pca) > 1e-9:
        rot = np.exp(-1.0j * theta_pca * np.arange(n_fock, dtype=np.float64))
        rho_int = (rot[:, None] * rho) * rot.conj()[None, :]
        rho_int = 0.5 * (rho_int + rho_int.conj().T)
        c_t, s_t = math.cos(theta_pca), math.sin(theta_pca)
        cx_int = mean_x * c_t + mean_p * s_t
        cp_int = -mean_x * s_t + mean_p * c_t
        q_int = qt.Qobj(rho_int)
        var_x_int = max(0.05, float(np.real(np.trace(rho_int @ ((x_op - cx_int * np.eye(n_fock)) @ (x_op - cx_int * np.eye(n_fock)))))))
        var_p_int = max(0.05, float(np.real(np.trace(rho_int @ ((p_op - cp_int * np.eye(n_fock)) @ (p_op - cp_int * np.eye(n_fock)))))))
    else:
        cx_int, cp_int = mean_x, mean_p
        var_x_int, var_p_int = vxx, vpp
        q_int = q_rho

    x_half = max(3.5, min(20.0, 5.2 * math.sqrt(var_x_int)))
    p_half = max(3.5, min(20.0, 5.2 * math.sqrt(var_p_int)))
    int_n = 121 if max(var_x_int, var_p_int) > 4.0 else _WIGNER_INTEGRAL_N
    x_fine = np.linspace(cx_int - x_half, cx_int + x_half, int_n)
    p_fine = np.linspace(cp_int - p_half, cp_int + p_half, int_n)
    dx_fine = float(x_fine[1] - x_fine[0])
    dp_fine = float(p_fine[1] - p_fine[0])
    w_fine = np.asarray(qt.wigner(q_int, x_fine, p_fine, g=1.0), dtype=np.float64)
    neg_vol = float(np.sum(np.maximum(0.0, -w_fine)) * dx_fine * dp_fine)
    w_min = float(min(w_origin, float(np.min(w_fine))))
    w_max = float(max(w_origin, float(np.max(w_fine))))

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
            "convention": _WIGNER_CONVENTION,
        },
    }


def _compute_homodyne_readout(
    rho: np.ndarray,
    *,
    lo_phase_deg: float = 0.0,
    electronic_noise_db: float = -120.0,
    n_samples: int = 0,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Compute exact conditional quadrature moments, 1-sigma covariance ellipse, and marginal <x_phi|rho|x_phi>."""
    n_fock = rho.shape[0]
    a_op = np.diag(np.sqrt(np.arange(1, n_fock, dtype=np.float64)), 1).astype(np.complex128)
    x_op = a_op + a_op.conj().T
    p_op = -1.0j * (a_op - a_op.conj().T)

    mean_x = float(np.real(np.trace(rho @ x_op)))
    mean_p = float(np.real(np.trace(rho @ p_op)))
    dx_op = x_op - mean_x * np.eye(n_fock, dtype=np.complex128)
    dp_op = p_op - mean_p * np.eye(n_fock, dtype=np.complex128)
    vxx = float(np.real(np.trace(rho @ (dx_op @ dx_op))))
    vpp = float(np.real(np.trace(rho @ (dp_op @ dp_op))))
    vxp = float(0.5 * np.real(np.trace(rho @ (dx_op @ dp_op + dp_op @ dx_op))))

    e_noise_var = 10.0 ** (float(electronic_noise_db) / 10.0) if electronic_noise_db > -100.0 else 0.0
    phi = math.radians(float(lo_phase_deg))
    c_phi, s_phi = math.cos(phi), math.sin(phi)
    mean_phi = c_phi * mean_x + s_phi * mean_p
    var_phi = max(
        1e-12,
        c_phi * c_phi * vxx + s_phi * s_phi * vpp + 2.0 * c_phi * s_phi * vxp + e_noise_var,
    )
    var_db = float(10.0 * math.log10(var_phi))

    cov = np.array([[vxx + e_noise_var, vxp], [vxp, vpp + e_noise_var]], dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(cov)
    idx = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[idx], 1e-12)
    eigvecs = eigvecs[:, idx]
    ellipse_angle = math.degrees(math.atan2(float(eigvecs[1, 0]), float(eigvecs[0, 0])))

    span = max(5.0, min(14.0, 4.0 * math.sqrt(var_phi)))
    xs = np.linspace(-span, span, 121)
    # 3-term normalized Hermite-Gauss recurrence under ħ = 2: x psi_n = sqrt(n+1) psi_{n+1} + sqrt(n) psi_{n-1}
    psi = np.zeros((len(xs), n_fock), dtype=np.float64)
    psi[:, 0] = (2.0 * math.pi) ** (-0.25) * np.exp(-0.25 * xs * xs)
    if n_fock > 1:
        psi[:, 1] = xs * psi[:, 0]
    for n in range(1, n_fock - 1):
        psi[:, n + 1] = (xs * psi[:, n] - math.sqrt(n) * psi[:, n - 1]) / math.sqrt(n + 1)

    rot_diag = np.exp(-1.0j * phi * np.arange(n_fock, dtype=np.float64))
    rho_rot = (rot_diag[:, None] * rho) * rot_diag.conj()[None, :]
    pdf = np.maximum(0.0, np.real(np.sum((psi @ rho_rot) * psi, axis=1)))
    if e_noise_var > 1e-9:
        dx = float(xs[1] - xs[0])
        sigma_e = math.sqrt(e_noise_var)
        half = max(3, int(math.ceil(4.0 * sigma_e / dx)))
        kx = np.arange(-half, half + 1) * dx
        ker = np.exp(-0.5 * (kx / sigma_e) ** 2)
        ker /= np.sum(ker)
        pdf = np.convolve(pdf, ker, mode="same")
    norm = float(np.trapezoid(pdf, xs))
    if norm > 1e-12:
        pdf /= norm

    samples: list[float] = []
    if n_samples > 0 and rng is not None:
        weights = pdf / max(float(np.sum(pdf)), 1e-15)
        dx = float(xs[1] - xs[0])
        chosen = rng.choice(xs, size=int(n_samples), p=weights) + rng.uniform(-0.5 * dx, 0.5 * dx, size=int(n_samples))
        samples = [round(float(v), 6) for v in chosen]

    return {
        "lo_phase_deg": float(lo_phase_deg),
        "mean": round(mean_phi, 9),
        "variance": round(var_phi, 9),
        "variance_snu": round(var_phi, 9),
        "variance_db": round(var_db, 6),
        "squeezing_db": round(-var_db, 6),
        "electronic_noise_db": float(electronic_noise_db),
        "covariance": [[round(vxx, 9), round(vxp, 9)], [round(vxp, 9), round(vpp, 9)]],
        "displacement": [round(mean_x, 9), round(mean_p, 9)],
        "wigner_ellipse": {
            "center_x": round(mean_x, 6),
            "center_p": round(mean_p, 6),
            "semi_a": round(math.sqrt(float(eigvals[0])), 6),
            "semi_b": round(math.sqrt(float(eigvals[1])), 6),
            "angle_deg": round(ellipse_angle, 4),
        },
        "marginal_x": [round(float(v), 5) for v in xs],
        "marginal_pdf": [round(float(v), 7) for v in pdf],
        "samples": samples,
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
) -> tuple[np.ndarray | None, float]:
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
        return None, 0.0
    rho_post = 0.5 * (rho_unnorm + rho_unnorm.conj().T) / p_herald
    rho_out = _apply_loss_channel(rho_post, eta_out)
    tr = float(np.real(np.trace(rho_out)))
    if tr > 1e-15:
        rho_out /= tr
    return rho_out, p_herald


def _tail_probability(rho: np.ndarray | None, tail_bins: int = 4) -> float:
    if rho is None:
        return 0.0
    diag = np.maximum(np.real(np.diag(rho)), 0.0)
    return float(np.sum(diag[-tail_bins:]))


def _cutoff_ladder(start_cutoff: int) -> list[int]:
    base = max(int(start_cutoff), 24)
    ladder = [base]
    for c in _ADAPTIVE_CUTOFFS:
        if c > base:
            ladder.append(c)
    return ladder


def _empty_herald_payload(
    *,
    operation: str,
    detector_mode: Literal["pnrd", "threshold"],
    squeezing_db: float,
    squeeze_angle_deg: float,
    herald_photons: int,
    eta_out: float,
    eta_herald: float,
    p_dark: float,
    fock_cutoff_used: int,
    tail_prob: float,
    diagnostics: list[str],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    parity: Literal["odd", "even"] = "odd" if herald_photons % 2 == 1 else "even"
    empty_cmp = {
        "p_herald": 0.0,
        "wigner_origin": None,
        "best_cat_fidelity": 0.0,
        "best_cat_alpha": 0.0,
    }
    payload: dict[str, Any] = {
        "operation": operation,
        "detector_mode": detector_mode,
        "herald_event_defined": False,
        "diagnostics": diagnostics,
        "squeezing_db": float(squeezing_db),
        "squeeze_angle_deg": float(squeeze_angle_deg),
        "herald_photons": int(herald_photons),
        "eta_out": float(eta_out),
        "eta_herald": float(eta_herald),
        "p_dark": float(p_dark),
        "p_herald": 0.0,
        "p_herald_optical": 0.0,
        "mean_photon_number": 0.0,
        "purity": 0.0,
        "fock_probs": {},
        "herald_tap_photon_probs": {},
        "herald_click_probs": {},
        "cat_parity": parity,
        "best_cat_fidelity": 0.0,
        "best_cat_alpha": 0.0,
        "pnrd_vs_threshold": {"pnrd": empty_cmp, "threshold": dict(empty_cmp)},
        "fock_cutoff_used": fock_cutoff_used,
        "tail_probability": float(tail_prob),
        "numerical_converged": bool(tail_prob < _TAIL_CONVERGENCE_LIMIT),
        "wigner_origin": None,
        "wigner_min": None,
        "wigner_max": None,
        "wigner_negativity_volume": 0.0,
        "wigner_is_nonclassical": False,
        "wigner_grid": {"axis": [], "values": [], "convention": _WIGNER_CONVENTION},
    }
    if extra:
        payload.update(extra)
    return payload


def _build_channel_summary(
    *,
    operation: str,
    rho_in: np.ndarray,
    rho_out: np.ndarray | None,
    kraus_ops: list[np.ndarray],
    p_herald: float,
    detector_mode: Literal["pnrd", "threshold"],
    herald_photons: int,
    squeezing_db: float,
    squeeze_angle_deg: float,
    eta_out: float,
    eta_herald: float,
    p_dark: float,
    axis_rad: float,
    n_cur: int,
    tail_prob: float,
    extra: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], np.ndarray | None]:
    tap_probs, click_probs = _herald_tap_distributions(
        rho_in, kraus_ops, eta_herald=eta_herald, p_dark=p_dark
    )
    if rho_out is None or p_herald <= 1e-15:
        payload = _empty_herald_payload(
            operation=operation,
            detector_mode=detector_mode,
            squeezing_db=squeezing_db,
            squeeze_angle_deg=squeeze_angle_deg,
            herald_photons=herald_photons,
            eta_out=eta_out,
            eta_herald=eta_herald,
            p_dark=p_dark,
            fock_cutoff_used=n_cur,
            tail_prob=tail_prob,
            diagnostics=["ZERO_HERALD_PROBABILITY: Heralding probability is zero; conditional state is undefined."],
            extra={**(extra or {}), "herald_tap_photon_probs": tap_probs, "herald_click_probs": click_probs},
        )
        return payload, None

    if p_dark > 0.0:
        _, p_optical = _evaluate_heralded_channel(
            rho_in,
            kraus_ops,
            detector_mode=detector_mode,
            herald_photons=herald_photons,
            eta_herald=eta_herald,
            p_dark=0.0,
            eta_out=1.0,
        )
    else:
        p_optical = p_herald

    parity: Literal["odd", "even"] = "odd" if herald_photons % 2 == 1 else "even"
    best_fid, best_alpha = _best_cat_overlap(rho_out, parity, axis_rad)
    wig = _compute_wigner_diagnostics(rho_out)

    other_mode: Literal["pnrd", "threshold"] = (
        "threshold" if detector_mode == "pnrd" else "pnrd"
    )
    rho_other, p_other = _evaluate_heralded_channel(
        rho_in,
        kraus_ops,
        detector_mode=other_mode,
        herald_photons=herald_photons,
        eta_herald=eta_herald,
        p_dark=p_dark,
        eta_out=eta_out,
    )
    if rho_other is not None and p_other > 1e-15:
        other_diag = np.real(np.diag(rho_other))
        parities = np.where((np.arange(n_cur) % 2) == 0, 1.0, -1.0)
        other_w0: float | None = round(float(np.sum(parities * other_diag) / (2.0 * math.pi)), 9)
        other_fid, other_alpha = _best_cat_overlap(rho_other, parity, axis_rad)
    else:
        other_w0, other_fid, other_alpha = None, 0.0, 0.0

    pnrd_vs_threshold = {
        detector_mode: {
            "p_herald": round(p_herald, 9),
            "wigner_origin": wig["wigner_origin"],
            "best_cat_fidelity": round(best_fid, 9),
            "best_cat_alpha": round(best_alpha, 6),
        },
        other_mode: {
            "p_herald": round(p_other, 9),
            "wigner_origin": other_w0,
            "best_cat_fidelity": round(other_fid, 9),
            "best_cat_alpha": round(other_alpha, 6),
        },
    }

    diag_out = np.maximum(np.real(np.diag(rho_out)), 0.0)
    fock_probs = {str(n): round(float(diag_out[n]), 9) for n in range(min(13, n_cur))}
    mean_n = float(np.sum(np.arange(n_cur) * diag_out))
    purity = float(np.real(np.trace(rho_out @ rho_out)))

    payload = {
        "operation": operation,
        "detector_mode": detector_mode,
        "herald_event_defined": True,
        "diagnostics": [],
        "squeezing_db": float(squeezing_db),
        "squeeze_angle_deg": float(squeeze_angle_deg),
        "herald_photons": int(herald_photons),
        "eta_out": float(eta_out),
        "eta_herald": float(eta_herald),
        "p_dark": float(p_dark),
        "p_herald": round(p_herald, 12),
        "p_herald_optical": round(p_optical, 12),
        "mean_photon_number": round(mean_n, 9),
        "purity": round(purity, 9),
        "fock_probs": fock_probs,
        "herald_tap_photon_probs": tap_probs,
        "herald_click_probs": click_probs,
        "cat_parity": parity,
        "best_cat_fidelity": round(best_fid, 9),
        "best_cat_alpha": round(best_alpha, 6),
        "pnrd_vs_threshold": pnrd_vs_threshold,
        "fock_cutoff_used": n_cur,
        "tail_probability": float(tail_prob),
        "numerical_converged": bool(tail_prob < _TAIL_CONVERGENCE_LIMIT),
        **wig,
    }
    if extra:
        payload.update(extra)
    return payload, rho_out


def _run_photon_subtraction_core(
    *,
    squeezing_db: float = 4.78,
    squeeze_angle_deg: float = 0.0,
    tap_reflectivity: float = 0.05,
    subtract_photons: int = 1,
    detector_mode: Literal["pnrd", "threshold"] = "pnrd",
    eta_out: float = 1.0,
    eta_herald: float = 1.0,
    p_dark: float = 0.0,
    fock_cutoff: int = 32,
) -> tuple[dict[str, Any], np.ndarray | None]:
    if subtract_photons not in (1, 2):
        raise ValueError("subtract_photons must be 1 (odd cat) or 2 (even cat).")
    n_cur = max(int(fock_cutoff), 24)
    rho_in = np.zeros((1, 1), dtype=np.complex128)
    rho_out: np.ndarray | None = None
    p_herald = 0.0
    tail_prob = 1.0
    kraus_ops: list[np.ndarray] = []

    for candidate_n in _cutoff_ladder(n_cur):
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

    axis_rad = math.pi / 2.0 + math.radians(float(squeeze_angle_deg))
    return _build_channel_summary(
        operation="photon_subtraction",
        rho_in=rho_in,
        rho_out=rho_out,
        kraus_ops=kraus_ops,
        p_herald=p_herald,
        detector_mode=detector_mode,
        herald_photons=subtract_photons,
        squeezing_db=squeezing_db,
        squeeze_angle_deg=squeeze_angle_deg,
        eta_out=eta_out,
        eta_herald=eta_herald,
        p_dark=p_dark,
        axis_rad=axis_rad,
        n_cur=n_cur,
        tail_prob=tail_prob,
        extra={"tap_reflectivity": float(tap_reflectivity)},
    )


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
    payload, _ = _run_photon_subtraction_core(
        squeezing_db=squeezing_db,
        squeeze_angle_deg=squeeze_angle_deg,
        tap_reflectivity=tap_reflectivity,
        subtract_photons=subtract_photons,
        detector_mode=detector_mode,
        eta_out=eta_out,
        eta_herald=eta_herald,
        p_dark=p_dark,
        fock_cutoff=fock_cutoff,
    )
    return payload


def _run_photon_addition_core(
    *,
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
) -> tuple[dict[str, Any], np.ndarray | None]:
    if add_photons not in (1, 2):
        raise ValueError("add_photons must be 1 or 2.")
    n_cur = max(int(fock_cutoff), 24)
    rho_in = np.zeros((1, 1), dtype=np.complex128)
    rho_out: np.ndarray | None = None
    p_herald = 0.0
    tail_prob = 1.0
    kraus_ops: list[np.ndarray] = []

    for candidate_n in _cutoff_ladder(n_cur):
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

    axis_rad = (
        math.pi / 2.0 + math.radians(float(squeeze_angle_deg))
        if input_kind == "squeezed"
        else 0.0
    )
    return _build_channel_summary(
        operation="photon_addition",
        rho_in=rho_in,
        rho_out=rho_out,
        kraus_ops=kraus_ops,
        p_herald=p_herald,
        detector_mode=detector_mode,
        herald_photons=add_photons,
        squeezing_db=squeezing_db,
        squeeze_angle_deg=squeeze_angle_deg,
        eta_out=eta_out,
        eta_herald=eta_herald,
        p_dark=p_dark,
        axis_rad=axis_rad,
        n_cur=n_cur,
        tail_prob=tail_prob,
        extra={
            "input_kind": input_kind,
            "coherent_alpha": float(coherent_alpha),
            "thermal_n": float(thermal_n),
            "gain_g": float(gain_g),
        },
    )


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
    payload, _ = _run_photon_addition_core(
        input_kind=input_kind,
        squeezing_db=squeezing_db,
        squeeze_angle_deg=squeeze_angle_deg,
        coherent_alpha=coherent_alpha,
        thermal_n=thermal_n,
        gain_g=gain_g,
        add_photons=add_photons,
        detector_mode=detector_mode,
        eta_out=eta_out,
        eta_herald=eta_herald,
        p_dark=p_dark,
        fock_cutoff=fock_cutoff,
    )
    return payload


def is_nongaussian_cv_bench(bench: BenchState) -> bool:
    """True when a BenchState combines CV squeezing with discrete photon-counting heralding."""
    has_squeezer = any(c.type == ComponentType.SQUEEZER for c in bench.components)
    has_apd = any(c.type == ComponentType.APD for c in bench.components)
    return bool(has_squeezer and has_apd)


def _trace_single_arm(
    bench: BenchState,
    grid: dict[tuple[int, int, int], ComponentSpec],
    start_x: int,
    start_y: int,
    start_z: int,
    direction: Direction,
    *,
    arm_label: str,
    pol_label: str,
    init_intensity: float,
    blocked_incidence: tuple[str, Direction] | None,
    stop_on_bs: bool = False,
) -> dict[str, Any]:
    from liangguang.physics.engine import reflect_dir

    x, y, z = start_x, start_y, start_z
    cur_dir = direction
    trans = 1.0
    beams: list[BeamSegment] = []
    visited: set[tuple[int, int, int, Direction]] = set()
    seg_x, seg_y, seg_z = start_x, start_y, start_z
    hit_comp: ComponentSpec | None = None
    blocked = False

    for _ in range(max(bench.width, bench.height) * 4 + 16):
        dx, dy = cur_dir.delta()
        nx, ny = x + dx, y + dy
        if not (0 <= nx < bench.width and 0 <= ny < bench.height):
            if (nx - dx, ny - dy) != (seg_x, seg_y):
                beams.append(
                    BeamSegment(
                        x1=seg_x,
                        y1=seg_y,
                        z1=seg_z,
                        x2=x,
                        y2=y,
                        z2=z,
                        intensity=max(0.05, init_intensity * trans),
                        pol_label=pol_label,
                        arm=arm_label,
                    )
                )
            break
        state_key = (nx, ny, z, cur_dir)
        if state_key in visited:
            break
        visited.add(state_key)
        x, y = nx, ny
        comp = grid.get((x, y, z))
        if comp is None:
            continue
        if blocked_incidence is not None and blocked_incidence == (comp.id, cur_dir):
            blocked = True
            break
        if (x, y, z) != (seg_x, seg_y, seg_z):
            beams.append(
                BeamSegment(
                    x1=seg_x,
                    y1=seg_y,
                    z1=seg_z,
                    x2=x,
                    y2=y,
                    z2=z,
                    intensity=max(0.05, init_intensity * trans),
                    pol_label=pol_label,
                    arm=arm_label,
                )
            )
            seg_x, seg_y, seg_z = x, y, z

        if comp.type in (ComponentType.APD, ComponentType.HOMODYNE):
            hit_comp = comp
            break
        if comp.type == ComponentType.BS:
            if stop_on_bs:
                hit_comp = comp
                break
            r = float(np.clip(comp.params.get("reflectivity", 0.5), 0.0, 1.0))
            bs_loss = float(np.clip(comp.params.get("transmission_loss", 0.0), 0.0, 1.0))
            trans *= (1.0 - r) * (1.0 - bs_loss)
            continue
        if comp.type == ComponentType.MIRROR:
            orient = str(comp.params.get("orientation", "/"))
            trans *= float(np.clip(comp.params.get("reflectivity", 1.0), 0.0, 1.0))
            cur_dir = reflect_dir(cur_dir, orient)
            z += int(comp.params.get("z_shift", 0))
            seg_z = z
            continue
        if comp.type in (
            ComponentType.IF,
            ComponentType.SMF,
            ComponentType.FC,
            ComponentType.LENS,
            ComponentType.HWP,
            ComponentType.QWP,
            ComponentType.EOM,
        ):
            trans *= float(np.clip(comp.params.get("transmission", 1.0), 0.0, 1.0))
            continue
        hit_comp = comp
        break

    return {
        "hit": hit_comp,
        "transmission": max(0.0, min(1.0, trans)),
        "beams": beams,
        "end_dir": cur_dir,
        "blocked": blocked,
    }


def _compile_nongaussian_circuit(
    bench: BenchState,
    blocked_incidence: tuple[str, Direction] | None,
) -> dict[str, Any]:
    """Trace connected optical graph from SQUEEZER canonically (invariant to component list order)."""
    from liangguang.physics.engine import reflect_dir

    ordered = sorted(bench.components, key=lambda c: (c.x, c.y, c.z, c.id))
    grid: dict[tuple[int, int, int], ComponentSpec] = {(c.x, c.y, c.z): c for c in ordered}
    squeezers = [c for c in ordered if c.type == ComponentType.SQUEEZER]

    candidates: list[dict[str, Any]] = []
    for sq in squeezers:
        emit_dir = Direction(str(sq.params.get("emit_dir", "E")))
        pre = _trace_single_arm(
            bench,
            grid,
            sq.x,
            sq.y,
            sq.z,
            emit_dir,
            arm_label="signal",
            pol_label="Squeezed",
            init_intensity=1.0,
            blocked_incidence=blocked_incidence,
            stop_on_bs=True,
        )
        hit = pre["hit"]
        beams = list(pre["beams"])
        if hit is not None and hit.type == ComponentType.BS:
            r = float(np.clip(hit.params.get("reflectivity", 0.05), 0.0, 1.0))
            bs_loss = float(np.clip(hit.params.get("transmission_loss", 0.0), 0.0, 1.0))
            orient = str(hit.params.get("orientation", "/"))
            in_dir: Direction = pre["end_dir"]
            refl_dir = reflect_dir(in_dir, orient)

            branch_t = _trace_single_arm(
                bench,
                grid,
                hit.x,
                hit.y,
                hit.z,
                in_dir,
                arm_label="signal",
                pol_label="Cat Output",
                init_intensity=max(0.08, (1.0 - r) * (1.0 - bs_loss)),
                blocked_incidence=blocked_incidence,
                stop_on_bs=False,
            )
            branch_r = _trace_single_arm(
                bench,
                grid,
                hit.x,
                hit.y,
                hit.z,
                refl_dir,
                arm_label="idler",
                pol_label=f"Tap R={r:.2f}",
                init_intensity=max(0.08, r * (1.0 - bs_loss)),
                blocked_incidence=blocked_incidence,
                stop_on_bs=False,
            )
            beams.extend(branch_t["beams"])
            beams.extend(branch_r["beams"])

            r_hit = branch_r["hit"]
            t_hit = branch_t["hit"]
            if r_hit is not None and r_hit.type == ComponentType.APD:
                herald_branch, sig_branch, tap_r = branch_r, branch_t, r
            elif t_hit is not None and t_hit.type == ComponentType.APD:
                herald_branch, sig_branch, tap_r = branch_t, branch_r, 1.0 - r
            else:
                herald_branch, sig_branch, tap_r = branch_r, branch_t, r

            herald_apd = (
                herald_branch["hit"]
                if herald_branch["hit"] is not None and herald_branch["hit"].type == ComponentType.APD
                else None
            )
            homodyne = (
                sig_branch["hit"]
                if sig_branch["hit"] is not None and sig_branch["hit"].type == ComponentType.HOMODYNE
                else None
            )
            candidates.append(
                {
                    "rank": (1 if herald_apd is not None else 0, 1 if homodyne is not None else 0, 1),
                    "squeezer": sq,
                    "tap_bs": hit,
                    "tap_r": tap_r,
                    "bs_loss": bs_loss,
                    "pre_trans": pre["transmission"],
                    "herald_apd": herald_apd,
                    "herald_arm_trans": herald_branch["transmission"] * (1.0 - bs_loss) * pre["transmission"],
                    "herald_blocked": bool(herald_branch["blocked"]),
                    "homodyne": homodyne,
                    "signal_blocked": bool(sig_branch["blocked"]),
                    "signal_arm_trans": sig_branch["transmission"] * (1.0 - bs_loss) * pre["transmission"],
                    "beams": beams,
                }
            )
        else:
            homodyne = hit if (hit is not None and hit.type == ComponentType.HOMODYNE) else None
            herald_apd = hit if (hit is not None and hit.type == ComponentType.APD) else None
            candidates.append(
                {
                    "rank": (0, 1 if homodyne is not None else 0, 0),
                    "squeezer": sq,
                    "tap_bs": None,
                    "tap_r": 0.0,
                    "bs_loss": 0.0,
                    "pre_trans": pre["transmission"],
                    "herald_apd": herald_apd,
                    "herald_arm_trans": 0.0,
                    "herald_blocked": bool(pre["blocked"]),
                    "homodyne": homodyne,
                    "signal_blocked": bool(pre["blocked"]),
                    "signal_arm_trans": pre["transmission"],
                    "beams": beams,
                }
            )

    candidates.sort(key=lambda item: item["rank"], reverse=True)
    return candidates[0]


def simulate_nongaussian_cv_bench(
    bench: BenchState,
    seed: int = 42,
    integration_time_s: float | None = None,
    deterministic_counts: bool = False,
    blocked_incidence: tuple[str, Direction] | None = None,
) -> SimulationResult:
    """Compile and simulate a hybrid CV-DV non-Gaussian bench by tracing its optical graph."""
    rng = np.random.default_rng(seed)
    int_time = max(
        1e-4, float(integration_time_s if integration_time_s is not None else bench.integration_time_s)
    )
    circuit = _compile_nongaussian_circuit(bench, blocked_incidence)
    sq: ComponentSpec = circuit["squeezer"]
    tap_bs: ComponentSpec | None = circuit["tap_bs"]
    herald: ComponentSpec | None = circuit["herald_apd"]
    homodyne: ComponentSpec | None = circuit["homodyne"]
    beams: list[BeamSegment] = circuit["beams"]

    squeezing_db = float(sq.params.get("squeezing_db", 4.78))
    squeeze_angle_deg = float(sq.params.get("squeeze_angle_deg", 0.0))
    operation = str(sq.params.get("nongaussian_operation", "photon_subtraction"))
    rep_rate_hz = float(sq.params.get("rep_rate_hz", 1e6))

    all_apds = [c for c in bench.components if c.type == ComponentType.APD]

    diagnostics: list[str] = []
    if tap_bs is None:
        diagnostics.append("MISSING_TAP_BS: No beam splitter connects the squeezer to a heralding arm.")
    if herald is None:
        if circuit["herald_blocked"]:
            diagnostics.append("BLOCKED_HERALD_ARM: Optical incidence into herald APD is blocked.")
        else:
            diagnostics.append("UNREACHABLE_HERALD_APD: No APD is illuminated on the tap heralding arm.")
    if homodyne is None:
        diagnostics.append("NO_HOMODYNE_READOUT: Conditional output arm has no illuminated HOMODYNE detector.")

    if herald is not None:
        det_mode_raw = str(herald.params.get("detector_mode", "pnrd")).lower()
        detector_mode: Literal["pnrd", "threshold"] = (
            "pnrd" if det_mode_raw == "pnrd" else "threshold"
        )
        herald_k = int(herald.params.get("herald_photons", 1))
        eta_herald = float(np.clip(herald.params.get("quantum_efficiency", 1.0), 0.0, 1.0)) * float(
            circuit["herald_arm_trans"]
        )
        dark_hz = max(0.0, float(herald.params.get("dark_count_hz", 0.0)))
        gate_width_s = float(herald.params.get("gate_width_s", 1.0 / max(rep_rate_hz, 1.0)))
        p_dark = (
            float(np.clip(herald.params["p_dark"], 0.0, 1.0))
            if "p_dark" in herald.params
            else float(-math.expm1(-dark_hz * gate_width_s))
        )
    else:
        detector_mode = "pnrd"
        herald_k = 1
        eta_herald = 0.0
        dark_hz = 0.0
        p_dark = 0.0

    eta_signal_optics = float(circuit["signal_arm_trans"])
    hd_qe = float(np.clip(homodyne.params.get("quantum_efficiency", 1.0), 0.0, 1.0)) if homodyne is not None else 1.0
    eta_out = eta_signal_optics * hd_qe
    if "eta_out" in sq.params:
        eta_out = float(np.clip(sq.params["eta_out"], 0.0, 1.0))

    rho_out: np.ndarray | None = None
    if tap_bs is None or herald is None:
        ng = _empty_herald_payload(
            operation=operation,
            detector_mode=detector_mode,
            squeezing_db=squeezing_db,
            squeeze_angle_deg=squeeze_angle_deg,
            herald_photons=herald_k,
            eta_out=eta_out,
            eta_herald=eta_herald,
            p_dark=p_dark,
            fock_cutoff_used=32,
            tail_prob=0.0,
            diagnostics=diagnostics,
            extra={"tap_reflectivity": float(circuit["tap_r"])},
        )
    elif operation == "photon_addition":
        ng, rho_out = _run_photon_addition_core(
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
        if diagnostics:
            ng["diagnostics"] = list(ng.get("diagnostics", [])) + diagnostics
    else:
        ng, rho_out = _run_photon_subtraction_core(
            squeezing_db=squeezing_db,
            squeeze_angle_deg=squeeze_angle_deg,
            tap_reflectivity=float(circuit["tap_r"]),
            subtract_photons=herald_k,
            detector_mode=detector_mode,
            eta_out=eta_out,
            eta_herald=eta_herald,
            p_dark=p_dark,
        )
        if diagnostics:
            ng["diagnostics"] = list(ng.get("diagnostics", [])) + diagnostics

    homodyne_readout: dict[str, Any] | None = None
    cv_payload: dict[str, Any] | None = None
    if homodyne is not None and rho_out is not None and ng.get("herald_event_defined", False):
        homodyne_readout = _compute_homodyne_readout(
            rho_out,
            lo_phase_deg=float(homodyne.params.get("lo_phase_deg", 0.0)),
            electronic_noise_db=float(homodyne.params.get("electronic_noise_db", -120.0)),
            n_samples=int(homodyne.params.get("n_samples", 0)),
            rng=rng,
        )
        cv_payload = {
            "hbar": 2,
            "conditional_on_herald": True,
            "mode_labels": [f"{sq.id}/conditional"],
            "covariance": homodyne_readout["covariance"],
            "displacement": homodyne_readout["displacement"],
            "detectors": {homodyne.id: homodyne_readout},
            "differential_phase_qfi": {},
        }
    ng["homodyne_readout"] = homodyne_readout

    p_herald = float(ng["p_herald"])
    p_optical = float(ng.get("p_herald_optical", p_herald))
    herald_click_map = {int(k): float(v) for k, v in (ng.get("herald_click_probs") or {}).items()}

    apd_readouts: list[APDReadout] = []
    for a in all_apds:
        a_dark = max(0.0, float(a.params.get("dark_count_hz", 0.0)))
        if herald is not None and a.id == herald.id:
            sig_rate = p_optical * rep_rate_hz
            tot_rate = p_herald * rep_rate_hz
            probs_for_apd = herald_click_map
            exact_p = p_herald
        else:
            sig_rate = 0.0
            a_gate = float(a.params.get("gate_width_s", 1.0 / max(rep_rate_hz, 1.0)))
            a_pd = float(-math.expm1(-a_dark * a_gate))
            tot_rate = a_pd * rep_rate_hz
            probs_for_apd = {}
            exact_p = 0.0
        counts = (
            int(round(tot_rate * int_time))
            if deterministic_counts
            else int(rng.poisson(max(tot_rate * int_time, 0.0)))
        )
        apd_readouts.append(
            APDReadout(
                detector_id=a.id,
                label=a.label or a.id,
                x=a.x,
                y=a.y,
                z=a.z,
                arm="herald",
                exact_prob=round(exact_p, 9),
                signal_rate_hz=round(sig_rate, 6),
                dark_count_hz=a_dark,
                total_rate_hz=round(tot_rate, 6),
                counts=counts,
                integration_time_s=int_time,
                photon_number_probs=probs_for_apd,
            )
        )

    tail = float(ng["tail_probability"])
    converged = bool(ng["numerical_converged"])
    herald_defined = bool(ng.get("herald_event_defined", False))
    signal_blocked = bool(circuit["signal_blocked"])
    full_tap_blocked = (
        tap_bs is not None
        and operation == "photon_subtraction"
        and float(circuit["tap_r"]) >= 1.0 - 1e-12
    )
    unheralded_prob = 0.0
    if signal_blocked or full_tap_blocked:
        channel_transmission = 0.0
        detected_prob = 0.0
        open_port_prob = 0.0
        lost_prob = 1.0
    elif homodyne is not None:
        channel_transmission = round(eta_out, 9)
        if herald_defined:
            detected_prob = round(eta_out, 9)
        else:
            detected_prob = 0.0
            unheralded_prob = round(eta_out, 9)
        open_port_prob = 0.0
        lost_prob = round(1.0 - eta_out, 9)
    else:
        channel_transmission = round(eta_out, 9)
        detected_prob = 0.0
        open_port_prob = round(eta_out, 9)
        lost_prob = round(1.0 - eta_out, 9)
    heralded_event_prob = round(p_herald * detected_prob, 9) if herald_defined else 0.0
    accounted = round(detected_prob + unheralded_prob + lost_prob + open_port_prob, 9)

    multidof_dict: dict[str, Any] = {
        "nongaussian": ng,
        "completeness_residual": round(abs(1.0 - accounted), 9),
        "provenance": {
            "solver": "qutip_fock_nongaussian",
            "fock_cutoff": ng["fock_cutoff_used"],
            "numerical_truncation_prob": tail,
            "numerical_converged": converged,
        },
    }
    if cv_payload is not None:
        multidof_dict["cv"] = cv_payload

    return SimulationResult(
        spdc_mode="nongaussian_cv",
        active_dofs=["cv_quadrature", "photon_number", "nongaussian"],
        multidof=multidof_dict,
        beams=beams,
        apds=apd_readouts,
        total_detected_prob=detected_prob,
        energy_conserved=bool(converged and abs(1.0 - accounted) <= 1e-6),
        port_accounting={
            "detected_prob": detected_prob,
            "channel_transmission": channel_transmission,
            "heralded_event_prob_per_pulse": heralded_event_prob,
            "unheralded_prob": unheralded_prob,
            "lost_prob": lost_prob,
            "open_port_prob": open_port_prob,
            "truncated_prob": tail,
            "total_accounted_prob": accounted,
            "completeness_residual": round(abs(1.0 - accounted), 9),
        },
        purity=float(ng["purity"]),
        warnings=list(ng.get("diagnostics", [])),
    )
