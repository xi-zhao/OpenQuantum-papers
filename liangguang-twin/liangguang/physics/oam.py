"""High-Dimensional Spatial Mode Quantum Optics: Orbital Angular Momentum (OAM / Laguerre-Gaussian |l>).

Implements:
  1. 2D Laguerre-Gaussian (LG_{p=0, l}) spatial beam amplitude, helical wavefront phase, finite circular
     aperture clipping & 2D FFT angular-spectrum Fresnel diffraction powered by `LightPipes`.
  2. Real lab OAM optical operators on H_OAM (x) H_Pol: Spiral Phase Plate (SPP/SLM), liquid-crystal
     q-plate spin-orbit coupler Q(q, delta, alpha0), Dove prism, and HWP/QWP coin operators.
  3. Multi-step q-plate OAM photonic quantum walk (Cardano et al., Science Advances 1, e1500087, 2015).
  4. High-dimensional OAM-entangled SPDC states (Mair et al., Nature 412, 313, 2001) & d-dimensional
     CGLMP Bell inequality test I_d > 2 (Dada et al., Nature Physics 7, 677, 2011).
"""

from __future__ import annotations

import math
from typing import Any

import LightPipes as lp
import numpy as np

from liangguang.physics.jones import hwp_matrix, qwp_matrix, state_vector


def lg_mode_field_2d(
    l_amplitudes: dict[int, complex],
    grid_size: int = 36,
    span_w0: float = 3.2,
    w0_mm: float = 0.8,
    prop_z_mm: float = 0.0,
    aperture_radius_mm: float | None = None,
) -> dict[str, Any]:
    """Compute 2D Laguerre-Gaussian (p=0) intensity & helical phase via `LightPipes` 2D wave diffraction.

    When `prop_z_mm > 0`, propagates the coherent modal superposition in free space via LightPipes'
    2D FFT angular-spectrum (`Forvard`) propagator (including Gouy phase rotation and optional hard-edge
    circular aperture Fresnel diffraction).
    """
    # Use a 64x64 internal FFT grid for accurate LightPipes angular-spectrum propagation, then downsample cleanly
    n_fft = 64 if prop_z_mm > 0 or aperture_radius_mm is not None else max(32, int(grid_size))
    grid_phys_mm = 2.0 * span_w0 * w0_mm
    base = lp.Begin(grid_phys_mm * lp.mm, 810.0 * lp.nm, n_fft)

    total_field = np.zeros((n_fft, n_fft), dtype=np.complex128)
    for ell, amp in l_amplitudes.items():
        if abs(amp) < 1e-12:
            continue
        f_mode = lp.GaussLaguerre(base, w0_mm * lp.mm, p=0, l=int(ell), A=1.0, ecs=0)
        # Normalize each LG mode to unit L2 energy on the grid so modal weights |amp|^2 are exact
        m_field = np.asarray(f_mode.field, dtype=np.complex128)
        norm_l2 = math.sqrt(max(float(np.sum(np.abs(m_field) ** 2)), 1e-24))
        total_field += complex(amp) * (m_field / norm_l2)

    f_out = lp.Begin(grid_phys_mm * lp.mm, 810.0 * lp.nm, n_fft)
    f_out.field = total_field
    if aperture_radius_mm is not None and aperture_radius_mm > 0:
        f_out = lp.CircAperture(f_out, float(aperture_radius_mm) * lp.mm)
    if prop_z_mm > 1e-6:
        f_out = lp.Forvard(f_out, float(prop_z_mm) * lp.mm)

    intensity = np.asarray(lp.Intensity(f_out, 1), dtype=np.float64)
    phase = np.asarray(lp.Phase(f_out), dtype=np.float64)

    # Resample to requested compact UI grid_size
    if n_fft != grid_size:
        idx = np.linspace(0, n_fft - 1, grid_size).round().astype(int)
        intensity = intensity[np.ix_(idx, idx)]
        phase = phase[np.ix_(idx, idx)]

    imax = max(float(np.max(intensity)), 1e-12)
    return {
        "backend": f"LightPipes {lp.__version__} (2D FFT Forvard)",
        "grid_size": grid_size,
        "w0_mm": w0_mm,
        "prop_z_mm": round(float(prop_z_mm), 1),
        "intensity": (intensity / imax).round(4).tolist(),
        "phase_rad": phase.round(3).tolist(),
    }


def qplate_operator(
    l_max: int,
    q: float = 0.5,
    delta_rad: float = math.pi,
    alpha0_rad: float = 0.0,
) -> np.ndarray:
    """Exact liquid-crystal q-plate spin-orbit operator on H_OAM (2*l_max+1) (x) H_Pol (H, V).

    Action in circular basis {|L>, |R>}:
      |l, L> -> cos(delta/2)|l, L> + i sin(delta/2) e^{+i 2 alpha0} |l + 2q, R>
      |l, R> -> cos(delta/2)|l, R> + i sin(delta/2) e^{-i 2 alpha0} |l - 2q, L>
    """
    dim_l = 2 * l_max + 1
    shift = int(round(2.0 * q))
    ket_l = state_vector("L")
    ket_r = state_vector("R")
    proj_rl = np.outer(ket_r, ket_l.conj())
    proj_lr = np.outer(ket_l, ket_r.conj())

    op = math.cos(0.5 * delta_rad) * np.eye(dim_l * 2, dtype=np.complex128)
    s_plus = np.zeros((dim_l, dim_l), dtype=np.complex128)
    s_minus = np.zeros((dim_l, dim_l), dtype=np.complex128)
    for i in range(dim_l):
        if 0 <= i + shift < dim_l:
            s_plus[i + shift, i] = 1.0
        if 0 <= i - shift < dim_l:
            s_minus[i - shift, i] = 1.0

    sin_half = 1j * math.sin(0.5 * delta_rad)
    op = op + sin_half * (
        np.exp(2j * alpha0_rad) * np.kron(s_plus, proj_rl)
        + np.exp(-2j * alpha0_rad) * np.kron(s_minus, proj_lr)
    )
    return op


def spp_operator(l_max: int, delta_l: int) -> np.ndarray:
    """Spiral Phase Plate / SLM operator shifting OAM |l> -> |l + delta_l>."""
    dim_l = 2 * l_max + 1
    s = np.zeros((dim_l, dim_l), dtype=np.complex128)
    for i in range(dim_l):
        if 0 <= i + delta_l < dim_l:
            s[i + delta_l, i] = 1.0
    return np.kron(s, np.eye(2, dtype=np.complex128))


def dove_prism_operator(l_max: int, angle_deg: float = 0.0) -> np.ndarray:
    """Dove prism at rotation angle alpha: |l> -> e^{i 2 l alpha} |-l>."""
    dim_l = 2 * l_max + 1
    alpha = math.radians(angle_deg)
    d_mat = np.zeros((dim_l, dim_l), dtype=np.complex128)
    for i in range(dim_l):
        ell = i - l_max
        j = (-ell) + l_max
        d_mat[j, i] = np.exp(2j * ell * alpha)
    return np.kron(d_mat, np.eye(2, dtype=np.complex128))


def simulate_oam_qplate_walk(
    steps: int = 5,
    q: float = 0.5,
    delta_deg: float = 180.0,
    coin_qwp_deg: float = 0.0,
    coin_hwp_deg: float = 22.5,
    init_pol: str = "H",
    init_l: int = 0,
    prop_z_mm: float = 0.0,
) -> dict[str, Any]:
    """Simulate a multi-step q-plate + waveplate OAM photonic quantum walk (Cardano et al., Sci. Adv. 2015)."""
    steps = max(1, min(10, int(steps)))
    l_max = steps + abs(int(init_l)) + 1
    dim_l = 2 * l_max + 1

    # Initial state |init_l> (x) |init_pol>
    l_vec = np.zeros(dim_l, dtype=np.complex128)
    l_vec[init_l + l_max] = 1.0
    psi = np.kron(l_vec, state_vector(init_pol))

    # Single step U = Q(q, delta) * (I_OAM x J_coin)
    # In Cardano et al. Sci. Adv. 1, e1500087 (2015), a QWP at 0° acts as a balanced Hadamard coin in {|L>, |R>}!
    # We allow general QWP(coin_qwp_deg) or HWP(coin_hwp_deg) or both:
    j_coin = qwp_matrix(coin_qwp_deg) if abs(coin_hwp_deg) < 1e-6 else (hwp_matrix(coin_hwp_deg) @ qwp_matrix(coin_qwp_deg))
    u_coin = np.kron(np.eye(dim_l, dtype=np.complex128), j_coin)
    u_q = qplate_operator(l_max=l_max, q=q, delta_rad=math.radians(delta_deg))
    u_step = u_q @ u_coin

    for _ in range(steps):
        psi = u_step @ psi

    # Extract OAM probability distribution & local circular/linear Stokes
    distribution: list[dict[str, Any]] = []
    l_amps_h: dict[int, complex] = {}
    mean_l = 0.0
    mean_l2 = 0.0
    for i in range(dim_l):
        ell = i - l_max
        if abs(ell) > steps + abs(init_l):
            continue
        sub = psi[2 * i : 2 * i + 2]
        p_l = float(abs(sub[0]) ** 2 + abs(sub[1]) ** 2)
        s3 = float(2.0 * np.imag(np.conj(sub[0]) * sub[1]) / max(p_l, 1e-12)) if p_l > 1e-12 else 0.0
        mean_l += ell * p_l
        mean_l2 += (ell * ell) * p_l
        l_amps_h[ell] = sub[0] + sub[1]  # Coherent scalar projection for 2D LG pattern preview
        distribution.append(
            {
                "l": ell,
                "prob": round(p_l, 6),
                "s3_circular": round(s3, 4),
            }
        )

    std_l = math.sqrt(max(0.0, mean_l2 - mean_l * mean_l))
    classical_std = math.sqrt(float(steps))
    lg_map = lg_mode_field_2d(l_amps_h, grid_size=32, prop_z_mm=prop_z_mm)

    return {
        "backend": f"LightPipes {lp.__version__} + OAM×Spin Tensor",
        "steps": steps,
        "q_charge": q,
        "delta_deg": delta_deg,
        "init_pol": init_pol,
        "metrics": {
            "mean_l": round(mean_l, 4),
            "std_l_quantum": round(std_l, 4),
            "std_l_classical": round(classical_std, 4),
            "ballistic_ratio": round(std_l / max(classical_std, 1e-9), 4),
            "total_prob": round(sum(d["prob"] for d in distribution), 6),
        },
        "distribution": distribution,
        "lg_beam_map": lg_map,
    }


def _cglmp_optimal_bases(d: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Exact Collins-Gisin-Linden-Massar-Popescu (PRL 88, 040404, 2002) optimal Fourier projective bases A1,A2,B1,B2."""
    # |k>_A,a = (1/sqrt(d)) sum_{j=0}^{d-1} exp(i * 2*pi/d * j * (k + alpha_a)) |j>
    # |l>_B,b = (1/sqrt(d)) sum_{j=0}^{d-1} exp(i * 2*pi/d * j * (-l + beta_b)) |j>
    # Optimal phases: alpha_1 = 0, alpha_2 = 1/2, beta_1 = 1/4, beta_2 = -1/4
    alphas = [0.0, 0.5]
    betas = [0.25, -0.25]
    a_bases: list[np.ndarray] = []
    b_bases: list[np.ndarray] = []
    js = np.arange(d)
    for alpha in alphas:
        # Rows are bra <k|_A,a (so U_A @ ket gives amplitudes in measurement basis)
        mat = np.zeros((d, d), dtype=np.complex128)
        for k in range(d):
            ket = np.exp(2j * math.pi * js * (k + alpha) / d) / math.sqrt(d)
            mat[k, :] = ket.conj()
        a_bases.append(mat)
    for beta in betas:
        mat = np.zeros((d, d), dtype=np.complex128)
        for l_idx in range(d):
            ket = np.exp(2j * math.pi * js * (-l_idx + beta) / d) / math.sqrt(d)
            mat[l_idx, :] = ket.conj()
        b_bases.append(mat)
    return a_bases, b_bases


def simulate_oam_cglmp_entanglement(
    dim: int = 3,
    spiral_bandwidth_sigma: float = 2.6,
    visibility: float = 0.985,
    optimize_procrustean: bool = False,
    prop_z_mm: float = 0.0,
) -> dict[str, Any]:
    """Simulate high-dimensional OAM-entangled SPDC photon pairs (Mair et al., Nature 2001)
    and evaluate the d-dimensional CGLMP Bell inequality I_d (Dada et al., Nature Physics 2011)."""
    d = max(2, min(7, int(dim)))
    # Symmetric OAM subspace indices: for d=3 -> l in {-1, 0, +1}; for d=4 -> {-2, -1, +1, +2}
    if d % 2 == 1:
        half = d // 2
        ells = list(range(-half, half + 1))
    else:
        half = d // 2
        ells = list(range(-half, 0)) + list(range(1, half + 1))

    # Spiral spectrum c_l ~ exp(-l^2 / (2 * sigma^2)) from SPDC OAM conservation (l_s + l_i = 0)
    # Note: for d=3, optimal non-maximally entangled state (1 : gamma : 1 with gamma = (sqrt(11)-sqrt(3))/2 ≈ 0.7923)
    # achieves I_3 = 1 + sqrt(11/3) ≈ 2.9149 > maximally entangled 2.8729!
    if optimize_procrustean:
        c_raw = np.ones(d, dtype=np.float64)
        if d == 3:
            c_raw = np.array([1.0, (math.sqrt(11.0) - math.sqrt(3.0)) / 2.0, 1.0])
    else:
        c_raw = np.array([math.exp(-0.5 * (ell / max(0.4, spiral_bandwidth_sigma)) ** 2) for ell in ells], dtype=np.float64)
    c_norm = c_raw / math.sqrt(float(np.sum(c_raw**2)))

    # Pure OAM-entangled state |Psi> = sum_{j=0}^{d-1} c_j |l_j>_s |-l_j>_i
    # Map basis index j of Bob to |-l_j> (so state is sum_j c_j |j>_A |j>_B in anti-correlated OAM basis)
    psi_oam = np.zeros(d * d, dtype=np.complex128)
    for j in range(d):
        psi_oam[j * d + j] = c_norm[j]
    rho_pure = np.outer(psi_oam, psi_oam.conj())
    vis = max(0.0, min(1.0, float(visibility)))
    rho_oam = vis * rho_pure + (1.0 - vis) * (np.eye(d * d, dtype=np.complex128) / (d * d))

    # Schmidt number K = 1 / sum(c_j^4)
    schmidt_k = 1.0 / max(float(np.sum(c_norm**4)), 1e-12)

    # Exact CGLMP Bell expression I_d (Collins et al., PRL 88, 040404, 2002):
    # I_d = sum_{k=0}^{floor(d/2)-1} (1 - 2k/(d-1)) * [
    #   P(A1 = B1 + k) + P(B1 = A2 + k + 1) + P(A2 = B2 + k) + P(B2 = A1 + k)
    #   - P(A1 = B1 - k - 1) - P(B1 = A2 - k) - P(A2 = B2 - k - 1) - P(B2 = A1 - k - 1) ]
    a_bases, b_bases = _cglmp_optimal_bases(d)

    def joint_prob_matrix(a_idx: int, b_idx: int) -> np.ndarray:
        u_ab = np.kron(a_bases[a_idx], b_bases[b_idx])
        rho_meas = u_ab @ rho_oam @ u_ab.conj().T
        diag_p = np.real(np.diag(rho_meas)).reshape(d, d)
        return np.maximum(0.0, diag_p)

    p11 = joint_prob_matrix(0, 0)  # A1, B1
    p12 = joint_prob_matrix(0, 1)  # A1, B2
    p21 = joint_prob_matrix(1, 0)  # A2, B1
    p22 = joint_prob_matrix(1, 1)  # A2, B2

    def p_diff(p_mat: np.ndarray, shift: int, swap: bool = False) -> float:
        # If not swap: P(A - B = shift mod d); if swap: P(B - A = shift mod d)
        s = 0.0
        for a in range(d):
            for b in range(d):
                diff = ((b - a) if swap else (a - b)) % d
                if diff == (shift % d):
                    s += float(p_mat[a, b])
        return s

    i_d = 0.0
    for k in range(d // 2):
        w_k = 1.0 - (2.0 * k) / (d - 1)
        term = (
            p_diff(p11, k, swap=False)
            + p_diff(p21, k + 1, swap=True)
            + p_diff(p22, k, swap=False)
            + p_diff(p12, k, swap=True)
            - p_diff(p11, -k - 1, swap=False)
            - p_diff(p21, -k, swap=True)
            - p_diff(p22, -k - 1, swap=False)
            - p_diff(p12, -k - 1, swap=True)
        )
        i_d += w_k * term

    # OAM conservation joint correlation matrix P(l_s, l_i) in original (l_s, l_i) ordering
    # Note: in original ordering, Bob's state |-l_j> sits at index (d - 1 - j) when ells is symmetric!
    corr_matrix = np.zeros((d, d), dtype=np.float64)
    for j in range(d):
        bob_idx = d - 1 - j
        corr_matrix[j, bob_idx] = vis * float(c_norm[j] ** 2)
    corr_matrix += (1.0 - vis) / (d * d)

    # Visual LG intensity/phase preview of a balanced OAM superposition |+1> + |-1> (petal interference via LightPipes!)
    lg_petal = lg_mode_field_2d({ells[0]: 1.0 / math.sqrt(2.0), ells[-1]: 1.0 / math.sqrt(2.0)}, grid_size=32, prop_z_mm=prop_z_mm)

    return {
        "backend": f"LightPipes {lp.__version__} + CGLMP Analytical",
        "dim": d,
        "oam_modes": ells,
        "visibility": vis,
        "metrics": {
            "cglmp_I_d": round(i_d, 5),
            "classical_local_bound": 2.0,
            "bell_violated": i_d > 2.0,
            "schmidt_number_K": round(schmidt_k, 4),
            "oam_conservation_purity": round(float(np.sum(np.diag(np.fliplr(corr_matrix)))), 5),
        },
        "spiral_spectrum": [{"l": ells[j], "prob": round(float(c_norm[j] ** 2), 5)} for j in range(d)],
        "correlation_matrix": corr_matrix.round(5).tolist(),
        "lg_petal_preview": lg_petal,
    }
