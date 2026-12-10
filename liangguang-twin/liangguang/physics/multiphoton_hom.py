"""Time-Domain Multi-Photon Quantum Optics: Joint Spectral Amplitude (JSA), HOM Interference & Multi-Photon Boson Sampling.

Implements:
  1. Type-II PPKTP Two-Photon Joint Spectral Amplitude f(w_s, w_i) = alpha(w_s+w_i) * Phi_PM(w_s, w_i) * F_s * F_i,
     Schmidt SVD spectral purity P = sum(lambda_k^4), and exact time-domain Hong-Ou-Mandel (HOM) coincidence dip
     P_coinc(tau) with arbitrary BS reflectivity, polarization angle mismatch, crystal length, and filter mismatch.
  2. Multi-photon linear-optical Boson Sampling (n = 2..8 photons, m <= 12 modes) powered natively by
     Quandela's industry-standard Perceval C++ SLOS (`exqalibur`) backend with realistic single-photon source
     indistinguishability M and g^(2)(0) multi-photon noise modeling.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import perceval as pcvl

C_UM_PER_FS = 0.299792458  # Speed of light: 0.2998 um/fs
LAMBDA_0_NM = 810.0


def _fwhm_nm_to_sigma_rad_per_fs(fwhm_nm: float, center_nm: float = LAMBDA_0_NM) -> float:
    """Convert Gaussian intensity FWHM in nm to field amplitude std-dev sigma_omega in rad/fs."""
    # d_omega = 2*pi*c * d_lambda / lambda^2; intensity |F|^2 = exp(-d_w^2 / sigma_w^2) -> FWHM = 2*sqrt(ln 2)*sigma_w
    dw_fwhm = (2.0 * math.pi * (C_UM_PER_FS * 1000.0) * fwhm_nm) / (center_nm**2)
    return dw_fwhm / (2.0 * math.sqrt(math.log(2.0)))


def simulate_hom_jsa(
    crystal_length_mm: float = 15.0,
    pump_fwhm_nm: float = 0.8,
    filter_s_fwhm_nm: float = 3.0,
    filter_i_fwhm_nm: float = 3.0,
    filter_detune_nm: float = 0.0,
    bs_reflectivity: float = 0.5,
    pol_angle_diff_deg: float = 0.0,
    temporal_compensation: bool = True,
    delay_range_fs: float = 1200.0,
    n_delay_points: int = 81,
    n_freq_grid: int = 56,
) -> dict[str, Any]:
    """Compute Type-II PPKTP Joint Spectral Amplitude, Schmidt purity, and time-domain HOM dip curve."""
    # Real Type-II PPKTP (405 -> 810 nm) group-velocity mismatch relative to 405 nm pump (in fs/mm):
    #   tau_s = (1/v_gs - 1/v_gp) ≈ -170 fs/mm, tau_i = (1/v_gi - 1/v_gp) ≈ -250 fs/mm
    # A Sagnac loop or L/2 compensating birefringent crystal symmetrizes temporal walk-off (tau_s == tau_i)!
    if temporal_compensation:
        tau_s_fs_per_mm = -210.0
        tau_i_fs_per_mm = -210.0
    else:
        tau_s_fs_per_mm = -170.0
        tau_i_fs_per_mm = -250.0

    sig_p = _fwhm_nm_to_sigma_rad_per_fs(max(0.05, pump_fwhm_nm), center_nm=405.0)
    sig_s = _fwhm_nm_to_sigma_rad_per_fs(max(0.2, filter_s_fwhm_nm), center_nm=810.0)
    sig_i = _fwhm_nm_to_sigma_rad_per_fs(max(0.2, filter_i_fwhm_nm), center_nm=810.0)
    detune_rad_fs = (2.0 * math.pi * (C_UM_PER_FS * 1000.0) * filter_detune_nm) / (810.0**2)

    w_span = max(3.5 * max(sig_s, sig_i), 3.0 * sig_p, 0.025)
    ws = np.linspace(-w_span, w_span, n_freq_grid)
    dw = float(ws[1] - ws[0])
    W1, W2 = np.meshgrid(ws, ws, indexing="ij")

    # 1) Pump spectral envelope alpha(w1 + w2)
    alpha = np.exp(-0.5 * ((W1 + W2) / sig_p) ** 2)
    # 2) Type-II PPKTP phase-matching sinc(Delta_k * L / 2); np.sinc(x) = sin(pi x)/(pi x)
    arg_pm = 0.5 * crystal_length_mm * (tau_s_fs_per_mm * W1 + tau_i_fs_per_mm * W2)
    phi_pm = np.sinc(arg_pm / math.pi)
    # 3) Narrowband interference filters F_s(w1), F_i(w2)
    f_s = np.exp(-0.5 * (W1 / sig_s) ** 2)
    f_i = np.exp(-0.5 * ((W2 - detune_rad_fs) / sig_i) ** 2)

    jsa = alpha * phi_pm * f_s * f_i
    norm = math.sqrt(float(np.sum(np.abs(jsa) ** 2)) * (dw * dw))
    if norm > 1e-18:
        jsa = jsa / norm

    # Schmidt decomposition via SVD: JSA(w1, w2) * dw = U diag(s) V^dag
    _, sv, _ = np.linalg.svd(jsa * dw, full_matrices=False)
    sv_sq = sv**2
    sv_sq = sv_sq / max(float(np.sum(sv_sq)), 1e-12)
    spectral_purity = float(np.sum(sv_sq**2))
    schmidt_number = 1.0 / max(spectral_purity, 1e-9)

    # Polarization overlap |<psi_1 | psi_2>|^2 = cos^2(pol_angle_diff)
    pol_overlap = math.cos(math.radians(pol_angle_diff_deg)) ** 2
    r = max(0.01, min(0.99, float(bs_reflectivity)))
    t = 1.0 - r
    p_inf = r * r + t * t  # Coincidence probability at infinite delay (distinguishable limit)

    # Exact time-domain HOM integral: I(tau) = Re[ sum_{w1,w2} f*(w1,w2) f(w2,w1) e^{i(w1-w2)tau} dw^2 ]
    jsa_exchange = np.conj(jsa) * jsa.T * (dw * dw)
    w_diff = W1 - W2
    delays_fs = np.linspace(-delay_range_fs, delay_range_fs, n_delay_points)
    curve: list[dict[str, float]] = []
    coinc_vals: list[float] = []
    for tau in delays_fs:
        overlap_tau = float(np.real(np.sum(jsa_exchange * np.exp(1j * w_diff * float(tau)))))
        p_c = max(0.0, min(1.0, p_inf - 2.0 * r * t * pol_overlap * overlap_tau))
        coinc_vals.append(p_c)
        curve.append(
            {
                "delay_fs": round(float(tau), 1),
                "delay_um": round(float(tau) * C_UM_PER_FS, 2),
                "coincidence_prob": round(p_c, 6),
            }
        )

    p_min = min(coinc_vals)
    hom_visibility = (p_inf - p_min) / max(p_inf, 1e-12)
    # Estimate HOM dip FWHM in fs and um
    half_level = p_min + 0.5 * (p_inf - p_min)
    below = [float(delays_fs[i]) for i, v in enumerate(coinc_vals) if v <= half_level]
    fwhm_fs = (max(below) - min(below)) if len(below) >= 2 else 0.0
    fwhm_um = fwhm_fs * C_UM_PER_FS

    # Downsampled 24x24 JSA intensity heatmap for crisp UI visualization
    step_ds = max(1, n_freq_grid // 24)
    jsa_ds = np.abs(jsa[::step_ds, ::step_ds]) ** 2
    jsa_max = max(float(np.max(jsa_ds)), 1e-12)
    jsa_heatmap = (jsa_ds / jsa_max).round(4).tolist()
    wl_axis_nm = [
        round(810.0 - (float(w) * (810.0**2)) / (2.0 * math.pi * C_UM_PER_FS * 1000.0), 2)
        for w in ws[::step_ds]
    ]

    return {
        "params": {
            "crystal_length_mm": crystal_length_mm,
            "pump_fwhm_nm": pump_fwhm_nm,
            "filter_s_fwhm_nm": filter_s_fwhm_nm,
            "filter_i_fwhm_nm": filter_i_fwhm_nm,
            "filter_detune_nm": filter_detune_nm,
            "bs_reflectivity": r,
            "pol_angle_diff_deg": pol_angle_diff_deg,
            "temporal_compensation": temporal_compensation,
        },
        "metrics": {
            "hom_visibility": round(hom_visibility, 5),
            "p_coinc_zero_delay": round(p_min, 5),
            "p_coinc_infinite_delay": round(p_inf, 5),
            "dip_fwhm_fs": round(fwhm_fs, 1),
            "dip_fwhm_um": round(fwhm_um, 2),
            "spectral_purity": round(spectral_purity, 5),
            "schmidt_number_K": round(schmidt_number, 4),
            "exchange_symmetry_overlap": round(float(np.real(np.sum(jsa_exchange))), 5),
        },
        "curve": curve,
        "jsa_heatmap": jsa_heatmap,
        "wl_axis_nm": wl_axis_nm,
    }


def permanent_ryser(matrix: np.ndarray) -> complex:
    """Exact complex matrix permanent via Ryser's inclusion-exclusion formula in O(n * 2^n)."""
    a = np.asarray(matrix, dtype=np.complex128)
    n = a.shape[0]
    if n == 0:
        return 1.0 + 0.0j
    if n == 1:
        return complex(a[0, 0])
    if n == 2:
        return complex(a[0, 0] * a[1, 1] + a[0, 1] * a[1, 0])

    # Gray-code / direct subset sum over all non-empty subsets of columns {0..n-1}
    total = 0.0 + 0.0j
    for mask in range(1, 1 << n):
        # Sum columns selected by mask
        col_sum = np.zeros(n, dtype=np.complex128)
        bits = 0
        for j in range(n):
            if (mask >> j) & 1:
                col_sum += a[:, j]
                bits += 1
        prod = complex(np.prod(col_sum))
        sign = -1.0 if ((n - bits) % 2 == 1) else 1.0
        total += sign * prod
    return total


def _build_submatrix(u: np.ndarray, in_modes: list[int], out_modes: list[int]) -> np.ndarray:
    """Construct the n x n effective submatrix U_{out_modes, in_modes} (with mode multiplicities)."""
    return u[np.ix_(out_modes, in_modes)]


def _mode_factorial_prod(modes: list[int]) -> float:
    counts: dict[int, int] = {}
    for m in modes:
        counts[m] = counts.get(m, 0) + 1
    p = 1.0
    for c in counts.values():
        p *= math.factorial(c)
    return p


def boson_sampling_distribution(
    unitary: np.ndarray,
    input_modes: list[int],
    indistinguishability: float = 1.0,
    g2: float = 0.0,
    only_collision_free: bool = False,
    max_outcomes_returned: int = 128,
) -> dict[str, Any]:
    """Compute exact n-photon Boson Sampling distribution (n = 1..8, m <= 12) via Quandela Perceval SLOS (C++).

    Delegates Fock-space permanent evolution and noisy single-photon source modeling directly to
    `perceval.Processor("SLOS", ...)` with `perceval.NoiseModel(indistinguishability=M, g2=g2)`,
    alongside Perceval's classical distinguishable benchmark (`indistinguishability=0.0`).
    """
    u = np.asarray(unitary, dtype=np.complex128)
    m = u.shape[0]
    n = len(input_modes)
    if u.shape != (m, m):
        raise ValueError("Unitary matrix must be square.")
    if n < 1 or n > 8:
        raise ValueError("Supported photon count n is 1..8.")
    if m > 12:
        raise ValueError("Supported optical mode count m is <= 12.")

    indist = max(0.0, min(1.0, float(indistinguishability)))
    g2_val = max(0.0, min(0.25, float(g2)))

    # Build Perceval input Fock BasicState from input_modes
    in_occ = [0] * m
    for mode_idx in input_modes:
        if not (0 <= mode_idx < m):
            raise ValueError(f"Input mode {mode_idx} out of range [0, {m}).")
        in_occ[mode_idx] += 1
    in_state = pcvl.BasicState(in_occ)
    circuit = pcvl.Unitary(pcvl.Matrix(u))

    # 1) Quantum / noisy-source distribution via Perceval C++ SLOS
    q_noise = pcvl.NoiseModel(indistinguishability=indist, g2=g2_val)
    proc_q = pcvl.Processor("SLOS", circuit, noise=q_noise)
    proc_q.with_input(in_state)
    if g2_val > 0.0:
        proc_q.min_detected_photons_filter(n)
    q_raw = proc_q.probs()["results"]

    # 2) Classical distinguishable benchmark via Perceval SLOS (indistinguishability = 0.0)
    proc_d = pcvl.Processor("SLOS", circuit, noise=pcvl.NoiseModel(indistinguishability=0.0))
    proc_d.with_input(in_state)
    d_raw = proc_d.probs()["results"]

    # Collect union of all relevant Fock output states
    q_map: dict[tuple[int, ...], float] = {tuple(st): float(p) for st, p in q_raw.items()}
    d_map: dict[tuple[int, ...], float] = {tuple(st): float(p) for st, p in d_raw.items()}
    all_keys = set(q_map.keys()) | set(d_map.keys())

    # If g2 == 0 and m/n is moderate, ensure strictly suppressed Fock states are counted accurately
    if g2_val == 0.0 and m <= 8 and n <= 4:
        combos = (
            itertools.combinations(range(m), n)
            if only_collision_free
            else itertools.combinations_with_replacement(range(m), n)
        )
        for comb in combos:
            occ = [0] * m
            for mode_idx in comb:
                occ[mode_idx] += 1
            all_keys.add(tuple(occ))

    outcomes: list[dict[str, Any]] = []
    sum_q = 0.0
    sum_d = 0.0
    tvd_acc = 0.0
    bunched_q = 0.0
    bunched_d = 0.0
    suppressed_count = 0

    for occ_t in all_keys:
        is_bunched = any(v > 1 for v in occ_t)
        if only_collision_free and is_bunched:
            continue
        p_q = q_map.get(occ_t, 0.0)
        p_d = d_map.get(occ_t, 0.0)
        sum_q += p_q
        sum_d += p_d
        tvd_acc += abs(p_q - p_d)
        if is_bunched:
            bunched_q += p_q
            bunched_d += p_d
        if p_q < 1e-7 and p_d > 1e-4:
            suppressed_count += 1

        out_modes: list[int] = []
        for mode_idx, cnt in enumerate(occ_t):
            out_modes.extend([mode_idx] * cnt)
        occ_str = "|" + ",".join(str(v) for v in occ_t) + "⟩"
        outcomes.append(
            {
                "output_modes": out_modes,
                "occupation": occ_str,
                "is_bunched": is_bunched,
                "p_quantum": round(p_q, 6),
                "p_distinguishable": round(p_d, 6),
                "quantum_enhancement": round(p_q / max(p_d, 1e-9), 3) if p_d > 1e-9 else 0.0,
            }
        )

    outcomes_sorted = sorted(outcomes, key=lambda o: o["p_quantum"], reverse=True)
    if max_outcomes_returned > 0 and len(outcomes_sorted) > max_outcomes_returned:
        outcomes_returned = outcomes_sorted[:max_outcomes_returned]
    else:
        outcomes_returned = outcomes_sorted

    return {
        "backend": f"Perceval {pcvl.__version__} (SLOS C++ / exqalibur)",
        "n_photons": n,
        "m_modes": m,
        "input_modes": input_modes,
        "indistinguishability": round(indist, 4),
        "g2": round(g2_val, 4),
        "sum_p_quantum": round(sum_q, 6),
        "sum_p_distinguishable": round(sum_d, 6),
        "tvd_quantum_vs_distinguishable": round(0.5 * tvd_acc, 5),
        "bunched_prob_quantum": round(bunched_q, 5),
        "bunched_prob_distinguishable": round(bunched_d, 5),
        "strictly_suppressed_outcomes": suppressed_count,
        "total_outcomes": len(outcomes),
        "outcomes": outcomes_returned,
    }


def fourier_unitary(m: int) -> np.ndarray:
    """Discrete Fourier transform m x m optical interferometer unitary F_m."""
    idx = np.arange(m)
    return np.exp(2j * math.pi * np.outer(idx, idx) / m) / math.sqrt(m)


def haar_random_unitary(m: int, seed: int = 2013) -> np.ndarray:
    """Deterministic Haar-random m x m optical interferometer unitary via Mezzadri QR."""
    rng = np.random.default_rng(seed)
    z = (rng.normal(size=(m, m)) + 1j * rng.normal(size=(m, m))) / math.sqrt(2.0)
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    ph = d / np.where(np.abs(d) > 1e-12, np.abs(d), 1.0)
    return q * ph[np.newaxis, :]
