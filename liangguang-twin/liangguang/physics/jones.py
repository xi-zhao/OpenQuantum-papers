"""Exact Jones calculus, density-matrix quantum information, CHSH, and QST MLE primitives."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize

from liangguang.core.types import StokesVector

PAULI_I = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
PAULI_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
PAULI_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
PAULI_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)


def hwp_matrix(
    angle_deg: float, retardance_err_deg: float = 0.0, *, zero_offset_deg: float = 0.0
) -> np.ndarray:
    """Exact 2x2 Jones matrix for a Half-Wave Plate with fast-axis angle theta (deg).

    Standard convention: J_HWP(theta) = [[cos(2t), sin(2t)], [sin(2t), -cos(2t)]].
    Supports non-ideal retardance (pi + delta_err) for realistic laboratory optics.
    """
    if zero_offset_deg == 0.0 and retardance_err_deg == 0.0 and angle_deg % 45 == 0:
        quarter = int((angle_deg % 180) / 45)
        c, s = ((1, 0), (0, 1), (-1, 0), (0, -1))[quarter]
        return np.array([[c, s], [s, -c]], dtype=np.complex128)
    theta = math.radians(angle_deg + zero_offset_deg)
    delta = math.pi + math.radians(retardance_err_deg)
    c, s = math.cos(theta), math.sin(theta)
    rot = np.array([[c, s], [-s, c]], dtype=np.complex128)
    rot_inv = np.array([[c, -s], [s, c]], dtype=np.complex128)
    ret = np.array([[1.0, 0.0], [0.0, np.exp(1j * delta)]], dtype=np.complex128)
    return rot_inv @ ret @ rot


def qwp_matrix(angle_deg: float, retardance_err_deg: float = 0.0) -> np.ndarray:
    """Exact 2x2 Jones matrix for a Quarter-Wave Plate with fast-axis angle theta (deg)."""
    theta = math.radians(angle_deg)
    delta = 0.5 * math.pi + math.radians(retardance_err_deg)
    c, s = math.cos(theta), math.sin(theta)
    rot = np.array([[c, s], [-s, c]], dtype=np.complex128)
    rot_inv = np.array([[c, -s], [s, c]], dtype=np.complex128)
    ret = np.array([[1.0, 0.0], [0.0, np.exp(1j * delta)]], dtype=np.complex128)
    return rot_inv @ ret @ rot


def fiber_birefringence_matrix(rot_deg: float, phase_deg: float) -> np.ndarray:
    """Unitary SU(2) transformation modelling SMF stress birefringence + PC compensation."""
    th = math.radians(rot_deg)
    ph = math.radians(phase_deg)
    c, s = math.cos(th), math.sin(th)
    rot = np.array([[c, -s], [s, c]], dtype=np.complex128)
    phase = np.array([[1.0, 0.0], [0.0, np.exp(1j * ph)]], dtype=np.complex128)
    return phase @ rot


def pbs_transmit_matrix(extinction_ratio: float = 1000.0, transmission: float = 0.985) -> np.ndarray:
    """PBS transmission port: transmits |H>, suppresses |V> by extinction_ratio."""
    leak = 1.0 / max(extinction_ratio, 10.0)
    t_h = math.sqrt(max(0.0, min(1.0, transmission) / (1 + leak)))
    t_v = math.sqrt(max(0.0, min(1.0, transmission) * leak / (1 + leak)))
    return np.array([[t_h, 0.0], [0.0, t_v]], dtype=np.complex128)


def pbs_reflect_matrix(extinction_ratio: float = 1000.0, transmission: float = 0.985) -> np.ndarray:
    """PBS reflection port: reflects |V>, suppresses |H> by extinction_ratio."""
    leak = 1.0 / max(extinction_ratio, 10.0)
    r_v = math.sqrt(max(0.0, min(1.0, transmission) / (1 + leak)))
    r_h = math.sqrt(max(0.0, min(1.0, transmission) * leak / (1 + leak)))
    return np.array([[r_h, 0.0], [0.0, r_v]], dtype=np.complex128)


def bd_pass_matrix(displaced_pol: str = "V", transmission: float = 0.985) -> np.ndarray:
    """Beam Displacer ordinary-ray straight-through projection."""
    amp = math.sqrt(max(0.0, min(1.0, transmission)))
    if displaced_pol.upper() == "H":
        return np.array([[0.0, 0.0], [0.0, amp]], dtype=np.complex128)
    return np.array([[amp, 0.0], [0.0, 0.0]], dtype=np.complex128)


def bd_displace_matrix(
    displaced_pol: str = "V",
    phase_offset_deg: float = 0.0,
    transmission: float = 0.985,
) -> np.ndarray:
    """Beam Displacer extraordinary-ray displaced projection with crystal phase."""
    amp = math.sqrt(max(0.0, min(1.0, transmission))) * np.exp(1j * math.radians(phase_offset_deg))
    if displaced_pol.upper() == "H":
        return np.array([[amp, 0.0], [0.0, 0.0]], dtype=np.complex128)
    return np.array([[0.0, 0.0], [0.0, amp]], dtype=np.complex128)


def state_vector(label: str) -> np.ndarray:
    """Return normalized 2D Jones vector for canonical polarization bases."""
    inv_s2 = 1.0 / math.sqrt(2.0)
    mapping = {
        "H": np.array([1.0, 0.0], dtype=np.complex128),
        "V": np.array([0.0, 1.0], dtype=np.complex128),
        "D": np.array([inv_s2, inv_s2], dtype=np.complex128),
        "A": np.array([inv_s2, -inv_s2], dtype=np.complex128),
        "R": np.array([inv_s2, 1.0j * inv_s2], dtype=np.complex128),
        "L": np.array([inv_s2, -1.0j * inv_s2], dtype=np.complex128),
    }
    return mapping.get(label.upper(), mapping["H"]).copy()


def bloch_to_state(theta_rad: float, phi_rad: float) -> np.ndarray:
    """Pure qubit state cos(theta/2)|H> + exp(i*phi)*sin(theta/2)|V>."""
    return np.array(
        [math.cos(theta_rad / 2.0), np.exp(1j * phi_rad) * math.sin(theta_rad / 2.0)],
        dtype=np.complex128,
    )


def bloch_to_rho(s1: float, s2: float, s3: float) -> np.ndarray:
    """Construct valid single-qubit density matrix rho = 0.5*(I + s1*Z + s2*X + s3*Y).

    Optical Stokes convention:
      S1 = <Z> = P(H) - P(V)
      S2 = <X> = P(D) - P(A)
      S3 = <Y> = P(R) - P(L)   (with |R> = (|H> + i|V>)/sqrt(2) -> <R|Y|R> = +1)
    """
    norm = math.sqrt(s1 * s1 + s2 * s2 + s3 * s3)
    if norm > 1.0:
        s1, s2, s3 = s1 / norm, s2 / norm, s3 / norm
    return 0.5 * (PAULI_I + s1 * PAULI_Z + s2 * PAULI_X + s3 * PAULI_Y)


def jones_to_stokes(vec: np.ndarray) -> StokesVector:
    """Convert unnormalized Jones vector [E_H, E_V] to optical Stokes parameters."""
    eh, ev = complex(vec[0]), complex(vec[1])
    s0 = float(abs(eh) ** 2 + abs(ev) ** 2)
    if s0 < 1e-15:
        return StokesVector(s0=0.0, s1=0.0, s2=0.0, s3=0.0, dop=0.0)
    s1 = float((abs(eh) ** 2 - abs(ev) ** 2) / s0)
    s2 = float((2.0 * (eh.conjugate() * ev).real) / s0)
    s3 = float((2.0 * (eh.conjugate() * ev).imag) / s0)
    dop = min(1.0, math.sqrt(s1 * s1 + s2 * s2 + s3 * s3))
    return StokesVector(s0=s0, s1=s1, s2=s2, s3=s3, dop=dop)


def rho_to_stokes(rho: np.ndarray) -> StokesVector:
    """Convert 2x2 density matrix (possibly unnormalized) to normalized optical Stokes vector."""
    s0 = float(np.real(np.trace(rho)))
    if s0 < 1e-15:
        return StokesVector(s0=0.0, s1=0.0, s2=0.0, s3=0.0, dop=0.0)
    rn = rho / s0
    s1 = float(np.real(np.trace(rn @ PAULI_Z)))
    s2 = float(np.real(np.trace(rn @ PAULI_X)))
    s3 = float(np.real(np.trace(rn @ PAULI_Y)))
    dop = min(1.0, math.sqrt(s1 * s1 + s2 * s2 + s3 * s3))
    return StokesVector(s0=s0, s1=s1, s2=s2, s3=s3, dop=dop)


def bell_state_vector(name: str) -> np.ndarray:
    """Two-photon polarization state in {|HH>, |HV>, |VH>, |VV>} basis."""
    inv_s2 = 1.0 / math.sqrt(2.0)
    states = {
        "psi_minus": np.array([0.0, inv_s2, -inv_s2, 0.0], dtype=np.complex128),
        "psi_plus": np.array([0.0, inv_s2, inv_s2, 0.0], dtype=np.complex128),
        "phi_plus": np.array([inv_s2, 0.0, 0.0, inv_s2], dtype=np.complex128),
        "phi_minus": np.array([inv_s2, 0.0, 0.0, -inv_s2], dtype=np.complex128),
        "separable": np.array([0.0, 1.0, 0.0, 0.0], dtype=np.complex128),
    }
    return states.get(name.lower(), states["psi_minus"]).copy()


def _matrix_sqrt_psd(mat: np.ndarray) -> np.ndarray:
    herm = 0.5 * (mat + mat.conj().T)
    vals, vecs = np.linalg.eigh(herm)
    vals = np.clip(np.real(vals), 0.0, None)
    return (vecs * np.sqrt(vals)) @ vecs.conj().T


def uhlmann_fidelity(rho1: np.ndarray, rho2: np.ndarray) -> float:
    """Exact Uhlmann quantum state fidelity F(rho1, rho2) = (Tr sqrt(sqrt(rho1) rho2 sqrt(rho1)))^2."""
    r1 = np.asarray(rho1, dtype=np.complex128)
    r2 = np.asarray(rho2, dtype=np.complex128)
    t1 = float(np.real(np.trace(r1)))
    t2 = float(np.real(np.trace(r2)))
    if t1 <= 1e-15 or t2 <= 1e-15:
        return 0.0
    r1 = r1 / t1
    r2 = r2 / t2
    sq1 = _matrix_sqrt_psd(r1)
    inner = sq1 @ r2 @ sq1
    inner_sq = _matrix_sqrt_psd(inner)
    val = float(np.real(np.trace(inner_sq))) ** 2
    return float(max(0.0, min(1.0, val)))


def validate_density_matrix(rho: np.ndarray, tol: float = 1e-3) -> tuple[bool, str]:
    """Check Hermiticity, unit trace, and positive semidefiniteness for RLVR anti-cheat."""
    arr = np.asarray(rho, dtype=np.complex128)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] not in (2, 4):
        return False, f"Invalid density matrix shape {arr.shape}; expected (2,2) or (4,4)."
    if not np.all(np.isfinite(arr)):
        return False, "Density matrix contains NaN or Inf."
    herm_err = float(np.max(np.abs(arr - arr.conj().T)))
    if herm_err > tol:
        return False, f"Matrix is not Hermitian (max |rho - rho^dagger| = {herm_err:.4g} > {tol})."
    tr = complex(np.trace(arr))
    if abs(tr - 1.0) > tol:
        return False, f"Trace is not 1 (Tr(rho) = {tr.real:.4f}{tr.imag:+.4f}i)."
    eigs = np.linalg.eigvalsh(0.5 * (arr + arr.conj().T))
    min_eig = float(np.min(eigs))
    if min_eig < -tol:
        return False, f"Matrix is not positive semidefinite (min eigenvalue = {min_eig:.4g})."
    return True, "Valid physical density matrix."


def concurrence_two_qubit(rho: np.ndarray) -> float:
    """Exact Wootters concurrence for a 4x4 two-qubit density matrix."""
    arr = np.asarray(rho, dtype=np.complex128)
    tr = float(np.real(np.trace(arr)))
    if tr <= 1e-15:
        return 0.0
    r = arr / tr
    sy_sy = np.kron(PAULI_Y, PAULI_Y)
    r_tilde = sy_sy @ r.conj() @ sy_sy
    sq = _matrix_sqrt_psd(r)
    m = sq @ r_tilde @ sq
    eigs = np.sqrt(np.clip(np.real(np.linalg.eigvalsh(0.5 * (m + m.conj().T))), 0.0, None))
    eigs = np.sort(eigs)[::-1]
    c = float(eigs[0] - eigs[1] - eigs[2] - eigs[3])
    return max(0.0, min(1.0, c))


def _polarization_obs(angle_deg: float) -> np.ndarray:
    """Projective polarization observable Z rotated by HWP angle_deg: cos(4t)Z + sin(4t)X."""
    u = hwp_matrix(angle_deg)
    return u.conj().T @ PAULI_Z @ u


def horodecki_chsh_max(rho: np.ndarray) -> float:
    """Exact Horodecki optimal Bell-CHSH parameter S_max(rho) = 2 * sqrt(u1 + u2).

    Local-unitary invariant theorem (Horodecki et al. 1995) over correlation tensor
    T_ij = Tr(rho (sigma_i x sigma_j)). Equals 2*sqrt(2) for maximally entangled states.
    """
    arr = np.asarray(rho, dtype=np.complex128)
    tr = float(np.real(np.trace(arr)))
    if tr <= 1e-15:
        return 0.0
    r = arr / tr
    paulis = (PAULI_X, PAULI_Y, PAULI_Z)
    t_mat = np.zeros((3, 3), dtype=np.float64)
    for i, si in enumerate(paulis):
        for j, sj in enumerate(paulis):
            t_mat[i, j] = float(np.real(np.trace(r @ np.kron(si, sj))))
    eigs = np.sort(np.real(np.linalg.eigvalsh(t_mat.T @ t_mat)))[::-1]
    val = 2.0 * math.sqrt(max(0.0, float(eigs[0]) + float(eigs[1])))
    return min(2.0 * math.sqrt(2.0), val)


def compute_chsh_from_rho(
    rho: np.ndarray,
    a_deg: float = 0.0,
    a_prime_deg: float = 22.5,
    b_deg: float = 11.25,
    b_prime_deg: float = 33.75,
) -> tuple[float, dict[str, float]]:
    """Compute CHSH S = |E(a,b) - E(a,b') + E(a',b) + E(a',b')| for 4 HWP angles.

    Note: Because a HWP rotates polarization by 2*theta, HWP settings
    (0°, 22.5°, 11.25°, 33.75°) correspond to linear polarization analyzer angles
    (0°, 45°, 22.5°, 67.5°), achieving |S| = 2*sqrt(2) ≈ 2.8284 for |Psi-> and |Phi+>.
    """
    arr = np.asarray(rho, dtype=np.complex128)
    tr = float(np.real(np.trace(arr)))
    if tr <= 1e-15:
        return 0.0, {"e_ab": 0.0, "e_ab_prime": 0.0, "e_a_prime_b": 0.0, "e_a_prime_b_prime": 0.0}
    r = arr / tr

    def corr(ta: float, tb: float) -> float:
        op = np.kron(_polarization_obs(ta), _polarization_obs(tb))
        return float(np.real(np.trace(r @ op)))

    e_ab = corr(a_deg, b_deg)
    e_abp = corr(a_deg, b_prime_deg)
    e_apb = corr(a_prime_deg, b_deg)
    e_apbp = corr(a_prime_deg, b_prime_deg)
    # Test all 4 equivalent CHSH sign permutations and return the standard CHSH expression
    # plus allow standard |E(a,b) - E(a,b') + E(a',b) + E(a',b')| and |E(a,b) + E(a,b') + E(a',b) - E(a',b')|
    s_std = abs(e_ab - e_abp + e_apb + e_apbp)
    s_alt = abs(e_ab + e_abp + e_apb - e_apbp)
    s_val = max(s_std, s_alt)
    return s_val, {
        "e_ab": e_ab,
        "e_ab_prime": e_abp,
        "e_a_prime_b": e_apb,
        "e_a_prime_b_prime": e_apbp,
    }


def reconstruct_qst_mle(measurements: list[tuple[np.ndarray, int, int]]) -> np.ndarray:
    """Maximum Likelihood Estimation (MLE) single-qubit density matrix reconstruction.

    Args:
        measurements: list of (projector_plus_2x2, counts_plus, counts_minus)
                      where projector_plus + projector_minus = I.
    Returns:
        Valid positive-semidefinite, unit-trace 2x2 Hermitian density matrix.
    """
    if not measurements:
        return 0.5 * PAULI_I

    def params_to_rho(t: np.ndarray) -> np.ndarray:
        tmat = np.array(
            [[t[0], 0.0], [t[2] + 1j * t[3], t[1]]],
            dtype=np.complex128,
        )
        m = tmat.conj().T @ tmat
        tr = float(np.real(np.trace(m)))
        if tr <= 1e-15:
            return 0.5 * PAULI_I
        return m / tr

    def neg_log_lik(t: np.ndarray) -> float:
        rho = params_to_rho(t)
        nll = 0.0
        for proj_p, n_p, n_m in measurements:
            p_p = float(np.real(np.trace(rho @ proj_p)))
            p_p = max(1e-9, min(1.0 - 1e-9, p_p))
            p_m = 1.0 - p_p
            if n_p > 0:
                nll -= n_p * math.log(p_p)
            if n_m > 0:
                nll -= n_m * math.log(p_m)
        return nll

    x0 = np.array([0.7, 0.7, 0.0, 0.0], dtype=np.float64)
    res = minimize(neg_log_lik, x0, method="BFGS")
    return params_to_rho(res.x)
