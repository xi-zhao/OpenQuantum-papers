"""Deterministic quantum optics physics kernel for LiangGuang Twin."""

from liangguang.physics.engine import QuantumOpticsEngine, evaluate_chsh_experiment, run_waveplate_scan
from liangguang.physics.jones import (
    bell_state_vector,
    bloch_to_rho,
    bloch_to_state,
    compute_chsh_from_rho,
    concurrence_two_qubit,
    hwp_matrix,
    jones_to_stokes,
    qwp_matrix,
    reconstruct_qst_mle,
    rho_to_stokes,
    state_vector,
    uhlmann_fidelity,
    validate_density_matrix,
)

__all__ = [
    "QuantumOpticsEngine",
    "evaluate_chsh_experiment",
    "run_waveplate_scan",
    "bell_state_vector",
    "bloch_to_rho",
    "bloch_to_state",
    "compute_chsh_from_rho",
    "concurrence_two_qubit",
    "hwp_matrix",
    "jones_to_stokes",
    "qwp_matrix",
    "reconstruct_qst_mle",
    "rho_to_stokes",
    "state_vector",
    "uhlmann_fidelity",
    "validate_density_matrix",
]
