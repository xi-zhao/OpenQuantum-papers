"""Unit & analytical tests for the 13-device Quantum Optics Physics Kernel."""

from __future__ import annotations


import numpy as np
import pytest

from liangguang.core.catalog import COMPONENT_CATALOG
from liangguang.core.types import ComponentType
from liangguang.physics.engine import (
    QuantumOpticsEngine,
    evaluate_chsh_experiment,
    run_waveplate_scan,
)
from liangguang.physics.jones import (
    bloch_to_rho,
    concurrence_two_qubit,
    horodecki_chsh_max,
    hwp_matrix,
    qwp_matrix,
    reconstruct_qst_mle,
    state_vector,
    uhlmann_fidelity,
    validate_density_matrix,
)
from liangguang.physics.presets import (
    preset_bell_chsh,
    preset_mzi,
    preset_quantum_walk_3step,
)


def test_catalog_contains_all_13_lab_devices():
    assert sum(m.tier == "core_13" for m in COMPONENT_CATALOG.values()) == 13
    assert len(COMPONENT_CATALOG) == 23
    expected = {
        ComponentType.PPKTP,
        ComponentType.DM,
        ComponentType.IF,
        ComponentType.BD,
        ComponentType.HWP,
        ComponentType.QWP,
        ComponentType.PBS,
        ComponentType.BS,
        ComponentType.MIRROR,
        ComponentType.LENS,
        ComponentType.FC,
        ComponentType.SMF,
        ComponentType.APD,
    }
    assert {k for k, v in COMPONENT_CATALOG.items() if v.tier == "core_13"} == expected


def test_jones_unitarity_and_canonical_gates():
    h = hwp_matrix(22.5)
    assert np.allclose(h.conj().T @ h, np.eye(2), atol=1e-12)
    out_d = h @ state_vector("H")
    assert abs(np.vdot(out_d, state_vector("D"))) == pytest.approx(1.0, abs=1e-9)

    x_gate = hwp_matrix(45.0)
    out_v = x_gate @ state_vector("H")
    assert abs(np.vdot(out_v, state_vector("V"))) == pytest.approx(1.0, abs=1e-9)

    q = qwp_matrix(45.0)
    assert np.allclose(q.conj().T @ q, np.eye(2), atol=1e-12)


def test_quantum_walk_3step_exact_interference():
    eng = QuantumOpticsEngine()
    bench = preset_quantum_walk_3step()
    res = eng.simulate(bench, seed=42, deterministic_counts=True)
    assert res.energy_conserved
    assert res.pump_suppression_ok
    assert res.global_visibility > 0.99

    probs = {a.detector_id: a.exact_prob for a in res.apds}
    tot = sum(probs.values())
    assert tot > 0.70
    assert probs["apd_0"] / tot == pytest.approx(0.125, abs=0.002)
    assert probs["apd_1"] / tot == pytest.approx(0.625, abs=0.002)
    assert probs["apd_2"] / tot == pytest.approx(0.125, abs=0.002)
    assert probs["apd_3"] / tot == pytest.approx(0.125, abs=0.002)

    scan = run_waveplate_scan(eng, bench, "coin_1", num_points=37, seed=42, deterministic_counts=True)
    assert len(scan.points) == 37
    assert scan.visibility_by_detector["apd_0"] > 0.99


def test_bell_chsh_violation_and_degradation():
    eng = QuantumOpticsEngine()
    bench = preset_bell_chsh()
    res = eng.simulate(bench, seed=42, deterministic_counts=True)
    assert res.energy_conserved
    assert res.concurrence > 0.96
    assert res.bell_fidelity_psi_minus > 0.96
    assert res.chsh_exact > 2.75

    chsh = evaluate_chsh_experiment(eng, bench, "hwp_a", "hwp_b", seed=42, deterministic_counts=True)
    assert chsh.s_exact > 2.75
    assert chsh.s_measured > 2.70

    # Removing IF on both arms degrades visibility and CHSH realistically
    bench.components = [c for c in bench.components if c.type != ComponentType.IF]
    res_no_if = eng.simulate(bench, seed=42, deterministic_counts=True)
    assert res_no_if.chsh_exact < res.chsh_exact - 0.5


def test_mzi_constructive_and_phase_inversion():
    eng = QuantumOpticsEngine()
    bench = preset_mzi()
    res0 = eng.simulate(bench, seed=42, deterministic_counts=True)
    p_b0 = next(a.exact_prob for a in res0.apds if a.detector_id == "apd_bright")
    p_d0 = next(a.exact_prob for a in res0.apds if a.detector_id == "apd_dark")
    assert p_b0 / (p_b0 + p_d0) > 0.99

    # Shifting upper arm mirror by 180 deg routes light completely to dark port
    m_up = bench.get_component("m_upper")
    assert m_up is not None
    m_up.params["phase_shift_deg"] = 180.0
    res180 = eng.simulate(bench, seed=42, deterministic_counts=True)
    p_b180 = next(a.exact_prob for a in res180.apds if a.detector_id == "apd_bright")
    p_d180 = next(a.exact_prob for a in res180.apds if a.detector_id == "apd_dark")
    assert p_d180 / (p_b180 + p_d180) > 0.99


def test_pump_leakage_without_dm_and_if():
    eng = QuantumOpticsEngine()
    bench = preset_quantum_walk_3step()
    bench.components = [c for c in bench.components if c.type not in (ComponentType.DM, ComponentType.IF)]
    res = eng.simulate(bench, seed=42, deterministic_counts=True)
    assert not res.pump_suppression_ok
    assert res.pump_leakage_total_hz > 10000.0
    assert res.global_visibility <= 0.82


def test_seeded_poisson_reproducibility():
    eng = QuantumOpticsEngine()
    bench = preset_quantum_walk_3step()
    r1 = eng.simulate(bench, seed=12345, deterministic_counts=False)
    r2 = eng.simulate(bench, seed=12345, deterministic_counts=False)
    assert [a.counts for a in r1.apds] == [a.counts for a in r2.apds]


def test_qst_mle_physical_reconstruction():
    true_rho = bloch_to_rho(0.45, -0.55, 0.50)
    rng = np.random.default_rng(7)
    ket_h = np.array([1.0, 0.0], dtype=np.complex128)
    meas = []
    for q, h in [(0.0, 0.0), (45.0, 22.5), (0.0, 22.5)]:
        u = hwp_matrix(h) @ qwp_matrix(q)
        proj = u.conj().T @ np.outer(ket_h, ket_h.conj()) @ u
        p = float(np.real(np.trace(true_rho @ proj)))
        n_p = int(rng.poisson(10000 * p))
        n_m = int(rng.poisson(10000 * (1.0 - p)))
        meas.append((proj, n_p, n_m))
    rho_hat = reconstruct_qst_mle(meas)
    ok, _ = validate_density_matrix(rho_hat)
    assert ok
    assert uhlmann_fidelity(rho_hat, true_rho) > 0.995
    assert concurrence_two_qubit(0.25 * np.eye(4, dtype=np.complex128)) == 0.0
    assert horodecki_chsh_max(0.25 * np.eye(4, dtype=np.complex128)) == 0.0
