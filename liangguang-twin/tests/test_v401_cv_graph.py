from __future__ import annotations

import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from liangguang.api.server import create_app
from liangguang.core.types import Direction
from liangguang.physics.engine import QuantumOpticsEngine
from liangguang.physics.multidof_presets import MULTIDOF_PRESETS, optic
from liangguang.physics.nongaussian_cv import simulate_photon_subtraction


def _cat_bench():
    return MULTIDOF_PRESETS["dof_nongaussian_cat_subtraction"]["builder"]()


def test_disconnected_or_blocked_herald_yields_zero_herald_and_no_phantom_beams():
    eng = QuantumOpticsEngine()

    no_bs = _cat_bench()
    no_bs.components = [c for c in no_bs.components if c.id != "tap_bs"]
    s_nobs = eng.simulate(no_bs, deterministic_counts=True)
    ng_nobs = s_nobs.multidof["nongaussian"]
    assert ng_nobs["herald_event_defined"] is False
    assert ng_nobs["p_herald"] == 0.0
    assert ng_nobs["wigner_origin"] is None
    assert all((b.x2, b.y2) != (6, 1) for b in s_nobs.beams)

    off_apd = _cat_bench()
    off_apd.get_component("herald_pnrd").x = 12
    s_off = eng.simulate(off_apd, deterministic_counts=True)
    assert s_off.multidof["nongaussian"]["herald_event_defined"] is False
    assert s_off.multidof["nongaussian"]["p_herald"] == 0.0

    blocked_b = _cat_bench()
    s_blk = eng.simulate(
        blocked_b,
        deterministic_counts=True,
        blocked_incidence=("herald_pnrd", Direction("N")),
    )
    assert s_blk.multidof["nongaussian"]["herald_event_defined"] is False
    assert s_blk.multidof["nongaussian"]["p_herald"] == 0.0


def test_cascaded_output_bs_matches_loss_reference_and_is_list_order_invariant():
    eng = QuantumOpticsEngine()

    two_bs = _cat_bench()
    two_bs.components.extend(
        [
            optic("BS", 7, 4, id="bs7", orientation="/", reflectivity=0.5, transmission_loss=0.0),
            optic("BS", 9, 4, id="bs9", orientation="/", reflectivity=0.5, transmission_loss=0.0),
        ]
    )
    reordered = two_bs.model_copy(deep=True)
    reordered.components.reverse()

    ref_loss = _cat_bench()
    ref_loss.components.append(optic("IF", 8, 4, id="f1", transmission=0.5))
    ref_loss.components.append(optic("IF", 9, 4, id="f2", transmission=0.5))

    s_two = eng.simulate(two_bs, deterministic_counts=True).multidof["nongaussian"]
    s_rev = eng.simulate(reordered, deterministic_counts=True).multidof["nongaussian"]
    s_ref = eng.simulate(ref_loss, deterministic_counts=True).multidof["nongaussian"]

    assert s_two["eta_out"] == pytest.approx(0.25, abs=1e-9)
    assert s_two["p_herald"] == pytest.approx(s_ref["p_herald"], abs=1e-9)
    assert s_two["wigner_origin"] == pytest.approx(s_ref["wigner_origin"], abs=1e-6)
    assert s_two["best_cat_fidelity"] == pytest.approx(s_ref["best_cat_fidelity"], abs=1e-6)

    assert s_rev["p_herald"] == pytest.approx(s_two["p_herald"], abs=1e-12)
    assert s_rev["eta_out"] == pytest.approx(s_two["eta_out"], abs=1e-12)
    assert s_rev["wigner_origin"] == pytest.approx(s_two["wigner_origin"], abs=1e-12)


def test_arm_specific_filter_loss_and_off_axis_components_ignored():
    eng = QuantumOpticsEngine()
    base = eng.simulate(_cat_bench(), deterministic_counts=True).multidof["nongaussian"]

    off_if = _cat_bench()
    off_if.components.append(optic("IF", 8, 7, id="off_f", transmission=0.5))
    r_off = eng.simulate(off_if, deterministic_counts=True).multidof["nongaussian"]
    assert r_off["eta_out"] == pytest.approx(1.0, abs=1e-9)
    assert r_off["eta_herald"] == pytest.approx(1.0, abs=1e-9)
    assert r_off["wigner_origin"] == pytest.approx(base["wigner_origin"], abs=1e-9)

    on_if = _cat_bench()
    on_if.components.append(optic("IF", 8, 4, id="sig_f", transmission=0.5))
    r_on = eng.simulate(on_if, deterministic_counts=True).multidof["nongaussian"]
    assert r_on["eta_out"] == pytest.approx(0.5, abs=1e-9)
    assert r_on["eta_herald"] == pytest.approx(1.0, abs=1e-9)
    assert abs(r_on["wigner_origin"]) < 1e-5

    tap_if = _cat_bench()
    tap_if.components.append(optic("IF", 6, 3, id="tap_f", transmission=0.5))
    r_tap = eng.simulate(tap_if, deterministic_counts=True).multidof["nongaussian"]
    assert r_tap["eta_out"] == pytest.approx(1.0, abs=1e-9)
    assert r_tap["eta_herald"] == pytest.approx(0.5, abs=1e-9)
    assert r_tap["p_herald"] < base["p_herald"]

    for src_id in ("opo", "herald_pnrd", "homodyne"):
        b = _cat_bench()
        dummy = b.get_component(src_id).model_copy(deep=True)
        dummy.id = f"dummy_{src_id}"
        dummy.x = 13
        dummy.y = 7
        dummy.params.update(squeezing_db=1.0, quantum_efficiency=0.1)
        b.components.insert(0, dummy)
        r_dum = eng.simulate(b, deterministic_counts=True).multidof["nongaussian"]
        assert r_dum["p_herald"] == pytest.approx(base["p_herald"], abs=1e-9)
        assert r_dum["eta_out"] == pytest.approx(base["eta_out"], abs=1e-9)


@pytest.mark.parametrize("dark_hz", [160.0, 1e5, 1e6])
def test_dark_counts_counted_once_with_exact_poisson_gate_probability(dark_hz: float):
    eng = QuantumOpticsEngine()
    b = _cat_bench()
    b.get_component("opo").params.update(squeezing_db=0.0, rep_rate_hz=1e6)
    b.get_component("herald_pnrd").params.update(detector_mode="threshold", dark_count_hz=dark_hz)

    sim = eng.simulate(b, deterministic_counts=True, integration_time_s=1.0)
    expected_p = float(-np.expm1(-dark_hz / 1e6))
    expected_rate = expected_p * 1e6
    apd = next(a for a in sim.apds if a.detector_id == "herald_pnrd")
    assert sim.multidof["nongaussian"]["p_dark"] == pytest.approx(expected_p, rel=1e-6)
    assert apd.signal_rate_hz == pytest.approx(0.0, abs=1e-6)
    assert apd.total_rate_hz == pytest.approx(expected_rate, rel=1e-6)


def test_herald_apd_reports_tap_stats_and_zero_qe_or_zero_r_accounting():
    eng = QuantumOpticsEngine()
    sim = eng.simulate(_cat_bench(), deterministic_counts=True)
    apd = next(a for a in sim.apds if a.detector_id == "herald_pnrd")
    assert apd.photon_number_probs[0] > 0.95
    assert apd.photon_number_probs[1] == pytest.approx(sim.multidof["nongaussian"]["p_herald"], abs=1e-5)
    assert apd.photon_number_probs.get(3, 0.0) < 0.01

    dead = _cat_bench()
    dead.get_component("homodyne").params["quantum_efficiency"] = 0.0
    s_dead = eng.simulate(dead, deterministic_counts=True)
    assert s_dead.total_detected_prob == pytest.approx(0.0, abs=1e-9)
    assert s_dead.port_accounting["detected_prob"] == pytest.approx(0.0, abs=1e-9)
    assert s_dead.port_accounting["lost_prob"] == pytest.approx(1.0, abs=1e-9)

    zero_r = _cat_bench()
    zero_r.get_component("tap_bs").params["reflectivity"] = 0.0
    s_zr = eng.simulate(zero_r, deterministic_counts=True)
    assert s_zr.multidof["nongaussian"]["p_herald"] == 0.0
    assert s_zr.multidof["nongaussian"]["herald_event_defined"] is False
    assert s_zr.multidof["nongaussian"]["wigner_origin"] is None

    no_hd = _cat_bench()
    no_hd.components = [c for c in no_hd.components if c.id != "homodyne"]
    s_nohd = eng.simulate(no_hd, deterministic_counts=True)
    assert s_nohd.multidof["nongaussian"]["herald_event_defined"] is True
    assert s_nohd.multidof["nongaussian"]["homodyne_readout"] is None
    assert s_nohd.total_detected_prob == pytest.approx(0.0, abs=1e-9)
    assert s_nohd.port_accounting["open_port_prob"] == pytest.approx(1.0, abs=1e-9)


def test_conditional_homodyne_quadrature_tracks_lo_phase():
    eng = QuantumOpticsEngine()
    b0 = _cat_bench()
    b0.get_component("homodyne").params.update(lo_phase_deg=0.0, n_samples=0)
    b90 = _cat_bench()
    b90.get_component("homodyne").params.update(lo_phase_deg=90.0, n_samples=0)

    s0 = eng.simulate(b0, deterministic_counts=True)
    s90 = eng.simulate(b90, deterministic_counts=True)
    assert s0.multidof["nongaussian"]["wigner_origin"] == pytest.approx(
        s90.multidof["nongaussian"]["wigner_origin"], abs=1e-9
    )
    hd0 = s0.multidof["cv"]["detectors"]["homodyne"]
    hd90 = s90.multidof["cv"]["detectors"]["homodyne"]
    assert hd0["variance_snu"] == pytest.approx(1.06581, abs=1e-3)
    assert hd90["variance_snu"] == pytest.approx(8.44428, abs=1e-3)
    assert hd0["lo_phase_deg"] == 0.0
    assert hd90["lo_phase_deg"] == 90.0
    assert len(hd0["marginal_x"]) > 10 and len(hd0["marginal_pdf"]) == len(hd0["marginal_x"])


def test_high_squeezing_converges_and_api_allows_cutoff_112(tmp_path):
    exact_neg = 2.0 / math.sqrt(math.e) - 1.0
    res12 = simulate_photon_subtraction(squeezing_db=12.0, tap_reflectivity=0.05, subtract_photons=1)
    assert res12["numerical_converged"] is True
    assert res12["tail_probability"] < 1e-6
    assert abs(res12["wigner_negativity_volume"] / exact_neg - 1.0) < 0.015

    client = TestClient(create_app(trajectory_dir=tmp_path / "trajs"))
    resp = client.post(
        "/api/physics/nongaussian-cv",
        json={"operation": "photon_subtraction", "squeezing_db": 12.0, "fock_cutoff": 112},
    )
    assert resp.status_code == 200
    assert resp.json()["numerical_converged"] is True


@pytest.mark.parametrize(("squeezing_db", "angle_deg"), [(10.0, 45.0), (12.0, 45.0), (12.0, 30.0)])
def test_rotated_high_squeezing_cat_preserves_wigner_negativity_invariance(
    squeezing_db: float, angle_deg: float
):
    exact_neg = 2.0 / math.sqrt(math.e) - 1.0
    res = simulate_photon_subtraction(
        squeezing_db=squeezing_db,
        squeeze_angle_deg=angle_deg,
        tap_reflectivity=0.05,
        subtract_photons=1,
    )
    assert res["numerical_converged"] is True
    assert abs(res["wigner_negativity_volume"] / exact_neg - 1.0) < 0.005


def test_zero_herald_full_tap_and_blocked_homodyne_port_accounting():
    eng = QuantumOpticsEngine()

    b_zero_qe = _cat_bench()
    b_zero_qe.get_component("herald_pnrd").params["quantum_efficiency"] = 0.0
    s_zero_qe = eng.simulate(b_zero_qe, deterministic_counts=True)
    assert s_zero_qe.multidof["nongaussian"]["herald_event_defined"] is False
    assert s_zero_qe.total_detected_prob == pytest.approx(0.0, abs=1e-9)
    assert s_zero_qe.port_accounting["heralded_event_prob_per_pulse"] == pytest.approx(0.0, abs=1e-9)
    assert s_zero_qe.port_accounting["channel_transmission"] == pytest.approx(1.0, abs=1e-9)

    b_zero_r = _cat_bench()
    b_zero_r.get_component("tap_bs").params["reflectivity"] = 0.0
    s_zero_r = eng.simulate(b_zero_r, deterministic_counts=True)
    assert s_zero_r.multidof["nongaussian"]["herald_event_defined"] is False
    assert s_zero_r.total_detected_prob == pytest.approx(0.0, abs=1e-9)

    b_full_r = _cat_bench()
    b_full_r.get_component("tap_bs").params["reflectivity"] = 1.0
    b_full_r.get_component("herald_pnrd").params["detector_mode"] = "threshold"
    s_full_r = eng.simulate(b_full_r, deterministic_counts=True)
    assert s_full_r.total_detected_prob == pytest.approx(0.0, abs=1e-9)
    assert s_full_r.port_accounting["channel_transmission"] == pytest.approx(0.0, abs=1e-9)

    b_blk_hd = _cat_bench()
    s_blk_hd = eng.simulate(
        b_blk_hd, deterministic_counts=True, blocked_incidence=("homodyne", Direction("E"))
    )
    assert s_blk_hd.total_detected_prob == pytest.approx(0.0, abs=1e-9)
    assert s_blk_hd.port_accounting["open_port_prob"] == pytest.approx(0.0, abs=1e-9)
    assert s_blk_hd.port_accounting["lost_prob"] == pytest.approx(1.0, abs=1e-9)
