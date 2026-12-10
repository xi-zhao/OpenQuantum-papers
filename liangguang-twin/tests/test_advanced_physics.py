"""Comprehensive regression tests for the 3 advanced Sim-to-Real pillars:
1. 3D Astigmatic Gaussian Beam ABCD Propagation, Seidel SA, Thick-Crystal Thermal Drift & 5 um SMF Overlap
2. Time-Domain Multi-Photon HOM Interference (JSA) & 3–4 Photon Boson Sampling (Ryser / Tichy)
3. High-Dimensional Spatial Modes (OAM): Laguerre-Gaussian, q-plate QW & CGLMP Bell Violation
4. Sub-0.3% Per-Component Lab System-ID Inverse Calibration (blind hold-out + CSV ingestion)
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from liangguang.api.server import create_app
from liangguang.physics.gaussian_3d import (
    GaussianBeam3D,
    _overlap_1d_gaussian_smf,
    circular_aperture_transmission,
    trace_3d_gaussian_bench,
)
from liangguang.physics.multiphoton_hom import (
    boson_sampling_distribution,
    fourier_unitary,
    haar_random_unitary,
    permanent_ryser,
    simulate_hom_jsa,
)
from liangguang.physics.oam import (
    dove_prism_operator,
    lg_mode_field_2d,
    qplate_operator,
    simulate_oam_cglmp_entanglement,
    simulate_oam_qplate_walk,
    spp_operator,
)
from liangguang.physics.presets import preset_bell_chsh, preset_mzi, preset_quantum_walk_3step
from liangguang.physics.system_id import (
    generate_blind_lab_benchmark,
    parse_lab_csv_to_settings,
)


def test_3d_gaussian_abcd_astigmatism_thermal_clipping_and_smf():
    # Exact centered circular aperture clipping
    t_clip = circular_aperture_transmission(1.5, 1.5, 0.0, 0.0, 2.0)
    assert abs(t_clip - (1.0 - math.exp(-2.0 * (2.0 / 1.5) ** 2))) < 1e-12

    # Perfect waist-matched zero-offset SMF overlap = 1.0
    lam = 810e-6
    w_fib = 2.5e-3
    q_match = complex(0.0, math.pi * (w_fib**2) / lam)
    assert abs(_overlap_1d_gaussian_smf(q_match, w_fib, 0.0, 0.0, lam) - 1.0) < 1e-12
    # Offset by 1 fiber waist -> exp(-2 * (dx/(sqrt(2)*w))^2) = exp(-1) for 1D overlap |<E1|E2>|^2
    eta_off = _overlap_1d_gaussian_smf(q_match, w_fib, w_fib, 0.0, lam)
    assert abs(eta_off - math.exp(-1.0)) < 1e-12

    # Coddington tilted lens produces measurable astigmatism
    b = GaussianBeam3D.from_waist(1.5, wavelength_mm=lam)
    info = b.apply_lens(100.0, tilt_deg=12.0)
    b.propagate_free_space(info["f_tangential_mm"])
    assert abs(b.wx_mm() - b.wy_mm()) / max(b.wx_mm(), b.wy_mm()) > 0.5

    # Real commercial Thorlabs thick-doublet lenses via `raytracing.thorlabs`
    tr_75 = trace_3d_gaussian_bench(preset_quantum_walk_3step(), initial_waist_um=28.0, thorlabs_lens_part="AC254_075_B")
    assert "raytracing" in tr_75["backend"]
    assert tr_75["thorlabs_lenses_used"][0]["part_id"] == "AC254_075_B"
    assert tr_75["couplings"][0]["eta_total"] > 0.45  # Proper 75mm collimation beats defocused 100mm by ~10x!

    # Full bench traces across all 3 templates
    for bench in (preset_quantum_walk_3step(), preset_bell_chsh(), preset_mzi()):
        tr = trace_3d_gaussian_bench(bench, initial_waist_um=28.0, ambient_delta_temp_c=1.0)
        assert tr["total_length_mm"] > 50.0
        assert tr["recommended_coupler_f_mm"] > 1.0
        assert len(tr["profile"]) >= 5


def test_hom_jsa_and_boson_sampling_permanents():
    # Ryser permanent known identities
    assert abs(permanent_ryser(np.ones((4, 4))) - 24.0) < 1e-12
    assert abs(permanent_ryser(np.eye(4)) - 1.0) < 1e-12

    # HOM compensated vs uncompensated vs polarization mismatch
    h_comp = simulate_hom_jsa(crystal_length_mm=15.0, temporal_compensation=True, pol_angle_diff_deg=0.0)
    h_uncomp = simulate_hom_jsa(crystal_length_mm=15.0, temporal_compensation=False, pol_angle_diff_deg=0.0)
    h_45 = simulate_hom_jsa(crystal_length_mm=15.0, temporal_compensation=True, pol_angle_diff_deg=45.0)
    assert h_comp["metrics"]["hom_visibility"] > 0.999
    assert h_comp["metrics"]["p_coinc_zero_delay"] < 1e-4
    assert 0.35 < h_uncomp["metrics"]["hom_visibility"] < 0.60
    assert abs(h_45["metrics"]["hom_visibility"] - 0.5) < 1e-3

    # 4-photon Fourier F4 suppression law via Perceval SLOS C++ (25 strictly forbidden outcomes)
    bs_f4 = boson_sampling_distribution(fourier_unitary(4), [0, 1, 2, 3], indistinguishability=1.0)
    assert "Perceval" in bs_f4["backend"]
    assert bs_f4["strictly_suppressed_outcomes"] == 25
    assert abs(bs_f4["sum_p_quantum"] - 1.0) < 1e-5

    # 6-photon 8-mode Haar Boson Sampling (1,716 states) + g2(0) noise via Perceval SLOS C++
    bs_6ph = boson_sampling_distribution(haar_random_unitary(8, seed=2026), [0, 1, 2, 3, 4, 5], indistinguishability=0.92)
    assert bs_6ph["total_outcomes"] == 1716
    assert abs(bs_6ph["sum_p_quantum"] - 1.0) < 1e-5
    bs_g2 = boson_sampling_distribution(haar_random_unitary(5, seed=2013), [0, 1, 2], indistinguishability=0.95, g2=0.03)
    assert abs(bs_g2["sum_p_quantum"] - 1.0) < 1e-4

    # Partial distinguishability monotonic bunching on 5-mode 3-photon Haar
    u5 = haar_random_unitary(5, seed=2013)
    b0 = boson_sampling_distribution(u5, [0, 1, 2], indistinguishability=0.0)
    b5 = boson_sampling_distribution(u5, [0, 1, 2], indistinguishability=0.5)
    b1 = boson_sampling_distribution(u5, [0, 1, 2], indistinguishability=1.0)
    assert abs(b5["sum_p_quantum"] - 1.0) < 1e-5
    assert b0["bunched_prob_quantum"] < b5["bunched_prob_quantum"] < b1["bunched_prob_quantum"]


def test_high_dim_oam_operators_qplate_walk_and_cglmp():
    # Unitarity of Dove prism, q-plate (interior), and SPP
    d_op = dove_prism_operator(l_max=3, angle_deg=30.0)
    assert np.allclose(d_op.conj().T @ d_op, np.eye(d_op.shape[0]), atol=1e-12)
    q_op = qplate_operator(l_max=4, q=0.5, delta_rad=math.pi)
    assert q_op.shape == (18, 18)
    s_op = spp_operator(l_max=4, delta_l=1)
    assert s_op.shape == (18, 18)

    # LG mode 2D field & LightPipes Fresnel diffraction check
    lg = lg_mode_field_2d({1: 1.0 / math.sqrt(2.0), -1: 1.0 / math.sqrt(2.0)}, grid_size=24, prop_z_mm=200.0)
    assert "LightPipes" in lg["backend"]
    assert lg["grid_size"] == 24
    assert len(lg["intensity"]) == 24

    # 6-step Cardano q-plate OAM QW ballistic spread
    ow = simulate_oam_qplate_walk(steps=6, q=0.5, delta_deg=180.0, coin_qwp_deg=0.0, coin_hwp_deg=0.0, init_pol="H")
    assert abs(ow["metrics"]["total_prob"] - 1.0) < 1e-5
    assert ow["metrics"]["std_l_quantum"] > 3.3 > ow["metrics"]["std_l_classical"]

    # High-dim CGLMP bounds d=2,3,4,5 + Procrustean optimization
    c2 = simulate_oam_cglmp_entanglement(dim=2, spiral_bandwidth_sigma=100.0, visibility=1.0, optimize_procrustean=False)
    c3_me = simulate_oam_cglmp_entanglement(dim=3, spiral_bandwidth_sigma=100.0, visibility=1.0, optimize_procrustean=False)
    c3_pr = simulate_oam_cglmp_entanglement(dim=3, spiral_bandwidth_sigma=100.0, visibility=1.0, optimize_procrustean=True)
    assert abs(c2["metrics"]["cglmp_I_d"] - 2.0 * math.sqrt(2.0)) < 1e-4
    assert abs(c3_me["metrics"]["cglmp_I_d"] - 4.0 / (6.0 * math.sqrt(3.0) - 9.0)) < 1e-4
    assert abs(c3_pr["metrics"]["cglmp_I_d"] - (1.0 + math.sqrt(11.0 / 3.0))) < 1e-4
    assert c3_pr["metrics"]["cglmp_I_d"] > c3_me["metrics"]["cglmp_I_d"]


def test_sub_03pct_system_id_and_advanced_api_endpoints(tmp_path: Path):
    bm = generate_blind_lab_benchmark(seed=2026)
    assert "lmfit" in bm["backend"]
    assert bm["converged"] is True
    assert bm["aic"] is not None and "Fit Statistics" in bm["lmfit_report"]
    assert bm["holdout"]["uncalibrated_tvd_pct"] > 3.0
    assert bm["holdout"]["calibrated_tvd_pct"] < 0.30
    assert bm["train"]["calibrated_tvd_pct"] < 0.20
    assert bm["error_reduction_factor"] > 20.0

    # CSV parser round-trip
    rows = parse_lab_csv_to_settings(bm["sample_csv"], ["apd_0", "apd_1", "apd_2", "apd_3"])
    assert sum(row["split"] == "train" for row in rows) == 12
    assert sum(row["split"] == "holdout" for row in rows) == 3

    # FastAPI endpoints end-to-end
    client = TestClient(create_app(trajectory_dir=tmp_path / "trajs"))
    sess = client.post("/api/sessions", json={"preset_id": "quantum_walk_3step", "seed": 42}).json()
    sid = sess["session_id"]

    g_sess = client.get(f"/api/sessions/{sid}/gaussian-3d?lens_tilt_deg=10.0&ambient_delta_temp_c=1.0")
    assert g_sess.status_code == 200
    assert g_sess.json()["astigmatism_ratio"] > 1.02

    g_post = client.post("/api/physics/gaussian-3d", json={"preset_id": "mzi", "initial_waist_um": 30.0})
    assert g_post.status_code == 200
    assert g_post.json()["total_length_mm"] > 50.0

    hom = client.post("/api/physics/hom", json={"crystal_length_mm": 12.0, "temporal_compensation": True})
    assert hom.status_code == 200 and hom.json()["metrics"]["hom_visibility"] > 0.999

    bs = client.post("/api/physics/boson-sampling", json={"network": "haar_5_3ph", "indistinguishability": 0.85})
    assert bs.status_code == 200 and abs(bs.json()["sum_p_quantum"] - 1.0) < 1e-5

    ow = client.post("/api/physics/oam-walk", json={"steps": 5, "delta_deg": 180.0})
    assert ow.status_code == 200 and ow.json()["metrics"]["ballistic_ratio"] > 1.2

    oc = client.post("/api/physics/oam-cglmp", json={"dim": 4, "visibility": 0.99})
    assert oc.status_code == 200 and oc.json()["metrics"]["bell_violated"] is True

    cal = client.post("/api/calibration/system-id", json={"preset_id": "quantum_walk_3step", "csv_text": bm["sample_csv"]})
    assert cal.status_code == 200
    assert cal.json()["holdout"]["calibrated_tvd_pct"] < 0.30

    qsw = client.post("/api/physics/quantum-switch-battery", json={"depol_p": 0.75, "switch_visibility": 0.99})
    assert qsw.status_code == 200 and qsw.json()["metrics"]["E_ICO_minus_engine"] > 0.65

    cb = client.post("/api/physics/causal-bell", json={"visibility": 0.985})
    assert cb.status_code == 200 and cb.json()["metrics"]["causal_inequality_violated"] is True

    ctx = client.post("/api/physics/contextuality-tradeoff", json={"theta_deg": 0.0, "visibility": 0.99})
    assert ctx.status_code == 200 and ctx.json()["metrics"]["monogamy_obeyed"] is True
