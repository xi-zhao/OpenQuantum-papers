"""Track 3 regression tests: Multi-DOF arXiv-verified published Sim-to-Real calibration & strict holdout validation."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from liangguang.api.server import create_app
from liangguang.mcp_server import server as mcp_server
from liangguang.physics.multidof_calibration import (
    calibrate_dada2011_oam_cglmp,
    calibrate_eberle2013_cv_epr,
    calibrate_lu2018_qfp_freqbin,
    calibrate_neergaard2006_cat_state,
    list_multidof_published_datasets,
    run_multidof_calibration,
)


def test_dada2011_oam_cglmp_strict_holdout_calibration():
    # Table 5: unconcentrated d=2..14, strictly train d=2..7, predict d=8..14
    res = calibrate_dada2011_oam_cglmp("table5_unconcentrated_all_p")
    assert res["converged"] is True
    assert res["train"]["dims"] == [2, 3, 4, 5, 6, 7]
    assert res["holdout"]["dims"] == [8, 9, 10, 11, 12, 13, 14]
    assert len(res["points"]) == 13
    # Major reduction on unseen high-dimensional holdout
    assert res["holdout"]["calibrated_mae"] < 0.10
    assert res["holdout"]["calibrated_mae"] < res["holdout"]["uncalibrated_mae"] * 0.12
    assert res["holdout"]["calibrated_chi2_per_dof"] < 3.0
    assert res["holdout"]["uncalibrated_chi2_per_dof"] > 100.0

    # Also verify Table 3 (concentrated all-p) works cleanly
    res3 = calibrate_dada2011_oam_cglmp("table3_concentrated_all_p")
    assert res3["converged"] is True
    assert res3["holdout"]["calibrated_mae"] < res3["holdout"]["uncalibrated_mae"]


def test_lu2018_qfp_and_eberle2013_cv_and_neergaard2006_cat():
    lu = calibrate_lu2018_qfp_freqbin()
    assert lu["converged"] is True
    assert lu["fitted_params"]["hardware_insertion_loss_db"] == pytest.approx(12.5)
    assert abs(lu["observables"]["hadamard_success_calibrated"] - 0.9739) < 1e-4
    assert abs(lu["observables"]["hadamard_fidelity_calibrated"] - 0.99998) < 1e-4

    eb = calibrate_eberle2013_cv_epr()
    assert eb["converged"] is True
    assert eb["train_observable"]["calibrated"] == pytest.approx(0.360, abs=1e-4)
    # Zero-parameter holdout prediction of EPR-Reid product 0.0309 ± 0.0002
    assert eb["holdout_observable"]["abs_gap"] < 0.003
    assert eb["holdout_observable"]["predicted"] == pytest.approx(0.0309, abs=0.003)

    nn = calibrate_neergaard2006_cat_state()
    assert nn["converged"] is True
    assert nn["holdout_state_b"]["within_1sigma"] is True
    assert nn["holdout_state_b"]["calibrated_abs_gap"] < nn["holdout_state_b"]["ideal_abs_gap"]
    assert nn["holdout_state_b"]["cat_fidelity_at_paper_alpha"] == pytest.approx(0.4746, abs=0.005)
    assert nn["holdout_state_b"]["cat_fidelity_scan_opt"] == pytest.approx(0.5503, abs=0.005)


def test_multidof_calibration_rest_api_and_mcp(tmp_path):
    ds = list_multidof_published_datasets()
    assert len(ds) == 4
    assert {d["id"] for d in ds} == {
        "dada2011_oam_cglmp",
        "lu2018_qfp_freqbin",
        "eberle2013_cv_epr",
        "neergaard2006_cat_state",
    }

    app = create_app(trajectory_dir=tmp_path / "trajs")
    client = TestClient(app)

    r_list = client.get("/api/calibration/multidof/datasets")
    assert r_list.status_code == 200
    assert len(r_list.json()) == 4

    r_all = client.post("/api/calibration/multidof")
    assert r_all.status_code == 200
    assert r_all.json()["count"] == 4

    r_one = client.post("/api/calibration/multidof?dataset_id=eberle2013_cv_epr")
    assert r_one.status_code == 200
    assert r_one.json()["holdout_observable"]["abs_gap"] < 0.003

    r_bad = client.post("/api/calibration/multidof?dataset_id=nonexistent")
    assert r_bad.status_code == 422

    # MCP tool
    mcp_out = json.loads(mcp_server.calibrate_multidof_published_data("dada2011_oam_cglmp"))
    assert mcp_out["holdout"]["calibrated_mae"] < 0.10
    all_local = run_multidof_calibration()
    assert all_local["count"] == 4
