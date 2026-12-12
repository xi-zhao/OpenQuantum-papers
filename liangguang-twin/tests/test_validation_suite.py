"""Automated regression tests for Level 1 (24 checks), Level 2 (40 checks · 23 Peng Xue 2015–2026), Level 3 (10 Sim-to-Real/System-ID) & Lab Alignment Guide."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from liangguang.api.server import create_app
from liangguang.physics.presets import preset_quantum_walk_3step
from liangguang.validation.runner import run_full_validation


def test_level1_level2_level3_physics_validation_all_pass(tmp_path: Path):
    report = run_full_validation(output_dir=tmp_path / "validation")
    assert report["all_passed"] is True
    assert report["summary"]["level1_passed"] == 24
    assert report["summary"]["level2_passed"] == 40
    assert report["summary"]["level2_recent_passed"] >= 14
    assert report["summary"]["level3_passed"] == 10
    assert report["summary"]["total_checks"] == report["summary"]["total_passed"] == 74
    assert report["level2"]["by_group"]["薛鹏组"] == {"passed": 23, "total": 23}
    assert report["level2"]["by_group"]["中科大"] == {"passed": 3, "total": 3}
    assert report["level2"]["by_group"]["多光子与高维OAM"] == {"passed": 4, "total": 4}
    assert report["level2"]["by_group"]["国际里程碑"] == {"passed": 6, "total": 6}
    assert report["level2"]["by_group"]["多自由度协议"] == {"passed": 4, "total": 4}
    # Verify ZERO year gaps across 2015–2026 for Peng Xue group!
    xue_years = {p["year"] for p in report["level2"]["papers"] if p.get("group") == "薛鹏组"}
    assert set(range(2015, 2027)).issubset(xue_years)
    assert report["level3"]["mean_sim2real_gap_pct"] < 1.5
    s3_5 = next(c for c in report["level3"]["checks"] if c["id"] == "S3-5-SystemID-Sub03Pct")
    assert s3_5["calibrated_gap_pct"] < 0.30
    assert (tmp_path / "validation" / "report.json").exists()
    assert (tmp_path / "validation" / "VALIDATION_REPORT.md").exists()


def test_validation_and_lab_alignment_api_endpoints(tmp_path: Path):
    app = create_app(trajectory_dir=tmp_path / "trajs")
    client = TestClient(app)

    res = client.post("/api/validation/run")
    assert res.status_code == 200
    body = res.json()
    assert body["all_passed"] is True
    assert body["summary"]["total_checks"] == 74

    latest = client.get("/api/validation/latest")
    assert latest.status_code == 200
    assert latest.json()["all_passed"] is True

    md = client.get("/api/validation/report.md")
    assert md.status_code == 200
    for expected in (
        "QuTiP",
        "P. Xue",
        "H. Gao",
        "Q. Lin",
        "K. Zhou",
        "060802",
        "070801",
        "210201",
        "Level 3",
    ):
        assert expected in md.text

    # Test real lab alignment guide & hardware tolerance profile switching on a live session
    sess = client.post("/api/sessions", json={"preset_id": "mzi", "seed": 42}).json()
    sid = sess["session_id"]

    guide_res = client.get(f"/api/sessions/{sid}/alignment-guide")
    assert guide_res.status_code == 200
    guide = guide_res.json()
    assert guide["path_budget"]["beam_height_mm"] == 100.0
    assert guide["path_budget"]["coherence_length_um"] > 50.0
    assert len(guide["placement_bom"]) > 5
    assert len(guide["sensitivities"]) > 3

    guide_md = client.get(f"/api/sessions/{sid}/alignment-guide.md")
    assert guide_md.status_code == 200
    assert "装调灵敏度与误差容限排行" in guide_md.text

    prof_res = client.post(f"/api/sessions/{sid}/apply-hardware-profile", json={"profile_id": "xue_csrc_bd", "seed": 42})
    assert prof_res.status_code == 200
    assert prof_res.json()["profile_id"] == "xue_csrc_bd"

    # Test partner-lab System-ID calibration endpoint
    cal_res = client.post(
        "/api/validation/calibrate",
        json={
            "bench": preset_quantum_walk_3step().model_dump(),
            "measured_probs": {"apd_0": 0.132, "apd_1": 0.608, "apd_2": 0.132, "apd_3": 0.128},
        },
    )
    assert cal_res.status_code == 200
    assert cal_res.json()["calibrated_sim2real_tvd"] <= cal_res.json()["ideal_sim2real_tvd"]
