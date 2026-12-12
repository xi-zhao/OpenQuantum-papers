"""M2 regression contracts for physical observables and laboratory inputs."""

import csv
import io
import math
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from liangguang.api.server import create_app
from liangguang.cli import app
from liangguang.core.types import ComponentType
from liangguang.physics.manufacturability import diagnose_bench_manufacturability
from liangguang.physics.presets import build_preset
from liangguang.physics.quantum_switch import simulate_causal_bell_switch
from liangguang.physics.system_id import parse_lab_csv_to_settings
from liangguang.validation.level3_sim2real import run_level3_sim2real_validation

SAMPLE = (
    Path(__file__).resolve().parents[1] / "docs/examples/sample_lab_calibration.csv"
)


@pytest.mark.parametrize(("v", "error"), [(1.0, 0.0), (0.96, 0.015), (0, 0.5)])
def test_vbc_joint_distribution(v, error):
    result = simulate_causal_bell_switch(v, error)
    p = np.asarray(result["joint_probabilities"]).reshape(16, 16)
    assert np.min(p) >= -1e-15
    assert np.max(abs(p.sum(axis=1) - 1)) < 1e-12
    m = result["metrics"]
    assert m["max_norm_err"] < 1e-12
    # Werner mismatches occur with probability (1-v)/2. In the wrong
    # order the first Alice can guess the uniformly random other input half the time.
    signal = (3 + v) / 8
    win = 0.5 + v * (2 - error) * math.sqrt(2) / 8
    assert m["vbc_term1_a1_to_a2"] == pytest.approx(signal, abs=1e-12)
    assert m["vbc_term2_a2_to_a1"] == pytest.approx(signal, abs=1e-12)
    assert m["vbc_term3_chsh_win"] == pytest.approx(win, abs=1e-12)
    assert m["I_VBC_ICO"] == pytest.approx(2 * signal + win, abs=1e-12)
    assert m["I_VBC_DCO_dephased"] == pytest.approx(
        2 * signal + 0.5 + v * math.sqrt(2) / 8, abs=1e-12
    )
    assert m["I_VBC_DCO_dephased"] <= 1.75
    if v == 1:
        assert abs(m["I_VBC_ICO"] - (1.5 + math.sqrt(2) / 4)) < 1e-12
    if v == 0.96:
        assert m["I_VBC_ICO"] > 1.75 and abs(m["I_VBC_ICO"] - 1.8090) < 0.03
    assert m["causal_inequality_violated"] == (m["I_VBC_ICO"] > 1.75)


def test_level3_evidence_denominator():
    report = run_level3_sim2real_validation()
    rows = report["checks"]
    assert [r["evidence_type"] for r in rows] == [
        "published_experiment",
        "published_experiment",
        "literature_envelope",
        "published_experiment",
        "synthetic_self_benchmark",
        "published_source_data",
        "published_source_data",
        "published_source_data",
        "published_source_data",
        "published_source_data",
    ]
    assert all(
        r["source_reference_detail"] and r["unit"] and r["evidence_label_zh"]
        for r in rows
    )
    assert report["mean_sim2real_gap_pct"] == report["published_exp_mean_gap_pct"]
    assert report["published_exp_mean_gap_pct"] == round(
        np.mean([rows[i]["calibrated_gap_pct"] for i in (0, 1, 3)]), 3
    )
    assert (
        report["synthetic_system_id_holdout_tvd_pct"] == rows[4]["calibrated_gap_pct"]
    )
    assert rows[2]["published_exp"] is None and rows[4]["published_exp"] is None


@pytest.mark.parametrize(
    ("csv_text", "column", "line"),
    [
        ("a,b\n-1,1", "a", 2),
        ("a,b\n1,NaN", "b", 2),
        ("a,b\n1,inf", "b", 2),
        ("a,b,integration_time_s\n1,0,0", "integration_time_s", 2),
        ("a,b,integration_time_s\n1,0,-1", "integration_time_s", 2),
        ("a,c\n1,2", "b", 1),
        ("a,b\n,1", "a", 2),
        ("a,b,ghost.angle_deg\n1,2,0", "ghost.angle_deg", 1),
        ("a,b,split\n1,1,other", "split", 2),
    ],
)
def test_lab_csv_reports_bad_cell(csv_text, column, line):
    with pytest.raises(ValueError, match=rf"第 {line} 行.*{column}"):
        parse_lab_csv_to_settings(csv_text, ["a", "b"], valid_component_ids={"a", "b"})


def test_lab_pack_cli_and_api(tmp_path):
    cli = CliRunner().invoke(app, ["calibrate", "--csv-file", str(SAMPLE)])
    assert cli.exit_code == 0, cli.output
    assert "converged=true train=12 holdout=3" in cli.output
    rows = list(csv.DictReader(io.StringIO(SAMPLE.read_text())))
    # Put the holdout batch first to catch accidental positional splitting.
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(sorted(rows, key=lambda r: r["split"]))
    client = TestClient(create_app(tmp_path / "trajs"))
    url = "/api/calibration/system-id"
    r = client.post(url, json={"csv_text": buf.getvalue()})
    assert r.status_code == 200, r.text
    fit = r.json()
    assert fit["converged"] and fit["train"]["dof"] == 36 - fit["num_fitted_params"]
    assert fit["holdout"]["dof"] == 9
    assert {s["setting_id"] for s in fit["holdout"]["per_setting"]} == {
        r["setting_id"] for r in rows if r["split"] == "holdout"
    }
    # One setting cannot identify all free components without regularization.
    data = "\n".join(SAMPLE.read_text().splitlines()[:2])
    fit = client.post(url, json={"csv_text": data, "reg_weight": 0}).json()
    assert fit["train"]["reduced_chi2"] is None
    assert not fit["covariance_estimated"] and fit["unidentifiable_params"]
    assert all(
        p["stderr"] is None and not p["identifiable"] for p in fit["fitted_params"]
    )
    rejected = client.post(url, json={"csv_text": data.replace("apd_1,", "typo,")})
    assert rejected.status_code == 422 and "apd_1" in rejected.json()["detail"]
    aborted = client.post(url, json={"csv_text": buf.getvalue(), "max_nfev": 1})
    assert aborted.status_code == 422 and aborted.json()["detail"]["converged"] is False


def test_p18_free_space_detection():
    bench = build_preset("P18-Gao2024-YangLee")
    coupled = diagnose_bench_manufacturability(bench)
    assert coupled["summary"]["best_smf_coupling_efficiency"] == round(
        max(c["eta_total"] for c in coupled["gaussian_3d_summary"]["couplings"]), 4
    )
    assert "SMF 耦合效率 0.0%" not in " ".join(coupled["summary"]["actionable_fixes"])
    bench.components = [
        c
        for c in bench.components
        if c.type not in (ComponentType.FC, ComponentType.SMF)
    ]
    summary = diagnose_bench_manufacturability(bench)["summary"]
    assert summary["best_smf_coupling_efficiency"] is None
    assert summary["lens_recommendation"] is None
    assert "SMF 耦合效率" not in " ".join(summary["actionable_fixes"])
