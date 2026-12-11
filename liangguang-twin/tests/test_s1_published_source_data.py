"""Publisher-source integrity, independent optics, split isolation and release interfaces."""

import json
import math
from pathlib import Path
import re

from fastapi.testclient import TestClient
import numpy as np
import pytest
from typer.testing import CliRunner

from liangguang.api.server import create_app
from liangguang.cli import app
from liangguang.mcp_server.server import run_published_source_data_calibration
from liangguang.physics import published_source_data as sd


def test_source_tables():
    datasets = sd.list_published_source_datasets()
    assert len(datasets) == 2
    checksums = []
    for d in datasets:
        assert re.fullmatch(r"10\.1038/s\d+-\d+-\d+-\d", d["doi"])
        archive = json.loads(
            (sd.published_source_dir() / (d["id"] + ".json")).read_text()
        )
        for b in archive["workbooks"]:
            assert b["url"].startswith("https://static-content.springer.com/esm/")
            checksums.append(b["sha256"])
            for t in b["panels"].values():
                assert t["rows"] and t["columns"] and b["sheet"]
                assert all(
                    math.isfinite(v) for row in t["rows"] for v in row if v is not None
                )
    assert checksums == [
        "cfe51a7b2942e9de986850fcf9461453001f99012b64cfff77a41be64a5c66e3",
        "449310b9eb59b0402189cd8417ec4d9d36c56cdee0da2550a2c6b1219d4a04b3",
        "46d2a8c57c3b730dc5527575306e86ab7ce8c57a6f761bd151acc62d14b97ff4",
        "e9dbb692f936526d88cef35c0394d0efdc9096d65dc0372a8e5f64d73e044b8a",
    ]
    assert sd._tables()["fig3b"]["rows"][4] == [21, -4, 0.01686, 0.01218, 0.00034]
    tai = sd.evaluate_xue2022_tai_source_data()["panels"]
    assert len(tai) == 7
    assert tai["fig2c"]["points"][0]["experiment"] == 0.00257
    assert tai["fig2c"]["points"][0]["errorbar"] == 0.00182
    assert tai["fig2d"]["mean_absolute_error"] == pytest.approx(0.04012057, abs=1e-7)


def test_engine_agrees_with_publisher_and_fit_model():
    panels = sd.evaluate_xue2020_source_data()["panels"]
    assert len(panels) == 8
    for panel, final, pol, gamma in sd.CASES:
        s = panels[final]
        assert s["max_abs_sim_error"] < 1.5e-4
        assert s["engine_vs_paper_sim_tvd"] < 1.5e-4
        assert s["bhattacharyya"] > 0.95
        assert s["uncalibrated_vs_exp_tvd"] < 0.16
        assert s["chi2_per_dof"] > 1
        for r in panels[panel]["steps"] + [s]:
            model = sd._model(pol, gamma, r["step"])[r["step"]]
            for p in r["points"]:
                assert abs(p["prediction"] - model[p["position"] + 8]) < 5e-7


def test_fit_excludes_holdout(monkeypatch):
    r = sd.calibrate_against_xue2020_published_exp()
    assert (
        r["converged"]
        and r["train_steps"] == list(range(1, 6))
        and r["holdout_steps"] == [6, 7]
    )
    assert r["train"]["calibrated_chi2_per_dof"] is None
    assert r["holdout"]["dof"] == 39
    assert r["calibrated_holdout_tvd"] == pytest.approx(0.08378745, abs=1e-6)
    assert r["uncalibrated_holdout_tvd"] == pytest.approx(0.08608091, abs=1e-6)
    assert np.isfinite([r["aic"], r["bic"]]).all()
    for p in r["parameters"].values():
        assert np.isfinite(p["value"])
        assert p["stderr"] is None or 0 < p["stderr"] < math.inf
    tables = sd._tables()
    for panel, final, _, _ in sd.CASES:
        for row in tables[panel]["rows"]:
            for index in (7, 8):
                if row[index] is not None:
                    row[index] += 0.12
        for row in tables[final]["rows"]:
            row[3] += 0.12
    monkeypatch.setattr(sd, "_tables", lambda: tables)
    altered = sd.calibrate_against_xue2020_published_exp()
    assert altered["parameters"] == r["parameters"] and altered["aic"] == r["aic"]
    assert altered["calibrated_holdout_tvd"] != r["calibrated_holdout_tvd"]


def test_source_interfaces(tmp_path: Path):
    client = TestClient(create_app(trajectory_dir=tmp_path))
    assert len(client.get("/api/calibration/published-source-data").json()) == 2
    result = client.post("/api/calibration/published-source-data/run").json()
    assert result == json.loads(run_published_source_data_calibration())
    cli = CliRunner().invoke(app, ["calibrate-published"])
    assert (
        cli.exit_code == 0
        and "Holdout" in cli.output
        and result["sha256"] in cli.output
    )
