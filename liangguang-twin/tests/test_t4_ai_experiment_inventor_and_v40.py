"""Track 4 regression tests: Autonomous Multi-DOF AI Experiment Inventor, CLI/REST/MCP & v4.0.0 release."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

import liangguang
from liangguang.api.server import create_app
from liangguang.cli import app as cli_app
from liangguang.discovery.inventor import (
    InventionSpec,
    export_invention_bundle,
    invent_experiment,
    list_invention_targets,
)
from liangguang.mcp_server import server as mcp_server
from liangguang.physics.multidof_optimizer import extract_tunable_knobs
from liangguang.physics.multidof_presets import MULTIDOF_PRESETS


@pytest.mark.parametrize(
    "family",
    [
        "dual_plane_3d_router",
        "oam_parity_sorter",
        "freq_bin_gate",
        "time_bin_interferometer",
        "hyperentangled_discriminator",
        "nongaussian_cat_generator",
    ],
)
def test_blank_bench_ai_inventor_all_six_families_and_falsification(family: str):
    res = invent_experiment(InventionSpec(target_family=family, seed=42))
    assert res["status"] == "INVENTED_VERIFIED"
    assert res["passed"] is True
    assert res["winning_score"] >= res["threshold"]
    assert res["winning_score"] > res["bare_baseline_score"]
    assert res["falsification"]["passed"] is True
    assert res["falsification"]["drop"] > 0.25
    assert res["tolerance_robustness"]["mean"] > 0.85
    assert res["readiness"]["topology_verified"] is True
    assert res["readiness"]["mechanical_clearance_verified"] is True
    assert res["readiness"]["lab_bench_verified"] is False
    assert "<svg" in res["schematic_svg"]
    assert len(res["invention_hash"]) == 16


def test_inventor_deterministic_reproducibility_and_inventory_gate():
    r1 = invent_experiment(InventionSpec(target_family="oam_parity_sorter", seed=101))
    r2 = invent_experiment(InventionSpec(target_family="oam_parity_sorter", seed=101))
    assert r1["invention_hash"] == r2["invention_hash"]
    assert r1["winning_score"] == r2["winning_score"]

    # xue_13 inventory succeeds on 3D H-BD/V-BD router (all core 13 devices -> installable=True!)
    r_x13_ok = invent_experiment(
        InventionSpec(target_family="dual_plane_3d_router", inventory_profile="xue_13", seed=42)
    )
    assert r_x13_ok["passed"] is True
    assert r_x13_ok["installable"] is True

    # xue_13 inventory honestly prunes Dove prism on OAM parity sorter -> fails threshold
    r_x13_oam = invent_experiment(
        InventionSpec(target_family="oam_parity_sorter", inventory_profile="xue_13", seed=42)
    )
    assert r_x13_oam["passed"] is False
    assert r_x13_oam["candidates_pruned"] >= 1


def test_multidof_knob_extraction_and_cli_rest_mcp_v40(tmp_path: Path):
    assert liangguang.__version__ == "4.0.0"

    # Knob extraction covers waveplates, EOM, Squeezer, BS, Homodyne
    for key in ("dof_3d_2d_walk", "dof_qfp_freq_hadamard", "dof_nongaussian_cat_subtraction"):
        knobs = extract_tunable_knobs(MULTIDOF_PRESETS[key]["builder"]())
        assert len(knobs) >= 2

    # Bundle export writes SVG + BOM + Run Sheet + invention_report.json
    res = invent_experiment(InventionSpec(target_family="dual_plane_3d_router", seed=42))
    bundle_dir = tmp_path / "invent_bundle"
    files = export_invention_bundle(res, bundle_dir)
    assert Path(files["invention_report_json"]).is_file()
    assert (bundle_dir / "run_sheet.html").is_file()
    assert (bundle_dir / "run_sheet.json").is_file()

    # CLI `liangguang invent`
    runner = CliRunner()
    out_list = runner.invoke(cli_app, ["invent", "--list"])
    assert out_list.exit_code == 0 and "dual_plane_3d_router" in out_list.stdout

    cli_out_dir = tmp_path / "cli_out"
    out_run = runner.invoke(
        cli_app,
        ["invent", "--target", "oam_parity_sorter", "--seed", "42", "--out", str(cli_out_dir)],
    )
    assert out_run.exit_code == 0
    assert (cli_out_dir / "invention_report.json").is_file()

    # REST endpoints & v4.0.0 health
    app = create_app(trajectory_dir=tmp_path / "trajs")
    client = TestClient(app)
    assert client.get("/api/health").json()["version"] == "4.0.0"
    r_t = client.get("/api/inventor/targets")
    assert r_t.status_code == 200 and len(r_t.json()) == 6
    r_run = client.post(
        "/api/inventor/run",
        json={"target_family": "time_bin_interferometer", "inventory_profile": "full_dof", "seed": 42},
    )
    assert r_run.status_code == 200
    assert r_run.json()["passed"] is True

    # MCP tools
    mcp_targets = json.loads(mcp_server.list_invention_targets())
    assert len(mcp_targets) == len(list_invention_targets()) == 6
    mcp_res = json.loads(
        mcp_server.invent_quantum_experiment(
            target_family="dual_plane_3d_router", inventory_profile="xue_13", seed=42
        )
    )
    assert "schematic_svg" not in mcp_res
    assert mcp_res["passed"] is True
