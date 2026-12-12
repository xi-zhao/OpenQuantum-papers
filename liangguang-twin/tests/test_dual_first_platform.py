"""End-to-end verification of the Dual-First (RL-Agent + Experimentalist Build-Ready) platform upgrades."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from liangguang.api.server import create_app
from liangguang.core.types import Action, ActionType, BenchState, ComponentSpec, ComponentType
from liangguang.env.environment import LiangGuangEnv
from liangguang.env.gym_wrapper import GymnasiumOpticalEnv
from liangguang.mcp_server import server as mcp_srv
from liangguang.physics.engine import QuantumOpticsEngine
from liangguang.physics.experiment_design import inverse_design_bench, run_2d_parameter_sweep
from liangguang.physics.manufacturability import (
    analyze_mount_collisions,
    analyze_multipath_opl,
    diagnose_bench_manufacturability,
    generate_blueprint_svg,
)
from liangguang.physics.paper_templates import build_paper_bench, list_paper_templates
from liangguang.physics.presets import build_preset, preset_blank, preset_mzi, preset_quantum_walk_3step
from liangguang.trajectories.workspace_store import SharedWorkspaceStore

ALLOWED_13_DEVICES = {t for t in ComponentType}


def test_all_23_peng_xue_paper_templates_strictly_13_devices_and_unitary() -> None:
    templates = [t for t in list_paper_templates() if t["category"] != "多自由度"]
    assert len(templates) == 24
    years = {t["year"] for t in templates}
    assert years == set(range(2015, 2027))  # Zero year gaps across 2015–2026

    eng = QuantumOpticsEngine()
    for t in templates:
        bench = build_preset(t["paper_id"])
        assert len(bench.components) >= 12
        cells = [(c.x, c.y) for c in bench.components]
        assert len(cells) == len(set(cells)), f"Duplicate cells in {t['paper_id']}"
        assert all(c.type in ALLOWED_13_DEVICES for c in bench.components)
        sim = eng.simulate(bench, seed=42, deterministic_counts=True)
        assert sim.energy_conserved, f"Energy not conserved in {t['paper_id']}"
        assert sim.total_detected_prob > 0.02, f"No detected photons in {t['paper_id']}"


def test_opl_mismatch_detection_and_mirror_stage_compensation() -> None:
    # 1) Balanced BD quantum walk is naturally equal-OPL
    opl_qw = analyze_multipath_opl(preset_quantum_walk_3step())
    assert opl_qw["all_matched"] is True
    assert opl_qw["max_total_mismatch_um"] == 0.0

    # 2) P18 Yang-Lee MZI has uncompensated PPBS + 6 waveplates in lower arm (~17.8 mm)
    p18 = build_paper_bench("P18-Gao2024-YangLee")
    p18.get_component("m_up").params["stage_offset_mm"] = 0.0
    d1 = diagnose_bench_manufacturability(p18, compact=True)
    assert d1["summary"]["opl_all_matched"] is False
    assert d1["summary"]["max_opl_mismatch_um"] > 15000.0
    rep = next(r for r in d1["opl_mismatches"] if r["target_mirror_id"] == "m_up")
    shift_mm = rep["recommended_mirror_shift_um"] / 1000.0

    # Apply exact recommended 45-deg mirror stage shift -> ΔOPL drops to < 1 μm & READY_TO_BUILD!
    p18.get_component("m_up").params["stage_offset_mm"] = shift_mm  # type: ignore[union-attr]
    d2 = diagnose_bench_manufacturability(p18, compact=True)
    assert d2["summary"]["opl_all_matched"] is True
    assert d2["summary"]["max_opl_mismatch_um"] < 1.0
    assert d2["summary"]["verdict"] == "READY_TO_BUILD"


def test_mount_collision_and_printable_svg_blueprint() -> None:
    # Deliberately pack two bulky 32 mm mirrors side-by-side transversely (25 mm pitch < 32 mm)
    tight_bench = BenchState(
        width=10,
        height=6,
        components=[
            ComponentSpec(id="m1", type=ComponentType.MIRROR, x=3, y=2),
            ComponentSpec(id="m2", type=ComponentType.MIRROR, x=3, y=3),
        ],
    )
    mounts = analyze_mount_collisions(tight_bench)
    assert mounts["collision_count"] == 1
    assert mounts["ok"] is False

    svg_print = generate_blueprint_svg(preset_mzi(), title="Test MZI Print", theme="print")
    svg_dark = generate_blueprint_svg(preset_mzi(), title="Test MZI Dark", theme="dark")
    assert svg_print.startswith("<svg") and svg_print.endswith("</svg>")
    assert "Z = 100 mm" in svg_print
    assert "分步物理装调清单" in svg_print
    assert svg_dark.startswith("<svg") and "#080b10" in svg_dark


def test_2d_parameter_sweep_and_robust_inverse_design() -> None:
    qw = preset_quantum_walk_3step()
    sw = run_2d_parameter_sweep(qw, "coin_1", "angle_deg", "coin_2a", "angle_deg", grid_size=7, metric="apd_prob:apd_1")
    assert len(sw["z_matrix"]) == 7 and len(sw["z_matrix"][0]) == 7
    assert sw["optimal"]["value"] >= sw["z_min"]
    assert sw["plateau_robustness"]["area_fraction_95pct"] > 0.0

    # Inverse state preparation from blank bench -> synthesizes minimal 13-device bench with F > 0.999
    inv_st = inverse_design_bench(preset_blank(), goal_type="single_qubit_state", target_state="L", robust_sigma_deg=0.35)
    assert inv_st["synthesized_minimal_bench"] is True
    assert inv_st["after"]["score"] > 0.999
    assert inv_st["after"]["max_drift_at_sigma"] < 0.005

    # Inverse APD distribution on 3-step BD quantum walk -> TVD < 0.01
    inv_dist = inverse_design_bench(qw, goal_type="apd_distribution", target_distribution=[0.0, 0.5, 0.5, 0.0], robust_sigma_deg=0.35)
    assert inv_dist["after"]["score"] < 0.01


def test_rl_env_batch_edit_atomic_rollback_and_gym_compact() -> None:
    env = LiangGuangEnv()
    env.reset(preset_id="blank", seed=42)

    # Atomic batch build of 3 components in 1 step
    obs, _r, _t, _tr, info = env.step(
        Action(
            action_type=ActionType.BATCH_EDIT,
            params={
                "operations": [
                    {"op": "place", "type": "PPKTP", "x": 1, "y": 4, "id": "s1"},
                    {"op": "place", "type": "DM", "x": 2, "y": 4, "id": "d1"},
                    {"op": "place", "type": "APD", "x": 6, "y": 4, "id": "a1"},
                ]
            },
        )
    )
    assert info["action_ok"] is True
    assert len(obs.bench.components) == 3

    # Failing second op MUST roll back first op cleanly
    obs2, _r, _t, _tr, info2 = env.step(
        Action(
            action_type=ActionType.BATCH_EDIT,
            params={
                "operations": [
                    {"op": "place", "type": "HWP", "x": 4, "y": 4, "id": "h_tmp"},
                    {"op": "place", "type": "QWP", "x": 1, "y": 4, "id": "clash"},  # occupied!
                ]
            },
        )
    )
    assert info2["action_ok"] is False
    assert len(obs2.bench.components) == 3
    assert obs2.bench.get_component("h_tmp") is None

    # Zero-photon-cost manufacturability diagnose action
    _o3, _r3, _t3, _tr3, info3 = env.step(Action(action_type=ActionType.DIAGNOSE_BENCH))
    assert info3["action_ok"] is True
    assert "diagnostics" in info3

    # Compact Gymnasium wrapper with paper template reset & token savings
    full_env = GymnasiumOpticalEnv(preset_id="P07-Xiao2020-NHSE", compact_obs=False)
    comp_env = GymnasiumOpticalEnv(preset_id="P07-Xiao2020-NHSE", compact_obs=True, include_manufacturability_penalty=True)
    obs_full_str, _ = full_env.reset(seed=42)
    obs_comp_str, meta = comp_env.reset(seed=42)
    assert meta["preset_id"] == "P07-Xiao2020-NHSE"
    assert len(obs_comp_str) < len(obs_full_str) * 0.55


def test_mcp_dual_first_tools_and_shared_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIANGGUANG_BLUEPRINT_DIR", str(tmp_path))
    monkeypatch.setattr(mcp_srv, "_WORKSPACES", SharedWorkspaceStore(tmp_path / "ws"))

    papers = json.loads(mcp_srv.list_paper_templates())
    assert len(papers) == 35

    ep = json.loads(mcp_srv.reset_episode(paper_id="P31-Zhu2023-ICOBattery", compact=True))
    sid = ep["session_id"]

    diag = json.loads(mcp_srv.diagnose_manufacturability(sid, compact=True))
    assert diag["summary"]["opl_all_matched"] is True

    g3 = json.loads(mcp_srv.simulate_gaussian_3d(sid))
    assert "profile" in g3 and len(g3["profile"]) > 0

    ico = json.loads(mcp_srv.simulate_advanced_physics("quantum_switch_battery", {"depol_p": 0.75}))
    assert ico["metrics"]["ergotropy_ICO_minus"] > ico["metrics"]["ergotropy_DCO"]

    bp = json.loads(mcp_srv.export_lab_blueprint(sid, output_dir=str(tmp_path / "bp")))
    assert Path(bp["svg_path"]).exists()
    assert Path(bp["alignment_sop_md_path"]).exists()

    pub = json.loads(mcp_srv.publish_shared_design(sid, name="Agent ICO Battery Design", source_paper_id="P31-Zhu2023-ICOBattery"))
    listed = json.loads(mcp_srv.list_shared_designs(created_by="agent"))
    assert any(d["design_id"] == pub["design_id"] for d in listed)


def test_rest_api_dual_first_endpoints(tmp_path: Path) -> None:
    app = create_app(trajectory_dir=tmp_path / "trajs")
    client = TestClient(app)

    assert client.get("/api/health").json()["version"] == "3.1.0"
    r_papers = client.get("/api/paper-templates")
    assert r_papers.status_code == 200
    assert len(r_papers.json()) == 35

    r_sess = client.post("/api/sessions", json={"preset_id": "P18-Gao2024-YangLee", "seed": 42})
    assert r_sess.status_code == 200
    sid = r_sess.json()["session_id"]

    r_mfg = client.get(f"/api/sessions/{sid}/manufacturability")
    assert r_mfg.status_code == 200
    mfg = r_mfg.json()
    assert len(mfg["assembly_stages"]) >= 4
    assert len(mfg["sweepable_parameters"]) >= 2

    r_svg = client.get(f"/api/sessions/{sid}/blueprint.svg?theme=print")
    assert r_svg.status_code == 200
    assert "<svg" in r_svg.text

    r_sw = client.post(
        f"/api/sessions/{sid}/sweep-2d",
        json={"comp_x_id": "vh", "param_x": "angle_deg", "comp_y_id": "uh", "param_y": "angle_deg", "grid_size": 5},
    )
    assert r_sw.status_code == 200
    assert len(r_sw.json()["z_matrix"]) == 5

    r_inv = client.post(
        f"/api/sessions/{sid}/inverse-design",
        json={"goal_type": "max_contrast", "robust_sigma_deg": 0.25, "apply": True},
    )
    assert r_inv.status_code == 200
    assert r_inv.json()["applied"] is True

    r_ws = client.post("/api/workspaces", json={"session_id": sid, "name": "Lab Yang-Lee Optimized"})
    assert r_ws.status_code == 200
    did = r_ws.json()["design_id"]
    assert any(w["design_id"] == did for w in client.get("/api/workspaces").json())
    assert client.post(f"/api/sessions/{sid}/load-workspace/{did}").status_code == 200
