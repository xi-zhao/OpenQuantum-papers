"""FastAPI REST API & MCP Server end-to-end integration tests."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from liangguang.api.server import create_app
from liangguang.mcp_server import server as mcp_srv


def test_fastapi_full_lifecycle(tmp_path: Path):
    app = create_app(trajectory_dir=tmp_path / "trajs")
    client = TestClient(app)

    assert client.get("/api/health").json()["core_equipment_count"] == 13
    assert client.get("/api/health").json()["equipment_count"] == 23
    assert len(client.get("/api/catalog").json()) == 23
    assert len(client.get("/api/presets").json()) == 15
    assert len(client.get("/api/tasks").json()) == 15

    # 1) Create challenge session & auto-solve with Physics Expert
    res = client.post("/api/sessions", json={"task_id": "l1_qw_coin_calibration", "seed": 42})
    assert res.status_code == 200
    sid = res.json()["session_id"]

    # Manual scan step first
    step_res = client.post(
        f"/api/sessions/{sid}/step",
        json={"action_type": "scan_waveplate", "params": {"component_id": "coin_1", "num_points": 19}, "thought": "scan"},
    )
    assert step_res.status_code == 200
    assert step_res.json()["observation"]["last_scan"] is not None

    # Auto-solve saves verified trajectory
    solve_res = client.post(f"/api/sessions/{sid}/auto-solve", json={"agent_name": "expert"})
    assert solve_res.status_code == 200
    assert solve_res.json()["verification"]["passed"] is True
    ep_id = solve_res.json()["episode_id"]

    # 2) Trajectory list, detail, step replay & dataset export
    t_list = client.get("/api/trajectories").json()
    assert t_list["stats"]["total_trajectories"] >= 1
    detail = client.get(f"/api/trajectories/{ep_id}").json()
    assert detail["passed"] is True
    sim_step = client.post(f"/api/trajectories/{ep_id}/simulate-step/0").json()
    assert len(sim_step["simulation"]["beams"]) > 0

    for fmt in ("raw", "sft", "grpo"):
        exp = client.get(f"/api/datasets/export?fmt={fmt}").json()
        assert exp["meta"]["records"] >= 1

    # 3) Concurrent Benchmark API
    bm = client.post(
        "/api/benchmarks/run",
        json={"task_ids": ["l1_qw_coin_calibration", "l3_single_qubit_qst"], "seeds": [42], "agent_names": ["heuristic", "expert"], "max_workers": 2},
    ).json()
    assert bm["total_episodes"] == 4
    expert_row = next(r for r in bm["leaderboard"] if r["model_name"] == "physics-expert-solver")
    assert expert_row["pass_at_1"] == 1.0


def test_mcp_server_tools_end_to_end(tmp_path: Path, monkeypatch):
    from liangguang.trajectories.store import TrajectoryStore

    monkeypatch.setattr(mcp_srv, "_STORE", TrajectoryStore(tmp_path / "mcp_trajs"))
    tasks = json.loads(mcp_srv.list_tasks())
    assert len(tasks) == 15
    equip = json.loads(mcp_srv.list_equipment())
    assert len(equip) == 23

    started = json.loads(mcp_srv.reset_episode(task_id="l2_state_prep_from_scratch", seed=42, model_name="mcp-test"))
    sid = started["session_id"]

    placed = json.loads(
        mcp_srv.place_component(
            session_id=sid,
            component_type="HWP",
            x=7,
            y=4,
            params={"angle_deg": 22.5},
            thought="Place HWP at (7,4)",
        )
    )
    assert placed["info"]["action_ok"] is True

    sub = json.loads(mcp_srv.submit_solution(session_id=sid, thought="Submit test"))
    assert sub["terminated"] is True
    assert sub["trajectory_saved"] is True
    assert "verification" in sub
