"""Release contracts exercised through the installed package, CLI, REST and MCP."""
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

from fastapi.testclient import TestClient
import pytest
from typer.testing import CliRunner

from liangguang.api.server import create_app
from liangguang.cli import app
from liangguang.env.gym_wrapper import ParallelRolloutRunner
from liangguang.mcp_server import server as mcp
from liangguang.tasks.curriculum import TASK_REGISTRY
from liangguang.tasks.frontier import FRONTIER_TASK_REGISTRY
from liangguang.trajectories.store import TrajectoryStore, append_history

ROOT = Path(__file__).resolve().parents[1]


def check_unpacked_wheel():
    import re
    from pathlib import Path
    import sys

    from fastapi.testclient import TestClient

    sys.path.insert(0, sys.argv[1])
    from liangguang.api import server

    assert Path(server.__file__).resolve().is_relative_to(Path(sys.argv[1]))
    client = TestClient(server.create_app())
    assert len(client.get("/api/calibration/published-source-data").json()) == 2
    assert client.post("/api/calibration/published-source-data/run").json()["converged"]
    home = client.get("/")
    assert home.status_code == 200 and "</html>" in home.text
    asset = re.search(r'src="(/assets/[^"]+\.js)"', home.text)[1]
    js = client.get(asset)
    assert js.status_code == 200 and "javascript" in js.headers["content-type"]
    health = client.get("/api/health")
    assert health.status_code == 200 and health.json()["total_tasks_count"] == 21
    assert health.json()["version"] == "2.2.0"
    report = client.get("/api/frontier/benchmark/latest")
    assert report.status_code == 200
    rows = report.json()["rows"]
    assert len(rows) == 18 and len({r["task_id"] for r in rows}) == 6
    assert "runs" not in report.json()
    proof = client.get("/api/rl/learning-proof")
    assert proof.status_code == 200
    assert all(proof.json()["experiments"][k] for k in ("tomography", "design"))
    assert client.get("/../../etc/passwd").status_code == 404
    assert client.get("/%2e%2e/outside.txt").status_code == 404
    print(f"HTML {home.status_code}, JS {js.status_code} ({len(js.content)} bytes), "
          f"health {health.status_code}, L5 {report.status_code} ({len(rows)} rows), "
          f"RL {proof.status_code} (design, tomography)")


def test_isolated_wheel(tmp_path):
    subprocess.run(["uv", "build", "--wheel", "--out-dir", str(tmp_path)], cwd=ROOT, check=True)
    unpacked = tmp_path / "site"
    with ZipFile(next(tmp_path.glob("*.whl"))) as wheel:
        wheel.extractall(unpacked)
        resources = {p.split("/")[-1] for p in wheel.namelist() if "/_bundled/benchmarks/" in p}
        assert resources == {f"{name}.{ext}" for name in ("rl_learning_proof", "l5_ablation_report", "paper_generalization_report", "v2_discovery_rehearsal") for ext in ("md", "json")} | {"v2_exploration_traces.json"}
    cwd = tmp_path / "empty"
    cwd.mkdir()
    data = tmp_path / "volume"
    data.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith("LIANGGUANG_")}
    env["LIANGGUANG_DATA_DIR"] = str(data)
    script = inspect.getsource(check_unpacked_wheel) + "\ncheck_unpacked_wheel()"
    subprocess.run([sys.executable, "-I", "-c", script, str(unpacked)], cwd=cwd, env=env, check=True)
    assert list(cwd.iterdir()) == []
    assert (data / "trajectories").is_dir()


def test_cli_release_commands(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cli = CliRunner()

    def call(*args):
        res = cli.invoke(app, list(args), terminal_width=240)
        assert res.exit_code == 0, (res.output, res.exception)
        return res.output

    for args in (["--include-frontier"], ["--tier", "L5"]):
        output = call("tasks", *args)
        assert all(tid in output for tid in FRONTIER_TASK_REGISTRY)
    spec = json.loads(call("custom-sample", "--family", "target_state", "--seed", "4", "--holdout-topology"))
    assert spec["family"] == "target_state"
    drawings = json.loads(call("dual-blueprint", "--paper", "P18-Gao2024-YangLee", "--out", str(tmp_path)))
    assert "<svg" in Path(drawings["schematic_svg"]).read_text()
    assert 'mm"' in Path(drawings["physical_mm_svg"]).read_text()
    assert json.loads(Path(drawings["bom_json"]).read_text())

    frozen = Path("data/benchmarks")
    frozen.mkdir(parents=True)
    for ext in ("md", "json"):
        report = f"l5_ablation_report.{ext}"
        (frozen / report).write_bytes((ROOT / frozen / report).read_bytes())

    def hashes():
        return [hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(frozen.glob("l5*"))]

    before = hashes()
    call("frontier-eval", "--all", "--seeds", "42", "--max-sim-calls", "2", "--max-steps", "2")
    assert hashes() == before
    assert len(json.loads((frozen / "runs/l5_ablation_report.json").read_text())["rows"]) == 18
    assert cli.invoke(app, ["frontier-eval", "--out", str(frozen)]).exit_code != 0
    assert hashes() == before
    history = frozen / "history.json"
    history.write_text("[]")
    call("eval", "--tasks", next(iter(TASK_REGISTRY)), "--agents", "random", "--seeds", "1", "--workers", "1", "--no-save")
    assert history.read_bytes() == b"[]"


def test_rest_lifecycle(tmp_path, monkeypatch):
    client = TestClient(create_app(tmp_path / "trajectories"))

    def unexpected(*args, **kwargs):
        pytest.fail("health traversed trajectory files or built task instances")

    monkeypatch.setattr(TrajectoryStore, "stats", unexpected)
    monkeypatch.setattr("liangguang.api.server.list_task_specs", unexpected)
    health = client.get("/api/health").json()
    assert [health[k] for k in ("status", "core_equipment_count", "equipment_count", "tasks_count", "frontier_tasks_count", "total_tasks_count")] == ["ok", 13, 23, 15, 6, 21]
    assert client.get("/api/validation/latest").json()["available"] is False
    assert client.post("/api/benchmarks/run", json={"seeds": list(range(121))}).status_code == 422
    spec = client.post("/api/custom-tasks/sample", json={"family": "target_state"}).json()
    sid = client.post("/api/sessions", json={"custom_spec": spec}).json()["session_id"]
    paper = {"preset_id": "P18-Gao2024-YangLee"}
    assert client.post("/api/sessions", json=paper).status_code == 403
    assert client.post("/api/sessions/from-trajectory/missing").status_code == 403
    solved = client.post(f"/api/sessions/{sid}/auto-solve", json={"agent_name": "random"})
    assert solved.status_code == 200, solved.text
    new_id = solved.json()["session_id"]
    assert new_id != sid
    uri = f"/api/sessions/{new_id}"
    assert client.get(uri).status_code == 200
    assert client.delete(uri).status_code == 200
    assert client.get(uri).status_code == 404
    assert client.post("/api/sessions", json=paper).status_code == 200


def test_session_retention_and_idle_blind_expiry(tmp_path, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("liangguang.api.server.monotonic", lambda: clock[0])
    client = TestClient(create_app(tmp_path / "trajectories"))

    def open_session(**request):
        response = client.post("/api/sessions", json=request)
        assert response.status_code == 200
        return response.json()["session_id"]

    blind = open_session(task_id=next(iter(FRONTIER_TASK_REGISTRY)))
    first = open_session(preset_id="blank")
    oldest = open_session(preset_id="blank")
    for _ in range(125):
        open_session(preset_id="blank")
    assert client.get(f"/api/sessions/{first}").status_code == 200
    open_session(preset_id="blank")
    assert client.get("/api/health").json()["active_sessions"] == 128
    assert client.get(f"/api/sessions/{oldest}").status_code == 404
    assert client.get(f"/api/sessions/{blind}").status_code == 200
    clock[0] += 3601
    open_session(preset_id="P18-Gao2024-YangLee")
    assert client.get(f"/api/sessions/{blind}").status_code == 404
    assert client.get("/api/health").json()["active_sessions"] == 1


def test_history_concurrent_updates(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    path = tmp_path / "benchmarks/history.json"
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda number: append_history(path, {"id": number}), range(10)))
    assert sorted(row["id"] for row in json.loads(path.read_text())) == list(range(10))


def test_atomic_save_and_corrupt_files(tmp_path, monkeypatch):
    from liangguang.env.environment import LiangGuangEnv

    store = TrajectoryStore(tmp_path)
    env = LiangGuangEnv()
    env.reset(preset_id="mzi")
    traj = env.get_trajectory()
    path = store.save(traj)
    original = path.read_bytes()

    def fail_replace(src, dst):
        assert Path(src).parent == path.parent and dst == path
        raise OSError("interrupted")

    monkeypatch.setattr("liangguang.trajectories.store.os.replace", fail_replace)
    with pytest.raises(OSError):
        store.save(traj)
    assert path.read_bytes() == original and list(tmp_path.iterdir()) == [path]
    (tmp_path / "broken.json").write_text("{")
    assert len(store.list_all()) == 1
    assert store.stats()["corrupt_files"] == 1


@pytest.mark.parametrize("workers", [1, 2])
def test_partial_rollout(workers):
    runner = ParallelRolloutRunner(max_workers=workers, use_processes=False)
    tid = next(iter(TASK_REGISTRY))
    trajectories = runner.run_batch([(tid, 42, "random", {}), ("unknown", 42, "random", {})])
    assert [t.task_id for t in trajectories] == [tid]
    assert len(runner.errors) == 1 and runner.errors[0]["task_id"] == "unknown" and runner.errors[0]["error"]


@pytest.mark.parametrize(("module", "params"), [
    ("hom", {"delay_fs": 500, "filter_s_fwhm_nm": 3, "filter_i_fwhm_nm": 3}),
    ("boson_sampling", {"n_photons": 3, "n_modes": 4, "indistinguishability": 0.9, "g2": 0.03}),
    ("oam_walk", {"steps": 2, "z_prop_mm": 2}),
    ("oam_cglmp", {"dim": 3}),
    ("quantum_switch_battery", {"p_depol": 0.4}),
    ("causal_bell", {"visibility": 0.95}),
    ("contextuality_tradeoff", {"theta_deg": 30, "visibility": 0.95}),
])
def test_mcp_physics_contract(module, params):
    result = json.loads(mcp.simulate_advanced_physics(module, params))
    assert result and "error" not in result


def test_mcp_actions_and_boundaries(tmp_path, monkeypatch):
    monkeypatch.setenv("LIANGGUANG_BLUEPRINT_DIR", str(tmp_path / "safe"))
    monkeypatch.setattr(mcp, "_SESSIONS", {})
    monkeypatch.setattr(mcp, "_STORE", TrajectoryStore(tmp_path / "trajectories"))
    sid = json.loads(mcp.reset_episode(preset_id="bell_chsh"))["session_id"]
    counted = json.loads(mcp.measure_coincidence(sid))
    assert counted["info"]["action_ok"] and counted["coincidences"]
    for export in (mcp.export_lab_blueprint, mcp.export_dual_blueprint):
        with pytest.raises(ValueError, match="directory"):
            export(sid, output_dir=str(tmp_path / "safe" / ".." / "outside"))
    for payload in (mcp.scan_waveplate(sid, "hwp_a", num_points=5),
                    mcp.move_component(sid, "hwp_a", 8, 2), mcp.remove_component(sid, "hwp_a"),
                    mcp.submit_solution(sid)):
        assert isinstance(json.loads(payload)["truncated"], bool)
    blind = json.loads(mcp.reset_episode(task_id=next(iter(FRONTIER_TASK_REGISTRY))))["session_id"]
    with pytest.raises(ValueError, match="blind"):
        mcp.reset_episode(paper_id="P18-Gao2024-YangLee")
    with pytest.raises(ValueError, match="blind"):
        mcp.compile_optical_graph("{}")
    assert json.loads(mcp.close_session(blind))["closed"] == blind
    assert json.loads(mcp.reset_episode(paper_id="P18-Gao2024-YangLee"))["session_id"]
