"""Run the published v1.1 contracts through their user-facing entry points."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Event, Thread
from zipfile import ZipFile
import os
import subprocess
import sys

from fastapi.testclient import TestClient
import pytest
from typer.testing import CliRunner

from liangguang.agents import paper_generalization as paper
from liangguang.agents.rl_trainer import generate, save
from liangguang.api.server import create_app
from liangguang.cli import app
from liangguang.mcp_server import server as mcp
from liangguang.physics.bench_examples import oam_walk_bench

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "data/benchmarks"
FAMILIES = ("distribution", "povm", "transfer")


def test_five_initializations_and_frozen_digest(tmp_path, monkeypatch):
    monkeypatch.setenv("LIANGGUANG_HOLDOUT_KEY", "independent-private-deployment")
    report = generate()
    save(report, tmp_path)
    path = "rl_learning_proof.json"
    assert (
        sha256((tmp_path / path).read_bytes()).digest()
        == sha256((FROZEN / path).read_bytes()).digest()
    )
    assert list(report["init_seeds"]) == [101, 202, 303, 404, 505]
    assert len(report["initializations"]) == 5
    for run in report["initializations"]:
        assert set(run["experiments"]) == {"design", "tomography", *FAMILIES}
        assert len(run["experiments"]["design"]) == 4
        for family in FAMILIES:
            seeds = report["instrument_test_seeds"][family]
            assert len(set(seeds)) >= 16 and set(seeds).isdisjoint(
                report["train_seeds"]
            )
            arms = run["experiments"][family]["unseen"]
            trained = arms["policy_ppo_trained"]
            assert (
                run["training"][family]["policy_ppo_trained"]["parameter_delta_l2"] > 0
            )
            for row in arms.values():
                assert row["invalid_action_rate"] == 0
                assert [e["seed"] for e in row["episodes"]] == list(seeds)
            for base in ("policy_untrained", "random_masked"):
                for metric in ("pass_rate", "mean_physics_score", "mean_return"):
                    assert trained[metric] > arms[base][metric]
                    contrast = report["paired_instrument_gains"][family][base][metric]
                    assert (
                        contrast["ci95"][0] > 0
                        and contrast["sign_test_p_one_sided"] < 0.05
                    )


def test_paper_physics_and_dual_drawings():
    report = paper.run_paper_generalization_benchmark()
    assert len(report["tasks"]) == 6
    for task in report["tasks"]:
        assert task["doi"].startswith("10.")
        for solver, expected in [("structured_blind", 1), ("random_blind", 0)]:
            scores = task["scores"][solver]
            assert scores["physics_pass_rate"] == scores["build_ready_rate"] == expected
            if expected:
                assert scores["measured"] == len(report["seeds"])
                assert all(r["metrics"]["dual_svg_valid"] for r in scores["runs"])
    scores = report["supplement"]["scores"]
    assert scores["structured_blind"]["physics_pass_rate"] == 1
    assert scores["random_blind"]["physics_pass_rate"] == 0


def test_cli_and_offline_llm(tmp_path, monkeypatch):
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            view = json.loads(data["messages"][-1]["content"])
            seen.append((self.path, data["model"], view))
            action = {"action_type": "submit_solution", "params": {}}
            if view["task_id"] == "paper_cardano2015_oam_walk" and view["step"] == 0:
                ops = [
                    dict(
                        op="place",
                        **c.model_dump(
                            mode="json", include={"id", "type", "x", "y", "params"}
                        ),
                    )
                    for c in oam_walk_bench().components
                ]
                action = {"action_type": "batch_edit", "params": {"operations": ops}}
            response = {"choices": [{"message": {"content": json.dumps(action)}}]}
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(response).encode())

        def log_message(self, *args):
            pass

    monkeypatch.setenv("LIANGGUANG_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    name = paper.BASENAMES[0]
    before = (FROZEN / name).read_bytes()
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            result = CliRunner().invoke(
                app,
                [
                    "paper-bench",
                    "--agents",
                    "llm",
                    "--llm-model",
                    "offline",
                    "--seeds",
                    "42",
                    "--llm-timeout-s",
                    "3",
                    "--llm-base-url",
                    f"http://127.0.0.1:{server.server_port}/v1",
                ],
            )
        finally:
            server.shutdown()
            thread.join()
    assert result.exit_code == 0, result.exception
    assert len(seen) == 8
    for path, model, view in seen:
        assert path == "/v1/chat/completions" and model == "offline"
        assert "ground_truth" not in view and "verification" not in view
        assert all("exact_prob" not in d for d in view["apds"])
    report = json.loads((tmp_path / "benchmarks/runs" / name).read_text())
    oam = next(p for p in report["tasks"] if p["family"] == "oam_walk")
    assert oam["scores"]["llm"]["build_ready_rate"] == 1
    rejected = CliRunner().invoke(app, ["paper-bench", "--out", str(FROZEN)])
    assert rejected.exit_code != 0 and (FROZEN / name).read_bytes() == before


def test_rest_mcp_precedence_and_blind_gate(tmp_path, monkeypatch):
    monkeypatch.setenv("LIANGGUANG_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(mcp, "_SESSIONS", {})
    client = TestClient(create_app())
    route = "/api/benchmarks/paper-generalization"
    assert client.get(route).json() == json.loads(
        (FROZEN / paper.BASENAMES[0]).read_text()
    )
    res = client.post(route + "/run", json={"solvers": ["random_blind"], "seeds": [77]})
    assert res.status_code == 200
    assert (
        res.json()
        == client.get(route).json()
        == json.loads(mcp.get_paper_generalization_report())
    )
    assert len(json.loads(mcp.list_paper_generalization_tasks())) == 6
    for invalid in (
        {"seeds": []},
        {"seeds": [0, 0]},
        {"seeds": list(range(9))},
        {"seeds": list(range(8)), "solvers": list(paper.SOLVERS)},
    ):
        assert client.post(route + "/run", json=invalid).status_code == 422
    task = "l5_bian_sic_povm"
    assert client.post("/api/sessions", json={"task_id": task}).status_code == 200
    assert (
        client.get(route).status_code == client.post(route + "/run").status_code == 403
    )
    mcp.reset_episode(task_id=task)
    for tool in (
        mcp.list_paper_generalization_tasks,
        mcp.get_paper_generalization_report,
    ):
        with pytest.raises(ValueError, match="active blind"):
            tool()


def test_single_paper_job(tmp_path, monkeypatch):
    entered, finish = Event(), Event()
    run = paper.run_paper_generalization_benchmark

    def delayed(*args, **kwargs):
        entered.set()
        assert finish.wait(10)
        return run(*args, **kwargs)

    monkeypatch.setattr(paper, "run_paper_generalization_benchmark", delayed)
    client = TestClient(create_app(tmp_path / "trajectories"))
    url = "/api/benchmarks/paper-generalization/run"
    body = {"solvers": ["random_blind"], "seeds": [42]}
    with ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(client.post, url, json=body)
        try:
            assert entered.wait(10) and client.post(url, json=body).status_code == 429
        finally:
            finish.set()
        assert job.result().status_code == 200


def test_wheel_against_empty_working_directory(tmp_path):
    subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(tmp_path)], cwd=ROOT, check=True
    )
    site = tmp_path / "wheel"
    with ZipFile(next(tmp_path.glob("*.whl"))) as archive:
        archive.extractall(site)
        for stem in ("paper_generalization_report", "rl_learning_proof"):
            for ext in ("json", "md"):
                name = f"{stem}.{ext}"
                assert (
                    archive.read("liangguang/_bundled/benchmarks/" + name)
                    == (FROZEN / name).read_bytes()
                )
    cwd = tmp_path / "empty"
    cwd.mkdir()
    script = """
import re, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from fastapi.testclient import TestClient
from liangguang.api import server
assert Path(server.__file__).resolve().is_relative_to(Path(sys.argv[1]))
client = TestClient(server.create_app())
def get(path):
    r = client.get(path)
    assert r.status_code == 200, (path, r.text[:100])
    return r
asset = re.search(r'src="(/assets/[^"]+\\.js)"', get('/').text)[1]
assert 'javascript' in get(asset).headers['content-type']
assert get('/api/health').json()['version'] == '2.2.0'
assert len(get('/api/frontier/tasks').json()) == 6
assert len(get('/api/benchmarks/paper-generalization').json()['tasks']) == 6
assert set(get('/api/rl/learning-proof').json()['experiments']) == {'design','povm','distribution','transfer','tomography'}
assert len(get('/api/calibration/published-source-data').json()) == 2
"""
    env = {k: v for k, v in os.environ.items() if not k.startswith("LIANGGUANG_")}
    env["LIANGGUANG_DATA_DIR"] = str(tmp_path / "writable")
    subprocess.run(
        [sys.executable, "-I", "-c", script, str(site)], cwd=cwd, env=env, check=True
    )
    assert not list(cwd.iterdir())
