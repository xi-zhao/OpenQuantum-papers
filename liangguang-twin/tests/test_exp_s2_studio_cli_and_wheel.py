"""CLI, spectator, sandbox handoff and isolated Studio release contracts."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import monotonic, sleep
from zipfile import ZipFile

import httpx
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from liangguang.api.server import create_app
from liangguang.cli import app
from liangguang.core.types import BenchState
from liangguang.env.exploration import ARENAS, POLAR, TITLES, TRACE_NAME

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "data/benchmarks"
STEM = "v2_discovery_rehearsal"


def test_explore_list():
    runner = CliRunner()
    listing = runner.invoke(app, ["explore", "--list"])
    assert listing.exit_code == 0
    assert all(name in listing.stdout for name in (*ARENAS, *TITLES))


def test_explore_cli(tmp_path):
    runner = CliRunner()
    out = tmp_path / "run.json"
    run = runner.invoke(app, ["explore", "--arena", POLAR, "--seed", "42", "--out", str(out)])
    assert run.exit_code == 0, run.output
    history = json.loads(out.read_bytes())["history"]
    assert history[-1]["verdict_card"]["verdict"] in run.stdout
    assert all(row["human_summary"] in run.stdout for row in history)


def test_explore_refuses_frozen_output(tmp_path):
    frozen = FROZEN / TRACE_NAME
    link = tmp_path / "trace.json"
    link.symlink_to(frozen)
    before = frozen.read_bytes()
    for path in (link, frozen):
        assert CliRunner().invoke(app, ["explore", "--out", str(path)]).exit_code == 2
    assert frozen.read_bytes() == before


def test_spectator_and_sandbox(tmp_path):
    client = TestClient(create_app(tmp_path))
    base = "/api/exploration/sessions"
    assert client.get(base).json() == []
    start = client.post(base + "?compact=true", json={"arena_id": POLAR}).json()
    sid = start["session_id"]
    first, = client.get(base).json()
    assert first["session_id"] == sid and first["arena_id"] == POLAR
    assert first["created_at"] and not first["done"] and first["step_index"] == 0
    assert client.post(f"{base}/{sid}/run-demo").is_success
    final = client.get(f"{base}/{sid}?compact=false").json()["history"][-1]
    last, = client.get(base).json()
    assert last["done"] and last["step_index"] == final["step_index"]
    assert last["budget_remaining"] == final["budget_remaining"]
    assert last["verdict"] == final["verdict_card"]["verdict"]
    snapshot = final["bench_snapshot"]
    edges = client.post("/api/exploration/topology", json={"bench": snapshot}).json()
    assert edges and all(e["source"] != e["target"] for e in edges)
    session = client.post("/api/sessions/from-bench", json={"bench": snapshot}).json()
    obs = session["observation"]
    assert BenchState.model_validate(obs["bench"]) == BenchState.model_validate(snapshot)
    assert obs["apds"] and obs["beams"] and session["verification"] and session["simulation_meta"]
    assert client.get(f"/api/sessions/{session['session_id']}/dual-blueprint").status_code == 200
    assert client.delete(f"{base}/{sid}").is_success and client.get(base).json() == []


def test_release_wheel_over_loopback(tmp_path):
    build = tmp_path / "dist"
    subprocess.run(["uv", "build", "--wheel", "--out-dir", str(build)], cwd=ROOT, check=True)
    package = tmp_path / "wheel"
    cwd = tmp_path / "empty"
    cwd.mkdir()
    with ZipFile(build / "liangguang_twin-3.0.0-py3-none-any.whl") as archive:
        archive.extractall(package)
        for ext in ("json", "md"):
            name = f"{STEM}.{ext}"
            assert archive.read(f"liangguang/_bundled/benchmarks/{name}") == (FROZEN / name).read_bytes()
    # Have the child bind port zero, then publish its own port without a reservation race.
    script = """
import socket, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from liangguang.api import server
import uvicorn
assert Path(server.__file__).resolve().is_relative_to(Path(sys.argv[1]))
with socket.socket() as sock:
    sock.bind(('127.0.0.1', 0))
    Path(sys.argv[2]).write_text(str(sock.getsockname()[1]))
    uvicorn.Server(uvicorn.Config(server.app, log_level='warning')).run(sockets=[sock])
"""
    env = {k: v for k, v in os.environ.items() if not k.startswith("LIANGGUANG_")}
    (tmp_path / "data").mkdir()
    env["LIANGGUANG_DATA_DIR"] = str(tmp_path / "data")
    portfile = tmp_path / "port"
    proc = subprocess.Popen(
        [sys.executable, "-I", "-c", script, str(package), str(portfile)], cwd=cwd, env=env
    )
    try:
        limit = monotonic() + 60
        with httpx.Client(trust_env=False) as client:
            while True:
                assert proc.poll() is None and monotonic() < limit, "Wheel server failed to start"
                if portfile.exists() and (port := portfile.read_text()):
                    url = f"http://127.0.0.1:{port}"
                    try:
                        root = client.get(url)
                        break
                    except httpx.ConnectError:
                        pass
                sleep(0.05)
            assert root.status_code == 200
            session = client.post(url + "/api/sessions", json={"preset_id":"he2026_hardy_kcbs"})
            assert session.status_code == 200
            session_url = url + "/api/sessions/" + session.json()["session_id"]
            for fmt in ("json","md","html"):
                response = client.get(session_url + "/run-sheet",params={"format":fmt})
                assert response.status_code == 200
            assert client.post(session_url + "/select-setting",json={"setting_id":"A2-C3"}).status_code == 200
            assert client.get(session_url + "/dual-blueprint?tiled=zip").status_code == 200
            js = re.search(r'src="(/assets/[^"]+\.js)"', root.text)[1]
            for path in (
                js,
                "/api/health",
                "/api/exploration/arenas",
                "/api/exploration/traces/latest",
                "/api/exploration/sessions",
                "/api/discovery/tracks",
                "/api/discovery/rehearsal",
                "/api/benchmarks/paper-generalization",
                "/api/rl/learning-proof",
                "/api/frontier/benchmark/latest",
                "/api/calibration/published-source-data",
            ):
                response = client.get(url + path)
                assert response.status_code == 200, path
                if path == js:
                    assert "javascript" in response.headers["content-type"]
                if path == "/api/exploration/traces/latest":
                    traces = response.json()["traces"]
                    assert {t["arena_id"] for t in traces} == set(ARENAS) and len(traces) == 3
                    assert all(t["done"] and t["history"][-1]["verdict_card"] for t in traces)
                    assert response.json() == json.loads((FROZEN / TRACE_NAME).read_bytes())
                if path == "/api/health":
                    assert response.json()["version"] == "3.0.0"
                if path == "/api/discovery/rehearsal":
                    assert response.json() == json.loads((FROZEN / f"{STEM}.json").read_bytes())
    finally:
        proc.terminate()
        proc.wait(timeout=10)
    assert not list(cwd.iterdir())
