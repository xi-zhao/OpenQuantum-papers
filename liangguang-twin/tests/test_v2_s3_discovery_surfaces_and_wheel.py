import hashlib
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from time import monotonic, sleep
from zipfile import ZipFile

import httpx
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from liangguang.api.server import create_app
from liangguang.cli import app
from liangguang.discovery import tracks
from liangguang.discovery.baselines import analyzer
from liangguang.mcp_server import server as mcp

ROOT = Path(__file__).resolve().parents[1]
STEM = tracks.REPORT_NAME
FROZEN = ROOT / "data/benchmarks"
PHASE = "track2a_correlated_drift_phase_sensing"
RUN = "/api/discovery/rehearsal/run"
AUDIT = "/api/discovery/audit-inventory"


def test_discover_cli(tmp_path, monkeypatch):
    runner = CliRunner()
    args = ["discover", "--track", PHASE, "--seeds", "42", "--max-evals", "4", "--out"]
    result = runner.invoke(app, [*args, str(tmp_path)])
    assert result.exit_code == 0, result.output
    report = json.loads((tmp_path / f"{STEM}.json").read_bytes())
    assert [(r["task_id"], r["seed"], r["eval_count"]) for r in report["campaigns"]] == [(PHASE, [42], 4)]
    assert report["campaigns"][0]["stop_reason"] in result.output
    assert report["evidence_status"] in result.output
    for ext in ("json", "md"):
        path = tmp_path / f"{STEM}.{ext}"
        assert str(path) in result.output and hashlib.sha256(path.read_bytes()).hexdigest() in result.output
    alias = tmp_path / "alias"
    alias.symlink_to(FROZEN, target_is_directory=True)
    monkeypatch.setenv("LIANGGUANG_BUNDLED_BENCHMARKS_DIR", str(tmp_path / "bundled"))
    for directory in (FROZEN, alias, tmp_path / "bundled" / "runs", ROOT / "liangguang/tmp"):
        result = runner.invoke(app, [*args, str(directory)])
        assert result.exit_code != 0 and "frozen" in result.output


def test_rest_rehearsal_contract_and_limits(tmp_path):
    client = TestClient(create_app(tmp_path / "trajectories"))
    catalog = client.get("/api/discovery/tracks").json()
    assert {c["task_id"] for c in catalog["tracks"]} == set(tracks.TRACKS)
    assert all(c["strong_baselines"] for c in catalog["tracks"])
    assert catalog["inventory"]["provenance"] == "assumed"
    assert catalog["inventory"]["unknown_fields"] and len(catalog["phase2_gates"]) == 5
    original = (FROZEN / f"{STEM}.json").read_bytes()
    assert client.get("/api/discovery/rehearsal").json() == json.loads(original)
    assert client.get("/api/discovery/rehearsal?summary=true").json()["source"] == "frozen"
    for body in ({"seeds": list(range(5))}, {"max_evals": 33}, {"out": str(FROZEN)}):
        assert client.post(RUN, json=body).status_code == 422
    assert not (tmp_path / "benchmarks/runs").exists()
    assert (FROZEN / f"{STEM}.json").read_bytes() == original


def test_rest_run_lock_and_latest(tmp_path, monkeypatch):
    entered, finish = Event(), Event()
    real = tracks.run_v2_offline_rehearsal

    def delayed(*args, **kwargs):
        entered.set()
        assert finish.wait(10)
        return real(*args, **kwargs)

    monkeypatch.setattr(tracks, "run_v2_offline_rehearsal", delayed)
    client = TestClient(create_app(tmp_path / "trajectories"))
    body = {"track": PHASE, "seeds": [7], "max_evals": 1}
    with ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(client.post, RUN, json=body)
        try:
            assert entered.wait(10)
            assert client.post(RUN, json=body).status_code == 429
        finally:
            finish.set()
        result = job.result()
    assert result.status_code == 200, result.text
    report = result.json()
    assert report["seeds"] == [7] and len(report["campaigns"]) == 1
    assert json.loads((tmp_path / "benchmarks/runs" / f"{STEM}.json").read_bytes()) == report
    assert client.get("/api/discovery/rehearsal").json() == report
    assert client.get("/api/discovery/rehearsal?summary=true").json()["source"] == "latest_run"


@pytest.mark.parametrize("violation", [False, True])
def test_rest_bench_audit(tmp_path, violation):
    bench = analyzer()
    if violation:
        bench.get_component("q").params["inventory_item_id"] = "absent"
    client = TestClient(create_app(tmp_path / "trajectories"))
    response = client.post(AUDIT, json={"bench": bench.model_dump(), "incident_trials": 1200})
    assert response.status_code == 200
    audit = response.json()
    assert bool(audit["inventory"]["violations"]) == violation
    assert audit["inventory"]["passed"] != violation
    assert audit["photon_ledger"]["incident_trials"] == 1200
    assert (
        set(audit["photon_ledger"]["ports"]) == set(audit["gaussian_3d"]["apd_arrival_probs"]) == {"a", "b"}
    )
    assert all(
        audit["novelty_audit"][k]
        for k in ("canonical_topology_hash", "ideal_operator_class", "drift_response_signature")
    )


def test_audit_flux_reference_and_ambiguous_inputs(tmp_path):
    client = TestClient(create_app(tmp_path / "trajectories"))
    bench = analyzer().model_dump()
    reference = {"reference_counts": 960, "reference_efficiency": 0.8, "exposure_s": 0.024}
    result = client.post(AUDIT, json={"bench": bench, "flux_reference": reference})
    assert result.status_code == 200
    ledger = result.json()["photon_ledger"]
    assert ledger["flux_basis"] == "reference" and ledger["incident_flux_hz"] == pytest.approx(50000)
    for body in (
        {},
        {"session_id": "ambiguous", "bench": bench},
        {"bench": bench, "incident_trials": 12, "flux_reference": reference},
    ):
        assert client.post(AUDIT, json=body).status_code == 422


def test_rest_session_blind_gate(tmp_path):
    client = TestClient(create_app(tmp_path / "trajectories"))
    free = client.post("/api/sessions", json={"preset_id": "quantum_walk_3step"}).json()["session_id"]
    assert client.post(AUDIT, json={"session_id": free}).status_code == 200
    blind = client.post("/api/sessions", json={"task_id": "l5_bian_sic_povm"}).json()["session_id"]
    for body in ({"bench": analyzer().model_dump()}, {"session_id": free}, {"session_id": blind}):
        assert client.post(AUDIT, json=body).status_code == 403
    assert client.get("/api/discovery/rehearsal").status_code == 403
    assert client.post(RUN, json={}).status_code == 403


def test_mcp_free_and_blind(tmp_path, monkeypatch):
    monkeypatch.setenv("LIANGGUANG_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(mcp, "_SESSIONS", {})
    sid = json.loads(mcp.reset_episode(preset_id="quantum_walk_3step"))["session_id"]
    assert len(json.loads(mcp.list_discovery_tracks())["tracks"]) == 2
    assert len(json.loads(mcp.get_discovery_rehearsal_report())["campaigns"]) == 4
    audit = json.loads(mcp.audit_bench_discovery_readiness(sid, incident_trials=1200))
    assert set(audit) == {"inventory", "photon_ledger", "gaussian_3d", "novelty_audit"}
    blind = json.loads(mcp.reset_episode(task_id="l5_bian_sic_povm"))["session_id"]
    for tool, args in (
        (mcp.get_discovery_rehearsal_report, ()),
        (mcp.audit_bench_discovery_readiness, (sid,)),
        (mcp.audit_bench_discovery_readiness, (blind,)),
    ):
        with pytest.raises(ValueError, match="active blind"):
            tool(*args)
    assert len(json.loads(mcp.list_discovery_tracks())["tracks"]) == 2


@pytest.mark.asyncio
async def test_discovery_tools_over_stdio(tmp_path):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    command = StdioServerParameters(
        command=sys.executable,
        args=["-m", "liangguang.cli", "mcp"],
        env={"LIANGGUANG_DATA_DIR": str(tmp_path)},
    )
    async with stdio_client(command) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        registered = {tool.name for tool in (await session.list_tools()).tools}
        assert {
            "list_discovery_tracks",
            "get_discovery_rehearsal_report",
            "audit_bench_discovery_readiness",
        } <= registered
        catalog = await session.call_tool("list_discovery_tracks", {})
        assert len(json.loads(catalog.content[0].text)["tracks"]) == 2
        report = await session.call_tool("get_discovery_rehearsal_report", {})
        assert len(json.loads(report.content[0].text)["campaigns"]) == 4
        free = await session.call_tool("reset_episode", {"preset_id": "quantum_walk_3step"})
        args = {"session_id": json.loads(free.content[0].text)["session_id"]}
        audit = await session.call_tool("audit_bench_discovery_readiness", args)
        assert json.loads(audit.content[0].text)["inventory"]["passed"]
        await session.call_tool("reset_episode", {"task_id": "l5_bian_sic_povm"})
        for name, inputs in (
            ("get_discovery_rehearsal_report", {}),
            ("audit_bench_discovery_readiness", args),
        ):
            denied = await session.call_tool(name, inputs)
            assert denied.model_dump(by_alias=True)["isError"]
            assert "active blind episode" in denied.content[0].text


def test_release_wheel_over_loopback(tmp_path):
    build = tmp_path / "dist"
    subprocess.run(["uv", "build", "--wheel", "--out-dir", str(build)], cwd=ROOT, check=True)
    package = tmp_path / "wheel"
    cwd = tmp_path / "empty"
    cwd.mkdir()
    with ZipFile(build / "liangguang_twin-2.0.0-py3-none-any.whl") as archive:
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
            js = re.search(r'src="(/assets/[^"]+\.js)"', root.text)[1]
            for path in (
                js,
                "/api/health",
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
                if path == "/api/health":
                    assert response.json()["version"] == "2.0.0"
                if path == "/api/discovery/rehearsal":
                    assert response.json() == json.loads((FROZEN / f"{STEM}.json").read_bytes())
    finally:
        proc.terminate()
        proc.wait(timeout=10)
    assert not list(cwd.iterdir())
