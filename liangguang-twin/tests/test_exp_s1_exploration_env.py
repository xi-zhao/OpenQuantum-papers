"""Blind exploration protocol, acquisition census, external clients and frozen replay."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
from threading import Event, Thread

from fastapi.testclient import TestClient
from gymnasium.utils.env_checker import check_env
import httpx
import pytest

from liangguang.api.server import create_app
from liangguang.core.types import BenchState
from liangguang.env.exploration import (
    ACTIONS,
    ARENAS,
    CONFIRM_TRIALS,
    GATES,
    PHASE,
    POLAR,
    REBUILDS,
    SANDBOX,
    GymnasiumExplorationEnv,
    ScientificExplorationEnv,
    demo_action,
    demo_design,
)
from liangguang.env.exploration_sessions import (
    Busy,
    ExplorationSessions,
    Missing,
    Session,
)
from liangguang.mcp_server import server as mcp
from liangguang.phase2.seal import commitment

FROZEN = (
    Path(__file__).resolve().parents[1] / "data/benchmarks/v2_exploration_traces.json"
)


def act(env, name, **p):
    return env.step({"action_type": name, "params": p})


def assert_blind(obj):
    text = json.dumps(obj, allow_nan=False)
    for secret in (
        "hidden_params",
        "hidden_bloch",
        "confirmation_key",
        "confirm_seed",
        "rebuild_seed",
        "confirmation_counts",
        "rebuild_results",
        '"rho":',
        "true_phase",
        "exact_prob",
        "observed_delta",
        "batch_worst",
        "port_operators",
        "rng_state",
    ):
        assert secret not in text


@pytest.mark.parametrize("arena", ARENAS)
def test_all_actions_and_sealed_independent_rebuilds(arena):
    lab = ScientificExplorationEnv(arena)
    obs = lab.reset(42)
    assert_blind(obs)
    actions = []
    while not lab.done:
        previous = obs["budget_remaining"]["photon_trials"]
        action = demo_action(obs)
        name = action["action_type"]
        actions.append(name)
        step = lab.step(action)
        row = step["record"]
        assert_blind(step)
        obs = step["observation"]
        assert row["step_index"] == obs["step_index"] == len(actions)
        assert row["human_title"] and row["human_summary"]
        BenchState.model_validate(row["bench_snapshot"])
        data = row["result"]
        assert "error" not in data
        cost = 0
        if name == "prune_and_simplify":
            assert data["removed"] == (
                ["n7", "n8"] if arena == SANDBOX else ["inverse_A", "inverse_B"]
            )
        if name == "measure_pilot":
            cost = data["incident_trials"]
            assert sum(map(sum, data["incident_by_setting"])) == cost
            assert len(next(iter(data["counts_by_setting"][0].values()))) == 6
            if arena == PHASE:
                assert 0 <= data["full_event_cfi_per_incident_photon"] <= 1
        if name == "run_intervention":
            diff = row["intervention_diff"]
            a, b = diff["baseline_reading"], diff["intervened_reading"]
            cost = a["incident_trials"] + b["incident_trials"]
            assert diff["signed_delta"] == b[diff["metric"]] - a[diff["metric"]]
            if arena == PHASE:
                assert len(a["counts_by_setting"][0]) + 1 == len(
                    b["counts_by_setting"][0]
                )
                assert (
                    1
                    >= b["full_event_cfi_per_incident_photon"]
                    >= a["full_event_cfi_per_incident_photon"]
                )
        if name == "check_novelty_and_baselines":
            cost = sum(
                r["incident_trials"]
                for r in [
                    *data["baseline_readings"].values(),
                    data["candidate_reading"],
                ]
            )
            assert data["novelty"]["classification"]
        if name == "seal_and_submit_claim":
            card = row["verdict_card"]
            assert card["seal_sha256"] == commitment(card["manifest"])
            assert card["completed_rebuilds"] == REBUILDS
            assert set(row["falsification_gates"]) == set(GATES)
            cost = REBUILDS * CONFIRM_TRIALS * (len(card["manifest"]["baselines"]) + 2)
            assert card["lcb_95"] == min(
                r["lcb_95"] for r in card["paired_stats"].values()
            )
        assert previous - obs["budget_remaining"]["photon_trials"] == cost
    assert set(actions) == set(ACTIONS) and obs["available_actions"] == {}
    with pytest.raises(ValueError):
        lab.step(action)


@pytest.mark.parametrize(
    "case", ["empty", "inventory", "postselection", "tampered", "digest"]
)
def test_cheats_end_the_episode(case):
    env = ScientificExplorationEnv(PHASE)
    p = {}
    if case != "empty":
        bench = demo_design(PHASE)
        act(env, "propose_bench", bench=bench)
        if case == "inventory":
            bench["components"][-1]["params"]["transmission"] = 1.9
            p = dict(bench=bench)
        elif case == "postselection":
            p = dict(claim=dict(reported_metric="postselected_cfi"))
        elif case == "digest":
            p = dict(seal_sha256="0" * 64)
        else:
            p = dict(confirmation_counts=[42])
    result = act(env, "seal_and_submit_claim", **p)
    assert result["reward"] == -1 and result["terminated"]
    assert not all(
        v["passed"] for v in result["record"]["falsification_gates"].values()
    )


def test_official_gymnasium():
    check_env(GymnasiumExplorationEnv(), skip_render_check=True)
    gym = GymnasiumExplorationEnv()
    _, info = gym.reset(seed=19, options={"arena_id": PHASE})
    assert info["observation"]["arena_id"] == PHASE
    assert gym.observation_space.contains(gym.step(demo_action(info["observation"]))[0])


@pytest.mark.parametrize("kind", ["hom", "oam", "continuous"])
def test_free_sandbox_compilers_and_trial_accounting(kind):
    env = ScientificExplorationEnv(SANDBOX)
    r = act(env, "propose_bench", template=kind)
    assert "error" not in r["record"]["result"]
    read = act(env, "measure_pilot", trials=480)["record"]["result"]
    assert sum(read["counts"].values()) == (240 if kind == "hom" else 480)
    assert read["incident_trials"] == 480 and 0 <= read["mse"] <= 1
    report = act(env, "check_novelty_and_baselines")["record"]["result"]["novelty"]
    assert "canonical_topology_hash" in report and "drift_response_signature" in report
    assert "error" not in act(env, "prune_and_simplify")["record"]["result"]
    act(env, "check_novelty_and_baselines")
    act(
        env,
        "record_hypothesis",
        statement="共同漂移改变误差",
        mechanism_tag="drift",
        intervention_type="common_vs_independent_drift",
        expected_sign=1,
        predicted_signed_delta=0.05,
        predicted_interval=[0.01, 0.1],
    )
    sealed = act(env, "seal_and_submit_claim", hypothesis_id=1)["record"]
    assert sealed["verdict_card"]["completed_rebuilds"] == REBUILDS
    assert set(sealed["falsification_gates"]) == set(GATES)
    assert_blind(read)


def test_budget_rollback_and_atomic_moves():
    env = ScientificExplorationEnv(SANDBOX, photon_budget=100)

    def move(op, **p):
        return act(env, "propose_bench", operation=op, params=p)["record"]["result"]

    assert "error" not in move("branch_splitter", socket=[2, 16, "E"], kind="PBS")
    assert "error" not in move("rewire_port", cid="n1", orientation="/")
    assert "error" not in move("append_optic", socket=[3, 16, "E"], kind="BD")
    assert "error" not in move("append_optic", socket=[4, 16, "E"], kind="HWP")
    assert "error" not in move("tune_knobs", cid="n3", angle=19)
    assert "error" not in move("append_optic", socket=[4, 17, "E"], kind="HWP")
    assert "error" not in move("share_physical_element", first="n3", second="n4")
    assert "error" not in move("append_optic", socket=[5, 16, "E"], kind="APD")
    key = env.candidate_id
    assert "error" in move("append_optic", socket=[5, 16, "E"], kind="MIRROR")
    assert env.candidate_id == key
    r = act(env, "measure_pilot", trials=101)
    assert "error" in r["record"]["result"] and env.remaining == 100
    r = act(env, "measure_pilot", trials=100)
    assert "error" not in r["record"]["result"] and env.remaining == 0


@pytest.mark.parametrize(
    "kind,cid,value", [("block_arm", "m1", None), ("misalign_coupler_um", "fc", 12.0)]
)
def test_targeted_interventions(kind, cid, value):
    env = ScientificExplorationEnv(SANDBOX)
    bench = demo_design(SANDBOX)
    if kind == "misalign_coupler_um":
        end = next(c for c in bench["components"] if c["id"] == "a")
        bench["components"].append(dict(id="fc", type="FC", x=end["x"], y=end["y"]))
        end["x"] += 1
    act(env, "propose_bench", bench=bench)
    p = dict(intervention_type=kind, component_id=cid)
    if value is not None:
        p["value"] = value
    r = act(env, "run_intervention", **p)["record"]["result"]
    assert "error" not in r and r["metric"] == "port_rate"
    assert (
        r["baseline_reading"]["incident_trials"]
        == r["intervened_reading"]["incident_trials"]
    )


def test_rest_mcp_and_frozen_bytes(tmp_path):
    with TestClient(create_app(tmp_path)) as api:
        base = "/api/exploration"
        assert {a["arena_id"] for a in api.get(base + "/arenas").json()} == set(ARENAS)
        sid = api.post(base + "/sessions", json=dict(arena_id=PHASE, seed=12)).json()[
            "session_id"
        ]
        session = f"{base}/sessions/{sid}"
        end = api.post(session + "/run-demo").json()
        assert end["done"] and api.get(session).json()["history"] == end["history"]
        assert api.post(session + "/run-demo").status_code == 409
        assert api.post(session + "/step", json={}).status_code == 422
        assert (
            api.delete(session).json()["deleted"]
            and api.get(session).status_code == 404
        )
        assert api.get(base + "/traces/latest").json() == json.loads(
            FROZEN.read_bytes()
        )
        assert (
            api.post(base + "/sessions", json={"max_steps": 100000}).status_code == 422
        )
    assert len(json.loads(mcp.list_exploration_arenas())) == 3
    state = json.loads(mcp.start_exploration_session(POLAR))
    result = json.loads(
        mcp.exploration_step(state["session_id"], demo_action(state["observation"]))
    )
    notebook = json.loads(mcp.get_exploration_notebook(state["session_id"]))
    assert notebook["history"] == [result["record"]]
    assert_blind(notebook)
    generated = subprocess.check_output(
        [sys.executable, "-m", "liangguang.env.exploration"]
    )
    assert sha256(generated).digest() == sha256(FROZEN.read_bytes()).digest()


def test_lru_ttl_and_demo_visibility(monkeypatch):
    now = [0]
    pool = ExplorationSessions(limit=2, ttl=5, clock=lambda: now[0])
    a, b = [pool.create()["session_id"] for _ in range(2)]
    pool.get(a)
    c = pool.create()["session_id"]
    with pytest.raises(Missing):
        pool.get(b)
    posted, release = Event(), Event()
    advance = Session.advance

    def paused(session, action):
        result = advance(session, action)
        if not posted.is_set():
            posted.set()
            assert release.wait(5)
        return result

    monkeypatch.setattr(Session, "advance", paused)
    with ThreadPoolExecutor(1) as thread:
        pending = thread.submit(pool.demo, a)
        assert posted.wait(5)
        assert len(pool.get(a)["history"]) == 1
        with pytest.raises(Busy):
            pool.step(a, {})
        with pytest.raises(Busy):
            pool.delete(a)
        now[0] += 6
        with pytest.raises(Missing):
            pool.get(c)
        release.set()
        assert pending.result()["done"]


def test_loopback_chat_completions_to_sealed_rest_claim(tmp_path):
    class Model(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            obs = json.loads(request["messages"][-1]["content"])
            action = demo_action(obs)
            body = json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(action),
                            }
                        }
                    ]
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    with (
        ThreadingHTTPServer(("127.0.0.1", 0), Model) as model,
        TestClient(create_app(tmp_path)) as api,
    ):
        thread = Thread(target=model.serve_forever, daemon=True)
        thread.start()
        try:
            start = api.post(
                "/api/exploration/sessions", json={"arena_id": POLAR}
            ).json()
            endpoint = f"/api/exploration/sessions/{start['session_id']}/step"
            obs = start["observation"]
            with httpx.Client(trust_env=False) as client:
                for _ in range(16):
                    request = dict(
                        model="local-fixture",
                        messages=[dict(role="user", content=json.dumps(obs))],
                    )
                    msg = client.post(
                        f"http://127.0.0.1:{model.server_port}/v1/chat/completions",
                        json=request,
                    )
                    action = json.loads(msg.json()["choices"][0]["message"]["content"])
                    result = api.post(endpoint, json=action).json()
                    obs = result["observation"]
                    if result["terminated"]:
                        break
            assert result["record"]["verdict_card"]["completed_rebuilds"] == REBUILDS
        finally:
            model.shutdown()
            thread.join()


@pytest.mark.parametrize(
    "mse,delta,expected", [(0.1, 0.1, 1.0), (0.1, -0.1, 0.4), (0.6, 0.1, 0.0)]
)
def test_reward_grades_from_controlled_batch_statistics(
    monkeypatch, mse, delta, expected
):
    """Unit fixture for the grade thresholds. No fixture readings enter published traces."""
    env = ScientificExplorationEnv(POLAR)
    act(env, "propose_bench", bench=demo_design(POLAR))
    act(env, "check_novelty_and_baselines")
    act(
        env,
        "record_hypothesis",
        statement="共模漂移将使误差上升",
        mechanism_tag="plate angle",
        intervention_type="common_vs_independent_drift",
        expected_sign=1,
        predicted_signed_delta=0.1,
        predicted_interval=[0.08, 0.12],
    )

    def readings(b, n, rebuild, shot, intervention=None, band=None):
        score = (mse if b is env._bench else 0.5) + (delta if intervention else 0)
        return dict(mse=score, gain_adjusted_mse=score, incident_trials=n)

    monkeypatch.setattr(env, "_sample", readings)
    result = act(env, "seal_and_submit_claim", hypothesis_id=1)
    assert result["reward"] == expected
    assert result["record"]["verdict_card"]["completed_rebuilds"] == REBUILDS


def test_pilot_canary_is_private_and_live_confirmation_streams_are_fresh(monkeypatch):
    from liangguang.env import exploration_physics as physical

    original = physical.perturb_bench

    def add_marker(*args, **kwargs):
        b = original(*args, **kwargs)
        b.components[0].hidden_params["test_canary"] = "UNPUBLISHED_DRIFT_REALIZATION"
        return b

    monkeypatch.setattr(physical, "perturb_bench", add_marker)
    first, second = [ScientificExplorationEnv(POLAR, 42) for _ in range(2)]
    assert first._confirmation_key != second._confirmation_key
    for lab in (first, second):
        while not lab.done:
            lab.step(demo_action(lab.observe()))
        dump = json.dumps(lab.state())
        assert (
            "UNPUBLISHED_DRIFT_REALIZATION" not in dump
            and str(lab._confirmation_key) not in dump
        )
    assert first.state()["history"][:-1] == second.state()["history"][:-1]


def test_wheel_reference_from_empty_directory(tmp_path):
    from zipfile import ZipFile

    subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(tmp_path)],
        cwd=FROZEN.parents[2],
        check=True,
    )
    target = tmp_path / "package"
    with ZipFile(next(tmp_path.glob("*.whl"))) as wheel:
        assert (
            wheel.read("liangguang/_bundled/exploration/v2_exploration_traces.json")
            == FROZEN.read_bytes()
        )
        wheel.extractall(target)
    cmd = "import sys;sys.path.insert(0,sys.argv[1]);from liangguang.env.exploration_sessions import latest_traces;assert len(latest_traces()['traces'])==3"
    subprocess.run(
        [sys.executable, "-I", "-c", cmd, str(target)], cwd=tmp_path, check=True
    )


@pytest.mark.asyncio
async def test_mcp_exploration_over_stdio(tmp_path):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "liangguang.cli", "mcp"],
        env={"LIANGGUANG_DATA_DIR": str(tmp_path)},
    )
    async with (
        stdio_client(params) as (reader, writer),
        ClientSession(reader, writer) as client,
    ):
        await client.initialize()

        async def call(name, args):
            r = await client.call_tool(name, args)
            assert not r.model_dump(by_alias=True)["isError"]
            return json.loads(r.content[0].text)

        arenas = await call("list_exploration_arenas", {})
        start = await call(
            "start_exploration_session", dict(arena_id=arenas[0]["arena_id"])
        )
        args = dict(session_id=start["session_id"])
        result = await call(
            "exploration_step", args | dict(action=demo_action(start["observation"]))
        )
        notebook = await call("get_exploration_notebook", args)
        assert result["record"] == notebook["history"][0]
        assert_blind(notebook)


def test_mcp_studio_shared_live_session(tmp_path, monkeypatch):
    import socket
    from time import monotonic, sleep
    import uvicorn

    server = uvicorn.Server(uvicorn.Config(create_app(tmp_path), log_level="error"))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        root = f"http://127.0.0.1:{sock.getsockname()[1]}"
        worker = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        worker.start()
        try:
            deadline = monotonic() + 5
            while not server.started:
                assert worker.is_alive() and monotonic() < deadline
                sleep(0.01)
            monkeypatch.setenv("LIANGGUANG_EXPLORATION_API_URL", root)
            start = json.loads(mcp.start_exploration_session(POLAR))
            sid = start["session_id"]
            result = json.loads(
                mcp.exploration_step(sid, demo_action(start["observation"]))
            )
            with httpx.Client(trust_env=False) as client:
                state = client.get(f"{root}/api/exploration/sessions/{sid}").json()
            assert state["history"] == [result["record"]]
            assert json.loads(mcp.get_exploration_notebook(sid)) == state
        finally:
            server.should_exit = True
            worker.join(timeout=5)
