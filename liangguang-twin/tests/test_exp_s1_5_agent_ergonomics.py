"""Exercise the public Agent interfaces, including optical construction from a bare source."""

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from gymnasium.utils.env_checker import check_env

from liangguang.api.server import create_app
from liangguang.env.exploration import (
    GymnasiumExplorationEnv,
    ScientificExplorationEnv,
    list_arenas,
)
from liangguang.mcp_server import server as mcp

ARENAS = [a["arena_id"] for a in list_arenas()]


def size(obj):
    return len(json.dumps(obj, ensure_ascii=False, allow_nan=False).encode())


@pytest.mark.parametrize("arena", ARENAS)
def test_reset_payload(arena):
    env = ScientificExplorationEnv(arena)
    compact = env.observe(compact=True)
    full = env.observe()
    for view in (compact, full):
        bench = view["current_bench_summary"]
        assert {
            "open_sockets",
            "inventory_remaining",
            "intervenable_components",
            "tunable_components",
            "valid_templates",
        } <= bench.keys()
        assert bench["open_sockets"][0]["port"] == "signal"
        assert bench["inventory_remaining"]["PPKTP"]["used"] == 1
    assert size(compact) < min(3000, size(full) / 2)


def atomic(obs, operation, **p):
    assert set(p) == set(obs["atomic_operations"][operation])
    return dict(action_type="propose_bench", params=dict(operation=operation, params=p))


def recovery(env, action, code):
    initial = env.observe(True)["budget_remaining"]["photon_trials"]
    r = env.step(action)
    assert r["ok"] is False and r["error_code"] == code
    assert (
        len(r["error"].split()) > 1 and r["recovery_hint"] and r["inventory_remaining"]
    )
    assert r["compact_observation"]["budget_remaining"]["photon_trials"] == initial
    assert r["record"]["result"]["valid_example"] == r["valid_example"]
    assert env.step(r["valid_example"])["ok"]


@pytest.mark.parametrize(
    "action,code",
    [
        (dict(action_type="unknown"), "UNKNOWN_ACTION"),
        (dict(action_type="measure_pilot"), "NO_DETECTOR"),
        (
            dict(
                action_type="propose_bench",
                params=dict(operation="append_optic", params=dict(kind="HWP")),
            ),
            "MISSING_PARAM",
        ),
        (
            dict(action_type="propose_bench", params=dict(template="unknown")),
            "INVALID_PARAM",
        ),
    ],
)
def test_recover_without_spending_photons(action, code):
    recovery(ScientificExplorationEnv(), action, code)


def test_inventory_exhaustion_and_budget_recovery():
    env = ScientificExplorationEnv(photon_budget=24)
    obs = env.observe(True)
    n = obs["current_bench_summary"]["inventory_remaining"]["QWP"]["remaining"]
    for _ in range(n):
        socket = obs["current_bench_summary"]["open_sockets"][0]["socket"]
        r = env.step(atomic(obs, "append_optic", socket=socket, kind="QWP"))
        assert r["ok"]
        obs = r["compact_observation"]
    socket = obs["current_bench_summary"]["open_sockets"][0]["socket"]
    recovery(
        env,
        atomic(obs, "append_optic", socket=socket, kind="QWP"),
        "INVENTORY_EXCEEDED",
    )
    recovery(
        env,
        dict(action_type="measure_pilot", params=dict(trials=200)),
        "BUDGET_EXCEEDED",
    )


@pytest.mark.parametrize("arena", ARENAS)
def test_public_observation_only_explorer(arena):
    lab = ScientificExplorationEnv(arena)
    obs = lab.observe(compact=True)
    completed = set()

    def advance(name, params):
        nonlocal obs
        result = lab.step(dict(action_type=name, params=params))
        assert result["ok"], result
        completed.add(name)
        obs = result["compact_observation"]
        assert len(obs["lab_notebook"]) <= 5
        return result

    def move(op, **args):
        action = atomic(obs, op, **args)
        advance(action["action_type"], action["params"])

    # Connect only to sockets actually returned by the instrument.
    incomplete = dict(
        action_type="propose_bench",
        params=dict(operation="append_optic", params=dict(kind="HWP")),
    )
    rejected = lab.step(incomplete)
    assert rejected["error_code"] == "MISSING_PARAM"
    fix = rejected["valid_example"]
    assert (
        fix["params"]["params"]["socket"]
        == obs["current_bench_summary"]["open_sockets"][0]["socket"]
    )
    advance(fix["action_type"], fix["params"])
    for optic in ("PBS", "APD", "APD"):
        bench = obs["current_bench_summary"]
        socket = bench["open_sockets"][0]["socket"]
        move(
            "branch_splitter" if optic == "PBS" else "append_optic",
            socket=socket,
            kind=optic,
        )
    k = next(
        k
        for k in obs["current_bench_summary"]["tunable_components"]
        if k["type"] == "HWP" and k["param"] == "angle_deg"
    )
    move("tune_knobs", cid=k["component_id"], param=k["param"], value=22.5)

    for stage in (
        "measure_pilot",
        "run_intervention",
        "prune_and_simplify",
        "check_novelty_and_baselines",
        "run_intervention",
        "record_hypothesis",
        "seal_and_submit_claim",
    ):
        p = obs["available_actions"][stage]
        if stage == "run_intervention":
            targets = obs["current_bench_summary"]["intervenable_components"]
            p.update(
                intervention_type="block_arm", component_id=targets["block_arm"][-1]
            )
        result = advance(stage, p)
        if stage == "check_novelty_and_baselines":
            audit = result["record"]["result"]["novelty"]
            assert {
                "canonical_topology_hash",
                "ideal_operator_class",
                "drift_response_signature",
            } <= audit.keys()
    assert len(completed) == 7 and result["terminated"]
    assert result["record"]["verdict_card"]["completed_rebuilds"] == 6


def test_gym_science_features():
    env = GymnasiumExplorationEnv()
    check_env(env)
    obs, _ = env.reset(seed=11)
    f = dict(zip(env.state_features, range(24)))
    for name, feature in (
        ("append_HWP", "components"),
        ("append_APD", "has_detector"),
        ("measure_pilot", "measured"),
        ("block_arm", "intervened"),
        ("record_hypothesis", "hypothesized"),
    ):
        i = env.action_names.index(name)
        assert obs["action_mask"][i] and env.observation_space.contains(obs)
        before = obs["state_vec"][f[feature]]
        obs, _, _, _, info = env.step(i)
        assert info["ok"] and obs["state_vec"][f[feature]] > before
        assert np.array_equal(obs["action_mask"], info["action_mask"])
        assert (
            info["observation"]["step_index"]
            == info["compact_observation"]["step_index"]
        )
    assert obs["state_vec"][f["delta_sign"]] == -1


@pytest.mark.parametrize("arena", ARENAS)
def test_masked_policy(arena, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("RL called a demo fixture")

    monkeypatch.setattr("liangguang.env.exploration.demo_action", forbidden)
    env = GymnasiumExplorationEnv(arena, max_steps=30)
    obs, _ = env.reset(seed=42)
    env.action_space.seed(42)
    assert not obs["action_mask"][env.action_names.index("seal_and_submit_claim")]
    assert not obs["action_mask"][env.action_names.index("measure_pilot")]
    for _ in range(30):
        a = env.action_space.sample(mask=obs["action_mask"])
        obs, _, terminated, truncated, info = env.step(a)
        assert info["ok"] and env.observation_space.contains(obs)
        if terminated or truncated:
            assert not obs["action_mask"].any()
            obs, _ = env.reset(seed=42)


def test_mcp_and_rest_views(tmp_path):
    state = json.loads(mcp.start_exploration_session(ARENAS[0]))
    sid = state["session_id"]
    p = state["observation"]["available_actions"]["propose_bench"]
    r = json.loads(mcp.exploration_step(sid, action_type="propose_bench", params=p))
    assert r["ok"]
    r = json.loads(mcp.exploration_step(sid, action=dict(action_type="measure_pilot")))
    assert r["ok"]
    assert (
        size(json.loads(mcp.get_exploration_notebook(sid)))
        < size(json.loads(mcp.get_exploration_notebook(sid, False))) / 2
    )
    with TestClient(create_app(tmp_path)) as client:
        path = "/api/exploration/sessions"
        start = client.post(path + "?compact=true", json={}).json()
        url = path + "/" + start["session_id"]
        assert "inventory_summary" not in start["observation"]
        full = client.get(url + "?compact=false").json()["observation"]
        assert "inventory_summary" in full
        response = client.post(
            url + "/step?compact=true", json=dict(action_type="propose_bench", params=p)
        ).json()
        assert response["ok"] and "inventory_summary" not in response["observation"]
