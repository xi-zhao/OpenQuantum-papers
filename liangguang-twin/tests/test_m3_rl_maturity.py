"""M3 contracts exercised at the public Gym, REST, HTTP and exporter boundaries."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Thread

import numpy as np
import pytest
from fastapi.testclient import TestClient
from gymnasium.utils.env_checker import check_env
from typer.testing import CliRunner

from liangguang.agents.baselines import PhysicsExpertAgent
from liangguang.agents.benchmark import run_benchmark
from liangguang.agents.rl_trainer import DOMAINS, INIT_SEEDS, verify_families
from liangguang.api.server import create_app
from liangguang.cli import app
from liangguang.env.environment import LiangGuangEnv
from liangguang.env.gym_wrapper import GymnasiumOpticalEnv
from liangguang.physics.jones import PAULI_I, PAULI_X, PAULI_Y, PAULI_Z
from liangguang.tasks.custom import (
    ComplexMatrix,
    CustomDesignSpec,
    diagnose_custom_spec_feasibility,
)
from liangguang.trajectories.exporter import export_grpo_jsonl, export_dpo_jsonl
from liangguang.trajectories.store import TrajectoryStore


@pytest.mark.parametrize(
    "obs_mode,action_mode",
    [
        ("json", "multidiscrete"),
        ("compact_json", "multidiscrete"),
        ("numeric_graph", "multidiscrete"),
        ("numeric_graph", "box"),
    ],
)
def test_official_checker(obs_mode, action_mode):
    env = GymnasiumOpticalEnv(obs_mode=obs_mode, action_mode=action_mode)
    check_env(env, skip_render_check=True)
    assert len({env.reset()[1]["seed"] for _ in range(8)}) > 1
    if obs_mode != "numeric_graph":
        for value in (
            "{}",
            "[]",
            "null",
            '{"action_type":"invalid"}',
            '{"action_type":"measure_counts","params":42}',
        ):
            assert not env.action_space.contains(value)
        assert all(
            env.action_space.contains(env.action_space.sample()) for _ in range(20)
        )
        blank = GymnasiumOpticalEnv(preset_id="blank", obs_mode=obs_mode)
        traces, ids = [], []
        for _ in range(2):
            obs, info = blank.reset(seed=22)
            ids.append(info["episode_id"])
            actions = [
                {
                    "action_type": "place_component",
                    "params": {"type": "APD", "x": 0, "y": 0},
                },
                {
                    "action_type": "batch_edit",
                    "params": {
                        "operations": [
                            {"op": "place", "type": "APD", "x": 1, "y": 0},
                            {"op": "place", "type": "APD", "x": 2, "y": 0},
                        ]
                    },
                },
            ]
            trace = [obs]
            for action in actions:
                obs, _, _, _, info = blank.step(action)
                assert info["action_ok"]
                trace.append(obs)
            traces.append(trace)
        assert ids[0] != ids[1] and traces[0] == traces[1]


def test_born_diagnostics_and_rest(tmp_path):
    def spec(rows):
        return CustomDesignSpec(family="target_distribution", distributions=rows)

    bad = spec({"H": [1, 0], "V": [1, 0], "D": [0, 1]})
    for impossible in (
        bad,
        spec({"H": [1, 0], "D": [0, 1]}),
        spec({"H": [1, 0], "V": [0, 1], "D": [1, 0], "A": [0, 1]}),
    ):
        assert diagnose_custom_spec_feasibility(impossible)["status"] == "unreachable"
    for good in (
        {"H": [1, 0]},
        {"D": [0, 1], "A": [1, 0], "H": [0.5, 0.5]},
        {"H": [0, 1], "V": [0, 1], "R": [0, 1]},
    ):
        assert diagnose_custom_spec_feasibility(spec(good))["status"] == "povm_feasible"
    client = TestClient(create_app(tmp_path))
    sampled = client.post(
        "/api/custom-tasks/sample", json={"family": "target_distribution"}
    ).json()
    assert sampled["feasibility"]["status"] == "povm_feasible"
    request = {
        "custom_spec": {**bad.model_dump(), "feasibility": sampled["feasibility"]}
    }
    result = client.post("/api/sessions", json=request)
    assert (
        result.status_code == 200
        and result.json()["feasibility"]["status"] == "unreachable"
    )
    assert (
        client.post(
            "/api/sessions", json={**request, "strict_feasibility": True}
        ).status_code
        == 422
    )


@pytest.mark.parametrize(
    "family", ["target_state", "target_povm", "target_distribution", "target_transfer"]
)
def test_decode_full_public_goal(family):
    axes = [PAULI_I, PAULI_X, PAULI_Y, PAULI_Z]
    effects = [(PAULI_I + sign * p) / 6 for p in axes[1:] for sign in (1, -1)]
    rng = np.random.default_rng(331)
    # Eight effects in antipodal pairs on four distinct Bloch directions.
    vectors = rng.normal(size=(4, 3))
    vectors /= np.linalg.norm(vectors, axis=1)[:, None]
    signed = np.concatenate([vectors, -vectors])
    rows = {
        s: ((1 + sign * signed[:, axis]) / 8).tolist()
        for s, axis, sign in zip(
            "HVDARL", (2, 2, 0, 0, 1, 1), (1, -1, 1, -1, 1, -1), strict=True
        )
    }
    data = {
        "target_state": dict(bloch=[0.125, -0.5, 0.75]),
        "target_povm": dict(effects=[ComplexMatrix.from_array(e) for e in effects]),
        "target_distribution": dict(distributions=rows),
        "target_transfer": dict(
            matrix=ComplexMatrix.from_array(np.array([[0.5, 0.5j], [-0.5j, 0.25]])),
            interferometric=True,
        ),
    }
    spec = CustomDesignSpec(family=family, **data[family])
    env = GymnasiumOpticalEnv(obs_mode="numeric_graph")
    obs, _ = env.reset(options={"custom_spec": spec})
    assert env.observation_space.contains(obs)
    t, mask = obs["custom_goal_tensor"], obs["custom_goal_mask"]
    idx = list(data).index(family)
    np.testing.assert_array_equal(t[:4], np.eye(4)[idx])
    assert mask[14] + 2 * mask[15] == idx
    n = {
        "target_state": 0,
        "target_povm": 6,
        "target_distribution": 8,
        "target_transfer": 2,
    }[family]
    assert int(8 * t[5]) == n
    np.testing.assert_array_equal(mask[6:14], np.arange(8) < n)
    assert t[4] == spec.interferometric
    if spec.bloch:
        np.testing.assert_array_equal(t[6:9], spec.bloch)
    if spec.effects:
        for e, c in zip(effects, t[9:33].reshape(6, 4), strict=True):
            np.testing.assert_array_equal(
                sum(v * p for v, p in zip(c, axes)), e.astype(np.complex64)
            )
    if spec.distributions:
        for i, s in enumerate("HVDARL"):
            assert mask[i]
            np.testing.assert_array_equal(
                t[33:81].reshape(6, 8)[i], np.float32(rows[s])
            )
        obs, _ = env.reset(
            options={
                "custom_spec": CustomDesignSpec(
                    family=family, distributions={"L": rows["L"]}
                )
            }
        )
        assert obs["custom_goal_mask"][:6].tolist() == [0, 0, 0, 0, 0, 1]
    if spec.matrix:
        re, im = t[81:89].reshape(2, 2, 2)
        np.testing.assert_array_equal(re + 1j * im, spec.matrix.array())
    limits = {
        "target_state": ["min_fidelity"],
        "target_povm": ["max_prob_err", "completeness_residual"],
        "target_distribution": ["tvd_max", "max_prob_err"],
        "target_transfer": [
            "transfer_error",
            "max_fringe_error",
            "blocked_fringe",
            "shifted_fringe",
        ],
    }
    public = env._env.task.spec.target_metadata["thresholds"]
    keys = [*limits[family], "min_throughput"]
    np.testing.assert_array_equal(
        t[89 : 89 + len(keys)], np.float32([public[k] for k in keys])
    )


def test_frozen_factorial_and_controls():
    proof = json.loads(
        (
            Path(__file__).resolve().parents[1]
            / "data/benchmarks/rl_learning_proof.json"
        ).read_text()
    )
    json.dumps(proof, allow_nan=False)
    assert tuple(proof["init_seeds"]) == INIT_SEEDS == (101, 202, 303, 404, 505)
    assert [r["init_seed"] for r in proof["initializations"]] == list(INIT_SEEDS)
    assert set(proof["experiments"]["design"]) == set(DOMAINS)
    assert all(
        len(rows) == 32 and all(r["passed"] for r in rows)
        for rows in proof["domain_witnesses"].values()
    )
    assert (
        len(
            {
                tuple(run["training"]["design"]["policy_ppo_sparse"]["theta_before"])
                for run in proof["initializations"]
            }
        )
        == 5
    )
    for task, splits in proof["experiments"].items():
        for domain, arms in splits.items():
            for name, summary in arms.items():
                rows = [
                    r["experiments"][task][domain][name]
                    for r in proof["initializations"]
                ]
                assert all(
                    len(r["episodes"]) == 32 and r["invalid_action_rate"] == 0
                    for r in rows
                )
                for metric, stats in summary["across_initializations"].items():
                    vals = [r[metric] for r in rows]
                    assert stats["mean"] == pytest.approx(np.mean(vals))
                    assert stats["std"] == pytest.approx(np.std(vals, ddof=1))
                    assert stats["ci95"][0] <= stats["mean"] <= stats["ci95"][1]
            if "double" in domain:
                for baseline in ("policy_ppo_sparse", "policy_ppo_shaped"):
                    for metric in ("pass_rate", "mean_fidelity"):
                        contrast = proof["mixed_minus_single"][domain][baseline][metric]
                        assert (
                            min(contrast["deltas"]) > 0
                            and contrast["sign_test_p_one_sided"] < 0.05
                        )
    for task, domain, policy in [
        ("design", DOMAINS[0], "policy_ppo_sparse"),
        ("design", DOMAINS[0], "policy_ppo_shaped"),
        ("tomography", "unseen", "policy_ppo_trained"),
    ]:
        rows = proof["experiments"][task][domain]
        for base in ("policy_untrained", "random_masked"):
            for metric in ("mean_return", "pass_rate", "mean_physics_score"):
                assert rows[policy][metric] > rows[base][metric]
    assert verify_families() == proof["family_witnesses"]
    for r in proof["family_witnesses"].values():
        assert (
            r["positive"]["passed"]
            and r["just_inside"]["passed"]
            and not r["just_outside"]["passed"]
        )
        assert (
            0 < r["just_outside"]["knob_value"] - r["just_inside"]["knob_value"] < 0.001
        )


def test_http_rollouts_and_group_update(tmp_path, monkeypatch):
    task, seed = "l1_qw_coin_calibration", 42
    expert_env, expert = LiangGuangEnv(), PhysicsExpertAgent()
    obs = expert_env.reset(task_id=task, seed=seed)
    expert.reset(obs)
    actions = []
    while not obs.done:
        action = expert.act(obs)
        actions.append(action.model_dump_json())
        obs = expert_env.step(action)[0]

    release = Event()

    class Provider(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            model = body["model"]
            if model == "slow":
                release.wait(4)
                return
            index = sum(m["role"] == "assistant" for m in body["messages"])
            corrected = any(
                m.get("content") == "Return a valid JSON action object."
                for m in body["messages"]
            )
            content = actions[index] if model == "expert-script" and corrected else "{"
            response = json.dumps(
                {"choices": [{"message": {"content": content}}]}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}/v1"
    store = TrajectoryStore(tmp_path / "store")
    args = dict(base_url=url, api_key="offline", timeout_s=1, max_parse_retries=1)
    try:
        report = run_benchmark(
            [task],
            [seed],
            ["llm", "openai"],
            2,
            store,
            agent_kwargs={
                "llm": dict(**args, model="expert-script"),
                "openai": dict(**args, model="invalid"),
            },
        )
        assert report["total_episodes"] == 2 and not report["errors"], report["errors"]
        assert sorted(map(len, report["agent_diagnostics"].values())) == [1, 2]
        monkeypatch.setenv("OPENAI_API_KEY", "offline")
        path = tmp_path / "timeout.json"
        invocation = CliRunner().invoke(
            app,
            [
                "eval",
                "--agents",
                "llm,heuristic",
                "--tasks",
                task,
                "--seeds",
                "42",
                "--workers",
                "2",
                "--no-save",
                "--llm-model",
                "slow",
                "--llm-base-url",
                url,
                "--llm-timeout-s",
                "0.1",
                "--out",
                str(path),
            ],
        )
        assert invocation.exit_code == 0, invocation.exception
        timeout = json.loads(path.read_text())
        assert not timeout["errors"] and timeout["total_episodes"] == 2
        assert (
            next(iter(timeout["agent_diagnostics"].values()))[0]["error"]
            == "ReadTimeout"
        )
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        thread.join()
    trajectories = sorted(store.list_all(), key=lambda t: t.passed, reverse=True)
    win, lose = trajectories
    assert win.passed and not lose.passed and lose.steps[-1].action.params["llm_error"]
    group = json.loads(export_grpo_jsonl(trajectories)[0])
    assert group["has_group_variance"]
    for homogeneous in ([win], [lose, lose]):
        assert not json.loads(export_grpo_jsonl(homogeneous)[0])["has_group_variance"]

    def reward_callback(rollout):
        env = LiangGuangEnv()
        env.reset(task_id=task, seed=seed)
        for message in rollout["messages"]:
            for call in message.get("tool_calls", []):
                tool = call["function"]
                env.step(
                    dict(action_type=tool["name"], params=json.loads(tool["arguments"]))
                )
        assert env.last_verification.verification_hash == rollout["verification_hash"]
        return env.cumulative_reward

    rewards = np.array([reward_callback(r) for r in group["rollouts"]])
    np.testing.assert_allclose(rewards, [r["reward"] for r in group["rollouts"]])
    advantages = (rewards - rewards.mean()) / rewards.std()
    np.testing.assert_allclose(advantages, [r["advantage"] for r in group["rollouts"]])
    # Two equiprobable completions. At the sampling policy the unclipped GRPO
    # gradient is mean(A_i * grad log pi_i), with grad log pi_i = onehot_i - pi.
    logits = np.zeros(2)
    logits += 0.1 * np.mean(advantages[:, None] * (np.eye(2) - 0.5), axis=0)
    probs = np.exp(logits) / np.exp(logits).sum()
    assert probs @ rewards > rewards.mean()
    many = [
        t.model_copy(update={"seed": i, "episode_id": str(i)})
        for i, t in enumerate(trajectories * 50)
    ]
    pairs = [
        json.loads(x)
        for x in export_dpo_jsonl(many, max_cross_seed_pairs_per_task=3)[0].splitlines()
    ]
    assert len(pairs) == 3 and all(not p["exact_seed_match"] for p in pairs)
    assert export_dpo_jsonl(many, max_cross_seed_pairs_per_task=0)[1]["records"] == 0
