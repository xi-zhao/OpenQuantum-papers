"""Exercise the policy-facing entry points, including the actual training records."""

import itertools
import json

import httpx
import numpy as np
import pytest

from liangguang.agents.baselines import OpenAICompatibleLLMAgent, PhysicsExpertAgent
from liangguang.core.types import ActionType, ComponentType, EpisodeTrajectory
from liangguang.env.environment import LiangGuangEnv
from liangguang.env.gym_wrapper import GymnasiumOpticalEnv, JSONTextSpace
from liangguang.physics.jones import hwp_matrix, qwp_matrix, reconstruct_qst_mle
from liangguang.tasks.curriculum import TASK_REGISTRY
from liangguang.tasks.frontier import CONTRACTS
from liangguang.trajectories.exporter import export_dpo_jsonl, export_grpo_jsonl, export_sft_jsonl


@pytest.mark.parametrize("task", CONTRACTS)
def test_empty_frontier_zero(task):
    env = LiangGuangEnv()
    assert not env.reset(task_id=task).bench.components
    _, reward, done, _, info = env.step({"action_type": "submit_solution"})
    assert done and not info["verification"]["passed"]
    assert reward == info["verification"]["total_reward"] == 0


@pytest.mark.parametrize("task", TASK_REGISTRY)
def test_empty_lower_tier_zero(task):
    env = LiangGuangEnv()
    env.reset(task_id=task)
    env.bench.components.clear()
    assert env.step({"action_type": "submit_solution"})[1] == 0


def test_training_records_use_net_return():
    trajectories = []
    for penalized in (False, True):
        gym = GymnasiumOpticalEnv(include_manufacturability_penalty=penalized)
        gym.reset(seed=42)
        rewards = []
        if penalized:
            rewards.append(
                gym.step(dict(action_type="remove_component", params={"component_id": "absent"}))[1]
            )
            assert rewards == [-0.02]
        expert = PhysicsExpertAgent()
        obs = gym._env.observe()
        expert.reset(obs)
        while not obs.done:
            _, r, _, _, info = gym.step(expert.act(obs))
            rewards.append(r)
            obs = gym._env.observe()
        t = gym.get_trajectory()
        assert t.passed
        assert sum(rewards) == t.final_reward == t.steps[-1].cumulative_reward
        assert [s.reward for s in t.steps] == rewards
        assert t.terminal_reward == info["verification"]["total_reward"]
        if penalized:
            assert info["manufacturability_penalty"] > 0
            assert t.final_reward == pytest.approx(
                t.terminal_reward - 0.02 - info["manufacturability_penalty"]
            )
            before = t.final_reward
            assert gym.step(dict(action_type="submit_solution"))[1] == 0
            assert gym.get_trajectory().final_reward == before
        trajectories.append(t)
    win, lose = trajectories
    grpo = json.loads(export_grpo_jsonl(trajectories)[0])
    assert [r["advantage"] for r in grpo["rollouts"]] == [1, -1]
    assert [r["reward"] for r in grpo["rollouts"]] == [win.final_reward, lose.final_reward]
    assert grpo["rollouts"][1]["terminal_reward"] == lose.terminal_reward
    dpo = json.loads(export_dpo_jsonl(trajectories, min_margin=0.01)[0])
    assert dpo["reward_margin"] == round(win.final_reward - lose.final_reward, 4)
    assert dpo["rejected_terminal_reward"] == lose.terminal_reward
    sft = json.loads(export_sft_jsonl(trajectories, min_reward=(win.final_reward + lose.final_reward) / 2)[0])
    assert sft["episode_id"] == win.episode_id
    assert sft["terminal_reward"] == win.terminal_reward
    for prompt in (sft["messages"], grpo["prompt"], dpo["prompt"]):
        assert json.loads(prompt[1]["content"]) == {
            "task_prompt": win.task_prompt,
            "target_metadata": win.target_metadata,
        }
    for msg, reward in zip(dpo["rejected"][1::2], (s.reward for s in lose.steps), strict=True):
        summary = json.loads(msg["content"])
        assert summary["step_reward"] == reward
        assert {"integration_used_s", "coincidences", "last_scan", "last_chsh"} <= summary.keys()
    legacy = lose.model_dump(exclude={"terminal_reward"})
    legacy["final_reward"] = lose.terminal_reward
    assert EpisodeTrajectory.model_validate(legacy).final_reward == lose.final_reward


@pytest.mark.parametrize("mode", ["json", "compact_json"])
def test_unicode_json_space(mode):
    env = GymnasiumOpticalEnv(obs_mode=mode)
    obs, _ = env.reset()
    action = json.dumps(dict(action_type="measure_counts", thought="测量光子"), ensure_ascii=False)
    assert env.observation_space.contains(obs) and env.action_space.contains(action)
    assert env.observation_space.contains(env.step(action)[0])
    space = JSONTextSpace(4, seed=42)
    assert space == JSONTextSpace(4) and space != JSONTextSpace(3)
    samples = [space.sample(), '"光"', "null"]
    assert all(space.contains(s) for s in samples)
    assert space.from_jsonable(space.to_jsonable(samples)) == samples
    assert not any(space.contains(x) for x in ("NaN", "{", "12345", {}, None))


def test_public_goal_encoding():
    goals = []
    for task in CONTRACTS:
        env = GymnasiumOpticalEnv(task_id=task, obs_mode="numeric_graph")
        obs = env.reset(seed=42)[0]
        assert env.observation_space.contains(obs)
        goals.append(obs["goal_features"])
        assert np.array_equal(goals[-1], env.reset(seed=42)[0]["goal_features"])
    assert all(not np.array_equal(a, b) for a, b in itertools.combinations(goals, 2))
    public = env._env.observe()
    public.target_metadata["target_stokes"] = [0, 1, 0]
    assert not np.array_equal(goals[-1], env._numeric(public)["goal_features"])


def numeric_step(env, verb, kind=0, idx=0, x=0, y=0, setting=0):
    digits = np.array([verb, kind, idx, x, y, setting])
    if env.action_mode == "box":
        bins = np.array([13, 13, 64, 64, 64, 181])
        digits = (2 * (digits + 0.5) / bins - 1).astype(np.float32)
    assert env.action_space.contains(digits)
    obs, reward, done, truncated, info = env.step(digits)
    assert info["action_ok"], info
    assert env.observation_space.contains(obs)
    return obs, reward, done, truncated, info


@pytest.mark.parametrize("mode", ["multidiscrete", "box"])
def test_numeric_only_tomography_passes(mode):
    env = GymnasiumOpticalEnv(task_id="l3_single_qubit_qst", obs_mode="numeric_graph", action_mode=mode)
    obs = env.reset(seed=42)[0]
    assert obs["action_mask"][[1, 2, 3, 4, 10]].tolist() == [0, 0, 1, 1, 1]
    hwp = int(np.flatnonzero(obs["node_features"][:, list(ComponentType).index(ComponentType.HWP)])[0])
    qwp = int(np.flatnonzero(obs["node_features"][:, list(ComponentType).index(ComponentType.QWP)])[0])
    assert obs["node_action_mask"][:, hwp].tolist() == [0, 0, 1, 1, 1, 1]
    measurements = []
    for q, h in [(0, 0), (45, 22), (0, 22)]:
        numeric_step(env, 3, idx=qwp, setting=q)
        numeric_step(env, 3, idx=hwp, setting=h)
        obs = numeric_step(env, 5, setting=75)[0]
        d = obs["detector_readouts"][:2]
        assert not d[:, [1, 5, 6, 7]].any()
        counts = np.rint(np.expm1(16 * d[:, 2]) - 150 * 76 / 181).clip(0)
        u = hwp_matrix(h) @ qwp_matrix(q)
        measurements.append((u.conj().T @ np.diag([1, 0]) @ u, *map(int, counts)))
    rho = reconstruct_qst_mle(measurements)
    rx, ry, rz = 2 * rho[0, 1].real, -2 * rho[0, 1].imag, (2 * rho[0, 0].real - 1)
    x, y, setting = np.rint((np.array([rx, ry, rz]) + 1) * [31.5, 31.5, 90]).astype(int)
    obs, _, done, _, info = numeric_step(env, 10, x=x, y=y, setting=setting)
    assert done and not obs["action_mask"].any() and info["verification"]["passed"]


def test_other_numeric_protocols():
    env = GymnasiumOpticalEnv(task_id="l3_two_qubit_bell_certification", obs_mode="numeric_graph")
    obs = env.reset()[0]
    assert obs["action_mask"][[7, 9, 12]].all()
    obs = numeric_step(env, 7, setting=12)[0]
    assert obs["coincidence_readouts"][:, 2].any() and not obs["coincidence_readouts"][:, 1].any()
    obs = numeric_step(env, 9, setting=40)[0]
    assert obs["measurement_summary"][2] and obs["measurement_summary"][3] > 0
    assert numeric_step(env, 12, x=63, setting=180)[2]
    assert env._env.submitted_payload == {"s_estimate": 3.5, "is_entangled": True}
    env.reset(options={"task_id": "l3_adaptive_phase_estimation"})
    assert numeric_step(env, 11, setting=180)[2]
    assert 0 < env._env.submitted_payload["phase_deg"] < 360


def test_shaping_conserves_return_and_uses_public_geometry():
    env = GymnasiumOpticalEnv(task_id=next(iter(CONTRACTS)), obs_mode="numeric_graph", reward_shaping=True)
    env.reset()
    assert numeric_step(env, 6)[1] == 0
    env.reset()
    source = list(ComponentType).index(ComponentType.PPKTP)
    apd = list(ComponentType).index(ComponentType.APD)
    assert numeric_step(env, 0, source, x=0, y=4)[1] == 0
    obs, r, *_ = numeric_step(env, 0, apd, x=3, y=4)
    assert r == 0.25 and obs["edge_ports"][0, 1, 0] == 1
    _, terminal, _, _, info = numeric_step(env, 6)
    assert terminal + r == info["verification"]["total_reward"] == env.get_trajectory().final_reward

    returns = []
    for seed in [42, 101]:
        env.reset(seed=seed, options={"task_id": "l3_single_qubit_qst"})
        _, r, _, _, info = numeric_step(env, 4, idx=5, setting=12)
        returns.append(info["shaping_reward"])
        assert r == 0
    assert returns == [0, 0]


@pytest.mark.parametrize(
    "task",
    [
        "l1_qw_coin_calibration",
        "l2_state_prep_from_scratch",
        "l3_two_qubit_bell_certification",
        "l4_faulty_bench_to_qst",
        *list(CONTRACTS)[:1],
        None,
    ],
)
def test_llm_and_compact_share_public_evidence(task, monkeypatch):
    env = LiangGuangEnv()
    obs = env.reset(task_id=task, preset_id=None if task else "mzi")
    if task == "l3_two_qubit_bell_certification":
        for verb, params in [
            ("measure_chsh", {"integration_time_s": 0.2}),
            ("scan_waveplate", {"component_id": "hwp_a", "num_points": 5, "integration_time_s": 0.05}),
        ]:
            obs, _, _, _, info = env.step(dict(action_type=verb, params=params))
            assert info["action_ok"]
        step = env.get_trajectory().steps[-1].observation_summary
        assert step["last_chsh"]["s_measured"] > 0 and "s_exact" not in step["last_chsh"]
        assert step["last_scan"]["points"] and "detector_probs" not in step["last_scan"]["points"][0]
    compact = env.observe_compact()
    agent = OpenAICompatibleLLMAgent(api_key="test")
    agent.reset(obs)

    def respond(url, **kwargs):
        messages = kwargs["json"]["messages"]
        assert all(verb.value in messages[0]["content"] for verb in ActionType)
        payload = json.loads(messages[-1]["content"])
        for key in (
            "task_prompt",
            "target_metadata",
            "remaining_components",
            "integration_used_s",
            "coincidences",
            "last_scan",
            "last_chsh",
            "port_accounting",
        ):
            assert payload[key] == compact[key]
        assert all("locked_params" in c for c in payload["components"])
        assert "hidden_params" not in messages[-1]["content"]
        if obs.hide_exact_probs:
            assert all("prob" not in a and "stokes" not in a for a in payload["apds"])
            assert all("prob" not in c for c in payload["coincidences"])
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={"choices": [{"message": {"content": '{"action_type":"submit_solution"}'}}]},
        )

    monkeypatch.setattr(httpx, "post", respond)
    assert agent.act(obs).action_type == ActionType.SUBMIT_SOLUTION


def test_numeric_scan_budget_and_node_selection():
    env = GymnasiumOpticalEnv(task_id="l3_single_qubit_qst", obs_mode="numeric_graph")
    obs = env.reset()[0]
    hwp = int(np.flatnonzero(obs["node_features"][:, list(ComponentType).index(ComponentType.HWP)])[0])
    obs = numeric_step(env, 8, idx=hwp, x=2, setting=1)[0]
    assert obs["measurement_summary"][0] and obs["measurement_summary"][1] == 0
    summary = env.get_trajectory().steps[-1].observation_summary["last_scan"]
    assert summary["component_id"] == "qst_hwp" and summary["num_points"] == 7
    assert "visibility_by_detector" not in summary
    for verb in [1, 2]:
        _, r, _, _, info = env.step(np.array([verb, 0, hwp, 0, 0, 0]))
        assert r == -0.02 and not info["action_ok"]
    _, _, done, _, info = numeric_step(env, 10, x=63, y=63, setting=180)
    assert done and info["verification"]["hard_constraints_passed"]
    submission = env._env.submitted_payload
    rho = np.array(submission["rho_re"]) + 1j * np.array(submission["rho_im"])
    np.testing.assert_allclose(np.linalg.eigvalsh(rho), [0, 1], atol=1e-12)


def test_shaping_refunded_on_truncation_with_rejected_action():
    env = GymnasiumOpticalEnv(task_id=next(iter(CONTRACTS)), obs_mode="numeric_graph", reward_shaping=True)
    env.reset()
    env._env.task.spec.max_steps = 3
    numeric_step(env, 0, list(ComponentType).index(ComponentType.PPKTP), x=0, y=4)
    _, positive, *_ = numeric_step(env, 0, list(ComponentType).index(ComponentType.APD), x=3, y=4)
    _, reward, done, truncated, info = env.step(np.array([1, 0, 63, 0, 0, 0]))
    assert positive == 0.25 and not done and truncated and not info["action_ok"]
    assert positive + reward == pytest.approx(info["verification"]["total_reward"] - 0.02)
    assert env.get_trajectory().final_reward == positive + reward
