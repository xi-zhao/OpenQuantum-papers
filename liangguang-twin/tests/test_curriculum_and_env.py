"""Curriculum solvability, Gymnasium interface, and SFT/DPO/GRPO trajectory pipeline tests."""

from __future__ import annotations

import json
from pathlib import Path

from liangguang.agents.baselines import NaiveHeuristicAgent, PhysicsExpertAgent, RandomAgent
from liangguang.env.environment import LiangGuangEnv
from liangguang.env.gym_wrapper import GymnasiumOpticalEnv
from liangguang.tasks.curriculum import TASK_REGISTRY
from liangguang.trajectories.exporter import (
    export_dpo_jsonl,
    export_grpo_jsonl,
    export_raw_jsonl,
    export_sft_jsonl,
)
from liangguang.trajectories.store import TrajectoryStore


def test_all_15_tasks_solved_100pct_by_physics_expert(tmp_path: Path):
    assert len(TASK_REGISTRY) == 15
    store = TrajectoryStore(tmp_path / "trajs")

    for task_id in TASK_REGISTRY:
        for seed in (42, 101):
            env = LiangGuangEnv()
            ag = PhysicsExpertAgent()
            obs = env.reset(task_id=task_id, seed=seed, actor_type="expert", model_name="physics-expert-solver")
            ag.reset(obs)
            while not obs.done:
                act = ag.act(obs)
                obs, _r, term, trunc, _info = env.step(act)
                if term or trunc:
                    break
            v = env.last_verification
            assert v is not None
            assert v.hard_constraints_passed, f"{task_id} seed={seed} violated hard constraints: {v.violations}"
            assert v.passed, f"{task_id} seed={seed} failed: {v.summary} | metrics={v.metrics}"
            store.save(env.get_trajectory())

            # Also run heuristic failure trajectory for DPO pairing
            env_h = LiangGuangEnv()
            h = NaiveHeuristicAgent()
            obs_h = env_h.reset(task_id=task_id, seed=seed, actor_type="heuristic", model_name="naive-heuristic")
            h.reset(obs_h)
            while not obs_h.done:
                obs_h, _r, t, tr, _i = env_h.step(h.act(obs_h))
                if t or tr:
                    break
            store.save(env_h.get_trajectory())

    trajs = store.list_all()
    assert len(trajs) == 60

    raw_txt, raw_meta = export_raw_jsonl(trajs)
    sft_txt, sft_meta = export_sft_jsonl(trajs)
    dpo_txt, dpo_meta = export_dpo_jsonl(trajs)
    grpo_txt, grpo_meta = export_grpo_jsonl(trajs)

    assert raw_meta["records"] == 60
    assert sft_meta["records"] >= 30
    assert dpo_meta["records"] >= 20
    assert grpo_meta["records"] == 30

    # Validate JSONL lines parse cleanly
    first_sft = json.loads(sft_txt.splitlines()[0])
    assert "messages" in first_sft and len(first_sft["messages"]) >= 4
    first_dpo = json.loads(dpo_txt.splitlines()[0])
    assert first_dpo["chosen_reward"] > first_dpo["rejected_reward"]
    first_grpo = json.loads(grpo_txt.splitlines()[0])
    assert first_grpo["group_size"] == 2


def test_gymnasium_wrapper_contract():
    env = GymnasiumOpticalEnv(task_id="l1_qw_coin_calibration", render_mode="ansi")
    obs_json, info = env.reset(seed=42)
    assert info["task_id"] == "l1_qw_coin_calibration"
    parsed = json.loads(obs_json)
    assert parsed["step"] == 0

    rendered = env.render()
    assert isinstance(rendered, str) and "l1_qw_coin_calibration" in rendered

    obs2_json, reward, term, trunc, step_info = env.step(
        {"action_type": "scan_waveplate", "params": {"component_id": "coin_1", "num_points": 19}}
    )
    assert not term and not trunc
    assert step_info["action_ok"]
    assert json.loads(obs2_json)["last_scan"] is not None

    _, final_r, term2, _, _ = env.step({"action_type": "submit_solution", "params": {}})
    assert term2
    assert isinstance(final_r, float)
    assert env.get_trajectory().total_steps == 2


def test_random_baseline_fails_most_tasks():
    passed = 0
    for task_id in list(TASK_REGISTRY.keys())[:8]:
        env = LiangGuangEnv()
        ag = RandomAgent(seed=42)
        obs = env.reset(task_id=task_id, seed=42)
        ag.reset(obs)
        while not obs.done:
            obs, _r, term, trunc, _i = env.step(ag.act(obs))
            if term or trunc:
                break
        if env.last_verification and env.last_verification.passed:
            passed += 1
    assert passed <= 2
