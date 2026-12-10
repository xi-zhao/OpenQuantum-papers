"""Standard Farama Gymnasium wrapper and high-concurrency parallel rollout pool."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import sys
from typing import Any, Callable

import gymnasium as gym
from gymnasium import spaces

from liangguang.core.types import Action, ActionType, EpisodeTrajectory
from liangguang.env.environment import LiangGuangEnv


class GymnasiumOpticalEnv(gym.Env):
    """Gymnasium-compatible RLVR wrapper over LiangGuangEnv.

    Supports structured dictionary/JSON actions for LLM tool-use RL (GRPO/PPO/RLOO)
    and programmatic agent harnesses.
    """

    metadata = {"render_modes": ["ansi", "dict"]}

    def __init__(
        self,
        task_id: str | None = "l1_qw_coin_calibration",
        preset_id: str | None = None,
        render_mode: str | None = "ansi",
        actor_type: str = "agent",
        model_name: str = "gym-agent",
        compact_obs: bool = False,
        include_manufacturability_penalty: bool = False,
    ) -> None:
        super().__init__()
        self.default_task_id = task_id
        self.default_preset_id = preset_id
        self.render_mode = render_mode
        self.actor_type = actor_type
        self.model_name = model_name
        self.compact_obs = compact_obs
        self.include_manufacturability_penalty = include_manufacturability_penalty
        self._env = LiangGuangEnv()
        self.action_space = spaces.Text(max_length=8192)
        self.observation_space = spaces.Text(max_length=65536)

    def _format_obs(self, obs) -> str:
        if self.compact_obs:
            return json.dumps(self._env.observe_compact(), ensure_ascii=False)
        return obs.model_dump_json()

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        super().reset(seed=seed)
        opts = options or {}
        preset_opt = opts.get("paper_id") or opts.get("preset_id") or self.default_preset_id
        tid = opts.get("task_id", None if preset_opt else self.default_task_id)
        ep_seed = int(seed if seed is not None else opts.get("seed", 42))
        obs = self._env.reset(
            task_id=str(tid) if tid else None,
            preset_id=str(preset_opt) if preset_opt else None,
            seed=ep_seed,
            bench_size=opts.get("bench_size"),
            actor_type=str(opts.get("actor_type", self.actor_type)),
            model_name=str(opts.get("model_name", self.model_name)),
        )
        return self._format_obs(obs), {
            "task_id": obs.task_id,
            "preset_id": preset_opt,
            "seed": ep_seed,
            "episode_id": obs.episode_id,
        }

    def step(self, action: str | dict[str, Any] | Action) -> tuple[str, float, bool, bool, dict[str, Any]]:
        if isinstance(action, str):
            payload = json.loads(action)
            act = Action(
                action_type=ActionType(payload["action_type"]),
                params=payload.get("params", {}),
                thought=payload.get("thought", ""),
            )
        elif isinstance(action, dict):
            act = Action(
                action_type=ActionType(action["action_type"]),
                params=action.get("params", {}),
                thought=action.get("thought", ""),
            )
        else:
            act = action

        obs, reward, terminated, truncated, info = self._env.step(act)
        if self.include_manufacturability_penalty and (terminated or truncated):
            from liangguang.physics.manufacturability import diagnose_bench_manufacturability

            mfg = diagnose_bench_manufacturability(self._env.bench, self._env.engine, compact=True)
            mfg_score = float(mfg["summary"]["manufacturability_score"])
            mfg_pen = round(0.15 * (1.0 - mfg_score), 5)
            reward = round(float(reward) - mfg_pen, 5)
            info["manufacturability"] = mfg["summary"]
            info["manufacturability_penalty"] = mfg_pen
        return self._format_obs(obs), float(reward), bool(terminated), bool(truncated), info

    def render(self) -> str | dict[str, Any]:
        obs = self._env.observe()
        if self.render_mode == "dict":
            return obs.model_dump()
        lines = [
            f"Episode {obs.episode_id} | Task {obs.task_id} (seed={obs.seed}) | Step {obs.step}/{obs.max_steps}",
            f"Components: {len(obs.bench.components)} | Visibility: {obs.global_visibility:.3f} | SNR: {obs.snr_db:.1f} dB",
        ]
        for a in obs.apds:
            lines.append(f"  {a.label} ({a.detector_id}): counts={a.counts}, P={a.exact_prob:.4f}")
        return "\n".join(lines)

    def get_trajectory(self) -> EpisodeTrajectory:
        return self._env.get_trajectory()


def _run_worker_rollout(args: tuple[str, int, str, dict[str, Any]]) -> dict[str, Any]:
    """Top-level picklable worker function for ProcessPoolExecutor parallel rollouts."""
    task_id, seed, agent_name, agent_kwargs = args
    from liangguang.agents.baselines import create_agent

    env = LiangGuangEnv()
    agent = create_agent(agent_name, **agent_kwargs)
    obs = env.reset(task_id=task_id, seed=seed, actor_type=agent.actor_type, model_name=agent.name)
    agent.reset(obs)
    while not obs.done:
        action = agent.act(obs)
        obs, _r, term, trunc, _info = env.step(action)
        if term or trunc:
            break
    if env.last_verification is None:
        env.verify()
    traj = env.get_trajectory()
    return traj.model_dump()


class ParallelRolloutRunner:
    """High-concurrency multi-process / thread RLVR rollout engine."""

    def __init__(self, max_workers: int = 4, use_processes: bool | None = None) -> None:
        self.max_workers = max(1, max_workers)
        if use_processes is None:
            main_mod = sys.modules.get("__main__")
            main_file = getattr(main_mod, "__file__", "") or ""
            # Avoid macOS spawn failure when invoked from stdin/uvicorn interactive reloader
            self.use_processes = bool(main_file) and ("<stdin>" not in main_file) and ("uvicorn" not in main_file)
        else:
            self.use_processes = use_processes

    def run_batch(
        self,
        jobs: list[tuple[str, int, str, dict[str, Any]]],
        on_complete: Callable[[EpisodeTrajectory], None] | None = None,
    ) -> list[EpisodeTrajectory]:
        results: list[EpisodeTrajectory] = []
        if self.max_workers == 1 or len(jobs) <= 1:
            for job in jobs:
                traj = EpisodeTrajectory(**_run_worker_rollout(job))
                results.append(traj)
                if on_complete:
                    on_complete(traj)
            return results

        pool_cls = ProcessPoolExecutor if self.use_processes else ThreadPoolExecutor
        with pool_cls(max_workers=self.max_workers) as pool:
            futs = [pool.submit(_run_worker_rollout, job) for job in jobs]
            for fut in as_completed(futs):
                traj = EpisodeTrajectory(**fut.result())
                results.append(traj)
                if on_complete:
                    on_complete(traj)
        return results
