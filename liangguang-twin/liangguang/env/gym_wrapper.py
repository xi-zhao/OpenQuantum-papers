"""Standard Farama Gymnasium wrapper and high-concurrency parallel rollout pool."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import sys
from typing import Any, Callable, Literal

import numpy as np

import gymnasium as gym
from gymnasium import spaces

from liangguang.core.types import Action, ActionType, ComponentType, EpisodeTrajectory
from liangguang.core.optical_graph import bench_to_optical_graph
from liangguang.env.environment import LiangGuangEnv


class GymnasiumOpticalEnv(gym.Env):
    """Gymnasium-compatible RLVR wrapper over LiangGuangEnv.

    Supports structured dictionary/JSON actions for LLM tool-use RL (GRPO/PPO/RLOO)
    and programmatic agent harnesses. Numeric actions are [verb, type/knob, node,
    x, y, setting]. Verb indices follow place, remove, move, set, rotate, count,
    submit. Set selects H/V transmission or stage/phase by knob parity.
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
        obs_mode: Literal["json", "compact_json", "numeric_graph"] = "json",
    ) -> None:
        super().__init__()
        self.default_task_id = task_id
        self.default_preset_id = preset_id
        self.render_mode = render_mode
        self.actor_type = actor_type
        self.model_name = model_name
        if obs_mode not in ("json", "compact_json", "numeric_graph"):
            raise ValueError(f"Unknown observation mode {obs_mode}")
        self.obs_mode = "compact_json" if compact_obs and obs_mode == "json" else obs_mode
        self.compact_obs = self.obs_mode == "compact_json"
        self.include_manufacturability_penalty = include_manufacturability_penalty
        self._env = LiangGuangEnv()
        self.action_space = spaces.Text(max_length=8192)
        self.observation_space = spaces.Text(max_length=65536)

        if self.obs_mode == "numeric_graph":
            self.action_space = spaces.MultiDiscrete([7, 13, 64, 64, 64, 181])
            self.observation_space = spaces.Dict(
                {
                    "node_features": spaces.Box(-1.0, 1.0, (64, 25), np.float32),
                    "adjacency": spaces.Box(0.0, 1.0, (64, 64), np.float32),
                    "detector_readouts": spaces.Box(0.0, 1.0, (16, 5), np.float32),
                    "budget_vec": spaces.Box(0.0, 1.0, (3,), np.float32),
                    "action_mask": spaces.MultiBinary(7),
                }
            )

    def _numeric(self, obs):
        nodes = np.zeros((64, 25), np.float32)
        adjacency = np.zeros((64, 64), np.float32)
        readouts = np.zeros((16, 5), np.float32)
        index = {}
        for i, c in enumerate(obs.bench.components[:64]):
            index[c.id] = i
            nodes[i, list(ComponentType).index(c.type)] = 1
            angle = np.deg2rad(float(c.params.get("angle_deg", 0)))
            nodes[i, 13:] = [
                c.x / 63,
                c.y / 63,
                np.sin(angle),
                np.cos(angle),
                c.locked,
                1,
                c.params.get("t_h", 1.0),
                c.params.get("t_v", 0.0),
                c.params.get("reflectivity", 0.5),
                c.params.get("orientation", "/") == "/",
                float(c.params.get("stage_offset_mm", 0)) / 25,
                np.sin(np.deg2rad(float(c.params.get("phase_shift_deg", 0)))),
            ]
        for edge in bench_to_optical_graph(obs.bench).edges:
            if edge.src_node in index and edge.dst_node in index:
                adjacency[index[edge.src_node], index[edge.dst_node]] = 1
        for i, a in enumerate(obs.apds[:16]):
            readouts[i] = [1, a.exact_prob, a.counts / (1 + abs(a.counts)), a.x / 63, a.y / 63]
        budgets = [
            obs.remaining_steps / max(1, obs.max_steps),
            1 - obs.photons_used / obs.max_photon_budget if obs.max_photon_budget else 1,
            1 - obs.integration_used_s / obs.max_integration_s if obs.max_integration_s else 1,
        ]
        editable = any(not c.locked for c in obs.bench.components[:64])
        mask = [any(obs.remaining_components.values()), editable, editable, editable, editable, True, True]
        return dict(
            node_features=nodes.clip(-1, 1),
            adjacency=adjacency,
            detector_readouts=readouts.clip(0, 1),
            budget_vec=np.clip(budgets, 0, 1).astype(np.float32),
            action_mask=np.array(mask, np.int8) * int(not obs.done),
        )

    def _decode_numeric(self, action):
        if not self.action_space.contains(action):
            raise ValueError("Expected [verb, device type, node, x, y, setting] within action_space")
        verb, kind, idx, x, y, setting = map(int, action)
        bench = self._env.bench
        selected = bench.components[idx] if idx < len(bench.components) else None
        key = "angle_deg"
        value = setting
        if selected and selected.type == ComponentType.PBS:
            key, value = ("t_h", "t_v")[kind % 2], setting / 180
        elif selected and selected.type == ComponentType.MIRROR:
            key, value = (
                ("phase_shift_deg", setting * 2.0) if kind % 2 else ("stage_offset_mm", (setting - 90) / 3.6)
            )
        elif selected and selected.type == ComponentType.BS:
            key, value = "reflectivity", setting / 180
        return Action(
            action_type=(
                "place_component",
                "remove_component",
                "move_component",
                "set_param",
                "rotate_component",
                "measure_counts",
                "submit_solution",
            )[verb],
            params=dict(
                id=f"numeric_{self._env.step_count + 1}",
                type=list(ComponentType)[kind].value,
                component_id=selected.id if selected else "",
                x=x % bench.width,
                y=y % bench.height,
                param=key,
                value=value,
                integration_time_s=(setting + 1) / 181,
            ),
        )

    def _format_obs(self, obs):
        if self.obs_mode == "numeric_graph":
            return self._numeric(obs)
        if self.compact_obs:
            return json.dumps(self._env.observe_compact(), ensure_ascii=False)
        return obs.model_dump_json()

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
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

    def step(self, action) -> tuple[Any, float, bool, bool, dict[str, Any]]:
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
        elif self.obs_mode == "numeric_graph" and not isinstance(action, Action):
            act = self._decode_numeric(action)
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
            self.use_processes = (
                bool(main_file) and ("<stdin>" not in main_file) and ("uvicorn" not in main_file)
            )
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
