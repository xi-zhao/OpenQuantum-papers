"""Concurrent RLVR Benchmark Harness generating Pass@1, Reward, and Per-Tier Scorecards."""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Any

from liangguang.core.types import EpisodeTrajectory
from liangguang.env.gym_wrapper import ParallelRolloutRunner
from liangguang.tasks.curriculum import TASK_REGISTRY
from liangguang.trajectories.store import TrajectoryStore


def run_benchmark(
    task_ids: list[str] | None = None,
    seeds: list[int] | None = None,
    agent_names: list[str] | None = None,
    max_workers: int = 4,
    store: TrajectoryStore | None = None,
    save_trajectories: bool = True,
    agent_kwargs: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run a concurrent multi-agent, multi-seed RLVR evaluation benchmark."""
    t0 = time.perf_counter()
    selected_tasks = task_ids or list(TASK_REGISTRY.keys())
    selected_seeds = seeds or [42, 101]
    selected_agents = agent_names or ["random", "heuristic", "expert"]

    jobs: list[tuple[str, int, str, dict[str, Any]]] = []
    for ag in selected_agents:
        for tid in selected_tasks:
            for sd in selected_seeds:
                jobs.append((tid, sd, ag, (agent_kwargs or {}).get(ag, {})))

    runner = ParallelRolloutRunner(max_workers=max_workers)
    trajectories: list[EpisodeTrajectory] = []

    def _on_done(traj: EpisodeTrajectory) -> None:
        trajectories.append(traj)
        if save_trajectories and store is not None:
            store.save(traj)

    runner.run_batch(jobs, on_complete=_on_done)
    elapsed = round(time.perf_counter() - t0, 3)

    # Aggregate leaderboard by agent -> tier -> task
    by_agent: dict[str, list[EpisodeTrajectory]] = defaultdict(list)
    for t in trajectories:
        by_agent[t.model_name].append(t)

    agent_summaries: list[dict[str, Any]] = []
    for model_name, trajs in sorted(by_agent.items()):
        n = len(trajs)
        passed_n = sum(1 for t in trajs if t.passed)
        mean_r = sum(t.final_reward for t in trajs) / max(n, 1)
        mean_steps = sum(t.total_steps for t in trajs) / max(n, 1)
        hard_viol = sum(
            1
            for t in trajs
            if t.final_verification and not t.final_verification.hard_constraints_passed
        )

        tier_stats: dict[str, dict[str, Any]] = {}
        by_tier: dict[str, list[EpisodeTrajectory]] = defaultdict(list)
        for t in trajs:
            by_tier[t.tier.value].append(t)
        for tier, tlist in sorted(by_tier.items()):
            tier_stats[tier] = {
                "episodes": len(tlist),
                "passed": sum(1 for x in tlist if x.passed),
                "pass_rate": round(sum(1 for x in tlist if x.passed) / len(tlist), 4),
                "mean_reward": round(sum(x.final_reward for x in tlist) / len(tlist), 4),
                "mean_steps": round(sum(x.total_steps for x in tlist) / len(tlist), 2),
            }

        task_rows: list[dict[str, Any]] = []
        by_task: dict[str, list[EpisodeTrajectory]] = defaultdict(list)
        for t in trajs:
            by_task[t.task_id].append(t)
        for tid in selected_tasks:
            tlist = by_task.get(tid, [])
            if not tlist:
                continue
            task_rows.append(
                {
                    "task_id": tid,
                    "tier": tlist[0].tier.value,
                    "episodes": len(tlist),
                    "passed": sum(1 for x in tlist if x.passed),
                    "pass_rate": round(sum(1 for x in tlist if x.passed) / len(tlist), 4),
                    "mean_reward": round(sum(x.final_reward for x in tlist) / len(tlist), 4),
                    "mean_steps": round(sum(x.total_steps for x in tlist) / len(tlist), 2),
                }
            )

        agent_summaries.append(
            {
                "model_name": model_name,
                "episodes": n,
                "passed": passed_n,
                "pass_at_1": round(passed_n / max(n, 1), 4),
                "mean_reward": round(mean_r, 4),
                "mean_steps": round(mean_steps, 2),
                "hard_violation_rate": round(hard_viol / max(n, 1), 4),
                "by_tier": tier_stats,
                "by_task": task_rows,
            }
        )

    return {
        "elapsed_s": elapsed,
        "total_episodes": len(trajectories),
        "throughput_eps_per_s": round(len(trajectories) / max(elapsed, 1e-6), 2),
        "tasks_count": len(selected_tasks),
        "seeds": selected_seeds,
        "leaderboard": agent_summaries,
        "errors": runner.errors,
        "agent_diagnostics": {t.episode_id: t.metadata["agent_diagnostics"] for t in trajectories if t.metadata.get("agent_diagnostics")},
        "episode_ids": [t.episode_id for t in trajectories],
    }
