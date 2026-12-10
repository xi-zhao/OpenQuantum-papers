"""Disk-backed JSONL/JSON Trajectory Store for human demos and RLVR agent rollouts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from liangguang.core.types import EpisodeTrajectory


class TrajectoryStore:
    """Stores, indexes, filters, and serves recorded EpisodeTrajectories."""

    def __init__(self, root_dir: str | Path = "data/trajectories") -> None:
        self.root = Path(root_dir)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, episode_id: str) -> Path:
        safe = "".join(ch for ch in episode_id if ch.isalnum() or ch in ("_", "-"))
        return self.root / f"{safe}.json"

    def save(self, trajectory: EpisodeTrajectory) -> Path:
        p = self._path(trajectory.episode_id)
        p.write_text(trajectory.model_dump_json(indent=2), encoding="utf-8")
        return p

    def load(self, episode_id: str) -> EpisodeTrajectory:
        p = self._path(episode_id)
        if not p.exists():
            raise FileNotFoundError(f"Trajectory '{episode_id}' not found.")
        return EpisodeTrajectory.model_validate_json(p.read_text(encoding="utf-8"))

    def delete(self, episode_id: str) -> bool:
        p = self._path(episode_id)
        if p.exists():
            p.unlink()
            return True
        return False

    def list_all(
        self,
        task_id: str | None = None,
        tier: str | None = None,
        actor_type: str | None = None,
        passed: bool | None = None,
    ) -> list[EpisodeTrajectory]:
        items: list[EpisodeTrajectory] = []
        for path in sorted(self.root.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
            try:
                traj = EpisodeTrajectory.model_validate_json(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if task_id and traj.task_id != task_id:
                continue
            if tier and traj.tier.value != tier:
                continue
            if actor_type and traj.actor_type != actor_type:
                continue
            if passed is not None and traj.passed != passed:
                continue
            items.append(traj)
        return items

    def list_summaries(
        self,
        task_id: str | None = None,
        tier: str | None = None,
        actor_type: str | None = None,
        passed: bool | None = None,
    ) -> list[dict[str, Any]]:
        trajs = self.list_all(task_id=task_id, tier=tier, actor_type=actor_type, passed=passed)
        summaries: list[dict[str, Any]] = []
        for t in trajs:
            summaries.append(
                {
                    "episode_id": t.episode_id,
                    "task_id": t.task_id,
                    "tier": t.tier.value,
                    "seed": t.seed,
                    "actor_type": t.actor_type,
                    "model_name": t.model_name,
                    "created_at": t.created_at,
                    "passed": t.passed,
                    "final_reward": t.final_reward,
                    "total_steps": t.total_steps,
                    "photons_used": t.photons_used,
                    "summary": t.final_verification.summary if t.final_verification else "",
                    "violations": [v.code for v in t.final_verification.violations] if t.final_verification else [],
                }
            )
        return summaries

    def stats(self) -> dict[str, Any]:
        trajs = self.list_all()
        by_tier: dict[str, dict[str, int]] = {}
        by_actor: dict[str, int] = {}
        for t in trajs:
            bt = by_tier.setdefault(t.tier.value, {"total": 0, "passed": 0})
            bt["total"] += 1
            if t.passed:
                bt["passed"] += 1
            by_actor[t.actor_type] = by_actor.get(t.actor_type, 0) + 1
        return {
            "total_trajectories": len(trajs),
            "total_passed": sum(1 for t in trajs if t.passed),
            "total_steps": sum(t.total_steps for t in trajs),
            "by_tier": by_tier,
            "by_actor": by_actor,
        }
