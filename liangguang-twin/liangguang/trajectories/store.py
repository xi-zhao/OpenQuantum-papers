"""Disk-backed JSONL/JSON Trajectory Store for human demos and RLVR agent rollouts."""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock
from typing import Any

from liangguang.paths import data_dir
from liangguang.core.types import EpisodeTrajectory


def atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_file = NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False)
    temp_path = Path(temp_file.name)
    try:
        with temp_file:
            temp_file.write(content)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


@contextmanager
def _history_lock(path: Path):
    # The report is replaced on every update, so lock a stable companion file.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def append_history(path: Path, report: dict) -> None:
    with _history_lock(path):
        history = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        atomic_write(path, json.dumps([report, *history[:9]], ensure_ascii=False, indent=2))


class TrajectoryStore:
    """Stores, indexes, filters, and serves recorded EpisodeTrajectories."""

    def __init__(self, root_dir: str | Path | None = None) -> None:
        self.root = Path(root_dir) if root_dir is not None else data_dir() / "trajectories"
        self.root.mkdir(parents=True, exist_ok=True)
        self._files = set(self.root.glob("*.json"))
        self._corrupt: set[Path] = set()
        self._lock = RLock()

    def cached_stats(self) -> dict[str, int]:
        with self._lock:
            return {"total_trajectories": len(self._files), "corrupt_files": len(self._corrupt)}

    def _path(self, episode_id: str) -> Path:
        safe = "".join(ch for ch in episode_id if ch.isalnum() or ch in ("_", "-"))
        return self.root / f"{safe}.json"

    def save(self, trajectory: EpisodeTrajectory) -> Path:
        p = self._path(trajectory.episode_id)
        with self._lock:
            atomic_write(p, trajectory.model_dump_json(indent=2))
            self._files.add(p)
            self._corrupt.discard(p)
        return p

    def load(self, episode_id: str) -> EpisodeTrajectory:
        p = self._path(episode_id)
        if not p.exists():
            raise FileNotFoundError(f"Trajectory '{episode_id}' not found.")
        return self._read(p)

    def _read(self, p: Path) -> EpisodeTrajectory:
        try:
            trajectory = EpisodeTrajectory.model_validate_json(p.read_text(encoding="utf-8"))
        except ValueError:
            with self._lock:
                self._corrupt.add(p)
            raise
        with self._lock:
            self._corrupt.discard(p)
        return trajectory

    def delete(self, episode_id: str) -> bool:
        p = self._path(episode_id)
        with self._lock:
            if p.exists():
                p.unlink()
                self._files.discard(p)
                self._corrupt.discard(p)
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
        timestamps = []
        for path in self.root.glob("*.json"):
            try:
                timestamps.append((path.stat().st_mtime_ns, path))
            except FileNotFoundError:
                continue
        for _, path in sorted(timestamps, reverse=True):
            try:
                traj = self._read(path)
            except (FileNotFoundError, ValueError):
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
            "corrupt_files": self.cached_stats()["corrupt_files"],
            "total_passed": sum(1 for t in trajs if t.passed),
            "total_steps": sum(t.total_steps for t in trajs),
            "by_tier": by_tier,
            "by_actor": by_actor,
        }
