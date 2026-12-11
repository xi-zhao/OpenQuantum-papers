"""Bounded exploration session service shared by REST and MCP adapters."""

from collections import OrderedDict
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
from dataclasses import dataclass, field
import json
from threading import BoundedSemaphore, Lock
from time import monotonic
from uuid import uuid4

from liangguang.env.exploration import (
    DEFAULT_BUDGET,
    DEFAULT_STEPS,
    POLAR,
    TRACE_NAME,
    ScientificExplorationEnv,
    demo_action,
)
from liangguang.env.exploration_guidance import brief
from liangguang.paths import frozen_dirs


class Busy(ValueError):
    pass


class Missing(ValueError):
    pass


@dataclass
class Session:
    lab: ScientificExplorationEnv
    updated: float
    public: dict
    compact_observation: dict
    compact_default: bool = False
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    busy: bool = False
    lock: Lock = field(default_factory=Lock)

    def advance(self, action):
        result = self.lab.step(action)
        with self.lock:
            self.compact_observation = result["compact_observation"]
            self.public.update(observation=result["observation"], done=self.lab.done)
            self.public["history"].append(result["record"])
        return result

    def view(self, sid, compact):
        with self.lock:
            if compact is None:
                compact = self.compact_default
            if compact:
                return deepcopy(
                    dict(
                        session_id=sid,
                        done=self.public["done"],
                        observation=self.compact_observation,
                        history=[brief(r) for r in self.public["history"][-5:]],
                    )
                )
            return deepcopy(dict(session_id=sid, **self.public))


class ExplorationSessions:
    def __init__(self, limit=16, ttl=1800, clock=monotonic):
        self.limit, self.ttl, self.clock = limit, ttl, clock
        self._items = OrderedDict()
        self._lock = Lock()
        self._demos = BoundedSemaphore(2)

    def _expire(self):
        for sid, session in list(self._items.items()):
            if not session.busy and self.clock() - session.updated >= self.ttl:
                del self._items[sid]

    def create(
        self,
        arena_id=POLAR,
        seed=42,
        max_steps=DEFAULT_STEPS,
        photon_budget=DEFAULT_BUDGET,
        compact=False,
    ):
        lab = ScientificExplorationEnv(arena_id, seed, max_steps, photon_budget)
        sid = uuid4().hex
        session = Session(lab, self.clock(), lab.state(), lab.observe(True), compact)
        with self._lock:
            self._expire()
            if len(self._items) >= self.limit:
                oldest = next((k for k, s in self._items.items() if not s.busy), None)
                if oldest is None:
                    raise Busy("All exploration sessions are active")
                del self._items[oldest]
            self._items[sid] = session
        return session.view(sid, compact)

    def summaries(self):
        with self._lock:
            self._expire()
            rows = []
            for sid, session in self._items.items():
                with session.lock:
                    obs = session.public["observation"]
                    history = session.public["history"]
                    card = history[-1]["verdict_card"] if history else None
                    rows.append(dict(
                        session_id=sid, arena_id=obs["arena_id"], step_index=obs["step_index"],
                        done=session.public["done"], budget_remaining=obs["budget_remaining"].copy(),
                        photon_budget=session.lab.photon_budget, verdict=card["verdict"] if card else None,
                        created_at=session.created_at,
                    ))
            return sorted(rows, key=lambda row: row["created_at"], reverse=True)

    def _lookup(self, sid):
        self._expire()
        if sid not in self._items:
            raise Missing("Unknown or expired exploration session")
        s = self._items[sid]
        s.updated = self.clock()
        self._items.move_to_end(sid)
        return s

    @contextmanager
    def _writer(self, sid):
        with self._lock:
            s = self._lookup(sid)
            if s.busy:
                raise Busy("An exploration action is in progress")
            s.busy = True
        try:
            yield s
        finally:
            with self._lock:
                s.updated, s.busy = self.clock(), False

    def get(self, sid, compact=None):
        with self._lock:
            s = self._lookup(sid)
        return s.view(sid, compact)

    def delete(self, sid):
        with self._lock:
            if self._lookup(sid).busy:
                raise Busy("An exploration action is in progress")
            del self._items[sid]
        return dict(deleted=True)

    def step(self, sid, action, compact=False):
        with self._writer(sid) as s:
            result = s.advance(action)
            if compact:
                result["observation"] = result.pop("compact_observation")
                row = result["record"]
                result["record"] = brief(row)
                if row["verdict_card"]:
                    result["verdict_card"] = {
                        k: v for k, v in row["verdict_card"].items() if k != "manifest"
                    }
            return deepcopy(result)

    def demo(self, sid):
        with self._writer(sid) as s:
            if s.public["history"]:
                raise Busy("Demo requires a fresh session")
            if not self._demos.acquire(blocking=False):
                raise Busy("Demo concurrency limit reached")
            try:
                while not s.lab.done:
                    s.advance(demo_action(s.lab.observe()))
                return self.get(sid)
            finally:
                self._demos.release()


DEFAULT_SERVICE = ExplorationSessions()


def latest_traces():
    for directory in frozen_dirs():
        path = directory / TRACE_NAME
        if path.is_file():
            return json.loads(path.read_bytes())
    raise Missing("No frozen exploration traces installed")
