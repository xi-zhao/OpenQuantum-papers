"""Bounded exploration session service shared by REST and MCP adapters."""

from collections import OrderedDict
from contextlib import contextmanager
from copy import deepcopy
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
    busy: bool = False
    lock: Lock = field(default_factory=Lock)

    def advance(self, action):
        result = self.lab.step(action)
        with self.lock:
            self.public.update(observation=result["observation"], done=self.lab.done)
            self.public["history"].append(result["record"])
        return result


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
    ):
        lab = ScientificExplorationEnv(arena_id, seed, max_steps, photon_budget)
        sid = uuid4().hex
        session = Session(lab, self.clock(), lab.state())
        with self._lock:
            self._expire()
            if len(self._items) >= self.limit:
                oldest = next((k for k, s in self._items.items() if not s.busy), None)
                if oldest is None:
                    raise Busy("All exploration sessions are active")
                del self._items[oldest]
            self._items[sid] = session
        return dict(session_id=sid, **deepcopy(session.public))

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

    def get(self, sid):
        with self._lock:
            s = self._lookup(sid)
        with s.lock:
            return deepcopy(dict(session_id=sid, **s.public))

    def delete(self, sid):
        with self._lock:
            if self._lookup(sid).busy:
                raise Busy("An exploration action is in progress")
            del self._items[sid]
        return dict(deleted=True)

    def step(self, sid, action):
        with self._writer(sid) as s:
            return deepcopy(s.advance(action))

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
    override, bundled, source = frozen_dirs()
    for directory in (override, bundled.parent / "exploration", source):
        path = directory / TRACE_NAME
        if path.is_file():
            return json.loads(path.read_bytes())
    raise Missing("No frozen exploration traces installed")
