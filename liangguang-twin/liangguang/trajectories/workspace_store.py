"""Shared Human-Agent Optical Bench Workspace Store.

Enables seamless bidirectional collaboration between:
  - AI / RL Agents (via MCP Server, CLI, or Gymnasium rollouts) publishing designed & verified benches
  - Human Experimentalists (via Web Studio) inspecting, tweaking, comparing, and printing 1:1 M6 blueprints.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from liangguang.paths import data_dir
from liangguang.core.types import BenchState


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SharedBenchDesign(BaseModel):
    """A persisted optical experiment design shared across Agents and Human experimentalists."""

    design_id: str
    name: str
    description: str = ""
    created_by: str = "agent"  # "agent" | "human"
    model_name: str = "unknown"
    source_paper_id: str | None = None
    tags: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=_utc_now)
    updated_at: str = Field(default_factory=_utc_now)
    bench: BenchState
    manufacturability_summary: dict[str, Any] = Field(default_factory=dict)
    simulation_summary: dict[str, Any] = Field(default_factory=dict)
    notes: str = ""


class SharedWorkspaceStore:
    """Disk-backed JSON store (`data/workspaces/`) shared across MCP, REST API, CLI, and Web UI."""

    def __init__(self, root_dir: str | Path | None = None) -> None:
        self.root = Path(root_dir) if root_dir is not None else data_dir() / "workspaces"
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, design_id: str) -> Path:
        safe = "".join(ch for ch in design_id if ch.isalnum() or ch in ("_", "-"))
        return self.root / f"{safe}.json"

    def save(self, design: SharedBenchDesign) -> SharedBenchDesign:
        design.updated_at = _utc_now()
        p = self._path(design.design_id)
        p.write_text(design.model_dump_json(indent=2), encoding="utf-8")
        return design

    def create(
        self,
        name: str,
        bench: BenchState,
        *,
        description: str = "",
        created_by: str = "agent",
        model_name: str = "unknown",
        source_paper_id: str | None = None,
        tags: list[str] | None = None,
        manufacturability_summary: dict[str, Any] | None = None,
        simulation_summary: dict[str, Any] | None = None,
        notes: str = "",
        design_id: str | None = None,
    ) -> SharedBenchDesign:
        did = design_id or f"des_{uuid.uuid4().hex[:10]}"
        item = SharedBenchDesign(
            design_id=did,
            name=name,
            description=description,
            created_by=created_by,
            model_name=model_name,
            source_paper_id=source_paper_id,
            tags=list(tags or []),
            bench=bench.sanitized(),
            manufacturability_summary=dict(manufacturability_summary or {}),
            simulation_summary=dict(simulation_summary or {}),
            notes=notes,
        )
        return self.save(item)

    def load(self, design_id: str) -> SharedBenchDesign:
        p = self._path(design_id)
        if not p.exists():
            raise FileNotFoundError(f"Shared design '{design_id}' not found.")
        return SharedBenchDesign.model_validate_json(p.read_text(encoding="utf-8"))

    def delete(self, design_id: str) -> bool:
        p = self._path(design_id)
        if p.exists():
            p.unlink()
            return True
        return False

    def list_summaries(self, created_by: str | None = None) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for path in sorted(self.root.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
            try:
                item = SharedBenchDesign.model_validate_json(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if created_by and item.created_by != created_by:
                continue
            out.append(
                {
                    "design_id": item.design_id,
                    "name": item.name,
                    "description": item.description,
                    "created_by": item.created_by,
                    "model_name": item.model_name,
                    "source_paper_id": item.source_paper_id,
                    "tags": item.tags,
                    "created_at": item.created_at,
                    "updated_at": item.updated_at,
                    "num_components": len(item.bench.components),
                    "grid_size": [item.bench.width, item.bench.height],
                    "manufacturability_summary": item.manufacturability_summary,
                    "simulation_summary": item.simulation_summary,
                    "notes": item.notes,
                }
            )
        return out
