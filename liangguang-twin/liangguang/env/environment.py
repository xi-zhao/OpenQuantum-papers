"""Core headless deterministic RLVR Environment (reset / step / observe / verify).

Powers:
  - Gymnasium RL training & parallel rollouts
  - MCP tool-use agents
  - Interactive Web Optical Bench GUI (zero physics drift!)
  - Automatic silent trajectory recording
"""

from __future__ import annotations

import hashlib
import json
import uuid
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any

from liangguang.tasks.custom import CustomDesignSpec, build_custom_design_task
from liangguang.tasks.frontier import check_calibration
from liangguang.core.catalog import get_component_meta
from liangguang.core.optical_graph import OpticalGraph, LayoutConflict
from liangguang.physics.layout import compile_physical_layout
from liangguang.core.types import (
    Action,
    ActionType,
    APDReadout,
    BenchState,
    CHSHMeasurement,
    CoincidenceEntry,
    ComponentSpec,
    ComponentType,
    EpisodeTrajectory,
    Observation,
    SimulationResult,
    StokesVector,
    TaskSpec,
    TaskTier,
    TrajectoryStep,
    VerificationReport,
    WaveplateScanResult,
)
from liangguang.physics.engine import (
    QuantumOpticsEngine,
    evaluate_chsh_experiment,
    run_waveplate_scan,
)
from liangguang.physics.presets import build_preset
from liangguang.tasks.curriculum import TaskInstance, build_task_instance, compute_locked_fingerprints
from liangguang.verifier.verifier import RLVRVerifier


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _bench_hash(bench: BenchState) -> str:
    raw = json.dumps(bench.sanitized().evidence_snapshot(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def measurement_summary(obs: Observation) -> dict[str, Any]:
    scan = obs.last_scan
    chsh = obs.last_chsh
    scan_summary = None
    if scan:
        scan_summary = scan.model_dump(exclude={
            "visibility_by_detector": True,
            "points": {"__all__": {"detector_probs", "coincidence_rate_hz"}},
        } if obs.hide_exact_probs else {})
        scan_summary["num_points"] = len(scan.points)
    return {
        "last_scan": scan_summary,
        "last_chsh": chsh.model_dump(exclude={"s_exact"} if obs.hide_exact_probs else set()) if chsh else None,
    }


def compact_dof_readout(obs):
    from liangguang.physics.dof_analysis import readouts

    return {"active_dofs": obs.active_dofs, "dof_readouts": readouts(obs)}


def compact_observation(obs: Observation) -> dict[str, Any]:
    hide = obs.hide_exact_probs
    return {
        "episode_id": obs.episode_id,
        "task_id": obs.task_id,
        "tier": obs.tier.value,
        "step": obs.step,
        "remaining_steps": obs.remaining_steps,
        "done": obs.done,
        "task_prompt": obs.task_prompt,
        "target_metadata": obs.target_metadata,
        "remaining_components": obs.remaining_components,
        "integration_used_s": obs.integration_used_s,
        **measurement_summary(obs),
        **(
            compact_dof_readout(obs)
            if not hide and (obs.multidof or obs.active_dofs != ["pol", "path_2d"])
            else {}
        ),
        "grid": [obs.bench.width, obs.bench.height],
        **({"public_protocol": obs.target_metadata} if obs.tier == TaskTier.L5 else {}),
        "components": [
            {
                "id": c.id,
                "type": c.type.value,
                "xy": [c.x, c.y],
                **({"z": c.z} if c.z else {}),
                "params": c.params,
                **({"locked": True} if c.locked else {}),
                "locked_params": c.locked_params,
            }
            for c in obs.bench.components
        ],
        "dangling_beams": [b.model_dump() for b in obs.dangling_beams],
        "port_accounting": obs.port_accounting,
        "apds": [
            {
                "id": a.detector_id,
                "label": a.label,
                "counts": a.counts,
                **(
                    {}
                    if hide
                    else {
                        "prob": round(a.exact_prob, 5),
                        "stokes": [
                            round(a.stokes.s1, 4),
                            round(a.stokes.s2, 4),
                            round(a.stokes.s3, 4),
                        ],
                    }
                ),
            }
            for a in obs.apds
        ],
        "coincidences": [
            {
                "pair": f"{c.apd_a}-{c.apd_b}",
                "counts": c.counts,
                **({} if hide else {"prob": round(c.exact_prob, 5)}),
            }
            for c in obs.coincidences
        ],
        "metrics": {
            "visibility": round(obs.global_visibility, 4),
            "pump_ok": obs.pump_suppression_ok,
            "snr_db": obs.snr_db,
            "photons_used": obs.photons_used,
        },
        "warnings": obs.warnings,
        "last_action_result": obs.last_action_result,
        "state_hash": obs.state_hash,
    }

class LiangGuangEnv:
    """Stateful single-episode quantum optics laboratory environment."""

    def __init__(
        self,
        engine: QuantumOpticsEngine | None = None,
        verifier: RLVRVerifier | None = None,
    ) -> None:
        self.engine = engine or QuantumOpticsEngine()
        self.verifier = verifier or RLVRVerifier(self.engine)

        self.episode_id: str = ""
        self.task: TaskInstance | None = None
        self.bench: BenchState = BenchState()
        self.seed: int = 42
        self.step_count: int = 0
        self.done: bool = False
        self.photons_used: int = 0
        self.integration_used_s: float = 0.0
        self._counts_available = False
        self.scan_count: int = 0
        self.submitted_payload: dict[str, Any] = {}
        self.last_sim: SimulationResult = SimulationResult()
        self.last_scan: WaveplateScanResult | None = None
        self.last_chsh: CHSHMeasurement | None = None
        self.last_action_result: dict[str, Any] = {}
        self.last_verification: VerificationReport | None = None

        # Trajectory recording state
        self.actor_type: str = "agent"
        self.model_name: str = "unknown"
        self.created_at: str = _utc_now()
        self.trajectory_steps: list[TrajectoryStep] = []
        self.cumulative_reward: float = 0.0
        self._init_component_ids: set[str] = set()

    def reset(
        self,
        task_id: str | None = None,
        preset_id: str | None = None,
        seed: int = 42,
        actor_type: str = "agent",
        model_name: str = "unknown",
        bench_size: tuple[int, int] | None = None,
        custom_spec: CustomDesignSpec | dict | None = None,
        *,
        sandbox_bench: BenchState | None = None,
    ) -> Observation:
        """Reset environment to either a parameterized RLVR task or a free-build sandbox preset."""
        if sandbox_bench is not None and any(v is not None for v in (custom_spec, task_id, preset_id, bench_size)):
            raise ValueError("Choose a sandbox snapshot or a reset preset/task")
        if custom_spec is not None and (task_id or preset_id or bench_size):
            raise ValueError("Choose one custom design, curriculum task, or sandbox preset")
        if bench_size is not None and (task_id or tuple(bench_size) not in {(16, 9), (24, 9), (28, 9), (32, 12), (36, 14)}):
            raise ValueError("Choose a stocked sandbox breadboard: 16×9, 24×9, 28×9, 32×12, or 36×14.")
        custom_task = build_custom_design_task(custom_spec, int(seed)) if custom_spec is not None else None
        self.episode_id = f"ep_{uuid.uuid4().hex[:12]}"
        self.seed = int(seed)
        self.step_count = 0
        self.done = False
        self.photons_used = 0
        self.integration_used_s = 0.0
        self.scan_count = 0
        self.submitted_payload = {}
        self.last_scan = None
        self.last_chsh = None
        self.last_action_result = {"ok": True, "message": "Environment initialized."}
        self.last_verification = None
        self.actor_type = actor_type
        self.model_name = model_name
        self.created_at = _utc_now()
        self.trajectory_steps = []
        self.cumulative_reward = 0.0

        if task_id or custom_task is not None:
            self.task = custom_task or build_task_instance(task_id, seed=self.seed)
            self.bench = self.task.initial_bench.model_copy(deep=True)
        else:
            pid = preset_id or ("snapshot" if sandbox_bench is not None else "quantum_walk_3step")
            bench = sandbox_bench.model_copy(deep=True) if sandbox_bench is not None else build_preset(pid)
            if bench_size is not None:
                width, height = bench_size
                if any(c.x >= width or c.y >= height for c in bench.components):
                    raise ValueError("Selected breadboard is too small for the preset.")
                bench.width, bench.height = width, height
            self.bench = bench
            self.task = TaskInstance(
                spec=TaskSpec(
                    task_id=f"sandbox_{pid}",
                    title=f"自由实验台 · {pid}",
                    title_en=f"Sandbox · {pid}",
                    tier=TaskTier.SANDBOX,
                    category="自由实验台",
                    description="自由拖拽全部 13 种器材搭建与仿真光学实验。",
                    goal_summary="探索光路、波片扫描与 Bell 纠缠仿真。",
                    max_steps=999,
                    component_budget={t.value: 20 for t in ComponentType},
                    max_total_components=64,
                    hide_exact_probs=False,
                ),
                seed=self.seed,
                initial_bench=bench.model_copy(deep=True),
                task_prompt="自由实验台模式：可任意放置、移动、调参、扫描与导出配置。",
                ground_truth={"verifier_type": "sandbox"},
                locked_fingerprints=compute_locked_fingerprints(bench),
            )

        self._init_component_ids = {c.id for c in self.bench.components}
        self.last_sim = self.engine.simulate(self.bench, seed=self.seed)
        self._counts_available = False
        return self.observe()

    def _is_sandbox(self) -> bool:
        return self.task is None or self.task.spec.tier == TaskTier.SANDBOX

    def _remaining_component_budget(self) -> dict[str, int]:
        if self.task is None:
            return {}
        budget = dict(self.task.spec.component_budget)
        if not budget:
            return {}
        added: dict[str, int] = {}
        for comp in self.bench.components:
            if comp.id not in self._init_component_ids:
                added[comp.type.value] = added.get(comp.type.value, 0) + 1
        return {k: max(0, v - added.get(k, 0)) for k, v in budget.items()}

    def observe(self) -> Observation:
        """Return strictly sanitized observation (never leaks hidden faults or masked ground truth)."""
        assert self.task is not None
        spec = self.task.spec
        hide = spec.hide_exact_probs

        sanitized_apds: list[APDReadout] = []
        for a in self.last_sim.apds:
            if hide:
                sanitized_apds.append(
                    APDReadout(
                        detector_id=a.detector_id,
                        label=a.label,
                        x=a.x,
                        y=a.y,
                        arm=a.arm,
                        exact_prob=0.0,
                        h_prob=0.0,
                        v_prob=0.0,
                        signal_rate_hz=0.0,
                        pump_leakage_hz=0.0,
                        dark_count_hz=a.dark_count_hz,
                        total_rate_hz=round(a.counts / max(a.integration_time_s, 1e-4), 2) if self._counts_available else 0.0,
                        counts=a.counts if self._counts_available else 0,
                        integration_time_s=a.integration_time_s,
                        visibility_local=0.0,
                        stokes=StokesVector(),
                        jones_re_im=[0.0, 0.0, 0.0, 0.0],
                    )
                )
            else:
                sanitized_apds.append(a.model_copy(deep=True))

        sanitized_coinc: list[CoincidenceEntry] = []
        for c in self.last_sim.coincidences:
            if hide:
                sanitized_coinc.append(
                    CoincidenceEntry(
                        apd_a=c.apd_a,
                        apd_b=c.apd_b,
                        exact_prob=0.0,
                        true_rate_hz=0.0,
                        accidental_rate_hz=0.0,
                        counts=c.counts if self._counts_available else 0,
                    )
                )
            else:
                sanitized_coinc.append(c.model_copy(deep=True))

        geom = self.last_sim
        if hide:
            key = _bench_hash(self.bench)
            if key != getattr(self, "_geometry_hash", None):
                self._public_geometry = self.engine.simulate(self.bench.sanitized(), deterministic_counts=True)
                self._geometry_hash = key
            geom = self._public_geometry
        sanitized_beams = geom.beams
        if hide:
            # Mask polarization color & exact intensity on hidden-state tasks so visual cues cannot leak hidden Bloch state
            sanitized_beams = [
                b.model_copy(
                    update={
                        "pol_label": "SUPER",
                        "intensity": 0.5,
                        "wavelength_nm": 810.0,
                        "coherence": 0.0,
                        "h_fraction": 0.5,
                        "v_fraction": 0.5,
                    }
                )
                for b in geom.beams
            ]

        return Observation(
            episode_id=self.episode_id,
            task_id=spec.task_id,
            tier=spec.tier,
            seed=self.seed,
            step=self.step_count,
            max_steps=spec.max_steps,
            done=self.done,
            bench=self.bench.sanitized(),
            **(
                dict(
                    active_dofs=self.last_sim.active_dofs,
                    multidof=self.last_sim.multidof,
                )
                if not hide
                else {}
            ),
            beams=sanitized_beams,
            dangling_beams=[
                b.model_copy(update={"pol_label": "SUPER", "intensity": 0.5})
                if hide
                else b
                for b in geom.dangling_beams
            ],
            port_accounting={} if hide else dict(self.last_sim.port_accounting),
            hide_exact_probs=hide,
            apds=sanitized_apds,
            coincidences=sanitized_coinc,
            global_visibility=0.0 if hide else self.last_sim.global_visibility,
            pump_suppression_ok=False if hide else self.last_sim.pump_suppression_ok,
            snr_db=0.0 if hide else round(self.last_sim.snr_db, 2),
            warnings=[] if hide else list(self.last_sim.warnings),
            remaining_steps=max(0, spec.max_steps - self.step_count),
            photons_used=self.photons_used,
            max_photon_budget=spec.max_photon_budget,
            integration_used_s=self.integration_used_s,
            max_integration_s=spec.max_integration_s,
            remaining_components=self._remaining_component_budget(),
            last_action_result=dict(self.last_action_result),
            last_scan=self.last_scan,
            last_chsh=self.last_chsh,
            task_prompt=self.task.task_prompt,
            target_metadata=deepcopy(spec.target_metadata),
            state_hash=_bench_hash(self.bench),
        )

    def observe_compact(self) -> dict[str, Any]:
        """Return a token-efficient structured observation tailored for LLM & RL tool-use agents."""
        return compact_observation(self.observe())

    def _component_id(self, requested, kind):
        base = str(requested or f"{kind.value.lower()}_{self.step_count}")
        candidate = base
        suffix = 1
        while self.bench.get_component(candidate) is not None:
            candidate = f"{base}_{suffix}"
            suffix += 1
        return candidate

    def step(self, action: Action | dict[str, Any], *, rejection: str | None = None) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        """Execute one lab action, advance physics, score verifier, and append to trajectory."""
        assert self.task is not None
        if isinstance(action, dict):
            action = Action(**action)

        if self.done and not self._is_sandbox():
            obs = self.observe()
            return obs, 0.0, True, False, {"error": "Episode already finished.", "verification": self.last_verification}

        self.step_count += 1
        spec = self.task.spec
        at = action.action_type
        p = action.params
        step_seed = self.seed + self.step_count * 131
        action_ok = True
        msg = ""
        resimulate = True
        terminal_submit = False

        editing = at in {ActionType.PLACE_COMPONENT, ActionType.SET_PARAM, ActionType.BATCH_EDIT}
        guarded = spec.tier == TaskTier.L5 and editing
        modifies_bench = editing or at in (ActionType.MOVE_COMPONENT, ActionType.REMOVE_COMPONENT, ActionType.ROTATE_COMPONENT)
        previous = self.bench.model_copy(deep=True) if modifies_bench else None
        layout_conflicts = []
        try:
            if rejection:
                raise ValueError(rejection)
            if spec.tier == TaskTier.MULTIDOF and at not in {
                ActionType.SET_PARAM,
                ActionType.BATCH_EDIT,
                ActionType.MEASURE_COUNTS,
                ActionType.MEASURE_COINCIDENCE,
                ActionType.SUBMIT_SOLUTION,
            }:
                raise ValueError(
                    "Use the listed calibration controls or acquire counts."
                )
            if at == ActionType.APPLY_OPTICAL_GRAPH:
                raw = p.get("graph", p.get("graph_json"))
                graph = (
                    OpticalGraph.model_validate_json(raw)
                    if isinstance(raw, str)
                    else OpticalGraph.model_validate(raw)
                )
                layout = compile_physical_layout(graph)
                layout_conflicts = list(layout.conflicts)
                candidate = layout.bench
                if candidate is None:
                    raise ValueError("; ".join(c.message for c in layout_conflicts))
                if not self._is_sandbox():
                    initial = self.task.initial_bench
                    violations = []
                    if (candidate.width, candidate.height) != (initial.width, initial.height) or (
                        graph.breadboard_stock != f"{initial.width}x{initial.height}"
                    ):
                        layout_conflicts.append(
                            LayoutConflict(
                                code="BREADBOARD_STOCK",
                                message="Challenge board size is fixed.",
                                suggestion="Select the challenge board.",
                            )
                        )
                    for c in candidate.components:
                        old = initial.get_component(c.id)
                        if old is None:
                            continue
                        if old.type != c.type:
                            layout_conflicts.append(
                                LayoutConflict(
                                    code="COMPONENT_ID_REUSED",
                                    node_ids=[c.id],
                                    message="Initial component ID has changed device type.",
                                    suggestion="Use a new component ID.",
                                )
                            )
                        c.hidden_params = dict(old.hidden_params)
                        c.locked, c.locked_params = old.locked, list(old.locked_params)
                    self.verifier._check_locked_integrity(self.task, candidate, violations)
                    self.verifier._check_legality_and_geometry(candidate, violations)
                    self.verifier._check_budgets(
                        self.task,
                        candidate,
                        self.step_count,
                        self.photons_used,
                        self.integration_used_s,
                        violations,
                    )
                    layout_conflicts.extend(
                        LayoutConflict(
                            code=v.code,
                            message=v.message,
                            node_ids=[v.component_id] if v.component_id else [],
                            suggestion="Respect the challenge constraints.",
                        )
                        for v in violations
                    )
                if any(c.severity == "error" for c in layout_conflicts):
                    raise ValueError("; ".join(c.message for c in layout_conflicts))
                if spec.tier == TaskTier.L5:
                    check_calibration(candidate, spec.task_id)
                # Complete the simulation before swapping either half of the episode state.
                integration = 0.005 if spec.hide_exact_probs else self.bench.integration_time_s
                candidate.integration_time_s = self.bench.integration_time_s
                candidate.coincidence_window_ns = self.bench.coincidence_window_ns
                candidate.ambient_temp_c = self.bench.ambient_temp_c
                simulation = self.engine.simulate(candidate, seed=step_seed, integration_time_s=integration)
                self.bench, self.last_sim = candidate, simulation
                self._counts_available = False
                resimulate = False
                msg = f"Applied {graph.graph_id} with {len(candidate.components)} logical components."
            elif at == ActionType.PLACE_COMPONENT:
                ctype = ComponentType(str(p["type"]))
                x = int(p["x"])
                y = int(p["y"])
                z = int(p.get("z", 0))
                if not (0 <= x < self.bench.width and 0 <= y < self.bench.height):
                    raise ValueError(f"Position ({x}, {y}) out of breadboard bounds.")
                if any((c.x, c.y, c.z) == (x, y, z) for c in self.bench.components):
                    raise ValueError(f"Cell ({x}, {y}) is already occupied.")
                if not self._is_sandbox():
                    rem = self._remaining_component_budget()
                    if rem.get(ctype.value, 0) <= 0:
                        raise ValueError(f"Component budget exhausted for {ctype.value}.")
                comp_id = self._component_id(p.get("id"), ctype)
                meta = get_component_meta(ctype)
                merged_params = dict(meta.default_params)
                if (spec.task_id.endswith("chiral_dissipation") or spec.task_id == "custom_multiphoton_hom") and ctype == ComponentType.PPKTP:
                    merged_params["spdc_mode"] = "entangled"
                merged_params.update(dict(p.get("params") or {}))
                comp = ComponentSpec(
                    id=comp_id,
                    type=ctype,
                    label=str(p.get("label") or f"{ctype.value} ({x},{y})"),
                    x=x,
                    y=y, z=z,
                    params=merged_params,
                )
                self.bench.components.append(comp)
                msg = f"Placed {ctype.value} '{comp_id}' at ({x}, {y})."

            elif at == ActionType.REMOVE_COMPONENT:
                cid = str(p["component_id"])
                comp = self.bench.get_component(cid)
                if comp is None:
                    raise ValueError(f"Component '{cid}' not found.")
                if comp.locked and not self._is_sandbox():
                    raise ValueError(f"Component '{cid}' is locked and cannot be removed.")
                self.bench.components = [c for c in self.bench.components if c.id != cid]
                msg = f"Removed component '{cid}'."

            elif at == ActionType.MOVE_COMPONENT:
                cid = str(p["component_id"])
                nx, ny = int(p["x"]), int(p["y"])
                comp = self.bench.get_component(cid)
                if comp is None:
                    raise ValueError(f"Component '{cid}' not found.")
                if comp.locked and not self._is_sandbox():
                    raise ValueError(f"Component '{cid}' is locked and cannot be moved.")
                if not (0 <= nx < self.bench.width and 0 <= ny < self.bench.height):
                    raise ValueError(f"Target ({nx}, {ny}) out of bounds.")
                nz = int(p.get("z", comp.z))
                if not -8 <= nz <= 8:
                    raise ValueError("Height outside [-8, 8]")
                if any((c.x, c.y, c.z) == (nx, ny, nz) and c.id != cid for c in self.bench.components):
                    raise ValueError(f"Target ({nx}, {ny}) already occupied.")
                comp.x, comp.y, comp.z = nx, ny, nz
                msg = f"Moved '{cid}' to ({nx}, {ny})."

            elif at == ActionType.SET_PARAM:
                cid = str(p["component_id"])
                comp = self.bench.get_component(cid)
                if comp is None:
                    raise ValueError(f"Component '{cid}' not found.")
                updates = dict(p.get("params") or {})
                if "param" in p and "value" in p:
                    updates[str(p["param"])] = p["value"]
                if not self._is_sandbox() and set(updates).intersection(comp.locked_params):
                    raise ValueError(f"Cannot modify locked parameters on '{cid}'.")
                for k, v in updates.items():
                    # Normalize numeric string enums like displacement_dir
                    if k == "displacement_dir":
                        v = int(v)
                    comp.params[k] = v
                msg = f"Updated '{cid}' params: {updates}."

            elif at == ActionType.ROTATE_COMPONENT:
                cid = str(p["component_id"])
                comp = self.bench.get_component(cid)
                if comp is None:
                    raise ValueError(f"Component '{cid}' not found.")
                if comp.type in (ComponentType.HWP, ComponentType.QWP):
                    if "angle_deg" in comp.locked_params and not self._is_sandbox():
                        raise ValueError(f"Waveplate angle on {cid} is locked.")
                    delta = float(p.get("delta_deg", 15.0))
                    cur = float(comp.params.get("angle_deg", 0.0))
                    comp.params["angle_deg"] = round((cur + delta) % 180.0, 2)
                    msg = f"Rotated '{cid}' to {comp.params['angle_deg']}°."
                elif comp.type == ComponentType.BD:
                    if "displacement_dir" in comp.locked_params and not self._is_sandbox():
                        raise ValueError(f"BD '{cid}' displacement_dir is locked.")
                    cur = int(comp.params.get("displacement_dir", 1))
                    comp.params["displacement_dir"] = -1 if cur >= 0 else 1
                    msg = f"Flipped BD '{cid}' displacement_dir to {comp.params['displacement_dir']}."
                elif comp.type in (ComponentType.MIRROR, ComponentType.PBS, ComponentType.BS, ComponentType.DM):
                    if "orientation" in comp.locked_params and not self._is_sandbox():
                        raise ValueError(f"'{cid}' orientation is locked.")
                    cur = str(comp.params.get("orientation", "/"))
                    comp.params["orientation"] = "\\" if cur == "/" else "/"
                    msg = f"Toggled '{cid}' orientation to '{comp.params['orientation']}'."
                elif comp.type == ComponentType.PPKTP:
                    if "emit_dir" in comp.locked_params and not self._is_sandbox():
                        raise ValueError("Source emit_dir is locked.")
                    order = ["E", "S", "W", "N"]
                    cur = str(comp.params.get("emit_dir", "E"))
                    comp.params["emit_dir"] = order[(order.index(cur) + 1) % 4]
                    msg = f"Rotated source emit_dir to {comp.params['emit_dir']}."
                else:
                    msg = f"Component '{cid}' ({comp.type.value}) has no rotation toggle."

            elif at == ActionType.BATCH_EDIT:
                ops = list(p.get("operations") or p.get("ops") or [])
                if not ops:
                    raise ValueError("batch_edit requires a non-empty 'operations' list.")
                snapshot = self.bench.model_copy(deep=True)
                applied = 0
                try:
                    for idx, op in enumerate(ops):
                        kind = str(op.get("op") or op.get("action_type") or "").lower()
                        if kind in ("place", "place_component"):
                            ctype = ComponentType(str(op["type"]))
                            x, y = int(op["x"]), int(op["y"])
                            z = int(op.get("z", 0))
                            if not (0 <= x < self.bench.width and 0 <= y < self.bench.height):
                                raise ValueError(f"op[{idx}] place ({x},{y}) out of breadboard bounds.")
                            if any((c.x, c.y, c.z) == (x, y, z) for c in self.bench.components):
                                raise ValueError(f"op[{idx}] cell ({x},{y}) already occupied.")
                            if not self._is_sandbox():
                                rem = self._remaining_component_budget()
                                if rem.get(ctype.value, 0) <= 0:
                                    raise ValueError(f"op[{idx}] component budget exhausted for {ctype.value}.")
                            comp_id = self._component_id(op.get("id"), ctype)
                            meta = get_component_meta(ctype)
                            merged = dict(meta.default_params)
                            if (spec.task_id.endswith("chiral_dissipation") or spec.task_id == "custom_multiphoton_hom") and ctype == ComponentType.PPKTP:
                                merged["spdc_mode"] = "entangled"
                            merged.update(dict(op.get("params") or {}))
                            self.bench.components.append(
                                ComponentSpec(
                                    id=comp_id,
                                    type=ctype,
                                    label=str(op.get("label") or f"{ctype.value} ({x},{y})"),
                                    x=x,
                                    y=y, z=z,
                                    params=merged,
                                )
                            )
                        elif kind in ("set_param", "set"):
                            cid = str(op["component_id"])
                            comp = self.bench.get_component(cid)
                            if comp is None:
                                raise ValueError(f"op[{idx}] component '{cid}' not found.")
                            updates = dict(op.get("params") or {})
                            if "param" in op and "value" in op:
                                updates[str(op["param"])] = op["value"]
                            for k, v in updates.items():
                                if (k in comp.locked_params) and not self._is_sandbox():
                                    raise ValueError(f"op[{idx}] param '{k}' on locked component '{cid}' cannot be modified.")
                                if k == "displacement_dir":
                                    v = int(v)
                                comp.params[k] = v
                        elif kind in ("move", "move_component"):
                            cid = str(op["component_id"])
                            nx, ny = int(op["x"]), int(op["y"])
                            comp = self.bench.get_component(cid)
                            if comp is None:
                                raise ValueError(f"op[{idx}] component '{cid}' not found.")
                            if comp.locked and not self._is_sandbox():
                                raise ValueError(f"op[{idx}] component '{cid}' is locked.")
                            if not (0 <= nx < self.bench.width and 0 <= ny < self.bench.height):
                                raise ValueError(f"op[{idx}] target ({nx},{ny}) out of bounds.")
                            nz = int(op.get("z", comp.z))
                            if not -8 <= nz <= 8:
                                raise ValueError("Height outside [-8, 8]")
                            if any((c.x, c.y, c.z) == (nx, ny, nz) and c.id != cid for c in self.bench.components):
                                raise ValueError(f"op[{idx}] target ({nx},{ny}) already occupied.")
                            comp.x, comp.y, comp.z = nx, ny, nz
                        elif kind in ("remove", "remove_component"):
                            cid = str(op["component_id"])
                            comp = self.bench.get_component(cid)
                            if comp is None:
                                raise ValueError(f"op[{idx}] component '{cid}' not found.")
                            if comp.locked and not self._is_sandbox():
                                raise ValueError(f"op[{idx}] component '{cid}' is locked.")
                            self.bench.components = [c for c in self.bench.components if c.id != cid]
                        else:
                            raise ValueError(f"op[{idx}] unsupported batch op '{kind}'.")
                        applied += 1
                    msg = f"Atomically applied {applied} bench edit operations."
                except Exception:
                    # Atomic rollback so bench never ends up half-mutated
                    self.bench = snapshot
                    raise

            elif at == ActionType.DIAGNOSE_BENCH:
                from liangguang.physics.manufacturability import diagnose_bench_manufacturability

                diag = diagnose_bench_manufacturability(self.bench.sanitized(), self.engine, compact=True)
                resimulate = False
                msg = (
                    f"Manufacturability verdict={diag['summary']['verdict']} "
                    f"(score={diag['summary']['manufacturability_score']:.2f}, "
                    f"ΔOPL={diag['summary']['max_opl_mismatch_um']} μm, "
                    f"collisions={diag['summary']['mount_collision_count']})."
                )
                self._last_diagnostics = diag

            elif at in (ActionType.MEASURE_COUNTS, ActionType.MEASURE_COINCIDENCE):
                int_t = float(p.get("integration_time_s", self.bench.integration_time_s))
                int_t = max(0.01, min(10.0, int_t))
                if spec.max_integration_s > 0 and (self.integration_used_s + int_t > spec.max_integration_s + 1e-6):
                    raise ValueError(
                        f"Requested integration {int_t}s exceeds remaining budget "
                        f"({max(0.0, spec.max_integration_s - self.integration_used_s):.3f}s)."
                    )
                self.last_sim = self.engine.simulate(self.bench, seed=step_seed, integration_time_s=int_t)
                self._counts_available = True
                counts_step = sum(a.counts for a in self.last_sim.apds)
                self.photons_used += counts_step
                self.integration_used_s += int_t
                resimulate = False
                msg = f"Measured APD counts over {int_t:.3f}s (total counts={counts_step})."

            elif at == ActionType.SCAN_WAVEPLATE:
                cid = str(p["component_id"])
                num_pts = max(5, min(91, int(p.get("num_points", 37))))
                int_t = float(p.get("integration_time_s", 0.05 if spec.hide_exact_probs else 0.5))
                if not 0.0001 <= int_t <= 10:
                    raise ValueError("Invalid scan integration time.")
                total_scan_t = int_t * num_pts
                if spec.max_integration_s > 0:
                    if self.integration_used_s + total_scan_t > spec.max_integration_s + 1e-6:
                        raise ValueError(
                            f"Scan requires {total_scan_t:.2f}s integration, exceeding remaining budget."
                        )
                scan = run_waveplate_scan(
                    self.engine,
                    self.bench,
                    cid,
                    num_points=num_pts,
                    seed=step_seed,
                    integration_time_s=int_t,
                )
                self.integration_used_s += total_scan_t
                if spec.hide_exact_probs:
                    # Mask exact probabilities in scan if hidden-state task
                    for pt in scan.points:
                        pt.detector_probs = {}
                        pt.coincidence_rate_hz = 0.0
                    scan.visibility_by_detector = {}
                self.last_scan = scan
                self.scan_count += 1
                self.photons_used += sum(sum(pt.detector_counts.values()) for pt in scan.points)
                msg = f"Completed 0°–180° waveplate scan on '{cid}' ({len(scan.points)} points)."

            elif at == ActionType.MEASURE_CHSH:
                hwp_a = str(p.get("hwp_a_id") or "hwp_a")
                hwp_b = str(p.get("hwp_b_id") or "hwp_b")
                int_t = float(p.get("integration_time_s", 0.35 if spec.hide_exact_probs else 0.5))
                if not 0.0001 <= int_t <= 10:
                    raise ValueError("Invalid CHSH integration time.")
                total_t = 4.0 * int_t
                if spec.max_integration_s > 0 and (self.integration_used_s + total_t > spec.max_integration_s + 1e-6):
                    raise ValueError(f"CHSH 4-setting measurement requires {total_t:.2f}s, exceeding remaining budget.")
                chsh = evaluate_chsh_experiment(
                    self.engine,
                    self.bench,
                    hwp_a,
                    hwp_b,
                    a_deg=float(p.get("a_deg", 0.0)),
                    a_prime_deg=float(p.get("a_prime_deg", 22.5)),
                    b_deg=float(p.get("b_deg", 11.25)),
                    b_prime_deg=float(p.get("b_prime_deg", 33.75)),
                    integration_time_s=int_t,
                    seed=step_seed,
                )
                if spec.hide_exact_probs:
                    chsh.s_exact = 0.0
                self.last_chsh = chsh
                self.integration_used_s += total_t
                self.photons_used += chsh.sampled_singles
                msg = f"Measured 4-setting CHSH S = {chsh.s_measured:.4f} ± {chsh.s_stderr:.4f}."

            elif at == ActionType.SUBMIT_TOMOGRAPHY:
                self.submitted_payload = {
                    "rho_re": p["rho_re"],
                    "rho_im": p["rho_im"],
                }
                terminal_submit = True
                msg = "Submitted reconstructed 2×2 density matrix for RLVR verification."

            elif at == ActionType.SUBMIT_ESTIMATE:
                val = p.get("phase_deg", p.get("value"))
                if val is None:
                    raise ValueError("submit_estimate requires 'phase_deg' or 'value'.")
                self.submitted_payload = {"phase_deg": float(val)}
                terminal_submit = True
                msg = f"Submitted parameter estimate: {float(val):.3f}°."

            elif at == ActionType.SUBMIT_CHSH:
                self.submitted_payload = {
                    "s_estimate": float(p["s_estimate"]),
                    "is_entangled": bool(p["is_entangled"]),
                }
                terminal_submit = True
                msg = f"Submitted CHSH estimate S={float(p['s_estimate']):.4f}, entangled={bool(p['is_entangled'])}."

            elif at == ActionType.SUBMIT_SOLUTION:
                if "rho_re" in p and "rho_im" in p:
                    self.submitted_payload = {"rho_re": p["rho_re"], "rho_im": p["rho_im"]}
                elif "phase_deg" in p:
                    self.submitted_payload = {"phase_deg": float(p["phase_deg"])}
                elif "s_estimate" in p:
                    self.submitted_payload = {
                        "s_estimate": float(p["s_estimate"]),
                        "is_entangled": bool(p.get("is_entangled", float(p["s_estimate"]) > 2.0)),
                    }
                terminal_submit = True
                msg = "Submitted optical bench solution for RLVR verification."

            if spec.tier == TaskTier.MULTIDOF:
                from liangguang.tasks.multidof_tasks import check_controls

                check_controls(
                    self.task.initial_bench,
                    self.bench,
                    spec.target_metadata["controls"],
                )
            if guarded:
                check_calibration(self.bench, spec.task_id)
                if len(self.bench.components)>spec.max_total_components:
                    raise ValueError("Total component budget exhausted.")
                simulation = self.engine.simulate(self.bench,seed=step_seed)
                self.last_sim = simulation
                self._counts_available = False
                resimulate = False
        except Exception as exc:
            if previous is not None:
                self.bench = previous
            action_ok = False
            msg = str(exc)
            if at == ActionType.APPLY_OPTICAL_GRAPH:
                resimulate = False
                if not layout_conflicts:
                    layout_conflicts.append(LayoutConflict(code="INVALID_GRAPH", message=msg,
                                                           suggestion="Check the graph schema and device parameters."))

        if resimulate:
            self._counts_available = False
            # In hide_exact_probs tasks, only update beam geometry on manipulation actions without giving free high-count readouts
            sim_t = 0.005 if (spec.hide_exact_probs and at not in (ActionType.MEASURE_COUNTS, ActionType.MEASURE_COINCIDENCE)) else self.bench.integration_time_s
            try:
                self.last_sim = self.engine.simulate(self.bench, seed=step_seed, integration_time_s=sim_t)
            except (ValueError, KeyError, TypeError, OverflowError) as exc:
                if previous is None:
                    raise
                self.bench = previous
                action_ok = False
                msg = str(exc)

        self.last_action_result = {"ok": action_ok, "action_type": at.value, "message": msg}

        terminated = False
        truncated = False
        reward = 0.0
        verification: VerificationReport | None = None

        if not self._is_sandbox():
            if terminal_submit:
                self.done = True
                verification = self.verify()
                reward = verification.total_reward
                terminated = True
                self.done = True
            elif self.step_count >= spec.max_steps or (spec.max_photon_budget and self.photons_used > spec.max_photon_budget):
                self.done = True
                verification = self.verify()
                reward = verification.total_reward
                truncated = True
                self.done = True
            if not action_ok:
                reward -= 0.02

        self.cumulative_reward += reward
        obs = self.observe()

        # Append canonical trajectory step (silent recorder)
        self.trajectory_steps.append(
            TrajectoryStep(
                step_idx=self.step_count,
                timestamp=_utc_now(),
                state_hash=obs.state_hash,
                thought=action.thought,
                action=action,
                observation_summary={
                    **measurement_summary(obs),
                    "step_reward": reward,
                    "apd_counts": {a.detector_id: a.counts for a in obs.apds},
                    "apd_probs": {a.detector_id: a.exact_prob for a in obs.apds} if not spec.hide_exact_probs else {},
                    "coincidence_readouts": [c.model_dump(exclude={"true_rate_hz", "exact_prob", "accidental_rate_hz"} if spec.hide_exact_probs else set()) for c in obs.coincidences],
                    "coincidences": {f"{c.apd_a}-{c.apd_b}": c.counts for c in obs.coincidences},
                    "visibility": obs.global_visibility,
                    "snr_db": obs.snr_db,
                    "pump_ok": obs.pump_suppression_ok,
                    "photons_used": obs.photons_used,
                    "integration_used_s": obs.integration_used_s,
                    "action_ok": action_ok,
                    "message": msg,
                },
                bench_snapshot=self.bench.sanitized(),
                reward=reward,
                cumulative_reward=self.cumulative_reward,
                verifier=verification,
                done=self.done,
            )
        )

        info: dict[str, Any] = {
            "action_ok": action_ok,
            "message": msg,
            "verification": verification.model_dump() if verification else None,
        }
        if at == ActionType.APPLY_OPTICAL_GRAPH:
            info["layout_conflicts"] = [c.model_dump() for c in layout_conflicts]
        if action_ok and at == ActionType.DIAGNOSE_BENCH and hasattr(self, "_last_diagnostics"):
            info["diagnostics"] = self._last_diagnostics
        return obs, reward, terminated, truncated, info

    def verify(self) -> VerificationReport:
        """Run authoritative zero-hallucination RLVR Verifier against internal physics state."""
        assert self.task is not None
        if self._is_sandbox():
            sim = self.engine.simulate(self.bench, seed=self.seed + 7919, deterministic_counts=True)
            report = VerificationReport(
                task_id=self.task.spec.task_id,
                seed=self.seed,
                passed=sim.energy_conserved and sim.pump_suppression_ok,
                hard_constraints_passed=sim.energy_conserved,
                total_reward=1.0 if (sim.energy_conserved and sim.pump_suppression_ok) else 0.5,
                physics_score=sim.global_visibility,
                efficiency_score=1.0,
                metrics={
                    "total_detected_prob": sim.total_detected_prob,
                    "global_visibility": sim.global_visibility,
                    "snr_db": sim.snr_db,
                    "chsh_exact": sim.chsh_exact,
                    "concurrence": sim.concurrence,
                },
                summary="自由实验台物理守恒校验通过。" if sim.energy_conserved else "能量守恒异常。",
                verification_hash="sandbox",
            )
            self.last_verification = report
            return report

        if self.task.spec.tier == TaskTier.L5 and not self.done:
            raise ValueError("Submit the blind episode before requesting its held-out score.")
        report = self.verifier.verify(
            task=self.task,
            bench=self.bench,
            steps_used=self.step_count,
            photons_used=self.photons_used,
            integration_used_s=self.integration_used_s,
            submitted_payload=self.submitted_payload,
            scan_count=self.scan_count,
        )
        self.last_verification = report
        return report

    def get_trajectory(self) -> EpisodeTrajectory:
        """Export the complete canonical episode trajectory."""
        assert self.task is not None
        final_v = self.last_verification
        return EpisodeTrajectory(
            episode_id=self.episode_id,
            task_id=self.task.spec.task_id,
            tier=self.task.spec.tier,
            seed=self.seed,
            actor_type=self.actor_type,
            model_name=self.model_name,
            created_at=self.created_at,
            updated_at=_utc_now(),
            task_prompt=self.task.task_prompt,
            passed=bool(final_v.passed) if final_v else False,
            target_metadata=dict(self.task.spec.target_metadata),
            final_reward=self.cumulative_reward,
            terminal_reward=final_v.total_reward if final_v else None,
            total_steps=self.step_count,
            photons_used=self.photons_used,
            final_verification=final_v,
            steps=list(self.trajectory_steps),
            metadata={
                "integration_used_s": round(self.integration_used_s, 4),
                "scan_count": self.scan_count,
            },
        )
