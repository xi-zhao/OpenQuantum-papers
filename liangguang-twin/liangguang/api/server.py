"""Production FastAPI Server powering both the Web Optical Bench GUI and remote RLVR APIs."""

from __future__ import annotations

import json
import os
from collections import OrderedDict
from threading import BoundedSemaphore, RLock
from time import monotonic
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, computed_field

from liangguang import __version__
from liangguang.discovery import tracks as discovery
from liangguang.discovery.ledger import FluxReference
from liangguang.discovery.readiness import audit_discovery_readiness, discovery_tracks
from liangguang.paths import data_dir
from liangguang.agents.baselines import create_agent
from liangguang.agents.benchmark import run_benchmark
from liangguang.core.optical_graph import OpticalGraph
from liangguang.discovery.novelty import edges as optical_edges
from liangguang.physics.layout import compiled_payload, dual_blueprint
from liangguang.core.catalog import COMPONENT_CATALOG, CORE_EQUIPMENT_TYPES, MULTIDOF_EQUIPMENT_TYPES
from liangguang.core.types import Action, ActionType, BenchState, ComponentType
from liangguang.env.environment import LiangGuangEnv
from liangguang.env.exploration import DEFAULT_BUDGET, DEFAULT_STEPS, POLAR, list_arenas
from liangguang.env.exploration_sessions import DEFAULT_SERVICE, Busy, ExplorationSessions, Missing, latest_traces
from liangguang.physics.experiment_design import (
    inverse_design_bench,
    list_sweepable_parameters,
    run_2d_parameter_sweep,
)
from liangguang.physics.gaussian_3d import trace_3d_gaussian_bench
from liangguang.physics.lab_engineering import (
    LAB_HARDWARE_PROFILES,
    apply_lab_hardware_profile,
    format_alignment_guide_markdown,
    generate_alignment_guide,
)
from liangguang.physics.manufacturability import (
    diagnose_bench_manufacturability,
    generate_blueprint_svg,
)
from liangguang.physics.paper_templates import is_paper_template, list_paper_templates
from liangguang.physics.multiphoton_hom import (
    boson_sampling_distribution,
    fourier_unitary,
    haar_random_unitary,
    simulate_hom_jsa,
)
from liangguang.physics.oam import (
    simulate_oam_cglmp_entanglement,
    simulate_oam_qplate_walk,
)
from liangguang.physics.presets import PRESETS, build_preset
from liangguang.physics.quantum_switch import (
    simulate_causal_bell_switch,
    simulate_contextuality_nonlocality_tradeoff,
    simulate_photonic_quantum_switch_battery,
)
from liangguang.physics.system_id import (
    generate_blind_lab_benchmark,
    parse_lab_csv_to_settings,
    split_lab_settings,
    run_per_component_system_id,
)
from liangguang.tasks.custom import CustomDesignTask, CustomDesignSpec, diagnose_custom_spec_feasibility, Family, sample_procedural_design_task
from liangguang.tasks.curriculum import TASK_REGISTRY, list_task_specs
from liangguang.physics.continuous_ray import ContinuousBench, RayRequest, run_continuous_ray
from liangguang.physics import dof_analysis as dof
from liangguang.tasks.multidof_tasks import MULTIDOF_TASK_REGISTRY
from liangguang.tasks.frontier import FRONTIER_TASK_REGISTRY
from liangguang.trajectories.exporter import (
    export_dpo_jsonl,
    export_grpo_jsonl,
    export_raw_jsonl,
    export_sft_jsonl,
)
from liangguang.trajectories.store import TrajectoryStore, append_history
from liangguang.trajectories.workspace_store import SharedWorkspaceStore
from liangguang.validation.level3_sim2real import calibrate_from_lab_distribution
from liangguang.validation.runner import generate_markdown_report, run_full_validation


class CustomSampleRequest(BaseModel):
    family: Family
    seed: int = 42
    holdout_topology: bool = False


class SampledDesignSpec(CustomDesignSpec):
    @computed_field
    @property
    def feasibility(self) -> dict[str, Any]:
        return diagnose_custom_spec_feasibility(self)


class CreateSessionRequest(BaseModel):
    custom_spec: CustomDesignSpec | None = None
    strict_feasibility: bool = False
    bench_size: tuple[int, int] | None = None
    task_id: str | None = None
    preset_id: str | None = None
    seed: int = 42
    actor_type: str = "human"
    model_name: str = "human-physicist"


class StepRequest(BaseModel):
    action_type: ActionType
    params: dict[str, Any] = Field(default_factory=dict)
    thought: str = ""


class FockRequest(BaseModel):
    n_photons: int | None = Field(default=None, ge=2, le=4)


class OAMRequest(BaseModel):
    grid_size: int = Field(default=36, ge=8, le=256)
    initial_l: int = Field(default=0, ge=-128, le=128)


class LindbladRequest(BaseModel):
    direction: Literal["CW", "CCW"] = "CW"
    total_time: float | None = Field(default=None, ge=0, le=1e4)
    initial_rho: Literal["HV", "mixed"] | list[list[float]] | dict[str, list[list[float]]] = "HV"


class ImportBenchRequest(BaseModel):
    bench: BenchState


class DiscoveryRunRequest(BaseModel, extra="forbid"):
    track: Literal["all", "track1_drift_4port_polarimetry", "track2a_correlated_drift_phase_sensing"] = "all"
    seeds: list[int] = Field(default=[42, 101], min_length=1, max_length=4)
    max_evals: int = Field(default=32, ge=1, le=32)


class DiscoveryAuditRequest(BaseModel, extra="forbid"):
    bench: BenchState | None = None
    session_id: str | None = None
    incident_trials: int | None = Field(default=None, ge=0, strict=True)
    flux_reference: FluxReference | None = None


_discovery_run_lock = BoundedSemaphore(1)


class PaperBenchmarkRequest(BaseModel):
    solvers: list[Literal["random_blind", "structured_blind", "llm"]] = Field(
        default=["random_blind", "structured_blind"], min_length=1, max_length=3)
    seeds: list[int] = Field(default=[42, 101], min_length=1, max_length=8)
    llm_model: str = Field(default="gpt-4o", max_length=128)
    llm_timeout_s: float = Field(default=60, gt=0, le=120)


class FrontierBenchmarkRequest(BaseModel):
    tasks: list[str] = Field(default_factory=lambda: ["l5_bian_sic_povm","l5_gao_yang_lee_mzi"], min_length=1,max_length=6)
    seeds: list[int] = Field(default_factory=lambda: [42,101], min_length=1,max_length=32)


class BenchmarkRequest(BaseModel):
    task_ids: list[str] | None = None
    seeds: list[int] = Field(default_factory=lambda: [42, 101])
    agent_names: list[str] = Field(default_factory=lambda: ["random", "heuristic", "expert"])
    max_workers: int = 4
    save_trajectories: bool = True


class AutoSolveRequest(BaseModel):
    agent_name: str = "expert"


class ApplyHardwareProfileRequest(BaseModel):
    profile_id: str = "xue_csrc_bd"
    seed: int = 42


class CalibrateLabRequest(BaseModel):
    bench: BenchState
    measured_probs: dict[str, float]


class Gaussian3DRequest(BaseModel):
    preset_id: str | None = "quantum_walk_3step"
    bench: BenchState | None = None
    initial_waist_um: float = 28.0
    ambient_delta_temp_c: float = 0.0
    lens_tilt_deg: float = 0.0
    fc_offset_um: float = 0.0
    coupler_f_mm: float | None = None
    thorlabs_lens_part: str | None = None


class SettingRequest(BaseModel):
    setting_id: str


class HomRequest(BaseModel):
    crystal_length_mm: float = 15.0
    pump_fwhm_nm: float = 0.8
    filter_s_fwhm_nm: float = 3.0
    filter_i_fwhm_nm: float = 3.0
    filter_detune_nm: float = 0.0
    bs_reflectivity: float = 0.5
    pol_angle_diff_deg: float = 0.0
    temporal_compensation: bool = True
    delay_range_fs: float = 1200.0
    n_delay_points: int = 81


class BosonSamplingRequest(BaseModel):
    network: str = "haar_5_3ph"  # fourier_3 | fourier_4 | haar_4_3ph | haar_5_3ph | haar_6_3ph | haar_7_5ph | haar_8_6ph
    indistinguishability: float = 1.0
    g2: float = 0.0
    seed: int = 2013
    only_collision_free: bool = False


class OamWalkRequest(BaseModel):
    steps: int = 6
    q: float = 0.5
    delta_deg: float = 180.0
    coin_qwp_deg: float = 0.0
    coin_hwp_deg: float = 0.0
    init_pol: str = "H"
    init_l: int = 0
    prop_z_mm: float = 0.0


class OamCglmpRequest(BaseModel):
    dim: int = 3
    spiral_bandwidth_sigma: float = 2.6
    visibility: float = 0.985
    optimize_procrustean: bool = False
    prop_z_mm: float = 0.0


class BlindCalibrationRequest(BaseModel):
    seed: int = 2026


class QuantumSwitchBatteryRequest(BaseModel):
    depol_p: float = 0.75
    switch_visibility: float = 0.99


class CausalBellRequest(BaseModel):
    visibility: float = Field(0.985, ge=0, le=1)
    target_error: float = Field(0.015, ge=0, le=1)


class ContextualityTradeoffRequest(BaseModel):
    theta_deg: float = 45.0
    visibility: float = 0.99


class Sweep2DRequest(BaseModel):
    comp_x_id: str
    param_x: str
    comp_y_id: str
    param_y: str
    x_min: float | None = None
    x_max: float | None = None
    y_min: float | None = None
    y_max: float | None = None
    grid_size: int = 11
    metric: str = "contrast_top2"


class InverseDesignRequest(BaseModel):
    goal_type: str = "apd_distribution"  # single_qubit_state | apd_distribution | max_contrast
    target_distribution: list[float] | None = None
    target_state: str | None = None
    target_bloch: list[float] | None = None
    robust_sigma_deg: float = 0.35
    apply: bool = False


class SaveWorkspaceDesignRequest(BaseModel):
    session_id: str | None = None
    bench: BenchState | None = None
    name: str
    description: str = ""
    created_by: str = "human"
    model_name: str = "human-physicist"
    source_paper_id: str | None = None
    tags: list[str] = Field(default_factory=list)
    notes: str = ""


class SystemIdCalibrationRequest(BaseModel):
    preset_id: str = "quantum_walk_3step"
    bench: BenchState | None = None
    csv_text: str | None = None
    calibration_settings: list[dict[str, Any]] | None = None
    holdout_settings: list[dict[str, Any]] | None = None
    fit_retardance: bool = True
    fit_bd_phase: bool = True
    fit_bd_trans: bool = True
    fit_apd_eff: bool = True
    fixed_params: list[str] | None = None
    constraints: dict[str, str] | None = None
    reg_weight: float = Field(0.35, ge=0, allow_inf_nan=False)
    max_nfev: int = Field(35, ge=1, le=80)


class ExplorationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    arena_id: str = POLAR
    seed: int = Field(default=42, ge=0, lt=2**63)
    max_steps: int = Field(default=DEFAULT_STEPS, ge=1, le=128)
    photon_budget: int = Field(default=DEFAULT_BUDGET, ge=1, le=2_000_000)


def _simulation_meta(env):
    if env.task.spec.hide_exact_probs:
        return {}
    fields = {"spdc_mode", "total_detected_prob", "energy_conserved", "concurrence",
              "chsh_exact", "bell_fidelity_psi_minus", "purity"}
    if env.last_sim.multidof:
        fields.update(("active_dofs","multidof"))
    return env.last_sim.model_dump(include=fields)


def create_app(trajectory_dir: str | Path | None = None, frontend_dist: str | Path | None = None) -> FastAPI:
    app = FastAPI(
        title="量光孪生 · LiangGuang Twin RLVR API",
        version=__version__,
        description="Free-space Quantum Optics Digital Twin, Deterministic RLVR Verifier, and Trajectory Pipeline",
    )

    exploration = DEFAULT_SERVICE if trajectory_dir is None else ExplorationSessions()

    def explore(call, *args, **kwargs):
        try:
            return call(*args, **kwargs)
        except Missing as exc:
            raise HTTPException(404, str(exc)) from exc
        except Busy as exc:
            raise HTTPException(409, str(exc)) from exc
        except (ValueError, TypeError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/exploration/arenas")
    def exploration_arenas(include_multidof: bool = False):
        return list_arenas(include_multidof=include_multidof)

    @app.get("/api/exploration/sessions")
    def exploration_sessions():
        return exploration.summaries()

    @app.post("/api/exploration/sessions")
    def exploration_start(config: ExplorationConfig, compact: bool = False):
        return explore(exploration.create, compact=compact, **config.model_dump())

    @app.get("/api/exploration/sessions/{sid}")
    def exploration_get(sid: str, compact: bool | None = None):
        return explore(exploration.get, sid, compact)

    @app.post("/api/exploration/sessions/{sid}/step")
    def exploration_step(sid: str, action: dict, compact: bool = False):
        return explore(exploration.step, sid, action, compact)

    @app.post("/api/exploration/sessions/{sid}/run-demo")
    def exploration_demo(sid: str):
        return explore(exploration.demo, sid)

    @app.get("/api/exploration/traces/latest")
    def exploration_reference_traces():
        return explore(latest_traces)

    @app.delete("/api/exploration/sessions/{sid}")
    def exploration_delete(sid: str):
        return explore(exploration.delete, sid)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    package = Path(__file__).resolve().parents[1]
    bundled = package / "_bundled"
    source = package.parent
    benchmark_resources = Path(os.environ.get("LIANGGUANG_BUNDLED_BENCHMARKS_DIR", bundled / "benchmarks"))
    trajectory_dir = Path(trajectory_dir) if trajectory_dir is not None else data_dir() / "trajectories"
    store = TrajectoryStore(trajectory_dir)
    workspaces = SharedWorkspaceStore(Path(trajectory_dir).parent / "workspaces")
    sessions: OrderedDict[str, tuple[LiangGuangEnv, float]] = OrderedDict()
    session_lock = RLock()
    bench_history_file = trajectory_dir.parent / "benchmarks" / "history.json"

    def expire_idle_sessions():
        cutoff = monotonic() - 3600
        while sessions and next(iter(sessions.values()))[1] < cutoff:
            sessions.popitem(last=False)

    def forbid_blind_access():
        with session_lock:
            expire_idle_sessions()
            if any(env.task.spec.blind_mode and not env.done for env, _ in sessions.values()):
                raise HTTPException(403, "Unavailable during an active blind episode.")

    def register(env: LiangGuangEnv):
        with session_lock:
            expire_idle_sessions()
            if len(sessions) >= 128:
                oldest = next((key for key, (item, _) in sessions.items() if item.done), None)
                if oldest is None:
                    oldest = next((key for key, (item, _) in sessions.items() if not item.task.spec.blind_mode), None)
                if oldest is None:
                    raise HTTPException(409, "Close a session before opening another.")
                del sessions[oldest]
            sessions[env.episode_id] = (env, monotonic())

    def get_env(session_id: str) -> LiangGuangEnv:
        with session_lock:
            expire_idle_sessions()
            if session_id not in sessions:
                raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
            env, _ = sessions[session_id]
            sessions[session_id] = (env, monotonic())
            sessions.move_to_end(session_id)
            return env

    @app.delete("/api/sessions/{session_id}")
    def close_session(session_id: str):
        with session_lock:
            get_env(session_id)
            del sessions[session_id]
        return {"closed": session_id}

    @app.get("/api/dof/capabilities")
    def dof_capabilities():
        return dof.capabilities()

    @app.get("/api/hardware-catalog")
    def hardware_catalog():
        from liangguang.physics.hardware_specs import HARDWARE_CATALOG

        return {k.value: v for k, v in HARDWARE_CATALOG.items()}

    @app.get("/api/calibration/multidof/datasets")
    def list_multidof_calibration_datasets():
        from liangguang.physics.multidof_calibration import list_multidof_published_datasets

        return list_multidof_published_datasets()

    @app.post("/api/calibration/multidof")
    def run_multidof_published_calibration(dataset_id: str | None = Query(None)):
        from liangguang.physics.multidof_calibration import run_multidof_calibration

        try:
            return run_multidof_calibration(dataset_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/inventor/targets")
    def get_inventor_targets():
        from liangguang.discovery.inventor import list_invention_targets

        return list_invention_targets()

    @app.post("/api/inventor/run")
    def run_experiment_inventor(req: dict[str, Any]):
        from liangguang.discovery.inventor import InventionSpec, invent_experiment

        try:
            spec = InventionSpec.model_validate(req)
            return invent_experiment(spec)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/physics/multidof")
    def simulate_multidof(req: dof.MultiExperiment):
        return explore(dof.experiment, req)

    @app.post("/api/physics/cv-gaussian")
    def analyze_gaussian(req: dof.CVRequest):
        return explore(dof.gaussian, req)

    @app.post("/api/physics/photon-number")
    def analyze_photon_number(req: dof.PhotonRequest):
        return explore(dof.photon, req)

    @app.post("/api/physics/feedforward")
    def analyze_feedforward(req: dof.FeedForwardRequest):
        return explore(dof.feedforward_analysis, req)

    @app.post("/api/physics/nongaussian-cv")
    def analyze_nongaussian_cv(req: dof.NonGaussianCVRequest):
        return explore(dof.nongaussian_cv_analysis, req)

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "active_sessions": len(sessions),
            "equipment_count": len(COMPONENT_CATALOG),
            "core_equipment_count": len(CORE_EQUIPMENT_TYPES),
            "multidof_equipment_count": len(MULTIDOF_EQUIPMENT_TYPES),
            "tasks_count": len(TASK_REGISTRY),
            "frontier_tasks_count": len(FRONTIER_TASK_REGISTRY),
            "multidof_tasks_count": len(MULTIDOF_TASK_REGISTRY),
            "all_tasks_count": len(TASK_REGISTRY)
            + len(FRONTIER_TASK_REGISTRY)
            + len(MULTIDOF_TASK_REGISTRY),
            "total_tasks_count": len(TASK_REGISTRY) + len(FRONTIER_TASK_REGISTRY),
            "trajectory_stats": store.cached_stats(),
        }

    @app.post("/api/optical-graph/compile")
    def compile_graph(graph: OpticalGraph, board_size_mm: list[float] | None = Query(None)) -> dict[str, Any]:
        forbid_blind_access()
        try:
            return compiled_payload(graph, board_size_mm=board_size_mm)
        except (ValueError, TypeError, OverflowError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/sessions/{session_id}/run-sheet")
    def session_run_sheet(session_id: str, format: Literal["json", "md", "html"] = "json"):
        from liangguang.physics.run_sheet import compile_experiment_run_sheet, render_run_sheet

        env = get_env(session_id)
        if not env._is_sandbox():
            raise HTTPException(403, "Run sheets require a sandbox session.")
        sheet = compile_experiment_run_sheet(env.bench)
        if format == "json":
            return sheet
        return Response(
            render_run_sheet(sheet, format), media_type="text/html" if format == "html" else "text/markdown"
        )

    @app.post("/api/sessions/{session_id}/select-setting")
    def session_select_setting(session_id: str, req: SettingRequest):
        from liangguang.physics.engine import QuantumOpticsEngine
        from liangguang.physics.run_sheet import select_setting

        with session_lock:
            env = get_env(session_id)
            if not env._is_sandbox():
                raise HTTPException(403, "Selecting settings requires a sandbox session.")
            try:
                trial = select_setting(env.bench, req.setting_id)
                sim = QuantumOpticsEngine(intensity_cutoff=0).simulate(
                    trial, seed=env.seed, full_precision=True, deterministic_counts=True
                )
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            env.bench, env.last_sim = trial, sim
            return {
                "session_id": session_id,
                "observation": env.observe().model_dump(),
                "verification": env.verify().model_dump(),
            }

    @app.get("/api/sessions/{session_id}/dual-blueprint")
    def get_dual_blueprint(
        session_id: str,
        theme: str = Query("print", pattern="^(print|dark)$"),
        board_size_mm: list[float] | None = Query(None),
        board_width_mm: float | None = Query(None, gt=0),
        board_height_mm: float | None = Query(None, gt=0),
        tiled: Literal["json", "zip"] | None = None,
    ):
        env = get_env(session_id)
        if board_width_mm is not None or board_height_mm is not None:
            if board_size_mm or board_width_mm is None or board_height_mm is None:
                raise HTTPException(422, "Specify one width and height pair in mm.")
            board_size_mm = [board_width_mm, board_height_mm]
        data = dual_blueprint(
            env.observe().bench,
            env.last_sim if env._is_sandbox() else None,
            theme,
            board_size_mm=board_size_mm,
        )
        if tiled:
            from io import BytesIO
            from zipfile import ZipFile, ZIP_DEFLATED
            from liangguang.physics.layout import PhysicalLayoutResult, render_tiled_physical_mm_pages

            if not data["export_ok"]:
                raise HTTPException(422, data["errors"])
            pages = render_tiled_physical_mm_pages(
                PhysicalLayoutResult.model_validate(data["physical_layout_summary"])
            )
            if tiled == "zip":
                buffer = BytesIO()
                with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
                    for i, page in enumerate(pages, 1):
                        archive.writestr(f"A4-{i:03}.svg", page)
                return Response(
                    buffer.getvalue(),
                    media_type="application/zip",
                    headers={"Content-Disposition": 'attachment; filename="tiled_pages.zip"'},
                )
            data["tiled_pages"] = pages
        if not data["export_ok"]:
            # Older Studio clients always open both panes. Show the same
            # annotated, non-scale logic preview in the second pane.
            from xml.etree import ElementTree as ET

            preview = ET.fromstring(data["schematic_svg"])
            for dimension in ("width", "height"):
                preview.set(dimension, f"{float(preview.get(dimension)) * 25.4 / 96:g}mm")
            preview.set("data-kind", "schematic-preview")
            data["physical_mm_svg"] = ET.tostring(preview, encoding="unicode")
        return data

    @app.get("/api/catalog")
    def get_catalog(tier: Literal["core_13", "multi_dof"] | None = None, dof: str | None = None) -> list[dict[str, Any]]:
        return [meta.model_dump() for meta in COMPONENT_CATALOG.values()
                if (tier is None or tier == meta.tier) and (dof is None or dof in meta.dof_tags)]

    @app.get("/api/presets")
    def get_presets() -> list[dict[str, Any]]:
        return [
            {
                "id": p["id"],
                "name": p["name"],
                "name_en": p["name_en"],
                "description": p["description"],
                "group": "multi_dof" if p["id"].startswith("dof_") else "core",
            }
            for p in PRESETS.values()
        ]

    @app.get("/api/paper-templates")
    def get_paper_templates(session_id: str | None = None) -> list[dict[str, Any]]:
        if session_id:
            get_env(session_id)
        forbid_blind_access()
        return list_paper_templates()

    @app.get("/api/tasks")
    def get_tasks(
        seed: int = 42,
        tier: str | None = None,
        include_frontier: bool = False,
        include_multidof: bool = False,
    ) -> list[dict[str, Any]]:
        specs = list_task_specs(
            seed=seed,
            include_frontier=include_frontier or (tier or "").upper() == "L5",
            include_multidof=include_multidof or (tier or "").upper() == "MULTIDOF",
        )
        if tier:
            specs = [s for s in specs if s.tier.value == tier.upper()]
        return [s.model_dump() for s in specs]

    frontier_path = bench_history_file.with_name("l5_ablation_report.json")
    frontier_files = (
        frontier_path.parent / "runs" / frontier_path.name,
        frontier_path,
        frontier_path.parent / "quick" / frontier_path.name,
        benchmark_resources / frontier_path.name,
        source / "data/benchmarks" / frontier_path.name,
    )

    def public_frontier_report(report):
        keys = ("task_id", "solver_name", "seed", "verification_hash")
        return {
            **{k: v for k, v in report.items() if k != "runs"},
            "design_keys": [
                {k: run[k] for k in keys}
                for run in report.get("runs", [])
                if run["build_ready"]
            ],
        }

    @app.get("/api/frontier/benchmark/latest")
    def latest_frontier():
        for path in frontier_files:
            if path.is_file():
                return public_frontier_report(json.loads(path.read_text()))
        return public_frontier_report({"rows": []})

    @app.get("/api/frontier/benchmark/design")
    def get_frontier_design(
        task_id: str,
        solver_name: str,
        seed: int,
        session_id: str | None = None,
        verification_hash: str | None = None,
    ):
        forbid_blind_access()
        if session_id:
            get_env(session_id)
        for path in frontier_files:
            if path.is_file():
                for run in json.loads(path.read_text()).get("runs", []):
                    if (
                        run["build_ready"]
                        and run["task_id"] == task_id
                        and run["solver_name"] == solver_name
                        and run["seed"] == seed
                        and (
                            verification_hash is None
                            or run["verification_hash"] == verification_hash
                        )
                    ):
                        return {
                            k: run[k]
                            for k in (
                                "task_id",
                                "solver_name",
                                "seed",
                                "verification_hash",
                                "bench",
                                "metrics",
                            )
                        }
        raise HTTPException(404, "Passed benchmark design not found.")

    paper_lock = BoundedSemaphore(1)
    paper_runs = bench_history_file.parent / "runs"

    @app.get("/api/discovery/tracks")
    def get_discovery_tracks():
        return discovery_tracks()

    @app.get("/api/discovery/rehearsal")
    def get_discovery_rehearsal(summary: bool = False):
        forbid_blind_access()
        try:
            report = discovery.read_discovery_rehearsal(paper_runs, summary=summary)
        except FileNotFoundError as exc:
            raise HTTPException(404, "Discovery rehearsal unavailable") from exc
        forbid_blind_access()
        return report

    @app.post("/api/discovery/rehearsal/run")
    def run_discovery(req: DiscoveryRunRequest = DiscoveryRunRequest()):
        forbid_blind_access()
        if not _discovery_run_lock.acquire(blocking=False):
            raise HTTPException(429, "A discovery rehearsal is already running")
        try:
            if paper_runs.resolve() != paper_runs.parent.resolve() / "runs":
                raise ValueError("Discovery output must stay in the configured runs directory")
            report = discovery.run_v2_offline_rehearsal(
                req.seeds, max_evals=req.max_evals, track=req.track, output_dir=paper_runs
            )
            forbid_blind_access()
            return report
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        finally:
            _discovery_run_lock.release()

    @app.post("/api/discovery/audit-inventory")
    def audit_discovery(req: DiscoveryAuditRequest):
        forbid_blind_access()
        if (req.bench is None) == (req.session_id is None):
            raise HTTPException(422, "Supply exactly one bench or session_id")
        bench = req.bench
        if req.session_id is not None:
            env = get_env(req.session_id)
            if not env._is_sandbox():
                raise HTTPException(403, "Discovery audit requires a free bench")
            bench = env.bench.model_copy(deep=True)
        try:
            result = audit_discovery_readiness(bench, incident_trials=req.incident_trials,
                                              flux_reference=req.flux_reference)
            forbid_blind_access()
            return result
        except (ValueError, KeyError, TypeError, StopIteration) as exc:
            raise HTTPException(422, f"Invalid discovery bench or reference: {exc}") from exc

    @app.get("/api/benchmarks/paper-generalization")
    def paper_generalization():
        from liangguang.agents.paper_generalization import read_paper_report
        forbid_blind_access()
        try:
            return read_paper_report(paper_runs)
        except FileNotFoundError as exc:
            raise HTTPException(404, "Paper benchmark report unavailable") from exc

    @app.post("/api/benchmarks/paper-generalization/run")
    def run_paper_generalization(req: PaperBenchmarkRequest = PaperBenchmarkRequest()):
        from liangguang.agents.paper_generalization import run_paper_generalization_benchmark, save_report
        forbid_blind_access()
        if len(req.solvers) * len(req.seeds) * 7 > 84:
            raise HTTPException(422, "Maximum 84 episodes per request")
        if not paper_lock.acquire(blocking=False):
            raise HTTPException(429, "A paper benchmark is already running")
        try:
            report = run_paper_generalization_benchmark(
                req.solvers, req.seeds, dict(model=req.llm_model, timeout_s=req.llm_timeout_s))
            save_report(report, paper_runs)
            return report
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        finally:
            paper_lock.release()

    @app.get("/api/rl/learning-proof")
    def learning_proof():
        path = bench_history_file.with_name("rl_learning_proof.json")
        for candidate in (path.parent / "runs" / path.name, path, benchmark_resources / path.name, source / "data/benchmarks" / path.name):
            if candidate.is_file():
                return json.loads(candidate.read_text())
        return {"experiments": {}, "training": {}}

    @app.post("/api/frontier/benchmark")
    def run_frontier(req: FrontierBenchmarkRequest = FrontierBenchmarkRequest()):
        from liangguang.agents.frontier_benchmark import ALL_FRONTIER, run_frontier_ablation, save_report
        try:
            report = run_frontier_ablation(req.tasks, req.seeds)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        directory = bench_history_file.parent / ("runs" if set(req.tasks) == set(ALL_FRONTIER) else "quick")
        save_report(report, directory)
        return public_frontier_report(report)

    @app.get("/api/frontier/tasks")
    def frontier_tasks():
        return get_tasks(tier="L5", include_frontier=True)

    @app.post("/api/custom-tasks/sample")
    def sample_custom(req: CustomSampleRequest) -> SampledDesignSpec:
        spec = sample_procedural_design_task(**req.model_dump())
        return SampledDesignSpec.model_validate(spec.model_dump())

    @app.post("/api/sessions")
    def create_session(req: CreateSessionRequest) -> dict[str, Any]:
        try:
            diagnostic = diagnose_custom_spec_feasibility(req.custom_spec) if req.custom_spec else None
            if diagnostic and req.strict_feasibility and diagnostic["status"] == "unreachable":
                raise HTTPException(status_code=422, detail=diagnostic)
            env = LiangGuangEnv()
            obs = env.reset(
                bench_size=req.bench_size,
                custom_spec=req.custom_spec,
                task_id=req.task_id,
                preset_id=req.preset_id,
                seed=req.seed,
                actor_type=req.actor_type,
                model_name=req.model_name,
            )
            with session_lock:
                if req.preset_id and is_paper_template(req.preset_id):
                    forbid_blind_access()
                register(env)
            v = None if env.task.spec.hide_exact_probs or env.task.spec.blind_mode else env.verify()
            return {
                **({"feasibility": diagnostic} if diagnostic else {}),
                "session_id": obs.episode_id,
                "observation": obs.model_dump(),
                "verification": v.model_dump() if v else None,
                "simulation_meta": _simulation_meta(env),
            }
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/sessions/{session_id}")
    def get_session(session_id: str) -> dict[str, Any]:
        env = get_env(session_id)
        obs = env.observe()
        return {
            "session_id": session_id,
            "observation": obs.model_dump(),
            "verification": env.last_verification.model_dump() if env.last_verification else None,
            "steps_recorded": len(env.trajectory_steps),
        }

    @app.post("/api/sessions/{session_id}/step")
    def step_session(session_id: str, req: StepRequest) -> dict[str, Any]:
        env = get_env(session_id)
        act = Action(action_type=req.action_type, params=req.params, thought=req.thought)
        obs, reward, terminated, truncated, info = env.step(act)

        # Auto-save trajectory when an RLVR episode finishes
        saved_path = None
        if (terminated or truncated) and not env._is_sandbox():
            traj = env.get_trajectory()
            saved_path = str(store.save(traj))

        # Live preview verification for non-hidden tasks so the UI verifier gauge updates live
        live_v = env.last_verification
        if live_v is None and env.task is not None and not env.task.spec.hide_exact_probs and not env.task.spec.blind_mode:
            live_v = env.verify()

        return {
            "session_id": session_id,
            "observation": obs.model_dump(),
            "reward": reward,
            "terminated": terminated,
            "truncated": truncated,
            "info": info,
            "verification": live_v.model_dump() if live_v else None,
            "trajectory_saved": saved_path is not None,
            "steps_recorded": len(env.trajectory_steps),
            "simulation_meta": _simulation_meta(env),
        }

    @app.post("/api/sessions/{session_id}/verify")
    def verify_session(session_id: str) -> dict[str, Any]:
        env = get_env(session_id)
        if (env.task.spec.hide_exact_probs or env.task.spec.blind_mode) and not env.done:
            raise HTTPException(status_code=403, detail="Submit the blind episode to obtain verification.")
        report = env.verify()
        return report.model_dump()

    @app.post("/api/sessions/{session_id}/save-trajectory")
    def save_session_trajectory(session_id: str) -> dict[str, Any]:
        env = get_env(session_id)
        if (env.task.spec.hide_exact_probs or env.task.spec.blind_mode) and not env.done:
            raise HTTPException(status_code=403, detail="Complete the blind episode before exporting verification.")
        if env.last_verification is None:
            env.verify()
        traj = env.get_trajectory()
        path = store.save(traj)
        return {"saved": True, "episode_id": traj.episode_id, "path": str(path), "steps": traj.total_steps}

    @app.post("/api/sessions/{session_id}/import-bench")
    def import_bench(session_id: str, req: ImportBenchRequest) -> dict[str, Any]:
        env = get_env(session_id)
        if not env._is_sandbox():
            raise HTTPException(status_code=403, detail="Import bench JSON is only permitted in Sandbox mode.")
        env.bench = req.bench.model_copy(deep=True)
        env.last_sim = env.engine.simulate(env.bench, seed=env.seed)
        obs = env.observe()
        return {"session_id": session_id, "observation": obs.model_dump(), "verification": env.verify().model_dump()}

    @app.get("/api/sessions/{session_id}/alignment-guide")
    def session_alignment_guide(session_id: str) -> dict[str, Any]:
        """Generate real optical-table M6 blueprint, coherence budget & alignment tolerance table."""
        env = get_env(session_id)
        # Always compute alignment guidance on sanitized bench so challenge hidden faults aren't leaked
        return generate_alignment_guide(env.bench.sanitized(), engine=env.engine)

    def bench_physics(session_id, solver, request):
        env = get_env(session_id)
        forbid_blind_access()
        if env.task.spec.hide_exact_probs and not env.done:
            raise HTTPException(403, "Exact physics requires a completed episode.")
        try:
            return solver(env.bench.sanitized(), **request.model_dump())
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/sessions/{session_id}/simulate-multiphoton")
    def session_multiphoton(session_id: str, request: FockRequest = FockRequest()):
        from liangguang.physics.multiphoton_bench import simulate_multiphoton_bench

        return bench_physics(session_id, simulate_multiphoton_bench, request)

    @app.post("/api/sessions/{session_id}/simulate-oam-bench")
    def session_oam(session_id: str, request: OAMRequest = OAMRequest()):
        from liangguang.physics.oam_bench import simulate_oam_bench

        return bench_physics(session_id, simulate_oam_bench, request)

    @app.post("/api/sessions/{session_id}/simulate-open-system")
    def session_open_system(session_id: str, request: LindbladRequest = LindbladRequest()):
        from liangguang.physics.open_system_bench import simulate_open_system_bench

        return bench_physics(session_id, simulate_open_system_bench, request)

    @app.get("/api/sessions/{session_id}/gaussian-3d")
    def session_gaussian_3d(
        session_id: str,
        initial_waist_um: float = 28.0,
        ambient_delta_temp_c: float = 0.0,
        lens_tilt_deg: float = 0.0,
        fc_offset_um: float = 0.0,
        coupler_f_mm: float | None = None,
        thorlabs_lens_part: str | None = None,
    ) -> dict[str, Any]:
        """Trace the active bench in full 3D astigmatic Gaussian ABCD space (raytracing Thorlabs lenses + 5 um SMF)."""
        env = get_env(session_id)
        bench = env.bench.sanitized()
        for comp in bench.components:
            if comp.type == ComponentType.LENS and abs(lens_tilt_deg) > 1e-6:
                comp.params["tilt_deg"] = float(lens_tilt_deg)
            if comp.type == ComponentType.FC:
                if abs(fc_offset_um) > 1e-6:
                    comp.params["align_x_um"] = float(fc_offset_um)
                if coupler_f_mm is not None:
                    comp.params["collimator_f_mm"] = float(coupler_f_mm)
        return trace_3d_gaussian_bench(
            bench,
            initial_waist_um=initial_waist_um,
            ambient_delta_temp_c=ambient_delta_temp_c,
            thorlabs_lens_part=thorlabs_lens_part,
        )

    @app.get("/api/sessions/{session_id}/alignment-guide.md")
    def session_alignment_guide_md(session_id: str):
        env = get_env(session_id)
        guide = generate_alignment_guide(env.bench.sanitized(), engine=env.engine)
        md = format_alignment_guide_markdown(guide)
        return PlainTextResponse(
            md,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="LiangGuang_Lab_Alignment_Guide.md"'},
        )

    @app.get("/api/sessions/{session_id}/manufacturability")
    def session_manufacturability(session_id: str, compact: bool = False) -> dict[str, Any]:
        """Full physical manufacturability diagnostics (OPL, collisions, tolerances, 3D clipping, 5-stage build plan)."""
        env = get_env(session_id)
        clean_bench = env.bench.sanitized()
        diag = diagnose_bench_manufacturability(clean_bench, engine=env.engine, compact=compact)
        if not compact:
            diag["sweepable_parameters"] = list_sweepable_parameters(clean_bench)
        return diag

    @app.get("/api/sessions/{session_id}/blueprint.svg")
    def session_blueprint_svg(
        session_id: str,
        theme: str = "print",
        title: str = "量光孪生 · 1:1 M6 光学平台装调工程蓝图",
    ):
        env = get_env(session_id)
        svg = generate_blueprint_svg(env.bench.sanitized(), title=title, theme=theme, engine=env.engine)
        fname = f"LiangGuang_M6_Blueprint_{theme}.svg"
        return Response(
            content=svg,
            media_type="image/svg+xml; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{fname}"'},
        )

    @app.post("/api/sessions/{session_id}/sweep-2d")
    def session_sweep_2d(session_id: str, req: Sweep2DRequest) -> dict[str, Any]:
        env = get_env(session_id)
        if not env._is_sandbox():
            raise HTTPException(status_code=403, detail="This design tool requires a sandbox session.")
        try:
            xr = (req.x_min, req.x_max) if (req.x_min is not None and req.x_max is not None) else None
            yr = (req.y_min, req.y_max) if (req.y_min is not None and req.y_max is not None) else None
            return run_2d_parameter_sweep(
                env.bench.sanitized(),
                comp_x_id=req.comp_x_id,
                param_x=req.param_x,
                comp_y_id=req.comp_y_id,
                param_y=req.param_y,
                x_range=xr,
                y_range=yr,
                grid_size=req.grid_size,
                metric=req.metric,
                engine=env.engine,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/sessions/{session_id}/inverse-design")
    def session_inverse_design(session_id: str, req: InverseDesignRequest) -> dict[str, Any]:
        env = get_env(session_id)
        if not env._is_sandbox():
            raise HTTPException(status_code=403, detail="This design tool requires a sandbox session.")
        try:
            res = inverse_design_bench(
                env.bench.sanitized(),
                goal_type=req.goal_type,
                target_distribution=req.target_distribution,
                target_state=req.target_state,
                target_bloch=req.target_bloch,
                robust_sigma_deg=req.robust_sigma_deg,
                engine=env.engine,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        applied = False
        if req.apply and env._is_sandbox():
            env.bench = BenchState.model_validate(res["optimized_bench"])
            env.last_sim = env.engine.simulate(env.bench, seed=env.seed)
            applied = True
        return {
            **res,
            "applied": applied,
            "observation": env.observe().model_dump() if applied else None,
            "verification": env.verify().model_dump() if applied else None,
        }

    @app.get("/api/workspaces")
    def list_workspaces(created_by: str | None = None, session_id: str | None = None) -> list[dict[str, Any]]:
        if session_id:
            get_env(session_id)
        forbid_blind_access()
        return workspaces.list_summaries(created_by=created_by)

    @app.post("/api/workspaces")
    def save_workspace_design(req: SaveWorkspaceDesignRequest) -> dict[str, Any]:
        if req.session_id:
            env = get_env(req.session_id)
            bench = env.bench.sanitized()
            eng = env.engine
        elif req.bench is not None:
            bench = req.bench.sanitized()
            eng = LiangGuangEnv().engine
        else:
            raise HTTPException(status_code=400, detail="Either session_id or bench is required.")
        diag = diagnose_bench_manufacturability(bench, engine=eng, compact=True)
        sim = eng.simulate(bench, seed=42, deterministic_counts=True)
        item = workspaces.create(
            name=req.name,
            bench=bench,
            description=req.description,
            created_by=req.created_by,
            model_name=req.model_name,
            source_paper_id=req.source_paper_id,
            tags=req.tags,
            manufacturability_summary=diag["summary"],
            simulation_summary={
                "global_visibility": round(sim.global_visibility, 4),
                "total_detected_prob": round(sim.total_detected_prob, 4),
                "chsh_exact": round(sim.chsh_exact, 4),
                "num_apds": len(sim.apds),
            },
            notes=req.notes,
        )
        return item.model_dump()

    @app.post("/api/sessions/{session_id}/load-workspace/{design_id}")
    def load_workspace_into_session(session_id: str, design_id: str) -> dict[str, Any]:
        env = get_env(session_id)
        if not env._is_sandbox():
            raise HTTPException(status_code=403, detail="Loading shared designs is only permitted in Sandbox mode.")
        try:
            item = workspaces.load(design_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        env.bench = item.bench.model_copy(deep=True)
        env.last_sim = env.engine.simulate(env.bench, seed=env.seed)
        obs = env.observe()
        return {
            "session_id": session_id,
            "design": item.model_dump(),
            "observation": obs.model_dump(),
            "verification": env.verify().model_dump(),
            "simulation_meta": _simulation_meta(env),
        }

    @app.delete("/api/workspaces/{design_id}")
    def delete_workspace_design(design_id: str) -> dict[str, Any]:
        ok = workspaces.delete(design_id)
        if not ok:
            raise HTTPException(status_code=404, detail=f"Shared design '{design_id}' not found.")
        return {"deleted": True, "design_id": design_id}

    @app.post("/api/sessions/from-trajectory/{episode_id}")
    def create_session_from_trajectory(episode_id: str, step_idx: int | None = None) -> dict[str, Any]:
        """Open any recorded RL Agent trajectory's optical bench directly in a sandbox session for human inspection & blueprint printing."""
        forbid_blind_access()
        try:
            traj = store.load(episode_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        if not traj.steps:
            raise HTTPException(status_code=400, detail=f"Trajectory '{episode_id}' has no recorded steps.")
        idx = (len(traj.steps) - 1) if step_idx is None else max(0, min(step_idx, len(traj.steps) - 1))
        bench = traj.steps[idx].bench_snapshot.model_copy(deep=True)
        return {
            **sandbox_from_bench(bench, traj.seed, f"from-{traj.model_name}"),
            "source_episode_id": episode_id,
            "source_task_id": traj.task_id,
            "source_model_name": traj.model_name,
        }

    @app.post("/api/exploration/topology")
    def exploration_topology(req: ImportBenchRequest):
        edges = explore(optical_edges, req.bench)
        return [dict(source=edge.src_node, target=edge.dst_node) for edge in edges]

    @app.post("/api/sessions/from-bench")
    def session_from_bench(req: ImportBenchRequest, seed: int = Query(42, ge=0)):
        forbid_blind_access()
        return explore(sandbox_from_bench, req.bench, seed, "exploration-replay")

    def sandbox_from_bench(bench, seed, model_name):
        env = LiangGuangEnv()
        obs = env.reset(sandbox_bench=bench, seed=seed, actor_type="human", model_name=model_name)
        verification = env.verify()
        with session_lock:
            forbid_blind_access()
            register(env)
        return {
            "session_id": env.episode_id,
            "observation": obs.model_dump(),
            "verification": verification.model_dump(),
            "simulation_meta": _simulation_meta(env),
        }

    @app.post("/api/sessions/{session_id}/apply-hardware-profile")
    def session_apply_hardware_profile(session_id: str, req: ApplyHardwareProfileRequest) -> dict[str, Any]:
        """Inject or reset realistic lab hardware tolerances (Sandbox mode only) for Sim-to-Real preview."""
        env = get_env(session_id)
        if not env._is_sandbox():
            raise HTTPException(status_code=403, detail="Hardware tolerance preview is only permitted in Sandbox mode.")
        if req.profile_id not in LAB_HARDWARE_PROFILES:
            raise HTTPException(status_code=400, detail=f"Unknown hardware profile '{req.profile_id}'.")
        # Reset prior tolerance hidden params cleanly before applying selected profile
        clean_bench = env.bench.sanitized()
        env.bench = apply_lab_hardware_profile(clean_bench, req.profile_id, seed=req.seed)
        env.last_sim = env.engine.simulate(env.bench, seed=env.seed)
        obs = env.observe()
        return {
            "session_id": session_id,
            "profile_id": req.profile_id,
            "observation": obs.model_dump(),
            "simulation_meta": _simulation_meta(env),
        }

    @app.post("/api/sessions/{session_id}/auto-solve")
    def auto_solve_session(session_id: str, req: AutoSolveRequest) -> dict[str, Any]:
        """Run a built-in agent (expert / heuristic / random) to completion on the current task session!"""
        env = get_env(session_id)
        if env._is_sandbox():
            raise HTTPException(status_code=400, detail="Auto-solve is only available in RLVR Challenge Mode.")
        assert env.task is not None
        if env.task.spec.blind_mode and req.agent_name.strip().lower() in ("expert","physics-expert","physics-expert-solver"):
            raise HTTPException(status_code=403,detail="Expert demonstrations are disabled for blind tasks.")
        # Reset fresh copy of same task & seed with selected agent
        agent = create_agent(req.agent_name)
        old_env = env
        env = LiangGuangEnv()
        custom = isinstance(old_env.task, CustomDesignTask)
        obs = env.reset(
            custom_spec=old_env.task.design_spec if custom else None,
            task_id=None if custom else old_env.task.spec.task_id,
            seed=old_env.seed,
            actor_type=agent.actor_type,
            model_name=agent.name,
        )
        with session_lock:
            get_env(session_id)
            del sessions[session_id]
            register(env)
        agent.reset(obs)
        while not obs.done:
            action = agent.act(obs)
            obs, _r, term, trunc, _info = env.step(action)
            if term or trunc:
                break
        if env.last_verification is None:
            env.verify()
        traj = env.get_trajectory()
        store.save(traj)
        return {
            "session_id": env.episode_id,
            "episode_id": traj.episode_id,
            "observation": obs.model_dump(),
            "verification": env.last_verification.model_dump() if env.last_verification else None,
            "trajectory": traj.model_dump(),
            "simulation_meta": _simulation_meta(env),
        }

    # ---------- Trajectory & Dataset Pipeline ----------

    @app.get("/api/trajectories")
    def list_trajectories(
        task_id: str | None = None,
        tier: str | None = None,
        actor_type: str | None = None,
        passed: bool | None = None,
    ) -> dict[str, Any]:
        return {
            "stats": store.stats(),
            "items": store.list_summaries(task_id=task_id, tier=tier, actor_type=actor_type, passed=passed),
        }

    @app.get("/api/trajectories/{episode_id}")
    def get_trajectory_detail(episode_id: str) -> dict[str, Any]:
        forbid_blind_access()
        try:
            traj = store.load(episode_id)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail=f"Trajectory '{episode_id}' not found.")
        return traj.model_dump()

    @app.post("/api/trajectories/{episode_id}/simulate-step/{step_idx}")
    def simulate_trajectory_step(episode_id: str, step_idx: int) -> dict[str, Any]:
        """Re-simulate any historical trajectory step on the authoritative physics engine for live GUI replay."""
        forbid_blind_access()
        try:
            traj = store.load(episode_id)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail=f"Trajectory '{episode_id}' not found.")
        if step_idx < 0 or step_idx >= len(traj.steps):
            raise HTTPException(status_code=400, detail="Step index out of range.")
        step_obj = traj.steps[step_idx]
        env = LiangGuangEnv()
        sim = env.engine.simulate(step_obj.bench_snapshot, seed=traj.seed + step_idx * 131, deterministic_counts=True)
        return {
            "step": step_obj.model_dump(),
            "simulation": sim.model_dump(),
        }

    @app.delete("/api/trajectories/{episode_id}")
    def delete_trajectory(episode_id: str) -> dict[str, Any]:
        ok = store.delete(episode_id)
        if not ok:
            raise HTTPException(status_code=404, detail=f"Trajectory '{episode_id}' not found.")
        return {"deleted": True, "episode_id": episode_id}

    @app.get("/api/datasets/export")
    def export_dataset(
        fmt: str = Query("sft", pattern="^(raw|sft|dpo|grpo)$"),
        task_id: str | None = None,
        tier: str | None = None,
        min_reward: float = 0.75,
        min_margin: float = 0.15,
        download: bool = False,
    ):
        forbid_blind_access()
        trajs = store.list_all(task_id=task_id, tier=tier)
        if fmt == "raw":
            content, meta = export_raw_jsonl(trajs)
        elif fmt == "sft":
            content, meta = export_sft_jsonl(trajs, only_passed=True, min_reward=min_reward)
        elif fmt == "dpo":
            content, meta = export_dpo_jsonl(trajs, min_margin=min_margin)
        else:
            content, meta = export_grpo_jsonl(trajs)

        if download:
            return PlainTextResponse(
                content,
                media_type="application/x-ndjson",
                headers={"Content-Disposition": f'attachment; filename="liangguang_{fmt}.jsonl"'},
            )
        preview_lines = content.splitlines()[:5]
        return {
            "meta": meta,
            "preview_lines": preview_lines,
            "byte_size": len(content.encode("utf-8")),
        }

    # ---------- Benchmark Harness ----------

    @app.post("/api/benchmarks/run")
    def api_run_benchmark(req: BenchmarkRequest) -> dict[str, Any]:
        count = len(req.task_ids or TASK_REGISTRY) * len(req.seeds or [42, 101]) * len(req.agent_names or ["random", "heuristic", "expert"])
        if count > 120:
            raise HTTPException(422, "Benchmark exceeds 120 episodes.")
        result = run_benchmark(
            task_ids=req.task_ids,
            seeds=req.seeds,
            agent_names=req.agent_names,
            max_workers=max(1, min(8, req.max_workers)),
            store=store,
            save_trajectories=req.save_trajectories,
        )
        append_history(bench_history_file, result)
        return result

    @app.get("/api/benchmarks/history")
    def api_benchmark_history() -> list[dict[str, Any]]:
        return json.loads(bench_history_file.read_text()) if bench_history_file.is_file() else []

    # ---------- Level 1 & Level 2 Physics Validation ----------
    val_dir = Path(trajectory_dir).parent / "validation"

    def cached_validation():
        report_file = val_dir / "report.json"
        if report_file.exists():
            report = json.loads(report_file.read_text(encoding="utf-8"))
            if "published_exp_mean_gap_pct" in report.get("level3", {}):
                return report
        return None

    @app.get("/api/validation/latest")
    def api_validation_latest() -> dict[str, Any]:
        return cached_validation() or {"available": False, "message": "尚无当前版本验证报告，请运行全量物理验证。"}

    @app.post("/api/validation/run")
    def api_validation_run() -> dict[str, Any]:
        return run_full_validation(output_dir=val_dir)

    @app.post("/api/validation/calibrate")
    def api_validation_calibrate(req: CalibrateLabRequest) -> dict[str, Any]:
        """Partner-lab System-ID endpoint: fit hardware tolerances from uploaded APD probability data."""
        return calibrate_from_lab_distribution(req.bench, req.measured_probs)

    # ---------- Advanced Physics: 3D Gaussian ABCD, HOM/Boson Sampling, High-Dim OAM & Sub-0.3% System-ID ----------

    @app.post("/api/physics/continuous-ray")
    def continuous_ray(req: RayRequest | ContinuousBench):
        try:
            return run_continuous_ray(req if isinstance(req, RayRequest) else RayRequest(bench=req))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/physics/gaussian-3d")
    def api_physics_gaussian_3d(req: Gaussian3DRequest) -> dict[str, Any]:
        bench = req.bench.sanitized() if req.bench is not None else build_preset(req.preset_id or "quantum_walk_3step")
        for comp in bench.components:
            if comp.type == ComponentType.LENS and abs(req.lens_tilt_deg) > 1e-6:
                comp.params["tilt_deg"] = float(req.lens_tilt_deg)
            if comp.type == ComponentType.FC:
                if abs(req.fc_offset_um) > 1e-6:
                    comp.params["align_x_um"] = float(req.fc_offset_um)
                if req.coupler_f_mm is not None:
                    comp.params["collimator_f_mm"] = float(req.coupler_f_mm)
        return trace_3d_gaussian_bench(
            bench,
            initial_waist_um=req.initial_waist_um,
            ambient_delta_temp_c=req.ambient_delta_temp_c,
            thorlabs_lens_part=req.thorlabs_lens_part,
        )

    @app.post("/api/physics/hom")
    def api_physics_hom(req: HomRequest) -> dict[str, Any]:
        return simulate_hom_jsa(
            crystal_length_mm=req.crystal_length_mm,
            pump_fwhm_nm=req.pump_fwhm_nm,
            filter_s_fwhm_nm=req.filter_s_fwhm_nm,
            filter_i_fwhm_nm=req.filter_i_fwhm_nm,
            filter_detune_nm=req.filter_detune_nm,
            bs_reflectivity=req.bs_reflectivity,
            pol_angle_diff_deg=req.pol_angle_diff_deg,
            temporal_compensation=req.temporal_compensation,
            delay_range_fs=req.delay_range_fs,
            n_delay_points=max(21, min(161, req.n_delay_points)),
        )

    @app.post("/api/physics/boson-sampling")
    def api_physics_boson_sampling(req: BosonSamplingRequest) -> dict[str, Any]:
        net = req.network.lower().strip()
        if net == "fourier_3":
            u, in_modes, label = fourier_unitary(3), [0, 1, 2], "3-Photon Fourier F₃ (3×3)"
        elif net == "fourier_4":
            u, in_modes, label = fourier_unitary(4), [0, 1, 2, 3], "4-Photon Fourier F₄ (4×4)"
        elif net == "haar_4_3ph":
            u, in_modes, label = haar_random_unitary(4, seed=req.seed), [0, 1, 2], "3-Photon Haar U(4)"
        elif net == "haar_6_3ph":
            u, in_modes, label = haar_random_unitary(6, seed=req.seed), [0, 1, 2], "3-Photon Haar U(6)"
        elif net == "haar_7_5ph":
            u, in_modes, label = haar_random_unitary(7, seed=req.seed), [0, 1, 2, 3, 4], "5-Photon Haar U(7) (Perceval SLOS)"
        elif net == "haar_8_6ph":
            u, in_modes, label = haar_random_unitary(8, seed=req.seed), [0, 1, 2, 3, 4, 5], "6-Photon Haar U(8) (1,716 态 Perceval SLOS)"
        else:
            u, in_modes, label = haar_random_unitary(5, seed=req.seed), [0, 1, 2], "3-Photon Haar U(5) (Broome 2013)"
        res = boson_sampling_distribution(
            u,
            in_modes,
            indistinguishability=req.indistinguishability,
            g2=req.g2,
            only_collision_free=req.only_collision_free,
        )
        res["network"] = net
        res["network_label"] = label
        return res

    @app.post("/api/physics/oam-walk")
    def api_physics_oam_walk(req: OamWalkRequest) -> dict[str, Any]:
        return simulate_oam_qplate_walk(
            steps=req.steps,
            q=req.q,
            delta_deg=req.delta_deg,
            coin_qwp_deg=req.coin_qwp_deg,
            coin_hwp_deg=req.coin_hwp_deg,
            init_pol=req.init_pol,
            init_l=req.init_l,
            prop_z_mm=req.prop_z_mm,
        )

    @app.post("/api/physics/oam-cglmp")
    def api_physics_oam_cglmp(req: OamCglmpRequest) -> dict[str, Any]:
        return simulate_oam_cglmp_entanglement(
            dim=req.dim,
            spiral_bandwidth_sigma=req.spiral_bandwidth_sigma,
            visibility=req.visibility,
            optimize_procrustean=req.optimize_procrustean,
            prop_z_mm=req.prop_z_mm,
        )

    @app.post("/api/physics/quantum-switch-battery")
    def api_physics_quantum_switch_battery(req: QuantumSwitchBatteryRequest) -> dict[str, Any]:
        return simulate_photonic_quantum_switch_battery(
            depol_p=req.depol_p,
            switch_visibility=req.switch_visibility,
        )

    @app.post("/api/physics/causal-bell")
    def api_physics_causal_bell(req: CausalBellRequest) -> dict[str, Any]:
        return simulate_causal_bell_switch(**req.model_dump())

    @app.post("/api/physics/contextuality-tradeoff")
    def api_physics_contextuality_tradeoff(req: ContextualityTradeoffRequest) -> dict[str, Any]:
        return simulate_contextuality_nonlocality_tradeoff(
            theta_deg=req.theta_deg,
            visibility=req.visibility,
        )

    @app.post("/api/calibration/blind-demo")
    def api_calibration_blind_demo(req: BlindCalibrationRequest) -> dict[str, Any]:
        """Run blind 27-parameter per-component lmfit System-ID demo (sub-0.3% unseen hold-out TVD)."""
        return generate_blind_lab_benchmark(seed=req.seed)

    @app.get("/api/calibration/published-source-data")
    def published_source_data():
        from liangguang.physics.published_source_data import list_published_source_datasets
        return list_published_source_datasets()

    @app.post("/api/calibration/published-source-data/run")
    def run_published_calibration():
        from liangguang.physics.published_source_data import calibrate_against_xue2020_published_exp
        return calibrate_against_xue2020_published_exp()

    @app.post("/api/calibration/system-id")
    def api_calibration_system_id(req: SystemIdCalibrationRequest) -> dict[str, Any]:
        """Fit per-component HWP/QWP/BD/APD parameters from collaborator CSV or JSON counts via lmfit."""
        try:
            bench = req.bench.sanitized() if req.bench is not None else build_preset(req.preset_id)
            det_ids = [c.id for c in bench.components if c.type == ComponentType.APD]
            cal_settings = req.calibration_settings
            if req.csv_text is not None:
                cal_settings = parse_lab_csv_to_settings(req.csv_text, det_ids, valid_component_ids={c.id for c in bench.components})
            if not cal_settings:
                raise HTTPException(status_code=422, detail="Provide either csv_text or calibration_settings.")
            cal_settings, holdout = split_lab_settings(cal_settings, req.holdout_settings)
            result = run_per_component_system_id(
                bench,
                calibration_settings=cal_settings,
                holdout_settings=holdout,
                fit_retardance=req.fit_retardance,
                fit_bd_phase=req.fit_bd_phase,
                fit_bd_trans=req.fit_bd_trans,
                fit_apd_eff=req.fit_apd_eff,
                fixed_params=req.fixed_params,
                constraints=req.constraints,
                reg_weight=req.reg_weight,
                max_nfev=req.max_nfev,
            )
        except (ValueError, KeyError, TypeError, AttributeError, ArithmeticError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if not result["converged"]:
            raise HTTPException(status_code=422, detail={"converged": False, "message": "System-ID 未收敛，请检查组态或增加迭代预算"})
        return result

    @app.get("/api/validation/report.md")
    def api_validation_markdown():
        rep = cached_validation() or run_full_validation(output_dir=val_dir)
        md = generate_markdown_report(rep)
        return PlainTextResponse(
            md,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="LiangGuang_Physics_Validation_Report.md"'},
        )

    # ---------- Static Production Web UI Hosting ----------
    candidates = [frontend_dist, os.environ.get("LIANGGUANG_FRONTEND_DIST"), source / "frontend/dist", bundled / "frontend_dist"]
    dist_dir = next((Path(d).resolve() for d in candidates if d and (Path(d) / "index.html").is_file()), None)
    if dist_dir is not None:
        assets_dir = dist_dir / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str):
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API endpoint not found.")
            candidate = (dist_dir / full_path).resolve()
            if not candidate.is_relative_to(dist_dir):
                raise HTTPException(404, "File not found.")
            if full_path and candidate.exists() and candidate.is_file():
                return FileResponse(str(candidate))
            # The Studio uses a single page. Nested missing files are not SPA routes.
            if "/" in full_path or candidate.suffix:
                raise HTTPException(404, "File not found.")
            return FileResponse(str(dist_dir / "index.html"))

    return app


app = create_app()
