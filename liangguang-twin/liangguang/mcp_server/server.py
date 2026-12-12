"""Model Context Protocol (MCP) Server exposing the Quantum Optics Digital Twin to tool-use & RL Agents.

Full Dual-First Agent Parity:
  - Token-efficient compact observations (`compact=True` by default)
  - Atomic `batch_edit_bench` with rollback (build a 15-device interferometer in 1 tool call)
  - All 23 Peng Xue group 13-device paper templates (`list_paper_templates`, `reset_episode(paper_id=...)`)
  - Physical manufacturability diagnostics (OPL mismatch, mirror shift, mount collisions, aperture clipping)
  - 2D dual-parameter tolerance sweeps & 13-device robust SciPy inverse experiment designer
  - Printable 1:1 M6 engineering blueprint SVG + BOM export for experimentalists
  - Shared Human-Agent Workspace (`publish_shared_design`, `load_shared_design`, `list_shared_designs`)
  - Full advanced physics & `lmfit` System-ID calibration parity (3D Gaussian, HOM/Perceval, OAM, ICO, System-ID)

Run via: `liangguang mcp` or `liangguang-mcp` (stdio transport).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

try:
    from mcp.server.mcpserver import MCPServer as _MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError:  # pragma: no cover - mcp 1.x fallback
    from mcp.server.fastmcp.exceptions import ToolError
    from mcp.server.fastmcp import FastMCP as _MCPServer  # type: ignore[no-redef]

from liangguang.discovery.ledger import FluxReference
from liangguang.discovery.readiness import audit_discovery_readiness, discovery_tracks
from liangguang.discovery.tracks import read_discovery_rehearsal
from liangguang.paths import data_dir
from liangguang.core.catalog import COMPONENT_CATALOG
from fastapi.encoders import jsonable_encoder
from liangguang.core.optical_graph import OpticalGraph
from liangguang.physics.layout import compiled_payload, dual_blueprint, write_dual_blueprint
from liangguang.physics.experiment_design import optimize_optical_graph_continuous
from liangguang.core.types import Action, ActionType
from liangguang.env.environment import LiangGuangEnv
from liangguang.physics import dof_analysis as dof
from liangguang.env.exploration import list_arenas
from liangguang.env.exploration_sessions import DEFAULT_SERVICE
from liangguang.physics.experiment_design import inverse_design_bench, list_sweepable_parameters, run_2d_parameter_sweep
from liangguang.physics.gaussian_3d import trace_3d_gaussian_bench
from liangguang.physics.lab_engineering import format_alignment_guide_markdown, generate_alignment_guide
from liangguang.physics.manufacturability import diagnose_bench_manufacturability, generate_blueprint_svg
from liangguang.physics.multiphoton_hom import (
    boson_sampling_distribution,
    fourier_unitary,
    haar_random_unitary,
    simulate_hom_jsa,
)
from liangguang.physics.oam import simulate_oam_cglmp_entanglement, simulate_oam_qplate_walk
from liangguang.physics.paper_templates import is_paper_template, list_paper_templates as _list_paper_templates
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
from liangguang.tasks.custom import CustomDesignSpec, Family, sample_procedural_design_task
from liangguang.tasks.curriculum import list_task_specs
from liangguang.trajectories.store import TrajectoryStore, atomic_write
from liangguang.trajectories.workspace_store import SharedWorkspaceStore

mcp = _MCPServer("liangguang-quantum-optics-twin")

_SESSIONS: dict[str, LiangGuangEnv] = {}
_STORE = TrajectoryStore()
_WORKSPACES = SharedWorkspaceStore()


class BlindEpisodeError(ToolError, ValueError):
    """Expose the blind gate to MCP clients and preserve local ValueError handling."""


def _forbid_blind_access():
    if any(env.task.spec.blind_mode and not env.done for env in list(_SESSIONS.values())):
        raise BlindEpisodeError("Unavailable during an active blind episode.")


def _blueprint_directory(output_dir):
    base = Path(os.environ.get("LIANGGUANG_BLUEPRINT_DIR", data_dir() / "blueprints")).resolve()
    requested = Path(output_dir) if output_dir is not None else base
    root = requested.resolve()
    if ".." in requested.parts or not root.is_relative_to(base):
        raise ValueError("Blueprint output must be inside the configured blueprint directory.")
    root.mkdir(parents=True, exist_ok=True)
    return root


def _get_session(session_id: str) -> LiangGuangEnv:
    if session_id not in _SESSIONS:
        raise ValueError(f"Unknown session_id '{session_id}'. Call reset_episode first.")
    return _SESSIONS[session_id]


def _obs_payload(env: LiangGuangEnv, compact: bool = True) -> dict[str, Any]:
    return env.observe_compact() if compact else env.observe().model_dump()


# ---------------------------------------------------------------------------
# 1. Discovery & Session Lifecycle
# ---------------------------------------------------------------------------

@mcp.tool()
def list_dof_capabilities() -> str:
    """List physical observables, compatible devices and presets by degree of freedom."""
    return dof.tool_json(dof.capabilities())


@mcp.tool()
def list_multidof_tasks() -> str:
    """Return the six calibration challenges and their editable controls."""
    from liangguang.tasks.multidof_tasks import MULTIDOF_TASK_REGISTRY

    return dof.tool_json(
        [f(42).spec.model_dump(mode="json") for f in MULTIDOF_TASK_REGISTRY.values()]
    )


@mcp.tool()
def simulate_multidof_experiment(
    preset_id_or_bench_json: str, setting_overrides_json: str | None = None
) -> str:
    """Simulate a preset or serialized BenchState with optional per-device knob overrides."""
    value = preset_id_or_bench_json.strip()
    inputs = (
        dict(bench=json.loads(value))
        if value.startswith("{")
        else dict(preset_id=value)
    )
    req = dof.MultiExperiment(
        **inputs, setting_overrides=json.loads(setting_overrides_json or "{}")
    )
    sim = dof.simulate(req.resolve())
    return dof.tool_json(
        dict(
            active_dofs=sim.active_dofs,
            readouts=dof.readouts(sim),
            detector_probs={d.detector_id: d.exact_prob for d in sim.apds},
        )
    )


@mcp.tool()
def analyze_cv_gaussian(
    squeezing_db: float = 6.0,
    loss_db: float = 0.0,
    lo_phase_deg: float = 0.0,
    squeeze_mode: str = "two_mode",
    coherent_n: float = 0.0,
) -> str:
    """Compute homodyne sweeps, Wigner marginals, EPR diagnostics and the ideal MZI reference."""
    return dof.tool_json(dof.gaussian(dof.CVRequest(**locals())))


@mcp.tool()
def analyze_photon_number_statistics(
    source_kind: str = "tmsv",
    param_value: float = 0.05,
    detector_eff: float = 0.65,
    n_photons: int = 4,
) -> str:
    """Compute wcs decoy bounds, tmsv threshold CHSH, fock counts or four-photon ghz fusion."""
    return dof.tool_json(dof.photon(dof.PhotonRequest(**locals())))


@mcp.tool()
def simulate_feedforward_protocol(
    protocol: str = "teleportation",
    input_state: str = "D",
    bell_state: str = "phi_plus",
    electronic_latency_ns: float = 50.0,
    fiber_buffer_delay_ns: float = 75.0,
    switching_efficiency: float = 1.0,
    trigger_error_prob: float = 0.0,
    enabled: bool = True,
) -> str:
    """Simulate active classical feed-forward (teleportation, entanglement_swapping, mbqc_cluster) with causal buffer latency."""
    return dof.tool_json(dof.feedforward_analysis(dof.FeedForwardRequest(**locals())))


@mcp.tool()
def simulate_nongaussian_cat(
    operation: str = "photon_subtraction",
    squeezing_db: float = 4.78,
    tap_reflectivity: float = 0.05,
    herald_photons: int = 1,
    detector_mode: str = "pnrd",
    eta_out: float = 1.0,
    eta_herald: float = 1.0,
    p_dark: float = 0.0,
    input_kind: str = "squeezed",
    coherent_alpha: float = 0.6,
    gain_g: float = 0.15,
) -> str:
    """Simulate heralded photon-subtracted / photon-added non-Gaussian cat states with exact QuTiP Wigner negativity."""
    out = dof.nongaussian_cv_analysis(dof.NonGaussianCVRequest(**locals()))
    # Strip the 33x33 display grid for compact LLM/MCP token budget while keeping all exact scalar diagnostics
    compact = {k: v for k, v in out.items() if k != "wigner_grid"}
    return dof.tool_json(compact)


@mcp.tool()
def calibrate_multidof_published_data(dataset_id: str | None = None) -> str:
    """Run strict train/holdout Sim-to-Real calibration against verbatim arXiv Multi-DOF experiments (dada2011_oam_cglmp, lu2018_qfp_freqbin, eberle2013_cv_epr, neergaard2006_cat_state)."""
    from liangguang.physics.multidof_calibration import run_multidof_calibration

    return dof.tool_json(run_multidof_calibration(dataset_id))


@mcp.tool()
def list_invention_targets() -> str:
    """List all 6 autonomous blank-bench Multi-DOF quantum experiment invention target families."""
    from liangguang.discovery.inventor import list_invention_targets as _list_targets

    return dof.tool_json(_list_targets())


@mcp.tool()
def invent_quantum_experiment(
    target_family: str = "dual_plane_3d_router",
    inventory_profile: str = "full_dof",
    seed: int = 42,
    max_evals: int = 200,
) -> str:
    """Synthesize a verified Multi-DOF quantum optics experiment from a blank bench with causal falsification, tolerance stress testing, and 4-stage CAD readiness."""
    from liangguang.discovery.inventor import InventionSpec, invent_experiment

    spec = InventionSpec(
        target_family=target_family,  # type: ignore[arg-type]
        inventory_profile=inventory_profile,  # type: ignore[arg-type]
        seed=seed,
        max_evals=max_evals,
    )
    res = invent_experiment(spec)
    compact = {k: v for k, v in res.items() if k != "schematic_svg"}
    return dof.tool_json(compact)


@mcp.tool()
def list_tasks() -> str:
    """List all 15 L1–L4 parameterized quantum optics RLVR tasks and their specs."""
    specs = [s.model_dump() for s in list_task_specs()]
    return json.dumps(specs, ensure_ascii=False, indent=2)


@mcp.tool()
def list_paper_generalization_tasks() -> str:
    """List the six public paper contracts and their citations."""
    from liangguang.agents.paper_generalization import list_paper_generalization_tasks as catalog
    _forbid_blind_access()
    return json.dumps(catalog(), ensure_ascii=False)


@mcp.tool()
def get_paper_generalization_report() -> str:
    """Return the latest paper benchmark or bundled evaluation."""
    from liangguang.agents.paper_generalization import read_paper_report
    _forbid_blind_access()
    return json.dumps(read_paper_report(), ensure_ascii=False)


@mcp.tool()
def list_discovery_tracks() -> str:
    """List public offline contracts, known controls, stock assumptions and laboratory gates."""
    return json.dumps(discovery_tracks(), ensure_ascii=False)


@mcp.tool()
def get_discovery_rehearsal_report() -> str:
    """Read the latest offline rehearsal summary or the frozen release results."""
    _forbid_blind_access()
    report = read_discovery_rehearsal(summary=True)
    _forbid_blind_access()
    return json.dumps(report, ensure_ascii=False)


@mcp.tool()
def audit_bench_discovery_readiness(session_id: str, incident_trials: int | None = None,
                                   flux_reference: FluxReference | None = None) -> str:
    """Audit inventory, absolute photons, Gaussian coupling and novelty on a free bench."""
    _forbid_blind_access()
    env = _get_session(session_id)
    if not env._is_sandbox():
        raise ValueError("Discovery audit requires a free bench")
    result = audit_discovery_readiness(env.bench.model_copy(deep=True), incident_trials=incident_trials,
                                      flux_reference=flux_reference)
    _forbid_blind_access()
    return json.dumps(result, ensure_ascii=False)


@mcp.tool()
def list_frontier_tasks() -> str:
    """List public contracts for six blind blank-board challenges."""
    return json.dumps([s.model_dump() for s in list_task_specs(include_frontier=True) if s.tier.value == "L5"], ensure_ascii=False)


@mcp.tool()
def list_equipment() -> str:
    """List the laboratory free-space quantum optics components and their parameter schemas."""
    items = [meta.model_dump() for meta in COMPONENT_CATALOG.values()]
    return json.dumps(items, ensure_ascii=False, indent=2)


@mcp.tool()
def list_paper_templates(session_id: str | None = None) -> str:
    """List all 23 Peng Xue group (2015–2026) verified 13-device paper templates loadable onto the optical bench."""
    if session_id:
        _get_session(session_id)
    _forbid_blind_access()
    return json.dumps(_list_paper_templates(), ensure_ascii=False, indent=2)


@mcp.tool()
def sample_custom_design_task(family: Family, seed: int = 42, holdout_topology: bool = False) -> str:
    """Sample a public, physically realizable design specification."""
    return sample_procedural_design_task(family, seed, holdout_topology).model_dump_json(exclude_none=True)


@mcp.tool()
def reset_custom_design_episode(custom_spec: CustomDesignSpec, seed: int = 42, compact: bool = True) -> str:
    """Start a blind custom design challenge on an empty board."""
    env = LiangGuangEnv()
    obs = env.reset(custom_spec=custom_spec, seed=seed, model_name="mcp-agent")
    _SESSIONS[obs.episode_id] = env
    return json.dumps(
        {
            "session_id": obs.episode_id,
            "task_prompt": obs.task_prompt,
            "observation": _obs_payload(env, compact),
        },
        ensure_ascii=False,
    )


@mcp.tool()
def reset_episode(
    task_id: str | None = None,
    preset_id: str | None = None,
    paper_id: str | None = None,
    seed: int = 42,
    model_name: str = "mcp-agent",
    compact: bool = True,
    bench_size: tuple[int, int] | None = None,
) -> str:
    """Start a new RLVR task episode, sandbox preset, or Peng Xue paper template session. Returns session_id + observation."""
    env = LiangGuangEnv()
    eff_preset = paper_id or preset_id
    if paper_id or is_paper_template(eff_preset):
        _forbid_blind_access()
    obs = env.reset(
        task_id=task_id,
        preset_id=eff_preset if not task_id else None,
        seed=seed,
        actor_type="agent",
        model_name=model_name,
        bench_size=bench_size,
    )
    _SESSIONS[obs.episode_id] = env
    return json.dumps(
        {
            "session_id": obs.episode_id,
            "task_prompt": obs.task_prompt,
            "observation": _obs_payload(env, compact=compact),
        },
        ensure_ascii=False,
    )


@mcp.tool()
def get_observation(session_id: str, compact: bool = True) -> str:
    """Get the current sanitized optical bench state, APD readouts, coincidences, and remaining budgets."""
    env = _get_session(session_id)
    return json.dumps(_obs_payload(env, compact=compact), ensure_ascii=False)


# ---------------------------------------------------------------------------
# 2. Optical Bench Editing (Single & Atomic Batch) + Measurements + RLVR Submit
# ---------------------------------------------------------------------------

@mcp.tool()
def place_component(
    session_id: str,
    component_type: str,
    x: int,
    y: int,
    component_id: str | None = None,
    label: str | None = None,
    params: dict[str, Any] | None = None,
    thought: str = "",
    compact: bool = True,
    z: int = 0,
) -> str:
    """Place a catalog optic at (x, y, z) on the M6 breadboard."""
    env = _get_session(session_id)
    act = Action(
        action_type=ActionType.PLACE_COMPONENT,
        params={"type": component_type, "x": x, "y": y, "z": z, "id": component_id, "label": label, "params": params or {}},
        thought=thought,
    )
    _obs, reward, term, trunc, info = env.step(act)
    return json.dumps(
        {"reward": reward, "terminated": term, "truncated": trunc, "info": info, "observation": _obs_payload(env, compact)},
        ensure_ascii=False,
    )


@mcp.tool()
def set_component_param(
    session_id: str,
    component_id: str,
    params: dict[str, Any],
    thought: str = "",
    compact: bool = True,
) -> str:
    """Update controllable parameters on an optical component (e.g. angle_deg, displacement_dir, tip_tilt_mrad, stage_offset_mm)."""
    env = _get_session(session_id)
    act = Action(
        action_type=ActionType.SET_PARAM,
        params={"component_id": component_id, "params": params},
        thought=thought,
    )
    _obs, reward, term, trunc, info = env.step(act)
    return json.dumps(
        {"reward": reward, "terminated": term, "truncated": trunc, "info": info, "observation": _obs_payload(env, compact)},
        ensure_ascii=False,
    )


@mcp.tool()
def move_component(session_id: str, component_id: str, x: int, y: int, thought: str = "", compact: bool = True, z: int | None = None) -> str:
    """Move an unlocked optical component to a new (x, y) M6 grid cell."""
    env = _get_session(session_id)
    act = Action(action_type=ActionType.MOVE_COMPONENT, params={"component_id": component_id, "x": x, "y": y, **({"z": z} if z is not None else {})}, thought=thought)
    _obs, reward, term, trunc, info = env.step(act)
    return json.dumps({"reward": reward, "terminated": term, "truncated": trunc, "info": info, "observation": _obs_payload(env, compact)}, ensure_ascii=False)


@mcp.tool()
def remove_component(session_id: str, component_id: str, thought: str = "", compact: bool = True) -> str:
    """Remove an unlocked component from the optical bench."""
    env = _get_session(session_id)
    act = Action(action_type=ActionType.REMOVE_COMPONENT, params={"component_id": component_id}, thought=thought)
    _obs, reward, term, trunc, info = env.step(act)
    return json.dumps({"reward": reward, "terminated": term, "truncated": trunc, "info": info, "observation": _obs_payload(env, compact)}, ensure_ascii=False)


@mcp.tool()
def batch_edit_bench(
    session_id: str,
    operations: list[dict[str, Any]],
    thought: str = "",
    compact: bool = True,
) -> str:
    """Atomically apply multiple place/move/remove/set_param operations in ONE step with full rollback on error.

    Each item in `operations` uses `op` in {"place", "set_param", "move", "remove"}, e.g.:
      {"op": "place", "type": "HWP", "x": 5, "y": 2, "id": "h1", "params": {"angle_deg": 22.5}}
      {"op": "set_param", "component_id": "coin_1", "params": {"angle_deg": 15.0}}
    """
    env = _get_session(session_id)
    act = Action(action_type=ActionType.BATCH_EDIT, params={"operations": operations}, thought=thought)
    _obs, reward, term, trunc, info = env.step(act)
    return json.dumps(
        {"reward": reward, "terminated": term, "truncated": trunc, "info": info, "observation": _obs_payload(env, compact)},
        ensure_ascii=False,
    )


@mcp.tool()
def measure_apd(session_id: str, integration_time_s: float = 0.25, thought: str = "", compact: bool = True) -> str:
    """Integrate real Poisson single-photon APD counts & coincidences for integration_time_s seconds."""
    env = _get_session(session_id)
    act = Action(action_type=ActionType.MEASURE_COUNTS, params={"integration_time_s": integration_time_s}, thought=thought)
    _obs, reward, term, trunc, info = env.step(act)
    return json.dumps({"reward": reward, "terminated": term, "truncated": trunc, "info": info, "observation": _obs_payload(env, compact)}, ensure_ascii=False)


@mcp.tool()
def measure_coincidence(session_id: str, integration_time_s: float = 0.25, thought: str = "") -> str:
    """Integrate coincidence counts for the requested interval."""
    env = _get_session(session_id)
    action = Action(action_type=ActionType.MEASURE_COINCIDENCE, params={"integration_time_s": integration_time_s}, thought=thought)
    obs, reward, term, trunc, info = env.step(action)
    return json.dumps({"coincidences": [{ "apd_a": c.apd_a, "apd_b": c.apd_b, "counts": c.counts} for c in obs.coincidences],
                       "reward": reward, "terminated": term, "truncated": trunc, "info": info}, ensure_ascii=False)


@mcp.tool()
def close_session(session_id: str) -> str:
    """Close the episode and release its session and blind-mode restrictions."""
    _get_session(session_id)
    del _SESSIONS[session_id]
    return json.dumps({"closed": session_id})


@mcp.tool()
def scan_waveplate(
    session_id: str,
    component_id: str,
    num_points: int = 37,
    integration_time_s: float = 0.05,
    thought: str = "",
) -> str:
    """Sweep an HWP or QWP from 0° to 180° and return APD curves and interferometric visibility."""
    env = _get_session(session_id)
    act = Action(
        action_type=ActionType.SCAN_WAVEPLATE,
        params={"component_id": component_id, "num_points": num_points, "integration_time_s": integration_time_s},
        thought=thought,
    )
    obs, reward, term, trunc, info = env.step(act)
    return json.dumps(
        {"reward": reward, "terminated": term, "truncated": trunc, "info": info, "scan": obs.last_scan.model_dump() if obs.last_scan else None},
        ensure_ascii=False,
    )


@mcp.tool()
def measure_chsh(
    session_id: str,
    hwp_a_id: str = "hwp_a",
    hwp_b_id: str = "hwp_b",
    integration_time_s: float = 0.28,
    thought: str = "",
) -> str:
    """Execute a genuine 4-setting Bell-CHSH coincidence experiment using Alice & Bob analyzer HWPs."""
    env = _get_session(session_id)
    act = Action(
        action_type=ActionType.MEASURE_CHSH,
        params={"hwp_a_id": hwp_a_id, "hwp_b_id": hwp_b_id, "integration_time_s": integration_time_s},
        thought=thought,
    )
    obs, reward, term, trunc, info = env.step(act)
    return json.dumps(
        {"reward": reward, "terminated": term, "truncated": trunc, "info": info, "chsh": obs.last_chsh.model_dump() if obs.last_chsh else None},
        ensure_ascii=False,
    )


@mcp.tool()
def submit_solution(
    session_id: str,
    rho_re: list[list[float]] | None = None,
    rho_im: list[list[float]] | None = None,
    phase_deg: float | None = None,
    s_estimate: float | None = None,
    is_entangled: bool | None = None,
    thought: str = "",
) -> str:
    """Submit final optical bench (or tomography/phase/CHSH estimate) for deterministic RLVR verification and save trajectory."""
    env = _get_session(session_id)
    if rho_re is not None and rho_im is not None:
        act = Action(action_type=ActionType.SUBMIT_TOMOGRAPHY, params={"rho_re": rho_re, "rho_im": rho_im}, thought=thought)
    elif phase_deg is not None:
        act = Action(action_type=ActionType.SUBMIT_ESTIMATE, params={"phase_deg": phase_deg}, thought=thought)
    elif s_estimate is not None:
        act = Action(
            action_type=ActionType.SUBMIT_CHSH,
            params={"s_estimate": s_estimate, "is_entangled": bool(is_entangled if is_entangled is not None else s_estimate > 2.0)},
            thought=thought,
        )
    else:
        act = Action(action_type=ActionType.SUBMIT_SOLUTION, params={}, thought=thought)

    _obs, reward, term, trunc, info = env.step(act)
    traj = env.get_trajectory()
    _STORE.save(traj)
    return json.dumps(
        {
            "episode_id": traj.episode_id,
            "reward": reward,
            "terminated": term,
            "truncated": trunc,
            "verification": info.get("verification"),
            "trajectory_saved": True,
        },
        ensure_ascii=False,
    )


# ---------------------------------------------------------------------------
# 3. Experimental Design, Physical Manufacturability & 1:1 Blueprint Delivery
# ---------------------------------------------------------------------------

@mcp.tool()
def diagnose_manufacturability(session_id: str, compact: bool = True) -> str:
    """Run full physical manufacturability self-check: multi-path OPL vs coherence length, mirror shift compensation,
    25 mm M6 mount collision check, 3D Gaussian clear-aperture clipping, tightest tolerances, and build score [0,1]."""
    env = _get_session(session_id)
    if not env._is_sandbox():
        raise ValueError("This design tool requires a sandbox session.")
    diag = diagnose_bench_manufacturability(env.bench, env.engine, compact=compact)
    return json.dumps(diag, ensure_ascii=False)


@mcp.tool()
def sweep_2d_parameters(
    session_id: str,
    comp_x_id: str,
    param_x: str,
    comp_y_id: str,
    param_y: str,
    metric: str = "contrast_top2",
    grid_size: int = 11,
    x_min: float | None = None,
    x_max: float | None = None,
    y_min: float | None = None,
    y_max: float | None = None,
) -> str:
    """Sweep any 2 component parameters across a 2D grid to locate high-fidelity tolerance plateaus."""
    env = _get_session(session_id)
    if not env._is_sandbox():
        raise ValueError("This design tool requires a sandbox session.")
    xr = (x_min, x_max) if (x_min is not None and x_max is not None) else None
    yr = (y_min, y_max) if (y_min is not None and y_max is not None) else None
    res = run_2d_parameter_sweep(
        env.bench,
        comp_x_id=comp_x_id,
        param_x=param_x,
        comp_y_id=comp_y_id,
        param_y=param_y,
        x_range=xr,
        y_range=yr,
        grid_size=grid_size,
        metric=metric,
        engine=env.engine,
    )
    res["sweepable_parameters"] = list_sweepable_parameters(env.bench)[:12]
    return json.dumps(res, ensure_ascii=False)


@mcp.tool()
def inverse_design_experiment(
    session_id: str,
    goal_type: str = "apd_distribution",
    target_distribution: list[float] | None = None,
    target_state: str | None = None,
    target_bloch: list[float] | None = None,
    robust_sigma_deg: float = 0.35,
    apply_to_session: bool = False,
) -> str:
    """Use SciPy robust optimization to compile optimal 13-device waveplate angles & Thorlabs lens pairing.

    goal_type: 'single_qubit_state' | 'apd_distribution' | 'max_contrast'.
    Set apply_to_session=True (sandbox sessions) to load the optimized bench directly into the session.
    """
    env = _get_session(session_id)
    if not env._is_sandbox():
        raise ValueError("This design tool requires a sandbox session.")
    res = inverse_design_bench(
        env.bench,
        goal_type=goal_type,
        target_distribution=target_distribution,
        target_state=target_state,
        target_bloch=target_bloch,
        robust_sigma_deg=robust_sigma_deg,
        engine=env.engine,
    )
    if apply_to_session and env._is_sandbox():
        from liangguang.core.types import BenchState

        env.bench = BenchState.model_validate(res["optimized_bench"])
        env.last_sim = env.engine.simulate(env.bench, seed=env.seed)
        res["applied_to_session"] = True
    else:
        res["applied_to_session"] = False
    # Strip verbose bench dump from default compact response while keeping full optimized_params
    res_out = {k: v for k, v in res.items() if k != "optimized_bench"}
    return json.dumps(res_out, ensure_ascii=False)


@mcp.tool()
def compile_optical_graph(
    graph_json: str,
    optimize_continuous: bool = False,
    goal_type: str = "apd_distribution",
    target_distribution: list[float] | None = None,
    target_state: str | None = None,
    target_bloch: list[float] | None = None,
    max_iter: int = 100,
    robust_sigma_deg: float = 0.35,
    stage_travel_mm: float = 25.0,
) -> str:
    """Compile a standalone sandbox netlist, optionally with a bounded continuous search."""
    _forbid_blind_access()
    graph = OpticalGraph.model_validate_json(graph_json)
    if optimize_continuous:
        result = optimize_optical_graph_continuous(
            graph,
            goal_type,
            target_distribution,
            target_state,
            target_bloch,
            robust_sigma_deg,
            stage_travel_mm,
            max_iter,
        )
    else:
        result = compiled_payload(graph, stage_travel_mm)
    return json.dumps(jsonable_encoder(result), ensure_ascii=False)


@mcp.tool()
def apply_optical_graph(session_id: str, graph_json: str, thought: str = "") -> str:
    """Apply one budgeted graph action to an active episode."""
    env = _get_session(session_id)
    _, reward, terminated, truncated, info = env.step(
        Action(
            action_type=ActionType.APPLY_OPTICAL_GRAPH,
            params={"graph_json": graph_json},
            thought=thought,
        )
    )
    return json.dumps(
        {
            "info": jsonable_encoder(info),
            "reward": reward,
            "terminated": terminated,
            "truncated": truncated,
            "observation": env.observe_compact(),
        },
        ensure_ascii=False,
    )


@mcp.tool()
def export_dual_blueprint(session_id: str, output_dir: str | None = None, theme: str = "print") -> str:
    """Write the linked logical and millimetre drawings and complete physical BOM."""
    env = _get_session(session_id)
    data = dual_blueprint(env.observe().bench, env.last_sim if env._is_sandbox() else None, theme)
    root = _blueprint_directory(output_dir)
    return json.dumps(write_dual_blueprint(data, root, session_id), ensure_ascii=False)


@mcp.tool()
def export_lab_blueprint(
    session_id: str,
    title: str = "量光孪生 · 1:1 M6 光学平台装调工程蓝图",
    theme: str = "print",
    output_dir: str | None = None,
) -> str:
    """Export a lab-ready 1:1 M6 Engineering Blueprint SVG + Markdown Alignment Guide SOP to disk for experimentalists."""
    env = _get_session(session_id)
    if not env._is_sandbox():
        raise ValueError("This design tool requires a sandbox session.")
    out_root = _blueprint_directory(output_dir)
    if theme not in {"print", "dark"}:
        raise ValueError("Unknown blueprint theme.")
    svg = generate_blueprint_svg(env.bench, title=title, theme=theme, engine=env.engine)
    guide = generate_alignment_guide(env.bench, env.engine)
    md = format_alignment_guide_markdown(guide, title=title)
    diag = diagnose_bench_manufacturability(env.bench, env.engine, compact=True)

    svg_path = out_root / f"{session_id}_blueprint_{theme}.svg"
    md_path = out_root / f"{session_id}_alignment_sop.md"
    atomic_write(svg_path, svg)
    atomic_write(md_path, md)
    return json.dumps(
        {
            "svg_path": str(svg_path.resolve()),
            "alignment_sop_md_path": str(md_path.resolve()),
            "manufacturability_summary": diag["summary"],
        },
        ensure_ascii=False,
    )


# ---------------------------------------------------------------------------
# 4. Shared Human-Agent Workspace Handoff
# ---------------------------------------------------------------------------

@mcp.tool()
def list_shared_designs(created_by: str | None = None, session_id: str | None = None) -> str:
    """List saved optical designs in the shared Human-Agent workspace (`data/workspaces/`)."""
    if session_id:
        _get_session(session_id)
    _forbid_blind_access()
    return json.dumps(_WORKSPACES.list_summaries(created_by=created_by), ensure_ascii=False, indent=2)


@mcp.tool()
def publish_shared_design(
    session_id: str,
    name: str,
    description: str = "",
    notes: str = "",
    source_paper_id: str | None = None,
    tags: list[str] | None = None,
    model_name: str = "mcp-agent",
) -> str:
    """Publish the current session's optical bench into the Shared Workspace so human experimentalists can open, tweak & print it in Web Studio."""
    env = _get_session(session_id)
    if not env._is_sandbox():
        raise ValueError("This design tool requires a sandbox session.")
    diag = diagnose_bench_manufacturability(env.bench, env.engine, compact=True)
    sim = env.last_sim
    item = _WORKSPACES.create(
        name=name,
        bench=env.bench,
        description=description,
        created_by="agent",
        model_name=model_name,
        source_paper_id=source_paper_id,
        tags=tags or ["agent-designed"],
        manufacturability_summary=diag["summary"],
        simulation_summary={
            "global_visibility": round(sim.global_visibility, 4),
            "total_detected_prob": round(sim.total_detected_prob, 4),
            "chsh_exact": round(sim.chsh_exact, 4),
            "num_apds": len(sim.apds),
        },
        notes=notes,
    )
    return json.dumps(
        {
            "design_id": item.design_id,
            "name": item.name,
            "manufacturability_summary": item.manufacturability_summary,
            "message": "Design published to Shared Workspace — immediately visible in Web Studio for human inspection & blueprint printing.",
        },
        ensure_ascii=False,
    )


@mcp.tool()
def load_shared_design(session_id: str, design_id: str, compact: bool = True) -> str:
    """Load a human- or agent-created optical design from the Shared Workspace into an active sandbox session."""
    env = _get_session(session_id)
    if not env._is_sandbox():
        raise ValueError("load_shared_design is only permitted on sandbox sessions.")
    item = _WORKSPACES.load(design_id)
    env.bench = item.bench.model_copy(deep=True)
    env.last_sim = env.engine.simulate(env.bench, seed=env.seed)
    return json.dumps(
        {
            "design_id": item.design_id,
            "name": item.name,
            "observation": _obs_payload(env, compact=compact),
        },
        ensure_ascii=False,
    )


# ---------------------------------------------------------------------------
# 5. Advanced Physics & Sub-0.3% System-ID Calibration Parity
# ---------------------------------------------------------------------------

def _run_bench_physics(solver, session_id, **options):
    try:
        env = _get_session(session_id)
        _forbid_blind_access()
        if env.task.spec.hide_exact_probs and not env.done:
            raise ValueError("Exact physics requires a completed episode.")
        return json.dumps(solver(env.bench.sanitized(), **options))
    except ValueError as exc:
        raise ToolError(str(exc)) from exc


@mcp.tool()
def simulate_multiphoton_bench(session_id: str, n_photons: int | None = None) -> str:
    """Compute the polarization-summed APD occupation probabilities with Perceval SLOS."""
    from liangguang.physics.multiphoton_bench import simulate_multiphoton_bench as solve

    return _run_bench_physics(solve, session_id, n_photons=n_photons)


@mcp.tool()
def simulate_oam_bench(session_id: str, grid_size: int = 36, initial_l: int = 0) -> str:
    """Trace a q-plate walk and propagate its detector field with LightPipes."""
    from liangguang.physics.oam_bench import simulate_oam_bench as solve

    return _run_bench_physics(solve, session_id, grid_size=grid_size, initial_l=initial_l)


@mcp.tool()
def simulate_open_system_bench(
    session_id: str,
    direction: str = "CW",
    initial_rho: str | list[list[float]] | dict[str, list[list[float]]] = "HV",
    total_time: float | None = None,
) -> str:
    """Integrate a shared reservoir drive table from HV or mixed in CW or CCW order."""
    from liangguang.physics.open_system_bench import simulate_open_system_bench as solve

    return _run_bench_physics(
        solve, session_id, initial_rho=initial_rho, total_time=total_time, direction=direction
    )


@mcp.tool()
def simulate_gaussian_3d(
    session_id: str,
    initial_waist_um: float = 25.0,
    ambient_delta_temp_c: float = 0.0,
    thorlabs_lens_part: str | None = None,
) -> str:
    """Run full 3D astigmatic Gaussian ABCD propagation with real Thorlabs NIR doublets & 5 μm SMF coupling on the current bench."""
    env = _get_session(session_id)
    if not env._is_sandbox():
        raise ValueError("This design tool requires a sandbox session.")
    res = trace_3d_gaussian_bench(
        env.bench,
        initial_waist_um=initial_waist_um,
        ambient_delta_temp_c=ambient_delta_temp_c,
        thorlabs_lens_part=thorlabs_lens_part,
    )
    return json.dumps(res, ensure_ascii=False)


@mcp.tool()
def simulate_continuous_2d_ray(preset: str | None = None, bench: dict[str, Any] | None = None,
                               params: dict[str, float] | None = None) -> str:
    """Trace an arbitrary-angle optical bench or a fabry_perot, triangular_sagnac or bowtie_ring preset."""
    from liangguang.physics.continuous_ray import RayRequest, run_continuous_ray

    return json.dumps(run_continuous_ray(RayRequest(preset=preset, bench=bench, params=params or {})))


@mcp.tool()
def simulate_advanced_physics(module: str, params: dict[str, Any] | None = None) -> str:
    """Unified gateway to advanced mature-library physics modules.

    module:
      - 'hom': Time-domain 2-photon HOM dip & JSA (`delay_fs`, `filter_s_fwhm_nm`, `filter_i_fwhm_nm`)
      - 'boson_sampling': Perceval C++ SLOS 3–6 photon Boson Sampling (`n_photons`, `n_modes`, `indistinguishability`, `g2`)
      - 'oam_walk': LightPipes 2D diffraction + q-plate OAM quantum walk (`steps`, `z_prop_mm`)
      - 'oam_cglmp': High-dimensional OAM entanglement & CGLMP Bell inequality (`dim`)
      - 'quantum_switch_battery': 13-device Photonic Quantum Switch ICO quantum battery (`p_depol`)
      - 'causal_bell': Device-independent Bell-like causal inequality in entangled Quantum Switch (`visibility`)
      - 'contextuality_tradeoff': Qubit-Qutrit KCBS–CHSH monogamy tradeoff (`theta_deg`, `visibility`)
    """
    p = dict(params or {})
    aliases = {"hom": ("delay_fs", "delay_range_fs"), "oam_walk": ("z_prop_mm", "prop_z_mm"),
               "quantum_switch_battery": ("p_depol", "depol_p")}
    if module in aliases:
        alias, canonical = aliases[module]
        if alias in p:
            p.setdefault(canonical, p.pop(alias))
    if module == "hom":
        out = simulate_hom_jsa(**p)
    elif module == "boson_sampling":
        m = int(p.pop("n_modes", 6))
        n = int(p.pop("n_photons", 3))
        unitary_type = str(p.pop("unitary", "haar")).lower()
        seed = int(p.pop("seed", 2013))
        u = fourier_unitary(m) if unitary_type == "fourier" else haar_random_unitary(m, seed=seed)
        in_modes = list(p.pop("input_modes", list(range(n))))
        out = boson_sampling_distribution(u, in_modes, **p)
    elif module == "oam_walk":
        out = simulate_oam_qplate_walk(**p)
    elif module == "oam_cglmp":
        out = simulate_oam_cglmp_entanglement(**p)
    elif module == "quantum_switch_battery":
        out = simulate_photonic_quantum_switch_battery(**p)
    elif module == "causal_bell":
        out = simulate_causal_bell_switch(**p)
    elif module == "contextuality_tradeoff":
        out = simulate_contextuality_nonlocality_tradeoff(**p)
    else:
        raise ValueError(
            f"Unknown advanced physics module '{module}'. Choose from: "
            "hom, boson_sampling, oam_walk, oam_cglmp, quantum_switch_battery, causal_bell, contextuality_tradeoff."
        )
    return json.dumps(out, ensure_ascii=False)


@mcp.tool()
def run_system_id_calibration(csv_text: str | None = None, preset_id: str = "quantum_walk_3step", seed: int = 2026) -> str:
    """Fit per-component parameters to a laboratory CSV, or run the synthetic holdout benchmark."""
    if csv_text is not None:
        from liangguang.core.types import ComponentType
        from liangguang.physics.presets import build_preset

        bench = build_preset(preset_id)
        det_ids = [c.id for c in bench.components if c.type == ComponentType.APD]
        rows = parse_lab_csv_to_settings(csv_text, det_ids, valid_component_ids={c.id for c in bench.components})
        cal, hold = split_lab_settings(rows)
        res = run_per_component_system_id(bench, calibration_settings=cal, holdout_settings=hold)
    else:
        res = generate_blind_lab_benchmark(seed=seed)
    return json.dumps(res, ensure_ascii=False)


@mcp.tool()
def run_published_source_data_calibration() -> str:
    """Fit Xiao et al. Fig. 3 steps 1–5 and return predictions for unseen steps 6–7."""
    from liangguang.physics.published_source_data import calibrate_against_xue2020_published_exp
    return json.dumps(calibrate_against_xue2020_published_exp(), ensure_ascii=False, allow_nan=False)


def _studio_exploration(method, path, local, payload=None):
    root = os.environ.get("LIANGGUANG_EXPLORATION_API_URL")
    if root:
        import httpx

        response = httpx.request(
            method,
            root.rstrip("/") + "/api/exploration/" + path,
            json=payload,
            timeout=60,
            trust_env=False,
        )
        response.raise_for_status()
        value = response.json()
    else:
        value = local()
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


@mcp.tool()
def list_exploration_arenas(include_multidof: bool = False) -> str:
    """List synthetic exploration arenas, budgets, controls and scientific actions."""
    return _studio_exploration(
        "GET",
        "arenas?include_multidof=" + str(include_multidof).lower(),
        lambda: list_arenas(include_multidof),
    )


@mcp.tool()
def start_exploration_session(
    arena_id: str, seed: int = 42, max_steps: int = 32, photon_budget: int = 100000, compact: bool = True
) -> str:
    """Open a blind synthetic laboratory and return the public bench and notebook."""
    config = dict(
        arena_id=arena_id, seed=seed, max_steps=max_steps, photon_budget=photon_budget
    )
    return _studio_exploration(
        "POST", f"sessions?compact={str(compact).lower()}", lambda: DEFAULT_SERVICE.create(compact=compact, **config), config
    )


@mcp.tool()
def exploration_step(session_id: str, action_type: str | None = None,
                     params: dict[str, Any] | None = None, action: dict[str, Any] | None = None,
                     compact: bool = True) -> str:
    """Execute one action using the observation's available_actions parameter examples.
    propose_bench: template, bench, or operation with params (socket/kind or cid/angle).
    prune_and_simplify: empty params. measure_pilot: trials and optional correlation_band.
    run_intervention: intervention_type, optional component_id/value and per-arm trials.
    check_novelty_and_baselines: trials per instrument. record_hypothesis: statement,
    mechanism_tag, intervention parameters, expected_sign, predicted_signed_delta and predicted_interval.
    seal_and_submit_claim: hypothesis_id and baseline_id; this closes the session.
    Pass compact=False for full evidence. Legacy action={action_type, params} is supported.
    """
    if isinstance(action_type, dict) and params is None and action is None:
        action, action_type = action_type, None
    if action is None:
        action = dict(action_type=action_type, params=params if params is not None else {})
    elif action_type is not None or params is not None:
        raise ValueError("Supply action or action_type and params")
    if len(session_id) != 32 or not all(c in "0123456789abcdef" for c in session_id):
        raise ValueError("Invalid exploration session ID")
    return _studio_exploration(
        "POST",
        f"sessions/{session_id}/step?compact={str(compact).lower()}",
        lambda: DEFAULT_SERVICE.step(session_id, action, compact),
        action,
    )


@mcp.tool()
def get_exploration_notebook(session_id: str, compact: bool = True) -> str:
    """Read the public notebook, remaining budget and replayable step history."""
    if len(session_id) != 32 or not all(c in "0123456789abcdef" for c in session_id):
        raise ValueError("Invalid exploration session ID")
    return _studio_exploration(
        "GET", f"sessions/{session_id}?compact={str(compact).lower()}", lambda: DEFAULT_SERVICE.get(session_id, compact)
    )


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
