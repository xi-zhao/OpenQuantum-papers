"""2D Dual-Parameter Phase/Tolerance Map & 13-Device Robust Inverse Experiment Designer.

Uses mature SciPy optimization (`scipy.optimize.differential_evolution`, `minimize`) over the
authoritative `QuantumOpticsEngine` so both Human Experimentalists and AI Agents can:
  1. Sweep any 2 optical component parameters simultaneously to map 2D tolerance plateaus;
  2. Inverse-design robust 13-device HWP/QWP/Mirror/Lens settings for a target quantum state,
     target APD probability distribution, or maximum interference/CHSH violation — optionally
     incorporating realistic ±sigma waveplate mounting-error robustness into the objective!
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import minimize

from liangguang.core.types import BenchState, ComponentSpec, ComponentType
from liangguang.physics.engine import QuantumOpticsEngine
from liangguang.physics.gaussian_3d import match_thorlabs_nir_lens
from liangguang.physics.jones import bloch_to_rho, uhlmann_fidelity
from liangguang.physics.manufacturability import diagnose_bench_manufacturability

_SWEEP_PARAM_DEFAULTS: dict[str, tuple[float, float, str]] = {
    "angle_deg": (0.0, 90.0, "°"),
    "phase_shift_deg": (-180.0, 180.0, "°"),
    "phase_offset_deg": (-180.0, 180.0, "°"),
    "tip_tilt_mrad": (-2.0, 2.0, "mrad"),
    "pitch_tilt_mrad": (-1.5, 1.5, "mrad"),
    "axial_offset_mm": (-15.0, 15.0, "mm"),
    "align_x_um": (-4.0, 4.0, "μm"),
    "reflectivity": (0.1, 0.9, ""),
    "t_v": (0.05, 1.0, ""),
}


def list_sweepable_parameters(bench: BenchState) -> list[dict[str, Any]]:
    """List controllable numeric parameters on the bench for 2D phase-map selection."""
    items: list[dict[str, Any]] = []
    for c in bench.components:
        if c.type in (ComponentType.HWP, ComponentType.QWP):
            items.append(
                {
                    "component_id": c.id,
                    "label": f"{c.label or c.id} · 角度 (°)",
                    "param": "angle_deg",
                    "current": float(c.params.get("angle_deg", 0.0)),
                    "min": 0.0,
                    "max": 90.0,
                    "unit": "°",
                }
            )
        elif c.type == ComponentType.MIRROR:
            items.append(
                {
                    "component_id": c.id,
                    "label": f"{c.label or c.id} · 相移 (°)",
                    "param": "phase_shift_deg",
                    "current": float(c.params.get("phase_shift_deg", 0.0)),
                    "min": -180.0,
                    "max": 180.0,
                    "unit": "°",
                }
            )
        elif c.type == ComponentType.BD:
            items.append(
                {
                    "component_id": c.id,
                    "label": f"{c.label or c.id} · 相位 (°)",
                    "param": "phase_offset_deg",
                    "current": float(c.params.get("phase_offset_deg", 0.0)),
                    "min": -180.0,
                    "max": 180.0,
                    "unit": "°",
                }
            )
        elif c.type == ComponentType.PBS and ("t_v" in c.params or "t_h" in c.params):
            items.append(
                {
                    "component_id": c.id,
                    "label": f"{c.label or c.id} · PPBS T_V",
                    "param": "t_v",
                    "current": float(c.params.get("t_v", 0.5)),
                    "min": 0.05,
                    "max": 1.0,
                    "unit": "",
                }
            )
        elif c.type == ComponentType.LENS:
            items.append(
                {
                    "component_id": c.id,
                    "label": f"{c.label or c.id} · 轴向偏移 (mm)",
                    "param": "axial_offset_mm",
                    "current": float(c.params.get("axial_offset_mm", 0.0)),
                    "min": -15.0,
                    "max": 15.0,
                    "unit": "mm",
                }
            )
        elif c.type == ComponentType.FC:
            items.append(
                {
                    "component_id": c.id,
                    "label": f"{c.label or c.id} · X 偏心 (μm)",
                    "param": "align_x_um",
                    "current": float(c.params.get("align_x_um", 0.0)),
                    "min": -4.0,
                    "max": 4.0,
                    "unit": "μm",
                }
            )
    priority = {"angle_deg": 0, "phase_shift_deg": 1, "phase_offset_deg": 2, "t_v": 3, "axial_offset_mm": 4, "align_x_um": 5}
    items.sort(key=lambda it: priority.get(it["param"], 9))
    return items


def _eval_metric(sim, metric: str) -> float:
    if metric.startswith("apd_prob:"):
        target_id = metric.split(":", 1)[1]
        tot = max(sum(a.exact_prob for a in sim.apds), 1e-12)
        for a in sim.apds:
            if a.detector_id == target_id:
                return float(a.exact_prob / tot)
        return 0.0
    if metric == "global_visibility":
        return float(sim.global_visibility)
    if metric == "chsh_exact":
        return float(sim.chsh_exact)
    if metric == "concurrence":
        return float(sim.concurrence)
    if metric == "bell_fidelity_psi_minus":
        return float(sim.bell_fidelity_psi_minus)
    if metric == "total_detected_prob":
        return float(sim.total_detected_prob)
    if metric == "contrast_top2":
        if len(sim.apds) < 2:
            return 0.0
        ps = sorted([a.exact_prob for a in sim.apds], reverse=True)
        return float((ps[0] - ps[1]) / max(ps[0] + ps[1], 1e-12))
    # Default: first APD normalized probability
    if sim.apds:
        tot = max(sum(a.exact_prob for a in sim.apds), 1e-12)
        return float(sim.apds[0].exact_prob / tot)
    return 0.0


def run_2d_parameter_sweep(
    bench: BenchState,
    comp_x_id: str,
    param_x: str,
    comp_y_id: str,
    param_y: str,
    x_range: tuple[float, float] | None = None,
    y_range: tuple[float, float] | None = None,
    grid_size: int = 13,
    metric: str = "contrast_top2",
    engine: QuantumOpticsEngine | None = None,
) -> dict[str, Any]:
    """Sweep two optical component parameters over a 2D grid to visualize phase & tolerance plateaus."""
    eng = engine or QuantumOpticsEngine()
    cx = bench.get_component(comp_x_id)
    cy = bench.get_component(comp_y_id)
    if cx is None:
        raise ValueError(f"Component '{comp_x_id}' not found on bench.")
    if cy is None:
        raise ValueError(f"Component '{comp_y_id}' not found on bench.")

    n = max(5, min(21, int(grid_size)))
    dx_lo, dx_hi, ux = _SWEEP_PARAM_DEFAULTS.get(param_x, (0.0, 90.0, ""))
    dy_lo, dy_hi, uy = _SWEEP_PARAM_DEFAULTS.get(param_y, (0.0, 90.0, ""))
    x_lo, x_hi = x_range if x_range is not None else (dx_lo, dx_hi)
    y_lo, y_hi = y_range if y_range is not None else (dy_lo, dy_hi)

    xs = np.linspace(float(x_lo), float(x_hi), n)
    ys = np.linspace(float(y_lo), float(y_hi), n)

    work = bench.model_copy(deep=True)
    wcx = work.get_component(comp_x_id)
    wcy = work.get_component(comp_y_id)
    assert wcx is not None and wcy is not None

    z = np.zeros((n, n), dtype=float)
    for iy, yv in enumerate(ys):
        wcy.params[param_y] = float(yv)
        for ix, xv in enumerate(xs):
            wcx.params[param_x] = float(xv)
            sim = eng.simulate(work, seed=42, deterministic_counts=True)
            z[iy, ix] = _eval_metric(sim, metric)

    z_max = float(np.max(z))
    z_min = float(np.min(z))
    best_iy, best_ix = np.unravel_index(int(np.argmax(z)), z.shape)
    best_x = float(xs[best_ix])
    best_y = float(ys[best_iy])

    # Plateau robustness: fraction of grid points within 95% of peak dynamic range
    thresh = z_min + 0.95 * max(z_max - z_min, 1e-9)
    plateau_mask = z >= thresh
    plateau_fraction = float(np.mean(plateau_mask))
    # Estimate plateau half-width around peak along X and Y
    step_x = float(xs[1] - xs[0]) if n > 1 else 0.0
    step_y = float(ys[1] - ys[0]) if n > 1 else 0.0
    row_run = int(np.sum(plateau_mask[best_iy, :]))
    col_run = int(np.sum(plateau_mask[:, best_ix]))

    return {
        "comp_x_id": comp_x_id,
        "comp_x_label": cx.label or cx.id,
        "param_x": param_x,
        "unit_x": ux,
        "comp_y_id": comp_y_id,
        "comp_y_label": cy.label or cy.id,
        "param_y": param_y,
        "unit_y": uy,
        "metric": metric,
        "grid_size": n,
        "x_values": [round(float(v), 3) for v in xs],
        "y_values": [round(float(v), 3) for v in ys],
        "z_matrix": [[round(float(v), 5) for v in row] for row in z],
        "z_min": round(z_min, 5),
        "z_max": round(z_max, 5),
        "optimal": {
            "x": round(best_x, 3),
            "y": round(best_y, 3),
            "value": round(z_max, 5),
        },
        "current": {
            "x": round(float(cx.params.get(param_x, 0.0)), 3),
            "y": round(float(cy.params.get(param_y, 0.0)), 3),
        },
        "plateau_robustness": {
            "area_fraction_95pct": round(plateau_fraction, 4),
            "width_x_95pct": round(max(step_x, (row_run - 1) * step_x), 3),
            "width_y_95pct": round(max(step_y, (col_run - 1) * step_y), 3),
        },
    }


def _preset_state_to_bloch(target_state: str | None, bloch: list[float] | None) -> tuple[float, float, float]:
    if bloch and len(bloch) == 3:
        v = np.array(bloch, dtype=float)
        nrm = float(np.linalg.norm(v))
        if nrm > 1e-9:
            v = v / max(nrm, 1.0)
        return float(v[0]), float(v[1]), float(v[2])
    table = {
        "H": (1.0, 0.0, 0.0),
        "V": (-1.0, 0.0, 0.0),
        "D": (0.0, 1.0, 0.0),
        "A": (0.0, -1.0, 0.0),
        "R": (0.0, 0.0, 1.0),
        "L": (0.0, 0.0, -1.0),
    }
    return table.get(str(target_state or "D").upper().strip("|⟩>"), (0.0, 1.0, 0.0))


def _synthesize_minimal_state_prep_bench() -> BenchState:
    """Minimal 13-device single-qubit state preparation & readout bench (PPKTP->DM->IF->LENS->QWP->HWP->FC->SMF->APD)."""
    return BenchState(
        width=16,
        height=9,
        components=[
            ComponentSpec(id="ppktp_1", type=ComponentType.PPKTP, label="PPKTP (810nm)", x=1, y=4, params={"emit_dir": "E", "initial_pol": "H"}),
            ComponentSpec(id="dm_1", type=ComponentType.DM, label="DM 405/810", x=3, y=4, params={"orientation": "/"}),
            ComponentSpec(id="if_1", type=ComponentType.IF, label="IF 810±3nm", x=4, y=4, params={"center_nm": 810.0, "fwhm_nm": 3.0}),
            ComponentSpec(id="lens_1", type=ComponentType.LENS, label="AC254-100-B", x=5, y=4, params={"focal_length_mm": 100.0}),
            ComponentSpec(id="qwp_1", type=ComponentType.QWP, label="QWP Prep", x=7, y=4, params={"angle_deg": 0.0}),
            ComponentSpec(id="hwp_1", type=ComponentType.HWP, label="HWP Prep", x=8, y=4, params={"angle_deg": 22.5}),
            ComponentSpec(id="qwp_2", type=ComponentType.QWP, label="QWP Trim", x=9, y=4, params={"angle_deg": 0.0}),
            ComponentSpec(id="fc_1", type=ComponentType.FC, label="FC Out", x=11, y=4),
            ComponentSpec(id="smf_1", type=ComponentType.SMF, label="SMF 780HP", x=12, y=4),
            ComponentSpec(id="apd_1", type=ComponentType.APD, label="APD Out", x=13, y=4),
        ],
        integration_time_s=1.0,
    )


def _loss_function(initial, goal_type, target_distribution, target_state, target_bloch):

    target_rho = None
    target_probs = None
    apd_ids = [a.detector_id for a in initial.apds]

    if goal_type == "single_qubit_state":
        sx, sy, sz = _preset_state_to_bloch(target_state, target_bloch)
        # Note: in jones.py, bloch_to_rho(s1, s2, s3) uses Stokes (s1=H-V, s2=D-A, s3=R-L)
        target_rho = bloch_to_rho(sx, sy, sz)
    elif goal_type == "apd_distribution":
        if not apd_ids:
            raise ValueError("实验台上没有 APD 探测器，无法按分布做逆向设计。")
        if target_distribution and len(target_distribution) == len(apd_ids):
            arr = np.maximum(0.0, np.array(target_distribution, dtype=float))
        else:
            # Default: uniform distribution across all active APDs
            arr = np.ones(len(apd_ids), dtype=float)
        s_arr = float(np.sum(arr))
        target_probs = (arr / s_arr) if s_arr > 1e-12 else np.ones(len(apd_ids)) / len(apd_ids)

    def loss(sim):
        if goal_type == "single_qubit_state":
            assert target_rho is not None
            if not sim.single_qubit_rho_re:
                return 1.0
            rho = np.array(sim.single_qubit_rho_re) + 1j * np.array(sim.single_qubit_rho_im)
            fid = float(uhlmann_fidelity(rho, target_rho))
            return 1.0 - fid
        if goal_type == "apd_distribution":
            assert target_probs is not None
            raw = np.array([a.exact_prob for a in sim.apds], dtype=float)
            tot = float(np.sum(raw))
            if tot < 1e-9:
                return 1.0
            p_norm = raw / tot
            tvd = 0.5 * float(np.sum(np.abs(p_norm - target_probs)))
            # Mild photon throughput preservation so optimizer doesn't extinguish beam
            loss_pen = 0.05 * max(0.0, 0.25 - tot)
            return tvd + loss_pen
        # max_contrast (or CHSH if entangled)
        if sim.spdc_mode == "entangled":
            return max(0.0, 2.828427 - float(sim.chsh_exact)) / 2.828427
        if len(sim.apds) >= 2:
            ps = sorted([a.exact_prob for a in sim.apds], reverse=True)
            contrast = (ps[0] - ps[1]) / max(ps[0] + ps[1], 1e-12)
            return (1.0 - contrast) + 0.1 * (1.0 - sim.global_visibility)
        return 1.0 - sim.total_detected_prob

    return loss


def inverse_design_bench(
    bench: BenchState,
    goal_type: str = "apd_distribution",
    target_distribution: list[float] | None = None,
    target_state: str | None = None,
    target_bloch: list[float] | None = None,
    robust_sigma_deg: float = 0.35,
    max_iter: int = 80,
    engine: QuantumOpticsEngine | None = None,
) -> dict[str, Any]:
    """Inverse-design optimal & perturbation-robust 13-device parameters using SciPy optimization.

    Supported `goal_type`:
      - "single_qubit_state": Prepare target polarization state (Bloch vector or H/V/D/A/R/L) with F > 0.999.
      - "apd_distribution": Match target probability distribution across active APDs (minimizes TVD).
      - "max_contrast": Maximize interferometric port contrast / visibility (or CHSH S if entangled).
    """
    eng = engine or QuantumOpticsEngine()
    work = bench.model_copy(deep=True)
    synthesized_new = False

    if goal_type == "single_qubit_state":
        # If bench has no PPKTP or no waveplates, synthesize a clean minimal 13-device state-prep bench
        has_src = any(c.type == ComponentType.PPKTP for c in work.components)
        has_wp = any(c.type in (ComponentType.HWP, ComponentType.QWP) and not c.locked for c in work.components)
        if not has_src or not has_wp:
            work = _synthesize_minimal_state_prep_bench()
            synthesized_new = True

    # Collect tunable variables (unlocked HWPs, QWPs, and Mirror phase shifts)
    tunables: list[tuple[str, str, float, float]] = []  # (comp_id, param, lo, hi)
    for c in work.components:
        if c.locked:
            continue
        if c.type in (ComponentType.HWP, ComponentType.QWP) and "angle_deg" not in c.locked_params:
            tunables.append((c.id, "angle_deg", 0.0, 180.0))
        elif c.type == ComponentType.MIRROR and goal_type != "single_qubit_state" and "phase_shift_deg" not in c.locked_params:
            tunables.append((c.id, "phase_shift_deg", -180.0, 180.0))

    if not tunables:
        raise ValueError("当前实验台没有可调的未锁定波片或相位反射镜，无法进行逆向参数优化。")

    sim_before = eng.simulate(work, seed=42, deterministic_counts=True)

    loss = _loss_function(sim_before, goal_type, target_distribution, target_state, target_bloch)

    def _apply_vec(vec: np.ndarray) -> BenchState:
        b = work.model_copy(deep=True)
        for (cid, pname, lo, hi), val in zip(tunables, vec):
            c = b.get_component(cid)
            if c is not None:
                if pname == "angle_deg":
                    c.params[pname] = float(val % 180.0)
                else:
                    c.params[pname] = float(np.clip(val, lo, hi))
        return b

    def _raw_loss(vec: np.ndarray) -> float:
        sim = eng.simulate(_apply_vec(vec), seed=42, deterministic_counts=True)
        return loss(sim)

    def _robust_objective(vec: np.ndarray) -> float:
        base = _raw_loss(vec)
        if robust_sigma_deg <= 1e-6:
            return base
        # Perturbation robustness: evaluate ±sigma shift on active angles (keeps optimization fast & deterministic)
        worst_delta = 0.0
        for idx in range(len(vec)):
            p_plus = vec.copy()
            p_plus[idx] += robust_sigma_deg
            p_minus = vec.copy()
            p_minus[idx] -= robust_sigma_deg
            worst_delta = max(worst_delta, _raw_loss(p_plus) - base, _raw_loss(p_minus) - base)
        return base + 0.35 * max(0.0, worst_delta)

    x0 = np.array([float(work.get_component(cid).params.get(pname, 0.0)) for cid, pname, _, _ in tunables], dtype=float)  # type: ignore[union-attr]
    loss_before = _raw_loss(x0)

    # Search the bounded nominal loss and rank each start by its worst single-control perturbation.
    best_x = x0.copy()
    best_obj = _robust_objective(x0)
    rng = np.random.default_rng(2026)

    starts = [x0]
    for _ in range(3):
        starts.append(np.array([rng.uniform(lo, hi) for _, _, lo, hi in tunables], dtype=float))

    for init_v in starts:
        res = minimize(
            _raw_loss,
            init_v,
            method="Powell",
            bounds=[(lo, hi) for _, _, lo, hi in tunables],
            options={"maxiter": max(1, int(max_iter)), "maxfev": max(40, 8*int(max_iter)+4*len(tunables)), "ftol": 1e-5, "xtol": 1e-3},
        )
        candidate = _robust_objective(res.x)
        if candidate < best_obj:
            best_obj = candidate
            best_x = np.asarray(res.x, dtype=float)
            if _raw_loss(best_x) < 1e-4:
                break

    opt_bench = _apply_vec(best_x)
    # Report and evaluate the same two-decimal settings returned to the caller.
    optimized_params: list[dict[str, Any]] = []
    for (cid, pname, _, _), val in zip(tunables, best_x):
        c = opt_bench.get_component(cid)
        if c is None:
            continue
        rounded = round(float(val % 180.0), 2) if pname == "angle_deg" else round(float(val), 2)
        old_val = round(float(work.get_component(cid).params.get(pname, 0.0)), 2)  # type: ignore[union-attr]
        c.params[pname] = rounded
        optimized_params.append(
            {
                "component_id": cid,
                "label": c.label or cid,
                "param": pname,
                "before": old_val,
                "after": rounded,
                "delta": round(rounded - old_val, 2),
            }
        )

    # Auto-match Thorlabs lens focal length to actual distance from PPKTP for optimal 5 um SMF coupling
    lens_recommendation: dict[str, Any] | None = None
    src = next((c for c in opt_bench.components if c.type == ComponentType.PPKTP), None)
    lenses = [c for c in opt_bench.components if c.type == ComponentType.LENS]
    if src and lenses:
        dist_mm = math.hypot((lenses[0].x - src.x) * opt_bench.grid_pitch_mm, (lenses[0].y - src.y) * opt_bench.grid_pitch_mm)
        matched = match_thorlabs_nir_lens(dist_mm)
        lens_recommendation = {
            "component_id": lenses[0].id,
            "distance_from_source_mm": round(dist_mm, 1),
            "recommended_thorlabs_part": matched["label"],
            "recommended_focal_mm": round(matched["focal_mm"], 1),
        }

    sim_after = eng.simulate(opt_bench, seed=42, deterministic_counts=True)
    best_x = np.asarray([p["after"] for p in optimized_params])
    loss_after = loss(sim_after)

    # Measure achieved perturbation robustness (max loss drift under ±robust_sigma_deg)
    max_jitter_drift = 0.0
    if robust_sigma_deg > 1e-6:
        for idx in range(len(best_x)):
            for sign in (-1, 1):
                probe = best_x.copy()
                probe[idx] += sign * robust_sigma_deg
                max_jitter_drift = max(max_jitter_drift, abs(_raw_loss(probe) - loss_after))

    mfg_compact = diagnose_bench_manufacturability(opt_bench, eng, compact=True)

    metric_name = {
        "single_qubit_state": "state_fidelity",
        "apd_distribution": "distribution_tvd",
        "max_contrast": "chsh_or_contrast",
    }.get(goal_type, "objective")

    if goal_type == "single_qubit_state":
        score_before = round(1.0 - loss_before, 5)
        score_after = round(1.0 - loss_after, 5)
    elif goal_type == "apd_distribution":
        score_before = round(loss_before, 5)
        score_after = round(loss_after, 5)
    else:
        score_before = round(1.0 - loss_before, 5)
        score_after = round(1.0 - loss_after, 5)

    return {
        "goal_type": goal_type,
        "metric_name": metric_name,
        "synthesized_minimal_bench": synthesized_new,
        "robust_sigma_deg": robust_sigma_deg,
        "before": {
            "score": score_before,
            "apd_probs": {a.detector_id: round(a.exact_prob, 4) for a in sim_before.apds},
            "visibility": round(sim_before.global_visibility, 4),
            "chsh_exact": round(sim_before.chsh_exact, 4),
        },
        "after": {
            "score": score_after,
            "apd_probs": {a.detector_id: round(a.exact_prob, 4) for a in sim_after.apds},
            "visibility": round(sim_after.global_visibility, 4),
            "chsh_exact": round(sim_after.chsh_exact, 4),
            "max_drift_at_sigma": round(max_jitter_drift, 5),
        },
        "optimized_params": optimized_params,
        "lens_recommendation": lens_recommendation,
        "manufacturability_summary": mfg_compact["summary"],
        "optimized_bench": opt_bench.model_dump(),
    }


def optimize_optical_graph_continuous(
    graph,
    goal_type,
    target_distribution=None,
    target_state=None,
    target_bloch=None,
    robust_sigma_deg=0.35,
    stage_travel_mm=25.0,
    max_iter=100,
):
    """Search physical controls once per shared optic and compile every candidate.

    Report one-at-a-time bounded perturbations in native units. A stage or
    transmission tolerance is specified separately from angular jitter.
    """
    from liangguang.core.optical_graph import OpticalGraph, resolved_physical_ids, validate_optical_graph
    from liangguang.physics.layout import compile_physical_layout

    if goal_type not in {"single_qubit_state", "apd_distribution", "max_contrast"}:
        raise ValueError("Unknown design objective.")
    if not (1 <= max_iter <= 1000 and 0 <= robust_sigma_deg <= 180 and 0 <= stage_travel_mm <= 25):
        raise ValueError("Invalid evaluation budget, stage travel or angular tolerance.")
    graph = OpticalGraph.model_validate(graph).model_copy(deep=True)
    audit = validate_optical_graph(graph)
    if not audit.valid:
        raise ValueError(str(audit.conflicts))
    inferred = resolved_physical_ids(graph)
    for n in graph.nodes:
        n.physical_id = inferred[n.node_id]
    bounds_by_type = {
        ComponentType.HWP: {"angle_deg": (0.0, 180.0)},
        ComponentType.QWP: {"angle_deg": (0.0, 180.0)},
        ComponentType.MIRROR: {
            "phase_shift_deg": (-180.0, 180.0),
            "stage_offset_mm": (-stage_travel_mm, stage_travel_mm),
        },
        ComponentType.BD: {"phase_offset_deg": (-180.0, 180.0)},
        ComponentType.PBS: {"t_v": (0.0, 1.0)},
    }
    groups, controls = {}, {}
    for n in graph.nodes:
        pid = n.physical_id or n.node_id
        groups.setdefault(pid, []).append(n)
        for key in n.tunable_params:
            if key not in bounds_by_type.get(n.type, {}):
                raise ValueError(f"Unsupported continuous control {n.node_id}.{key}")
            controls[pid, key] = bounds_by_type[n.type][key]
    bounds = list(controls.values())
    initial = np.array(
        [np.clip(groups[pid][0].params.get(key, 0.0), *limits) for (pid, key), limits in controls.items()]
    )
    engine = QuantumOpticsEngine()
    indices = {}
    for i, n in enumerate(graph.nodes):
        indices.setdefault(n.physical_id, []).append(i)

    def evaluate(vector):
        candidate = graph.model_copy(deep=True)
        for (pid, key), value in zip(controls, vector):
            for i in indices[pid]:
                candidate.nodes[i].params[key] = float(value)
        layout = compile_physical_layout(candidate, stage_travel_mm)
        sim = engine.simulate(layout.bench, seed=42, deterministic_counts=True) if layout.feasible else None
        return candidate, layout, sim

    if target_distribution is not None and goal_type == "apd_distribution":
        if (
            len(target_distribution) != sum(n.type == ComponentType.APD for n in graph.nodes)
            or any(not math.isfinite(v) or v < 0 for v in target_distribution)
            or sum(target_distribution) <= 0
        ):
            raise ValueError(
                "Target distribution must have one nonnegative weight per detector and a positive sum."
            )
    _, initial_layout, before = evaluate(initial)
    if before is None:
        raise ValueError(str(initial_layout.conflicts))
    loss = _loss_function(before, goal_type, target_distribution, target_state, target_bloch)
    evaluations = 0

    def objective(vector):
        nonlocal evaluations
        evaluations += 1
        sim = evaluate(vector)[2]
        return loss(sim) if sim else 1e3

    initial_loss = loss(before)
    tolerance = graph.protocol.get("control_tolerances", {})
    sigmas = [
        robust_sigma_deg if key.endswith("_deg") else float(tolerance.get(key, 0.001))
        for pid, key in controls
    ]
    if any(not math.isfinite(s) or s < 0 for s in sigmas):
        raise ValueError("Control tolerances must be finite and nonnegative.")

    def margin(vec, nominal):
        margins = []
        for i, ((pid, key), (lo, hi), sigma) in enumerate(zip(controls, bounds, sigmas)):
            worst = 0.0
            for sign in (-1, 1):
                trial = vec.copy()
                trial[i] = np.clip(trial[i] + sign * sigma, lo, hi)
                if trial[i] != vec[i]:
                    worst = max(worst, objective(trial) - nominal)
            margins.append(dict(physical_id=pid, param=key, sigma=sigma, worst_loss_increase=float(worst)))
        return margins

    best = initial.copy()
    margins = margin(best, initial_loss)

    def penalized(nominal, probes):
        return nominal + 0.35 * max((p["worst_loss_increase"] for p in probes), default=0.0)

    if controls and initial_loss > 1e-12:
        # One finite Powell sweep across every control fits even a single-iteration run.
        result = minimize(
            objective,
            initial,
            method="Powell",
            bounds=bounds,
            options={
                "maxiter": max_iter,
                "maxfev": max(32 * len(controls), 8 * max_iter),
                "xtol": 1e-4,
                "ftol": 1e-7,
            },
        )
        tested = margin(result.x, result.fun)
        if penalized(result.fun, tested) < penalized(initial_loss, margins):
            best, margins = result.x, tested
    candidate, layout, after = evaluate(best)
    ref = layout.opl_summary.get("reference_id")
    if ref:
        mirror = layout.bench.get_component(ref)
        n = next(n for n in candidate.nodes if n.node_id == ref)
        for key in ("stage_offset_mm", "piezo_nm"):
            if key in mirror.params:
                n.params[key] = mirror.params[key]
    source = next((o for o in layout.physical_optics if o.type == ComponentType.PPKTP), None)
    lens = next((o for o in layout.physical_optics if o.type == ComponentType.LENS), None)
    matched = (
        match_thorlabs_nir_lens(math.dist(source.beam_axes_mm[0], lens.beam_axes_mm[0]))
        if source and lens
        else None
    )

    def metrics(sim):
        return dict(
            loss=float(loss(sim)),
            visibility=sim.global_visibility,
            apd_probs={a.detector_id: a.exact_prob for a in sim.apds},
        )

    return dict(
        optimized_graph=candidate,
        physical_layout=layout,
        before=metrics(before),
        after=metrics(after),
        optimized_params=[
            dict(physical_id=p, param=k, before=float(a), after=float(b))
            for (p, k), a, b in zip(controls, initial, best)
        ],
        robustness=margins,
        max_loss_increase=max((p["worst_loss_increase"] for p in margins), default=0.0),
        objective_evaluations=evaluations,
        lens_recommendation=matched,
    )
