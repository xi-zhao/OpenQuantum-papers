"""Multi-DOF continuous parameter optimizer and laboratory tolerance stress tester.

Supports optimizing continuous optical knobs across all 23 LiangGuang Twin devices
(waveplates, BD/mirror phases, q-plates, Dove prisms, delay lines, EOM RF/time controls,
pulse shaper spectral phases, squeezer dB/angle, homodyne LO phase, and BS reflectivity)
using deterministic multi-start Powell optimization with strict physical bounds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from scipy.optimize import minimize

from liangguang.core.types import BenchState, ComponentType


@dataclass(frozen=True)
class TunableKnob:
    """One bounded continuous optical control parameter on a bench component."""

    component_id: str
    param_name: str
    lower: float
    upper: float
    nested_key: str | None = None
    init_val: float = 0.0

    @property
    def label(self) -> str:
        if self.nested_key is not None:
            return f"{self.component_id}.{self.param_name}[{self.nested_key}]"
        return f"{self.component_id}.{self.param_name}"


def _read_knob(bench: BenchState, knob: TunableKnob) -> float:
    comp = bench.get_component(knob.component_id)
    if comp is None:
        return knob.init_val
    if knob.nested_key is not None:
        container = comp.params.get(knob.param_name, {})
        if isinstance(container, dict) and knob.nested_key in container:
            return float(container[knob.nested_key])
        return knob.init_val
    return float(comp.params.get(knob.param_name, knob.init_val))


def _write_knob(bench: BenchState, knob: TunableKnob, value: float) -> None:
    comp = bench.get_component(knob.component_id)
    if comp is None:
        return
    clamped = float(np.clip(value, knob.lower, knob.upper))
    if knob.nested_key is not None:
        container = dict(comp.params.get(knob.param_name) or {})
        container[knob.nested_key] = clamped
        comp.params[knob.param_name] = container
    else:
        comp.params[knob.param_name] = clamped


def extract_tunable_knobs(
    bench: BenchState,
    *,
    include_types: set[ComponentType] | None = None,
) -> list[TunableKnob]:
    """Discover tunable continuous knobs across all 23 device types on a BenchState."""
    knobs: list[TunableKnob] = []
    for c in bench.components:
        if c.locked:
            continue
        if include_types is not None and c.type not in include_types:
            continue
        p = c.params
        if c.type in (ComponentType.HWP, ComponentType.QWP):
            knobs.append(TunableKnob(c.id, "angle_deg", 0.0, 180.0, init_val=float(p.get("angle_deg", 0.0))))
        elif c.type == ComponentType.QPLATE:
            knobs.append(TunableKnob(c.id, "delta_deg", 0.0, 360.0, init_val=float(p.get("delta_deg", 180.0))))
            knobs.append(TunableKnob(c.id, "alpha0_deg", 0.0, 180.0, init_val=float(p.get("alpha0_deg", 0.0))))
        elif c.type == ComponentType.DOVE:
            knobs.append(TunableKnob(c.id, "angle_deg", 0.0, 180.0, init_val=float(p.get("angle_deg", 0.0))))
        elif c.type == ComponentType.DELAY_LINE:
            knobs.append(TunableKnob(c.id, "phase_deg", -180.0, 180.0, init_val=float(p.get("phase_deg", 0.0))))
        elif c.type == ComponentType.EOM:
            mode = str(p.get("mode", "time_pol"))
            if mode == "rf_freq":
                knobs.append(
                    TunableKnob(
                        c.id,
                        "rf_mod_depth_rad",
                        0.05,
                        2.4,
                        init_val=float(p.get("rf_mod_depth_rad", 0.8)),
                    )
                )
                knobs.append(
                    TunableKnob(
                        c.id,
                        "rf_phase_deg",
                        -180.0,
                        180.0,
                        init_val=float(p.get("rf_phase_deg", 0.0)),
                    )
                )
            elif mode == "time_phase":
                knobs.append(TunableKnob(c.id, "phase_deg", -180.0, 180.0, init_val=float(p.get("phase_deg", 0.0))))
            else:
                if isinstance(p.get("bin_angles_deg"), dict) and p["bin_angles_deg"]:
                    for bk in sorted(p["bin_angles_deg"]):
                        knobs.append(
                            TunableKnob(
                                c.id,
                                "bin_angles_deg",
                                0.0,
                                180.0,
                                nested_key=str(bk),
                                init_val=float(p["bin_angles_deg"][bk]),
                            )
                        )
                else:
                    knobs.append(TunableKnob(c.id, "angle_deg", 0.0, 180.0, init_val=float(p.get("angle_deg", 0.0))))
        elif c.type == ComponentType.PULSE_SHAPER:
            sp = p.get("spectral_phases_deg")
            if isinstance(sp, dict) and sp:
                for bk in sorted(sp, key=lambda x: int(x))[:4]:
                    knobs.append(
                        TunableKnob(
                            c.id,
                            "spectral_phases_deg",
                            -180.0,
                            180.0,
                            nested_key=str(bk),
                            init_val=float(sp[bk]),
                        )
                    )
        elif c.type == ComponentType.SQUEEZER:
            knobs.append(TunableKnob(c.id, "squeezing_db", 0.5, 9.0, init_val=float(p.get("squeezing_db", 4.5))))
        elif c.type == ComponentType.HOMODYNE:
            knobs.append(TunableKnob(c.id, "lo_phase_deg", 0.0, 180.0, init_val=float(p.get("lo_phase_deg", 0.0))))
        elif c.type == ComponentType.BS:
            knobs.append(TunableKnob(c.id, "reflectivity", 0.01, 0.95, init_val=float(p.get("reflectivity", 0.5))))
        elif c.type == ComponentType.MIRROR and "phase_shift_deg" in p:
            knobs.append(TunableKnob(c.id, "phase_shift_deg", -180.0, 180.0, init_val=float(p.get("phase_shift_deg", 0.0))))
    return knobs


def optimize_multidof_bench(
    bench: BenchState,
    loss_fn: Callable[[BenchState], float],
    knobs: list[TunableKnob] | None = None,
    *,
    seed: int = 42,
    restarts: int = 3,
    max_evals: int = 160,
    early_stop_loss: float = 1e-6,
    randomize_initial: bool = True,
) -> dict[str, Any]:
    """Deterministic multi-start bounded Powell optimizer over multi-DOF optical knobs."""
    active_knobs = list(knobs) if knobs is not None else extract_tunable_knobs(bench)
    base = bench.model_copy(deep=True)
    if not active_knobs:
        loss0 = float(loss_fn(base))
        return {
            "bench": base,
            "loss_before": loss0,
            "loss_after": loss0,
            "evaluations": 1,
            "converged": True,
            "best_params": {},
        }

    rng = np.random.default_rng(seed)
    bounds = [(k.lower, k.upper) for k in active_knobs]
    x_init = np.array([_read_knob(base, k) for k in active_knobs], dtype=np.float64)

    evals = 0
    best_loss = float("inf")
    best_x = x_init.copy()

    def apply_vec(vec: np.ndarray) -> BenchState:
        trial = base.model_copy(deep=True)
        for k, v in zip(active_knobs, vec):
            _write_knob(trial, k, float(v))
        return trial

    def objective(vec: np.ndarray) -> float:
        nonlocal evals, best_loss, best_x
        if evals >= max_evals:
            return best_loss + 1.0
        clipped = np.array([np.clip(v, lo, hi) for v, (lo, hi) in zip(vec, bounds)], dtype=np.float64)
        trial = apply_vec(clipped)
        val = float(loss_fn(trial))
        evals += 1
        if np.isfinite(val) and val < best_loss:
            best_loss = val
            best_x = clipped.copy()
        return val if np.isfinite(val) else 1e6

    loss_before = objective(x_init)

    per_restart = max(1, (max_evals - 1) // max(1, restarts))
    for r in range(restarts):
        if evals >= max_evals or best_loss <= early_stop_loss:
            break
        if r == 0 and not randomize_initial:
            start = x_init.copy()
        else:
            start = np.array(
                [rng.uniform(lo, hi) for lo, hi in bounds],
                dtype=np.float64,
            )
            if r == 0 and evals < max_evals:
                loss_before = objective(start)
        remaining = min(per_restart, max_evals - evals)
        if remaining <= 0:
            break
        minimize(
            objective,
            start,
            method="Powell",
            bounds=bounds,
            options={"maxfev": remaining, "ftol": 1e-6, "xtol": 1e-4},
        )

    best_bench = apply_vec(best_x)
    return {
        "bench": best_bench,
        "loss_before": round(float(loss_before), 8),
        "loss_after": round(float(best_loss), 8),
        "evaluations": evals,
        "converged": bool(best_loss < loss_before or best_loss <= early_stop_loss),
        "best_params": {k.label: round(float(v), 5) for k, v in zip(active_knobs, best_x)},
    }


def evaluate_tolerance_robustness(
    bench: BenchState,
    metric_fn: Callable[[BenchState], float],
    *,
    seed: int = 42,
    trials: int = 8,
    angle_sigma_deg: float = 0.2,
    phase_sigma_deg: float = 0.5,
    bs_rel_sigma: float = 0.005,
) -> dict[str, Any]:
    """Monte Carlo tolerance stress test under realistic lab mount/phase/reflectivity jitter."""
    rng = np.random.default_rng(seed)
    nominal = float(metric_fn(bench))
    samples: list[float] = []
    for _ in range(trials):
        perturbed = bench.model_copy(deep=True)
        for c in perturbed.components:
            p = c.params
            if c.type in (ComponentType.HWP, ComponentType.QWP, ComponentType.DOVE):
                if "angle_deg" in p:
                    p["angle_deg"] = float(p["angle_deg"]) + float(rng.normal(0.0, angle_sigma_deg))
            elif c.type == ComponentType.QPLATE:
                if "delta_deg" in p:
                    p["delta_deg"] = float(p["delta_deg"]) + float(rng.normal(0.0, phase_sigma_deg))
                if "alpha0_deg" in p:
                    p["alpha0_deg"] = float(p["alpha0_deg"]) + float(rng.normal(0.0, angle_sigma_deg))
            elif c.type in (ComponentType.DELAY_LINE, ComponentType.MIRROR):
                if "phase_deg" in p:
                    p["phase_deg"] = float(p["phase_deg"]) + float(rng.normal(0.0, phase_sigma_deg))
                if "phase_shift_deg" in p:
                    p["phase_shift_deg"] = float(p["phase_shift_deg"]) + float(rng.normal(0.0, phase_sigma_deg))
            elif c.type == ComponentType.EOM:
                if "rf_phase_deg" in p:
                    p["rf_phase_deg"] = float(p["rf_phase_deg"]) + float(rng.normal(0.0, phase_sigma_deg))
                if "rf_mod_depth_rad" in p:
                    p["rf_mod_depth_rad"] = max(
                        0.01, float(p["rf_mod_depth_rad"]) * (1.0 + float(rng.normal(0.0, bs_rel_sigma)))
                    )
                if "angle_deg" in p:
                    p["angle_deg"] = float(p["angle_deg"]) + float(rng.normal(0.0, angle_sigma_deg))
            elif c.type == ComponentType.BS:
                if "reflectivity" in p:
                    r0 = float(p["reflectivity"])
                    p["reflectivity"] = float(np.clip(r0 * (1.0 + rng.normal(0.0, bs_rel_sigma)), 0.005, 0.995))
            elif c.type == ComponentType.HOMODYNE:
                if "lo_phase_deg" in p:
                    p["lo_phase_deg"] = float(p["lo_phase_deg"]) + float(rng.normal(0.0, phase_sigma_deg))
        samples.append(float(metric_fn(perturbed)))
    arr = np.array(samples, dtype=np.float64)
    return {
        "nominal": round(nominal, 6),
        "mean": round(float(np.mean(arr)), 6),
        "min": round(float(np.min(arr)), 6),
        "std": round(float(np.std(arr)), 6),
        "trials": trials,
        "angle_sigma_deg": angle_sigma_deg,
        "phase_sigma_deg": phase_sigma_deg,
    }
