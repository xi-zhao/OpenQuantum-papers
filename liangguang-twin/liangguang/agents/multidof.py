"""Landmark calibration baseline using public device coordinates and measurements."""

from math import atan2, degrees
from liangguang.core.types import Action


def calibration_action(obs, memory):
    controls = obs.target_metadata["controls"]
    if obs.task_id == "md_franson_chsh" and obs.step < 2:
        # Fit the two quadratures of the relative-time-zero click fringe. Its
        # incoherent pedestal cancels in the signed correlator.
        counts = [
            (c.apd_a[-1] == c.apd_b[-1], c.delta_t_counts.get(0, 0))
            for c in obs.coincidences
        ]
        correlation = sum(n if same else -n for same, n in counts) / max(
            1, sum(n for _, n in counts)
        )
        cid = next(cid for cid, k in controls.items() if k == "phase_deg")
        if obs.step == 0:
            memory["in_phase"] = correlation
            phase = 90.0
        else:
            phase = degrees(atan2(correlation, memory["in_phase"]))
        return Action(
            action_type="set_param",
            params=dict(component_id=cid, param="phase_deg", value=phase),
        )
    if obs.step:
        return Action(action_type="submit_solution")
    settings = []
    for c in obs.bench.components:
        key = controls.get(c.id)
        if not key:
            continue
        if key == "angle_deg":
            value = (90.0 if c.y < 6 else 0.0) if c.type.value == "DOVE" else 22.5
        elif key == "spectral_phases_deg":
            value = {k: 180.0 if int(k) > 0 else 0.0 for k in c.params[key]}
        else:
            value = {
                "delta_deg": 180.0,
                "rf_mod_depth_rad": 0.8288,
                "displacement_dir": 1,
                "lo_phase_deg": 0.0,
                "reflectivity": 0.0,
            }[key]
        settings.append(dict(op="set_param", component_id=c.id, param=key, value=value))
    return Action(action_type="batch_edit", params=dict(operations=settings))
