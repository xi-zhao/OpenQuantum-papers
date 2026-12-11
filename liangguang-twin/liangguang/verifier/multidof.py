"""Score calibrated instruments with verifier-owned inputs and raw physical outputs."""

import numpy as np

from liangguang.core.catalog import COMPONENT_CATALOG
from liangguang.core.spatial import SpatialIndex
from liangguang.physics.cv_gaussian import epr_metrics, homodyne_frame
from liangguang.physics.dof_analysis import simulate
from liangguang.physics.engine import QuantumOpticsEngine
from liangguang.physics.multidof import Mode, _propagate
from liangguang.tasks.multidof_tasks import CHALLENGES, reference


def franson(bench):
    probes = []
    side_error = 0.0
    for a, b in ((0, -45), (0, 45), (90, -45), (90, 45), (0, 0), (90, 0)):
        trial = bench.model_copy(deep=True)
        for c, angle in zip(
            (c for c in trial.components if c.type.value == "DELAY_LINE"), (a, b)
        ):
            c.params["phase_deg"] += angle
        sim = simulate(trial)
        probs = sim.multidof["franson_middle_slot_probs"]
        total = sum(probs.values())
        probes.append(
            sum(
                (1 if k.split(",")[0][-1] == k[-1] else -1) * p
                for k, p in probs.items()
            )
            / total
            if total
            else 0.0
        )
        for pair in sim.coincidences:
            for t in (-1, 1):
                side_error = max(
                    side_error, abs(pair.delta_t_probs.get(t, 0.0) - 1 / 16)
                )
    return dict(
        chsh=sum(probes[:3]) - probes[3],
        visibility=float(np.hypot(*probes[4:])),
        max_side_peak_error=side_error,
    )


def spin_amplitudes(bench):
    """Coherent port/spin/OAM amplitudes for the fixed horizontal input."""
    source = bench.get_component("s")
    grid = SpatialIndex((c.x, c.y, c) for c in bench.components)
    p = {
        c.id: COMPONENT_CATALOG[c.type].default_params | c.params
        for c in bench.components
    }
    ports, _, _ = _propagate(
        QuantumOpticsEngine(),
        bench,
        source,
        grid,
        p,
        "signal",
        [Mode(0, 0, 0, 0)],
        np.diag([1, 0]),
        None,
    )
    return {
        (name, ray): matrix[:, 0]
        for (port, name, ray), matrix in ports.items()
        if port == "detected"
    }


def oam(bench, ideal):
    target, actual = spin_amplitudes(ideal), spin_amplitudes(bench)
    overlap = sum(np.vdot(v, actual[k]) for k, v in target.items() if k in actual)
    contrasts = []
    for ell, port in ((0, "odd"), (1, "even")):
        trial = bench.model_copy(deep=True)
        trial.get_component("s").params["initial_l"] = ell
        contrasts.append(
            sum(
                (1 if d.detector_id == port else -1) * d.exact_prob
                for d in simulate(trial).apds
            )
        )
    return dict(
        parity_contrast=min(contrasts), spin_orbit_fidelity=float(abs(overlap) ** 2)
    )


def bsm(bench, ideal):
    accuracy = []
    supports = set()
    for bell in ("phi_plus", "phi_minus", "psi_plus", "psi_minus"):
        ideal.get_component("s").params["entangled_state"] = bell
        signature = {
            (c.apd_a, c.apd_b)
            for c in simulate(ideal).coincidences
            if c.exact_prob > 1e-10
        }
        if len(signature) != 4 or signature & supports:
            raise ValueError("Reference Bell signatures overlap or are incomplete")
        supports.update(signature)
        trial = bench.model_copy(deep=True)
        trial.get_component("s").params["entangled_state"] = bell
        accuracy.append(
            sum(
                c.exact_prob
                for c in simulate(trial).coincidences
                if (c.apd_a, c.apd_b) in signature
            )
        )
    return dict(
        worst_bell_accuracy=min(accuracy), mean_bell_accuracy=float(np.mean(accuracy))
    )


def evaluate(task, bench):
    template, _, thresholds = CHALLENGES[task]
    if template == "franson":
        metrics = franson(bench)
    elif template == "oam_parity":
        metrics = oam(bench, reference(task))
    elif template == "hyper_bsm":
        metrics = bsm(bench, reference(task))
    elif template == "walk_3d":
        sim = simulate(bench)
        target = {(d.y, d.z): d.exact_prob for d in simulate(reference(task)).apds}
        metrics = dict(
            bhattacharyya=sum(
                np.sqrt(d.exact_prob * target[(d.y, d.z)]) for d in sim.apds
            ),
            max_completeness_residual=sim.multidof["completeness_residual"],
        )
    elif template == "qfp":
        gate = simulate(bench).multidof.get("qfp", {})
        metrics = dict(
            gate_fidelity=gate.get("gate_fidelity", 0),
            success_probability=gate.get("success_probability", 0),
            max_completeness_residual=gate.get("probe_completeness_residual", 1),
        )
    else:
        cv = simulate(bench).multidof["cv"]
        probe = cv["differential_phase_qfi"]["mix"]
        metrics = dict(
            qfi=probe["qfi"],
            sql=probe["sql"],
            min_qfi_over_sql=probe["qfi"] / probe["sql"],
            max_duan_simon_normalized=epr_metrics(homodyne_frame(bench, cv))[
                "duan_simon_normalized"
            ],
            min_uncertainty_eigenvalue=cv["min_uncertainty_eigenvalue"],
        )
        physical = (
            metrics["min_uncertainty_eigenvalue"]
            >= thresholds["min_uncertainty_eigenvalue"]
        )
        epr = (
            metrics["max_duan_simon_normalized"]
            < thresholds["max_duan_simon_normalized"]
        )
        metrology = metrics["min_qfi_over_sql"] >= thresholds["min_qfi_over_sql"]
        return metrics, physical and (epr or metrology)
    passed = all(
        metrics[k] < v if k.startswith("max_") else metrics[k] >= v
        for k, v in thresholds.items()
    )
    return metrics, passed
