"""Blind paired measurements on editable, calibrated multi-DOF instruments."""

from collections import Counter
from copy import deepcopy
from math import asin, pi

import numpy as np
from pydantic import BaseModel

from liangguang.core.types import BenchState
from liangguang.discovery import multidof_discovery as blank
from liangguang.discovery.inventory import (
    audit_bench_against_inventory,
    default_assumed_lab_inventory,
)
from liangguang.env import exploration_guidance as guide
from liangguang.env.exploration_physics import ORIGIN
from liangguang.phase2.adjudicate import NULL, paired_stats
from liangguang.phase2.seal import commitment
from liangguang.tasks.multidof_tasks import (
    EDITABLE,
    TEMPLATES,
    check_controls,
    control,
    reference,
)
from liangguang.physics.cv_gaussian import homodyne_frame
from liangguang.physics.dof_analysis import simulate

ARENA = "multidof_discovery"
REPRODUCED = "CALIBRATED_INTERVENTION_ONLY"
CONTROL_SLOTS = 128
BIN_KEYS = ("spectral_phases_deg", "bin_phases_deg", "bin_angles_deg")
ACTION_HELP = {
    "propose_bench": "template | bench | blank_task | operation=append_optic {socket,kind,settings} or tune_knobs {cid,param,value}",
    "prune_and_simplify": "Remove added optics with equivalent resolved output statistics",
    "measure_pilot": "trials (incident photons for discrete optics, quadrature shots for homodyne)",
    "run_intervention": "intervention_type, component_id, optional value and trials per arm",
    "check_novelty_and_baselines": "trials per instrument; compare the current candidate and nominal template",
    "seal_and_submit_claim": "blank task: candidate_id. Calibration: hypothesis_id, optional candidate_id and baseline_id",
}
INTERVENTIONS = {
    "delay_phase_shift": ("DELAY_LINE", "phase_deg", 120.0),
    "rf_eom_detune": ("EOM", "rf_mod_depth_rad", -0.45),
    "dove_angle_shift": ("DOVE", "angle_deg", 45.0),
    "homodyne_lo_shift": ("HOMODYNE", "lo_phase_deg", 90.0),
    "vbd_block": ("BD", "transmission", 0.0),
}


def template(name):
    if name not in TEMPLATES:
        raise ValueError("Select a listed multi-DOF template")
    b = reference(TEMPLATES[name])
    b.graph_metadata = {"template": name}
    for c in b.components:
        if c.type.value == "BD":
            c.params.setdefault("displacement_dir", 1)
        if c.type.value == "DELAY_LINE":
            c.params.setdefault("phase_deg", 0.0)
    return b


def inventory():
    inv = default_assumed_lab_inventory("full_dof")
    # Stock sufficient physical copies for each published instrument, one at a time.
    for name in TEMPLATES:
        counts = Counter(c.type for c in template(name).components)
        for item in inv.items:
            item.quantity = max(item.quantity, counts[item.component_type])
    return inv


def knobs(b):
    name = b.graph_metadata.get("template")
    return {
        c.id: control(c)
        for c in b.components
        if (not name or c.type.value in EDITABLE[name]) and control(c) in c.params
    }


def control_fields(b):
    allowed = knobs(b)
    for c in b.components:
        if c.id in allowed:
            yield c, allowed[c.id]
        for key in BIN_KEYS:
            if key != allowed.get(c.id) and c.params.get(key):
                yield c, key


def targets(b):
    return {
        name: [
            c.id
            for c in b.components
            if c.type.value == kind
            and (kind != "BD" or c.params.get("walkoff_axis") == "V")
            and (kind != "EOM" or c.params.get("mode") == "rf_freq")
        ]
        for name, (kind, _, _) in INTERVENTIONS.items()
    }


def proposed_layout(env, raw):
    """Keep the calibrated inputs and readout labels; validate newly mounted stock."""
    b = BenchState.model_validate(raw)
    name = b.graph_metadata.get("template", env._bench.graph_metadata["template"])
    ref = template(name)
    if set(b.graph_metadata) - {"template"}:
        raise ValueError("Submit public optical devices with a template identifier")
    b.graph_metadata["template"] = name
    if not (1 <= b.width <= 64 and 1 <= b.height <= 64 and len(b.components) <= 64):
        raise ValueError("Bench exceeds 64 cells per axis or 64 components")
    if len({c.id for c in b.components}) != len(b.components):
        raise ValueError("Duplicate device ID")
    if len({(c.x, c.y, c.z) for c in b.components}) != len(b.components):
        raise ValueError("Overlapping mounts")
    base = ref.model_copy(deep=True)
    base.components = []
    extras = []
    required = {
        c.id
        for c in ref.components
        if c.type.value in ("PPKTP", "SQUEEZER", "APD", "HOMODYNE")
    }
    for c in b.components:
        if (
            not 0 <= c.x < b.width
            or not 0 <= c.y < b.height
            or len(c.id) > 48
            or c.hidden_params
        ):
            raise ValueError("Use in-bounds mounts with public settings")
        old = ref.get_component(c.id)
        if not old:
            if c.type.value in ("PPKTP", "SQUEEZER"):
                raise ValueError("The illumination source is fixed")
            extras.append(c)
            continue
        if old.type != c.type:
            raise ValueError("Device identity changed")
        required.discard(c.id)
        # A calibrated unit retains its specifications at its new socket.
        unit = old.model_copy(deep=True)
        unit.x, unit.y, unit.z = c.x, c.y, c.z
        unit.hidden_params = {}
        base.components = [unit]
        knob = knobs(base)
        check_controls(base, base.model_copy(update={"components": [c]}), knob)
        c.hidden_params = dict(old.hidden_params)
    if required:
        raise ValueError("Keep the source and labelled measurement ports")
    capacity = {i.component_type: i.quantity for i in env.inventory.items}
    if any(
        n > capacity[kind] for kind, n in Counter(c.type for c in b.components).items()
    ):
        raise ValueError("Inventory quantity exceeded")
    if extras:
        audit = audit_bench_against_inventory(
            b.model_copy(update={"components": extras}), env.inventory
        )
        if not audit["passed"]:
            raise ValueError(str(audit["violations"]))
    check_controls(b, b, knobs(b))
    # Compile and check that the declared endpoint can still be acquired.
    numeric_controls(b)
    measure(b, 24, 0, 0)
    return b


def proposal(env, p):
    if set(p) == {"blank_task"}:
        if env._book["leaderboard"] or env.remaining != env.photon_budget:
            raise ValueError("Start a fresh blank session before probing")
        from liangguang.discovery.kernel import AtomicOpticalGenerator

        generator = AtomicOpticalGenerator(blank.inventory())
        b = blank.start(p["blank_task"], generator)
        env.inventory, env.generator = generator.inventory, generator
        return b
    if "blank_task" in env._bench.graph_metadata:
        if p.get("operation") in ("append_optic", "branch_splitter"):
            args = p["params"]
            guide.require(args, "socket", "kind")
            if (
                p["operation"] == "branch_splitter"
                and args["kind"] not in env.generator.splitters
            ):
                raise ValueError("Expected branching optic")
            b = env._bench.model_copy(deep=True)
            blank.append(b, env.generator, **args)
            numeric_controls(b)
            return b
        if p.get("operation") != "tune_knobs":
            raise ValueError("Use incremental moves on the single-source bench")
    if set(p) == {"bench"}:
        return proposed_layout(env, p["bench"])
    if set(p) == {"template"}:
        return template(p["template"])
    if set(p) != {"operation", "params"} or p["operation"] != "tune_knobs":
        raise ValueError("Choose a template or tune_knobs with cid, param, value")
    args = p["params"]
    guide.require(args, "cid", "param", "value")
    b = env._bench.model_copy(deep=True)
    cid, key = args["cid"], args["param"]
    if (cid, key) not in {(c.id, k) for c, k in control_fields(b)}:
        raise ValueError("Choose a listed control")
    b.get_component(cid).params[key] = deepcopy(args["value"])
    check_controls(env._bench, b, {cid: key})
    if "blank_task" not in b.graph_metadata:
        simulate(b)
    return b


def spec(b, p):
    name = p.get("intervention_type")
    choices = targets(b).get(name, [])
    cid = p.get("component_id", next(iter(choices), None))
    if cid not in choices:
        raise ValueError(
            "Choose an intervention and target available on this instrument"
        )
    delta = p.get("value", INTERVENTIONS[name][2])
    if type(delta) not in (int, float) or not np.isfinite(delta) or abs(delta) > 360:
        raise ValueError("Provide a finite intervention within stage travel")
    if name == "vbd_block" and delta != 0:
        raise ValueError("The shutter sets transmission to zero")
    return dict(intervention_type=name, component_id=cid, value=delta)


def measure(b, trials, rebuild, shot, intervention=None, *, instance=0):
    if "blank_task" in b.graph_metadata:
        if intervention or trials != blank.TRIALS:
            raise ValueError("Use the fixed blank-bench probe budget")
        row = blank.acquire(b, trials, rebuild, shot, instance)
        row.pop("response")
        return dict(data_origin=ORIGIN, family=b.graph_metadata["blank_task"], **row)
    trial = b.model_copy(deep=True)
    name = trial.graph_metadata["template"]
    rng = np.random.default_rng(rebuild)
    # Each independent rebuild has a slight actuator offset, shared by both arms.
    first = next(
        (
            c
            for c in trial.components
            if c.type.value in {"HWP", "EOM", "DOVE", "HOMODYNE"}
        ),
        None,
    )
    if first:
        key = control(first)
        first.params[key] = first.params.get(key, 0.0) + rng.normal(
            0, 0.005 if key == "rf_mod_depth_rad" else 0.25
        )
    if intervention:
        action = spec(trial, intervention)
        c = trial.get_component(action["component_id"])
        kind = action["intervention_type"]
        key = INTERVENTIONS[kind][1]
        c.params[key] = (
            0.0 if kind == "vbd_block" else c.params.get(key, 0.0) + action["value"]
        )
    if name == "franson":
        for c in trial.components:
            if c.type.value == "APD":
                c.params["time_gate_bin"] = 1
    if name == "qfp":
        return dict(
            data_origin=ORIGIN,
            family=name,
            **blank.frequency_measure(trial, ("0zero", "0rest"), trials, shot),
        )
    sim = simulate(trial)
    # Reuse the calibrated, gated, live-time corrected signal rates from
    # the engine. Incident-budget trials exclude independent dark triggers.
    if name != "cv_epr":
        flux = sim.multidof["preparation_rate_hz"]
        singles = sim.multidof["observed_signal_per_preparation"]
        pairs = {
            (c.apd_a, c.apd_b): c.true_rate_hz / flux if flux else 0.0
            for c in sim.coincidences
        }
    if name == "cv_epr":
        cov = homodyne_frame(trial, sim.multidof["cv"])
        corr = cov[0, 2] / np.sqrt(cov[0, 0] * cov[2, 2])
        p = 0.5 + asin(np.clip(corr, -1, 1)) / pi
        endpoint = "homodyne equal signs"
    elif name == "franson":
        p = pairs.get(("0+", "1+"), 0.0)
        endpoint = "central ++ coincidence"
    elif name == "hyper_bsm":
        p = sum(v for (a, b), v in pairs.items() if a[-1] == b[-1])
        endpoint = "matching analyzer signs"
    elif name == "walk_3d":
        p = sum(singles.values())
        endpoint = "collected lattice output"
    else:
        endpoint = "odd"
        p = singles[endpoint]
    events = trials
    if name in ("franson", "hyper_bsm"):
        if trials % 2:
            raise ValueError("Pair acquisition needs even incident photon budget")
        events //= 2
    if name == "cv_epr":
        collected = 1.0  # Every balanced-homodyne shot gives a real-valued outcome.
    elif name in ("franson", "hyper_bsm"):
        collected = sum(pairs.values())
    else:
        collected = sum(singles.values())
    mass = np.array([p, collected - p, 1 - collected])
    if np.min(mass) < -1e-9 or not np.isfinite(mass).all():
        raise ValueError("Physical outcomes do not define a normalized distribution")
    mass = np.maximum(mass, 0.0)
    hits, other, lost = (
        np.random.default_rng(shot).multinomial(events, mass / mass.sum()).tolist()
    )
    rate = hits / events
    return dict(
        data_origin=ORIGIN,
        family=name,
        endpoint=endpoint,
        incident_trials=trials,
        event_trials=events,
        counts={endpoint: hits, "other": other, "uncollected": lost},
        first_port=endpoint,
        first_port_rate=rate,
        mse=1 - rate,
        gain_adjusted_mse=1 - hits / max(1, events - lost),
    )


def summary(env):
    b = env._bench
    task = b.graph_metadata.get("blank_task")
    counts = Counter(c.type.value for c in b.components)
    return dict(
        candidate_id=env.candidate_id,
        template=b.graph_metadata.get("template"),
        valid_templates=[] if task else list(TEMPLATES),
        blank_tasks=list(blank.TASKS),
        **(
            dict(blank_task=task, goal=blank.GOALS[task], probe_trials=blank.TRIALS)
            if task
            else {}
        ),
        open_sockets=env.generator.open_sockets(b),
        controls=knobs(b),
        settings={
            cid: b.get_component(cid).params[key] for cid, key in knobs(b).items()
        },
        inventory_remaining={
            i.item_id: i.quantity - counts[i.item_id] for i in env.inventory.items
        },
        intervenable_components={}
        if task
        else {k: v for k, v in targets(b).items() if v},
    )


def actions(env, s):
    if env.done:
        return {}
    if "blank_task" in s:
        out = (
            {}
            if env._book["leaderboard"]
            else {"propose_bench": dict(blank_task=s["blank_task"])}
        )
        if s["open_sockets"] and len(env._bench.components) < 16:
            kind = next(
                k
                for k in ("APD", "HWP", "QWP", "DM")
                if s["inventory_remaining"][k] > 0
            )
            out["propose_bench"] = guide.atomic(
                "append_optic", socket=s["open_sockets"][0]["socket"], kind=kind
            )
        if any(c.type.value == "APD" for c in env._bench.components):
            if (
                len(env._book["leaderboard"]) < blank.SEARCH
                and env.remaining >= blank.TRIALS
            ):
                out["measure_pilot"] = dict(trials=blank.TRIALS)
            if env.photon_budget >= blank.TOTAL_TRIALS:
                out["seal_and_submit_claim"] = dict(candidate_id=env.candidate_id)
        return out
    out = dict(propose_bench={"template": s["template"]}, prune_and_simplify={})
    for stage, factor in (
        ("measure_pilot", 1),
        ("check_novelty_and_baselines", 2),
        ("run_intervention", 2),
    ):
        n = min(1200, env.remaining // factor) // 2 * 2
        if n >= 24:
            out[stage] = dict(trials=n)
    if not s["intervenable_components"]:
        out.pop("run_intervention", None)
    if "run_intervention" in out:
        name, ids = next(iter(s["intervenable_components"].items()))
        out["run_intervention"].update(
            spec(env._bench, dict(intervention_type=name, component_id=ids[0]))
        )
    cid = env.candidate_id
    diff = guide.last_for(env._book["interventions"], cid)
    if diff.get("signed_delta"):
        out["record_hypothesis"] = guide.hypothesis(diff)
    h = guide.last_for(env._book["hypotheses"], cid)
    from .exploration import REBUILDS, CONFIRM_TRIALS

    if (
        env._metric.get("best_baseline")
        and h
        and env.remaining >= 3 * REBUILDS * CONFIRM_TRIALS
    ):
        out["seal_and_submit_claim"] = dict(
            hypothesis_id=h["hypothesis_id"], baseline_id=s["template"]
        )
    return out


CONTROL_KEYS = (
    "angle_deg",
    "phase_deg",
    "delta_deg",
    "lo_phase_deg",
    *BIN_KEYS,
    "rf_mod_depth_rad",
    "displacement_dir",
    "reflectivity",
)


def numeric_controls(b):
    """Keep scalar indices stable. Extra table cells use deterministic overflow rows."""
    values = np.zeros((CONTROL_SLOTS, 4), np.float32)
    commands = {}
    slots = []
    occupied = set()
    extra = 64
    indices = {c.id: i for i, c in enumerate(b.components)}
    for c, key in control_fields(b):
        current = c.params[key]
        for cell in sorted(current, key=int) if key in BIN_KEYS else [None]:
            idx = indices[c.id]
            if idx in occupied:
                idx = extra
                extra += 1
            if idx >= CONTROL_SLOTS:
                raise ValueError("Too many control cells for the action space")
            occupied.add(idx)
            slots.append((idx, c, key, current, cell))
    for idx, c, key, current, cell in slots:
        phase = current[cell] if cell is not None else current
        if (
            type(phase) not in (float, int)
            or not np.isfinite(phase)
            or abs(phase) > 3600
        ):
            raise ValueError("Invalid control value")
        values[idx] = [
            (1 + CONTROL_KEYS.index(key)) / len(CONTROL_KEYS),
            np.sin(np.deg2rad(phase)),
            np.cos(np.deg2rad(phase)),
            np.tanh(phase),
        ]
        for sign, label in ((1, "up"), (-1, "down")):
            if cell is not None:
                new = {**current, cell: (phase + 5 * sign) % 360}
            elif key == "displacement_dir":
                if current == sign:
                    continue
                new = sign
            elif key in ("rf_mod_depth_rad", "reflectivity"):
                new = round(current + sign * 0.05, 6)
                if not (
                    (-2 <= new <= 2) if key == "rf_mod_depth_rad" else (0 <= new <= 1)
                ):
                    continue
            else:
                new = (current + 5 * sign) % 360
            commands[f"tune_{idx}_{label}"] = dict(
                action_type="propose_bench",
                params=guide.atomic("tune_knobs", cid=c.id, param=key, value=new),
            )
    return values, commands


def compact(env, s):
    # The full observation contains every physical setting. Expose a stable
    # window on larger imported layouts without echoing arbitrary spectral tables.
    visible = list(s["controls"])[:10]
    s = dict(
        s,
        control_count=len(s["controls"]),
        controls={cid: s["controls"][cid] for cid in visible},
        settings={
            cid: (
                s["settings"][cid]
                if not isinstance(s["settings"][cid], dict)
                else dict(list(s["settings"][cid].items())[:4])
            )
            for cid in visible
        },
        intervenable_components={
            k: v[:3] for k, v in s["intervenable_components"].items()
        },
    )
    return deepcopy(
        dict(
            arena_id=ARENA,
            data_origin=ORIGIN,
            step_index=len(env._history),
            budget_remaining=env._budget(),
            current_bench_summary=s,
            metrics=env._metric,
            available_actions=actions(env, s),
            atomic_operations={
                "tune_knobs": ["cid", "param", "value"],
                "append_optic": ["socket", "kind", "settings"],
            }
            if "blank_task" in s
            else {"tune_knobs": ["cid", "param", "value"]},
            lab_notebook=[
                dict(step=r["step_index"], action=r["action"].get("action_type"))
                for r in env._history[-3:]
            ],
        )
    )


def signature(b):
    sim = simulate(b)
    values = {}

    def collect(prefix, data):
        if isinstance(data, BaseModel):
            data = data.model_dump()
        if isinstance(data, dict):
            for key, item in data.items():
                collect((*prefix, str(key)), item)
        elif isinstance(data, list):
            for index, item in enumerate(data):
                collect((*prefix, str(index)), item)
        elif isinstance(data, (int, float)):
            values[prefix] = float(data)

    if b.graph_metadata.get("template") == "qfp":
        from liangguang.physics.multidof import probe_frequency_router

        collect(("logical_transfer",), probe_frequency_router(b, ("0zero", "0rest")))
    for d in sim.apds:
        for key in (
            "exact_prob",
            "stokes",
            "oam_probs",
            "radial_p_probs",
            "freq_bin_probs",
            "time_bin_probs",
            "photon_number_probs",
        ):
            collect((d.detector_id, key), getattr(d, key))
    for c in sim.coincidences:
        collect(
            (c.apd_a, c.apd_b),
            dict(
                prob=c.exact_prob,
                time=c.delta_t_probs,
                oam=c.oam_corr,
                freq=c.freq_corr,
            ),
        )
    for key in ("qfp", "arm_port_probabilities", "franson_middle_slot_probs"):
        collect((key,), sim.multidof.get(key, {}))
    if "cv" in sim.multidof:
        cv = sim.multidof["cv"]
        collect(("homodyne",), homodyne_frame(b, cv).tolist())
    return values


def distance(left, right):
    return max(
        (abs(left.get(k, 0) - right.get(k, 0)) for k in left.keys() | right.keys()),
        default=0.0,
    )


def prune(env, p):
    from .exploration import check_fields

    check_fields(p, [])
    b = env._bench
    reference_ids = {c.id for c in template(b.graph_metadata["template"]).components}
    removed = []
    original = signature(b)
    for c in tuple(b.components):
        if c.id in reference_ids:
            continue
        trial = b.model_copy(deep=True)
        trial.components = [v for v in trial.components if v.id != c.id]
        if distance(original, signature(trial)) < 1e-10:
            removed.append(c.id)
            b = trial
    if removed:
        env._bench = b
        env._metric = {}
    return dict(
        removed=removed
    ), f"逐一移除额外器件并复核探测统计，共保留 {len(b.components)} 件。"


def compare(env, p):
    from .exploration import check_fields

    check_fields(p, ["trials"])
    n, _ = env._measurement_args(p, 1200)
    env._book_cost(2 * n)
    seed = env._draw()
    b = env._bench
    name = b.graph_metadata["template"]
    ref = template(name)
    base = measure(ref, n, seed, env._draw())
    row = measure(b, n, seed, env._draw())
    deviation = distance(signature(ref), signature(b))
    env._metric.update(best_baseline=name, best_baseline_mse=base["mse"])
    env._remember(row)
    env.remaining -= 2 * n
    env._book["baseline_comparisons"].append(
        dict(candidate_id=env.candidate_id, baseline=name, mse=base["mse"])
    )
    audit = dict(
        novel_topology=blank.novel_wiring(b, [ref]),
        classification="reference_readouts"
        if deviation < 1e-10
        else "distinct_measured_response",
        drift_classification="pilot_only",
        max_observable_difference=deviation,
    )
    env._book["novelty"][env.candidate_id] = audit
    return dict(
        novelty=audit, baseline_readings={name: base}, candidate_reading=row
    ), "已按相同预算与标称台面对照。"


def seal(env, p):
    from .exploration import REBUILDS, CONFIRM_TRIALS, check_fields

    if "blank_task" in env._bench.graph_metadata:
        check_fields(p, ["candidate_id"])
        if p.get("candidate_id") != env.candidate_id:
            raise ValueError("Submit the current candidate identity")
        pilots = len(env._book["leaderboard"])
        cost = blank.TOTAL_TRIALS - pilots * blank.TRIALS
        env._book_cost(cost)
        task = env._bench.graph_metadata["blank_task"]
        manifest = dict(
            candidate=env.candidate_id,
            task=task,
            methods=list(blank.METHODS),
            trials=blank.TRIALS,
            rebuilds=blank.REBUILDS,
            search=blank.SEARCH,
        )
        receipt = commitment(manifest)
        results = blank.run_instance(
            task,
            env._seed,
            candidate=env._bench,
            confirmation_seed=env._confirmation_key,
            prior_pilots=pilots,
        )
        env.remaining -= cost
        card = results.pop("incremental")
        card.update(seal_sha256=receipt, manifest=manifest, intervention_verified=False)
        gates = {
            key: dict(passed=card[key])
            for key in ("solved", "novel_topology", "non_equivalent", "beats_baseline")
        }
        return dict(
            verdict_card=card, falsification_gates=gates, baselines=results
        ), "空台任务已完成等预算对照和六轮独立重装。"
    check_fields(p, ["candidate_id", "baseline_id", "hypothesis_id"])
    b = env._bench
    name = b.graph_metadata["template"]
    h = guide.last_for(env._book["hypotheses"], env.candidate_id)
    if (
        not h
        or p.get("hypothesis_id") != h["hypothesis_id"]
        or env._metric.get("best_baseline") != name
        or p.get("baseline_id", name) != name
        or p.get("candidate_id", env.candidate_id) != env.candidate_id
    ):
        raise ValueError(
            "Compare and register the prediction for this candidate before sealing"
        )
    n = CONFIRM_TRIALS
    env._book_cost(3 * n * REBUILDS)
    manifest = dict(
        candidate=env.candidate_id,
        baseline=name,
        hypothesis=h,
        trials=n,
        rebuilds=REBUILDS,
    )
    receipt = commitment(manifest)
    rng = np.random.default_rng(env._confirmation_key)
    deltas, baseline_differences = [], []
    for _ in range(REBUILDS):
        rebuild, shot1, shot2, shot3 = rng.integers(2**63, size=4)
        before = measure(b, n, rebuild, shot1)["first_port_rate"]
        after = measure(b, n, rebuild, shot2, h)["first_port_rate"]
        baseline = measure(template(name), n, rebuild, shot3)["first_port_rate"]
        deltas.append(after - before)
        baseline_differences.append(before - baseline)
    env.remaining -= 3 * n * REBUILDS
    lo, hi = h["predicted_interval"]
    signed = paired_stats(np.array(deltas) * h["expected_sign"], 0, 0.05)
    verified = bool(lo <= np.mean(deltas) <= hi and signed["lcb_95"] > 0)
    audit = env._book["novelty"][env.candidate_id]
    ci = blank.paired_advantage(baseline_differences)
    distinct = audit["max_observable_difference"] > 1e-10
    novel = audit["novel_topology"]
    beats = distinct and ci[0] > 0
    eligible = False
    redundant = []
    if novel and distinct:
        from liangguang.verifier.multidof import evaluate

        try:
            _, eligible = evaluate(TEMPLATES[name], b)
            if name == "qfp":
                from liangguang.physics.multidof import probe_frequency_router

                probe = probe_frequency_router(b, ("0zero", "0rest"))
                eligible &= (
                    probe["gate_fidelity"] >= 0.995
                    and probe["success_probability"] >= 0.95
                )
            if eligible:
                original = signature(b)
                for c in b.components:
                    if c.type.value in ("APD", "HOMODYNE", "SQUEEZER", "PPKTP"):
                        continue
                    reduced = b.model_copy(
                        update={"components": [v for v in b.components if v.id != c.id]}
                    )
                    if distance(original, signature(reduced)) < 1e-10:
                        redundant.append(c.id)
        except (ValueError, KeyError, IndexError, ZeroDivisionError):
            eligible = False
    discovery = bool(verified and novel and beats and eligible and not redundant)
    category = blank.DISCOVERY if discovery else REPRODUCED if verified else NULL
    card = dict(
        verdict=category,
        verdict_category=category,
        intervention_verified=verified,
        beats_baseline=bool(beats),
        novel_topology=bool(novel and distinct and not redundant),
        discovery_score=float(discovery),
        baseline_ci_95=ci,
        completed_rebuilds=REBUILDS,
        seal_sha256=receipt,
        manifest=manifest,
        mean_signed_delta=float(np.mean(deltas)),
        candidate_minus_baseline=float(np.mean(baseline_differences)),
        directional_lcb=signed["lcb_95"],
    )
    gates = dict(
        candidate_identity=dict(passed=True, candidate_id=env.candidate_id),
        baseline_advantage=dict(passed=bool(beats), ci_95=ci),
        non_equivalence=dict(passed=distinct),
        topology=dict(passed=card["novel_topology"], redundant=redundant),
        functional_protocol=dict(
            checked=bool(novel and distinct), passed=bool(eligible)
        ),
        paired_acquisition=dict(passed=True, trials_per_arm=n, rebuilds=REBUILDS),
        predicted_interval=dict(
            passed=bool(lo <= np.mean(deltas) <= hi), interval=[lo, hi]
        ),
        signed_intervention=dict(
            passed=bool(signed["lcb_95"] > 0), directional_lcb=signed["lcb_95"]
        ),
    )
    return dict(
        verdict_card=card, falsification_gates=gates
    ), "已对封存的效应方向和预测区间完成独立重装复测。"
