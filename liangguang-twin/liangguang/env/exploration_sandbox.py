"""Sandbox adapters for the existing Perceval, LightPipes and continuous ray solvers."""

import numpy as np

from liangguang.core.types import BenchState, ComponentSpec, ComponentType as T
from liangguang.discovery.inventory import default_assumed_lab_inventory
from liangguang.physics.bench_examples import hom_bench, oam_walk_bench
from liangguang.physics.continuous_ray import (
    ContinuousBench,
    ContinuousRayEngine,
    fabry_perot_cavity,
)
from liangguang.env.exploration_physics import ORIGIN, SANDBOX


def inventory_for(arena, seed):
    if arena == "multidof_discovery":
        from .exploration_multidof import inventory

        return inventory()
    inv = default_assumed_lab_inventory()
    stock = {i.item_id: i for i in inv.items}
    stock["MIRROR"].quantity = int(np.random.default_rng(seed).integers(5, 9))
    if arena == SANDBOX:
        for key, lot, specs in [
            (
                "PPKTP",
                "pair_source",
                {"spdc_mode": "entangled", "entangled_state": "separable"},
            ),
            ("HWP", "q_plate", {"oam_q_plate_q": 0.5, "oam_delta_deg": 180.0}),
            ("BS", "cavity_cube", {"reflectivity": 0.64}),
        ]:
            item = stock[key].model_copy(deep=True)
            item.item_id = lot
            item.fixed_params.update(specs)
            inv.items.append(item)
    return inv


def grid_carrier(continuous):
    """Grid preview plus lossless physical coordinates for the continuous Studio view."""
    b = BenchState(
        width=64,
        height=64,
        graph_metadata={"continuous_bench": continuous.model_dump(mode="json")},
    )
    for node in continuous.optics:
        params = {
            k: v
            for k, v in node.params.items()
            if k in ("reflectivity", "angle_deg", "focal_length_mm")
        }
        b.components.append(
            ComponentSpec(
                id=node.id,
                type=node.type,
                params=params,
                x=round(63 * node.x_mm / continuous.width_mm),
                y=round(63 * node.y_mm / continuous.height_mm),
            )
        )
    return b


def family(bench):
    if "continuous_bench" in bench.graph_metadata:
        return "continuous"
    if any(c.params.get("spdc_mode") == "entangled" for c in bench.components):
        return "hom"
    if any("oam_q_plate_q" in c.params for c in bench.components):
        return "oam"
    return "single_photon"


def reference(kind):
    if kind == "continuous":
        return grid_carrier(fabry_perot_cavity())
    if kind == "oam":
        return oam_walk_bench()
    b = hom_bench()
    # The solver infers one photon in each input arm for an entangled pair.
    b.components[0].params.pop("fock_photons")
    b.components[0].params["entangled_state"] = "separable"
    return b


def distribution(bench, rebuild=None, intervention=None):
    from liangguang.physics.multiphoton_bench import simulate_multiphoton_bench
    from liangguang.physics.oam_bench import simulate_oam_bench
    from liangguang.env.exploration_physics import modified

    intervention = intervention or {}
    kind = family(bench)
    rng = np.random.default_rng(rebuild if rebuild is not None else 0)
    action = intervention.get("intervention_type")
    allowed = {
        "continuous": ("shift_path_delay_mm", "common_vs_independent_drift"),
        "hom": ("shift_path_delay_mm", "common_vs_independent_drift"),
        "oam": ("block_arm", "common_vs_independent_drift"),
    }
    if kind not in allowed or (action and action not in allowed[kind]):
        raise ValueError(
            "Supported for this family: " + ", ".join(allowed.get(kind, ()))
        )
    b = (
        bench.model_copy(deep=True)
        if kind in ("oam", "continuous")
        else modified(bench, intervention)
    )
    common = action == "common_vs_independent_drift"
    shared = rng.normal()

    def jitter():
        return 0.0 if rebuild is None else (shared if common else rng.normal())

    if kind == "continuous":
        layout = ContinuousBench.model_validate(b.graph_metadata["continuous_bench"])
        target = intervention.get("component_id")
        if target and not any(
            o.id == target and o.type in ("MIRROR", "BS") for o in layout.optics
        ):
            raise ValueError("Choose a reflector for the continuous path delay")
        for node in layout.optics:
            if node.type in ("BS", "MIRROR"):
                node.params["phase_deg"] = (
                    node.params.get("phase_deg", 0) + 2 * jitter()
                )
            if node.id == target:
                if intervention.get("intervention_type") == "shift_path_delay_mm":
                    node.params["group_delay_mm"] = (
                        node.params.get("group_delay_mm", 0) + intervention["value"]
                    )
                    node.params["carrier_delay_mm"] = (
                        node.params.get("carrier_delay_mm", 0) + intervention["value"]
                    )
                else:
                    raise ValueError(
                        "Continuous layout supports path delay on a reflector"
                    )
        dist = ContinuousRayEngine.simulate(layout)["detectors"]
        target = max(
            (o for o in layout.optics if o.type == "APD"), key=lambda o: o.x_mm
        ).id
        success = {target}
    elif kind == "hom":
        mirrors = [c for c in b.components if c.type == T.MIRROR]
        for c in mirrors:
            c.params["stage_offset_mm"] = (
                c.params.get("stage_offset_mm", 0) + 0.0002 * jitter()
            )
        result = simulate_multiphoton_bench(b)
        success = {
            str(row["occupation"])
            for row in result["distribution"]
            if 2 in row["occupation"]
        }
        dist = {str(row["occupation"]): row["prob"] for row in result["distribution"]}
    else:
        for c in b.components:
            if c.type == T.QWP:
                c.params["angle_deg"] = c.params.get("angle_deg", 0) + jitter()
        result = simulate_oam_bench(b)
        dist = {
            str(row["l"]): row["prob"] * result["metrics"]["detected_power"]
            for row in result["distribution"]
        }
        if action == "block_arm":
            node = b.get_component(intervention.get("component_id"))
            if node is None or node.type in (T.APD, T.PPKTP):
                raise ValueError("Choose an internal optic of the single OAM rail")
            dist = {k: 0.0 for k in dist}
        success = {"3"}
    p = np.array(list(dist.values()))
    if not dist or not np.all(np.isfinite(p)) or min(p) < 0 or p.sum() > 1 + 1e-7:
        raise ValueError("Unclosed sandbox outcome distribution")
    mass = np.r_[p, max(0, 1 - p.sum())]
    return dist, success, mass / mass.sum()


def sample(bench, trials, rebuild, shot_seed, intervention=None):
    kind = family(bench)
    if kind == "hom" and trials % 2:
        raise ValueError("HOM needs an even incident photon budget")
    dist, success, mass = distribution(bench, rebuild, intervention)
    events = trials // 2 if kind == "hom" else trials
    hits = np.random.default_rng(shot_seed).multinomial(events, mass)
    counts = dict(zip([*dist, "uncollected"], hits.tolist()))
    return dict(
        data_origin=ORIGIN,
        family=kind,
        incident_trials=trials,
        counts=counts,
        event_trials=events,
        first_port=next(iter(dist)),
        first_port_rate=hits[0] / events,
        mse=1 - sum(counts.get(k, 0) for k in success) / events,
        gain_adjusted_mse=1
        - sum(counts.get(k, 0) for k in success)
        / max(1, events - counts["uncollected"]),
        endpoint={
            "hom": "missed bunched pair",
            "oam": "missed +3 mode",
            "continuous": "missed transmission",
        }[kind],
        human_summary="使用该物理后端的全事件分布抽样，未收集事件计入试次。",
    )


def prune(bench):
    """Require the native outcome distribution to survive each trial deletion."""
    from liangguang.discovery.novelty import simplify_and_prune_bench

    kind = family(bench)
    base, _, _ = distribution(bench)

    def sync_layout(trial):
        if kind == "continuous":
            ids = {c.id for c in trial.components}
            layout = trial.graph_metadata["continuous_bench"]
            layout["optics"] = [o for o in layout["optics"] if o["id"] in ids]

        return trial

    def difference(trial):
        if family(trial) != kind:
            return 1.0
        try:
            dist, _, _ = distribution(trial)
        except (ValueError, KeyError, StopIteration):
            return 1.0
        return sum(
            abs(dist.get(k, 0) - base.get(k, 0)) for k in base.keys() | dist.keys()
        )

    return simplify_and_prune_bench(bench, objective=difference, retune=sync_layout)


def novelty(bench):
    from types import SimpleNamespace
    from liangguang.discovery.novelty import (
        NoveltyAuditor,
        canonical_connections,
        edges,
    )

    kind = family(bench)

    def features(b, ensemble):
        links = edges(b)
        if kind == "continuous":
            layout = ContinuousBench.model_validate(
                b.graph_metadata["continuous_bench"]
            )
            segments = ContinuousRayEngine.simulate(layout)["segments"]
            links = [
                SimpleNamespace(src_node=i, dst_node=j)
                for i, j in sorted(
                    {
                        (s["from_id"], s["to_id"])
                        for s in segments
                        if b.get_component(s["to_id"])
                    }
                )
            ]
        spectra = [distribution(b)[0]]
        for mode, seed in ensemble:
            spec = (
                {"intervention_type": "common_vs_independent_drift"}
                if mode == "common"
                else {}
            )
            spectra.append(distribution(b, seed, spec)[0])
        keys = sorted(set().union(*(s.keys() for s in spectra)))

        # One row per outcome. OAM order is a physical label, detector names are interchangeable.
        def label(k):
            return [float(k)] if kind == "oam" else []

        ideal = np.asarray([label(k) + [spectra[0].get(k, 0)] for k in keys])
        response = np.asarray([label(k) + [s.get(k, 0) for s in spectra] for k in keys])
        return canonical_connections(b, links), ideal, response

    out = NoveltyAuditor({kind: reference(kind)}, response_features=features).audit(
        bench
    )
    out.pop("drift_ensemble")
    out["ideal_response_class"] = out.pop("ideal_operator_class")
    if out["classification"] == "novel_operator_in_checked_catalog":
        out["classification"] = "distinct_response_in_checked_catalog"
    out["scope"] = (
        "Finite family-specific input and drift probes; full operator identity remains untested."
    )
    return out


def independent_check(bench, dist):
    """Apply analytical or tensor-space references only within their calibrated layout."""
    kind = family(bench)
    control = reference(kind)
    if kind == "continuous":
        original = control.graph_metadata["continuous_bench"]["optics"]
        candidate = bench.graph_metadata["continuous_bench"]["optics"]
        if len(original) != len(candidate):
            return dict(passed=False, reason="超出两镜 Airy 解析参照")
        phase = (
            candidate[3]["params"].get("phase_deg", 0)
            - original[3]["params"]["phase_deg"]
        )
        original[3]["params"]["phase_deg"] += phase
    elif kind == "oam":
        for plate in control.components:
            other = bench.get_component(plate.id)
            if plate.type == T.QWP and other:
                plate.params["angle_deg"] = other.params.get("angle_deg", 0)
    if control != bench:
        return dict(passed=False, reason="当前布局尚无独立求解器参照")
    if kind == "continuous":
        r = original[2]["params"]["reflectivity"]
        expected = (1 - r) ** 2 / (
            (1 - r) ** 2 + 4 * r * np.sin(np.deg2rad(phase / 2)) ** 2
        )
        err = max(abs(dist["T"] - expected), abs(dist["R"] - (1 - expected)))
        method = "双镜 Airy 透射和反射"
    elif kind == "oam":
        from liangguang.validation.level1_cross_solver import _qutip_oam_walk

        angles = [c.params["angle_deg"] for c in control.components if c.type == T.QWP]
        ref = _qutip_oam_walk(angles)
        err = max(abs(dist.get(str(k), 0) - v) for k, v in ref.items())
        method = "独立 QuTiP 张量空间量子行走"
    else:
        err = max(
            abs(dist.get(k, 0) - target)
            for k, target in [("[1, 1]", 0), ("[2, 0]", 0.5), ("[0, 2]", 0.5)]
        )
        method = "等臂平衡分束器双光子聚束"
    return dict(passed=bool(err < 1e-6), reason=f"{method}，最大概率差 {err:.2g}")
