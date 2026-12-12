"""Public action affordances derived from the validated bench and acquired pilot data."""

from liangguang.core.catalog import COMPONENT_CATALOG
from liangguang.core.types import ComponentType as T
from liangguang.core.optical_graph import bench_to_optical_graph
from liangguang.discovery.inventory import audit_bench_against_inventory
from liangguang.discovery.tracks import read_ports
from liangguang.env.exploration_physics import PHASE
from liangguang.env.exploration_sandbox import family


class ActionError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def require(data, *fields):
    if not isinstance(data, dict):
        raise ActionError("INVALID_PARAM", "params must be an object")
    missing = [key for key in fields if key not in data]
    if missing:
        raise ActionError(
            "MISSING_PARAM", "Supply required field(s): " + ", ".join(missing)
        )


def atomic(operation, **args):
    return dict(operation=operation, params=args)


def describe(env, templates):
    bench = env._bench
    kind = family(bench)
    usage = audit_bench_against_inventory(bench, env.inventory)["usage"]
    used_by = {pid: lot for lot, ids in usage.items() for pid in ids}
    lots = {i.item_id: i for i in env.inventory.items}
    inventory = {
        key: dict(
            remaining=i.quantity - len(usage.get(key, [])),
            used=len(usage.get(key, [])),
            shared_ok=i.shared_element_allowed,
            tunable=list(i.tunable_bounds),
        )
        for key, i in lots.items()
    }
    knobs = []
    for c in bench.components:
        lot = lots[
            used_by.get(
                c.params.get("physical_id", c.id),
                c.params.get("inventory_item_id", c.type.value),
            )
        ]
        if kind != "continuous":
            for param, bounds in lot.tunable_bounds.items():
                knobs.append(
                    dict(
                        component_id=c.id,
                        type=c.type.value,
                        param=param,
                        current=c.params.get(
                            param, COMPONENT_CATALOG[c.type].default_params[param]
                        ),
                        bounds=list(bounds),
                    )
                )
    targets = {
        k: [] for k in ("block_arm", "shift_path_delay_mm", "misalign_coupler_um")
    }
    live = {c.id for c in bench.components if c.type == T.APD}
    if kind == "single_photon":
        if (
            env.arena_id == PHASE
            and live
            and not bench.graph_metadata.get("read_all_ports")
        ):
            from liangguang.env.exploration_physics import nominal

            try:
                ids = nominal(bench.model_dump_json())[0]
                live = {ids[i] for i in read_ports(bench, False)}
            except ValueError:
                live = set()
        edges = bench_to_optical_graph(bench).edges
        while parents := {e.src_node for e in edges if e.dst_node in live} - live:
            live.update(parents)
    for c in bench.components:
        if kind == "single_photon" and c.id not in live:
            continue
        if kind in ("single_photon", "oam") and c.type not in (T.PPKTP, T.APD):
            targets["block_arm"].append(c.id)
        if (kind != "oam" and c.type == T.MIRROR) or (
            kind == "continuous" and c.type == T.BS
        ):
            targets["shift_path_delay_mm"].append(c.id)
        if kind == "single_photon" and c.type == T.FC:
            targets["misalign_coupler_um"].append(c.id)
    return dict(
        candidate_id=env.candidate_id,
        # Preserve the planar action ABI in the three frozen arenas.
        open_sockets=[] if kind == "continuous" else [
            dict(row, socket=[*row["socket"][:2], row["socket"][3]])
            for row in env.generator.open_sockets(bench)
        ],
        tunable_components=knobs,
        intervenable_components=targets,
        inventory_remaining=inventory,
        valid_templates=list(templates),
    )


def last_for(rows, candidate):
    return next((r for r in reversed(rows) if r["candidate_id"] == candidate), {})


def hypothesis(diff):
    delta = float(diff["signed_delta"])
    radius = abs(delta) / 2
    spec = {
        k: diff[k] for k in ("intervention_type", "component_id", "value") if k in diff
    }
    return dict(
        **spec,
        mechanism_tag=spec["intervention_type"],
        statement="Repeating this intervention will reproduce the observed direction.",
        expected_sign=1 if delta > 0 else -1,
        predicted_signed_delta=delta,
        predicted_interval=[delta - radius, delta + radius],
    )


def examples(env, summary):
    """One executable parameter object for each currently reachable protocol stage."""
    if env.done:
        return {}
    sockets = summary["open_sockets"]
    template = dict(template=summary["valid_templates"][0])
    proposal = template
    if (
        sockets
        and summary["inventory_remaining"]["APD"]["remaining"]
        and family(env._bench) == "single_photon"
    ):
        candidate = atomic("append_optic", kind="APD", socket=sockets[0]["socket"])
        try:
            env._proposed_bench(candidate)
            proposal = candidate
        except ValueError:
            pass
    out = dict(propose_bench=proposal)
    detectors = any(c.type == T.APD for c in env._bench.components)
    if not detectors:
        return out
    out["prune_and_simplify"] = {}
    if env.arena_id == PHASE and not env._bench.graph_metadata.get("read_all_ports"):
        try:
            read_ports(env._bench, False)
        except ValueError:
            return out
    factor = baseline_count(env) + 1
    for name, cost in (
        ("measure_pilot", 1),
        ("run_intervention", 2),
        ("check_novelty_and_baselines", factor),
    ):
        n = min(1200 if cost != 2 else 600, env.remaining // cost)
        if family(env._bench) == "hom":
            n -= n % 2
        if n >= 24:
            out[name] = dict(trials=n)
            if name == "run_intervention":
                out[name]["intervention_type"] = "common_vs_independent_drift"
    diff = last_for(env._book["interventions"], summary["candidate_id"])
    if diff.get("signed_delta"):
        out["record_hypothesis"] = hypothesis(diff)
    h = last_for(env._book["hypotheses"], summary["candidate_id"])
    from liangguang.env.exploration import CONFIRM_TRIALS, REBUILDS

    if (
        h
        and env._metric.get("best_baseline")
        and env.remaining >= (factor + 1) * CONFIRM_TRIALS * REBUILDS
    ):
        out["seal_and_submit_claim"] = dict(
            hypothesis_id=h["hypothesis_id"], baseline_id=env._metric["best_baseline"]
        )
    return out


def baseline_count(env):
    from liangguang.env.exploration import ARENAS, SANDBOX

    if family(env._bench) != "single_photon":
        return 1
    return 2 if env.arena_id == SANDBOX else len(ARENAS[env.arena_id][1])


def repair(env, summary, name, action):
    choices = examples(env, summary)
    target = name if isinstance(name, str) and name in choices else "propose_bench"
    example = choices[target]
    # Preserve the requested optic when only its attachment point needs repair.
    if name == "propose_bench" and summary["open_sockets"]:
        p = action.get("params")
        if isinstance(p, dict) and p.get("operation") in (
            "append_optic",
            "branch_splitter",
        ):
            args = p.get("params")
            kind = args.get("kind") if isinstance(args, dict) else None
            if not isinstance(kind, str) or kind not in summary["inventory_remaining"]:
                kind = "PBS" if p["operation"] == "branch_splitter" else "HWP"
            fixed = atomic(
                p["operation"], kind=kind, socket=summary["open_sockets"][0]["socket"]
            )
            try:
                env._proposed_bench(fixed)
                example = fixed
            except (KeyError, ValueError, IndexError, StopIteration):
                pass
    return dict(action_type=target, params=example)


def brief(record):
    result = record["result"]
    extras = {}
    if "novelty" in result:
        extras["classification"] = result["novelty"]["classification"]
        extras["drift_classification"] = result["novelty"]["drift_classification"]
    if record.get("verdict_card"):
        extras["verdict"] = record["verdict_card"]["verdict"]
    return dict(
        **extras,
        step_index=record["step_index"],
        action_type=record["action"].get("action_type"),
        summary=record["human_summary"],
        **{
            k: result[k]
            for k in (
                "ok",
                "error_code",
                "signed_delta",
                "metric",
                "hypothesis_id",
                "removed",
            )
            if k in result
        },
    )
