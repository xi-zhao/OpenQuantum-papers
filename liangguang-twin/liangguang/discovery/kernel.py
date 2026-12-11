"""Budgeted search from a single source. Lower task loss is better."""

from dataclasses import dataclass, asdict
from itertools import product
from typing import Callable

import numpy as np

from liangguang.core.types import BenchState, ComponentSpec, ComponentType as T, Direction
from liangguang.core.optical_graph import bench_to_optical_graph, output_rays
from liangguang.discovery.inventory import InventorySpec, audit_bench_against_inventory
from liangguang.discovery.novelty import (
    NoveltyAuditor,
    digest,
    simplify_and_prune_bench,
)

EVIDENCE = "offline_assumed_inventory_synthetic_drift_rehearsal"
LIMIT = "台面适配、真实优势与新物理均待合作台实测。"


@dataclass(frozen=True)
class DiscoveryTaskContract:
    task_id: str
    detector_budget: int
    incident_trials: int
    exposure_s: float
    eval_budget: int
    observation: str
    objective: Callable
    optimistic_bound: float
    bound_basis: str
    strong_baseline_factory: Callable
    min_resolvable_margin: float
    signed_intervention: Callable
    phase_encoding: bool = False
    tune_baseline: Callable | None = None


@dataclass
class DiscoveryCampaignResult:
    task_id: str
    seed: list
    inventory: dict
    evidence_status: str
    eval_count: int
    candidates_evaluated: list
    best_candidate: dict | None
    strong_baselines: dict
    optimistic_bound: float
    stop_reason: str
    novelty_audit: dict
    falsification_report: dict
    photon_ledger: dict
    replay_command: str
    resources: dict

    def model_dump(self):
        return asdict(self)


class AtomicOpticalGenerator:
    """Grow from open ray ends. Detector positions mark provisional output sockets."""

    splitters = (T.BS, T.PBS, T.BD)
    plates = (T.HWP, T.QWP)

    def __init__(self, inventory: InventorySpec, contract=None):
        self.inventory = inventory
        self.contract = contract
        self.stock = {i.component_type: i for i in inventory.items if i.quantity}

    def start(self):
        return BenchState(
            width=32, height=32, components=[ComponentSpec(id="source", type=T.PPKTP, x=1, y=16)]
        )

    def open_sockets(self, bench):
        """Nearest in-bounds grid cell on each illuminated, unconnected exit."""
        ends = {}
        bench_to_optical_graph(bench, free_ends=ends)
        return [
            dict(socket=list(socket), from_id=cid, port=port)
            for socket, cid, port in ends
            if 0 <= socket[0] < bench.width and 0 <= socket[1] < bench.height
        ]

    def _place(self, bench, kind, x, y, **params):
        if not (0 <= x < bench.width and 0 <= y < bench.height) or any(
            (c.x, c.y) == (x, y) for c in bench.components
        ):
            raise ValueError("Atomic move collides or leaves board")
        if kind not in self.stock:
            raise ValueError("Unavailable optic")
        lot = self.stock[kind]
        index = len(bench.components)
        while bench.get_component(f"n{index}"):
            index += 1
        c = ComponentSpec(
            id=f"n{index}",
            type=kind,
            x=x,
            y=y,
            params=lot.fixed_params | {"inventory_item_id": lot.item_id} | params,
        )
        bench.components.append(c)
        return c

    def append_optic(self, b, socket, kind, **params):
        x, y, d = socket
        c = self._place(b, kind, x, y, **params)
        return [(x + dx, y + dy, out) for _, out, (dx, dy) in output_rays(c, d)]

    def branch_splitter(self, b, socket, kind, **params):
        if kind not in self.splitters:
            raise ValueError("Expected a branching optic")
        return self.append_optic(b, socket, kind, **params)

    def rewire_port(self, b, cid, orientation):
        c = b.get_component(cid)
        if c.type not in (T.BS, T.PBS, T.MIRROR) or orientation not in ("/", "\\"):
            raise ValueError("Invalid port rewiring")
        c.params["orientation"] = orientation

    def share_physical_element(self, b, first, second):
        a, c = b.get_component(first), b.get_component(second)
        if a.type != c.type or not self.stock[a.type].shared_element_allowed:
            raise ValueError("Incompatible physical elements")
        c.params = dict(a.params)
        c.params["physical_id"] = a.params.setdefault("physical_id", first)

    def tune_knobs(self, b, cid, angle):
        c = b.get_component(cid)
        lo, hi = self.stock[c.type].tunable_bounds["angle_deg"]
        c.params["angle_deg"] = float(np.clip(angle, lo, hi))

    def prune_and_retune(self, b, **options):
        return simplify_and_prune_bench(b, **options)

    def propose(self, rng, ports):
        b = self.start()
        sockets = [(2, 16, Direction.E)]
        moves = []
        incidence = {}
        try:
            if T.DM in self.stock and rng.random() < 0.5:
                sockets = self.append_optic(b, sockets[0], T.DM)
                moves.append(["append_optic", b.components[-1].id, "DM"])
            while sockets:
                x, y, d = sockets.pop(int(rng.integers(len(sockets))))
                for _ in range(int(rng.integers(0, 4))):
                    kind = rng.choice([t.value for t in self.plates if t in self.stock])
                    ((x, y, d),) = self.append_optic(b, (x, y, d), T(kind))
                    c = b.components[-1]
                    self.tune_knobs(b, c.id, float(rng.uniform(0, 180)))
                    incidence[c.id] = d
                    dx, dy = d.delta()
                    others = [
                        p
                        for p in b.components[:-1]
                        if p.type == c.type
                        and incidence.get(p.id) == d
                        and abs(c.x - p.x) == abs(dy)
                        and abs(c.y - p.y) == abs(dx)
                    ]
                    if others and rng.random() < 0.15:
                        self.share_physical_element(b, others[int(rng.integers(len(others)))].id, c.id)
                    moves.append(["append_optic", c.id, c.type.value, dict(c.params)])
                complete = sum(c.type == T.APD for c in b.components)
                if len(sockets) + complete + 1 < ports:
                    kind = T(rng.choice([t.value for t in self.splitters if t in self.stock]))
                    params = {"displacement_dir": int(rng.choice([-1, 1]))} if kind == T.BD else {}
                    ends = self.branch_splitter(b, (x, y, d), kind, **params)
                    c = b.components[-1]
                    if kind != T.BD and rng.random() < 0.5:
                        self.rewire_port(b, c.id, "\\")
                        ends = [(x + dx, y + dy, out) for _, out, (dx, dy) in output_rays(c, d)]
                    sockets.extend(ends)
                    moves.append(["branch_splitter", c.id, c.type.value, dict(c.params)])
                else:
                    self.append_optic(b, (x, y, d), T.APD)
                    moves.append(["append_optic", b.components[-1].id, "APD"])
            return b, moves, None
        except (ValueError, KeyError) as exc:
            return b, moves, str(exc)

    def exhaustive(self):
        """Complete feed-forward small-stock grammar, at most one visit per mount per ray."""

        def extend(b, sockets):
            if not sockets:
                if any(c.type == T.APD for c in b.components):
                    yield b
                return
            (x, y, d, path), *tail = sockets
            yield from extend(b, tail)
            for kind in (T.HWP, T.PBS, T.APD):
                if kind not in self.stock or kind in path:
                    continue
                trial = b.model_copy(deep=True)
                used = [c for c in trial.components if c.type == kind]
                if len(used) >= self.stock[kind].quantity:
                    continue
                ends = self.append_optic(trial, (x, y, d), kind)
                yield from extend(trial, [(*s, path | {kind}) for s in ends] + tail)

        yield from extend(self.start(), [(2, 16, Direction.E, set())])


def enumerate_small_inventory_graphs(inventory):
    """Independent constructive oracle: a single splitter and subsets of its outgoing rails."""

    def node(kind, x, y, **params):
        return ComponentSpec(id=f"{kind.value}-{x}-{y}", type=kind, x=x, y=y, params=params)

    for split, before in product((False, True), repeat=2):
        rails = 2 if split else 1
        for after in product((False, True), repeat=rails):
            if before + sum(after) > 1:
                continue
            for detected in product((False, True), repeat=rails):
                if not any(detected):
                    continue
                nodes = [node(T.PPKTP, 1, 8)]
                if before:
                    nodes.append(node(T.HWP, 2, 8))
                if split:
                    nodes.append(node(T.PBS, 4, 8))
                for rail, (plate, apd) in enumerate(zip(after, detected)):
                    x, y, dx, dy = (5, 8, 1, 0) if rail == 0 else (4, 7, 0, -1)
                    if plate:
                        nodes.append(node(T.HWP, x, y, physical_id="plate"))
                    if apd:
                        nodes.append(node(T.APD, x + dx, y + dy))
                b = BenchState(components=nodes)
                if audit_bench_against_inventory(b, inventory)["passed"]:
                    yield b


def run_discovery_campaign(contract, inventory, *, seeds=(42, 101), max_evals=None, reference_catalog=None):
    from liangguang.discovery.falsifier import AutoFalsifier

    seeds = tuple(seeds)
    if not seeds or contract.detector_budget < 1 or contract.min_resolvable_margin < 0:
        raise ValueError("Invalid campaign budget")
    seed = int(np.random.SeedSequence(seeds).generate_state(1)[0])
    budget = contract.eval_budget if max_evals is None else max_evals
    if budget < 0:
        raise ValueError("Negative evaluation budget")
    baselines = {}

    def score(b, stage):
        result = contract.objective(b, seed, stage)
        if not np.isfinite(result["mse"]):
            raise ValueError("Nonfinite objective")
        return result

    for name, base in contract.strong_baseline_factory().items():
        variants = [base]
        for index in range(1, max(1, budget)):
            if contract.tune_baseline:
                variants.append(contract.tune_baseline(name, base, index, seed))
                continue
            offset = (-3, 3)[index % 2]
            trial = base.model_copy(deep=True)
            for c in trial.components:
                if c.type in (T.HWP, T.QWP):
                    c.params["angle_deg"] = (c.params.get("angle_deg", 0) + offset) % 180
            variants.append(trial)
        fits = []
        for b in variants:
            if not audit_bench_against_inventory(b, inventory)["passed"]:
                raise ValueError(f"Baseline {name} exceeds inventory")
            fits.append(score(b, "selection"))
        idx = min(range(len(fits)), key=lambda i: fits[i]["mse"])
        baselines[name] = dict(
            bench=variants[idx].evidence_snapshot(),
            tuning=fits,
            selected_index=idx,
            selection_mse=fits[idx]["mse"],
            variant_hashes=[digest(v.evidence_snapshot()) for v in variants],
        )
    strongest = min(baselines, key=lambda k: baselines[k]["selection_mse"])
    control = BenchState.model_validate(baselines[strongest]["bench"])
    generator = AtomicOpticalGenerator(inventory, contract)
    auditor = NoveltyAuditor(reference_catalog=reference_catalog)
    seen = {}
    pool = []
    best = None
    stop = (
        "baseline_saturates_bound"
        if baselines[strongest]["selection_mse"] - contract.optimistic_bound < contract.min_resolvable_margin
        else "evaluation_budget_exhausted"
    )
    rng = np.random.default_rng(seed)
    if stop != "baseline_saturates_bound":
        for idx in range(budget):
            if best is not None and idx % 4 == 3:
                parent = BenchState.model_validate(best["bench"])
                b = generator.prune_and_retune(parent)
                moves = [
                    [
                        "prune_and_retune",
                        best["index"],
                        [c.id for c in parent.components if not b.get_component(c.id)],
                    ]
                ]
                plates = [c for c in b.components if c.type in generator.plates]
                if plates:
                    pick = plates[int(rng.integers(len(plates)))]
                    angle = (pick.params.get("angle_deg", 0) + rng.normal(0, 5)) % 180
                    for c in plates:
                        if c.params.get("physical_id", c.id) == pick.params.get("physical_id", pick.id):
                            generator.tune_knobs(b, c.id, angle)
                            moves.append(["tune_knobs", c.id, angle])
                error = None
            else:
                b, moves, error = generator.propose(rng, contract.detector_budget)
            row = dict(index=idx, bench=b.evidence_snapshot(), moves=moves)
            pool.append(row)
            try:
                if error:
                    raise ValueError(error)
                audit = audit_bench_against_inventory(b, inventory)
                if not audit["passed"]:
                    raise ValueError(str(audit["violations"]))
                row["selection"] = score(b, "selection")
                identity = auditor.identity(b)
                row.update(identity)
                key = tuple(identity.values())
                if key in seen:
                    row.update(
                        status="pruned",
                        reason="equivalent in all three audited layers",
                        duplicate_of=seen[key],
                    )
                    continue
                seen[key] = idx
                row["status"] = "evaluated"
                if best is None or row["selection"]["mse"] < best["selection"]["mse"]:
                    best = row
            except ValueError as exc:
                row.update(status="pruned", reason=str(exc))
    candidate = BenchState.model_validate(best["bench"]) if best else control
    # Finalists and all controls are fixed before the first confirmation observation.
    try:
        prediction = contract.signed_intervention(candidate, control, seed, "seal", None, inventory)
    except ValueError as exc:
        # A stock control may not realize a candidate's requested transmission.
        prediction = dict(batch="prediction", interval=[0.0, 0.0], failure_reason=str(exc))

    commitment = digest(prediction)
    for entry in baselines.values():
        entry["holdout"] = score(BenchState.model_validate(entry["bench"]), "holdout")
    result = score(candidate, "holdout") if best else baselines[strongest]["holdout"]
    if best:
        best["holdout"] = result
    try:
        if "failure_reason" in prediction:
            raise ValueError(prediction["failure_reason"])
        evidence = contract.signed_intervention(candidate, control, seed, "verify", prediction, inventory)
    except ValueError as exc:
        evidence = dict(
            sealed_prediction=prediction,
            commitment=commitment,
            batch="confirmation",
            observed_delta=None,
            within_prediction=False,
            positive_survives_controls=False,
            failure_reason=str(exc),
        )
    if digest(evidence["sealed_prediction"]) != commitment or evidence["commitment"] != commitment:
        raise ValueError("Prediction changed after confirmation was opened")
    margin = min(v["holdout"]["mse"] for v in baselines.values()) - result["mse"]
    if "confirmed_region_margin" in evidence:
        margin = evidence["confirmed_region_margin"]
    falsification = AutoFalsifier(inventory, auditor).audit(
        candidate,
        contract=contract,
        intervention=evidence,
        claim={
            "positive": bool(best and margin > contract.min_resolvable_margin),
            **({"science_ports": result["science_ports"]} if "science_ports" in result else {}),
        },
    )
    if best:
        stop = (
            "offline_candidate_passed"
            if margin > contract.min_resolvable_margin and falsification["falsification_passed"]
            else "no_resolvable_advantage"
        )
    if best is None and stop == "evaluation_budget_exhausted":
        stop = "no_feasible_candidate"
    return DiscoveryCampaignResult(
        contract.task_id,
        list(seeds),
        inventory.model_dump(),
        EVIDENCE,
        len(pool),
        pool,
        best,
        baselines,
        contract.optimistic_bound,
        stop,
        falsification["novelty_audit"],
        falsification,
        falsification["photon_ledger"],
        f".venv/bin/python -m liangguang.discovery.tracks --track {contract.task_id} --seeds {','.join(map(str, seeds))} --max-evals {budget}",
        dict(
            observation=contract.observation,
            incident_trials=contract.incident_trials,
            exposure_s=contract.exposure_s,
            detector_budget=contract.detector_budget,
            min_resolvable_margin=contract.min_resolvable_margin,
            optimistic_bound_basis=contract.bound_basis,
            strongest_at_freeze=strongest,
            eval_budget=budget,
            baseline_tuning_evaluations=sum(len(v["tuning"]) for v in baselines.values()),
            scope=LIMIT,
        ),
    )
