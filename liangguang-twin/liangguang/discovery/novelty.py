"""Catalog-relative equivalence of labeled connectivity, POVMs, and absolute responses."""

from collections import defaultdict
import hashlib
import json

import numpy as np
from scipy.optimize import linear_sum_assignment

from liangguang.core.catalog import COMPONENT_CATALOG
from liangguang.physics.jones import hwp_matrix, qwp_matrix
from liangguang.core.optical_graph import OpticalNode, trace_connections
from liangguang.core.types import ComponentType as T
from liangguang.discovery.referee import CachedPortOperatorEvaluator
from liangguang.physics.engine import calibrated_apd_qe
from liangguang.physics.gaussian_3d import trace_3d_gaussian_bench


AXES = np.repeat(np.eye(3), 2, axis=0) * np.tile([1, -1], 3)[:, None]
DEFAULT_DRIFT = (("common", 17), ("independent", 17))
CATALOG_DATE = "2026-12-11"


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def edges(bench):
    nodes = [OpticalNode(node_id=c.id, type=c.type, z=c.z, params=c.params) for c in bench.components]
    return trace_connections(nodes, {c.id: (c.x, c.y) for c in bench.components})


def port_coefficients(bench, evaluator=None):
    """Rows a,b,c,d mean E = a I + b Z + c X + d Y in optical Stokes order."""
    rows = (evaluator or CachedPortOperatorEvaluator()).evaluate_batch(bench, AXES, full_precision=True)
    ids = sorted(rows[0])
    p = np.asarray([[r[i] for r in rows] for i in ids]).reshape(len(ids), 3, 2)
    return ids, np.column_stack((p.mean(axis=(1, 2)), (p[:, :, 0] - p[:, :, 1]) / 2))


def effect_matrices(ids, coeff):
    return {i: np.array([[a + b, c - 1j * d], [c + 1j * d, a - b]]) for i, (a, b, c, d) in zip(ids, coeff)}


def normalized(p):
    return p / max(p[:, 0].sum(), 1e-15)


def set_distance(left, right):
    if left.shape != right.shape:
        return None
    if len(left) == 0:
        return 0.0
    cost = np.linalg.norm(left[:, None] - right[None, :], axis=2)
    i, j = linear_sum_assignment(cost**2)
    return float(np.linalg.norm(cost[i, j]))


def _signature(rows):
    return digest(sorted(tuple(0.0 if abs(x) < 5e-11 else round(float(x), 10) for x in row) for row in rows))


def simplify_and_prune_bench(bench, *, tolerance=1e-10, objective=None, retune=None, structural_only=False):
    """Only accept deletion against the ORIGINAL port operator or objective. Preserve port identities."""
    b = bench.model_copy(deep=True)
    if objective is None:
        evaluator = CachedPortOperatorEvaluator()
        ids, original = port_coefficients(b, evaluator)
        original = normalized(original)
    else:
        target = objective(b)
    while True:
        links = edges(b)
        connected = {e.dst_node for e in links}
        unused = [c.id for c in b.components if c.type not in (T.PPKTP, T.APD) and c.id not in connected]
        plates = {}
        for c in b.components:
            if c.type in (T.HWP, T.QWP):
                p = COMPONENT_CATALOG[c.type].default_params | c.params
                angle = p["angle_deg"] + p["zero_offset_deg"] + c.hidden_params.get("zero_offset_deg", 0)
                err = p["retardance_err_deg"] + c.hidden_params.get("retardance_err_deg", 0)
                err += 0.015 * (p["tilt_deg"] + c.hidden_params.get("tilt_deg", 0)) ** 2
                plates[c.id] = (hwp_matrix if c.type == T.HWP else qwp_matrix)(angle, err)

        def scalar_phase(u):
            return np.linalg.norm(u - np.eye(2) * np.trace(u) / 2) < tolerance

        pairs = [(i,) for i, u in plates.items() if scalar_phase(u)]
        pairs.extend(
            (e.src_node, e.dst_node)
            for e in links
            if e.src_node in plates
            and e.dst_node in plates
            and scalar_phase(plates[e.dst_node] @ plates[e.src_node])
        )
        singles = [] if structural_only else [(c.id,) for c in b.components if c.type not in (T.APD, T.PPKTP)]
        for group in [(i,) for i in unused] + pairs + singles:
            trial = b.model_copy(deep=True)
            trial.components = [c for c in trial.components if c.id not in group]
            if retune:
                trial = retune(trial)
            if objective:
                keep = abs(objective(trial) - target) <= tolerance
            else:
                names, p = port_coefficients(trial, evaluator)
                keep = names == ids and np.allclose(normalized(p), original, atol=tolerance, rtol=0)
            if keep:
                b = trial
                break
        else:
            return b


def canonical_topology_hash(bench):
    b = simplify_and_prune_bench(bench, structural_only=True)
    return canonical_connections(b, edges(b))


def canonical_connections(b, links):
    """Canonical directed connectivity for a solver-resolved optical network."""
    parents, children = defaultdict(list), defaultdict(list)
    for e in links:
        parents[e.dst_node].append(e.src_node)
        children[e.src_node].append(e.dst_node)
    # Ignore paths that cannot reach any APD. Port labels are arbitrary within a splitter.
    live = {c.id for c in b.components if c.type == T.APD and c.id in parents}
    todo = list(live)
    while todo:
        for i in parents[todo.pop()]:
            if i not in live:
                live.add(i)
                todo.append(i)
    ids = sorted(live)
    labels = {i: b.get_component(i).type.value for i in ids}

    def canonical(colors):
        while True:
            keys = {
                i: (
                    colors[i],
                    tuple(sorted(colors[j] for j in parents[i] if j in live)),
                    tuple(sorted(colors[j] for j in children[i] if j in live)),
                )
                for i in ids
            }
            palette = {k: n for n, k in enumerate(sorted(set(keys.values())))}
            refined = {i: palette[k] for i, k in keys.items()}
            if len(set(refined.values())) == len(set(colors.values())):
                break
            colors = refined
        groups = defaultdict(list)
        for i, c in refined.items():
            groups[c].append(i)
        for c in sorted(groups):
            if len(groups[c]) > 1:
                return min(canonical(refined | {i: len(groups)}) for i in groups[c])
        order = sorted(ids, key=refined.get)
        return tuple((labels[i], tuple(sorted(refined[j] for j in children[i] if j in live))) for i in order)

    return digest(canonical(labels))


def perturb_bench(bench, mode, seed):
    if mode not in ("common", "independent"):
        raise ValueError("Unknown physical drift mode")
    b = bench.model_copy(deep=True)
    shifts = {}
    for c in sorted(b.components, key=lambda c: (c.type.value, c.x, c.y)):
        key = (c.type, "common" if mode == "common" else c.params.get("physical_id", c.id))
        if key not in shifts:
            # Couple nuisance draws across comparison benches by mount location, never by name.
            coords = [] if mode == "common" else [c.x, c.y]
            rng = np.random.default_rng(np.random.SeedSequence([seed, list(T).index(c.type), *coords]))
            shifts[key] = rng.normal(size=2)
        u, v = shifts[key]
        if c.type in (T.HWP, T.QWP):
            c.hidden_params.update(zero_offset_deg=2 * u, retardance_err_deg=1.2 * v)
        elif c.type == T.BD:
            c.hidden_params["pitch_tilt_mrad"] = 0.06 * u
        elif c.type == T.FC:
            c.hidden_params["offset_x_um"] = 0.5 * u
        elif c.type == T.APD:
            c.hidden_params["rel_efficiency"] = c.hidden_params.get("rel_efficiency", 1) * np.exp(0.015 * v)
    return b


def gaussian_coefficients(bench):
    """Linear Gaussian port effects using every nonzero path of a full-rank input."""
    b = bench.model_copy(deep=True)
    src = next(c for c in b.components if c.type == T.PPKTP)
    src.hidden_params["hidden_bloch"] = [0, 0, 0]
    ops = {}
    trace = trace_3d_gaussian_bench(b, port_operators=ops)
    if abs(trace["closure_residual"]) > 1e-6 or trace["truncated_branch_power"] > 1e-8:
        raise ValueError("Gaussian trace did not close")
    ids = sorted(c.id for c in b.components if c.type == T.APD)
    rows = []
    for i in ids:
        e = ops.get(i, np.zeros((2, 2))) * calibrated_apd_qe(b.get_component(i))
        rows.append([e.trace().real / 2, (e[0, 0] - e[1, 1]).real / 2, e[1, 0].real, e[1, 0].imag])
    return ids, np.asarray(rows).reshape(-1, 4)


class NoveltyAuditor:
    def __init__(self, reference_catalog=None, drift_ensemble=DEFAULT_DRIFT, engine=None, *, response_features=None):
        if reference_catalog is None:
            from liangguang.discovery.baselines import reference_catalog as catalog

            reference_catalog = catalog()
        self.catalog = reference_catalog
        self.ensemble = tuple(drift_ensemble)
        self.evaluator = CachedPortOperatorEvaluator(engine)
        self.references = {}
        self.response_features = response_features

    def _features(self, bench):
        if self.response_features is not None:
            return self.response_features(bench, self.ensemble)
        _, p = port_coefficients(bench, self.evaluator)
        responses = []
        for mode, seed in self.ensemble:
            b = perturb_bench(bench, mode, seed)
            ids, g = gaussian_coefficients(b)
            # Absolute counts under a fixed 1000-herald, 20-ms exposure (S1 rate convention).
            sim = self.evaluator.engine.simulate(b, deterministic_counts=True, full_precision=True)
            background = {p.detector_id: p.pump_leakage_hz for p in sim.apds}
            bg = np.array(
                [background[i] + b.get_component(i).params.get("dark_count_hz", 150.0) for i in ids]
            )
            dead = np.array([b.get_component(i).params.get("dead_time_ns", 50.0) for i in ids]) * 1e-9
            rate = 50000 * (g[:, :1] + g[:, 1:] @ AXES.T) + bg[:, None]
            responses.append(0.020 * rate / (1 + rate * dead[:, None]))
        return canonical_topology_hash(bench), normalized(p), np.column_stack([normalized(p), *responses])

    def identity(self, bench):
        topology, p, response = self._features(bench)
        return dict(
            canonical_topology_hash=topology,
            ideal_operator_class=_signature(p),
            drift_response_signature=_signature(response),
        )

    def audit(self, bench):
        topology, p, response = self._features(bench)
        comparisons = {}
        for key, b in self.catalog.items():
            if key not in self.references:
                self.references[key] = self._features(b)
            t, q, r = self.references[key]
            comparisons[key] = dict(
                same_topology=t == topology,
                ideal_distance=set_distance(p, q),
                response_distance=set_distance(response, r),
            )
        known = [k for k, v in comparisons.items() if v["same_topology"]]
        equivalent = [
            k
            for k, v in comparisons.items()
            if v["ideal_distance"] is not None and v["ideal_distance"] < 1e-10
        ]
        distinct = [k for k in equivalent if comparisons[k]["response_distance"] > 1e-6]
        return dict(
            canonical_topology_hash=topology,
            ideal_operator_class=_signature(p),
            drift_response_signature=_signature(response),
            catalog_date=CATALOG_DATE,
            drift_ensemble=self.ensemble,
            comparisons=comparisons,
            distinct_from=distinct,
            classification="known_topology_retune"
            if known
            else "new_realization_same_ideal_povm"
            if equivalent
            else "novel_operator_in_checked_catalog",
            drift_classification="ideal_equivalent_distinct_drift_response"
            if distinct
            else "no_distinct_equivalent_found",
            scope="Finite checked catalog only; global priority is untested.",
        )


def audit_candidate_novelty(bench, *, reference_catalog=None, drift_ensemble=DEFAULT_DRIFT, engine=None):
    return NoveltyAuditor(reference_catalog, drift_ensemble, engine).audit(bench)
