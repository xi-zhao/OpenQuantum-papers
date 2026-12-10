"""Blank-board synthesis against public transfer/effect specifications.

Search costs one call per evaluated Jones model or bench simulation. Terminal
verification uses an independent, unmetered evaluator inaccessible to search.
"""

from collections import Counter
from itertools import product
from pathlib import Path
import json
import math
import os
import tempfile
import time

import numpy as np
from scipy.linalg import expm
from scipy.optimize import least_squares

from liangguang.core.optical_graph import (
    OpticalGraph,
    OpticalNode,
    add_source_chain,
    add_mzi_core,
    add_detector_bank,
    add_polarization_analyzer,
    add_bd_rail_layer,
    trace_connections,
)
from liangguang.core.types import Action, ComponentType as T
from liangguang.env.environment import LiangGuangEnv
from liangguang.physics.jones import hwp_matrix, qwp_matrix, bloch_to_rho
from liangguang.physics.layout import compile_physical_layout, dual_blueprint
from liangguang.tasks.frontier import FRONTIER_TASK_REGISTRY

SOLVERS = ("raw_grid_blind", "graph_layout_blind", "graph_bilevel_blind")
PRIMARY = ("l5_bian_sic_povm", "l5_gao_yang_lee_mzi")
ALL_FRONTIER = tuple(FRONTIER_TASK_REGISTRY)
FAILURES = (
    "topology_mismatch",
    "opl_mismatch",
    "layout_infeasible",
    "shortcut_violation",
    "budget_exceeded",
    "physics_mismatch",
)
PLATES = {T.HWP: hwp_matrix, T.QWP: qwp_matrix}


class BudgetSpent(Exception):
    pass


class Meter:
    def __init__(self, limit):
        self.limit, self.calls = limit, 0
        self.incumbent = None

    def charge(self, reserve=1):
        if self.calls >= self.limit - reserve:
            raise BudgetSpent()
        self.calls += 1


def _fit(residual, start, bounds, continuous, meter, rng):
    def evaluate(x):
        meter.charge()
        return residual(x)

    if continuous:
        return least_squares(evaluate, start, bounds=bounds, max_nfev=140, gtol=1e-9, ftol=1e-9, xtol=1e-9).x
    x = np.array(
        [
            np.clip(round(v / 11.25) * 11.25, lo, hi) if hi - lo > 2 else round(v * 8) / 8
            for v, lo, hi in zip(start, *bounds)
        ]
    )
    best = np.linalg.norm(evaluate(x))
    for refinement in range(4):
        for j in rng.permutation(len(x)):
            # One global discrete sweep followed by successively finer local grids.
            lo, hi = bounds[0][j], bounds[1][j]
            grid = np.arange(-180.0, 180.0, 11.25) if hi - lo > 2 else np.linspace(lo, hi, 9)
            if refinement:
                delta = (11.25 if hi - lo > 2 else 0.125) / 4**refinement
                grid = np.clip(x[j] + np.arange(-4, 5) * delta, lo, hi)
            for v in grid:
                trial = x.copy()
                trial[j] = v
                loss = np.linalg.norm(evaluate(trial))
                if loss < best:
                    x, best = trial, loss
    return x


def _rotation(types, angles):
    u = np.eye(2, dtype=complex)
    for typ, theta in zip(types, angles):
        u = PLATES[typ](theta) @ u
    return u


def _tree(obs, rng, continuous, meter):
    """Search two-stage binary instruments with a variable partial first split."""
    axes = obs.target_metadata["stokes_axes"]
    effects = np.array([bloch_to_rho(*axis) / 2 for axis in axes])
    best = None
    single = [(T.HWP,), (T.QWP,)]
    for branches in [*product(single, repeat=2), ((T.QWP, T.HWP), (T.QWP, T.HWP))]:
        n = len(branches[0])

        def residual(v):
            mats = []
            for i, split in enumerate((v[:2], 1 - v[:2])):
                k = _rotation(branches[i], v[2 + i * n : 2 + (i + 1) * n]) @ np.diag(np.sqrt(split))
                mats.extend(np.outer(row.conj(), row) for row in k)
            diff = np.array(mats) - effects
            return np.r_[diff.real.ravel(), diff.imag.ravel()]

        lower, upper = [0.0, 0.0] + [-180.0] * (2 * n), [1.0, 1.0] + [180.0] * (2 * n)
        start = np.r_[0.6, 0.4, rng.uniform(-40, 40, 2 * n)]
        v = _fit(residual, start, (lower, upper), continuous, meter, rng)
        meter.charge()
        loss = np.linalg.norm(residual(v))
        g = OpticalGraph(
            graph_id="binary-instrument", breadboard_stock=f"{obs.bench.width}x{obs.bench.height}"
        )
        add_source_chain(g, rail=2, with_lens=True)

        def optic(name, typ, x, y, **params):
            g.nodes.append(OpticalNode(node_id=name, type=typ, stage_hint=x, rail=y, params=params))

        optic("split", T.PBS, 5, 2, orientation="\\", t_h=v[0], t_v=v[1])
        for i, (dx, dy) in enumerate(((1, 0), (0, 1))):
            branch = OpticalGraph(graph_id="analyzer")
            settings = dict(zip(branches[i], v[2 + i * n : 2 + (i + 1) * n]))
            add_polarization_analyzer(
                branch,
                qwp_angle_deg=settings.get(T.QWP),
                hwp_angle_deg=settings.get(T.HWP),
                with_fc_smf=False,
            )
            for node in branch.nodes:
                along, cross = node.stage_hint + 1, node.rail
                node.stage_hint, node.rail = 5 + along * dx + cross * dy, 2 + along * dy + cross * dx
                if node.type == T.APD:
                    node.node_id = f"p{2 * i + int('_r_' in node.node_id)}"
                else:
                    node.node_id = f"branch{i}_{node.node_id}"
                if node.type == T.PBS:
                    node.params.update(t_h=1.0, t_v=0.0)
                g.nodes.append(node)
        g.edges = trace_connections(g.nodes, {c.node_id: (c.stage_hint, c.rail) for c in g.nodes})
        if compile_physical_layout(g).feasible and (best is None or loss < best[0]):
            best = loss, g
            meter.incumbent = g
        if best and best[0] < 1e-5:
            break
    return best[1] if best else None


def _transfer(obs, rng, continuous, meter):
    """Search a passive two-singular-value processor for a public matrix family.

    Try a translated bare reference and an identity substrate stack. Learn the
    setpoints on a public 3×3 grid, tracking one continuous choice of angles.
    """
    domain = obs.target_metadata["domain"]
    targets = []
    for beta, phi in product(*(np.linspace(lo, hi, 3) for lo, hi in domain)):
        axes = {"X": np.array([[0, 1], [1, 0]]), "Z": np.diag([1, -1]), "Y": np.array([[0, -1j], [1j, 0]])}
        functions = {"cos": np.cos, "sin": np.sin}
        h = sum(
            complex(*coefficient) * functions[fn](phi) * axes[axis]
            for axis, fn, coefficient in obs.target_metadata["generator_terms"]
        )
        matrix = expm(-beta * h)
        singular = np.linalg.svd(matrix, compute_uv=False)
        targets.append((matrix / singular[0], singular[1] / singular[0]))
    best = None
    for plates in ((T.HWP,), (T.QWP, T.HWP, T.QWP)):
        n = len(plates)
        controls = []
        losses = []
        values = []
        start = rng.uniform(-40, 40, 2 * n + 1)
        for index, (matrix, ratio) in enumerate(targets):
            if index and index % 3 == 0:
                start = values[index - 3]

            def residual(v):
                unitary = (
                    _rotation(plates, v[n : 2 * n])
                    @ np.diag([1, ratio])
                    @ _rotation(plates, v[:n])
                    * np.exp(1j * np.deg2rad(v[-1]))
                )
                diff = unitary - matrix
                return np.r_[diff.real.ravel(), diff.imag.ravel()]

            val = _fit(
                residual, start, ([-360.0] * (2 * n + 1), [360.0] * (2 * n + 1)), continuous, meter, rng
            )
            meter.charge()
            values.append(val)
            losses.append(np.linalg.norm(residual(val)))
            controls.append(np.r_[val[:n], ratio**2, val[n:]])
            start = val
        grid = np.array(controls).reshape(3, 3, -1)
        g = OpticalGraph(
            graph_id="two-arm-processor",
            family="mzi",
            breadboard_stock=f"{obs.bench.width}x{obs.bench.height}",
        )
        add_source_chain(g, rail=7, with_lens=True)
        types = [*plates, T.PBS, *plates]

        def chain(identity):
            nodes = []
            for i, t in enumerate(types):
                cube = t == T.PBS
                key = "t_v" if cube else "angle_deg"
                params = {"t_h": 1.0, "beam_dump_reflected": True} if cube else {}
                params[key] = float(cube) if identity else float(grid[:, :, i].mean())
                if not identity:
                    params["control_grid"] = grid[:, :, i].tolist()
                nodes.append(
                    OpticalNode(node_id=f"{'ref' if identity else 'elem'}{i}", type=t, params=params)
                )
            return nodes

        base = g
        for reference in ([], chain(True)):
            g = base.model_copy(deep=True)
            add_mzi_core(g, reference, chain(False))
            mirror = next(c for c in g.nodes if c.node_id == "M_evo")
            mirror.params.update(
                control_grid=grid[:, :, -1].tolist(), phase_shift_deg=float(grid[:, :, -1].mean())
            )
            end = next(c for c in g.nodes if c.node_id == "BS2")
            add_detector_bank(g, [end.rail], prefix="p0", with_fc_smf=False)
            add_detector_bank(
                g, [end.rail - 1], stage=end.stage_hint, prefix="p1", with_fc_smf=False, direction="N"
            )
            score = (max(losses), len(g.nodes))
            if compile_physical_layout(g).feasible and (best is None or score < best[0]):
                best = score, g
                meter.incumbent = g
    return best[1] if best else None


def _walk_search(obs, continuous, meter, rng):
    """Search homogeneous coin schedules and optional polarization-selective loss."""
    target = obs.target_metadata
    best = None
    for depth in target.get("depths", [4, 6]):
        reference = target.get("depth_targets", {}).get(str(depth), {})
        profiles = reference.get("spatial_profiles")
        loss_control = not profiles

        def propagate(v, ket, loss):
            wave = np.array([ket], complex)
            history = []
            for step in range(depth):
                moved = wave @ hwp_matrix(v[step]).T
                moved[:, 1] *= np.sqrt(loss)
                wave = np.zeros((step + 2, 2), complex)
                wave[:-1, 0], wave[1:, 1] = moved[:, 0], moved[:, 1]
                history.append(wave)
            return history

        def residual(v):
            errors = []
            for label, ket in (
                [("H", [1, 0]), ("R", [1 / np.sqrt(2), 1j / np.sqrt(2)])]
                if profiles
                else [("D", np.array([1, 1]) / np.sqrt(2)), ("R", np.array([1, 1j]) / np.sqrt(2))]
            ):
                history = propagate(v, ket, v[-1] if loss_control else 1.0)
                if profiles:
                    for wave, selected in zip(history, profiles[label]):
                        errors.extend((abs(wave) ** 2).sum(axis=1) - selected)
                    central = history[-1][depth // 2]
                    expected = np.asarray(reference["final_coin_density"][label])
                    rho = np.outer(central, central.conj())
                    errors.extend((rho.real - expected[0]).ravel())
                    errors.extend((rho.imag - expected[1]).ravel())
                else:
                    p = (abs(history[-1]) ** 2).sum(axis=1)
                    q = (abs(propagate(v, ket, 1.0)[-1]) ** 2).sum(axis=1)
                    pos = np.arange(depth + 1) - depth / 2
                    errors.extend(
                        [
                            max(0, p @ pos / p.sum() + 0.8),
                            q @ pos,
                            max(0, 0.15 - p[0] / p.sum() + q[0]),
                            max(0, 0.12 - p.sum()),
                            max(0, p.sum() - 0.8),
                        ]
                    )
            return np.array(errors)

        x = list(rng.uniform(-30, 30, depth)) + ([0.5] if loss_control else [])
        low = [-90.0] * depth + ([0.05] if loss_control else [])
        high = [90.0] * depth + ([1.0] if loss_control else [])
        v = _fit(residual, x, (low, high), continuous, meter, rng)
        g = OpticalGraph(
            graph_id="layered-walk",
            family="bd_array",
            breadboard_stock=f"{obs.bench.width}x{obs.bench.height}",
        )
        add_source_chain(g, rail=1, with_lens=True)
        for t in range(depth):
            rails = range(1, t + 2)
            add_bd_rail_layer(
                g,
                rails,
                dict.fromkeys(rails, v[t]),
                "V",
                1,
                ppbs_loss_by_rail=dict.fromkeys(rails, v[-1]) if loss_control else None,
            )
        for node in g.nodes:
            if node.type == T.BD:
                node.params["clear_aperture_mm"] = 20.0
        add_detector_bank(g, range(1, depth + 2), with_fc_smf=False)
        meter.charge()
        loss = np.linalg.norm(residual(v))
        if compile_physical_layout(g).feasible and (best is None or loss < best[0]):
            best = loss, g
            meter.incumbent = g
    return best[1] if best else None


def _reciprocal_search(obs, meter):
    """Balance a reciprocal loop using two public calibration pairs."""
    from graphlib import TopologicalSorter
    from liangguang.physics.engine import QuantumOpticsEngine

    graph = OpticalGraph(
        graph_id="sagnac",
        family="reciprocal_loop",
        breadboard_stock=f"{obs.bench.width}x{obs.bench.height}",
    )
    add_source_chain(graph, rail=8, with_lens=True)

    def add(name, kind, x, y, **params):
        graph.nodes.append(OpticalNode(node_id=name, type=kind, stage_hint=x, rail=y, params=params))

    add("pickoff", T.BS, 5, 8, orientation="/")
    add("bright", T.APD, 5, 10)
    add("coupler", T.BS, 9, 8, orientation="/")
    for i, (x, y, orient) in enumerate([(15, 8, "/"), (15, 3, "\\"), (9, 3, "/")]):
        add(f"turn{i}", T.MIRROR, x, y, orientation=orient)
    for i, slot in enumerate(obs.target_metadata["slots"]):
        add(f"box{i}", T.HWP, 11 + 2 * i, 8, slot_id=slot)
    add("output_tap", T.BS, 9, 10, orientation="\\")
    add("dark", T.APD, 9, 12)
    graph.edges = trace_connections(
        graph.nodes,
        {n.node_id: (n.stage_hint, n.rail) for n in graph.nodes},
        direction_order=TopologicalSorter(),
    )
    layout = compile_physical_layout(graph)
    if not layout.feasible:
        return None
    bench, engine = layout.bench, QuantumOpticsEngine()
    scores = []
    for r in (0.35, 0.5, 0.65):
        bench.get_component("coupler").params["reflectivity"] = r
        contrast = []
        for offset, port in [(0, "bright"), (45, "dark")]:
            bench.get_component("box1").params["angle_deg"] = offset
            meter.charge()
            p = {
                a.detector_id: a.exact_prob for a in engine.simulate(bench, deterministic_counts=True).apds
            }
            contrast.append(p[port] / max(sum(p.values()), 1e-12))
        scores.append((min(contrast), r))
    next(n for n in graph.nodes if n.node_id == "coupler").params["reflectivity"] = max(scores)[1]
    return graph


def _cycle_search(obs, continuous, meter, rng):
    """Fit one reversible three-stage table to the two public Bell targets."""
    # Signal: three driven plates with a stationary compensator after stage 0.
    # Idler: three partially polarizing dumps. Redistribute a common attenuation
    # among stages while keeping each setting passive under time reversal.
    nominal = np.deg2rad(obs.target_metadata["input_calibration"]["nominal_angle_deg"])
    incoming = np.array([0, np.cos(nominal), -np.sin(nominal), 0])
    targets = [np.array([0, 1, -1, 0]) / np.sqrt(2), np.array([1, 0, 0, 1]) / np.sqrt(2)]

    def residual(v):
        filt = np.diag([1, np.sqrt(v[2])])
        errors = []
        for sequence, target in zip(([0, 0, v[0], v[1]], [v[1], 0, v[0], 0]), targets):
            state = np.kron(_rotation([T.HWP] * 4, sequence), filt) @ incoming
            state /= np.linalg.norm(state)
            errors.extend((np.outer(state, state.conj()) - np.outer(target, target)).real.ravel())
        return np.asarray(errors)

    v = _fit(
        residual,
        [*rng.uniform(-30, 30, 2), 0.8],
        ([-180, -180, 0.1], [180, 180, 1.0]),
        continuous,
        meter,
        rng,
    )
    graph = OpticalGraph(
        graph_id="paired-cycle",
        family="entangled_dual_arm",
        breadboard_stock=f"{obs.bench.width}x{obs.bench.height}",
    )
    add_source_chain(graph, rail=1, with_lens=True, source_params={"spdc_mode": "entangled"})

    def add(name, kind, x, y, **params):
        graph.nodes.append(OpticalNode(node_id=name, type=kind, stage_hint=x, rail=y, params=params))

    add("idler_filter", T.IF, 0, 2)
    add("fixed", T.HWP, 6, 1, angle_deg=0)
    for i, (x, angle, power) in enumerate(zip([5, 7, 8], [0, *v[:2]], [0.2, 0.5, 0.3])):
        add(f"plate{i}", T.HWP, x, 1, angle_deg=float(angle), cycle_track="signal", cycle_index=i)
        add(
            f"dump{i}",
            T.PBS,
            0,
            4 + i,
            t_h=1.0,
            t_v=float(v[2] ** power),
            beam_dump_reflected=True,
            cycle_track="idler",
            cycle_index=i,
        )
    add("signal", T.APD, 10, 1)
    add("idler", T.APD, 0, 8)
    graph.edges = trace_connections(graph.nodes, {n.node_id: (n.stage_hint, n.rail) for n in graph.nodes})
    return graph


def _channel_search(obs, continuous, meter, rng):
    contract = obs.target_metadata
    if contract.get("strict_single_use") and contract.get("slots"):
        return _reciprocal_search(obs, meter)
    if contract.get("cycle_drive") and contract["source_calibration"]["spdc_mode"] == "entangled":
        return _cycle_search(obs, continuous, meter, rng)
    return None


def _raw(obs, step, rng):
    """Grow at actual escaping rays, then mutate angle and splitter settings."""
    placed = obs.bench.components
    if not placed:
        return step("place_component", dict(type="PPKTP", id="source", x=0, y=obs.bench.height // 2))
    beams = sorted(obs.dangling_beams, key=lambda b: -b.intensity)
    occupied = {(c.x, c.y) for c in placed}
    if beams:
        beam = beams[int(rng.integers(min(3, len(beams))))]
        dx, dy = beam.direction.delta()
        x, y = beam.x, beam.y
        choices = []
        for _ in range(max(obs.bench.width, obs.bench.height) + 1):
            if (x, y) in occupied:
                break
            if 0 <= x < obs.bench.width and 0 <= y < obs.bench.height:
                choices.append((x, y))
            x, y = x - dx, y - dy
        if choices:
            x, y = choices[-min(len(choices), int(rng.integers(1, 4)))]
            n_apd = sum(c.type == T.APD for c in placed)
            candidates = ["HWP", "QWP", "PBS", "BS", "MIRROR"]
            if n_apd < obs.target_metadata.get("outputs", 4):
                candidates.extend(["APD"] * (2 if len(placed) > 4 else 0))
            t = "DM" if len(placed) == 1 else "IF" if len(placed) == 2 else rng.choice(candidates)
            params = {"angle_deg": float(rng.uniform(0, 90))} if t in ("HWP", "QWP") else {}
            return step("place_component", dict(type=t, id=f"grid_{obs.step:02}", x=x, y=y, params=params))
    mutable = [c for c in placed if c.type in (T.HWP, T.QWP, T.PBS, T.BS, T.MIRROR)]
    if mutable:
        c = mutable[int(rng.integers(len(mutable)))]
        key, value = (
            ("angle_deg", float(rng.uniform(0, 90)))
            if c.type in PLATES
            else ("orientation", rng.choice(["/", "\\"]))
        )
        return step("set_param", dict(component_id=c.id, param=key, value=value))
    return step("remove_component", dict(component_id=placed[-1].id))


def solve_frontier(task_id, solver_name="graph_bilevel_blind", seed=42, max_sim_calls=12000, max_steps=80):
    if solver_name not in SOLVERS or not 2 <= max_steps <= 80 or max_sim_calls < 2:
        raise ValueError("Invalid solver or budget")
    env = LiangGuangEnv()
    meter = Meter(max_sim_calls)
    original = env.engine.simulate

    def metered(*args, **kwargs):
        meter.charge(reserve=0)
        return original(*args, **kwargs)

    started = time.monotonic()
    env.engine.simulate = metered
    obs = env.reset(task_id=task_id, seed=seed, model_name=solver_name)
    if not env.task.spec.blind_mode or obs.tier.value != "L5":
        raise ValueError("Expected a blind L5 contract")

    def step(verb, params):
        return env.step(Action(action_type=verb, params=params))[0]

    rng = np.random.default_rng(seed)
    exhausted = False
    try:
        if solver_name == "raw_grid_blind":
            best_score, best_board = -np.inf, []
            while obs.step < min(obs.max_steps, max_steps) - 2 and meter.calls < meter.limit - 2:
                obs = _raw(obs, step, rng)
                p = np.array([a.exact_prob for a in sorted(obs.apds, key=lambda a: a.detector_id)])
                active = int(np.sum(p > 1e-5))
                score = active + p.sum() - 0.001 * len(obs.bench.components)
                if "stokes_axes" in obs.target_metadata and active == 4:
                    target = (1 + np.array(obs.target_metadata["stokes_axes"])[:, 0]) / 4
                    score -= np.linalg.norm(p / p.sum() - target)
                if score > best_score:
                    best_score, best_board = score, obs.bench.components
            # Restore the highest-scoring public training observation using raw
            # cell edits. The terminal verifier runs once on the retained design.
            if best_board and obs.bench.components != best_board:
                ops = [dict(op="remove", component_id=c.id) for c in obs.bench.components]
                ops += [
                    dict(op="place", id=c.id, type=c.type.value, x=c.x, y=c.y, params=c.params)
                    for c in best_board
                ]
                obs = step("batch_edit", {"operations": ops})
        else:
            continuous = solver_name == "graph_bilevel_blind"
            if "stokes_axes" in obs.target_metadata:
                graph = _tree(obs, rng, continuous, meter)
            elif "transfer_family" in obs.target_metadata:
                graph = _transfer(obs, rng, continuous, meter)
            elif "depths" in obs.target_metadata or "min_layers" in obs.target_metadata:
                graph = _walk_search(obs, continuous, meter, rng)
            else:
                graph = _channel_search(obs, continuous, meter, rng)
            if graph:
                obs = step("apply_optical_graph", {"graph": graph.model_dump()})
    except BudgetSpent:
        exhausted = True
        if meter.incumbent is not None and meter.calls < meter.limit:
            obs = step("apply_optical_graph", {"graph": meter.incumbent.model_dump()})
    # Freeze the last accepted bench. No search callback receives a test metric.
    audit_calls = 0

    def audit(*args, **kwargs):
        nonlocal audit_calls
        audit_calls += 1
        return original(*args, **kwargs)

    env.engine.simulate = audit
    obs = step("submit_solution", {})
    report = env.last_verification
    m = report.metrics
    physics = bool(m.get("physics_passed") and report.hard_constraints_passed)
    reason = "topology_mismatch"
    if exhausted:
        reason = "budget_exceeded"
    elif not m.get("opl_matched", 1):
        reason = "opl_mismatch"
    elif m.get("calibration_violation") or m.get("strict_single_use") == 0 or m.get("static_source_rejected"):
        reason = "shortcut_violation"
    elif physics or m.get("layout_feasible") == 0:
        reason = "layout_infeasible"
    elif "max_prob_err" in m or "max_fringe_error" in m:
        reason = "physics_mismatch"
    drawings = dual_blueprint(obs.bench) if report.passed else {}
    return dict(
        task_id=task_id,
        solver_name=solver_name,
        seed=seed,
        physics_passed=physics,
        **{k: drawings[k] for k in ("schematic_svg", "physical_mm_svg") if k in drawings},
        manufacturable=bool(physics and m["manufacturable"]),
        build_ready=bool(report.passed),
        sim_calls=meter.calls,
        audit_sim_calls=audit_calls,
        steps=obs.step,
        wall_time_s=time.monotonic() - started,
        failure=None if report.passed else reason,
        metrics=m,
        verification_hash=report.verification_hash,
        bench=obs.bench.model_dump(mode="json"),
    )


def _wilson(k, n):
    z = 1.95996398454
    p = k / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [max(0, center - half), min(1, center + half)]


def run_frontier_ablation(tasks=PRIMARY, seeds=(42, 101), max_sim_calls=12000, max_steps=80):
    if not tasks or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide tasks and distinct blind seeds")
    runs, rows = [], []
    for task, solver in product(tasks, SOLVERS):
        group = [solve_frontier(task, solver, seed, max_sim_calls, max_steps) for seed in seeds]
        runs.extend(group)
        n = len(group)
        count = sum(r["physics_passed"] for r in group)
        failures = Counter(r["failure"] for r in group)
        rows.append(
            dict(
                task_id=task,
                solver_name=solver,
                n=n,
                physics_pass_rate=count / n,
                physics_wilson95=_wilson(count, n),
                manufacturable_pass_rate=sum(r["manufacturable"] for r in group) / n,
                build_ready_rate=sum(r["build_ready"] for r in group) / n,
                mean_sim_calls=np.mean([r["sim_calls"] for r in group]),
                mean_steps=np.mean([r["steps"] for r in group]),
                mean_wall_time_s=np.mean([r["wall_time_s"] for r in group]),
                failure_taxonomy={key: failures[key] for key in FAILURES},
            )
        )
    from liangguang.verifier.frontier import holdout_id

    return dict(
        holdout_id=holdout_id(),
        seeds=list(seeds),
        max_sim_calls=max_sim_calls,
        max_steps=max_steps,
        rows=rows,
        runs=runs,
    )


def replay_passed_runs(report):
    """Re-verify serialized winning boards on the original terminal split."""
    from liangguang.core.types import BenchState
    from liangguang.tasks import build_task_instance
    from liangguang.verifier.frontier import holdout_id
    from liangguang.verifier.verifier import RLVRVerifier

    if report["holdout_id"] != holdout_id():
        raise ValueError("Replay requires the original holdout key")
    verifier = RLVRVerifier()
    count = 0
    for run in report["runs"]:
        if not run["build_ready"]:
            continue
        task = build_task_instance(run["task_id"], seed=run["seed"])
        result = verifier.verify(task, BenchState.model_validate(run["bench"]), steps_used=run["steps"])
        if not result.passed or result.verification_hash != run["verification_hash"]:
            raise ValueError(f"Replay mismatch for {run['task_id']} / {run['solver_name']} / {run['seed']}")
        count += 1
    return count


def save_report(report, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    report["verified_replays"] = replay_passed_runs(report)
    lines = [
        "# L5 等预算盲测",
        "",
        f"每次从空板开始，只提交一次。种子 {report['seeds']}，每次最多 {report['max_steps']} 步、{report['max_sim_calls']} 次前向评估。",
        f"隐藏划分指纹 `{report['holdout_id']}`。一次 Jones 模型求值或一次台面模拟各记一次，终局独立复核单列。",
        "复跑同一隐藏划分需保留本机 data/.private/frontier.key，或沿用评估时设置的 LIANGGUANG_HOLDOUT_KEY。",
        "离散搜索以 11.25° 和透射率 0.125 为初始间隔，三轮各细化四倍。三列通过率均以该行全部种子为分母。",
        "",
        f"通过样本回放与原验证哈希一致，共 {report['verified_replays']} 个。",
        "",
        "| Task | Solver | n | Physics (Wilson 95%) | Manufacturable | Build-ready | Calls | Steps | Seconds | Failures |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in report["rows"]:
        lo, hi = r["physics_wilson95"]
        lines.append(
            f"| {r['task_id']} | {r['solver_name']} | {r['n']} | {r['physics_pass_rate']:.0%} ({lo:.1%}–{hi:.1%}) | {r['manufacturable_pass_rate']:.0%} | {r['build_ready_rate']:.0%} | {r['mean_sim_calls']:.1f} | {r['mean_steps']:.1f} | {r['mean_wall_time_s']:.3f} | {r['failure_taxonomy']} |"
        )
    for extension, body in [
        ("md", "\n".join(lines) + "\n"),
        ("json", json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)),
    ]:
        with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False, encoding="utf-8") as f:
            f.write(body)
        os.replace(f.name, directory / f"l5_ablation_report.{extension}")
