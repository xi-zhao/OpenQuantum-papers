"""Terminal-only optical challenges. Every intervention operates on a private bench copy."""

from contextlib import contextmanager
from contextvars import ContextVar
import math
import hashlib
import hmac
import json
import os
import tempfile
from xml.etree import ElementTree as ET

import numpy as np
import qutip as qt

from liangguang.paths import data_dir
from liangguang.tasks.frontier import calibrated_params
from liangguang.core.types import ComponentSpec, ComponentType as T, Direction
from liangguang.physics.jones import hwp_matrix
from liangguang.physics.layout import dual_blueprint
from liangguang.physics.optical_path import coherence_length_um
from liangguang.tasks.frontier import DOMAIN, TETRA


_replay_key = ContextVar("liangguang_replay_key", default=None)


@contextmanager
def frozen_replay_probes(key: bytes):
    """Scope a published replay split to its caller; live episodes use their private key."""
    token = _replay_key.set(key)
    try:
        yield
    finally:
        _replay_key.reset(token)


def _holdout_key():
    replay = _replay_key.get()
    if replay is not None:
        return replay
    # Separate the published design seed from the private probe stream. A
    # deployment may supply a fixed key to reproduce a split on another host.
    supplied = os.environ.get("LIANGGUANG_HOLDOUT_KEY")
    if supplied:
        return supplied.encode()
    path = data_dir() / ".private/frontier.key"
    if not path.exists():
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            f.write(os.urandom(32))
        try:
            os.link(f.name, path)
        except FileExistsError:
            pass
        finally:
            os.unlink(f.name)
    return path.read_bytes()


def holdout_id():
    return hashlib.sha256(_holdout_key()).hexdigest()[:16]


def devices(bench, kind):
    return sorted((c for c in bench.components if c.type == kind), key=lambda c: c.id)


def _prob(engine, bench, **kwargs):
    sim = engine.simulate(bench, deterministic_counts=True, **kwargs)
    return np.array([a.exact_prob for a in sorted(sim.apds, key=lambda a: a.detector_id)])


def _sic(b, engine, rng, m):
    if len(devices(b, T.APD)) != 4:
        return False
    source = devices(b, T.PPKTP)[0]
    random = rng.normal(size=(2, 3))
    probes = np.vstack((np.eye(3), -np.eye(3), random / np.linalg.norm(random, axis=1)[:, None]))
    samples = []
    for vector in probes:
        source.hidden_params["hidden_bloch"] = vector.tolist()
        samples.append(_prob(engine, b))
    # One common loss calibration, independently determined from the sum of
    # unrounded port operators. No per-state or per-detector renormalization.
    paths = {}
    engine.simulate(b, deterministic_counts=True, path_trace=paths)
    effects = [
        engine._port_effect(paths["arrivals"][a.id]) if a.id in paths["arrivals"] else np.zeros((2, 2))
        for a in devices(b, T.APD)
    ]
    summed = sum(effects)
    eta = float(summed.trace().real / 2)
    if eta <= 0:
        return False
    measured = np.array(samples) / eta
    expected = (1 + probes @ np.array(TETRA).T) / 4
    axes = 2 * (measured[:3] - measured[3:6]).T
    m.update(
        max_prob_err=float(np.max(abs(measured - expected))),
        min_similarity=float(np.min(np.sum(np.sqrt(np.maximum(0, measured * expected)), axis=1))),
        geometry_error=float(np.max(abs(axes @ axes.T - np.array(TETRA) @ np.array(TETRA).T))),
        completeness_residual=float(np.linalg.norm(summed / eta - np.eye(2), 2)),
        throughput=float(0.65 * np.linalg.eigvalsh(summed)[0]),
    )
    return (
        m["max_prob_err"] < 0.02
        and m["min_similarity"] > 0.985
        and m["geometry_error"] < 0.08
        and m["completeness_residual"] < 1e-8
        and m["throughput"] >= 0.45
    )


def _yang(b, engine, rng, m, opl, test_point):
    ref = b.get_component(opl.get("reference_id", ""))
    if ref is None or len(devices(b, T.APD)) != 2:
        return False
    layers = [b.get_component(cid) for cid in opl["evolution_ids"]]
    keys = {
        T.HWP: "angle_deg",
        T.QWP: "angle_deg",
        T.PBS: "t_v",
        T.BS: "reflectivity",
        T.MIRROR: "phase_shift_deg",
    }
    if not any("control_grid" in c.params for c in layers):
        return False
    filt = devices(b, T.IF)
    lc = coherence_length_um(810, filt[0].params.get("fwhm_nm", 3) if filt else 30)
    m["reference_stage_mm"] = opl["stage_offset_mm"]
    m["group_delta_opl_um"] = opl["delta_opl_um"]
    m["opl_matched"] = float(m["group_delta_opl_um"] < lc)
    if not m["opl_matched"]:
        return False
    u, v = test_point
    beta, phi = [lo + (hi - lo) * s for (lo, hi), s in zip(DOMAIN, (u, v))]
    target = (-beta * (math.cos(phi) * qt.sigmax() + 1j * math.sin(phi) * qt.sigmaz())).expm()
    singular = np.linalg.norm(target.full(), 2)
    for c in layers:
        if "control_grid" in c.params:
            try:
                grid = np.asarray(c.params["control_grid"])
                if grid.dtype.kind not in "fiu":
                    return False
            except (TypeError, ValueError):
                m["invalid_control_grid"] = 1.0
                return False
            if grid.ndim != 2 or min(grid.shape) < 2 or max(grid.shape) > 16 or not np.isfinite(grid).all():
                return False
            key = keys.get(c.type)
            if key is None or (key in ("t_v", "reflectivity") and (grid.min() < 0 or grid.max() > 1)):
                return False
            a, d = np.array([u, v]) * (np.array(grid.shape) - 1)
            i, j = min(int(a), grid.shape[0]-2), min(int(d), grid.shape[1]-2)
            a, d = a - i, d - j
            value = float(np.array([1 - a, a]) @ grid[i : i + 2, j : j + 2] @ [1 - d, d])
            c.params[key] = value
    return _fringe_test(b, engine, rng, m, opl, target.full(), singular)


def _identity_calibration(b, opl):
    calibration = b.model_copy(deep=True)
    for cid in opl["evolution_ids"] + opl["reference_ids"]:
        c = calibration.get_component(cid)
        reflect = cid in opl["reflected_ids"]
        if c.type == T.PBS:
            c.params.update(t_h=float(not reflect), t_v=float(not reflect))
        elif c.type in (T.HWP, T.QWP):
            c.params.update(retardance_err_deg=-180 if c.type == T.HWP else -90, tilt_deg=0)
        elif c.type == T.MIRROR:
            c.params["phase_shift_deg"] = 0.0
        elif c.type == T.BS:
            c.params["reflectivity"] = float(reflect)
    return calibration


def _fringe_test(b, engine, rng, m, opl, target, singular=1.0, probes=()):
    ref = b.get_component(opl["reference_id"])
    if len(opl["output_ids"]) != 2:
        return False
    # One identity-transfer exposure calibrates the fixed insertion and coupler losses.
    source = devices(b, T.PPKTP)[0]
    old_phase = ref.params.get("phase_shift_deg", 0)
    stage = ref.params.get("stage_offset_mm", 0)
    calibration = _identity_calibration(b, opl)
    baseline = _prob(engine, calibration)
    contrast = baseline[0] - baseline[1]
    m["identity_contrast"] = float(abs(contrast))
    if abs(contrast) < 0.3:
        return False
    phase0 = rng.uniform(0, 360)
    phases = [0.0, 90.0, phase0, phase0 + 90, phase0 + 180, phase0 + 270]
    errors, traced = [], []
    states = [("H", [1, 0]), ("V", [0, 1]), ("D", [1, 1]), ("R", [1, 1j])]
    for pol, ket in [*states, *probes]:
        if pol is None:
            from liangguang.physics.jones import jones_to_stokes

            stokes = jones_to_stokes(ket)
            source.hidden_params["hidden_bloch"] = [stokes.s1, stokes.s2, stokes.s3]
        else:
            source.params["initial_pol"] = pol
        ket = np.asarray(ket) / np.linalg.norm(ket)
        amplitude = np.vdot(ket, target @ ket)
        for i, phase in enumerate(phases):
            ref.params["phase_shift_deg"] = old_phase + phase
            p, q = _prob(engine, b)
            reconstructed = (p - q) * singular / contrast
            errors.append(abs(reconstructed - (amplitude * np.exp(-1j * math.radians(phase))).real))
            if i == 0 and pol in ("H", "V"):
                traced.append(reconstructed)
    m.update(abs_err=float(abs(sum(traced) - target.trace().real)), max_fringe_error=float(max(errors)))
    for control in ("blocked", "shifted"):
        ref.params["transmission"] = 0 if control == "blocked" else 1
        ref.params["stage_offset_mm"] = stage + (control == "shifted")
        readings = []
        for phase in phases:
            ref.params["phase_shift_deg"] = old_phase + phase
            readings.append(_prob(engine, b)[0])
        span = float(np.ptp(readings))
        m[control + "_fringe"] = (
            span if control == "blocked" else span / max(1e-12, max(readings) + min(readings))
        )
    return (
        m["abs_err"] < 0.05
        and m["max_fringe_error"] < 0.05
        and max(m["blocked_fringe"], m["shifted_fringe"]) < 0.02
    )


def _walk(b, engine, task, m):
    spec = task.spec
    src = devices(b, T.PPKTP)[0]
    columns = sorted({c.x for c in devices(b, T.BD)})
    if spec.task_id.endswith("nhse_walk"):
        cubes = [c for c in devices(b, T.PBS) if c.params.get("beam_dump_reflected")]
        detectors = devices(b, T.APD)
        if len(columns) < 4 or not cubes or len(detectors) < 3:
            return False
        center = src.y + len(columns) / 2
        pos = np.array([c.y - center for c in detectors])
        stats = []
        for pol in ("D", "R"):
            src.params["initial_pol"] = pol
            control = b.model_copy(deep=True)
            for c in devices(control, T.PBS):
                if c.params.get("beam_dump_reflected") or "t_h" in c.params or "t_v" in c.params:
                    c.params.update(t_h=1.0, t_v=1.0)
            paths = {}
            sim = engine.simulate(b, deterministic_counts=True, path_trace=paths)
            lattice = {(c.x, c.y): c for c in b.components if c.type in (T.BD, T.PBS)}
            active_loss_columns = set()
            for packets in paths.get("arrivals", {}).values():
                for packet in packets:
                    route = [lattice[x, y] for x, y, _, _ in packet.segments if (x, y) in lattice]
                    if {c.x for c in route if c.type == T.BD} != set(columns):
                        return False
                    active_loss_columns.update(
                        c.x for c in route if c.type == T.PBS and c in cubes and c.x < columns[-1]
                    )
            if len(active_loss_columns) < 2:
                return False
            loss = sim.port_accounting["rejected_dump_prob"]
            p, q = _prob(engine, b), _prob(engine, control)
            if min(p.sum(), q.sum()) < 0.05:
                return False
            p, q = p / p.sum(), q / q.sum()
            stats.append((pos @ p, abs(pos @ q), p[pos == pos.min()].sum() - q[pos == pos.min()].sum(), loss))
        m.update(
            centroid=max(s[0] for s in stats),
            control_drift=max(s[1] for s in stats),
            boundary_excess=min(s[2] for s in stats),
            rejected_dump_prob=min(s[3] for s in stats),
        )
        return (
            m["centroid"] < -0.5
            and m["control_drift"] < 0.25
            and m["boundary_excess"] > 0.08
            and m["rejected_dump_prob"] > 0.05
        )
    angles = task.ground_truth["coin_angles_deg"].get(len(columns))
    if angles is None:
        return False
    errors, fidelity, revival = [], [], []
    for pol, ket in [("H", [1, 0]), ("R", np.array([1, 1j]) / np.sqrt(2))]:
        wave = np.array([ket], complex)
        for depth, (col, angle) in enumerate(zip(columns, angles), 1):
            rotated = wave @ hwp_matrix(angle).T
            wave = np.zeros((depth + 1, 2), complex)
            wave[:-1, 0], wave[1:, 1] = rotated[:, 0], rotated[:, 1]
            prefix = b.model_copy(deep=True)
            prefix.get_component(src.id).params["initial_pol"] = pol
            if depth < len(columns):
                if col + 1 >= b.width:
                    return False
                prefix.components = [c for c in prefix.components if c.x <= col]
                prefix.components.extend(
                    ComponentSpec(id=f"probe_{r}", type=T.APD, x=col + 1, y=r) for r in range(b.height)
                )
            sim = engine.simulate(prefix, deterministic_counts=True)
            p = np.array([sum(a.exact_prob for a in sim.apds if a.y == src.y + r) for r in range(depth + 1)])
            if p.sum() < 0.1:
                return False
            collected = sum(a.exact_prob for a in sim.apds)
            p /= collected
            errors.append(1 - p.sum())
            errors.append(float(np.max(abs(p - (abs(wave) ** 2).sum(axis=1)))))
            if depth == len(columns):
                revival.append(p[depth // 2])
                center = next((a for a in sim.apds if a.y == src.y + depth // 2), None)
                if not center:
                    return False
                coin = wave[depth // 2]
                stokes = center.stokes
                from liangguang.physics.jones import bloch_to_rho

                fidelity.append(
                    float(np.vdot(coin, bloch_to_rho(stokes.s1, stokes.s2, stokes.s3) @ coin).real)
                )
    m.update(intermediate_distribution_error=max(errors), revival=min(revival), coin_fidelity=min(fidelity))
    return max(errors) < 0.04 and min(revival) > 0.90 and min(fidelity) > 0.95


def _switch(b, engine, rng, m):
    annotations = b.graph_metadata.get("node_annotations", {})
    slots = [
        [c for c in b.components if annotations.get(c.id, {}).get("slot_id", c.params.get("slot_id")) == slot]
        for slot in ("slot_A", "slot_B")
    ]
    m["strict_single_use"] = float(all(len(s) == 1 and s[0].type == T.HWP for s in slots))
    if not m["strict_single_use"] or len(devices(b, T.APD)) != 2:
        return False
    a, bb = (s[0] for s in slots)
    # Independently trace both orders to the measured exits.
    paths = {}
    engine.simulate(b, path_trace=paths, deterministic_counts=True)
    orders = set()
    for packets in paths.get("arrivals", {}).values():
        for packet in packets:
            orders.add(tuple(c.id for x, y, _, _ in packet.segments for c in (a, bb) if (x, y) == (c.x, c.y)))
    if orders != {(a.id, bb.id), (bb.id, a.id)}:
        return False
    # Choose a direction-selective shutter at a real incidence of slot A.
    directions = {
        Direction.E if x2 > x else Direction.W if x2 < x else Direction.S if y2 > y else Direction.N
        for packets in paths["arrivals"].values()
        for packet in packets
        for x, y, x2, y2 in packet.segments
        if (x, y) == (a.x, a.y)
    }
    if len(directions) != 2:
        return False
    worst = 0.0
    for _ in range(2):
        angle = rng.uniform(0, 90)
        a.params["angle_deg"] = angle
        for offset, port in [(0, 0), (45, 1)]:
            bb.params["angle_deg"] = angle + offset
            p = _prob(engine, b)
            if p.sum() < 0.1 or p[port] < 0.95 * p.sum():
                return False
            for direction in directions:
                dco = _prob(engine, b, blocked_incidence=(a.id, direction))
                if not 0.1 * p.sum() < dco.sum() < 0.9 * p.sum():
                    return False
                worst = max(worst, abs(dco[0] - dco[1]) / dco.sum())
    m["blocked_arm_imbalance"] = float(worst)
    return worst < 0.05


def _cycle_reverse(b):
    """Reverse one frozen table of drive settings on identical spatial stages."""
    tracks = {}
    for c in b.components:
        if "cycle_index" not in c.params:
            continue
        key = {T.HWP: "angle_deg", T.QWP: "angle_deg", T.PBS: "t_v"}.get(c.type)
        if key is None or (c.type == T.PBS and not c.params.get("beam_dump_reflected")):
            return False
        name = c.params.get("cycle_track", "")
        if not isinstance(name, str):
            return False
        track = tracks.setdefault((name, c.type), [])
        index = c.params["cycle_index"]
        if type(index) is not int or key not in c.params:
            return False
        track.append((index, c, key))
    if len(tracks) < 2:
        return False
    sizes = {len(track) for track in tracks.values()}
    if len(sizes) != 1 or min(sizes) < 3:
        return False
    traces = []
    for track in tracks.values():
        if sorted(i for i, _, _ in track) != list(range(len(track))):
            return False
        ordered = sorted(track, key=lambda item: item[0])
        values = np.array([float(c.params[key]) for _, c, key in ordered])
        for (_, c, key), v in zip(ordered, values[::-1]):
            c.params[key] = float(v)
        traces.append(values)
    return np.linalg.matrix_rank(np.array(traces) - np.mean(traces, axis=1, keepdims=True)) >= 2


def _coincidence_tomography(b, engine):
    """Calibrated analyzer projections at the terminal collection ports.

    Retain coherence within each exit mode, then sum joint counts across
    distinct physical APDs. Traces are probabilities per emitted pair.
    """
    paths = {}
    sim = engine.simulate(b, deterministic_counts=True, path_trace=paths)
    src = devices(b, T.PPKTP)[0]
    rho = engine._build_two_photon_input_rho(src, 1.0, 0.0)
    packets = paths.get("arrivals", {})
    arms = [
        [p.coherence for bundle in packets.values() for p in bundle if p.arm == arm]
        for arm in ("signal", "idler")
    ]
    vis = math.prod(np.mean(v) if v else 1 for v in arms)
    rho = vis * rho + (1 - vis) * np.eye(4) / 4
    paulis = [qt.qeye(2).full(), qt.sigmax().full(), qt.sigmay().full(), qt.sigmaz().full()]
    effects = {}
    for det, bundle in packets.items():
        for arm in ("signal", "idler"):
            beam = [p for p in bundle if p.arm == arm]
            if beam:
                mats = np.array([p.transfer for p in beam])
                gamma = engine._overlap(beam)
                # Difference of the two complementary analyzer counts gives a
                # Pauli moment. Identity gives their unconditioned sum.
                effects[det, arm] = [
                    np.einsum("ij,jab,ac,icd->bd", gamma, mats.conj(), axis, mats) for axis in paulis
                ]
    result = np.zeros((4, 4), complex)
    for i, a in enumerate(paulis):
        for j, d in enumerate(paulis):
            value = sum(
                np.trace(np.kron(left[i], right[j]) @ rho).real
                for (da, arm), left in effects.items()
                if arm == "signal"
                for (db, other), right in effects.items()
                if other == "idler" and da != db
            )
            result += value * np.kron(a, d) / 4
    trace = float(result.trace().real)
    measured = sum(c.exact_prob for c in sim.coincidences)
    if abs(trace - measured) > 1e-6:
        raise ValueError("Coincidence trace disagrees with analyzer sum")
    return result / max(trace, 1e-12), 0.65**2 * trace


def _chiral(b, engine, rng, m):
    if any({"reservoir_id", "drive_angle_rad"} & c.params.keys() for c in b.components):
        from liangguang.physics.open_system_bench import audit_chiral_bench

        try:
            m.update(audit_chiral_bench(b))
        except ValueError:
            m["dynamic_protocol_compiled"] = 0.0
            return False
        return (
            m["min_bell_fidelity"] > 0.92
            and m["direction_trace_distance"] > 0.85
            and m["cptp"]
            and m["unconditional_pair_success"] > 0.05
            and m["max_steady_trace_distance"] < 0.05
        )
    reverse = b.model_copy(deep=True)
    dynamic = _cycle_reverse(reverse)
    contrast, success, fidelity = [], [], []
    psi = np.array([0, 1, -1, 0]) / np.sqrt(2)
    phi = np.array([1, 0, 0, 1]) / np.sqrt(2)
    for angle in (30.0, rng.uniform(48, 54)):
        settings = dict(nonmax_angle_deg=angle, werner_visibility=rng.uniform(0.95, 0.99))
        states = []
        for direction, target in [(b, psi), (reverse, phi)]:
            devices(direction, T.PPKTP)[0].hidden_params.update(settings)
            rho, prob = _coincidence_tomography(direction, engine)
            states.append(rho)
            success.append(prob)
            fidelity.append(float(np.vdot(target, rho @ target).real))
        contrast.append(float(np.linalg.norm(states[0] - states[1], ord="nuc") / 2))
    m.update(
        dynamic_protocol_compiled=0.0,
        optical_cycle_compiled=float(dynamic),
        static_source_rejected=float(not dynamic),
        direction_trace_distance=min(contrast),
        unconditional_pair_success=min(success),
        unconditional_trace=min(success) / (0.65**2),
        min_bell_fidelity=min(fidelity),
    )
    return dynamic and min(contrast) > 0.75 and min(success) > 0.05 and min(fidelity) > 0.90


def evaluate_frontier(task, bench, engine):
    b = bench.model_copy(deep=True)
    m = dict(physics_passed=0.0, manufacturable=0.0, build_ready=0.0, opl_matched=1.0)
    src = devices(b, T.PPKTP)
    if len(src) != 1 or not devices(b, T.APD):
        return m
    chiral = task.spec.task_id.endswith("chiral_dissipation")
    for c in src + devices(b, T.APD):
        try:
            c.params = calibrated_params(c, chiral, task.spec.task_id)
        except ValueError:
            m["calibration_violation"] = 1.0
            return m
        c.hidden_params.clear()
    drawings = dual_blueprint(b)
    layout = drawings["physical_layout_summary"]
    m["layout_feasible"] = float(layout["feasible"])
    m["hard_collisions"] = float(sum(c["code"] == "MOUNT_OVERLAP" for c in layout["conflicts"]))
    probe_stream = f"{task.spec.task_id}/{task.seed}"
    if task.ground_truth["verifier_type"] == "custom":
        probe_stream += json.dumps(task.spec.target_metadata["custom_spec"], sort_keys=True)
    digest = hmac.digest(_holdout_key(), probe_stream.encode(), "sha256")
    rng = np.random.default_rng(int.from_bytes(digest, "big"))
    if task.ground_truth["verifier_type"] == "custom":
        from .custom import evaluate_custom

        passed = evaluate_custom(task, b, engine, rng, m, layout)
    elif task.spec.task_id.endswith("sic_povm"):
        passed = _sic(b, engine, rng, m)
    elif task.spec.task_id.endswith("lee_mzi"):
        cases = []
        passed = True
        for lo, hi in ((0.05, 0.35), (0.65, 0.95)):
            result = {"opl_matched": 1.0}
            ok = _yang(
                b.model_copy(deep=True),
                engine,
                rng,
                result,
                layout["opl_summary"],
                rng.uniform(lo, hi, size=2),
            )
            cases.append(result)
            passed = passed and ok
        for key in set().union(*cases):
            values = [case[key] for case in cases if key in case]
            m[key] = min(values) if key in ("opl_matched","identity_contrast") else max(values)
    elif task.spec.task_id.endswith(("revival_qw", "nhse_walk")):
        passed = _walk(b, engine, task, m)
    elif task.spec.task_id.endswith("quantum_switch"):
        passed = _switch(b, engine, rng, m)
    else:
        passed = _chiral(b, engine, rng, m)
    m["physics_passed"] = float(passed)
    m["manufacturable"] = float(
        passed
        and layout["feasible"]
        and m["opl_matched"]
        and not any(c["severity"] == "error" for c in layout["conflicts"])
    )
    if not drawings["export_ok"]:
        m.update(dual_svg_valid=0.0, build_ready=0.0)
        return m
    roots = [ET.fromstring(drawings[key]) for key in ("schematic_svg", "physical_mm_svg")]
    valid = all(r.tag.endswith("}svg") and len(r) > 0 for r in roots) and roots[1].get("width", "").endswith(
        "mm"
    )
    m["dual_svg_valid"] = float(valid)
    m["build_ready"] = float(m["manufacturable"] and valid)
    return m
