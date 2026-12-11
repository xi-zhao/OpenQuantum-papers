"""Sparse discrete optical instrument on path, spin, LG, time and frequency modes.

Each occupied output mode carries two rows (H,V) of the arm transfer operator.
Unobserved exits have their own rows, including rejected hologram complements
and the *shared* exterior frequency bins of each modulator.
"""

from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from math import sqrt
from typing import NamedTuple

import numpy as np
from scipy.special import ndtr

from liangguang.core.catalog import COMPONENT_CATALOG, MULTIDOF_EQUIPMENT_TYPES, SOURCE_MODE_DEFAULTS
from liangguang.core.spatial import SpatialIndex
from liangguang.core.types import (
    APDReadout,
    BeamSegment,
    CoincidenceEntry,
    ComponentType as T,
    Direction,
    SimulationResult,
)
from liangguang.physics._discrete_devices import EYE, Mode, integer, scatter
from liangguang.physics._discrete_source import prepare_input
from liangguang.physics.bench_network import number
from liangguang.physics.photon_number import (
    collected_tmsv, detector_statistics, pnrd_povm, source_statistics, tmsv_coincidence,
)
from liangguang.physics.engine import _dead_time_rate, calibrated_apd_qe
from liangguang.physics.jones import (
    concurrence_two_qubit,
    horodecki_chsh_max,
    rho_to_stokes,
    bell_state_vector,
)
from liangguang.physics.optical_path import material_paths_mm, mirror_delay_mm


def requires_multidof(bench):
    for c in bench.components:
        p = c.params
        if (
            c.z
            or c.type in MULTIDOF_EQUIPMENT_TYPES
            or c.type == T.BD
            and p.get("walkoff_axis") == "V"
            or c.type == T.MIRROR
            and p.get("z_shift")
            or c.type == T.APD
            and (p.get("time_gate_bin") is not None or p.get("detector_mode") == "pnrd")
            or c.type == T.PPKTP
            and ("input_terms" in p or "input_ensemble" in p or p.get("source_kind") in ("wcs","tmsv","fock"))
            or c.type == T.PPKTP
            and any(p[k] != v for k, v in SOURCE_MODE_DEFAULTS.items() if k in p)
        ):
            return True
    return False


class Ray(NamedTuple):
    x: int
    y: int
    z: int
    d: Direction
    m: Mode
    turn: int = 0
    environment: tuple = ()


def _add(store, key, a):
    if key in store:
        store[key] += a
    else:
        store[key] = a.copy()


def _compact_loops(bench, grid):
    active = [c for c in bench.components if c.params.get("loop_steps") and c.type in (T.DELAY_LINE, T.EOM)]

    @lru_cache(maxsize=None)
    def exits(direction, height):
        routes = {}
        for c in active:
            if grid.get(c.x, c.y, height) is not c:
                continue
            steps = integer(c.params["loop_steps"], 0)
            partner = T.EOM if c.type == T.DELAY_LINE else T.DELAY_LINE
            dx, dy = direction.delta()
            start = end = c
            # Prefer the conventional coin followed by a selective delay.
            sign = -1 if c.type == T.DELAY_LINE else 1
            for sense in (sign, -sign):
                x, y = c.x + sense * dx, c.y + sense * dy
                while 0 <= x < bench.width and 0 <= y < bench.height:
                    candidate = grid.get(x, y, height)
                    if candidate is not None:
                        if candidate.type == partner and (
                            partner != T.EOM or candidate.params.get("mode") == "time_pol"
                        ):
                            start, end = (candidate, c) if sense == -1 else (c, candidate)
                        break
                    x, y = x + sense * dx, y + sense * dy
                if start is not end:
                    break
            if end.id in routes and routes[end.id] != (start.x, start.y, steps):
                raise ValueError("Conflicting compact loop lengths")
            routes[end.id] = start.x, start.y, steps
        return routes

    return exits


def _merge_interval(store, key, lo, hi):
    prior = store.get(key)
    store[key] = (lo, hi) if prior is None else (min(prior[0], lo), max(prior[1], hi))


def _propagate(engine, bench, src, grid, params, arm, modes, rho, blocked, arrival_delays=None):
    ports, beams = {}, defaultdict(float)
    loops = _compact_loops(bench, grid)
    frontier = {}
    direction = Direction(params[src.id]["emit_dir" if arm == "signal" else "idler_dir"])
    dx, dy = direction.delta()
    for i, m in enumerate(modes):
        transfer = np.zeros((2, 2 * len(modes)), complex)
        transfer[:, 2 * i : 2 * i + 2] = EYE
        frontier[Ray(src.x + dx, src.y + dy, src.z, direction, m)] = transfer
    air_ps = bench.grid_pitch_mm * 1.00027 / 0.299792458
    delays = dict.fromkeys(frontier, (air_ps, air_ps))
    limit = engine.max_hops + sum(
        integer(c.params.get("loop_steps", 0), 0) * max(bench.width, bench.height) for c in bench.components
    )
    for hop in range(limit + 1):
        if not frontier:
            break
        following = {}
        next_delays = {}
        for ray, transfer in frontier.items():
            x, y, z, d, m, turn, environment = ray
            comp = grid.get(x, y, z)
            name = comp.id if comp else ""
            terminal = None
            if not (0 <= x < bench.width and 0 <= y < bench.height):
                terminal = "escaped_edge"
            elif comp and blocked == (name, d):
                terminal = "rejected_dump"
            elif comp and comp.type == T.APD:
                terminal = "detected"
            elif hop == limit:
                terminal = "truncated"
            if terminal:
                if (
                    arrival_delays is not None
                    and terminal == "detected"
                    and np.trace(transfer @ rho @ transfer.conj().T).real > 1e-15
                ):
                    _merge_interval(arrival_delays, (arm, name, m.t), *delays[ray])
                _add(ports, (terminal, name, ray._replace(turn=0)), transfer)
                continue
            if comp is None or comp.type == T.PPKTP:
                branches = [("out", *d.delta(), z, d, m, EYE)]
            else:
                branches = scatter(engine, bench, comp, params[name], d, z, m)
            for port, dx, dy, height, out_d, mode, j in branches:
                a = j @ transfer
                if not np.any(a):
                    continue
                nxt = Ray(x + dx, y + dy, height, out_d, mode, turn, environment)
                if port == "radial_underflow":
                    nxt = nxt._replace(environment=environment + ((name, m.p, turn),))
                    port = "out"
                if port != "out":
                    # An element's reservoir modes are indexed by its incident rail
                    # and direction, plus the emitted internal-mode label.
                    _add(ports, (port, name, ray._replace(m=mode)), a)
                    continue
                loop = loops(d, z).get(name)
                if loop:
                    nx, ny, steps = loop
                    nxt = (
                        nxt._replace(x=nx, y=ny, turn=turn + 1) if turn + 1 < steps else nxt._replace(turn=0)
                    )
                if arrival_delays is not None:
                    group_ps = air_ps
                    if comp:
                        displaced = comp.type == T.BD and (height != z or (dx, dy) != d.delta())
                        group_ps += material_paths_mm(comp, displaced)[1] / 0.299792458
                        if comp.type == T.MIRROR:
                            group_ps += mirror_delay_mm(comp) / 0.299792458
                        if comp.type == T.DELAY_LINE and (
                            m.t != mode.t or params[name]["pol_selective"] == "all"
                        ):
                            group_ps += params[name]["delay_ps"]
                    lo, hi = delays[ray]
                    _merge_interval(next_delays, nxt, lo + group_ps, hi + group_ps)
                _add(following, nxt, a)
                beams[x, y, z, nxt.x, nxt.y, nxt.z] += float(np.trace(a @ rho @ a.conj().T).real)
        frontier = following
        delays = next_delays
    gram = sum(a.conj().T @ a for a in ports.values())
    residual = float(np.linalg.norm(gram - np.eye(2 * len(modes)), ord=2))
    return ports, residual, beams


def _active(bench, modes):
    tags = {"pol", "path_2d"}
    for c in bench.components:
        p = c.params
        if c.z or p.get("z_shift") or p.get("walkoff_axis") == "V":
            tags.add("path_3d")
        if c.type in MULTIDOF_EQUIPMENT_TYPES:
            tags.update(
                COMPONENT_CATALOG[c.type].dof_tags
                if c.type != T.EOM
                else ["freq" if p.get("mode") == "rf_freq" else "time"]
            )
        if p.get("time_gate_bin") is not None:
            tags.add("time")
    for m in modes:
        tags.update(k for k, v in zip(("oam", "radial", "time", "freq"), m) if v)
    return [
        k for k in ("pol", "path_2d", "path_3d", "oam", "radial", "time", "freq", "gaussian") if k in tags
    ]


def _qfp_readout(engine, bench, src, grid, params):
    """Transfer on bins 0 and 1 for an incident H photon.

    A WDM may relabel a bin with a unique output port. Only publish a single
    gate matrix when that identification leaves one resolved spatial mode per bin.
    """
    reference = Mode(
        integer(params[src.id]["initial_l"]),
        integer(params[src.id]["initial_p"]),
        integer(params[src.id]["initial_time_bin"]),
        0,
    )
    modes = [reference, reference._replace(f=1)]
    ports, residual, _ = _propagate(engine, bench, src, grid, params, "signal", modes, np.eye(4) / 4, None)
    channels = defaultdict(list)
    for (port, name, ray), a in ports.items():
        if port != "detected" or ray.m not in modes or params[name]["time_gate_bin"] not in (None, ray.m.t):
            continue
        if np.linalg.norm(a[:, ::2]) > 1e-13:
            channels[ray.m.f].append(a[:, ::2])
    if any(len(channels[f]) != 1 for f in (0, 1)):
        return None
    # Orthogonal output polarizations are distinct Kraus operators.
    blocks = np.stack([channels[f][0] for f in (0, 1)], axis=1)
    success = np.linalg.norm(blocks) ** 2 / 2
    hadamard = np.array([[1, 1], [1, -1]]) / sqrt(2)
    fidelity = sum(abs(np.vdot(hadamard, b)) ** 2 for b in blocks) / (4 * success)
    return dict(
        success_probability=float(success),
        gate_fidelity=float(fidelity),
        probe_completeness_residual=residual,
        input_bins=[0, 1],
    )


def _tagger_histogram(delta_probs, width_ps, jitter_a_ps, jitter_b_ps):
    """Bin a Gaussian timing response around each discrete coincidence peak.

    Detector jitter is specified as FWHM. Independent detector errors add in
    variance in the time difference. The returned masses are per emitted pair.
    """
    if not np.isfinite(width_ps) or width_ps <= 0 or min(jitter_a_ps, jitter_b_ps) < 0:
        raise ValueError("A time tagger requires positive bin width and nonnegative jitter")
    sigma = np.hypot(jitter_a_ps, jitter_b_ps) / (np.sqrt(8 * np.log(2)) * width_ps)
    if sigma == 0:
        return dict(delta_probs)
    offsets = np.arange(-int(np.ceil(9 * sigma)), int(np.ceil(9 * sigma)) + 1)
    kernel = ndtr((offsets + 0.5) / sigma) - ndtr((offsets - 0.5) / sigma)
    histogram = defaultdict(float)
    for t, mass in delta_probs.items():
        for offset, weight in zip(offsets, kernel):
            if weight:
                histogram[t + int(offset)] += mass * float(weight)
    return dict(histogram)


def simulate_multidof_bench(
    bench,
    seed=42,
    integration_time_s=None,
    deterministic_counts=False,
    *,
    engine=None,
    blocked_incidence=None,
    path_trace=None,
):
    from liangguang.physics.engine import QuantumOpticsEngine

    engine = engine or QuantumOpticsEngine()
    sources = [c for c in bench.components if c.type == T.PPKTP]
    result = SimulationResult(active_dofs=_active(bench, []))
    if any(c.type in (T.SQUEEZER, T.HOMODYNE) for c in bench.components):
        from .cv_gaussian import compile_and_simulate_cv_bench

        return compile_and_simulate_cv_bench(bench, seed)
    if not sources:
        result.warnings.append("No PPKTP source on the bench.")
        return result
    if len(sources) != 1:
        raise ValueError("Discrete simulation requires one PPKTP source")
    src = sources[0]
    grid = SpatialIndex((c.x, c.y, c) for c in bench.components)
    params = {c.id: COMPONENT_CATALOG[c.type].default_params | c.params for c in bench.components}
    if len(params) != len(bench.components):
        raise ValueError("Duplicate component ID")
    p = params[src.id]
    kind = p.get("source_kind")
    stats = source_statistics(p) if kind in ("wcs", "tmsv", "fock") else None
    if kind == "tmsv":
        p.update(spdc_mode="entangled", entangled_state="separable")
        src = src.model_copy(update={"params": p})
    elif stats:
        p["spdc_mode"] = "heralded"
    paired = p["spdc_mode"] == "entangled"
    result.spdc_mode = p["spdc_mode"]
    basis, ensemble, source_metrics = prepare_input(engine, src, p, paired)
    if kind == "tmsv" and (len(ensemble) != 1 or np.linalg.matrix_rank(ensemble[0][1]) != 1):
        raise ValueError("A single TMSV requires one signal and one idler mode")
    result.multidof.update(source_metrics)
    result.active_dofs = _active(bench, basis[0] + (basis[1] if paired else []))
    rate = p["pair_rate_hz"] * p["pump_power_mw"] / 10
    if stats or any(c.params.get("detector_mode") == "pnrd" for c in bench.components):
        result.active_dofs.append("photon_number")
    if stats:
        rate = number(p.get("pulse_rate_hz", rate), 0)
        result.multidof["photon_number"] = stats
    int_time = max(1e-4, bench.integration_time_s if integration_time_s is None else integration_time_s)
    rng = np.random.default_rng(seed)

    def counts(n):
        return int(round(max(0, n))) if deterministic_counts else int(rng.poisson(max(0, n)))

    dets = {c.id: c for c in bench.components if c.type == T.APD}
    grouped = defaultdict(list)
    polarizations = defaultdict(lambda: np.zeros((2, 2), complex))
    hist = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    arm_names = defaultdict(set)
    collected = defaultdict(lambda: defaultdict(lambda: np.zeros((2, 2), complex)))
    if kind == "tmsv":
        left, _, right = np.linalg.svd(ensemble[0][1], full_matrices=False)
        source_vectors = (left[:,0],right[0])
    gated = defaultdict(float)
    detected_signal = 0.0
    residuals = {}
    arm_accounting = {}
    signal_pol = np.zeros((2, 2), complex)
    planes = defaultdict(float)
    arrival_delays = {}
    for idx, arm in enumerate(("signal", "idler") if paired else ("signal",)):
        rho = sum(w * (a @ a.conj().T if idx == 0 else a.T @ a.conj()) for w, a in ensemble)
        ports, residual, beams = _propagate(
            engine, bench, src, grid, params, arm, basis[idx], rho, blocked_incidence, arrival_delays
        )
        residuals[arm] = residual
        arm_accounting[arm] = defaultdict(float)
        for (x, y, z, nx, ny, nz), intensity in beams.items():
            if intensity > 1e-15:
                result.beams.append(
                    BeamSegment(x1=x, y1=y, z1=z, x2=nx, y2=ny, z2=nz, arm=arm, intensity=intensity)
                )
        for (port, name, ray), a in ports.items():
            local = a @ rho @ a.conj().T
            prob = max(0.0, float(np.trace(local).real))
            result.port_accounting[port + "_prob"] += prob
            arm_accounting[arm][port] += prob
            if port != "detected":
                continue
            m = ray.m
            hist[name]["time_bin_probs"][m.t] += prob
            gate = params[name]["time_gate_bin"]
            if gate is not None and gate != m.t:
                continue
            if kind == "tmsv":
                collected[name][ray][:,idx] = a @ source_vectors[idx]
            grouped[arm].append((name, m, a))
            gated[name] += prob
            polarizations[name] += local
            arm_names[name].add(arm)
            planes[ray.z] += prob
            if idx == 0:
                detected_signal += prob
                signal_pol += local
            for field, key in (("oam_probs", m.ell), ("radial_p_probs", m.p), ("freq_bin_probs", m.f)):
                hist[name][field][key] += prob
    if kind == "tmsv":
        # Use the actual collected and detected arm efficiencies unless the source
        # specifies a separate herald or polarization-analyzer calibration.
        effects = {
            n: sum((t.conj().T @ t for t in collected[n].values()), np.zeros((2, 2), complex))
            * calibrated_apd_qe(dets[n])
            for n in dets
        }
        effective = {}
        for idx, key in enumerate(("eta_a", "eta_b")):
            effective[key] = min(1.0, float(sum(v[idx, idx].real for v in effects.values())))
        diagnostics = source_statistics({"eta_i": effective["eta_b"], **effective, **p})
        stats.update(
            {k: diagnostics[k] for k in ("g2_heralded", "multipair_chsh_factor", "polarization_spdc")}
        )
        stats["arm_efficiencies"] = effective
    result.port_accounting["completeness_residual"] = max(residuals.values())
    result.energy_conserved = max(residuals.values()) < 1e-10
    result.total_detected_prob = detected_signal
    if detected_signal > 0:
        signal_pol /= detected_signal
        result.single_qubit_rho_re = signal_pol.real.tolist()
        result.single_qubit_rho_im = signal_pol.imag.tolist()
        result.purity = float(np.trace(signal_pol @ signal_pol).real)
    result.multidof["arm_port_probabilities"] = {k: dict(v) for k, v in arm_accounting.items()}
    result.multidof.update(
        arm_completeness_residual=residuals,
        completeness_residual=max(residuals.values()),
        z_plane_probs=dict(planes),
        arrival_delay_bounds_ps=[
            dict(arm=arm, detector_id=name, time_bin=t, min_ps=lo, max_ps=hi)
            for (arm, name, t), (lo, hi) in arrival_delays.items()
        ],
    )
    if path_trace is not None:
        path_trace["multidof_arm_completeness"] = residuals
    if "path_3d" in result.active_dofs or "time" in result.active_dofs:
        result.multidof["group_delays_ps"] = {
            c.id: (
                [material_paths_mm(c, i)[1] / 0.299792458 for i in (False, True)]
                if c.type == T.BD
                else params[c.id]["delay_ps"]
            )
            for c in bench.components
            if c.type in (T.BD, T.DELAY_LINE)
        }
    if sum(c.type == T.EOM and c.params.get("mode") == "rf_freq" for c in bench.components) >= 2:
        gate_report = _qfp_readout(engine, bench, src, grid, params)
        if gate_report is not None:
            result.multidof["qfp"] = gate_report
    twos = defaultdict(float)
    duplicate_clicks = defaultdict(lambda: defaultdict(float))
    middle = defaultdict(float)
    output_pol = np.zeros((4, 4), complex)
    merged_tmsv = kind == "tmsv" and any(len(arms) > 1 for arms in arm_names.values())
    if paired and not merged_tmsv:
        entries = {}
        time_pairs = defaultdict(lambda: defaultdict(float))
        for aid, ma, a in grouped["signal"]:
            for bid, mb, b in grouped["idler"]:
                joint = np.array([(a @ c @ b.T).ravel() * sqrt(w) for w, c in ensemble])
                local = joint.T @ joint.conj()
                prob = float(np.trace(local).real)
                output_pol += local
                key = aid, bid
                if key not in entries:
                    entries[key] = CoincidenceEntry(apd_a=aid, apd_b=bid)
                e = entries[key]
                e.exact_prob += prob
                if prob == 0.0:
                    continue
                time_pairs[key][ma.t, mb.t] += prob
                for table, k in (
                    (e.delta_t_probs, ma.t - mb.t),
                    (e.oam_corr, f"{ma.ell},{mb.ell}"),
                    (e.freq_corr, f"{ma.f},{mb.f}"),
                ):
                    table[k] = table.get(k, 0.0) + prob
                if aid == bid:
                    twos[aid] += prob
                    duplicate_clicks[aid][max(ma.t, mb.t)] += prob
                if ma.t == mb.t == p["initial_time_bin"] + 1:
                    middle[f"{aid},{bid}"] += prob
        for (aid, bid), e in entries.items():
            scale = rate * calibrated_apd_qe(dets[aid]) * calibrated_apd_qe(dets[bid])
            e.true_rate_hz = e.exact_prob * scale
            if kind == "tmsv":
                a = min(1.0, gated[aid] * calibrated_apd_qe(dets[aid]))
                b = min(1.0, gated[bid] * calibrated_apd_qe(dets[bid]))
                click_pair = tmsv_coincidence(stats["strength"], a, b)
                # A coincidence is a pair of detector triggers, even for PNRDs.
                e.true_rate_hz = rate * click_pair
                scale = e.true_rate_hz / e.exact_prob if e.exact_prob else 0.0
                stats.setdefault("joint_threshold_probs", {})[f"{aid},{bid}"] = click_pair
            records = []
            for (ta, tb), mass in time_pairs[aid, bid].items():
                n = counts(mass * scale * int_time)
                e.delta_t_counts[ta - tb] = e.delta_t_counts.get(ta - tb, 0) + n
                records.append(dict(signal_bin=ta, idler_bin=tb, probability=mass, counts=n))
            if "time" in result.active_dofs:
                widths = {
                    abs(v["delay_ps"] / v["delay_bins"])
                    for v in params.values()
                    if v.get("delay_bins") and v.get("delay_ps")
                }
                width = bench.graph_metadata.get(
                    "time_bin_width_ps", next(iter(widths)) if len(widths) == 1 else 1000.0
                )
                tagger = result.multidof.setdefault("time_tagger", [])
                tagger.append(
                    dict(
                        apd_a=aid,
                        apd_b=bid,
                        joint_bins=records,
                        bin_width_ps=width,
                        jittered_delta_t_probs=_tagger_histogram(
                            e.delta_t_probs,
                            width,
                            params[aid]["time_jitter_ps"],
                            params[bid]["time_jitter_ps"],
                        ),
                    )
                )
            e.counts = sum(e.delta_t_counts.values())
            result.coincidences.append(e)
        norm = float(np.trace(output_pol).real)
        if norm > 1e-15:
            output_pol /= norm
            result.two_qubit_rho_re = output_pol.real.tolist()
            result.two_qubit_rho_im = output_pol.imag.tolist()
            result.concurrence = concurrence_two_qubit(output_pol)
            result.chsh_exact = horodecki_chsh_max(output_pol)
            result.purity = float(np.trace(output_pol @ output_pol).real)
            for key in ("psi_minus", "phi_plus"):
                ket = bell_state_vector(key)
                setattr(result, "bell_fidelity_" + key, float(np.vdot(ket, output_pol @ ket).real))
        if p["time_bin_state"] != "single":
            result.multidof["franson_middle_slot_probs"] = dict(middle)
        if "time" in result.active_dofs:
            histogram = defaultdict(float)
            for entry in entries.values():
                for t, mass in entry.delta_t_probs.items():
                    histogram[t] += mass
            result.multidof["delta_t_probs"] = dict(histogram)
    for name, c in dets.items():
        prob, local, qe = gated[name], polarizations[name], calibrated_apd_qe(c)
        two = twos[name]
        photon = {0: max(0.0, 1 - prob + two), 1: max(0.0, prob - 2 * two)}
        if paired:
            photon[2] = two
        dark = params[name]["dark_count_hz"]
        signal = rate * (prob * qe - (two * qe**2 if params[name]["detector_mode"] == "threshold" else 0))
        if stats:
            if kind == "tmsv" and len(arm_names[name]) > 1:
                measured = collected_tmsv(stats["strength"], effects[name], p["n_max"])
            else:
                measured = detector_statistics(kind, stats["strength"], min(1.0, prob * qe), p["n_max"])
            stats["pnrd_vs_threshold"][name] = measured
            photon = measured["photon_number_probs"]
            signal = (
                rate
                * measured[
                    "threshold_click" if params[name]["detector_mode"] == "threshold" else "mean_photons"
                ]
            )
        elif params[name]["detector_mode"] == "pnrd":
            photon = dict(enumerate(pnrd_povm(len(photon)-1, qe) @ list(photon.values())))
        total = _dead_time_rate(signal + dark, params[name]["dead_time_ns"])
        gate = params[name]["time_gate_bin"]
        live = total / (signal + dark) if signal + dark else 1.0
        time_counts = {}
        for t, v in hist[name]["time_bin_probs"].items():
            if gate is None or gate == t:
                clicks = v * qe
                if params[name]["detector_mode"] == "threshold":
                    clicks -= duplicate_clicks[name][t] * qe**2
                if stats:
                    clicks = signal/rate * v/prob if prob and rate else 0.
                time_counts[t] = counts(clicks * rate * int_time * live)
        observed_counts = sum(time_counts.values()) + counts(dark * int_time * live)
        result.apds.append(
            APDReadout(
                detector_id=name,
                label=c.label or name,
                x=c.x,
                y=c.y,
                z=c.z,
                arm="both"
                if len(arm_names[name]) > 1
                else next(iter(arm_names[name]), c.params.get("arm", "signal")),
                exact_prob=prob,
                h_prob=local[0, 0].real,
                v_prob=local[1, 1].real,
                stokes=rho_to_stokes(local),
                jones_re_im=engine._dominant_jones_re_im(local),
                photon_number_probs=photon,
                signal_rate_hz=signal,
                dark_count_hz=dark,
                total_rate_hz=total,
                counts=observed_counts,
                integration_time_s=int_time,
                time_bin_counts=time_counts,
                **hist[name],
            )
        )
    if merged_tmsv:
        # Once arms recombine, the trigger cannot label which photon arrived.
        # For distinct APDs use inclusion-exclusion on the joint vacuum effect.
        joint = stats["joint_threshold_probs"] = {}
        for a, b in combinations(dets, 2):
            union = collected_tmsv(stats["strength"], effects[a] + effects[b], 0)
            click = max(
                0.0,
                sum(stats["pnrd_vs_threshold"][n]["threshold_click"] for n in (a, b))
                - union["threshold_click"],
            )
            joint[f"{a},{b}"] = click
            result.coincidences.append(
                CoincidenceEntry(
                    apd_a=a,
                    apd_b=b,
                    exact_prob=click,
                    true_rate_hz=rate * click,
                    counts=counts(rate * click * int_time),
                )
            )
    return result
