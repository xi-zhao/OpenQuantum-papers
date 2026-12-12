"""Sparse discrete optical instrument on path, spin, LG, time and frequency modes.

Each occupied output mode carries two rows (H,V) of the arm transfer operator.
Unobserved exits have their own rows, including rejected hologram complements
and the *shared* exterior frequency bins of each modulator.
"""

from collections import defaultdict
from functools import lru_cache
from itertools import combinations, combinations_with_replacement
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
from liangguang.physics._discrete_devices import EYE, Mode, Path, integer, scatter
from liangguang.physics._discrete_source import prepare_input
from liangguang.physics.hardware_specs import gouy_abcd_step, spatial_gaussian_overlap_matrix
from ._click_events import acceptance, observe
from liangguang.physics.bench_network import number
from liangguang.physics.photon_number import (
    collected_tmsv,
    detector_statistics,
    pnrd_povm,
    source_statistics,
    tmsv_coincidence,
)
from liangguang.physics.engine import _dead_time_rate, calibrated_apd_qe
from liangguang.physics.jones import (
    concurrence_two_qubit,
    horodecki_chsh_max,
    rho_to_stokes,
    bell_state_vector,
)
from liangguang.physics.optical_path import (
    _N_AIR_810,
    WAVELENGTH_UM,
    material_paths_mm,
    mirror_delay_mm,
    temporal_overlap_matrix,
)


def requires_multidof(bench):
    if bench.graph_metadata.get("gouy_phase_enabled", False):
        return True
    for c in bench.components:
        p = c.params
        if (
            c.z
            or c.type in MULTIDOF_EQUIPMENT_TYPES
            or c.type == T.BD
            and p.get("walkoff_axis") == "V"
            or c.type == T.MIRROR
            and (
                p.get("z_shift")
                or p.get("coating", "ideal") not in ("ideal", "dielectric_45")
                or p.get("fresnel_phase_deg")
            )
            or c.type == T.APD
            and (p.get("time_gate_bin") is not None or p.get("detector_mode") == "pnrd")
            or c.type == T.PPKTP
            and (
                "input_terms" in p
                or "input_ensemble" in p
                or p.get("fock_photons") == [1, 1]
                or p.get("source_kind") in ("wcs", "tmsv", "fock")
            )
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
    path: Path = Path()
    clock_error_ps: float = 0.0


def _add(store, key, a):
    if key in store:
        store[key] += a
    else:
        store[key] = a.copy()


def _compact_loops(bench, grid):
    active = [
        c for c in bench.components if c.params.get("loop_steps") and c.type in (T.DELAY_LINE, T.EOM)
    ]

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


C_UM_PS = 299.792458


def bin_width_ps(bench):
    widths = {
        abs(c.params.get("delay_ps", 1000.0) / c.params.get("delay_bins", 1))
        for c in bench.components
        if c.type == T.DELAY_LINE and c.params.get("delay_bins", 1)
    }
    return number(
        bench.graph_metadata.get("time_bin_width_ps", next(iter(widths)) if len(widths) == 1 else 1000.0),
        1e-12,
    )


def _resolve_paths(raw):
    """Factor each output Gram matrix once across BOTH input arms.

    The environmental index is a common orthonormal temporal basis, so HOM
    exchange and TMSV collection contract matching rows even at partial delay.
    """
    groups = defaultdict(list)
    for arm, ports in raw.items():
        for (port, name, ray), a in ports.items():
            groups[port, name, ray._replace(path=Path(), clock_error_ps=0.0)].append(
                (arm, ray.path, a, ray.clock_error_ps)
            )
    resolved = {arm: {} for arm in raw}
    for (port, name, ray), rows in groups.items():
        if len(rows) == 1:
            arm, _, a, offset = rows[0]
            resolved[arm][port, name, ray._replace(clock_error_ps=offset)] = a
            continue
        paths = [v[1] for v in rows]
        delay = [x.geom_opl_um + x.group_material_um for x in paths]
        gamma = temporal_overlap_matrix(delay, [x.coherence_length_um for x in paths]).astype(np.complex128)
        if all(x.q_mm is not None for x in paths):
            gamma = gamma * spatial_gaussian_overlap_matrix([x.q_mm for x in paths], ell=ray.m.ell)
        values, vectors = np.linalg.eigh(gamma)
        carrier = np.array([x.geom_opl_um + x.material_opl_um for x in paths])
        phase = np.exp(2j * np.pi * (carrier - carrier[0]) / WAVELENGTH_UM)
        for j, k in enumerate(np.flatnonzero(values > 1e-14)):
            channel = ray if not j else ray._replace(environment=ray.environment + (("temporal", j),))
            # Gate the resolved packet at its intensity-weighted clock
            # residual. Exactly separated delays have orthogonal rows.
            center = sum(abs(u) ** 2 * row[3] for u, row in zip(vectors[:, k], rows))
            channel = channel._replace(clock_error_ps=float(center))
            for coefficient, (arm, _, a, _) in zip(sqrt(values[k]) * vectors[:, k] * phase, rows):
                if coefficient:
                    _add(resolved[arm], (port, name, channel), coefficient * a)
    return resolved


def _residual(ports, modes):
    gram = sum(a.conj().T @ a for a in ports.values())
    return float(np.linalg.norm(gram - np.eye(2 * len(modes)), ord=2))


def _propagate(engine, bench, src, grid, params, arm, modes, rho, blocked):
    raw, beams = _trace(engine, bench, src, grid, params, arm, modes, rho, blocked)
    ports = _resolve_paths({arm: raw})[arm]
    return ports, _residual(ports, modes), beams


def _trace(engine, bench, src, grid, params, arm, modes, rho, blocked, arrival_delays=None):
    ports, beams = {}, defaultdict(float)
    loops = _compact_loops(bench, grid)
    frontier = {}
    direction = Direction(params[src.id]["emit_dir" if arm == "signal" else "idler_dir"])
    dx, dy = direction.delta()
    p = params[src.id]
    width = bin_width_ps(bench)
    spacing = number(bench.graph_metadata.get("freq_bin_spacing_ghz", 0), 0)
    air = bench.grid_pitch_mm * _N_AIR_810 * 1000
    temp = p["crystal_temp_c"] - p["target_temp_c"] - src.hidden_params.get("temp_offset_c", 0.0)
    # Ideal modal sources retain unit visibility unless calibrated. A pure
    # translation of a planar circuit inherits the classic SPDC default.
    modal = any(c.type in MULTIDOF_EQUIPMENT_TYPES for c in bench.components)
    initial = number(p.get("initial_coherence", 1.0 if modal else 0.74), 0, 1)
    gouy_enabled = bool(bench.graph_metadata.get("gouy_phase_enabled", False))
    q_init = None
    dpsi_init = 0.0
    if gouy_enabled:
        w0_mm = float(p.get("waist_mm", float(p.get("waist_um", 400.0)) / 1000.0))
        wl_mm = float(p.get("wavelength_nm", 810.0)) * 1e-6
        z_r_mm = np.pi * (w0_mm ** 2) / max(wl_mm, 1e-9)
        q_step, dpsi_init = gouy_abcd_step(1j * z_r_mm, distance_mm=air / 1000.0)
        q_init = complex(round(q_step.real, 6), round(q_step.imag, 6))
    path = Path(
        geom_opl_um=air,
        coherence=initial * np.exp(-0.5 * (temp / 2.2) ** 2),
        coherence_length_um=number(p.get("coherence_length_um", Path().coherence_length_um), 1e-12),
        group_material_um=number(p.get(arm + "_delay_fs", 0)) * C_UM_PS / 1000,
        q_mm=q_init,
    )
    for i, m in enumerate(modes):
        transfer = np.zeros((2, 2 * len(modes)), complex)
        g_phase = np.exp(-1j * (2 * m.p + abs(m.ell) + 1) * dpsi_init) if gouy_enabled else 1.0
        transfer[:, 2 * i : 2 * i + 2] = g_phase * EYE
        frontier[Ray(src.x + dx, src.y + dy, src.z, direction, m, path=path)] = transfer
    air_ps = air / C_UM_PS
    delays = {r: (air_ps + r.m.t * width, air_ps + r.m.t * width) for r in frontier}
    limit = engine.max_hops + sum(
        integer(c.params.get("loop_steps", 0), 0) * max(bench.width, bench.height)
        for c in bench.components
    )
    for hop in range(limit + 1):
        if not frontier:
            break
        following = {}
        next_delays = {}
        for ray, transfer in frontier.items():
            x, y, z, d, m, turn, environment, path, offset = ray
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
                branches = [("out", *d.delta(), z, d, m, EYE, path)]
            else:
                branches = scatter(engine, bench, comp, params[name], d, z, m, path)
            for port, dx, dy, height, out_d, mode, j, out_path in branches:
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
                        nxt._replace(x=nx, y=ny, turn=turn + 1)
                        if turn + 1 < steps
                        else nxt._replace(turn=0)
                    )
                phase_mm = group_mm = stage = extra = buffer_ps = 0.0
                if comp:
                    displaced = comp.type == T.BD and (height != z or (dx, dy) != d.delta())
                    phase_mm, group_mm = material_paths_mm(comp, displaced)
                    if comp.type == T.MIRROR:
                        stage = mirror_delay_mm(comp)
                    if comp.type == T.DELAY_LINE:
                        if "delay_ns" in comp.params and int(params[name].get("delay_bins", 1)) == 0:
                            buffer_ps = float(comp.params["delay_ns"]) * 1000.0
                        elif m.t != mode.t or params[name]["pol_selective"] == "all":
                            extra = float(params[name]["delay_ps"])
                # The source late pulse is emitted one clock tick later.
                # delay_line.phase_deg already specifies the carrier phase.
                residual_um = C_UM_PS * (extra - (mode.t - m.t) * width)
                if spacing and m.f:
                    # Detuning phase relative to the nominal 810 nm carrier.
                    flight_ps = (air + 1000 * (group_mm + stage)) / C_UM_PS + extra
                    a *= np.exp(2j * np.pi * m.f * spacing * flight_ps * 1e-3)
                is_bs = bool(comp and comp.type == T.BS)
                q_next = out_path.q_mm
                if gouy_enabled and q_next is not None:
                    f_mm = (
                        float(params[name].get("focal_length_mm", 100.0))
                        if (comp and comp.type == T.LENS)
                        else None
                    )
                    q_adv, dpsi_step = gouy_abcd_step(
                        q_next,
                        distance_mm=air / 1000.0 + stage,
                        focal_length_mm=f_mm,
                    )
                    a *= np.exp(-1j * (2 * mode.p + abs(mode.ell) + 1) * dpsi_step)
                    q_next = complex(round(q_adv.real, 6), round(q_adv.imag, 6))
                nxt = nxt._replace(
                    clock_error_ps=offset + residual_um / C_UM_PS,
                    path=out_path._replace(
                        geom_opl_um=path.geom_opl_um + air + 1000 * stage,
                        material_opl_um=path.material_opl_um + 1000 * phase_mm,
                        group_material_um=path.group_material_um + 1000 * group_mm + residual_um,
                        splitter_count=path.splitter_count + int(is_bs),
                        q_mm=q_next,
                    ),
                )
                weight = (
                    np.clip(path.coherence * path.mode_quality, 0, 1)
                    if is_bs and path.splitter_count
                    else 1.0
                )
                if arrival_delays is not None:
                    group_ps = air_ps + 1000 * (group_mm + stage) / C_UM_PS + extra + buffer_ps
                    lo, hi = delays[ray]
                    _merge_interval(next_delays, nxt, lo + group_ps, hi + group_ps)
                if weight < 1:
                    orth = nxt._replace(environment=environment + ((name, d, hop),))
                    _add(following, orth, sqrt(1 - weight) * a)
                    if arrival_delays is not None:
                        next_delays[orth] = next_delays[nxt]
                _add(following, nxt, sqrt(weight) * a)
                beams[x, y, z, nxt.x, nxt.y, nxt.z] += float(np.trace(a @ rho @ a.conj().T).real)
        frontier = following
        delays = next_delays
    return ports, beams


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


def probe_frequency_router(bench, outputs):
    """Simultaneous H probes on bins 0,1 with a fixed detector assignment."""
    from .engine import QuantumOpticsEngine

    src, = [c for c in bench.components if c.type == T.PPKTP]
    grid = SpatialIndex((c.x, c.y, c) for c in bench.components)
    params = {c.id: COMPONENT_CATALOG[c.type].default_params | c.params for c in bench.components}
    return _qfp_readout(QuantumOpticsEngine(), bench, src, grid, params, outputs)


def _qfp_readout(engine, bench, src, grid, params, outputs=None):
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
    ports, residual, _ = _propagate(
        engine, bench, src, grid, params, "signal", modes, np.eye(4) / 4, None
    )
    channels = defaultdict(list)
    load = defaultdict(lambda: np.zeros(2))
    for (port, name, ray), a in ports.items():
        if outputs is not None and port == "detected":
            load[name] += np.sum(abs(a[:, ::2]) ** 2, axis=0)
        if (
            port != "detected"
            or ray.m not in modes
            or params[name]["time_gate_bin"] not in (None, ray.m.t)
        ):
            continue
        if outputs is not None and outputs[ray.m.f] != name:
            continue
        if np.linalg.norm(a[:, ::2]) > 1e-13:
            channels[ray.m.f].append(a[:, ::2])
    for f in (0, 1):
        if len(channels[f]) != 1:
            if outputs is None:
                return None
            # Missing or unresolved output cannot certify this logical row.
            channels[f] = [np.zeros((2, 2), complex)]
    # Orthogonal output polarizations are distinct Kraus operators.
    blocks = np.stack([channels[f][0] for f in (0, 1)], axis=1)
    success = np.linalg.norm(blocks) ** 2 / 2
    hadamard = np.array([[1, 1], [1, -1]]) / sqrt(2)
    fidelity = sum(abs(np.vdot(hadamard, b)) ** 2 for b in blocks) / (4 * success) if success else 0.0
    extra = {}
    if outputs is not None:
        # Phase comes from the coherent simulation. Bucket clicks alone cannot
        # measure it. Keep optical success separate from live detector counts.
        matrix = np.sum(abs(blocks) ** 2, axis=0)
        click = np.zeros_like(matrix)
        flux = params[src.id]["pair_rate_hz"] * params[src.id]["pump_power_mw"] / 10
        for f, name in enumerate(outputs):
            if name is None:
                continue
            det = params[name]
            qe = calibrated_apd_qe(bench.get_component(name))
            rate = flux * load[name] * qe + det["dark_count_hz"]
            click[f] = matrix[f] * qe / (1 + rate * det["dead_time_ns"] * 1e-9)
        extra = dict(transfer_probabilities=matrix.tolist(), click_probabilities=click.tolist())
    return dict(
        **extra,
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


def _pair_amplitudes(grouped, ensemble, exchange):
    """Unordered occupation amplitudes with spin indices left unresolved."""
    if not exchange:
        for aid, ra, a in grouped["signal"]:
            for bid, rb, b in grouped["idler"]:
                yield aid, ra, bid, rb, np.array([(a @ c @ b.T).ravel() * sqrt(w) for w, c in ensemble])
        return
    ports = defaultdict(dict)
    for arm, rows in grouped.items():
        for name, ray, a in rows:
            ports[name, ray][arm] = a
    for u, v in combinations_with_replacement(sorted(ports, key=lambda k: k[0]), 2):
        left, right = ports[u], ports[v]
        amplitudes = []
        for w, c in ensemble:
            joint = np.zeros((2, 2), complex)
            if "signal" in left and "idler" in right:
                joint += left["signal"] @ c @ right["idler"].T
            if "idler" in left and "signal" in right:
                joint += (right["signal"] @ c @ left["idler"].T).T
            # Distinct modes collect both orderings. Double occupation has
            # only one normalized Fock ket, hence the factorial correction.
            amplitudes.append(joint.ravel() * sqrt(w / (2 if u == v else 1)))
        yield u[0], u[1], v[0], v[1], np.array(amplitudes)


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
    elif p.get("fock_photons") == [1, 1]:
        p["spdc_mode"] = "entangled"
        if not {"input_terms", "input_ensemble"} & p.keys():
            # The mounted Perceval example specifies a product preparation
            # with one photon on each input. Keep its port conventions.
            if (
                any(
                    p.get(k, "single") != "single"
                    for k in ("oam_state", "time_bin_state", "freq_bin_state")
                )
                or p["oam_entangled_d"] != 1
            ):
                raise ValueError(f"{src.id}: specify joint modes via input_terms for a [1,1] Fock pair")
            p["input_terms"] = [
                {
                    arm: dict(
                        pol=p.get(arm + "_pol", p["initial_pol"]),
                        l=p.get(arm + "_l", p["initial_l"]),
                        p=p["initial_p"],
                        f=p["initial_freq_bin"],
                        t=p["initial_time_bin"],
                    )
                    for arm in ("signal", "idler")
                }
            ]
    paired = p["spdc_mode"] == "entangled"
    result.spdc_mode = p["spdc_mode"]
    basis, ensemble, source_metrics = prepare_input(engine, src, p, paired)
    if kind == "tmsv" and (len(ensemble) != 1 or np.linalg.matrix_rank(ensemble[0][1]) != 1):
        raise ValueError("A single TMSV requires one signal and one idler mode")
    labeled = p.get("distinguishable_arms", bench.graph_metadata.get("distinguishable_arms", False))
    if paired and not labeled and p["emit_dir"] == p["idler_dir"] and not stats:
        # Two creation operators in a common incident rail: project onto
        # the symmetric input subspace before evaluating its marginals.
        modes = sorted(set(basis[0] + basis[1]))
        maps = [
            np.vstack([np.eye(2 * len(modes))[2 * modes.index(m) : 2 * modes.index(m) + 2] for m in arm])
            for arm in basis
        ]
        sym = []
        for w, c in ensemble:
            a = maps[0].T @ c @ maps[1]
            a = a + a.T
            norm = np.linalg.norm(a)
            if norm > 1e-14:
                sym.append((w * norm**2, a / norm))
        total = sum(w for w, _ in sym)
        if not total:
            raise ValueError("Empty bosonic input in a shared rail")
        basis = (modes, modes)
        ensemble = [(w / total, a) for w, a in sym]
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
    width = bin_width_ps(bench)
    accepted = defaultdict(float)
    accepted_bins = defaultdict(lambda: defaultdict(float))
    grouped = defaultdict(list)
    polarizations = defaultdict(lambda: np.zeros((2, 2), complex))
    hist = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    arm_names = defaultdict(set)
    collected = defaultdict(lambda: defaultdict(lambda: np.zeros((2, 2), complex)))
    if kind == "tmsv":
        left, _, right = np.linalg.svd(ensemble[0][1], full_matrices=False)
        source_vectors = (left[:, 0], right[0])
    gated = defaultdict(float)
    detected_signal = 0.0
    residuals = {}
    arm_accounting = {}
    signal_pol = np.zeros((2, 2), complex)
    planes = defaultdict(float)
    arrival_delays = {}
    raw, arm_rho = {}, {}
    for idx, arm in enumerate(("signal", "idler") if paired else ("signal",)):
        rho = sum(w * (a @ a.conj().T if idx == 0 else a.T @ a.conj()) for w, a in ensemble)
        arm_rho[arm] = rho
        raw[arm], beams = _trace(
            engine, bench, src, grid, params, arm, basis[idx], rho, blocked_incidence, arrival_delays
        )
        arm_accounting[arm] = defaultdict(float)
        for (x, y, z, nx, ny, nz), intensity in beams.items():
            if intensity > 1e-15:
                result.beams.append(
                    BeamSegment(x1=x, y1=y, z1=z, x2=nx, y2=ny, z2=nz, arm=arm, intensity=intensity)
                )
    resolved = _resolve_paths(raw)
    for idx, (arm, ports) in enumerate(resolved.items()):
        rho = arm_rho[arm]
        residuals[arm] = _residual(ports, basis[idx])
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
            capture = acceptance(params[name], m.t, width, ray.clock_error_ps)
            accepted[name] += capture * prob
            accepted_bins[name][gate if gate is not None else m.t] += capture * prob
            if kind == "tmsv":
                target = ray._replace(environment=ray.environment + (arm,)) if labeled else ray
                collected[name][target][:, idx] = sqrt(capture) * a @ source_vectors[idx]
            grouped[arm].append((name, ray, a))
            arm_names[name].add(arm)
            if gate is not None and gate != m.t:
                continue
            gated[name] += prob
            polarizations[name] += local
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
    truncated = float(result.port_accounting["truncated_prob"])
    converged = truncated <= 1e-6
    result.energy_conserved = max(residuals.values()) < 1e-10 and converged
    shared = any(len(arms) > 1 for arms in arm_names.values())
    merged_tmsv = kind == "tmsv" and shared
    exchange = shared and not labeled
    model = (
        "indistinguishable_bosonic" if exchange else "disjoint_arm_labeled" if paired else "single_photon"
    )
    result.multidof["provenance"] = dict(
        backend="multidof",
        distinguishability_model=model,
        input_photons=stats["strength"] if kind == "fock" else None if stats else 2 if paired else 1,
        readout_denominator="pulse" if stats else "emitted_pair" if paired else "incident_photon",
        numerical_truncation_prob=truncated,
        numerical_converged=converged,
    )
    result.multidof["readout_semantics"] = dict(
        apd_exact_prob="ideal optical mean occupancy per prepared mode, hard bin gate, before QE",
        coincidence_exact_prob="joint threshold probability per pulse including QE"
        if merged_tmsv
        else "ideal pair probability before QE, jitter and dead time",
        photon_number_probs="detected photon number after jitter gate and QE, before dark and dead time",
        threshold="one trigger for k >= 1",
        pnrd="sum detected photons",
        same_apd="double occupation after QE, not two independent threshold triggers",
        counts="observed singles or true plus accidental matches, bounded by available triggers",
    )
    result.multidof["observed_signal_per_preparation"] = {}
    result.multidof["preparation_rate_hz"] = rate
    if not converged:
        result.warnings.append(
            f"Numerical propagation unconverged: truncated probability {truncated:.6g}. Increase freq_cutoff or max_hops."
        )
    if path_trace is not None:
        path_trace.update(truncated=not converged, numerical_truncation_prob=truncated)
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
                else (
                    float(c.params["delay_ns"]) * 1000.0
                    if "delay_ns" in c.params and int(params[c.id].get("delay_bins", 1)) == 0
                    else float(params[c.id]["delay_ps"])
                )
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
    pair_bins = defaultdict(lambda: defaultdict(float))
    if paired and not merged_tmsv:
        entries = {}
        common_input = p["emit_dir"] == p["idler_dir"]
        for aid, ra, bid, rb, joint in _pair_amplitudes(grouped, ensemble, exchange and not common_input):
            ma, mb = ra.m, rb.m
            local = joint.T @ joint.conj()
            prob = float(np.trace(local).real)
            key = aid, bid
            if key not in entries:
                entries[key] = CoincidenceEntry(apd_a=aid, apd_b=bid)
            e = entries[key]
            ga, gb = params[aid]["time_gate_bin"], params[bid]["time_gate_bin"]
            accepted_pair = (
                prob
                * acceptance(params[aid], ma.t, width, ra.clock_error_ps)
                * acceptance(params[bid], mb.t, width, rb.clock_error_ps)
            )
            ta = ma.t if ga is None else ga
            tb = mb.t if gb is None else gb
            pair_bins[key][ta, tb] += accepted_pair
            if aid == bid:
                twos[aid] += accepted_pair
                duplicate_clicks[aid][max(ta, tb)] += accepted_pair
            if ga not in (None, ma.t) or gb not in (None, mb.t):
                continue
            output_pol += local
            e.exact_prob += prob
            if not prob:
                continue
            for table, k in (
                (e.delta_t_probs, ma.t - mb.t),
                (e.oam_corr, f"{ma.ell},{mb.ell}"),
                (e.freq_corr, f"{ma.f},{mb.f}"),
            ):
                table[k] = table.get(k, 0.0) + prob
            if ma.t == mb.t == p["initial_time_bin"] + 1:
                middle[f"{aid},{bid}"] += prob
        for (aid, bid), e in entries.items():
            qa, qb = calibrated_apd_qe(dets[aid]), calibrated_apd_qe(dets[bid])
            e.true_rate_hz = rate * qa * qb * sum(pair_bins[aid, bid].values())
            if kind == "tmsv":
                click_pair = tmsv_coincidence(
                    stats["strength"], min(1.0, accepted[aid] * qa), min(1.0, accepted[bid] * qb)
                )
                e.true_rate_hz = rate * click_pair
                stats.setdefault("joint_threshold_probs", {})[f"{aid},{bid}"] = click_pair
            if "time" in result.active_dofs:
                result.multidof.setdefault("time_tagger", []).append(
                    dict(
                        apd_a=aid,
                        apd_b=bid,
                        joint_bins=[],
                        bin_width_ps=width,
                        jittered_delta_t_probs=_tagger_histogram(
                            e.delta_t_probs,
                            width,
                            params[aid]["time_jitter_ps"],
                            params[bid]["time_jitter_ps"],
                        ),
                    )
                )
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
    bin_rates, survival = {}, {}
    for name, c in dets.items():
        prob, local, qe = accepted[name], polarizations[name], calibrated_apd_qe(c)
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
        else:
            photon = dict(enumerate(pnrd_povm(len(photon) - 1, qe) @ list(photon.values())))
        total = _dead_time_rate(signal + dark, params[name]["dead_time_ns"])
        live = survival[name] = total / (signal + dark) if signal + dark else 1.0
        result.multidof["observed_signal_per_preparation"][name] = (
            float(signal * live / rate) if rate else 0.0
        )
        bin_rates[name] = {}
        for t, v in accepted_bins[name].items():
            clicks = v * qe
            if params[name]["detector_mode"] == "threshold":
                clicks -= duplicate_clicks[name][t] * qe**2
            raw = signal * v / prob if stats and prob else clicks * rate
            bin_rates[name][t] = max(0.0, raw * live)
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
                exact_prob=gated[name],
                h_prob=local[0, 0].real,
                v_prob=local[1, 1].real,
                stokes=rho_to_stokes(local),
                jones_re_im=engine._dominant_jones_re_im(local),
                photon_number_probs=photon,
                signal_rate_hz=signal,
                dark_count_hz=dark,
                total_rate_hz=total,
                integration_time_s=int_time,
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
                )
            )
    observe(
        result,
        bin_rates,
        pair_bins,
        survival,
        int_time,
        bench.coincidence_window_ns * 1e-9,
        counts,
        deterministic_counts,
    )
    return result
