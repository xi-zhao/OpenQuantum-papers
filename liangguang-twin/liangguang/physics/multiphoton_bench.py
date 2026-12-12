"""Passive Fock scattering on traced spatial ports, with H/V resolved internally.

PPKTP supplies a heralded Fock preparation. Entangled SPDC routing exposes the
signal and idler ports; polarization preparation here is specified per port.
input_modes lists occupied spatial ingress indices (repetitions are allowed).
Source ports are numbered first by source ID, signal before idler, followed by
open cube inputs in propagation order. APDs sum both polarizations.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
import math

import numpy as np
import perceval as pcvl

from liangguang.core.optical_graph import paired_source
from liangguang.core.types import BenchState, ComponentType as T
from .bench_network import BenchNetwork, integer, number, power_transmission
from .jones import hwp_matrix, qwp_matrix, state_vector
from .multiphoton_hom import C_UM_PER_FS, _fwhm_nm_to_sigma_rad_per_fs
from .optical_path import WAVELENGTH_UM, _N_AIR_810, material_paths_mm, mirror_delay_mm


@dataclass
class CompiledFockBench:
    circuit: pcvl.Circuit
    processor: pcvl.Processor
    input_state: pcvl.BasicState
    detector_modes: dict[str, int]
    overlap: float
    delay_fs: float | None
    bell_state: str | None


def _processor(circuit, state, overlap, bell_state):
    proc = pcvl.Processor("SLOS", circuit)
    source = pcvl.Source(indistinguishability=overlap)
    distribution = source.generate_distribution(state)
    if bell_state:
        entangled = pcvl.SVDistribution()
        for sv, weight in distribution.items():
            # Retain the actual temporal tags assigned by Perceval when
            # superposing the two polarization assignments of this pair.
            basis, _ = next(iter(sv))
            hh = basis[0:2] * basis[2:4]
            hv = basis[0:2] * basis[3:4] * basis[2:3]
            vh = basis[1:2] * basis[0:1] * basis[2:4]
            vv = basis[1:2] * basis[0:1] * basis[3:4] * basis[2:3]
            a, b = (hv, vh) if bell_state.startswith("psi") else (hh, vv)
            ket = a - b if bell_state.endswith("minus") else a + b
            if basis.m > 4:
                ket *= basis[4 : basis.m]
            entangled[ket] = weight
        distribution = entangled
    proc.with_input(distribution)
    return proc


def _passive_circuit(transfer):
    """Complete the contraction with initially empty loss modes. Keep absolute flux."""
    left, singular, right_h = np.linalg.svd(transfer)
    loss = singular < 1 - 1e-12
    if loss.any():
        s = singular[loss]
        r = np.sqrt(1 - s * s)
        transfer = np.block([[transfer, left[:, loss] * r], [r[:, None] * right_h[loss], -np.diag(s)]])
    return pcvl.Circuit(len(transfer)).add(0, pcvl.Unitary(pcvl.Matrix(transfer)))


def _path_transfer(node, distance):
    """Carrier phase and envelope delay use phase and group indices respectively."""
    air = distance * _N_AIR_810
    carrier, delay = material_paths_mm(node)
    phase = 0.0
    if node.type == T.MIRROR:
        stage = number(mirror_delay_mm(node))
        carrier += stage
        delay += stage
        phase = math.radians(number(node.params.get("phase_shift_deg", 0)))
    phase += 2 * math.pi * ((air + carrier) % (WAVELENGTH_UM / 1000)) / (WAVELENGTH_UM / 1000)
    gain = 1 if node.type in (T.BS, T.PBS) else math.sqrt(power_transmission(node))
    return gain * np.exp(1j * phase), air + delay


def _temporal_overlap(delta_fs, width_a, width_b):
    """Squared scalar product of two normalized, transform-limited Gaussian spectra."""
    a, b = [_fwhm_nm_to_sigma_rad_per_fs(width or 3.0) for width in (width_a, width_b)]
    variance = a * a + b * b
    return 2 * a * b / variance * math.exp(-((delta_fs * a * b) ** 2) / variance)


def compile_bench_to_perceval(bench: BenchState, n_photons: int | None = None):
    """Compile physical connections, Jones scattering and the incident Fock state."""
    # Reject before tracing: a missing operator must never become a wire,
    # even if its graph ports would also cause a connectivity error.
    for c in bench.components:
        p = c.params
        if c.type == T.PPKTP:
            for key in (
                "input_terms",
                "input_ensemble",
                "oam_entangled_d",
                "time_bin_state",
                "freq_bin_state",
                "oam_state",
                "source_kind",
            ):
                if key not in p:
                    continue
                if key == "oam_entangled_d" and p[key] == 1:
                    continue
                if key in ("time_bin_state", "freq_bin_state", "oam_state") and p[key] == "single":
                    continue
                if key == "source_kind" and p[key] in ("spdc", "fock"):
                    continue
                raise ValueError(f"{c.id} PPKTP: unsupported {key}")
        if c.type == T.SLM and p.get("mode", "spp") != "spp":
            raise ValueError(f"{c.id} SLM: unsupported mode={p['mode']}")
        if c.type in (
            T.QPLATE,
            T.DOVE,
            T.OAM_SORTER,
            T.EOM,
            T.PULSE_SHAPER,
            T.WDM,
            T.BD,
            T.SQUEEZER,
            T.HOMODYNE,
            T.DELAY_LINE,
        ):
            raise ValueError(f"{c.id}: unsupported {c.type.value}")
    net = BenchNetwork(bench)
    wires, group, bandwidth, ops, det = {}, {}, {}, [], {}
    origin = {}
    # Source attributes of unmodelled internal modes. H/V already scatter explicitly.
    orbital, carrier_ghz, emission_fs = {}, {}, {}
    n = 0
    occupied = []
    explicit_modes = None
    bell_state = None

    def reflected(ell, node):
        if (
            bench.graph_metadata.get("oam_reflection_parity", True)
            and node.params.get("flip_oam_on_reflect", True)
            and not node.params.get("preserve_oam_parity", False)
        ):
            return -ell
        return ell

    def allocate():
        nonlocal n
        if n >= 12:
            raise ValueError("At most twelve spatial modes are supported")
        n += 1
        return n - 1

    for sid in net.sources:
        p = net.nodes[sid].params
        ports = ["signal", "idler"] if paired_source(p) else ["signal"]
        if len(ports) == 2 and not {"fock_photons", "input_modes", "signal_pol", "idler_pol"} & p.keys():
            bell_state = p.get("entangled_state", "psi_minus")
            if len(net.sources) != 1 or bell_state not in (
                "psi_minus",
                "psi_plus",
                "phi_minus",
                "phi_plus",
                "separable",
            ):
                raise ValueError("Expected a calibrated Bell pair or explicit Fock input")
            if bell_state == "separable":
                bell_state = None
        counts = p.get("fock_photons", [1] * len(ports))
        if isinstance(counts, int):
            counts = [counts] if len(ports) == 1 else [counts - 1, 1]
        if not isinstance(counts, list) or len(counts) != len(ports):
            raise ValueError("fock_photons needs one occupation per source exit")
        if "input_modes" in p:
            if len(net.sources) != 1 or not isinstance(p["input_modes"], list):
                raise ValueError("input_modes requires one multimode source")
            explicit_modes = p["input_modes"]
        for port, count in zip(ports, counts):
            mode = allocate()
            wires[sid, port] = mode
            orbital[mode] = integer(p.get(port + "_l", p.get("initial_l", 0)), -100000, 100000)
            carrier_ghz[mode] = number(p.get(port + "_frequency_ghz", 0))
            emission_fs[mode] = number(p.get(port + "_delay_fs", 0))
            group[mode], bandwidth[mode], origin[mode] = 0.0, None, mode
            occupied.extend([mode] * integer(count, 0, 4))
            pol = p.get(port + "_pol", p.get("initial_pol", "H"))
            if pol not in ("H", "V", "D", "A", "R", "L"):
                raise ValueError("Invalid Fock input polarization")
            a, b = state_vector(pol)
            ops.append(([2 * mode, 2 * mode + 1], [[a, -b.conjugate()], [b, a.conjugate()]]))

    selected = explicit_modes if explicit_modes is not None else occupied
    delta = None
    overlap = 1.0
    for nid in net.order:
        node = net.nodes[nid]
        if node.type == T.PPKTP:
            continue
        ins = {}
        for port, edge in net.inputs[nid].items():
            mode = wires[edge]
            ins[port] = mode
            gain, delay = _path_transfer(node, net.distance(edge[0], nid))
            if group[mode] is not None:
                group[mode] += delay
            ops.append(([2 * mode, 2 * mode + 1], np.eye(2) * gain))
        if node.type in (T.BS, T.PBS):
            a = ins["in_a"] if "in_a" in ins else allocate()
            b = ins["in_b"] if "in_b" in ins else allocate()
            if (
                node.type in (T.BS, T.PBS)
                and len(ins) == 2
                and group.get(a) is not None
                and group.get(b) is not None
                and len(selected) == 2
                and origin.get(a) != origin.get(b)
                and origin.get(a) in selected
                and origin.get(b) in selected
            ):
                candidate = (group[a] - group[b]) * 1000 / C_UM_PER_FS
                ia, ib = origin[a], origin[b]
                candidate += emission_fs[ia] - emission_fs[ib]
                wa, wb = bandwidth.get(a), bandwidth.get(b)
                sigmas = [_fwhm_nm_to_sigma_rad_per_fs(w or 3.0) for w in (wa, wb)]
                detuning = 2 * math.pi * 1e-6 * (carrier_ghz[ia] - carrier_ghz[ib])
                spectral = math.exp(-(detuning**2) / sum(s * s for s in sigmas))
                candidate_overlap = (
                    _temporal_overlap(candidate, wa, wb)
                    * spectral
                    * (orbital[a] == reflected(orbital[b], node))
                )
                if delta is not None and abs(overlap - candidate_overlap) > 1e-9:
                    raise ValueError(
                        "Distinct pair overlaps at parallel recombiners require temporal modes"
                    )
                delta, overlap = candidate, candidate_overlap
            if len(ins) == 1 and (b if a in ins.values() else a) not in selected:
                # One occupied entrance: both exits inherit its source envelope.
                incident = next(iter(ins.values()))
                for mode in (a, b):
                    if mode != incident and orbital.get(incident) is not None:
                        orbital[mode] = reflected(orbital[incident], node)
                    group[mode] = group[incident]
                    bandwidth[mode] = bandwidth.get(incident)
                    origin[mode] = origin.get(incident)
            else:
                group[a] = group[b] = None
            if node.type == T.BS:
                r = number(node.params.get("reflectivity", 0.5), 0, 1)
                transmissions = [1 - r, 1 - r]
            else:
                leak = 1 / (1 + number(node.params.get("extinction_ratio", 1000), 1))
                transmissions = [
                    number(node.params.get(k, v), 0, 1) for k, v in zip(("t_h", "t_v"), (1 - leak, leak))
                ]
            eta = power_transmission(node)
            for j, t in enumerate(transmissions):
                c, s = math.sqrt(eta * t), 1j * math.sqrt(eta * (1 - t))
                ops.append(([2 * a + j, 2 * b + j], [[c, s], [s, c]]))
            wires[nid, "t"], wires[nid, "r"] = a, b
        else:
            (mode,) = ins.values()
            if node.type == T.APD:
                det[nid] = mode
            elif node.type in (T.HWP, T.QWP):
                matrix = hwp_matrix if node.type == T.HWP else qwp_matrix
                ops.append(
                    (
                        [2 * mode, 2 * mode + 1],
                        matrix(number(node.params.get("angle_deg", 0))),
                    )
                )
            elif node.type == T.MIRROR and orbital.get(mode) is not None:
                orbital[mode] = reflected(orbital[mode], node)
            elif node.type == T.IF:
                width = number(node.params.get("fwhm_nm", 3), 0.001, 500)
                previous = bandwidth.get(mode)
                bandwidth[mode] = width if previous is None else (previous**-2 + width**-2) ** -0.5
            elif node.type == T.SLM:
                if group.get(mode) is None or len(selected) != 2:
                    raise ValueError(f"{nid} SLM: delta_l requires an unmixed two-photon input")
                orbital[mode] += integer(node.params.get("delta_l", 1), -100000, 100000)
                eff = number(node.params.get("diffraction_efficiency", 0.85), 0, 1)
                if "transmission" not in node.params:
                    eff *= 0.96
                ops.append(([2 * mode, 2 * mode + 1], np.eye(2) * math.sqrt(eff)))
            wires[nid, "out"] = mode
    if explicit_modes is not None:
        occupied = [integer(i, 0, n - 1) for i in explicit_modes]
    if not 2 <= len(occupied) <= 4 or (n_photons is not None and len(occupied) != n_photons):
        raise ValueError("Expected two to four photons matching the declared input occupations")
    if delta is not None and len(set(occupied)) != 2:
        overlap, delta = 1.0, None
    u = np.eye(2 * n, dtype=complex)
    for indices, op in ops:
        u[indices] = np.asarray(op) @ u[indices]
    circuit = _passive_circuit(u)
    counts = Counter(2 * i for i in occupied)
    state = pcvl.BasicState([counts[i] for i in range(circuit.m)])
    return CompiledFockBench(
        circuit,
        _processor(circuit, state, overlap, bell_state),
        state,
        dict(sorted(det.items())),
        overlap,
        delta,
        bell_state,
    )


def simulate_multiphoton_bench(bench: BenchState, n_photons: int | None = None):
    model = compile_bench_to_perceval(bench, n_photons)

    def measure(proc):
        result = defaultdict(float)
        for state, probability in proc.probs()["results"].items():
            key = tuple(state[2 * i] + state[2 * i + 1] for i in model.detector_modes.values())
            result[key] += float(probability)
        return result

    outcomes = measure(model.processor)
    reference = None
    coincidence = None
    visibility = None
    pair_probability = sum(p for k, p in outcomes.items() if sum(k) == model.input_state.n)
    absolute_coincidence = None
    if len(model.detector_modes) == model.input_state.n == 2:
        absolute_coincidence = outcomes.get((1, 1), 0.0)
        coincidence = absolute_coincidence / pair_probability if pair_probability > 1e-15 else None
        classical = measure(_processor(model.circuit, model.input_state, 0, model.bell_state))
        classical_pair = sum(p for k, p in classical.items() if sum(k) == 2)
        reference = classical.get((1, 1), 0.0) / classical_pair if classical_pair > 1e-15 else None
        if reference and coincidence is not None:
            visibility = 1 - coincidence / reference
    return dict(
        backend="Perceval SLOS",
        detector_ids=list(model.detector_modes),
        distribution=[dict(occupation=list(k), prob=v) for k, v in sorted(outcomes.items())],
        metrics=dict(
            indistinguishability=model.overlap,
            delay_fs=model.delay_fs,
            coincidence_probability=coincidence,
            unconditional_coincidence_probability=absolute_coincidence,
            full_detection_probability=pair_probability,
            classical_coincidence=reference,
            hom_visibility=visibility,
            total_probability=sum(outcomes.values()),
        ),
    )


def multidof_hom(
    delay_fs=0.0, pol_angle_deg=0.0, signal_l=0, idler_l=0, detuning_ghz=0.0, bandwidth_nm=3.0
):
    """Balanced HOM with independent pure internal modes and Gaussian spectra.

    Both spectra have the same intensity FWHM. Detuning is an ordinary
    frequency in GHz and delay is a relative arrival time in femtoseconds.
    """
    width = _fwhm_nm_to_sigma_rad_per_fs(number(bandwidth_nm, 1e-12))
    dw = 2 * math.pi * number(detuning_ghz) * 1e-6
    factors = dict(
        pol=math.cos(math.radians(number(pol_angle_deg))) ** 2,
        oam=float(integer(signal_l, -100000, 100000) == integer(idler_l, -100000, 100000)),
        time=math.exp(-0.5 * (number(delay_fs) * width) ** 2),
        freq=math.exp(-0.5 * (dw / width) ** 2),
    )
    overlap = math.prod(factors.values())
    model = _processor(pcvl.Circuit(2).add(0, pcvl.BS.H()), pcvl.BasicState([1, 1]), overlap, None)
    result = model.probs()["results"]
    return dict(
        factors=factors,
        indistinguishability=overlap,
        coincidence_probability=float(result.get(pcvl.BasicState([1, 1]), 0)),
    )


def ghz_pbs_fusion():
    """PBS swaps the V rails of photons 2 and 3. Keep one photon in each spatial port."""
    from itertools import product

    def basis(spins):
        return pcvl.BasicState([int(j == s) for s in spins for j in (0, 1)])

    backend = pcvl.BackendFactory.get_backend("SLOS")
    backend.set_circuit(pcvl.Circuit(8).add(0, pcvl.PERM([0, 1, 2, 5, 4, 3, 6, 7])))
    amplitudes = defaultdict(complex)
    for a, b in product((0, 1), repeat=2):
        backend.set_input_state(basis((a, a, b, b)))
        for s, amp in backend.evolve():
            if all(s[i] + s[i + 1] == 1 for i in range(0, 8, 2)):
                amplitudes[tuple(s[i] for i in range(1, 8, 2))] += complex(amp) / 2
    prob = sum(abs(v) ** 2 for v in amplitudes.values())
    fidelity = abs(amplitudes[(0,) * 4] + amplitudes[(1,) * 4]) ** 2 / (2 * prob)
    return dict(backend="Perceval SLOS", fourfold_probability=prob, ghz_fidelity=fidelity)
