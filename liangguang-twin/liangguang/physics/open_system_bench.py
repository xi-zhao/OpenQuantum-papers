"""Piecewise two-qubit Lindblad dynamics for an engineered shared reservoir.

A pair of illuminated PBS couplers with the same reservoir_id implements
stabilizer pumping. The bath senses even ZZ and XX parity, and flips one
qubit to remove each excitation. A waveplate controller specifies a coherent
local Pauli-axis pulse. cycle_index and duration give the common physical drive table.
Readout is stroboscopic at the end of the CW or reversed CCW table.
"""

from collections import defaultdict
from dataclasses import dataclass
import math

import numpy as np
import qutip as qt

from liangguang.core.types import BenchState, ComponentType as T
from .bench_network import BenchNetwork, integer, number


@dataclass
class DriveSegment:
    duration: float
    hamiltonian: qt.Qobj
    jumps: list[qt.Qobj]
    liouvillian: qt.Qobj


def compile_open_system_liouvillian(bench: BenchState) -> list[DriveSegment]:
    net = BenchNetwork(bench)
    if len(net.sources) != 1 or len(net.detectors) != 2:
        raise ValueError("A shared reservoir requires one pair source and two readout arms")
    sid = net.sources[0]
    arms = [net.path(sid, port) for port in ("signal", "idler")]
    if {c.id for c in arms[0]} & {c.id for c in arms[1]}:
        raise ValueError("The two reservoir arms need distinct local ports")
    stages = defaultdict(list)
    active = set()
    for arm, path in enumerate(arms):
        last = -1
        for c in path:
            p = c.params
            if not ({"reservoir_id", "drive_angle_rad"} & p.keys()):
                if c.type not in (T.APD, T.DM, T.IF, T.MIRROR, T.FC, T.SMF):
                    raise ValueError("An active optic needs a reservoir or drive model")
                continue
            index = integer(p.get("cycle_index"), 0, 63)
            if index <= last:
                raise ValueError("Drive indices must increase along each physical arm")
            last = index
            stages[index].append((arm, c))
            active.add(c.id)
    if active != {
        c.id for c in bench.components if {"reservoir_id", "drive_angle_rad"} & c.params.keys()
    }:
        raise ValueError("Unilluminated drive or reservoir coupler")
    if sorted(stages) != list(range(len(stages))) or len(stages) < 2:
        raise ValueError("Expected consecutive coherent and dissipative drive segments")
    one = qt.qeye(2)
    ident = qt.tensor(one, one)
    xx = qt.tensor(qt.sigmax(), qt.sigmax())
    zz = qt.tensor(qt.sigmaz(), qt.sigmaz())
    segments = []
    dissipative = coherent = False
    for index in sorted(stages):
        nodes = stages[index]
        duration = number(nodes[0][1].params.get("duration", 1), 1e-4, 100)
        h, jumps = 0 * ident, []
        if any("reservoir_id" in c.params for _, c in nodes):
            if len(nodes) != 2 or any(c.type != T.PBS or "drive_angle_rad" in c.params for _, c in nodes):
                raise ValueError("Each shared reservoir needs a PBS coupling on both arms")
            p, r = [c.params for _, c in nodes]
            if (
                not isinstance(p.get("reservoir_id"), str)
                or not p["reservoir_id"]
                or any(p.get(k) != r.get(k) for k in ("reservoir_id", "reservoir_rate", "duration"))
            ):
                raise ValueError("Paired couplers must address the same bath, rate and dwell time")
            rate = number(p.get("reservoir_rate"), 1e-6, 100)
            jumps = [
                math.sqrt(rate) * qt.tensor(flip, one) * (ident + parity) / 2
                for flip, parity in [(qt.sigmax(), zz), (qt.sigmaz(), xx)]
            ]
            dissipative = True
        else:
            for arm, c in nodes:
                if c.type not in (T.HWP, T.QWP) or c.params.get("duration", 1) != duration:
                    raise ValueError("Coherent drives require synchronized waveplate controllers")
                angle = number(c.params["drive_angle_rad"], -8 * math.pi, 8 * math.pi)
                axis = c.params.get("drive_axis", "Y")
                if axis not in ("X", "Y", "Z"):
                    raise ValueError("Specify an X, Y or Z drive axis")
                pauli = {"X": qt.sigmax, "Y": qt.sigmay, "Z": qt.sigmaz}[axis]()
                local = qt.tensor(one, pauli) if arm else qt.tensor(pauli, one)
                h += angle / (2 * duration) * local
                coherent |= abs(angle) > 1e-12
        segments.append(DriveSegment(duration, h, jumps, qt.liouvillian(h, jumps)))
    if not (dissipative and coherent):
        raise ValueError("Both a collective jump and a coherent drive are required")
    return segments


def _density(initial_rho):
    if initial_rho is None or isinstance(initial_rho, str) and initial_rho == "HV":
        return qt.ket2dm(qt.tensor(qt.basis(2, 0), qt.basis(2, 1)))
    if isinstance(initial_rho, str) and initial_rho == "mixed":
        return qt.tensor(qt.qeye(2), qt.qeye(2)) / 4
    matrix = initial_rho.full() if isinstance(initial_rho, qt.Qobj) else np.asarray(initial_rho, complex)
    if (
        matrix.shape != (4, 4)
        or not np.isfinite(matrix).all()
        or np.linalg.norm(matrix - matrix.conj().T) > 1e-10
        or abs(matrix.trace() - 1) > 1e-10
        or np.linalg.eigvalsh(matrix)[0] < -1e-10
    ):
        raise ValueError("Expected a positive unit-trace two-qubit density matrix")
    return qt.Qobj(matrix, dims=[[2, 2], [2, 2]])


def simulate_open_system_bench(bench: BenchState, initial_rho=None, total_time=None, direction="CW"):
    segments = compile_open_system_liouvillian(bench)
    if direction not in ("CW", "CCW"):
        raise ValueError("direction must be CW or CCW")
    if direction == "CCW":
        segments.reverse()
    period = sum(s.duration for s in segments)
    t = 4 * period if total_time is None else number(total_time, 0, 1e4)
    rho = _density(initial_rho)
    initial_vector = qt.operator_to_vector(rho)
    identity = qt.spre(qt.qeye_like(rho))
    propagators = [(seg.duration * seg.liouvillian).expm() for seg in segments]
    channel = identity
    for propagator in propagators:
        channel = propagator * channel
    # Fixed point of the period map, and decay rate of its slowest transient.
    eigen = sorted(abs(channel.eigenenergies()), reverse=True)
    gap = -math.log(max(float(eigen[1]), 1e-300)) / period
    if gap <= 1e-12:
        raise ValueError("Drive has no unique attracting periodic steady state")
    ss = qt.propagator_steadystate(channel)
    # Fast-forward complete preceding periods, integrate the final period directly.
    cycles = max(0, math.ceil(t / period) - 1)
    evolution = channel**cycles if cycles else identity
    rho = qt.vector_to_operator(evolution * initial_vector)
    remaining = t - cycles * period
    for seg, propagator in zip(segments, propagators):
        dt = min(seg.duration, remaining)
        if dt <= 0:
            break
        rho = qt.mesolve(
            seg.liouvillian,
            rho,
            [0, dt],
            options=dict(
                method="dop853",
                atol=1e-13,
                rtol=1e-13,
                normalize_output=False,
                nsteps=100000,
            ),
        ).states[-1]
        step = propagator if dt == seg.duration else (dt * seg.liouvillian).expm()
        evolution = step * evolution
        remaining -= dt
    solved_error = (rho - qt.vector_to_operator(evolution * initial_vector)).norm("fro")
    choi = qt.to_choi(evolution).full()
    tp_error = np.linalg.norm(np.trace(choi.reshape(4, 4, 4, 4), axis1=1, axis2=3) - np.eye(4))
    cp_min = np.linalg.eigvalsh(choi)[0]
    matrix = rho.full()
    trace_error = max(abs(state.tr() - 1) for state in (rho, ss))
    herm = max(np.linalg.norm(a - a.conj().T) for a in (matrix, ss.full(), choi))
    minimum = min(np.linalg.eigvalsh(state.full())[0] for state in (rho, ss))
    psi, phi = qt.bell_state("11"), qt.bell_state("00")
    return dict(
        backend="QuTiP piecewise Lindblad",
        direction=direction,
        total_time=t,
        period=period,
        rho_re=matrix.real.tolist(),
        rho_im=matrix.imag.tolist(),
        steady_re=ss.full().real.tolist(),
        steady_im=ss.full().imag.tolist(),
        metrics=dict(
            unconditional_trace=float(rho.tr().real),
            trace_error=float(trace_error),
            propagator_error=float(solved_error),
            hermiticity_error=float(herm),
            min_eigenvalue=float(minimum),
            choi_min_eigenvalue=float(cp_min),
            tp_error=float(tp_error),
            floquet_gap=gap,
            dissipative_gap=min(
                -max(v.real for v in s.liouvillian.eigenenergies() if v.real < -1e-12)
                for s in segments
                if s.jumps
            ),
            cptp=bool(
                max(trace_error, herm, tp_error, solved_error) < 1e-10 and min(cp_min, minimum) >= -1e-10
            ),
            fidelity_psi_minus=float(qt.expect(psi.proj(), rho)),
            fidelity_phi_plus=float(qt.expect(phi.proj(), rho)),
            steady_fidelity_psi_minus=float(qt.expect(psi.proj(), ss)),
            steady_fidelity_phi_plus=float(qt.expect(phi.proj(), ss)),
            steady_trace_distance=float(qt.tracedist(rho, ss)),
        ),
    )


def audit_chiral_bench(bench):
    fidelities, distances, audits = [], [], []
    for preparation in ("HV", "mixed"):
        pair = []
        for direction, target in (("CW", "psi_minus"), ("CCW", "phi_plus")):
            out = simulate_open_system_bench(bench, preparation, direction=direction)
            audits.append(out["metrics"])
            fidelities.extend([audits[-1]["fidelity_" + target], audits[-1]["steady_fidelity_" + target]])
            pair.append(np.asarray(out["rho_re"]) + 1j * np.asarray(out["rho_im"]))
        distances.append(np.linalg.norm(pair[0] - pair[1], ord="nuc") / 2)
    trace = min(m["unconditional_trace"] for m in audits)
    detection = math.prod(
        number(c.params.get("quantum_efficiency", 0.65), 0, 1)
        for c in bench.components
        if c.type == T.APD
    )
    return dict(
        dynamic_protocol_compiled=1.0,
        unconditional_trace=trace,
        unconditional_pair_success=detection * trace,
        min_bell_fidelity=min(fidelities),
        direction_trace_distance=float(min(distances)),
        cptp=float(all(m["cptp"] for m in audits)),
        max_trace_error=max(m["trace_error"] for m in audits),
        max_steady_trace_distance=max(m["steady_trace_distance"] for m in audits),
        liouvillian_gap=float(min(m["dissipative_gap"] for m in audits)),
        floquet_gap=min(m["floquet_gap"] for m in audits),
    )
