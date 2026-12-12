"""Gaussian optics with [x,p]=2i and vacuum covariance I; interleaved (x,p) mode order."""

from graphlib import TopologicalSorter
from math import cos, radians, sin, sqrt

import numpy as np
from scipy.linalg import block_diag

from liangguang.core.catalog import COMPONENT_CATALOG
from liangguang.core.optical_graph import bench_to_optical_graph
from liangguang.core.types import ComponentType as T, SimulationResult
from .bench_network import integer, number, power_transmission


def rotation(angle_deg):
    theta = radians(number(angle_deg))
    return np.array([[cos(theta), -sin(theta)], [sin(theta), cos(theta)]])


def omega(n):
    return np.kron(np.eye(n), [[0, 1], [-1, 0]])


def check_uncertainty(cov):
    cov = np.asarray(cov, dtype=float)
    if (
        cov.ndim != 2
        or cov.shape[0] != cov.shape[1]
        or not len(cov)
        or len(cov) % 2
        or not np.isfinite(cov).all()
        or not np.allclose(cov, cov.T, atol=1e-12, rtol=0)
    ):
        raise ValueError("Expected a finite symmetric quadrature covariance")
    minimum = float(np.linalg.eigvalsh(cov + 1j * omega(len(cov) // 2))[0])
    if minimum < -1e-9:
        raise ValueError("Covariance violates Heisenberg uncertainty")
    return minimum


def homodyne_frame(bench, cv, detector_ids=("alice", "bob")):
    """Return the measured two-mode covariance in the actual local oscillator frames."""
    indices, frames = [], []
    for name in detector_ids:
        mode = cv["detectors"][name]["mode"]
        indices.extend((2 * mode, 2 * mode + 1))
        frames.append(
            rotation(bench.get_component(name).params.get("lo_phase_deg", 0)).T
        )
    frame = block_diag(*frames)
    return frame @ np.array(cv["covariance"])[np.ix_(indices, indices)] @ frame.T


def epr_metrics(cov):
    check_uncertainty(cov)
    cov = np.asarray(cov, dtype=float)
    if cov.shape != (4, 4):
        raise ValueError("EPR diagnostics require two modes")
    x, p = np.array([1, 0, -1, 0]), np.array([0, 1, 0, 1])
    raw = x @ cov @ x + p @ cov @ p
    conditional = [cov[i, i] - cov[i, i + 2] ** 2 / cov[i + 2, i + 2] for i in (0, 1)]
    pt = np.diag([1, 1, 1, -1])
    nu = min(abs(np.linalg.eigvals(1j * omega(2) @ pt @ cov @ pt)))
    return dict(
        duan_simon_raw=float(raw),
        duan_simon_normalized=float(raw / 2),
        reid_product=float(np.prod(conditional)),
        log_negativity=max(0.0, float(-np.log2(nu))),
    )


def squeezed_mzi_qfi(alpha, r):
    """Ideal phase-matched coherent and squeezed-vacuum inputs in separate MZI ports."""
    nc, ns = abs(alpha) ** 2, np.sinh(r) ** 2
    return dict(qfi=float(nc * np.exp(2 * r) + ns), sql=float(nc + ns))


def wigner_ellipse(mean, cov):
    """One-standard-deviation contour of the optical marginal Wigner function."""
    vals, axes = np.linalg.eigh(cov)
    return dict(
        center_x=float(mean[0]),
        center_p=float(mean[1]),
        semi_a=sqrt(vals[1]),
        semi_b=sqrt(vals[0]),
        angle_deg=float(np.rad2deg(np.arctan2(*axes[::-1, 1])) % 180),
    )


def compile_and_simulate_cv_bench(bench, seed=42):
    graph = bench_to_optical_graph(bench)
    nodes = {c.id: c for c in bench.components}
    if len(nodes) != len(bench.components):
        raise ValueError("Duplicate component ID")
    if len({(c.x, c.y, c.z) for c in bench.components}) != len(nodes):
        raise ValueError("Overlapping Gaussian components")
    inputs = {k: {} for k in nodes}
    order = TopologicalSorter()
    for nid in nodes:
        order.add(nid)
    for edge in graph.edges:
        wire = edge.src_node, edge.src_port
        if inputs[edge.dst_node].setdefault(edge.dst_port, wire) != wire:
            raise ValueError("Ambiguous Gaussian input port")
        order.add(edge.dst_node, edge.src_node)
    cov, mean = np.empty((0, 0)), np.empty(0)
    wires, detectors, measurements, labels, references = {}, {}, [], [], {}
    interferometers = {}

    def allocate(label):
        nonlocal cov, mean
        mode = len(mean) // 2
        cov = block_diag(cov, np.eye(2))
        mean = np.r_[mean, 0.0, 0.0]
        labels.append(label)
        return mode

    def transform(ids, s, eta):
        # Only the selected diagonal block receives independent vacuum noise.
        cov[ids, :] = sqrt(eta) * s @ cov[ids, :]
        cov[:, ids] = sqrt(eta) * cov[:, ids] @ s.T
        cov[np.ix_(ids, ids)] += (1 - eta) * np.eye(len(ids))
        mean[ids] = sqrt(eta) * s @ mean[ids]

    for nid in order.static_order():
        c = nodes[nid]
        p = COMPONENT_CATALOG[c.type].default_params | c.params
        ins = {k: wires[v] for k, v in inputs[nid].items()}
        if c.type == T.PPKTP and p.get("source_kind") in ("wcs", "tmsv"):
            # These source families also have exact Gaussian representations.
            prepared = COMPONENT_CATALOG[T.SQUEEZER].default_params.copy()
            if p["source_kind"] == "wcs":
                alpha = sqrt(number(p["mu"], 0)) * np.exp(
                    1j * radians(number(p.get("phase_deg", 0)))
                )
                prepared.update(
                    squeeze_mode="single",
                    squeezing_db=0,
                    displacement_re=alpha.real,
                    displacement_im=alpha.imag,
                )
            else:
                r = number(p["r"], 0)
                if "p" in p:
                    pair_prob = number(p["p"], 0, 1)
                    if pair_prob == 1:
                        raise ValueError("TMSV pair parameter must be below one")
                    r = np.arctanh(sqrt(pair_prob))
                prepared.update(
                    squeeze_mode="two_mode", squeezing_db=20 * r / np.log(10)
                )
            p = prepared
        elif c.type == T.PPKTP:
            raise ValueError(
                "Gaussian homodyne simulation requires a Gaussian input state"
            )
        if c.type in (T.SQUEEZER, T.PPKTP):
            r = number(p["squeezing_db"], 0) * np.log(10) / 20
            rot = rotation(p["squeeze_angle_deg"])
            if p["squeeze_mode"] not in ("single", "two_mode"):
                raise ValueError("Unknown squeezer mode")
            pair = p["squeeze_mode"] == "two_mode"
            m = allocate(nid + "/signal")
            wires[nid, "signal"] = m
            if pair:
                wires[nid, "idler"] = allocate(nid + "/idler")
                cross = rot @ np.diag([1.0, -1.0]) @ rot.T * np.sinh(2 * r)
                local = np.eye(2) * np.cosh(2 * r)
                initial = np.block([[local, cross], [cross, local]])
            else:
                initial = rot @ np.diag(np.exp([-2 * r, 2 * r])) @ rot.T
            cov[2 * m :, 2 * m :] = (1 + 2 * number(p["thermal_n"], 0)) * initial
            alpha = complex(number(p["displacement_re"]), number(p["displacement_im"]))
            mean[2 * m : 2 * m + 2] = [2 * alpha.real, 2 * alpha.imag]
            references[nid] = squeezed_mzi_qfi(alpha, r)
        elif c.type == T.BS:
            a, b = [
                ins[key] if key in ins else allocate(nid + "/" + key)
                for key in ("in_a", "in_b")
            ]
            R = number(p["reflectivity"], 0, 1)
            t, s = sqrt(1 - R), sqrt(R)
            transform(
                [2 * a, 2 * a + 1, 2 * b, 2 * b + 1],
                np.kron([[t, -s], [s, t]], np.eye(2)),
                1 - number(p["transmission_loss"], 0, 1),
            )
            # For pure probes, F_Q = 4 Var[(n_a-n_b)/2] for differential phase
            # encoding immediately after this splitter. Gaussian fourth moments
            # express the number-difference variance in the (x,p) covariance.
            ids = [2 * a, 2 * a + 1, 2 * b, 2 * b + 1]
            block = cov[np.ix_(ids, ids)]
            if abs(np.linalg.det(block) - 1) < 1e-10:
                sign = np.diag([1.0, 1.0, -1.0, -1.0])
                wd = sign @ mean[ids]
                wc = sign @ block
                qfi = (np.trace(wc @ wc) - 4) / 8 + wd @ block @ wd / 4
                photons = (np.trace(block) + mean[ids] @ mean[ids] - 4) / 4
                interferometers[nid] = dict(qfi=float(qfi), sql=float(photons))
            wires[nid, "t"], wires[nid, "r"] = a, b
        else:
            m = ins.get("in")
            if m is None:
                m = allocate(nid + "/vacuum")
            ids = [2 * m, 2 * m + 1]
            if c.type == T.HOMODYNE:
                transform(ids, np.eye(2), number(p["quantum_efficiency"], 0, 1))
                measurements.append((nid, m, p))
            elif c.type in (
                T.MIRROR,
                T.DELAY_LINE,
                T.EOM,
                T.IF,
                T.SMF,
                T.FC,
                T.LENS,
                T.HWP,
                T.QWP,
            ):
                phase = (
                    p.get("phase_deg", p.get("phase_shift_deg", 0))
                    if c.type in (T.MIRROR, T.DELAY_LINE, T.EOM)
                    else 0
                )
                optics = c.model_copy(update={"params": p})
                eta = power_transmission(optics)
                if "transmission" in c.params:
                    eta = number(c.params["transmission"], 0, 1)
                elif c.type == T.DELAY_LINE and "loss_db" in c.params:
                    eta = 10 ** (-number(p["loss_db"], 0) / 10)
                transform(ids, rotation(phase), eta)
                wires[nid, "out"] = m
            else:
                raise ValueError(f"Unsupported Gaussian component {c.type.value}")
    minimum = check_uncertainty(cov)
    if measurements:
        projection = np.zeros((len(measurements), len(mean)))
        electronic = []
        sizes = []
        for j, (nid, m, p) in enumerate(measurements):
            projection[j, 2 * m : 2 * m + 2] = rotation(p["lo_phase_deg"])[:, 0]
            noise_db = p["electronic_noise_db"]
            electronic.append(
                0
                if noise_db is None or noise_db == -np.inf
                else 10 ** (number(noise_db) / 10)
            )
            sizes.append(integer(p["n_samples"], 0, 1000000))
        means = projection @ mean
        measured = projection @ cov @ projection.T + np.diag(electronic)
        samples = np.random.default_rng(seed).multivariate_normal(
            means, measured, size=max(sizes)
        )
        for j, (nid, m, p) in enumerate(measurements):
            selection = slice(2 * m, 2 * m + 2)
            data = samples[: sizes[j], j]
            counts, edges = np.histogram(data, bins=32)
            detectors[nid] = dict(
                mode=m,
                mean=float(means[j]),
                variance=float(measured[j, j]),
                variance_db=float(10 * np.log10(measured[j, j])),
                squeezing_db=float(-10 * np.log10(measured[j, j])),
                samples=data.tolist(),
                histogram=dict(counts=counts.tolist(), edges=edges.tolist()),
                wigner_ellipse=wigner_ellipse(
                    mean[selection], cov[selection, selection]
                ),
            )
    modes = [m for _, m, _ in measurements] or list(range(len(mean) // 2))
    cv = dict(
        hbar=2,
        mode_labels=labels,
        covariance=cov.tolist(),
        displacement=mean.tolist(),
        detectors=detectors,
        ideal_mzi_reference=references,
        differential_phase_qfi=interferometers,
        min_uncertainty_eigenvalue=minimum,
    )
    if len(modes) == 2:
        indices = [2 * m + i for m in modes for i in (0, 1)]
        cv["epr"] = epr_metrics(cov[np.ix_(indices, indices)])
        if len(measurements) == 2:
            frame = homodyne_frame(bench, cv, tuple(detectors))
            cv["epr_at_lo"] = epr_metrics(frame)
            cv["covariance_at_lo"] = frame.tolist()
    return SimulationResult(
        active_dofs=["path_2d", "cv_quadrature"],
        energy_conserved=True,
        multidof=dict(cv=cv, simulation_available=True),
    )
