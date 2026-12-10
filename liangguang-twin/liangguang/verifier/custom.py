"""Terminal measurements for public single-photon design contracts."""

import numpy as np

from liangguang.core.types import ComponentType as T
from liangguang.physics.jones import bloch_to_rho, jones_to_stokes, state_vector, uhlmann_fidelity
from liangguang.physics.optical_path import coherence_length_um
from .frontier import _fringe_test, _identity_calibration, _prob, devices


def evaluate_custom(task, bench, engine, rng, metrics, layout):
    spec = task.design_spec
    limits = task.spec.target_metadata["thresholds"]
    detectors = devices(bench, T.APD)
    source = devices(bench, T.PPKTP)[0]
    routes = layout["metrics"].get("routes", [])
    reachable = {source.id}
    for _ in bench.components:
        connected = {e["dst_node"] for e in routes if e["src_node"] in reachable}
        if connected <= reachable:
            break
        reachable.update(connected)
    if any(d.id not in reachable for d in detectors):
        return False

    if spec.family == "target_state":
        sim = engine.simulate(bench, deterministic_counts=True)
        rho = np.array(sim.single_qubit_rho_re) + 1j * np.array(sim.single_qubit_rho_im)
        metrics.update(
            fidelity=uhlmann_fidelity(rho, bloch_to_rho(*spec.bloch)),
            throughput=0.65 * sim.total_detected_prob,
        )
        passed = metrics["fidelity"] >= limits["min_fidelity"]
    elif spec.family == "target_distribution":
        errors, flux = [], []
        for pol, target in spec.distributions.items():
            if len(target) != len(detectors):
                return False
            s = jones_to_stokes(state_vector(pol))
            source.hidden_params["hidden_bloch"] = [s.s1, s.s2, s.s3]
            p = _prob(engine, bench)
            flux.append(p.sum())
            errors.append(abs(p / max(1e-15, p.sum()) - target))
        metrics.update(
            tvd=max(e.sum() / 2 for e in errors),
            max_prob_err=float(np.max(errors)),
            throughput=0.65 * min(flux),
        )
        passed = metrics["tvd"] <= limits["tvd_max"] and metrics["max_prob_err"] <= limits["max_prob_err"]
    else:
        probes = rng.normal(size=(6, 2)) + 1j * rng.normal(size=(6, 2))
        probes /= np.linalg.norm(probes, axis=1)[:, None]
        if spec.family == "target_povm":
            if len(detectors) != len(spec.effects):
                return False
            paths = {}
            engine.simulate(bench, path_trace=paths, deterministic_counts=True)
            total = sum(
                (engine._port_effect(p) for p in paths["arrivals"].values()), np.zeros((2, 2), complex)
            )
            eta = float(total.trace().real / 2)
            if eta <= 0:
                return False
            effects = [e.array() for e in spec.effects]
            errors = []
            for ket in [*(state_vector(k) for k in "HVDARL"), *probes]:
                s = jones_to_stokes(ket)
                source.hidden_params["hidden_bloch"] = [s.s1, s.s2, s.s3]
                expected = [np.vdot(ket, e @ ket).real for e in effects]
                errors.append(abs(_prob(engine, bench) / eta - expected))
            metrics.update(
                max_prob_err=float(np.max(errors)),
                completeness_residual=float(np.linalg.norm(total / eta - np.eye(2), 2)),
                throughput=0.65 * np.linalg.eigvalsh(total)[0],
            )
            passed = (
                metrics["max_prob_err"] <= limits["max_prob_err"]
                and metrics["completeness_residual"] <= limits["completeness_residual"]
            )
        else:
            return _transfer(bench, engine, rng, metrics, layout, spec, limits, probes)
    return passed and metrics["throughput"] >= limits["min_throughput"]


def _transfer(bench, engine, rng, metrics, layout, spec, limits, probes):
    matrix = spec.matrix.array()
    detectors = devices(bench, T.APD)
    if len(detectors) != (2 if spec.interferometric else 1):
        return False
    port = detectors[0].id
    measurement = bench
    eta = 1.0
    opl = layout["opl_summary"]
    if spec.interferometric:
        filters = devices(bench, T.IF)
        lc = coherence_length_um(810, filters[0].params.get("fwhm_nm", 3) if filters else 30)
        metrics["opl_matched"] = float("reference_id" in opl and opl["delta_opl_um"] < lc)
        if not metrics["opl_matched"]:
            return False
        # Collect the isolated evolution arm immediately before recombination.
        # A common polarization rotation on both arms cancels in a fringe.
        port = opl["recombiner_id"]
        measurement = bench.model_copy(deep=True)
        measurement.get_component(port).type = T.APD
        measurement.get_component(opl["reference_id"]).params["transmission"] = 0.0
        calibration = _identity_calibration(measurement, opl)
        paths = {}
        engine.simulate(calibration, deterministic_counts=True, path_trace=paths)
        packets = paths["arrivals"].get(port, [])
        if not packets:
            return False
        eta = engine._port_effect(packets).trace().real / 2
        if eta <= 0:
            return False
    paths = {}
    engine.simulate(measurement, deterministic_counts=True, path_trace=paths)
    packets = paths["arrivals"].get(port, [])
    errors, flux = [], []
    for ket in [*(state_vector(k) for k in "HVDARL"), *probes]:
        rho = np.outer(ket, ket.conj())
        actual, _, _ = engine._combine_detector_packets(packets, rho)
        expected = matrix @ ket
        errors.append(np.linalg.norm(actual / eta - np.outer(expected, expected.conj()), ord="nuc"))
        flux.append(actual.trace().real)
    # H and V average to the maximally mixed input for any linear channel.
    metrics.update(transfer_error=float(max(errors)), throughput=0.65 * np.mean(flux[:2]))
    tolerance = limits["transfer_error"] * max(1e-10, np.linalg.norm(matrix, 2) ** 2)
    if metrics["transfer_error"] > tolerance or metrics["throughput"] < limits["min_throughput"]:
        return False
    return not spec.interferometric or _fringe_test(
        bench, engine, rng, metrics, opl, matrix, probes=[(None, k) for k in probes]
    )
