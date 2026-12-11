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

    if spec.family in ("multiphoton_hom", "oam_walk"):
        try:
            return _bench_physics(spec, bench, limits, metrics)
        except ValueError:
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


def _bench_physics(spec, bench, limits, metrics):
    if spec.family == "oam_walk":
        from liangguang.physics.oam_bench import simulate_oam_bench

        result = simulate_oam_bench(bench)
        probs = {str(row["l"]): row["prob"] for row in result["distribution"]}
        target = spec.oam_distribution
        metrics.update(
            tvd=sum(abs(probs.get(k, 0) - target.get(k, 0)) for k in probs.keys() | target.keys()) / 2,
            throughput=result["metrics"]["detected_power"],
            qplates=result["metrics"]["qplates"],
        )
        return (
            result["metrics"]["qplates"] > 0
            and metrics["tvd"] <= limits["tvd_max"]
            and metrics["throughput"] >= limits["min_throughput"]
        )
    from liangguang.physics.multiphoton_bench import simulate_multiphoton_bench

    source = devices(bench, T.PPKTP)[0]
    if source.params.get("input_modes", [0, 1]) not in ([0, 1], [1, 0]):
        return False
    baseline = simulate_multiphoton_bench(bench, 2)["metrics"]
    visibility = baseline["hom_visibility"]
    metrics["throughput"] = baseline["full_detection_probability"]
    if (
        metrics["throughput"] < limits["min_throughput"]
        or visibility is None
        or visibility <= limits["min_visibility"]
        or baseline["delay_fs"] is None
    ):
        return False
    metrics.update(hom_visibility=visibility, coincidence_probability=baseline["coincidence_probability"])
    for mirror in devices(bench, T.MIRROR):
        shifted = bench.model_copy(deep=True)
        params = shifted.get_component(mirror.id).params
        params["stage_offset_mm"] = params.get("stage_offset_mm", 0) + 1
        control = simulate_multiphoton_bench(shifted, 2)["metrics"]
        if (
            control["indistinguishability"] < 0.01
            and control["coincidence_probability"] is not None
            and control["full_detection_probability"] >= limits["min_throughput"]
            and abs(control["coincidence_probability"] - 0.5) < limits["classical_tolerance"]
        ):
            metrics["shifted_coincidence_probability"] = control["coincidence_probability"]
            return True
    return False
