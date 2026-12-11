"""Frozen synthetic rehearsal. Run with python -m liangguang.discovery.tracks."""

import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import t as student_t

from liangguang.paths import check_output, data_dir, frozen_dirs
from liangguang.trajectories.store import atomic_write, _history_lock
from liangguang.core.types import BenchState, ComponentType as T
from liangguang.discovery.baselines import polar_baselines, phase_baselines, neutral_readout
from liangguang.discovery.inventory import default_assumed_lab_inventory, audit_bench_against_inventory
from liangguang.discovery.kernel import DiscoveryTaskContract, EVIDENCE, LIMIT, run_discovery_campaign
from liangguang.discovery.novelty import (
    AXES,
    digest,
    edges,
    effect_matrices,
    gaussian_coefficients,
    perturb_bench,
)
from liangguang.discovery.referee import evaluate_single_pass_phase_metrology
from liangguang.physics.engine import QuantumOpticsEngine
from liangguang.physics.jones import PAULI_X, PAULI_Y

N = 1200
EXPOSURE = 0.024
RHO = (0.0, 0.25, 0.5, 0.75, 0.95)
BATCH = {"calibration": 110, "selection": 210, "holdout": 310, "prediction": 410, "confirmation": 510}
STATES = np.vstack(
    (AXES, np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3), [0, 0, 0])
)
# Two nearby mixed states keep the finite-probe minimax bound nontrivial even for biased estimators.
EPS = 0.5 / np.sqrt(N)
STATES = np.vstack((STATES, [EPS, 0, 0], [-EPS, 0, 0]))
PHASE_GRID = np.linspace(-0.6, 0.6, 121)
OUT = Path(__file__).resolve().parents[2] / "data" / "benchmarks"


def rng(seed, stage, *keys):
    return np.random.default_rng(np.random.SeedSequence((seed, BATCH[stage], *keys)))


@lru_cache(maxsize=1024)
def instrument(serial):
    b = BenchState.model_validate_json(serial)
    ids, g = gaussian_coefficients(b)
    sim = QuantumOpticsEngine().simulate(b, deterministic_counts=True, full_precision=True)
    bg = {p.detector_id: p.pump_leakage_hz for p in sim.apds}
    dark = np.asarray([bg[i] + b.get_component(i).params.get("dark_count_hz", 150.0) for i in ids])
    dead = np.asarray([b.get_component(i).params.get("dead_time_ns", 50.0) for i in ids]) * 1e-9
    return ids, g, dark, dead


def settings(b):
    values = b.graph_metadata.get("exposure_schedule")
    if not values:
        return [b]
    result = []
    for setting in values:
        t = b.model_copy(deep=True)
        for k, v in setting.items():
            t.get_component(k).params["angle_deg"] = v
        result.append(t)
    return result


def detect(probs, background, dead, n, exposure, generator):
    # Known herald count, exclusive signal events + Poisson background using S1's APD live fraction.
    live = 1 / (1 + (n / exposure * probs + background) * dead)
    clicks = np.maximum(0, probs * live)
    remainder = 1 - clicks.sum(axis=-1, keepdims=True)
    if remainder.min() < -1e-8:
        raise ValueError("Nonphysical signal partition")
    partition = np.concatenate((clicks, np.maximum(remainder, 0)), axis=-1)
    partition /= partition.sum(axis=-1, keepdims=True)
    counts = generator.multinomial(n, partition)[..., :-1]
    return counts + generator.poisson(exposure * background * live)


def polar_counts(b, states, seed, stage, batch, mode):
    r = rng(seed, stage, batch)
    draw = int(r.integers(2**31))
    schedule = settings(b)
    channels = []
    for t in schedule:
        _, g, bg, dead = instrument(perturb_bench(t, mode, draw).model_dump_json())
        n = N // len(schedule)
        p = g[:, 0] + states @ g[:, 1:].T
        channels.append(detect(p, bg, dead, n, EXPOSURE / len(schedule), r) / n)
    return np.column_stack(channels)


@lru_cache(maxsize=128)
def polar_fit(serial, seed):
    b = BenchState.model_validate_json(serial)
    # Known input probes used only during calibration. Counts include backgrounds.
    training = np.tile(AXES, (16, 1))
    ys = [polar_counts(b, training, seed, "calibration", i, "independent") for i in range(3)]
    params = np.linalg.lstsq(
        np.column_stack((np.ones(len(training)), training)), np.mean(ys, axis=0), rcond=None
    )[0]
    return params[0], np.linalg.pinv(params[1:], rcond=0.035)


def reconstruct(counts_per_trial, calibration):
    offset, inverse = calibration
    s = (counts_per_trial - offset) @ inverse
    return s / np.maximum(1, np.linalg.norm(s, axis=1, keepdims=True))


def polar_loss(b, seed, stage, mode="independent", batches=8):
    calibration = polar_fit(b.model_dump_json(), seed)
    truth = np.repeat(STATES, 12, axis=0)
    errors = []
    for i in range(batches):
        readings = polar_counts(b, truth, seed, stage, i, mode)
        estimates = reconstruct(readings, calibration)
        errors.append(((estimates - truth) ** 2).sum(axis=1).reshape(len(STATES), -1).mean(axis=1))
    return {"mse": float(np.mean(errors, axis=0).max()), "batch_worst": [float(max(e)) for e in errors]}


def polar_probe(b, control, seed, action, sealed, inventory):
    stage = "prediction" if action == "seal" else "confirmation"
    common = polar_loss(b, seed, stage, "common")
    independent = polar_loss(b, seed, stage, "independent")
    diff = np.asarray(independent["batch_worst"]) - common["batch_worst"]
    if action == "seal":
        return seal("independent minus common worst-state squared error", diff, stage)
    estimate = float(diff.mean())
    # A throughput-only alternative is tested by matching each calibrated port's
    # unpolarized response to its independent-drift value before blind inversion.
    cal = polar_fit(b.model_dump_json(), seed)
    truth = np.repeat(STATES, 12, axis=0)
    matched = []
    for i in range(8):
        counts = polar_counts(b, truth, seed, stage, i, "common")
        zeros = np.zeros((128, 3))
        a = polar_counts(b, zeros, seed, stage, i, "common").mean(axis=0)
        z = polar_counts(b, zeros, seed, stage, i, "independent").mean(axis=0)
        est = reconstruct(counts * z / np.maximum(a, 1 / N), cal)
        matched.append(((est - truth) ** 2).sum(axis=1).reshape(len(STATES), -1).mean(axis=1))
    matched_gain = independent["mse"] - np.mean(matched, axis=0).max()
    return verify(
        sealed,
        estimate,
        stage,
        estimate * matched_gain > 0 and abs(matched_gain) > 0.001,
        gain_matched_delta=float(matched_gain),
    )


def seal(name, values, batch):
    mean = float(np.mean(values))
    radius = float(2.8 * np.std(values, ddof=1) + 1e-8)
    return dict(
        intervention=name,
        batch=batch,
        predicted_delta=mean,
        predicted_sign=int(np.sign(mean)),
        interval=[mean - radius, mean + radius],
    )


def verify(sealed, actual, batch, survives, **details):
    lo, hi = sealed["interval"]
    return dict(
        sealed_prediction=sealed,
        commitment=digest(sealed),
        batch=batch,
        observed_delta=float(actual),
        within_prediction=bool(
            lo <= actual <= hi and (lo <= 0 <= hi or actual * sealed["predicted_sign"] > 0)
        ),
        positive_survives_controls=bool(survives and actual * sealed["predicted_sign"] > 0),
        sign_confirmed=bool(np.sign(actual) == sealed["predicted_sign"]),
        **details,
    )


def phase_response(g, angles, phase, amplitudes):
    # Reference plane encodes diag(1,exp(i theta)) once. Nuisance channels follow encoding.
    h, v = amplitudes.T
    phi = angles + phase
    states = np.column_stack(
        ((h * h + v * v) / 2, (h * h - v * v) / 2, h * v * np.cos(phi), h * v * np.sin(phi))
    )
    return states @ g.T


def correlated_arm_pair(size, rho, generator):
    """Equal marginal laws and exactly matched sample RMS on a stratified random-phase ring."""
    angle = generator.permutation(size) * (2 * np.pi / size) + generator.uniform(0, 2 * np.pi)
    return np.column_stack((np.cos(angle), np.cos(angle - np.arccos(rho))))


def phase_trials(b, seed, stage, rho, batch, angles):
    _, g, bg, dead = instrument(b.model_dump_json())
    # Batch-correlated slow nuisance; each exposure sees the same pair on every arm comparison.
    r = rng(seed, stage, batch)

    phases = 0.17 * correlated_arm_pair(len(angles), rho, r)
    phase = phases[:, 1] - phases[:, 0]
    amp = np.sqrt(0.89 + 0.09 * correlated_arm_pair(len(angles), rho, r))
    p = phase_response(g, angles, phase, amp)
    return detect(p, bg, dead, N, EXPOSURE, r)


def read_ports(b, full):
    ids, g, _, _ = instrument(b.model_dump_json())
    if full:
        return np.arange(len(ids))
    # Find a physical tap: one arm ends at the switchable dump/monitor, the other
    # continues to a second splitter and two science APDs. Labels never choose the port.
    links = edges(b)
    taps = []
    for c in b.components:
        if c.type not in (T.PBS, T.BD):
            continue
        exits = [e for e in links if e.src_node == c.id]
        ends = []
        for e in exits:
            dest = b.get_component(e.dst_node)
            while dest.type in (T.HWP, T.QWP):
                out = [edge for edge in links if edge.src_node == dest.id]
                if len(out) != 1:
                    break
                dest = b.get_component(out[0].dst_node)
            ends.append(dest)
        if len(ends) == 2 and any(d.type in (T.PBS, T.BS, T.BD) for d in ends):
            taps.extend(d.id for d in ends if d.type == T.APD)
    if len(taps) != 1 or len(ids) != 3 or g[:, 0].min() < 1e-6:
        raise ValueError("No illuminated selective tap followed by a two-port analyzer")
    tap = ids.index(taps[0])
    if np.linalg.norm(g[tap, 1:]) < 0.05 * g[tap, 0]:
        raise ValueError("Rejected branch is polarization insensitive")
    return np.array([i for i in range(len(ids)) if i != tap])


@lru_cache(maxsize=256)
def phase_fit(serial, seed, rho):
    b = BenchState.model_validate_json(serial)
    angles = np.tile(np.linspace(-0.6, 0.6, 15), 12)
    obs = phase_trials(b, seed, "calibration", rho, 0, angles)
    basis = np.column_stack((np.ones(len(angles)), np.cos(angles), np.sin(angles)))
    coefficient = np.linalg.lstsq(basis, obs, rcond=None)[0]
    return np.column_stack((np.ones(len(PHASE_GRID)), np.cos(PHASE_GRID), np.sin(PHASE_GRID))) @ coefficient


def estimate_phase(counts, templates):
    # Blind minimum-deviance count estimator. No trial is removed, including all-zero records.
    mu = np.maximum(templates, 0.01)
    loss = mu.sum(axis=1)[None, :] - counts @ np.log(mu).T
    return PHASE_GRID[np.argmin(loss, axis=1)]


def phase_errors(b, seed, stage, rho, *, full):
    ports = read_ports(b, full)
    template = phase_fit(b.model_dump_json(), seed, rho)
    errors = []
    for i in range(8):
        truth = rng(seed, stage, i, 87).uniform(-0.5, 0.5, 48)
        counts = phase_trials(b, seed, stage, rho, i, truth)
        pred = estimate_phase(counts[:, ports], template[:, ports])
        errors.append(float(np.mean((pred - truth) ** 2)))
    return np.asarray(errors)


def phase_loss(b, seed, stage):
    full = b.graph_metadata.get("read_all_ports", False)
    ports = read_ports(b, full)
    ids = instrument(b.model_dump_json())[0]
    curves = [phase_errors(b, seed, stage, r, full=full).mean() for r in RHO]
    return dict(
        mse=float(np.mean(curves)),
        mse_by_rho=list(map(float, curves)),
        science_ports=[ids[i] for i in ports],
        dump_monitor_ports=[i for i in ids if i not in [ids[j] for j in ports]],
    )


def phase_probe(b, control, seed, action, sealed, inventory):
    stage = "prediction" if action == "seal" else "confirmation"
    is_control = b.graph_metadata.get("read_all_ports", False)
    ports = read_ports(b, is_control)
    _, g, _, _ = instrument(b.model_dump_json())
    _, gc, _, _ = instrument(control.model_dump_json())

    # Match incident-weighted throughput for EACH rho with the same arm nuisance and phase prior.
    def average_output(coeff, rho):
        angles = np.arange(256) * (2 * np.pi / 256)
        u, v = np.cos(angles), np.cos(angles - np.arccos(rho))
        # Independent phase and coupling nuisances. Integrate their known marginal distribution.
        coherence = np.mean(np.cos(0.17 * (u - v))) * np.mean(np.sqrt((0.89 + 0.09 * u) * (0.89 + 0.09 * v)))
        mean = 0.89 * coeff[:, 0] + np.sinc(0.5 / np.pi) * coherence * coeff[:, 2]
        return mean, coherence

    curve = []
    for r in RHO:
        energies, coherence = average_output(g, r)
        target = energies[ports].sum()
        neutral = target / average_output(gc, r)[0].sum()
        if not 0 < neutral <= 1 + 1e-10:
            raise ValueError("Unrealizable matched neutral transmission")
        selective = phase_errors(b, seed, stage, r, full=is_control)
        best = phase_errors(control, seed, stage, r, full=True)
        complete = phase_errors(b, seed, stage, r, full=True)
        if is_control:
            neutral_bench = control
            setting = None
        else:
            neutral_bench = neutral_readout(control)

            def residual(angle):
                neutral_bench.get_component("m2").params["phase_shift_deg"] = float(angle)
                coeff = instrument(neutral_bench.model_dump_json())[1]
                return float(average_output(coeff, r)[0].sum() - target)

            setting = brentq(residual, 0, 180, xtol=1e-8)
            if abs(residual(setting)) > 1e-8:
                raise ValueError("Neutral control calibration failed")
        atten = phase_errors(neutral_bench, seed, stage, r, full=True)
        if not audit_bench_against_inventory(neutral_bench, inventory)["passed"]:
            raise ValueError("Neutral control does not fit the common stock")
        # Explicit censoring null: seal the low-count cut on calibration exposures.
        ids = instrument(b.model_dump_json())[0]
        sampled = np.tile(np.linspace(-0.5, 0.5, 24), 8)
        calibration_counts = phase_trials(b, seed, "calibration", r, 9, sampled)
        cut = np.quantile(calibration_counts[:, ports].sum(axis=1), 0.25)
        kept = []
        rejected = []
        templates = phase_fit(b.model_dump_json(), seed, r)
        for i in range(8):
            theta = rng(seed, stage, i, 87).uniform(-0.5, 0.5, 48)
            counts = phase_trials(b, seed, stage, r, i, theta)[:, ports]
            errors = (estimate_phase(counts, templates[:, ports]) - theta) ** 2
            keep = counts.sum(axis=1) >= cut
            kept.extend(errors[keep])
            rejected.extend(errors[~keep])
        discard_null = dict(
            calibration_cut=float(cut),
            retained=len(kept),
            discarded=len(rejected),
            conditional_mse=float(np.mean(kept)) if kept else None,
            discarded_mse=float(np.mean(rejected)) if rejected else None,
            all_trial_mse=float(np.mean([*kept, *rejected])),
        )
        # Nuisance-averaged click POVM and its no-click complement, at theta=0.
        ops = effect_matrices(ids, g * np.array([0.89, 0.89, coherence, coherence]))
        cfi = evaluate_single_pass_phase_metrology(0.0, effects={ids[i]: ops[ids[i]] for i in ports})
        diff = best - selective
        radius = float(
            student_t.ppf(1 - 0.05 / (2 * len(RHO)), len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
        )
        curve.append(
            dict(
                rho=r,
                delta=float(diff.mean()),
                interval=seal("delta", diff, stage)["interval"],
                control_mse=float(best.mean()),
                candidate_mse=float(selective.mean()),
                paired_mean_interval=[float(diff.mean() - radius), float(diff.mean() + radius)],
                full_event_cfi_per_incident_photon=cfi["full_event_cfi_per_incident_photon"],
                record_censoring_null=discard_null,
                neutral_bench_sha256=digest(neutral_bench.evidence_snapshot()),
                mean_detected_signal_per_incident_by_port=dict(zip(ids, energies.tolist())),
                mean_unobserved_signal_probability=float(1 - target),
                expected_registered_signal_before_deadtime=N * target,
                neutral_transmission=neutral,
                neutral_mirror_angle_deg=setting,
                neutral_mse=float(atten.mean()),
                complete_mse=float(complete.mean()),
                retained_trials=8 * 48,
            )
        )
    delta = np.asarray([x["delta"] for x in curve])
    resolved = [
        (x["rho"], 1 if x["paired_mean_interval"][0] > 0 else -1)
        for x in curve
        if x["paired_mean_interval"][0] > 0 or x["paired_mean_interval"][1] < 0
    ]
    cross = [(a[0], z[0]) for a, z in zip(resolved, resolved[1:]) if a[1] != z[1]]
    if action == "seal":
        prediction = seal("control minus selective MSE vs arm correlation", delta, stage)
        prediction.update(
            curve=curve,
            advantage_region=[x["rho"] for x in curve if x["interval"][0] > 0],
            crossover=cross or "no_crossover_detected",
            direction=int(np.sign(delta[-1] - delta[0])),
        )
        return prediction
    ids = instrument(b.model_dump_json())[0]
    op = effect_matrices(ids, g)
    # Diagnostic conditional on the nominal instrument, before unobserved arm drift/background.
    diagnostic = {
        label: evaluate_single_pass_phase_metrology(0.0, effects=effects)[
            "full_event_cfi_per_incident_photon"
        ]
        for label, effects in (("selective", {ids[i]: op[ids[i]] for i in ports}), ("complete", op))
    }
    region = [x for x in curve if x["rho"] in sealed["advantage_region"]]
    result = verify(
        sealed,
        delta.mean(),
        stage,
        bool(region)
        and all(
            x["paired_mean_interval"][0] > 0.0005
            and x["candidate_mse"] < x["neutral_mse"]
            and x["complete_mse"] < x["control_mse"]
            and np.isclose(x["record_censoring_null"]["all_trial_mse"], x["candidate_mse"])
            for x in region
        ),
        curve=curve,
        cfi_per_incident_nominal=diagnostic,
        crossover=cross or "no_crossover_detected",
        record_discard_null="Replay identical trials, restore rejected port counts, keep every exposure",
        encoding="D at fixed H/V phase plate; single pass generator diag(0,1)",
    )
    result["within_prediction"] &= all(
        x["interval"][0] <= y["delta"] <= x["interval"][1] for x, y in zip(sealed["curve"], curve)
    )
    if region:
        # Scope a positive claim to its sealed subset. A crossing need not win on average.
        # Require the primary holdout AND the independent confirmation batch to support it.
        margins = [
            float(
                (
                    phase_errors(control, seed, "holdout", x["rho"], full=True)
                    - phase_errors(b, seed, "holdout", x["rho"], full=is_control)
                ).mean()
            )
            for x in region
        ]
        result["confirmed_region_margin"] = min(*margins, *(x["paired_mean_interval"][0] for x in region))
        result["claim_region"] = [x["rho"] for x in region]
    result["direction_confirmed"] = int(np.sign(delta[-1] - delta[0])) == sealed["direction"]
    result["crossover_confirmed"] = result["crossover"] == sealed["crossover"]
    result["within_prediction"] &= result["direction_confirmed"] and result["crossover_confirmed"]
    return result


def tune_baseline(name, base, index, seed):
    """Same number of finite search evaluations per baseline family as the atomic candidate budget."""
    b = base.model_copy(deep=True)
    r = np.random.default_rng(np.random.SeedSequence([seed, index]))
    plates = [c for c in b.components if c.type in (T.HWP, T.QWP)]
    if index % 2 and name in ("tetrahedron", "bd_walk"):
        # The common inventory permits direct APD readout as well as FC/SMF projection.
        b.components = [c for c in b.components if c.type not in (T.SMF, T.FC)]
    if name == "lossless_readout" and index >= 2:
        for c in b.components:
            if c.type != T.PPKTP:
                c.x += 1
        from liangguang.discovery.baselines import part

        b.components.append(part("pump_filter", T.DM, 1, 4))
    if name == "bd_walk" and index % 3:
        plates[0].type = T.QWP
    if name == "lossless_readout" and index % 2:
        b.components.remove(b.get_component("h"))
        plates = [b.get_component("q")]
    for c in plates:
        offset = 0 if index == 1 else r.normal(0, 2 if index < 5 else 12)
        c.params["angle_deg"] = (c.params.get("angle_deg", 0) + offset) % 180
        for setting in b.graph_metadata.get("exposure_schedule", []):
            setting[c.id] = (setting[c.id] + offset) % 180
    return b


def track1_drift_4port_polarimetry():
    return DiscoveryTaskContract(
        "track1_drift_4port_polarimetry",
        4,
        N,
        EXPOSURE,
        32,
        "APD singles and known herald count; fixed Bloch probes; worst mean squared Bloch-vector norm",
        polar_loss,
        float(EPS**2 * (1 - np.sqrt(1 - (1 - EPS**2) ** N)) / 2),
        "Two frozen antipodal mixed states at radius epsilon. Helstrom testing and N-copy fidelity bound every four-port MSE, allowing ideal QE and joint measurement.",
        polar_baselines,
        0.001,
        polar_probe,
        tune_baseline=tune_baseline,
    )


def track2a_correlated_drift_phase_sensing():
    return DiscoveryTaskContract(
        "track2a_correlated_drift_phase_sensing",
        3,
        N,
        EXPOSURE,
        32,
        "All heralded trials including no signal; fixed H/V encoding; resolved and merged port counts",
        phase_loss,
        float(0.5 / (N + 4 * np.pi**2)),
        "Uniform prior on [-0.5,0.5] dominates half the cos-squared prior. Van Trees with QFI <= 1 and prior FI 4 pi^2 bounds the average MSE.",
        phase_baselines,
        0.0005,
        phase_probe,
        True,
        tune_baseline,
    )


TRACKS = {
    factory.__name__: factory
    for factory in (track1_drift_4port_polarimetry, track2a_correlated_drift_phase_sensing)
}
REPORT_NAME = "v2_discovery_rehearsal"


def _rehearsal_summary(report, source):
    campaigns = []
    for run in report["campaigns"]:
        prediction = run["falsification_report"]["checks"]["signed_intervention"]
        best = run["best_candidate"]
        campaigns.append(
            dict(
                task_id=run["task_id"],
                seed=run["seed"][0],
                stop_reason=run["stop_reason"],
                candidate_mse=best["holdout"]["mse"] if best else None,
                baseline_mse=min(b["holdout"]["mse"] for b in run["strong_baselines"].values()),
                eval_count=run["eval_count"],
                pruned_count=sum(r["status"] == "pruned" for r in run["candidates_evaluated"]),
                intervention_passed=prediction["passed"],
                curve=[
                    {key: row[key] for key in ("rho", "delta", "neutral_mse", "complete_mse")}
                    for row in prediction.get("curve", [])
                ],
                crossover=prediction.get("crossover"),
            )
        )
    return dict(
        source=source, evidence_status=report["evidence_status"], scope=report["scope"], campaigns=campaigns
    )


def read_discovery_rehearsal(directory=None, *, summary=False):
    runs = Path(directory) if directory is not None else data_dir() / "benchmarks/runs"
    for root in (runs, *frozen_dirs()):
        path = root / f"{REPORT_NAME}.json"
        if path.is_file():
            report = json.loads(path.read_text(encoding="utf-8"))
            if summary:
                return _rehearsal_summary(report, "latest_run" if root == runs else "frozen")
            return report
    raise FileNotFoundError(REPORT_NAME)


def run_v2_offline_rehearsal(seeds=(42, 101), *, max_evals=32, output_dir=None, track="all"):
    if track != "all" and track not in TRACKS:
        raise ValueError(f"Unknown track {track}. Choose all or one of {', '.join(TRACKS)}")
    factories = TRACKS.values() if track == "all" else [TRACKS[track]]
    seeds = tuple(seeds)
    if not seeds or any(seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Supply distinct, nonnegative seeds")
    if output_dir is not None:
        out = check_output(output_dir)
    runs = [
        run_discovery_campaign(
            c(), default_assumed_lab_inventory(), seeds=(seed,), max_evals=max_evals
        ).model_dump()
        for seed in seeds
        for c in factories
    ]
    # Published equatorial mixture, using the Hermitian quadrature measurement at theta=0.
    # The S1 all-event referee must recover (2p-1)^2 for the two Fig. 2 mixtures.
    quadrature = {"R": (np.eye(2) + PAULI_Y) / 2, "L": (np.eye(2) - PAULI_Y) / 2}
    benchmark = []
    for p in (0.15, 0.75, 1.0):
        rho = (np.eye(2) + (2 * p - 1) * PAULI_X) / 2
        value = evaluate_single_pass_phase_metrology(0.0, input_state=rho, effects=quadrature)[
            "full_event_cfi_per_incident_photon"
        ]
        benchmark.append(dict(p=p, reference=(2 * p - 1) ** 2, recomputed=value))
    report = dict(
        evidence_status=EVIDENCE,
        scope=LIMIT,
        seeds=list(seeds),
        batch_domains=BATCH,
        campaigns=runs,
        ideal_four_port_reference=dict(
            incident_trials=N,
            unbiased_tetrahedron_worst_mse=9 / N,
            basis="Linear tetrahedral inverse returns 3 n_k per click; trace covariance = (9-|s|^2)/N. Ideal design reference only.",
        ),
        literature_control=dict(
            source="https://arxiv.org/html/2607.23978v1",
            observable="Ideal Hermitian phase-quadrature CFI for the Fig. 2 equatorial mixtures, Eqs. 2 and 14.",
            results=benchmark,
        ),
        catalog_sources=dict(
            tetrahedron="https://arxiv.org/abs/1501.05540",
            binary_analyzer="https://arxiv.org/abs/0712.2665",
            bd_walk="https://arxiv.org/abs/1410.2407",
            balanced_mzi="Equal-arm two-cube quadrature / bright-fringe reference",
        ),
        protocol=dict(
            assumed_heralds=N,
            exposure_s=EXPOSURE,
            polar_test_stokes=STATES.tolist(),
            calibration="Polarimetry: 3 groups of 96 labeled exposures. Phase: 180 calibration exposures per rho.",
            phase_prior_rad=[-0.5, 0.5],
            phase_batch="8 independent batches of 48 exposures per rho",
            coincidence="Known heralded trials; Gaussian port probabilities, calibrated QE, APD backgrounds and dead time.",
            cfi="Optical single-photon events including missed photons, excluding independent APD background; blind MSE includes backgrounds.",
            noise="Plate zero / retardance SD 2 / 1.2 degrees; fiber offset SD 0.5 um; detector log-gain SD 0.015. Phase arms use 0.17 rad amplitude and intensity transmission 0.89 +/- 0.09.",
            optimization="One instrument per family selected on mean calibration-domain risk over the five correlations. Fixed readout during holdout.",
            evidence_intervals="Forecast bands are empirical mean +/- 2.8 batch SD. Crossover needs opposite signs resolved by Bonferroni-adjusted paired t intervals.",
        ),
    )
    if output_dir is not None:
        payload = serialize(report)
        lines = [
            "# 双赛道离线盲演练" if track == "all" else f"# 离线盲演练 · {track}",
            "",
            EVIDENCE,
            "",
            LIMIT,
            "",
            f"每次曝光 {EXPOSURE} 秒，以 {N} 个已知入射试次为通量参考。每个候选只用标定计数拟合重建器，搜索和封存预测各用独立批次，最终 MSE 来自留出批次。",
            "",
            f"理想四面体四端口线性反演的最坏 MSE 为 {9 / N:.5f}。两条赛道均按有限搜索预算选择对照，停止门槛和理论界见 JSON。",
            "",
            "按 Huang 等的混态参数 p = 0.15、0.75 重算理想正交相位读出的全事件 CFI，分别为 0.49、0.25，纯态极限为 1。[Huang 等，式 2 和式 14](https://arxiv.org/html/2607.23978v1)",
            "",
            f"JSON SHA-256 `{hashlib.sha256(payload).hexdigest()}`",
        ]
        for run in runs:
            lines.extend(
                [
                    "",
                    f"## {run['task_id']} · seed {run['seed'][0]}",
                    "",
                    f"停止原因 `{run['stop_reason']}`。原子候选 {run['eval_count']} 个。",
                    "",
                    "| 已知对照 | 留出 MSE |",
                    "|---|---:|",
                ]
            )
            for name, v in run["strong_baselines"].items():
                lines.append(f"| {name} | {v['holdout']['mse']:.6g} |")
            if run["best_candidate"]:
                lines.extend(["", f"冻结候选的留出 MSE 为 {run['best_candidate']['holdout']['mse']:.6g}。"])
            test = run["falsification_report"]["checks"]["signed_intervention"]
            measured = test["observed_delta"]
            observed = f"{measured:.6g}" if measured is not None else test["failure_reason"]
            lines.extend(
                [
                    "",
                    f"干预差值预测区间 {test['sealed_prediction']['interval']}，留出值 {observed}。",
                ]
            )
            lines.append(f"带符号预言检验{'通过' if test['passed'] else '未通过'}。")
            if "curve" in test:
                lines.extend(["", "| ρ | Δ | 中性衰减 MSE | 完整收集 MSE |", "|---:|---:|---:|---:|"])
                for row in test["curve"]:
                    lines.append(
                        f"| {row['rho']} | {row['delta']:.6g} | {row['neutral_mse']:.6g} | {row['complete_mse']:.6g} |"
                    )
                lines.extend(["", str(test["crossover"])])
            lines.extend(["", f"复跑命令 `{run['replay_command']}`。"])
        with _history_lock(out / REPORT_NAME):
            atomic_write(out / f"{REPORT_NAME}.md", "\n".join(lines) + "\n")
            atomic_write(out / f"{REPORT_NAME}.json", payload.decode())
    return report


def serialize(report):
    return (json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", choices=TRACKS)
    parser.add_argument("--seeds", default="42,101")
    parser.add_argument("--max-evals", type=int, default=32)
    parser.add_argument("--output-dir", type=Path, default=data_dir() / "benchmarks/runs")
    args = parser.parse_args()
    seeds = tuple(map(int, args.seeds.split(",")))
    if args.track:
        campaign = run_discovery_campaign(
            TRACKS[args.track](), default_assumed_lab_inventory(), seeds=seeds, max_evals=args.max_evals
        )
        print(serialize(campaign.model_dump()).decode(), end="")
    else:
        run_v2_offline_rehearsal(seeds, max_evals=args.max_evals, output_dir=args.output_dir)
