"""Private acquisition model. Public readings contain counts and blind estimator errors only."""

from functools import lru_cache

import numpy as np
from scipy.optimize import brentq

from liangguang.core.types import BenchState, ComponentType as T
from liangguang.discovery.baselines import (
    balanced_mzi,
    neutral_readout,
    phase_baselines,
    polar_baselines,
)
from liangguang.discovery.ledger import build_photon_ledger
from liangguang.discovery.novelty import (
    effect_matrices,
    gaussian_coefficients,
    perturb_bench,
)
from liangguang.discovery.referee import evaluate_single_pass_phase_metrology
from liangguang.discovery.tracks import (
    PHASE_GRID,
    correlated_arm_pair,
    estimate_phase,
    read_ports,
    settings,
)
from liangguang.physics.engine import QuantumOpticsEngine

POLAR = "arena_drift_polarimetry"
PHASE = "arena_correlated_phase_sensing"
SANDBOX = "arena_open_optical_sandbox"
ORIGIN = "synthetic_hidden_bench"
BANDS = ("low", "middle", "high")
INTERVENTIONS = (
    "common_vs_independent_drift",
    "block_arm",
    "shift_path_delay_mm",
    "read_discarded_port",
    "misalign_coupler_um",
)
ENGINE = QuantumOpticsEngine()


def snapshot(bench):
    return bench.evidence_snapshot(
        mode="json", exclude={"components": {"__all__": {"hidden_params"}}}
    )


@lru_cache(maxsize=256)
def nominal(serial):
    bench = BenchState.model_validate_json(serial)
    names, g = gaussian_coefficients(bench)
    ledger = build_photon_ledger(
        bench,
        ENGINE,
        incident_trials=1200,
        integration_time_s=0.024,
        optical_model="gaussian_3d",
    )
    bg = np.array(
        [ledger.ports[k].dark_count_hz + ledger.ports[k].pump_leakage_hz for k in names]
    )
    dead = np.array([ledger.ports[k].dead_time_ns * 1e-9 for k in names])
    return names, g, bg, dead


def controls(arena, bench=None):
    if arena == POLAR:
        return polar_baselines()
    if arena == SANDBOX:
        mzi = balanced_mzi()
        direct = mzi.model_copy(deep=True)
        direct.components = [c for c in direct.components if c.id in ("src", "a")]
        direct.get_component("a").y = direct.get_component("src").y
        return {"balanced_mzi": mzi, "direct_collection": direct}
    base = phase_baselines()
    neutral = neutral_readout(base["lossless_readout"])
    if bench is not None:
        full = bench.graph_metadata.get("read_all_ports", False)
        idx = read_ports(bench, full)
        g = nominal(bench.model_dump_json())[1][idx]
        target = (g[:, 0] + np.sinc(0.5 / np.pi) * g[:, 2]).sum()

        def mismatch(angle):
            neutral.get_component("m2").params["phase_shift_deg"] = float(angle)
            c = gaussian_coefficients(neutral)[1]
            return (c[:, 0] + np.sinc(0.5 / np.pi) * c[:, 2]).sum() - target

        if mismatch(0) * mismatch(180) < 0:
            mismatch(brentq(mismatch, 0, 180))
        else:
            mismatch(min((0, 180), key=lambda x: abs(mismatch(x))))
        complete = bench.model_copy(deep=True)
        complete.graph_metadata["read_all_ports"] = True
        base["complete_collection"] = complete
    base["neutral_attenuation"] = neutral
    return base


def phase_fi(bench, full=False):
    ids, g, _, _ = nominal(bench.model_dump_json())
    indices = read_ports(
        bench, full or bench.graph_metadata.get("read_all_ports", False)
    )
    effects = effect_matrices([ids[i] for i in indices], g[indices])
    result = evaluate_single_pass_phase_metrology(0.0, effects=effects)
    return result["full_event_cfi_per_incident_photon"]


def modified(bench, intervention):
    b = bench.model_copy(deep=True)
    kind = intervention.get("intervention_type")
    if kind in (None, "common_vs_independent_drift", "read_discarded_port"):
        return b
    node = b.get_component(intervention.get("component_id", ""))
    if node is None:
        raise ValueError("Supply component_id of the arm mirror, optic or coupler")
    if kind == "block_arm" and node.type not in (T.PPKTP, T.APD):
        node.type, node.id, node.params = T.APD, "__beam_stop", {}
    elif kind == "shift_path_delay_mm" and node.type == T.MIRROR:
        node.params["stage_offset_mm"] = node.params.get(
            "stage_offset_mm", 0
        ) + intervention["value"] / np.sqrt(2)
    elif kind == "misalign_coupler_um" and node.type == T.FC:
        node.params["align_x_um"] = (
            node.params.get("align_x_um", 0) + intervention["value"]
        )
    else:
        raise ValueError("Intervention needs a compatible optic on the selected arm")
    return b


def acquire(
    arena, bench, trials, rebuild, shot_seed, *, intervention=None, band="middle"
):
    """Six blind probes, same herald census for every design. Fit only to nominal response."""
    intervention = intervention or {}
    kind = intervention.get("intervention_type")
    if kind == "read_discarded_port" and (
        arena != PHASE or bench.graph_metadata.get("read_all_ports")
    ):
        raise ValueError("Select a phase instrument with a physical discarded port")
    world = np.random.default_rng(rebuild)
    shots = np.random.default_rng(shot_seed)
    mounting = int(world.integers(2**31))
    phase = arena == PHASE
    truth = world.uniform(-0.5, 0.5, 6)
    if phase:
        rho = world.uniform(
            *((0.0, 0.28), (0.36, 0.65), (0.72, 0.98))[BANDS.index(band)]
        )
        drift = 0.17 * correlated_arm_pair(6, rho, world)
        angles = truth + drift[:, 1] - drift[:, 0]
        states = np.column_stack((np.zeros(6), np.cos(angles), np.sin(angles)))
    else:
        states = world.normal(size=(6, 3))
        states /= np.linalg.norm(states, axis=1, keepdims=True)
    views = settings(bench)
    n_cells = 6 * len(views)
    if trials < n_cells:
        raise ValueError(f"Need at least {n_cells} incident trials")
    census = np.full(n_cells, trials // n_cells)
    census[: trials % n_cells] += 1
    counts, response, signals = [], [], []
    for j, setting in enumerate(views):
        ids, g, bg, dead = nominal(setting.model_dump_json())
        b = modified(setting, intervention)
        b = perturb_bench(
            b,
            "common" if kind == "common_vs_independent_drift" else "independent",
            mounting,
        )
        source = next(c for c in b.components if c.type == T.PPKTP)
        n = census.reshape(len(views), 6)[j]
        rows = []
        for state, incident in zip(states, n):
            source.hidden_params["hidden_bloch"] = state.tolist()
            ledger = build_photon_ledger(
                b,
                ENGINE,
                incident_trials=int(incident),
                integration_time_s=incident / 50000,
                optical_model="gaussian_3d",
                deterministic_counts=False,
                seed=int(shots.integers(2**63)),
            )
            rows.append([ledger.ports[k].observed_counts for k in ids])
        obs = np.asarray(rows)
        idx = (
            read_ports(
                bench,
                bool(
                    bench.graph_metadata.get("read_all_ports")
                    or kind == "read_discarded_port"
                ),
            )
            if phase
            else np.arange(len(ids))
        )
        counts.append({k: obs[:, i].tolist() for i, k in enumerate(ids) if i in idx})
        rate = obs / n[:, None] * 50000
        corrected = (rate / np.maximum(0.1, 1 - rate * dead) - bg) / 50000
        signals.append(corrected[:, idx])
        response.append(g[idx])
    obs = np.column_stack(signals)
    g = np.vstack(response)
    # Fit a gain-only nuisance independently per exposure as a competing explanation.
    if phase:
        grid = (
            g[:, 0]
            + np.cos(PHASE_GRID[:, None]) * g[:, 2]
            + np.sin(PHASE_GRID[:, None]) * g[:, 3]
        )
        est = estimate_phase(obs, grid)
        unit = np.maximum(grid, 0.000001)
        est_gain = estimate_phase(
            obs / np.maximum(obs.sum(axis=1, keepdims=True), 1e-8),
            unit / unit.sum(axis=1, keepdims=True),
        )
        errors = (est - truth) ** 2
        gain_errors = (est_gain - truth) ** 2
    elif arena == SANDBOX:
        # Single-photon sandbox endpoint: route each incident photon to the nominal bright port.
        # A direct-collection control also challenges any apparent throughput advantage.
        bright = int(np.argmax(np.mean([matrix[:, 0] for matrix in response], axis=0)))
        weights = census.reshape(len(views), 6)
        rates = np.average(
            np.stack(signals),
            axis=0,
            weights=np.broadcast_to(weights[:, :, None], (len(views), 6, len(ids))),
        )
        errors = (1 - np.clip(rates[:, bright], 0, 1)) ** 2
        gain_errors = (
            1 - np.clip(rates[:, bright] / np.maximum(0.001, rates.sum(axis=1)), 0, 1)
        ) ** 2
    else:
        est = (obs - g[:, 0]) @ np.linalg.pinv(g[:, 1:]).T
        # Homogeneous least squares allows a free intensity per probe.
        params = obs @ np.linalg.pinv(g).T
        est_gain = params[:, 1:] / np.maximum(0.001, params[:, :1])

        def squared(s):
            return np.sum(
                (s / np.maximum(1, np.linalg.norm(s, axis=1, keepdims=True)) - states)
                ** 2,
                axis=1,
            )

        errors, gain_errors = squared(est), squared(est_gain)
    # For mechanical interventions measure a fixed port, which survives blocking an internal arm.
    first_port = next(iter(counts[0]))
    reading = dict(
        incident_trials=trials,
        exposure_s=trials / 50000,
        endpoint={
            POLAR: "Bloch reconstruction MSE",
            PHASE: "single-pass phase MSE",
            SANDBOX: "incident bright-port routing MSE",
        }[arena],
        counts_by_setting=counts,
        incident_by_setting=census.reshape(len(views), 6).tolist(),
        mse=float(np.mean(errors)),
        gain_adjusted_mse=float(np.mean(gain_errors)),
        probe_count=len(errors),
        photon_ledger=dict(
            count_origin="synthetic_sampled",
            trial_model="known_incident_trials",
            optical_model="gaussian_3d",
            incident_trials=trials,
            exposure_s=trials / 50000,
            observed_counts={k: sum(sum(v[k]) for v in counts) for k in counts[0]},
        ),
        first_port=first_port,
        first_port_rate=sum(sum(c[first_port]) for c in counts) / trials,
        residual_rms=float(np.sqrt(np.mean(errors))),
        data_origin=ORIGIN,
    )
    if phase:
        reading.update(
            correlation_band=band,
            full_event_cfi_per_incident_photon=phase_fi(
                bench, kind == "read_discarded_port"
            ),
        )
    return reading


def contrast(before, after, intervention, bench):
    field = "mse"
    adjusted = after["gain_adjusted_mse"] - before["gain_adjusted_mse"]
    if intervention["intervention_type"] not in (
        "read_discarded_port",
        "common_vs_independent_drift",
    ):
        field = "first_port_rate"
        if "counts_by_setting" in before:
            from liangguang.discovery.novelty import edges

            linked = edges(bench)
            reachable = {intervention["component_id"]}
            pending = list(reachable)
            while pending:
                node = pending.pop()
                for edge in linked:
                    if edge.src_node == node and edge.dst_node not in reachable:
                        pending.append(edge.dst_node)
                        reachable.add(edge.dst_node)
            channels = sorted(reachable & before["counts_by_setting"][0].keys())
            if not channels:
                raise ValueError(
                    "The selected optic has no measured downstream detector"
                )
            channel = channels[0]

            def read(row):
                totals = {
                    k: sum(sum(setting[k]) for setting in row["counts_by_setting"])
                    for k in row["counts_by_setting"][0]
                }
                return dict(
                    row,
                    port_rate=totals[channel] / row["incident_trials"],
                    monitored_port=channel,
                ), totals[channel] / max(1, sum(totals.values()))

            before, base_fraction = read(before)
            after, changed_fraction = read(after)
            adjusted = changed_fraction - base_fraction
            field = "port_rate"
        else:

            def fraction(row):
                if "qfp" in row:
                    return 1 - row["gain_adjusted_mse"]
                counts = row["counts"]
                return counts[row["first_port"]] / max(
                    1, row["event_trials"] - counts["uncollected"]
                )

            adjusted = fraction(after) - fraction(before)
    return dict(
        baseline_reading=before,
        intervened_reading=after,
        metric=field,
        signed_delta=after[field] - before[field],
        gain_adjusted_signed_delta=adjusted,
    )
