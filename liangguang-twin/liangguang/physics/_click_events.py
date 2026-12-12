"""Threshold trigger and number readout for the discrete optical instrument."""

from math import log, sqrt

from scipy.special import ndtr

from .bench_network import number


def acceptance(params, t, width_ps, residual_ps=0.0):
    """Probability of landing inside the APD clock gate, including side-bin leakage."""
    gate = params["time_gate_bin"]
    if gate is None:
        return 1.0
    half = number(params.get("gate_width_ps", min(1000.0, width_ps)), 1e-12) / 2
    sigma = number(params["time_jitter_ps"], 0) / sqrt(8 * log(2))
    offset = (t - gate) * width_ps + residual_ps
    if sigma == 0:
        return float(-half <= offset < half)
    return float(ndtr((half - offset) / sigma) - ndtr((-half - offset) / sigma))


def observe(result, bin_rates, pair_bins, live, integration, window, draw, deterministic):
    """Thin true events once, then add unpaired triggers and dark counts.

    Each joint Poisson draw also contributes to its two singles. Accidental
    matches label existing triggers, never create new ones. For multipair
    sources a trigger can participate in multiple pairwise windows.
    """
    apds = {a.detector_id: a for a in result.apds}
    budgets = {k: dict(v) for k, v in bin_rates.items()}
    diagnostics = result.multidof["observed_coincidences"] = {}
    taggers = {(r["apd_a"], r["apd_b"]): r for r in result.multidof.get("time_tagger", [])}
    for a in result.apds:
        a.time_bin_counts = dict.fromkeys(bin_rates[a.detector_id], 0)
    for e in result.coincidences:
        a, b = e.apd_a, e.apd_b
        bound = min(apds[a].total_rate_hz, apds[b].total_rate_hz)
        raw = e.true_rate_hz
        e.true_rate_hz = min(bound, raw * live[a] * (live[b] if b != a else 1.0))
        if a != b:
            e.accidental_rate_hz = apds[a].total_rate_hz * apds[b].total_rate_hz * window
        diagnostics[f"{a},{b}"] = dict(
            gated_true_rate_hz=raw,
            observed_true_rate_hz=e.true_rate_hz,
            accidental_rate_hz=e.accidental_rate_hz,
        )
        tag = taggers.get((a, b))
        bins = pair_bins[a, b]
        norm = sum(bins.values())
        if not norm and not e.true_rate_hz:
            continue
        if not norm:
            # Merged TMSV only exposes an integrated joint vacuum effect.
            bins = {(next(iter(bin_rates[a]), 0), next(iter(bin_rates[b]), 0)): 1.0}
            norm = 1.0
        for (ta, tb), mass in bins.items():
            rate = e.true_rate_hz * mass / norm
            slots = [(a, ta), (b, tb)] if a != b else [(a, min(ta, tb))]
            shared = min(rate, *(budgets[k].get(t, 0.0) for k, t in slots))
            n = draw(shared * integration)
            for k, t in slots:
                if t in budgets[k]:
                    budgets[k][t] = max(0.0, budgets[k][t] - shared)
                    apds[k].time_bin_counts[t] += n
            joint = n + draw(max(0.0, rate - shared) * integration)
            e.delta_t_counts[ta - tb] = e.delta_t_counts.get(ta - tb, 0) + joint
            if tag is not None:
                tag["joint_bins"].append(
                    dict(signal_bin=ta, idler_bin=tb, probability=mass, counts=joint)
                )
    for k, a in apds.items():
        for t, r in budgets[k].items():
            if deterministic:
                a.time_bin_counts[t] = draw(bin_rates[k][t] * integration)
            else:
                a.time_bin_counts[t] += draw(r * integration)
        a.counts = sum(a.time_bin_counts.values()) + draw(a.dark_count_hz * live[k] * integration)
        if deterministic:
            a.counts = draw(a.total_rate_hz * integration)
    for e in result.coincidences:
        a, b = e.apd_a, e.apd_b
        limit = min(apds[a].counts, apds[b].counts)
        sampled = sum(e.delta_t_counts.values()) + draw(e.accidental_rate_hz * integration)
        if deterministic:
            sampled = draw((e.true_rate_hz + e.accidental_rate_hz) * integration)
        e.counts = min(sampled, limit)
        # Keep the integrated histogram consistent after rounding or saturation.
        diff = e.counts - sum(e.delta_t_counts.values())
        for t in sorted(e.delta_t_counts, key=e.delta_t_counts.get, reverse=True):
            if diff >= 0:
                break
            take = min(-diff, e.delta_t_counts[t])
            e.delta_t_counts[t] -= take
            diff += take
        if diff:
            e.delta_t_counts[0] = e.delta_t_counts.get(0, 0) + diff
