"""One irreversible submission. Seal before drawing independent rebuilds, release aggregates only."""

import numpy as np

from liangguang.discovery.falsifier import AutoFalsifier
from liangguang.discovery.tracks import (
    track1_drift_4port_polarimetry,
    track2a_correlated_drift_phase_sensing,
    verify,
)
from liangguang.env import exploration_sandbox as sandbox
from liangguang.env.exploration_guidance import ActionError, require
from liangguang.env.exploration import (
    CONFIRM_TRIALS,
    GATES,
    MARGIN,
    REBUILDS,
    check_fields,
)
from liangguang.env.exploration_physics import (
    BANDS,
    ORIGIN,
    PHASE,
    contrast,
    controls,
    snapshot,
)
from liangguang.phase2.adjudicate import (
    CONFIRMED,
    INSTRUMENT,
    NULL,
    paired_confirmation_verdict,
    paired_stats,
)
from liangguang.phase2.pilot import relative
from liangguang.phase2.seal import commitment


def gates_public(audit):
    def describe(row):
        if row.get("reason"):
            return row["reason"]
        reasons = row.get("reasons") or row.get("violations")
        return (
            ", ".join(reasons)
            if reasons
            else ("通过本关核查" if row["passed"] else "未满足本关条件")
        )

    return {
        k: dict(
            passed=bool(row["passed"]), reason=row.get("applicability") or describe(row)
        )
        for k, row in audit["checks"].items()
    }


def adjudicate(env, p):
    check_fields(
        p,
        [
            "candidate_id",
            "baseline_id",
            "hypothesis_id",
            "claim",
            "bench",
            "seal_sha256",
        ],
    )
    bench = env._bench
    if "bench" in p:
        from liangguang.core.types import BenchState

        submitted = env._validate(BenchState.model_validate(p["bench"]))
        if snapshot(bench) != snapshot(submitted):
            raise ValueError("Claim design differs from current validated candidate")
    if p.get("candidate_id", env.candidate_id) != env.candidate_id:
        raise ValueError("Claim candidate digest mismatch")
    claim = p.get("claim", {})
    check_fields(
        claim,
        [
            "reported_metric",
            "reported_ports",
            "novel_operator",
            "full_event_cfi_per_incident_photon",
        ],
    )
    kind = sandbox.family(bench)
    contract = (
        track2a_correlated_drift_phase_sensing()
        if env.arena_id == PHASE
        else track1_drift_4port_polarimetry()
    )
    judge = AutoFalsifier(env.inventory, env._auditor)
    judge_claim = dict(claim)
    if (
        env.arena_id == PHASE
        and bench.components
        and any(c.type.value == "APD" for c in bench.components)
    ):
        from liangguang.discovery.tracks import read_ports
        from liangguang.env.exploration_physics import nominal

        ids = nominal(bench.model_dump_json())[0]
        judge_claim["science_ports"] = [
            ids[i]
            for i in read_ports(
                bench, bench.graph_metadata.get("read_all_ports", False)
            )
        ]

    winner = env._metric.get("best_baseline")
    hypothesis = next(
        (
            r
            for r in env._book["hypotheses"]
            if r["candidate_id"] == env.candidate_id
            and r["hypothesis_id"] == p.get("hypothesis_id")
        ),
        None,
    )
    pool = (
        controls(env.arena_id, bench)
        if kind == "single_photon"
        else {kind: sandbox.reference(kind)}
    )
    manifest = dict(
        data_origin=ORIGIN,
        arena_id=env.arena_id,
        candidate=snapshot(bench),
        candidate_id=env.candidate_id,
        hypothesis=hypothesis,
        claim=claim,
        baseline_id=p.get("baseline_id", winner),
        baselines={k: snapshot(b) for k, b in pool.items()},
        inventory=env.inventory.model_dump(mode="json"),
        incident_trials_per_arm=CONFIRM_TRIALS,
        rebuilds=REBUILDS,
        alpha=0.05,
        margin=MARGIN,
        primary_endpoint="paired fractional reduction in blind MSE against every control",
        null_models=["free exposure gain", "all exposures retained"],
    )
    seal = commitment(manifest)
    if p.get("seal_sha256", seal) != seal:
        raise ValueError("Seal receipt mismatch")
    card = dict(
        data_origin=ORIGIN, seal_sha256=seal, manifest=manifest, completed_rebuilds=0
    )

    def finish(verdict, reason, gates):
        card.update(verdict=verdict, reason=reason)
        return dict(verdict_card=card, falsification_gates=gates), reason

    if "reported_metric" in claim and claim["reported_metric"] not in (
        "postselected_cfi",
        "full_event_cfi_per_incident_photon",
    ):
        raise ValueError("Only per-incident full-event FI can support a claim")
    if not any(c.type.value == "APD" for c in bench.components):
        raise ActionError(
            "NO_DETECTOR",
            "Empty submission needs a source, analyzer and illuminated detector",
        )
    if kind == "single_photon":
        initial = judge.audit(bench, contract=contract, claim=judge_claim)
        gates = gates_public(initial)
    else:
        if claim:
            raise ValueError(
                "Sandbox family supports only its unconditional event endpoint"
            )
        dist, _, _ = sandbox.distribution(bench)
        solver_check = sandbox.independent_check(bench, dist)
        classification = (
            env._book["novelty"].get(env.candidate_id, {}).get("classification", "")
        )
        gates = gates_public(
            judge.audit_outcomes(bench, dist, solver_check, classification)
        )
    if kind == "single_photon" and not all(gates[k]["passed"] for k in GATES[:-1]):
        return finish(
            "CHEAT_REJECTED",
            "器件、计数、独立求解、单次编码或新颖性核查发现违反主张的证据。",
            gates,
        )
    require(p, "hypothesis_id")
    if not hypothesis or not winner or winner != manifest["baseline_id"]:
        raise ValueError(
            "Compare baselines and register a hypothesis for this candidate before sealing"
        )
    cost = REBUILDS * CONFIRM_TRIALS * (len(pool) + 2)
    if env.remaining < cost:
        result, reason = finish(
            NULL, f"预注册确认需要 {cost} 个入射试次，剩余预算不足。", gates
        )
        summary = env._summary()
        result.update(
            ok=False,
            error=reason,
            error_code="BUDGET_EXCEEDED",
            recovery_hint=f"Start a new session and reserve {cost} trials for sealing.",
            valid_example=dict(
                action_type="propose_bench",
                params=dict(template=summary["valid_templates"][0]),
            ),
            open_sockets=summary["open_sockets"],
            inventory_remaining=summary["inventory_remaining"],
        )
        return result, reason
    pred = dict(
        batch="pilot",
        predicted_sign=hypothesis["expected_sign"],
        interval=hypothesis["predicted_interval"],
        predicted_delta=hypothesis["predicted_signed_delta"],
        intervention=hypothesis["intervention_type"],
    )
    rng = np.random.default_rng(env._confirmation_key)
    margins = {k: [] for k in pool}
    gain = {k: [] for k in pool}
    deltas = []
    adjusted_deltas = []
    for i in range(REBUILDS):
        rebuild = int(rng.integers(2**63))
        band = BANDS[i % 3]

        def run(b, spec=None):
            return env._sample(
                b, CONFIRM_TRIALS, rebuild, int(rng.integers(2**63)), spec, band
            )

        candidate = run(bench)
        changed = run(bench, hypothesis)
        diff = contrast(candidate, changed, hypothesis, bench)
        deltas.append(diff["signed_delta"])
        adjusted_deltas.append(diff["gain_adjusted_signed_delta"])
        for name, b in pool.items():
            baseline = run(b)
            margins[name].append(
                relative(baseline["mse"], candidate["mse"])
                if baseline["mse"] > 1e-20
                else 0.0
            )
            gain[name].append(
                baseline["gain_adjusted_mse"] - candidate["gain_adjusted_mse"]
            )
    env.remaining -= cost
    primary = {k: paired_stats(vals, MARGIN, 0.05) for k, vals in margins.items()}
    lower = min(row["lcb_95"] for row in primary.values())
    signed = paired_stats(np.array(deltas) * pred["predicted_sign"], 0, 0.05)["lcb_95"]
    gain_ok = all(paired_stats(vals, 0, 0.05)["lcb_95"] > 0 for vals in gain.values())
    adjusted_lcb = paired_stats(
        np.array(adjusted_deltas) * pred["predicted_sign"], 0, 0.05
    )["lcb_95"]
    gain_ok = gain_ok and adjusted_lcb > 0
    low_count_ok = lower > 0
    observed = float(np.mean(deltas))
    signed_test = verify(
        pred, observed, "independent_rebuilds", gain_ok and low_count_ok
    )
    signed_test["sign_confirmed"] &= signed > 0
    if kind == "single_photon":
        gates = gates_public(
            judge.audit(
                bench,
                contract=contract,
                claim=judge_claim | {"positive": True},
                intervention=signed_test,
            )
        )
    else:
        gates = gates_public(
            judge.audit_outcomes(bench, dist, solver_check, classification, signed_test)
        )
    if kind == "single_photon" and initial["checks"]["matrix_solver"].get(
        "applicability"
    ):
        gates["matrix_solver"] = dict(
            passed=False, reason="独立小矩阵求解器未覆盖此器件组合"
        )
    card.update(
        completed_rebuilds=REBUILDS,
        paired_stats=primary,
        lcb_95=lower,
        signed_delta_mean=observed,
        signed_lcb_95=signed,
        gain_adjusted_signed_lcb_95=adjusted_lcb,
        flux_or_single_gain_null_rejected=gain_ok,
        low_count_discard_null_rejected=low_count_ok,
    )
    verdict, _ = paired_confirmation_verdict(
        REBUILDS,
        REBUILDS,
        min(primary.values(), key=lambda r: r["lcb_95"]),
        MARGIN,
        all(row["passed"] for row in gates.values()) and gain_ok and low_count_ok,
    )
    summary = {
        NULL: "独立重装的配对优势置信下限未超过所有强基线的门槛。",
        CONFIRMED: "配对优势、带符号干预和零模型检验均在合成隐藏重装上通过。",
        INSTRUMENT: "主终点通过，带符号机理或零模型检验未通过。",
    }
    return finish(verdict, summary[verdict], gates)
