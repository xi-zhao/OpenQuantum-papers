"""Unblind only after validating the sealed bytes and the full exposure census."""

from collections import defaultdict
import csv
import io
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

from .intake import (
    CONF,
    INV,
    MEASURED,
    ORIGINS,
    SYNTH,
    atomic_write,
    digest,
    serialized,
    timestamp,
    validate_phase2_intake,
)
from .pilot import ARMS, loss, relative, trials
from .seal import MANIFEST, RECEIPT, SCHEDULE, commitment

VIOLATION = "PROTOCOL_VIOLATION"
NULL = "NULL_OR_UNDERPOWERED"
INSTRUMENT = "INSTRUMENT_IMPROVEMENT_ONLY"
CONFIRMED = "CONFIRMED_PHYSICAL_ADVANTAGE"


def paired_stats(values, margin, alpha):
    n = len(values)
    mean = float(np.mean(values)) if n else None
    result = dict(
        relative_improvement_mean=mean,
        relative_improvement_sd=None,
        lcb_95=None,
        lcb_alpha=None,
        one_sided_p_value=None,
    )
    if n < 2:
        return result
    sd = float(np.std(values, ddof=1))
    se = sd / np.sqrt(n)
    p = t.sf((mean - margin) / se, n - 1) if se else (0.0 if mean > margin else 1.0)
    result.update(
        relative_improvement_sd=sd,
        lcb_95=float(mean - t.isf(0.05, n - 1) * se),
        lcb_alpha=float(mean - t.isf(alpha, n - 1) * se),
        one_sided_p_value=float(p),
    )
    return result


def _census(rows, schedule):
    expected = {(r["rebuild_id"], int(r["acquisition_order"])): r for r in schedule}
    by_id = defaultdict(list)
    observed = set()
    chronology = []
    problems = []
    for line, row in rows:
        rid = row["rebuild_id"]
        key = (rid, int(row["acquisition_order"]))
        exp = expected.get(key)
        if not exp or key in observed:
            problems.append(
                dict(line=line, rebuild_id=rid, reason="unexpected exposure")
            )
            continue
        observed.add(key)
        fields = ["arm_label", "input_label", "intervention_label", "batch_id"]
        if any(row[k] != exp[k] for k in fields) or json.loads(
            row["setting_json"]
        ) != json.loads(exp["setting_json"]):
            problems.append(
                dict(
                    line=line,
                    rebuild_id=rid,
                    reason="labels or settings differ from schedule",
                )
            )
        by_id[rid].append(row)
        chronology.append((schedule_index(rid), key[1], timestamp(row["timestamp"])))
    chronology.sort()
    if any(a[2] >= b[2] for a, b in zip(chronology, chronology[1:])):
        problems.append(
            dict(reason="timestamps do not follow scheduled acquisition order")
        )
    for key in expected.keys() - observed:
        if key[0] in by_id:
            problems.append(
                dict(
                    rebuild_id=key[0],
                    acquisition_order=key[1],
                    reason="missing scheduled exposure",
                )
            )
    ids = [f"rebuild_confirm_{i:02}" for i in range(1, len(by_id) + 1)]
    if set(ids) != set(by_id):
        problems.append(
            dict(reason="missing entire rebuild within observed schedule prefix")
        )
    return by_id, problems


def schedule_index(rid):
    return int(rid.rsplit("_", 1)[-1])


def _score(by_id, sealed, report):
    hardware, alpha = sealed["hardware"], sealed["alpha"]
    target = sealed["target_min_improvement"]
    mechanism = sealed["sealed_intervention"]
    signed, margins = [], []
    omit = [[] for _ in range(4)]
    budgets_ok = True
    for rid, batch in sorted(by_id.items()):
        rows = {arm: [r for r in batch if r["arm_label"] == arm] for arm in ARMS}
        for r in batch:
            tol = sealed["budget_relative_tolerance"]
            budgets_ok &= abs(trials(r) / sealed["incident_budget"] - 1) <= tol
            budgets_ok &= abs(float(r["exposure_s"]) / sealed["exposure_s"] - 1) <= tol
            if r["arm_label"] == "flux_check" or r["flux_ref_counts"]:
                budgets_ok &= (
                    bool(r["flux_ref_counts"] and r["flux_ref_eff"])
                    and abs(
                        int(r["flux_ref_counts"])
                        / float(r["flux_ref_eff"])
                        / sealed["incident_budget"]
                        - 1
                    )
                    <= tol
                )

        def mse(arm, keep=slice(None)):
            return loss(
                rows[arm],
                hardware,
                sealed[arm.removeprefix("intervention_")]["matrix"],
                keep,
            )

        errors = {arm: mse(arm) for arm in ("baseline", "candidate")}
        main = relative(errors["baseline"], errors["candidate"])
        margins.append(main)
        delta = None
        try:
            for arm in ("intervention_baseline", "intervention_candidate"):
                errors[arm] = mse(arm)
            delta = main - relative(
                errors["intervention_baseline"], errors["intervention_candidate"]
            )
            signed.append(delta)
        except ValueError as exc:
            report["details"].append(dict(rebuild_id=rid, intervention=str(exc)))
        for i in range(4):
            keep = [j for j in range(4) if j != i]
            omit[i].append(mse("baseline", keep) - mse("candidate", keep))
        report["rebuild_results"].append(
            dict(
                rebuild_id=rid,
                mse=errors,
                relative_improvement=main,
                intervention_signed_delta=delta,
            )
        )
    primary = paired_stats(margins, target, alpha)
    complete = len(signed) == len(by_id)
    observed_delta = float(np.mean(signed)) if complete else None
    oriented = paired_stats(
        np.array(signed if complete else []) * mechanism["expected_sign"], 0, alpha
    )
    ok = oriented["lcb_alpha"] is not None and oriented["lcb_alpha"] > 0
    bounds = [paired_stats(x, 0, alpha)["lcb_alpha"] for x in omit]
    gain = bool(budgets_ok and all(v is not None and v > 0 for v in bounds))
    # The census already matched each raw exposure, including all-zero rows, to one slot.
    low_count = primary["lcb_alpha"] is not None and primary["lcb_alpha"] > 0
    report.update(
        **primary,
        observed_signed_delta=observed_delta,
        within_pilot_prediction_interval=bool(
            complete and mechanism["ci_low"] <= observed_delta <= mechanism["ci_high"]
        ),
        intervention_signed_lcb=oriented["lcb_alpha"],
        mechanism_passed=ok,
        matched_flux_and_exposure=bool(budgets_ok),
        leave_one_apd_out_lcb=bounds,
        flux_or_single_gain_null_rejected=gain,
        low_count_discard_null_rejected=low_count,
    )
    verdict, reason = paired_confirmation_verdict(
        len(by_id),
        max(sealed["required_confirmation_rebuilds"], sealed["n_confirm_rebuilds"]),
        primary,
        target,
        ok and gain and low_count,
        pilot_overridden=sealed["pilot_gate_overridden"],
    )
    report.update(verdict=verdict, decision_reason=reason)


def paired_confirmation_verdict(
    completed,
    required,
    primary,
    margin,
    mechanism_and_controls,
    *,
    pilot_overridden=False,
):
    """Common decision rule after matching incident budgets and independent rebuilds."""
    if completed < required:
        return NULL, "insufficient independent rebuilds for the frozen plan"
    if (
        primary["lcb_95"] is None
        or min(primary["lcb_95"], primary["lcb_alpha"]) <= margin
    ):
        return NULL, "primary confidence bound does not exceed the target"
    if pilot_overridden:
        return NULL, "pilot gate overridden; confirmatory inference disabled"
    if mechanism_and_controls:
        return CONFIRMED, "primary, signed intervention and both controls passed"
    return INSTRUMENT, "primary passed; mechanism or control failed"


def _audit(root, report, trusted_digest):
    try:
        raw = (root / MANIFEST).read_bytes()
        sealed = json.loads(raw)
        expected = commitment(sealed)
        origin = sealed["data_origin"]
        dry_run = sealed["dry_run_only"]
        overridden = sealed["pilot_gate_overridden"]
        if (
            raw != serialized(sealed).encode()
            or sealed["seal_sha256"] != expected
            or (root / RECEIPT).read_bytes() != (expected + "\n").encode()
            or (trusted_digest is not None and expected != trusted_digest)
            or origin not in ORIGINS
            or type(dry_run) is not bool
            or dry_run != (origin != MEASURED)
            or type(overridden) is not bool
            or (overridden and origin != SYNTH)
        ):
            raise ValueError("manifest or receipt differs from commitment")
    except (KeyError, TypeError, AttributeError, ValueError, OSError) as exc:
        report.update(violations=["seal_tampered"], details=[str(exc)])
        return
    data = validate_phase2_intake(
        root, require_confirmation=True, sealed_manifest=sealed
    )
    report["confirmation_sha256"] = data.file_hashes.get(CONF)
    modified = [
        k
        for k, v in sealed["pilot_file_hashes"].items()
        if data.file_hashes.get(k) != v
    ]
    pilot_report = root / "pilot_report.json"
    pilot_payload = None
    if not pilot_report.is_file():
        modified.append(pilot_report.name)
    else:
        pilot_raw = pilot_report.read_bytes()
        if digest(pilot_raw) != sealed["pilot_report_sha256"]:
            modified.append(pilot_report.name)
        else:
            try:
                parsed = json.loads(pilot_raw)
                if not isinstance(parsed, dict):
                    raise ValueError("pilot_report.json must be a JSON object")
                pilot_payload = parsed
            except (ValueError, TypeError):
                modified.append(pilot_report.name)
    mismatch = []
    inv_origin = (
        data.inventory.get("data_origin") if isinstance(data.inventory, dict) else None
    )
    if inv_origin is not None and inv_origin != origin:
        mismatch.append(
            f"manifest data_origin ({origin}) differs from inventory.json ({inv_origin})"
        )
    pilot_origin = (
        pilot_payload.get("data_origin") if pilot_payload is not None else None
    )
    if pilot_payload is not None:
        if pilot_origin != origin or pilot_payload.get("dry_run_only") is not dry_run:
            mismatch.append(
                f"manifest provenance differs from pilot_report.json ({pilot_origin})"
            )
        gate_passed = pilot_payload.get("pilot_gate_passed")
        if type(gate_passed) is not bool or overridden != (not gate_passed):
            mismatch.append(
                "manifest pilot_gate_overridden disagrees with pilot_report.json"
            )
        if (
            pilot_payload.get("required_confirmation_rebuilds")
            != sealed["required_confirmation_rebuilds"]
        ):
            mismatch.append(
                "manifest required_confirmation_rebuilds disagrees with pilot_report.json"
            )
        if pilot_payload.get("file_hashes") != sealed["pilot_file_hashes"]:
            mismatch.append(
                "manifest pilot_file_hashes disagrees with pilot_report.json"
            )
    if SYNTH in (origin, inv_origin, pilot_origin):
        effective_origin = SYNTH
        effective_scope = "dry_run_protocol_verification_only"
        effective_dry_run = True
    elif (
        origin == MEASURED
        and inv_origin == MEASURED
        and pilot_origin == MEASURED
        and not mismatch
    ):
        effective_origin = MEASURED
        effective_scope = "partner_lab_confirmation"
        effective_dry_run = False
    else:
        effective_origin = None
        effective_scope = "unverified_protocol"
        effective_dry_run = True
    report.update(
        data_origin=effective_origin,
        dry_run_only=effective_dry_run,
        verdict_scope=effective_scope,
        seal_sha256=expected,
        external_commitment_verified=trusted_digest is not None,
        target_min_improvement=sealed["target_min_improvement"],
        required_confirmation_rebuilds=sealed["required_confirmation_rebuilds"],
        pilot_gate_overridden=overridden,
    )
    if mismatch:
        report["violations"].append("seal_tampered")
        report["details"].extend(mismatch)
    if modified:
        report["violations"].append("pilot_modified_after_seal")
        report["details"].extend(modified)
    empty_confirmation = (
        len(data.violations) == 1
        and data.violations[0]["reason"] == "confirmation data required"
    )
    if not data.valid and not empty_confirmation:
        report["violations"].append(
            "invalid_intake"
            if data.anti_leakage_passed
            else "pilot_reused_or_timestamp_violation"
        )
        report["details"].extend(data.violations)
    schedule = (root / SCHEDULE).read_bytes() if (root / SCHEDULE).is_file() else b""
    if digest(schedule) != sealed["schedule_sha256"]:
        report["violations"].append("schedule_tampered")
    if report["violations"]:
        return
    by_id, issues = _census(
        data.rows[CONF], csv.DictReader(io.StringIO(schedule.decode()))
    )
    report["n_confirm_rebuilds"] = len(by_id)
    if issues:
        report.update(violations=["schedule_incomplete_or_mismatched"], details=issues)
        return
    report["verdict"] = NULL
    if not by_id:
        report.update(
            paired_stats([], sealed["target_min_improvement"], sealed["alpha"])
        )
        report["decision_reason"] = "no confirmation rebuilds acquired"
        return
    try:
        _score(by_id, sealed, report)
    except (ValueError, np.linalg.LinAlgError) as exc:
        report["decision_reason"] = str(exc)


def adjudicate_phase2_confirmation(pack_dir, *, trusted_digest=None):
    root = Path(pack_dir)
    report = dict(
        verdict=VIOLATION,
        violations=[],
        details=[],
        rebuild_results=[],
        n_confirm_rebuilds=0,
        data_origin=None,
        dry_run_only=True,
        verdict_scope="unverified_protocol",
    )
    # A broken seal can never promote a synthetic or unverified pack to measured.
    try:
        if json.loads((root / INV).read_bytes()).get("data_origin") == SYNTH:
            report.update(
                data_origin=SYNTH, verdict_scope="dry_run_protocol_verification_only"
            )
    except (OSError, ValueError, AttributeError):
        pass
    _audit(root, report, trusted_digest)
    atomic_write(root / "adjudication_report.json", serialized(report))
    md = [
        f"# {report['verdict']}",
        "",
        f"Scope · {report['verdict_scope']}",
        f"Independent rebuilds · {report['n_confirm_rebuilds']}",
        report.get("decision_reason", ""),
        "",
        "| Statistic | Value |",
        "|---|---|",
    ]
    for k in (
        "relative_improvement_mean",
        "lcb_95",
        "one_sided_p_value",
        "mechanism_passed",
        "flux_or_single_gain_null_rejected",
        "low_count_discard_null_rejected",
    ):
        if k in report:
            md.append(f"| {k} | {report[k]} |")
    if report["violations"]:
        md.extend(["", *report["violations"], "", serialized(report["details"])])
    atomic_write(root / "adjudication_report.md", "\n".join(md) + "\n")
    return report
