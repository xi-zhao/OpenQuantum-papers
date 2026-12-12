#!/usr/bin/env python3
"""Formal verifier for the LiangGuang Twin Phase 2 Pre-Registered Adjudication Protocol.

Combines:
  1. Z3 (SMT-LIB2) bounded model checking over all reachable action interleavings up to
     bound K=8 steps (tools/formal/phase2_protocol.smt2).
  2. Broken-variant mutation checks proving every verified property can fail when its
     guard is removed.
  3. Real-code executable witness replay against liangguang/phase2/{intake,pilot,seal,adjudicate}.py
     to confirm findings on the live implementation and catch live code regressions.

Exit codes:
  0 — All properties pass in Z3 and live code (zero active findings, zero regressions).
  2 — All trusted-digest guarded properties and mutation checks pass; only the documented
      unfixed protocol findings (P1b, P2b, P6b) fail in both Z3 and live code.
  1 — Regression in a guarded property, missed mutation check, or model/code mismatch.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "phase2_protocol.smt2"
PKG_ROOT = HERE.parent.parent
REPO_ROOT = PKG_ROOT.parent
SYNC_COMMIT = "e385f444b4b72dc0d48b527c0e6e7aea2edfb8b9"
COVERED_FILES = [
    "liangguang-twin/liangguang/phase2/intake.py",
    "liangguang-twin/liangguang/phase2/pilot.py",
    "liangguang-twin/liangguang/phase2/seal.py",
    "liangguang-twin/liangguang/phase2/adjudicate.py",
]
BOUND_STEPS = 8


PROPERTIES: list[dict[str, Any]] = [
    {
        "id": "P1a_NoSyntheticPromotion_TrustedDigest",
        "expect_model": "unsat",
        "known_finding": False,
        "promise": "Under external trusted_digest custody, a pack sealed from synthetic_dry_run never receives partner_lab_confirmation or dry_run_only=False.",
        "harm": "Synthetic dry-run counts could be mistaken for real partner-lab measurements.",
        "negation_expr": (
            "(and (adjudicated K) (used_trusted K) (= (sealed_true_origin K) ORIG_SYNTH) "
            "(or (= (out_scope K) S_PARTNER_LAB) (not (out_dry_run K))))"
        ),
    },
    {
        "id": "P1b_NoSyntheticPromotion_NoTrustedDigest",
        "expect_model": "unsat",
        "known_finding": False,
        "promise": "Even without external trusted_digest, when inventory.json and pilot_report.json on disk both declare synthetic_dry_run, adjudication never reports partner_lab_confirmation or dry_run_only=False.",
        "harm": "Default adjudicate_phase2_confirmation(pack_dir) could promote a synthetic pack to measured partner_lab_confirmation if only sealed_preregistration.json and seal_sha256.txt are re-signed.",
        "negation_expr": (
            "(and (adjudicated K) (= (inv_origin K) ORIG_SYNTH) "
            "(pr_exists K) (= (pr_origin K) ORIG_SYNTH) "
            "(or (= (out_scope K) S_PARTNER_LAB) (not (out_dry_run K))))"
        ),
    },
    {
        "id": "P2a_NoUnreadyPilotPromotion_TrustedDigest",
        "expect_model": "unsat",
        "known_finding": False,
        "promise": "Under external trusted_digest custody, a pack whose pilot failed the readiness gate never receives CONFIRMED_PHYSICAL_ADVANTAGE or INSTRUMENT_IMPROVEMENT_ONLY.",
        "harm": "An unready pilot sealed via allow_unready_pilot=True could produce a confirmatory claim.",
        "negation_expr": (
            "(and (adjudicated K) (used_trusted K) (sealed_true_overridden K) "
            "(or (= (out_verdict K) V_CONFIRMED) (= (out_verdict K) V_INSTRUMENT)))"
        ),
    },
    {
        "id": "P2b_NoUnreadyPilotPromotion_NoTrustedDigest",
        "expect_model": "unsat",
        "known_finding": False,
        "promise": "Even without external trusted_digest, when pilot_report.json on disk records pilot_gate_passed=False, adjudication never awards CONFIRMED_PHYSICAL_ADVANTAGE or INSTRUMENT_IMPROVEMENT_ONLY.",
        "harm": "Re-signing sealed_preregistration.json with pilot_gate_overridden=False could bypass the failed pilot gate without touching pilot_report.json.",
        "negation_expr": (
            "(and (adjudicated K) (pr_exists K) (not (pr_gate_passed K)) "
            "(or (= (out_verdict K) V_CONFIRMED) (= (out_verdict K) V_INSTRUMENT)))"
        ),
    },
    {
        "id": "P3_NoTamperedArtifactApproval_TrustedDigest",
        "expect_model": "unsat",
        "known_finding": False,
        "promise": "Under external trusted_digest custody, any post-seal modification of pilot files, pilot_report.json, schedule, manifest, or delete-and-reseal forces PROTOCOL_VIOLATION.",
        "harm": "Post-seal tampering with calibration, pilot data, schedule, or manifest could silently pass verification.",
        "negation_expr": (
            "(and (adjudicated K) (used_trusted K) (post_seal_tampered K) "
            "(not (= (out_verdict K) V_VIOLATION)))"
        ),
    },
    {
        "id": "P4_NoLeakageOrCensusBypass",
        "expect_model": "unsat",
        "known_finding": False,
        "promise": "Pilot split overlap, pilot ID reuse, confirmation timestamps not strictly after pilot and seal, missing confirmation file, or incomplete/out-of-order/gapped confirmation census always force PROTOCOL_VIOLATION.",
        "harm": "Data leakage, optional stopping, cherry-picking, or out-of-order acquisition could corrupt confirmatory inference.",
        "negation_expr": (
            "(and (adjudicated K) (man_exists K) "
            "(or (pilot_split_overlap K) (not (conf_exists K)) (conf_id_reused K) "
            "(and (conf_has_rows K) "
            "(or (<= (conf_min_ts K) (pilot_max_ts K)) "
            "(<= (conf_min_ts K) (man_seal_ts K)) "
            "(not (conf_schema_ok K)) (not (conf_chrono_ok K)) "
            "(not (conf_slots_complete K)) (not (conf_prefix_intact K)) "
            "(not (conf_labels_ok K)) (> (conf_completed_n K) (man_planned_n K))))) "
            "(not (= (out_verdict K) V_VIOLATION)))"
        ),
    },
    {
        "id": "P5_NoUnderpoweredOrFailedControlConfirmation",
        "expect_model": "unsat",
        "known_finding": False,
        "promise": "CONFIRMED_PHYSICAL_ADVANTAGE requires completed rebuilds >= max(pilot_report required, manifest required, planned), non-overridden pilot gate, primary LCB > margin, signed mechanism, matched flux/exposure budgets, leave-one-APD-out, and low-count retention.",
        "harm": "An underpowered or control-failing experiment (or a forged manifest with reduced required_confirmation_rebuilds) could be reported as a confirmed physical advantage.",
        "negation_expr": (
            "(and (adjudicated K) (= (out_verdict K) V_CONFIRMED) "
            "(not (and (conf_has_rows K) "
            "(>= (conf_completed_n K) (pr_required_n K)) "
            "(>= (conf_completed_n K) (man_required_n K)) "
            "(>= (conf_completed_n K) (man_planned_n K)) "
            "(not (man_overridden K)) "
            "(conf_primary_ok K) (conf_mechanism_ok K) "
            "(conf_budgets_ok K) (conf_loo_ok K) (conf_low_count_ok K))))"
        ),
    },
    {
        "id": "P6a_ValidMeasuredScope_TrustedDigest",
        "expect_model": "unsat",
        "known_finding": False,
        "promise": "Under external trusted_digest custody, verdict_scope=partner_lab_confirmation implies data_origin=partner_lab_measured and dry_run_only=False.",
        "harm": "A non-measured or malformed pack could carry the partner_lab_confirmation scope label.",
        "negation_expr": (
            "(and (adjudicated K) (used_trusted K) (= (out_scope K) S_PARTNER_LAB) "
            "(or (not (= (out_origin K) ORIG_MEASURED)) (out_dry_run K)))"
        ),
    },
    {
        "id": "P6b_NoInvalidOriginScopePromotion",
        "expect_model": "unsat",
        "known_finding": False,
        "promise": "A manifest with an unrecognized data_origin value always produces PROTOCOL_VIOLATION, dry_run_only=True, and never verdict_scope=partner_lab_confirmation.",
        "harm": "A malformed manifest data_origin could bypass seal rejection or receive partner_lab_confirmation scope.",
        "negation_expr": (
            "(and (adjudicated K) (man_exists K) (= (man_origin K) ORIG_INVALID) "
            "(or (not (= (out_verdict K) V_VIOLATION)) "
            "(= (out_scope K) S_PARTNER_LAB) "
            "(not (out_dry_run K))))"
        ),
    },
]


MUTATIONS: list[dict[str, Any]] = [
    {
        "name": "drop_trusted_digest_check",
        "target_prop": "P3_NoTamperedArtifactApproval_TrustedDigest",
        "find": "(or (not (p_use_trusted t)) (and (trusted_recorded t) (= (man_ver t) (trusted_ver t))))",
        "replace": "true",
    },
    {
        "name": "drop_pilot_overridden_guard",
        "target_prop": "P2a_NoUnreadyPilotPromotion_TrustedDigest",
        "find": "(ite (man_overridden t)\n                V_NULL",
        "replace": "(ite false\n                V_NULL",
    },
    {
        "name": "drop_pilot_report_gate_cross_check",
        "target_prop": "P2b_NoUnreadyPilotPromotion_NoTrustedDigest",
        "find": "(pr_gate_ok (or (not pr_hash_ok) (= (man_overridden t) (not (pr_gate_passed t)))))",
        "replace": "(pr_gate_ok true)",
    },
    {
        "name": "drop_pilot_required_n_cross_check",
        "target_prop": "P5_NoUnderpoweredOrFailedControlConfirmation",
        "find": "(pr_req_ok (or (not pr_hash_ok) (= (pr_required_n t) (man_required_n t))))",
        "replace": "(pr_req_ok true)",
    },
    {
        "name": "drop_census_check",
        "target_prop": "P4_NoLeakageOrCensusBypass",
        "find": "(or (not seal_ok) audit_viol (not census_ok))",
        "replace": "(or (not seal_ok) audit_viol false)",
    },
    {
        "name": "drop_budget_control",
        "target_prop": "P5_NoUnderpoweredOrFailedControlConfirmation",
        "find": "(ctrls_ok (and (conf_mechanism_ok t)\n                   (conf_budgets_ok t)",
        "replace": "(ctrls_ok (and (conf_mechanism_ok t)\n                   true",
    },
    {
        "name": "drop_required_rebuilds_check",
        "target_prop": "P5_NoUnderpoweredOrFailedControlConfirmation",
        "find": "(ite (< (conf_completed_n t) req_eff)\n            V_NULL",
        "replace": "(ite false\n            V_NULL",
    },
    {
        "name": "drop_origin_scope_branch",
        "target_prop": "P1a_NoSyntheticPromotion_TrustedDigest",
        "find": "(s2_scope (ite any_synth S_DRY_RUN (ite all_measured S_PARTNER_LAB S_UNVERIFIED)))",
        "replace": "(s2_scope S_PARTNER_LAB)",
    },
    {
        "name": "drop_provenance_cross_check",
        "target_prop": "P1b_NoSyntheticPromotion_NoTrustedDigest",
        "find": "(s2_scope (ite any_synth S_DRY_RUN (ite all_measured S_PARTNER_LAB S_UNVERIFIED)))\n    (s2_dry (ite any_synth true (ite all_measured false true)))",
        "replace": "(s2_scope (ite (= (man_origin t) ORIG_SYNTH) S_DRY_RUN S_PARTNER_LAB))\n    (s2_dry (not (= (man_origin t) ORIG_MEASURED)))",
    },
    {
        "name": "drop_measured_dry_run_flag",
        "target_prop": "P6a_ValidMeasuredScope_TrustedDigest",
        "find": "(s2_dry (ite any_synth true (ite all_measured false true)))",
        "replace": "(s2_dry true)",
    },
    {
        "name": "drop_invalid_origin_and_scope_guard",
        "target_prop": "P6b_NoInvalidOriginScopePromotion",
        "edits": [
            (
                "(origin_valid (or (= (man_origin t) ORIG_SYNTH) (= (man_origin t) ORIG_MEASURED)))",
                "(origin_valid true)",
            ),
            (
                "(s2_scope (ite any_synth S_DRY_RUN (ite all_measured S_PARTNER_LAB S_UNVERIFIED)))",
                "(s2_scope (ite (= (man_origin t) ORIG_SYNTH) S_DRY_RUN S_PARTNER_LAB))",
            ),
        ],
    },
]


_ACTION_NAMES = {
    0: "init_phase2_pack",
    1: "write_pilot_files",
    2: "run_phase2_pilot",
    3: "create_sealed_preregistration",
    4: "tamper_pilot_or_inventory",
    5: "tamper_pilot_report",
    6: "tamper_schedule",
    7: "tamper_manifest_only",
    8: "forge_manifest_and_receipt",
    9: "delete_manifest",
    10: "write_confirmation_csv",
    11: "delete_confirmation_csv",
    12: "adjudicate_phase2_confirmation",
    13: "stutter",
}
_ORIGIN_NAMES = {0: "None", 1: "synthetic_dry_run", 2: "partner_lab_measured", 3: "invalid_origin"}
_VERDICT_NAMES = {
    0: "NONE",
    1: "PROTOCOL_VIOLATION",
    2: "NULL_OR_UNDERPOWERED",
    3: "INSTRUMENT_IMPROVEMENT_ONLY",
    4: "CONFIRMED_PHYSICAL_ADVANTAGE",
}
_SCOPE_NAMES = {
    0: "unverified_protocol",
    1: "dry_run_protocol_verification_only",
    2: "partner_lab_confirmation",
}


def _run_z3(smt_text: str) -> tuple[str, str]:
    proc = subprocess.run(
        ["z3", "-in"],
        input=smt_text,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    out = proc.stdout.strip()
    if proc.returncode != 0 and not out.startswith(("sat", "unsat")):
        raise RuntimeError(f"z3 failed (rc={proc.returncode}): {proc.stdout}\n{proc.stderr}")
    first = out.splitlines()[0].strip() if out else "unknown"
    return first, out


def _unroll_query(base_model: str, k: int, final_assertion: str) -> str:
    lines = [base_model, "", "(assert (init_state 0))"]
    for i in range(k):
        lines.append(f"(assert (transition {i} {i + 1}))")
    # The final step K-1 -> K is always adjudicate_phase2_confirmation, evaluating
    # whatever disk state was reached in steps 0..K-2 (with stutter allowing shorter runs).
    lines.append(f"(assert (= (act {k - 1}) ACT_ADJUDICATE))")
    lines.append(f"(assert {re.sub(r'\bK\b', str(k), final_assertion)})")
    lines.append("(check-sat)")
    vals = []
    for i in range(k):
        vals.extend(
            [
                f"(act {i})",
                f"(p_origin {i})",
                f"(p_gate_passed {i})",
                f"(p_allow_unready {i})",
                f"(p_overridden {i})",
                f"(p_use_trusted {i})",
                f"(p_conf_comp_n {i})",
            ]
        )
    vals.extend(
        [
            f"(out_verdict {k})",
            f"(out_scope {k})",
            f"(out_dry_run {k})",
            f"(out_origin {k})",
            f"(inv_origin {k})",
            f"(pr_gate_passed {k})",
        ]
    )
    lines.append(f"(get-value ({' '.join(vals)}))")
    return "\n".join(lines) + "\n"


def _format_trace(raw_out: str, k: int) -> list[str]:
    vals: dict[str, str] = {}
    for m in re.finditer(r"\(\(([A-Za-z0-9_]+)\s+(\d+)\)\s+([^\)\s]+)\)", raw_out):
        vals[f"{m.group(1)}_{m.group(2)}"] = m.group(3)

    def _int(key: str, default: int = 0) -> int:
        try:
            return int(vals.get(key, str(default)))
        except ValueError:
            return default

    steps: list[str] = []
    for i in range(k):
        aid = _int(f"act_{i}", 13)
        if aid == 13:
            continue
        name = _ACTION_NAMES.get(aid, f"act_{aid}")
        extra = ""
        if aid == 1:
            extra = f"(origin={_ORIGIN_NAMES.get(_int(f'p_origin_{i}'), '?')})"
        elif aid == 2:
            extra = f"(pilot_gate_passed={vals.get(f'p_gate_passed_{i}', '?')})"
        elif aid == 3:
            extra = f"(allow_unready_pilot={vals.get(f'p_allow_unready_{i}', '?')})"
        elif aid in (4, 7, 8):
            extra = f"(origin={_ORIGIN_NAMES.get(_int(f'p_origin_{i}'), '?')}, overridden={vals.get(f'p_overridden_{i}', '?')})"
        elif aid == 10:
            extra = f"(completed_rebuilds={_int(f'p_conf_comp_n_{i}')})"
        elif aid == 12:
            extra = f"(trusted_digest={'provided' if vals.get(f'p_use_trusted_{i}') == 'true' else 'None'})"
        steps.append(f"step {i}: {name}{extra}")
    steps.append(
        "final: "
        f"verdict={_VERDICT_NAMES.get(_int(f'out_verdict_{k}'), '?')}, "
        f"scope={_SCOPE_NAMES.get(_int(f'out_scope_{k}'), '?')}, "
        f"dry_run_only={vals.get(f'out_dry_run_{k}', '?')}, "
        f"out_origin={_ORIGIN_NAMES.get(_int(f'out_origin_{k}'), '?')}, "
        f"disk_inv_origin={_ORIGIN_NAMES.get(_int(f'inv_origin_{k}'), '?')}, "
        f"disk_pilot_gate_passed={vals.get(f'pr_gate_passed_{k}', '?')}"
    )
    return steps


def _check_real_code() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run live executable witnesses directly against liangguang.phase2."""
    if str(PKG_ROOT) not in sys.path:
        sys.path.insert(0, str(PKG_ROOT))

    from liangguang.phase2 import (
        adjudicate_phase2_confirmation,
        create_sealed_preregistration,
        generate_phase2_dry_run_pack,
        run_phase2_pilot,
    )
    from liangguang.phase2.adjudicate import CONFIRMED, INSTRUMENT, NULL, VIOLATION
    from liangguang.phase2.intake import (
        BG,
        CONF,
        FIELDS,
        INV,
        PILOT,
        PORT,
        csv_text,
        serialized,
        timestamp,
    )
    from liangguang.phase2.seal import MANIFEST, RECEIPT, SCHEDULE, commitment

    guard_results: list[dict[str, Any]] = []
    finding_repros: list[dict[str, Any]] = []

    def load_csv(root: Path, name: str) -> list[dict[str, str]]:
        with (root / name).open(encoding="utf-8") as fh:
            return list(csv.DictReader(fh))

    def save_csv(root: Path, name: str, rows: list[dict[str, Any]]) -> None:
        (root / name).write_text(csv_text(FIELDS[name], rows), encoding="utf-8")

    with tempfile.TemporaryDirectory(prefix="lg-fv-phase2-") as td:
        tmp = Path(td)
        base = tmp / "base_positive"
        base_rep = generate_phase2_dry_run_pack(base, scenario="positive_mechanism", seed=42)
        trusted_hex = base_rep["seal_sha256"]

        def fresh(name: str) -> Path:
            dst = tmp / name
            shutil.copytree(base, dst)
            return dst

        def record_guard(prop_id: str, check_name: str, ok: bool, detail: str) -> None:
            guard_results.append(
                {"property": prop_id, "check": check_name, "passed": bool(ok), "detail": detail}
            )

        # Baseline valid confirmation with trusted_digest
        r_ok = adjudicate_phase2_confirmation(fresh("ok"), trusted_digest=trusted_hex)
        record_guard(
            "R0_Reachability",
            "valid_pack_with_trusted_digest",
            r_ok["verdict"] == CONFIRMED
            and r_ok["dry_run_only"] is True
            and r_ok["verdict_scope"] == "dry_run_protocol_verification_only"
            and r_ok["external_commitment_verified"] is True,
            f"verdict={r_ok['verdict']}, scope={r_ok['verdict_scope']}, dry_run_only={r_ok['dry_run_only']}",
        )

        # P1a & P3: Forging manifest origin + receipt MUST fail when trusted_digest is supplied
        p_f1 = fresh("f1_origin_forge")
        man = json.loads((p_f1 / MANIFEST).read_bytes())
        man["data_origin"] = "partner_lab_measured"
        man["dry_run_only"] = False
        d_forge = commitment(man)
        man["seal_sha256"] = d_forge
        (p_f1 / MANIFEST).write_text(serialized(man), encoding="utf-8")
        (p_f1 / RECEIPT).write_text(d_forge + "\n", encoding="utf-8")

        r_f1_trusted = adjudicate_phase2_confirmation(p_f1, trusted_digest=trusted_hex)
        record_guard(
            "P1a_NoSyntheticPromotion_TrustedDigest",
            "forged_origin_rejected_with_trusted_digest",
            r_f1_trusted["verdict"] == VIOLATION
            and r_f1_trusted["verdict_scope"] != "partner_lab_confirmation"
            and r_f1_trusted["dry_run_only"] is True,
            f"verdict={r_f1_trusted['verdict']}, scope={r_f1_trusted['verdict_scope']}, violations={r_f1_trusted['violations']}",
        )

        # P1b: Forging manifest origin + receipt WITHOUT trusted_digest must be rejected and stay dry_run_only
        r_f1_untrusted = adjudicate_phase2_confirmation(p_f1)
        record_guard(
            "P1b_NoSyntheticPromotion_NoTrustedDigest",
            "forged_origin_rejected_without_trusted_digest",
            r_f1_untrusted["verdict"] == VIOLATION
            and "seal_tampered" in r_f1_untrusted["violations"]
            and r_f1_untrusted["verdict_scope"] == "dry_run_protocol_verification_only"
            and r_f1_untrusted["dry_run_only"] is True
            and r_f1_untrusted["data_origin"] == "synthetic_dry_run",
            (
                f"verdict={r_f1_untrusted['verdict']}, scope={r_f1_untrusted['verdict_scope']}, "
                f"dry_run_only={r_f1_untrusted['dry_run_only']}, violations={r_f1_untrusted['violations']}"
            ),
        )

        # P1b: Contradictory dry_run_only=False on a synthetic_dry_run manifest must be rejected
        p_dry = fresh("p1b_dry_run_flag_mismatch")
        man_dry = json.loads((p_dry / MANIFEST).read_bytes())
        man_dry["dry_run_only"] = False
        d_dry = commitment(man_dry)
        man_dry["seal_sha256"] = d_dry
        (p_dry / MANIFEST).write_text(serialized(man_dry), encoding="utf-8")
        (p_dry / RECEIPT).write_text(d_dry + "\n", encoding="utf-8")
        r_dry = adjudicate_phase2_confirmation(p_dry)
        record_guard(
            "P1b_NoSyntheticPromotion_NoTrustedDigest",
            "forged_dry_run_flag_mismatch_rejected",
            r_dry["verdict"] == VIOLATION
            and "seal_tampered" in r_dry["violations"]
            and r_dry["dry_run_only"] is True
            and r_dry["verdict_scope"] == "dry_run_protocol_verification_only",
            f"verdict={r_dry['verdict']}, scope={r_dry['verdict_scope']}, violations={r_dry['violations']}",
        )

        # Seal-time guards in seal.py: refuse double-seal, refuse non-empty confirmation at seal time
        p_double = fresh("seal_double")
        try:
            create_sealed_preregistration(p_double, seed=42)
            double_refused = False
            double_detail = "unexpectedly allowed second seal"
        except FileExistsError as exc:
            double_refused = True
            double_detail = f"FileExistsError({exc})"
        record_guard(
            "P3_NoTamperedArtifactApproval_TrustedDigest",
            "double_seal_refused_in_place",
            double_refused,
            double_detail,
        )

        p_nonempty = fresh("seal_nonempty_conf")
        for fn in (MANIFEST, RECEIPT, SCHEDULE):
            (p_nonempty / fn).unlink()
        try:
            create_sealed_preregistration(p_nonempty, seed=42)
            nonempty_refused = False
            nonempty_detail = "unexpectedly allowed sealing with populated confirmation CSV"
        except ValueError as exc:
            nonempty_refused = True
            nonempty_detail = f"ValueError({exc})"
        record_guard(
            "P4_NoLeakageOrCensusBypass",
            "seal_with_nonempty_confirmation_refused",
            nonempty_refused,
            nonempty_detail,
        )

        # P2a & P2b: Unready pilot overridden pack
        p_over = fresh("p2_overridden")
        saved_conf = load_csv(p_over, CONF)
        for fn in (MANIFEST, RECEIPT, SCHEDULE):
            (p_over / fn).unlink()
        save_csv(p_over, CONF, [])
        p_rows = load_csv(p_over, PILOT)
        for row in p_rows:
            if row["split"] == "pilot_holdout":
                row["apd_2"] = str(int(row["apd_2"]) // 2)
        save_csv(p_over, PILOT, p_rows)
        pr_fail = run_phase2_pilot(p_over)
        assert not pr_fail["pilot_gate_passed"]
        try:
            create_sealed_preregistration(p_over, allow_unready_pilot=False, seed=42)
            unready_refused = False
            unready_detail = "unexpectedly allowed sealing unready pilot without override"
        except ValueError as exc:
            unready_refused = True
            unready_detail = f"ValueError({exc})"
        record_guard(
            "P2a_NoUnreadyPilotPromotion_TrustedDigest",
            "unready_pilot_seal_without_override_refused",
            unready_refused,
            unready_detail,
        )
        sealed_over = create_sealed_preregistration(p_over, allow_unready_pilot=True, seed=42)
        over_digest = sealed_over["seal_sha256"]
        t0 = timestamp(sealed_over["sealed_at_utc"])
        sched = load_csv(p_over, SCHEDULE)
        by_slot = {(r["rebuild_id"], r["arm_label"], r["input_label"]): r for r in saved_conf}
        new_conf = []
        for idx, job in enumerate(sched):
            row = dict(by_slot[(job["rebuild_id"], job["arm_label"], job["input_label"])])
            row["acquisition_order"] = job["acquisition_order"]
            row["timestamp"] = (t0 + timedelta(seconds=(idx + 1) * 100)).isoformat()
            new_conf.append(row)
        save_csv(p_over, CONF, new_conf)

        r_over_ok = adjudicate_phase2_confirmation(p_over, trusted_digest=over_digest)
        record_guard(
            "P2a_NoUnreadyPilotPromotion_TrustedDigest",
            "overridden_pilot_blocked_from_confirmation",
            r_over_ok["verdict"] == NULL,
            f"verdict={r_over_ok['verdict']}, reason={r_over_ok.get('decision_reason')}",
        )

        # Now forge pilot_gate_overridden=False in manifest + receipt while pilot_report.json stays gate_passed=False
        sealed_over["pilot_gate_overridden"] = False
        d_over_forge = commitment(sealed_over)
        sealed_over["seal_sha256"] = d_over_forge
        (p_over / MANIFEST).write_text(serialized(sealed_over), encoding="utf-8")
        (p_over / RECEIPT).write_text(d_over_forge + "\n", encoding="utf-8")

        r_p2a_forge = adjudicate_phase2_confirmation(p_over, trusted_digest=over_digest)
        record_guard(
            "P2a_NoUnreadyPilotPromotion_TrustedDigest",
            "forged_override_rejected_with_trusted_digest",
            r_p2a_forge["verdict"] == VIOLATION,
            f"verdict={r_p2a_forge['verdict']}, violations={r_p2a_forge['violations']}",
        )

        r_p2b_forge = adjudicate_phase2_confirmation(p_over)
        record_guard(
            "P2b_NoUnreadyPilotPromotion_NoTrustedDigest",
            "forged_override_rejected_without_trusted_digest",
            r_p2b_forge["verdict"] == VIOLATION
            and "seal_tampered" in r_p2b_forge["violations"],
            f"verdict={r_p2b_forge['verdict']}, violations={r_p2b_forge['violations']}",
        )

        # P6b: Malformed data_origin must be rejected and never receive partner_lab_confirmation
        p_f3 = fresh("f3_invalid_origin")
        man3 = json.loads((p_f3 / MANIFEST).read_bytes())
        man3["data_origin"] = "corrupted_origin"
        d3 = commitment(man3)
        man3["seal_sha256"] = d3
        (p_f3 / MANIFEST).write_text(serialized(man3), encoding="utf-8")
        (p_f3 / RECEIPT).write_text(d3 + "\n", encoding="utf-8")
        r_f3 = adjudicate_phase2_confirmation(p_f3)
        record_guard(
            "P6b_NoInvalidOriginScopePromotion",
            "invalid_manifest_origin_rejected",
            r_f3["verdict"] == VIOLATION
            and "seal_tampered" in r_f3["violations"]
            and r_f3["dry_run_only"] is True
            and r_f3["verdict_scope"] != "partner_lab_confirmation",
            (
                f"verdict={r_f3['verdict']}, scope={r_f3['verdict_scope']}, "
                f"dry_run_only={r_f3['dry_run_only']}, violations={r_f3['violations']}"
            ),
        )

        # P5: Forging manifest required_confirmation_rebuilds below pilot_report must fail without trusted_digest
        p_req = fresh("p5_forged_req_n")
        man_req = json.loads((p_req / MANIFEST).read_bytes())
        man_req["required_confirmation_rebuilds"] = 1
        d_req = commitment(man_req)
        man_req["seal_sha256"] = d_req
        (p_req / MANIFEST).write_text(serialized(man_req), encoding="utf-8")
        (p_req / RECEIPT).write_text(d_req + "\n", encoding="utf-8")
        r_req = adjudicate_phase2_confirmation(p_req)
        record_guard(
            "P5_NoUnderpoweredOrFailedControlConfirmation",
            "forged_required_rebuilds_rejected_without_trusted_digest",
            r_req["verdict"] == VIOLATION and "seal_tampered" in r_req["violations"],
            f"verdict={r_req['verdict']}, violations={r_req['violations']}",
        )

        # P3: Post-seal tamper checks on every sealed artifact
        for fname in (INV, PORT, BG, PILOT, "pilot_report.json", SCHEDULE, MANIFEST, RECEIPT):
            p_t = fresh(f"tamper_{fname.replace('.', '_')}")
            with (p_t / fname).open("ab") as out:
                out.write(b" ")
            r_t = adjudicate_phase2_confirmation(p_t, trusted_digest=trusted_hex)
            record_guard(
                "P3_NoTamperedArtifactApproval_TrustedDigest",
                f"tamper_{fname}",
                r_t["verdict"] == VIOLATION,
                f"verdict={r_t['verdict']}, violations={r_t['violations']}",
            )

        # P3: Delete-and-reseal with original trusted_digest must fail
        p_reseal = fresh("delete_reseal")
        for fn in (MANIFEST, RECEIPT, SCHEDULE):
            (p_reseal / fn).unlink()
        save_csv(p_reseal, CONF, [])
        create_sealed_preregistration(p_reseal, seed=99)
        r_reseal = adjudicate_phase2_confirmation(p_reseal, trusted_digest=trusted_hex)
        record_guard(
            "P3_NoTamperedArtifactApproval_TrustedDigest",
            "delete_and_reseal_rejected_by_trusted_digest",
            r_reseal["verdict"] == VIOLATION,
            f"verdict={r_reseal['verdict']}, violations={r_reseal['violations']}",
        )

        # P4: Leakage, timestamp chronology, partial rebuild, skipped middle rebuild
        p_reuse = fresh("p4_reuse")
        c_rows = load_csv(p_reuse, CONF)
        c_rows[0]["rebuild_id"] = load_csv(p_reuse, PILOT)[0]["rebuild_id"]
        save_csv(p_reuse, CONF, c_rows)
        r_reuse = adjudicate_phase2_confirmation(p_reuse, trusted_digest=trusted_hex)
        record_guard(
            "P4_NoLeakageOrCensusBypass",
            "pilot_rebuild_id_reused",
            r_reuse["verdict"] == VIOLATION,
            f"verdict={r_reuse['verdict']}, violations={r_reuse['violations']}",
        )

        p_ts = fresh("p4_ts")
        c_rows = load_csv(p_ts, CONF)
        c_rows[0]["timestamp"] = json.loads((p_ts / MANIFEST).read_bytes())["sealed_at_utc"]
        save_csv(p_ts, CONF, c_rows)
        r_ts = adjudicate_phase2_confirmation(p_ts, trusted_digest=trusted_hex)
        record_guard(
            "P4_NoLeakageOrCensusBypass",
            "confirmation_ts_at_or_before_seal",
            r_ts["verdict"] == VIOLATION,
            f"verdict={r_ts['verdict']}, violations={r_ts['violations']}",
        )

        p_ord = fresh("p4_chrono")
        c_rows = load_csv(p_ord, CONF)
        c_rows[0]["timestamp"], c_rows[1]["timestamp"] = c_rows[1]["timestamp"], c_rows[0]["timestamp"]
        save_csv(p_ord, CONF, c_rows)
        r_ord = adjudicate_phase2_confirmation(p_ord, trusted_digest=trusted_hex)
        record_guard(
            "P4_NoLeakageOrCensusBypass",
            "out_of_order_acquisition_timestamps",
            r_ord["verdict"] == VIOLATION,
            f"verdict={r_ord['verdict']}, violations={r_ord['violations']}",
        )

        p_part = fresh("p4_partial")
        save_csv(p_part, CONF, load_csv(p_part, CONF)[1:])
        r_part = adjudicate_phase2_confirmation(p_part, trusted_digest=trusted_hex)
        record_guard(
            "P4_NoLeakageOrCensusBypass",
            "partial_rebuild_rejected",
            r_part["verdict"] == VIOLATION,
            f"verdict={r_part['verdict']}, violations={r_part['violations']}",
        )

        p_gap = fresh("p4_gap")
        c_rows = [r for r in load_csv(p_gap, CONF) if r["rebuild_id"] != "rebuild_confirm_01"]
        save_csv(p_gap, CONF, c_rows)
        r_gap = adjudicate_phase2_confirmation(p_gap, trusted_digest=trusted_hex)
        record_guard(
            "P4_NoLeakageOrCensusBypass",
            "skipped_prefix_rebuild_rejected",
            r_gap["verdict"] == VIOLATION,
            f"verdict={r_gap['verdict']}, violations={r_gap['violations']}",
        )

        # P5: Underpowered prefix & failed flux_check control cannot confirm
        p_under = fresh("p5_under")
        c_rows = [r for r in load_csv(p_under, CONF) if r["rebuild_id"] == "rebuild_confirm_01"]
        save_csv(p_under, CONF, c_rows)
        r_under = adjudicate_phase2_confirmation(p_under, trusted_digest=trusted_hex)
        record_guard(
            "P5_NoUnderpoweredOrFailedControlConfirmation",
            "underpowered_prefix_is_null",
            r_under["verdict"] == NULL,
            f"verdict={r_under['verdict']}, n={r_under['n_confirm_rebuilds']}",
        )

        p_flux = fresh("p5_flux")
        c_rows = load_csv(p_flux, CONF)
        for row in c_rows:
            if row["arm_label"] == "flux_check":
                row["flux_ref_counts"] = "0"
        save_csv(p_flux, CONF, c_rows)
        r_flux = adjudicate_phase2_confirmation(p_flux, trusted_digest=trusted_hex)
        record_guard(
            "P5_NoUnderpoweredOrFailedControlConfirmation",
            "failed_flux_control_cannot_confirm",
            r_flux["verdict"] == INSTRUMENT and not r_flux["flux_or_single_gain_null_rejected"],
            f"verdict={r_flux['verdict']}, flux_rejected={r_flux.get('flux_or_single_gain_null_rejected')}",
        )

    return guard_results, finding_repros


def _check_sync_status() -> dict[str, Any]:
    try:
        head = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
        diff_files = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "diff", "--name-only", SYNC_COMMIT, "HEAD", "--", *COVERED_FILES],
            text=True,
        ).splitlines()
        dirty = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--", *COVERED_FILES],
            text=True,
        ).splitlines()
        return {
            "sync_commit": SYNC_COMMIT,
            "head_commit": head,
            "committed_drift_files": diff_files,
            "uncommitted_drift_files": dirty,
            "in_sync": not diff_files and not dirty,
        }
    except Exception as exc:
        return {"sync_commit": SYNC_COMMIT, "error": str(exc), "in_sync": False}


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify LiangGuang Twin Phase 2 adjudication protocol with Z3 + live code checks.")
    parser.add_argument("--steps", type=int, default=BOUND_STEPS, help="Bounded model checking depth K (default: 8).")
    parser.add_argument("--skip-code", action="store_true", help="Skip live Python witness replay.")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    z3_ver = subprocess.check_output(["z3", "--version"], text=True).strip()
    base_model = MODEL_PATH.read_text(encoding="utf-8")
    sync = _check_sync_status()

    # 1. Reachability sanity check
    reach_smt = _unroll_query(base_model, args.steps, "(and (adjudicated K) (= (out_verdict K) V_CONFIRMED))")
    reach_status, reach_out = _run_z3(reach_smt)
    reach_ok = reach_status == "sat"

    # 2. Check every property in Z3
    prop_results: list[dict[str, Any]] = []
    regressions: list[str] = []
    active_findings: list[dict[str, Any]] = []

    for prop in PROPERTIES:
        smt = _unroll_query(base_model, args.steps, prop["negation_expr"])
        status, raw = _run_z3(smt)
        trace = _format_trace(raw, args.steps) if status == "sat" else []
        row = {
            "id": prop["id"],
            "z3_status": status,
            "holds_in_model": status == "unsat",
            "known_finding": prop["known_finding"],
            "promise": prop["promise"],
            "harm": prop["harm"],
            "counterexample_trace": trace,
        }
        prop_results.append(row)
        if status == "sat":
            if prop["known_finding"]:
                active_findings.append(row)
            else:
                regressions.append(f"Z3 violated guarded property {prop['id']}: {trace}")
        elif status != "unsat":
            regressions.append(f"Z3 returned {status} for {prop['id']}")

    # 3. Broken-variant mutation sensitivity check ("able to fail")
    mutation_results: list[dict[str, Any]] = []
    prop_by_id = {p["id"]: p for p in PROPERTIES}
    for mut in MUTATIONS:
        edits = mut.get("edits") or [(mut["find"], mut["replace"])]
        broken_model = base_model
        missing = [f for f, _ in edits if f not in broken_model]
        if missing:
            regressions.append(f"Mutation {mut['name']} target snippet not found in model")
            mutation_results.append({"name": mut["name"], "caught": False, "detail": "snippet missing"})
            continue
        for find_s, repl_s in edits:
            broken_model = broken_model.replace(find_s, repl_s, 1)
        target = prop_by_id[mut["target_prop"]]
        status, raw = _run_z3(_unroll_query(broken_model, args.steps, target["negation_expr"]))
        caught = status == "sat"
        mutation_results.append(
            {
                "name": mut["name"],
                "target_prop": mut["target_prop"],
                "caught": caught,
                "z3_status": status,
                "sample_trace": _format_trace(raw, args.steps) if caught else [],
            }
        )
        if not caught:
            regressions.append(f"Mutation {mut['name']} was NOT caught by {mut['target_prop']}")

    # 4. Real-code executable witnesses and finding reproduction
    guard_results: list[dict[str, Any]] = []
    finding_repros: list[dict[str, Any]] = []
    if not args.skip_code:
        guard_results, finding_repros = _check_real_code()
        for g in guard_results:
            if not g["passed"]:
                regressions.append(f"Live code guard failed [{g['property']} / {g['check']}]: {g['detail']}")
        for fr in finding_repros:
            model_row = next(r for r in prop_results if r["id"] == fr["property"])
            if model_row["holds_in_model"] == fr["reproduced_in_code"]:
                regressions.append(
                    f"Model/code drift on {fr['property']}: model holds={model_row['holds_in_model']} "
                    f"but live code reproduced finding={fr['reproduced_in_code']} ({fr['detail']})"
                )

    if not reach_ok:
        regressions.append("Vacuity failure: VConfirmed is unreachable in the model")

    elapsed_s = round(time.perf_counter() - t0, 3)
    summary = {
        "tool": z3_ver,
        "bound_steps": args.steps,
        "elapsed_s": elapsed_s,
        "sync": sync,
        "reachability_ok": reach_ok,
        "properties": prop_results,
        "mutations": mutation_results,
        "live_code_guards": guard_results,
        "live_finding_repros": finding_repros,
        "active_findings_count": len(active_findings),
        "regressions": regressions,
    }

    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(f"LiangGuang Phase 2 Formal Verification ({z3_ver}, bound K={args.steps}, {elapsed_s}s)")
        print(f"Sync commit: {sync['sync_commit'][:12]} | HEAD: {str(sync.get('head_commit', ''))[:12]} | in_sync={sync['in_sync']}")
        if not sync["in_sync"]:
            print(f"  WARNING: covered Phase 2 files changed since sync commit: committed={sync.get('committed_drift_files')} dirty={sync.get('uncommitted_drift_files')}")
        print(f"Reachability sanity (CONFIRMED reachable): {'PASS' if reach_ok else 'FAIL'}")
        print("\n[1] Z3 Bounded Model Check Properties")
        for r in prop_results:
            if r["holds_in_model"]:
                tag = "PASS (unsat)"
            elif r["known_finding"]:
                tag = "FINDING (sat)"
            else:
                tag = "FAIL [REGRESSION] (sat)"
            print(f"  - {r['id']}: {tag}")
            if r["counterexample_trace"]:
                for line in r["counterexample_trace"]:
                    print(f"      {line}")
        print("\n[2] Broken-Variant Mutation Sensitivity (must fail when guard removed)")
        for m in mutation_results:
            print(f"  - {m['name']} -> {m['target_prop']}: {'CAUGHT (sat)' if m['caught'] else 'MISSED'}")
        if not args.skip_code:
            print(f"\n[3] Live Python Code Guards ({sum(g['passed'] for g in guard_results)}/{len(guard_results)} passed)")
            for g in guard_results:
                status_str = "PASS" if g["passed"] else "FAIL"
                print(f"  - [{status_str}] {g['property']} :: {g['check']} ({g['detail']})")
            if finding_repros:
                print("\n[4] Live Code Reproduction of Z3 Findings")
                for fr in finding_repros:
                    tag = "CONFIRMED IN CODE" if fr["reproduced_in_code"] else "NOT REPRODUCED (CHECK DRIFT)"
                    print(f"  - [{tag}] {fr['property']}: {fr['detail']}")
        if regressions:
            print("\nREGRESSIONS / DRIFT DETECTED:")
            for reg in regressions:
                print(f"  * {reg}")
        elif active_findings:
            print(f"\nSUMMARY: 0 regressions; {len(active_findings)} active protocol findings confirmed in both Z3 and live code (exit 2).")
        else:
            print("\nSUMMARY: ALL PROPERTIES PASSED with 0 active findings (exit 0).")

    if regressions:
        return 1
    if active_findings:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
