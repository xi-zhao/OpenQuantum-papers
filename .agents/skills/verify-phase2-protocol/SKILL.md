---
name: verify-phase2-protocol
description: "Formally verify the LiangGuang Twin Phase 2 pre-registered scientific adjudication and anti-leakage protocol (liangguang-twin/liangguang/phase2/{intake,pilot,seal,adjudicate}.py and callers of paired_confirmation_verdict) using Z3 bounded model checking plus live executable witness replay. Use whenever modifying Phase 2 intake, pilot readiness gating, sealing/hashing, confirmation census, anti-leakage auditing, or paired confirmation verdict logic."
---

# Verify LiangGuang Twin Phase 2 Protocol

This skill verifies the scientific integrity and anti-leakage state machine of LiangGuang Twin's Phase 2 confirmation workflow (`init -> pilot -> seal -> confirmation -> adjudicate`).

It combines:
1. **Z3 (`QF_UFLIA`) bounded model checking** over all reachable interleavings of 14 protocol and tampering actions up to depth `K = 8` (`liangguang-twin/tools/formal/phase2_protocol.smt2`).
2. **11 broken-variant mutation checks** proving every guarded Z3 property fails when its corresponding guard is removed.
3. **28 live Python code guards** executed directly against `liangguang.phase2` on temporary packs (`liangguang-twin/tools/formal/verify_phase2_protocol.py`).

## Coverage Record & Sync Commit

- **Sync commit:** `e385f444b4b72dc0d48b527c0e6e7aea2edfb8b9`
- **Model file:** `liangguang-twin/tools/formal/phase2_protocol.smt2`
- **Runner script:** `liangguang-twin/tools/formal/verify_phase2_protocol.py`
- **Tool version verified with:** `Z3 version 4.15.4 - 64 bit` (`/opt/homebrew/bin/z3`) and `liangguang-twin/.venv/bin/python` (Python 3.12)

### Covered Files and Functions

| File | Covered Functions | Role in Protocol |
| --- | --- | --- |
| `liangguang-twin/liangguang/phase2/intake.py` | `init_phase2_pack`, `_check_row`, `validate_phase2_intake`, `digest`, `serialized`, `timestamp` | Five-file intake schema validation, `data_origin` checking, pilot split disjointness (`pilot_train` / `pilot_holdout` / `pilot_control`), confirmation rebuild ID non-reuse against pilot, monotonic timestamp checks |
| `liangguang-twin/liangguang/phase2/pilot.py` | `run_phase2_pilot`, `pilot_analysis`, `_analyse`, `required_n` | Pilot holdout readiness gate (`pilot_gate_passed`), power sizing (`required_confirmation_rebuilds`), design freeze selection, writing `pilot_report.json` |
| `liangguang-twin/liangguang/phase2/seal.py` | `commitment`, `_schedule`, `create_sealed_preregistration` | Non-overwriting seal lock (`FileExistsError`), empty confirmation table check, recomputed `pilot_report.json` equality check, `allow_unready_pilot` override restriction to `synthetic_dry_run`, SHA-256 commitment receipt (`seal_sha256.txt`) and randomized `acquisition_schedule.csv` |
| `liangguang-twin/liangguang/phase2/adjudicate.py` | `_census`, `_score`, `paired_confirmation_verdict`, `_audit`, `adjudicate_phase2_confirmation` | Seal digest and optional `trusted_digest` verification, manifest structural & provenance cross-checks against `inventory.json` and `pilot_report.json`, post-seal artifact hash checks, confirmation census completeness/chronology/prefix check, sample-size & control gates, final verdict and `verdict_scope` / `dry_run_only` assignment |

Also re-run this check if you change any caller of `paired_confirmation_verdict` or `commitment`, notably `liangguang-twin/liangguang/env/exploration_verdict.py` or `liangguang-twin/liangguang/phase2/dry_run.py`.

### Quick Check: Does Your Change Touch Covered Code?

Run from the repository root (`/Users/xizhao/orca/workspaces/OpenQuantum-papers/量光孪生`):

```bash
git diff --name-only e385f444b4b72dc0d48b527c0e6e7aea2edfb8b9 -- \
  liangguang-twin/liangguang/phase2/intake.py \
  liangguang-twin/liangguang/phase2/pilot.py \
  liangguang-twin/liangguang/phase2/seal.py \
  liangguang-twin/liangguang/phase2/adjudicate.py
git status --short -- \
  liangguang-twin/liangguang/phase2/intake.py \
  liangguang-twin/liangguang/phase2/pilot.py \
  liangguang-twin/liangguang/phase2/seal.py \
  liangguang-twin/liangguang/phase2/adjudicate.py
```

If either command prints any file (or you touched `liangguang-twin/liangguang/env/exploration_verdict.py`), run the verifier before finishing your change.

## How to Run

From the repository root (`/Users/xizhao/orca/workspaces/OpenQuantum-papers/量光孪生`):

```bash
liangguang-twin/.venv/bin/python liangguang-twin/tools/formal/verify_phase2_protocol.py
```

- Typical runtime: **~1.9 seconds** (requires `z3` on `PATH`; on macOS install via `brew install z3`).
- Machine-readable JSON output: append `--json`.
- Deeper bound check (slower): append `--steps 10`.
- Model-only check (skips live Python witnesses): append `--skip-code`.

Also run the Phase 2 unit test suite after any edit to `liangguang/phase2/`:

```bash
liangguang-twin/.venv/bin/pytest liangguang-twin/tests/test_p2_s1_protocol_and_adjudicator.py
```

## Interpreting Exit Codes & Output

- **Exit `0` (clean baseline)**: All 9 Z3 properties hold (`unsat`), all 11/11 broken-variant mutations are caught (`sat`), all 28/28 live Python code guards pass, and 0 findings remain.
- **Exit `2`**: 0 regressions, but one or more properties marked `known_finding=True` remain open in both Z3 and live code (none currently).
- **Exit `1` (BLOCKING)**: One or more of:
  - A guarded Z3 property failed (`FAIL [REGRESSION] (sat)`),
  - A broken-variant mutation was missed (`MISSED`),
  - A live Python code guard failed (`[FAIL]`),
  - Model/code drift on a tracked finding, or
  - Reachability sanity failed (`CONFIRMED_PHYSICAL_ADVANTAGE` became unreachable in the model).

The header also prints `in_sync=True/False`. When you edit covered files mid-change, `in_sync=False` warns which covered files differ from `SYNC_COMMIT` so you audit whether `phase2_protocol.smt2` needs an update before committing.

## Properties Verified (All 9 Guarded — `unsat` in Z3 and `PASS` in Live Code)

| Property | Plain-Word Promise | Harm Prevented |
| --- | --- | --- |
| `P1a_NoSyntheticPromotion_TrustedDigest` | With external `trusted_digest` custody, a pack sealed from `synthetic_dry_run` never receives `verdict_scope=partner_lab_confirmation` or `dry_run_only=False`. | Mistaking synthetic dry-run data for real lab measurements. |
| `P1b_NoSyntheticPromotion_NoTrustedDigest` | Even without external `trusted_digest`, when `inventory.json` and `pilot_report.json` on disk declare `synthetic_dry_run`, adjudication never reports `partner_lab_confirmation` or `dry_run_only=False`. | Forging `sealed_preregistration.json` + `seal_sha256.txt` to disguise a synthetic pack as measured lab data. |
| `P2a_NoUnreadyPilotPromotion_TrustedDigest` | With external `trusted_digest` custody, a pack sealed with `allow_unready_pilot=True` never receives `CONFIRMED_PHYSICAL_ADVANTAGE` or `INSTRUMENT_IMPROVEMENT_ONLY`. | Reporting confirmatory advantage from an unready pilot. |
| `P2b_NoUnreadyPilotPromotion_NoTrustedDigest` | Even without external `trusted_digest`, when `pilot_report.json` on disk records `pilot_gate_passed=False`, adjudication never awards `CONFIRMED_PHYSICAL_ADVANTAGE` or `INSTRUMENT_IMPROVEMENT_ONLY`. | Re-signing `sealed_preregistration.json` with `pilot_gate_overridden=False` to bypass a failed pilot gate. |
| `P3_NoTamperedArtifactApproval_TrustedDigest` | With external `trusted_digest` custody, post-seal modification of any of the 8 sealed files or delete-and-reseal forces `PROTOCOL_VIOLATION`. | Post-hoc editing of calibration, pilot data, schedule, or manifest. |
| `P4_NoLeakageOrCensusBypass` | Pilot split overlap, pilot rebuild ID reuse, confirmation timestamps `<=` pilot max or seal timestamp, missing confirmation file, partial/gapped/out-of-order rebuilds, or exceeding `planned_n` always force `PROTOCOL_VIOLATION`. | Data leakage, optional stopping, or cherry-picking rebuilds. |
| `P5_NoUnderpoweredOrFailedControlConfirmation` | `CONFIRMED_PHYSICAL_ADVANTAGE` requires `completed_n >= max(pilot_report required_n, manifest required_n, planned_n)`, non-overridden pilot gate, primary LCB `> margin`, signed mechanism check, matched flux/exposure budgets, leave-one-APD-out, and low-count retention. | Promoting an underpowered, control-failing, or manifest-forged run to physical advantage. |
| `P6a_ValidMeasuredScope_TrustedDigest` | With external `trusted_digest` custody, `verdict_scope=partner_lab_confirmation` implies `data_origin=partner_lab_measured` and `dry_run_only=False`. | Contradictory provenance metadata on partner-lab reports. |
| `P6b_NoInvalidOriginScopePromotion` | A manifest with an unrecognized `data_origin` value always produces `PROTOCOL_VIOLATION`, `dry_run_only=True`, and never `verdict_scope=partner_lab_confirmation`. | Malformed provenance strings falling into `partner_lab_confirmation`. |

## Scope, Bounds, and Exclusions

- **Verified scope**: All reachable sequences of up to `K = 8` atomic protocol/tamper actions (with `stutter` covering all shorter traces `1..7`), integer rebuild counts (`required_n` in `[3, 10]`, `planned_n` in `[1, 10]`, `completed_n` in `[0, 12]`), and all combinations of boolean statistical/control gate outcomes.
- **Model assumptions**:
  - SHA-256 (`digest`, `commitment`) is modeled as an ideal collision-resistant hash using monotonic version integers.
  - Each protocol API call (`init_phase2_pack`, `run_phase2_pilot`, `create_sealed_preregistration`, `adjudicate_phase2_confirmation`) is modeled as one atomic step.
- **Explicitly excluded (not proved by this check)**:
  - Floating-point numerical accuracy of `scipy.stats.t` confidence intervals, `required_n` power calculations, and `pilot.py` least-squares fitting.
  - OS filesystem concurrency/crash behavior (`_history_lock` / `fcntl.flock` partial writes across simultaneous processes).
  - External custody/key-management procedures that supply `trusted_digest` to `adjudicate_phase2_confirmation`.

## Telling a Real Bug from a Modeling Error

When the verifier exits `1`, follow this checklist before editing either code or model:

1. **Section `[3]` Live Python Code Guard failed (`[FAIL]`), while `[1]` Z3 still passed (`unsat`)**:
   - **Real code bug** (or an intentional behavior change that broke a protocol invariant). Open the referenced function in `liangguang/phase2/` and inspect why the guard stopped holding on real packs.
2. **Section `[1]` Z3 guarded property failed (`FAIL [REGRESSION] (sat)`):**
   - Read the printed step sequence (`step 0: ... final: ...`) and check whether that exact sequence is legally executable in `liangguang/phase2/{intake,pilot,seal,adjudicate}.py`.
   - If you can reproduce the sequence in Python against `adjudicate_phase2_confirmation`, it is a **real protocol bug** — fix the code or keep it failing (do NOT weaken the property).
   - If the real Python code actually rejects one of the steps in the trace (e.g., an added precondition in `seal.py` wasn't encoded in `phase2_protocol.smt2`), it is a **modeling error** — update `phase2_protocol.smt2` so the transition matches the code line-for-line, and add a matching live witness in `_check_real_code()`.
3. **Section `[2]` Mutation `MISSED`:**
   - The SMT snippet changed or defense-in-depth made the mutated guard redundant. Inspect `MUTATIONS` in `verify_phase2_protocol.py` and confirm every guarded property still fails when its guard layer is removed.

## Updating the Verification After an Intended Change

When you intentionally change `liangguang/phase2/{intake,pilot,seal,adjudicate}.py`:

1. **Mirror the code change in `liangguang-twin/tools/formal/phase2_protocol.smt2`**:
   - Keep each SMT branch traceable to specific file names and lines in `intake.py`, `pilot.py`, `seal.py`, and `adjudicate.py`.
   - Never weaken a property in `PROPERTIES` to make a broken guard pass.
2. **Keep mutation checks and live guards aligned**:
   - Ensure every guarded property has at least one mutation in `MUTATIONS` that fails (`sat`) and at least one live guard in `_check_real_code()`.
3. **Re-run and verify**:
   - Run `liangguang-twin/.venv/bin/python liangguang-twin/tools/formal/verify_phase2_protocol.py` (expect exit `0`).
   - Run `liangguang-twin/.venv/bin/pytest liangguang-twin/tests/test_p2_s1_protocol_and_adjudicator.py`.
   - Run `ruff check liangguang-twin/liangguang/phase2 liangguang-twin/tools/formal/verify_phase2_protocol.py liangguang-twin/tests/test_p2_s1_protocol_and_adjudicator.py`.
4. **Advance `SYNC_COMMIT` ONLY after confirming alignment**:
   - Once the code + model updates are committed, confirm every covered function matches `phase2_protocol.smt2` at that commit, and then update `SYNC_COMMIT` in BOTH:
     - `liangguang-twin/tools/formal/verify_phase2_protocol.py` (`SYNC_COMMIT = "<new-full-sha>"`)
     - This file (`.agents/skills/verify-phase2-protocol/SKILL.md`, Coverage Record & `git diff` snippet).
   - Never advance `SYNC_COMMIT` blindly without auditing the diff against `phase2_protocol.smt2`.
