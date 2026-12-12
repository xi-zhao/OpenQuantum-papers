"""Acceptance of the Phase 2 protocol on explicitly synthetic acquisition files."""

import csv
import json
import shutil
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import nct, t

from liangguang.phase2 import (
    adjudicate_phase2_confirmation,
    create_sealed_preregistration,
    generate_phase2_dry_run_pack,
    init_phase2_pack,
    run_phase2_pilot,
    validate_phase2_intake,
)
from liangguang.phase2.adjudicate import CONFIRMED, INSTRUMENT, NULL, VIOLATION
from liangguang.phase2.intake import (
    BG,
    CONF,
    FIELDS,
    INV,
    MEASURED,
    PILOT,
    PORT,
    SYNTH,
    csv_text,
    serialized,
    timestamp,
)
from liangguang.phase2.seal import MANIFEST, RECEIPT, SCHEDULE, commitment


def load(root, name):
    with (root / name).open() as stream:
        return list(csv.DictReader(stream))


def save(root, name, rows):
    (root / name).write_text(csv_text(FIELDS[name], rows))


@pytest.fixture(scope="module")
def positive(tmp_path_factory):
    path = tmp_path_factory.mktemp("sealed")
    generate_phase2_dry_run_pack(path)
    return path


@pytest.fixture
def pack(positive, tmp_path):
    return shutil.copytree(positive, tmp_path / "copy")


def unseal_fixture(pack):
    for name in (MANIFEST, RECEIPT, SCHEDULE):
        (pack / name).unlink()
    save(pack, CONF, [])


def test_template(tmp_path):
    init_phase2_pack(tmp_path)
    assert {p.name for p in tmp_path.iterdir()} == {
        INV,
        PORT,
        BG,
        PILOT,
        CONF,
        "README_INTAKE.txt",
    }
    for name, fields in FIELDS.items():
        assert (tmp_path / name).read_text().splitlines() == [",".join(fields)]
    with pytest.raises(FileExistsError):
        init_phase2_pack(tmp_path)


@pytest.mark.parametrize(
    "file,col,value",
    [
        (PILOT, "apd_0", "-1"),
        (PILOT, "apd_3", "NaN"),
        (PILOT, "exposure_s", "0"),
        (PORT, "transmission", "1.01"),
        (PORT, "provenance", "unknown"),
        (PILOT, "incident_trials", ""),
        (CONF, "timestamp", "2026-01-02T12:00:00"),
        (BG, "dead_time_ns", "inf"),
        (CONF, "apd_1", "1.5"),
    ],
)
def test_bad_intake(pack, file, col, value):
    rows = load(pack, file)
    rows[0][col] = value
    if col == "incident_trials":
        rows[0].update(flux_ref_counts="", flux_ref_eff="")
        col = "flux_ref_counts"
    save(pack, file, rows)
    result = validate_phase2_intake(pack)
    assert not result.valid
    assert any(
        (e["file"], e["column"], e["line"]) == (file, col, 2) for e in result.violations
    )


def test_duplicate_order(pack):
    rows = load(pack, CONF)
    rows[1]["acquisition_order"] = rows[0]["acquisition_order"]
    save(pack, CONF, rows)
    assert any(
        e["line"] == 3 and e["column"] == "acquisition_order"
        for e in validate_phase2_intake(pack).violations
    )


def test_pilot_blindness_and_exact_power(pack, monkeypatch):
    before = (pack / "pilot_report.json").read_bytes()
    (pack / CONF).write_bytes(b"corrupted confirmation")
    read = Path.read_bytes

    def protected(path):
        assert path != pack / CONF
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", protected)
    r = run_phase2_pilot(pack)
    assert before == (pack / "pilot_report.json").read_bytes()
    assert r["pilot_gate_passed"] and 0 <= r["holdout_abs_count_mape"] <= 0.05
    assert r["file_hashes"].keys() == {PORT, BG, INV, PILOT}
    n = r["required_confirmation_rebuilds"]

    def power(n):
        return nct.sf(
            t.isf(0.05, n - 1), n - 1, np.sqrt(n) * 0.1 / r["paired_improvement_sd"]
        )

    assert n >= 3 and power(n) >= 0.80 and (n == 3 or power(n - 1) < 0.8)


def test_biased_holdout_and_override(pack):
    unseal_fixture(pack)
    rows = load(pack, PILOT)
    for r in rows:
        if r["split"] == "pilot_holdout":
            r["apd_2"] = str(int(r["apd_2"]) // 2)
    save(pack, PILOT, rows)
    report = run_phase2_pilot(pack)
    assert (
        not report["pilot_gate_passed"]
        and "holdout_abs_count_mape" in report["gate_blockers"][0]
    )
    with pytest.raises(ValueError, match="gate failed"):
        create_sealed_preregistration(pack)
    seal = create_sealed_preregistration(pack, allow_unready_pilot=True)
    assert seal["pilot_gate_overridden"] and seal["dry_run_only"]


@pytest.mark.parametrize(
    "scenario,expected",
    [
        ("positive_mechanism", CONFIRMED),
        ("instrument_only", INSTRUMENT),
        ("null_effect", NULL),
        ("pilot_reuse", VIOLATION),
        ("tampered_seal", VIOLATION),
    ],
)
def test_dry_run_scenarios(tmp_path, scenario, expected):
    r = generate_phase2_dry_run_pack(tmp_path, scenario=scenario)
    assert r["verdict"] == expected
    assert r["data_origin"] == "synthetic_dry_run" and r["dry_run_only"] is True
    assert r["verdict_scope"] == "dry_run_protocol_verification_only"
    assert r == json.loads((tmp_path / "adjudication_report.json").read_text())
    assert expected in (tmp_path / "adjudication_report.md").read_text()
    if expected == CONFIRMED:
        x = np.array([v["relative_improvement"] for v in r["rebuild_results"]])
        assert r["lcb_95"] == pytest.approx(
            x.mean() - t.isf(0.05, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
        )
        assert (
            r["mechanism_passed"]
            and r["flux_or_single_gain_null_rejected"]
            and r["low_count_discard_null_rejected"]
        )
    if expected == INSTRUMENT:
        assert r["lcb_95"] > 0.1 and not r["mechanism_passed"]


@pytest.mark.parametrize(
    "name,reason",
    [
        (INV, "pilot_modified_after_seal"),
        (PILOT, "pilot_modified_after_seal"),
        (BG, "pilot_modified_after_seal"),
        (PORT, "pilot_modified_after_seal"),
        (MANIFEST, "seal_tampered"),
        (SCHEDULE, "schedule_tampered"),
    ],
)
def test_tampering(pack, name, reason):
    with (pack / name).open("ab") as out:
        out.write(b" ")
    r = adjudicate_phase2_confirmation(pack)
    assert r["verdict"] == VIOLATION and reason in r["violations"]


@pytest.mark.parametrize("field", ["batch_id", "rebuild_id", "timestamp"])
def test_leakage(pack, field):
    rows = load(pack, CONF)
    rows[0][field] = (
        json.loads((pack / MANIFEST).read_bytes())["sealed_at_utc"]
        if field == "timestamp"
        else load(pack, PILOT)[0][field]
    )
    save(pack, CONF, rows)
    seal = json.loads((pack / MANIFEST).read_bytes())
    data = validate_phase2_intake(pack, require_confirmation=True, sealed_manifest=seal)
    assert not data.anti_leakage_passed and any(
        e["line"] == 2 and e["column"] == field for e in data.violations
    )
    r = adjudicate_phase2_confirmation(pack)
    assert (
        r["verdict"] == VIOLATION
        and "pilot_reused_or_timestamp_violation" in r["violations"]
    )


def test_underpowered_exposures_not_rebuilds(pack):
    save(
        pack,
        CONF,
        [r for r in load(pack, CONF) if r["rebuild_id"] == "rebuild_confirm_01"],
    )
    r = adjudicate_phase2_confirmation(pack)
    assert r["verdict"] == NULL and r["n_confirm_rebuilds"] == 1 and r["lcb_95"] is None


def test_partial_rebuild_is_violation(pack):
    save(pack, CONF, load(pack, CONF)[1:])
    assert adjudicate_phase2_confirmation(pack)["verdict"] == VIOLATION


def test_flux_check_is_an_independent_control(pack):
    rows = load(pack, CONF)
    for row in rows:
        if row["arm_label"] == "flux_check":
            row["flux_ref_counts"] = "0"
    save(pack, CONF, rows)
    r = adjudicate_phase2_confirmation(pack)
    assert r["verdict"] == INSTRUMENT and not r["flux_or_single_gain_null_rejected"]


def test_cannot_reseal_or_seal_after_confirmation(pack):
    with pytest.raises(FileExistsError):
        create_sealed_preregistration(pack)
    (pack / MANIFEST).unlink()
    with pytest.raises(ValueError, match="empty confirmation"):
        create_sealed_preregistration(pack)


def test_noisy_rebuild_fails_power_gate(pack):
    rows = load(pack, PILOT)
    for row in rows:
        if row["rebuild_id"] == "mount_0" and row["arm_label"] == "candidate":
            row["apd_1"] = str(round(int(row["apd_1"]) * 1.1))
    save(pack, PILOT, rows)
    report = run_phase2_pilot(pack)
    assert report["required_confirmation_rebuilds"] > 50
    assert not report["pilot_gate_passed"] and any(
        "exceeds 50" in b for b in report["gate_blockers"]
    )


@pytest.mark.parametrize("case", ["single_rebuild", "no_holdout", "split_reuse"])
def test_independent_pilot_splits(pack, case):
    rows = load(pack, PILOT)
    if case == "single_rebuild":
        for row in rows:
            if row["split"] == "pilot_train":
                row["rebuild_id"] = "single"
    elif case == "no_holdout":
        rows = [r for r in rows if r["split"] == "pilot_train"]
    else:
        rows[-1]["rebuild_id"] = rows[0]["rebuild_id"]
    save(pack, PILOT, rows)
    r = run_phase2_pilot(pack)
    assert not r["pilot_gate_passed"] and r["gate_blockers"]


def test_trusted_digest_and_pilot_report(pack):
    r = adjudicate_phase2_confirmation(pack, trusted_digest="0" * 64)
    assert r["verdict"] == VIOLATION and "seal_tampered" in r["violations"]
    with (pack / "pilot_report.json").open("a") as out:
        out.write(" ")
    r = adjudicate_phase2_confirmation(pack)
    assert "pilot_modified_after_seal" in r["violations"]


def test_empty_valid_confirmation_is_underpowered(pack):
    save(pack, CONF, [])
    r = adjudicate_phase2_confirmation(pack)
    assert r["verdict"] == NULL and r["n_confirm_rebuilds"] == 0 and r["lcb_95"] is None


def test_missing_confirmation_file_fails_integrity(pack):
    (pack / CONF).unlink()
    r = adjudicate_phase2_confirmation(pack)
    assert r["verdict"] == VIOLATION


def test_seal_recomputes_pilot_and_checks_inventory(pack):
    unseal_fixture(pack)
    report_file = pack / "pilot_report.json"
    r = json.loads(report_file.read_bytes())
    r["required_confirmation_rebuilds"] += 1
    report_file.write_text(json.dumps(r))
    with pytest.raises(ValueError, match="recomputed pilot"):
        create_sealed_preregistration(pack)
    inventory = json.loads((pack / INV).read_bytes())
    for item in inventory["items"]:
        if item["component_type"] == "APD":
            item["quantity"] = 3
    (pack / INV).write_text(json.dumps(inventory))
    run_phase2_pilot(pack)
    with pytest.raises(ValueError, match="incompatible with inventory"):
        create_sealed_preregistration(pack)


def _resign_manifest(pack, **updates):
    sealed = json.loads((pack / MANIFEST).read_bytes())
    sealed.update(updates)
    digest_hex = commitment(sealed)
    sealed["seal_sha256"] = digest_hex
    (pack / MANIFEST).write_text(serialized(sealed))
    (pack / RECEIPT).write_text(digest_hex + "\n")


def _repopulate_confirmation(pack, saved_conf, sealed):
    t0 = timestamp(sealed["sealed_at_utc"])
    sched = load(pack, SCHEDULE)
    by_slot = {
        (r["rebuild_id"], r["arm_label"], r["input_label"]): r for r in saved_conf
    }
    rows = []
    for idx, job in enumerate(sched):
        row = dict(by_slot[(job["rebuild_id"], job["arm_label"], job["input_label"])])
        row["acquisition_order"] = job["acquisition_order"]
        row["timestamp"] = (t0 + timedelta(seconds=(idx + 1) * 100)).isoformat()
        rows.append(row)
    save(pack, CONF, rows)


def test_forged_manifest_origin_and_invalid_origin_cannot_promote(pack):
    _resign_manifest(pack, data_origin=MEASURED, dry_run_only=False)
    r = adjudicate_phase2_confirmation(pack)
    assert r["verdict"] == VIOLATION and "seal_tampered" in r["violations"]
    assert r["data_origin"] == SYNTH and r["dry_run_only"] is True
    assert r["verdict_scope"] == "dry_run_protocol_verification_only"

    _resign_manifest(pack, data_origin=SYNTH, dry_run_only=False)
    r_flag = adjudicate_phase2_confirmation(pack)
    assert r_flag["verdict"] == VIOLATION and "seal_tampered" in r_flag["violations"]
    assert r_flag["dry_run_only"] is True

    _resign_manifest(pack, data_origin="corrupted_origin", dry_run_only=True)
    r_bad = adjudicate_phase2_confirmation(pack)
    assert r_bad["verdict"] == VIOLATION and "seal_tampered" in r_bad["violations"]
    assert r_bad["dry_run_only"] is True
    assert r_bad["verdict_scope"] != "partner_lab_confirmation"

    _resign_manifest(
        pack, data_origin=SYNTH, dry_run_only=True, required_confirmation_rebuilds=1
    )
    r_req = adjudicate_phase2_confirmation(pack)
    assert r_req["verdict"] == VIOLATION and "seal_tampered" in r_req["violations"]


def test_forged_manifest_cannot_bypass_unready_pilot_without_trusted_digest(pack):
    saved_conf = load(pack, CONF)
    unseal_fixture(pack)
    rows = load(pack, PILOT)
    for row in rows:
        if row["split"] == "pilot_holdout":
            row["apd_2"] = str(int(row["apd_2"]) // 2)
    save(pack, PILOT, rows)
    report = run_phase2_pilot(pack)
    assert not report["pilot_gate_passed"]
    sealed = create_sealed_preregistration(pack, allow_unready_pilot=True, seed=42)
    _repopulate_confirmation(pack, saved_conf, sealed)
    assert adjudicate_phase2_confirmation(pack)["verdict"] == NULL

    _resign_manifest(pack, pilot_gate_overridden=False)
    r = adjudicate_phase2_confirmation(pack)
    assert r["verdict"] == VIOLATION and "seal_tampered" in r["violations"]


def test_consistent_measured_pack_receives_partner_lab_confirmation(pack):
    saved_conf = load(pack, CONF)
    unseal_fixture(pack)
    inv = json.loads((pack / INV).read_bytes())
    inv.update(data_origin=MEASURED, dry_run_only=False)
    (pack / INV).write_text(serialized(inv))
    pr = run_phase2_pilot(pack)
    assert pr["pilot_gate_passed"] and pr["data_origin"] == MEASURED
    sealed = create_sealed_preregistration(pack, seed=42)
    _repopulate_confirmation(pack, saved_conf, sealed)
    r = adjudicate_phase2_confirmation(pack, trusted_digest=sealed["seal_sha256"])
    assert r["verdict"] == CONFIRMED and not r["violations"]
    assert r["data_origin"] == MEASURED and r["dry_run_only"] is False
    assert r["verdict_scope"] == "partner_lab_confirmation"
