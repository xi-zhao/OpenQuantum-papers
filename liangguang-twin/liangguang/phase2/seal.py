"""Freeze the pilot-selected instruments, exposure census and signed predictions."""

import json
from pathlib import Path
import random

import numpy as np
from scipy.stats import t

from liangguang.core.types import BenchState
from liangguang.discovery.baselines import polar_baselines
from liangguang.discovery.inventory import InventorySpec, audit_bench_against_inventory
from liangguang.discovery.novelty import canonical_topology_hash
from liangguang.trajectories.store import _history_lock

from .intake import (
    BG,
    CONF,
    PILOT,
    PORT,
    SYNTH,
    atomic_write,
    csv_text,
    digest,
    now,
    serialized,
    timestamp,
    validate_phase2_intake,
)
from .pilot import ARMS, PROBES, ROLES, pilot_analysis, predicted

MANIFEST = "sealed_preregistration.json"
SCHEDULE = "acquisition_schedule.csv"
RECEIPT = "seal_sha256.txt"
SCHEDULE_FIELDS = [
    "rebuild_id",
    "batch_id",
    "acquisition_order",
    "arm_label",
    "intervention_label",
    "input_label",
    "setting_json",
    "incident_budget",
    "exposure_s",
]


def commitment(manifest):
    payload = {k: v for k, v in manifest.items() if k != "seal_sha256"}
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return digest(encoded.encode())


def _instrument(report, inventory, role):
    model = report["selected"][role]
    config, name = model["setting"], model["design_id"]
    if "bench_json" in config:
        bench = BenchState.model_validate(config["bench_json"])
    else:
        catalog = polar_baselines()
        if name not in catalog:
            raise ValueError(f"{name} needs an explicit bench_json")
        bench = catalog[name]
    audit = audit_bench_against_inventory(bench, inventory)
    if not audit["passed"]:
        raise ValueError(f"{name} incompatible with inventory: {audit['violations']}")
    ports = sorted(c.id for c in bench.components if c.type.value == "APD")
    if len(ports) != 4:
        raise ValueError("this track requires four simultaneous APDs")
    row = dict(
        incident_trials=report["incident_budget"], exposure_s=report["exposure_s"]
    )
    return {
        role + "_id": name,
        "bench_json": bench.model_dump(mode="json"),
        "bom": audit["usage"],
        "topology_hash": canonical_topology_hash(bench),
        "apd_order": ports,
        "setting": config,
        "matrix": model["matrix"],
        "expected_absolute_port_counts": {
            label: predicted(
                dict(row, input_label=label), report["hardware"], model["matrix"]
            ).tolist()
            for label in PROBES
        },
    }


def _schedule(report, seed, n):
    rng = random.Random(seed)
    rows = []
    for i in range(1, n + 1):
        exposures = [(arm, probe) for arm in ARMS for probe in PROBES] + [
            ("flux_check", "H")
        ]
        rng.shuffle(exposures)
        for order, (arm, probe) in enumerate(exposures, 1):
            config = (
                {}
                if arm == "flux_check"
                else report["selected"][arm.removeprefix("intervention_")][
                    "intervention_setting"
                    if arm.startswith("intervention_")
                    else "setting"
                ]
            )
            mode = (
                "flux_check"
                if arm == "flux_check"
                else ("common" if arm.startswith("intervention_") else "independent")
            )
            rows.append(
                dict(
                    rebuild_id=f"rebuild_confirm_{i:02}",
                    batch_id=f"batch_confirm_{i:02}",
                    acquisition_order=order,
                    arm_label=arm,
                    intervention_label=mode,
                    input_label=probe,
                    setting_json=json.dumps(config, sort_keys=True),
                    incident_budget=report["incident_budget"],
                    exposure_s=report["exposure_s"],
                )
            )
    return csv_text(SCHEDULE_FIELDS, rows)


def create_sealed_preregistration(
    pack_dir,
    *,
    track_id=None,
    seed=42,
    max_evals=12,
    n_confirm_rebuilds=None,
    allow_unready_pilot=False,
):
    root = Path(pack_dir)
    with _history_lock(root / MANIFEST):
        if (root / MANIFEST).exists():
            raise FileExistsError("protocol already sealed")
        data = validate_phase2_intake(root)
        if not data.valid or data.rows[CONF]:
            raise ValueError(
                "seal requires valid intake and an empty confirmation table"
            )
        report_bytes = (root / "pilot_report.json").read_bytes()
        report = json.loads(report_bytes)
        track = track_id or report["track_id"]
        fresh = pilot_analysis(
            data,
            track,
            report["target_min_improvement"],
            report["alpha"],
            report["target_power"],
        )
        if fresh != report:
            raise ValueError("pilot report differs from recomputed pilot analysis")
        overridden = not report["pilot_gate_passed"]
        if overridden and not (allow_unready_pilot and report["data_origin"] == SYNTH):
            raise ValueError("pilot gate failed: " + str(report["gate_blockers"]))
        required = report["required_confirmation_rebuilds"]
        if not required or "selected" not in report:
            raise ValueError("insufficient pilot evidence to freeze a design")
        if sum(map(len, report["selection_scores"].values())) > max_evals:
            raise ValueError("registered pilot design pool exceeds max_evals")
        planned = min(required, 50) if overridden else required
        n = planned if n_confirm_rebuilds is None else n_confirm_rebuilds
        if type(n) is not int or n < 1:
            raise ValueError("positive integer n_confirm_rebuilds required")
        inventory = InventorySpec(items=data.inventory["items"])
        designs = {r: _instrument(report, inventory, r) for r in ROLES}
        if designs["candidate"]["bench_json"] == designs["baseline"]["bench_json"]:
            raise ValueError("identical candidate and baseline instruments")
        deltas = report["pilot_intervention_deltas"]
        mean = float(np.mean(deltas))
        if mean == 0:
            raise ValueError("no signed pilot intervention prediction")
        radius = float(
            t.isf(report["alpha"] / 2, len(deltas) - 1)
            * np.std(deltas, ddof=1)
            * np.sqrt(1 + 1 / len(deltas))
        )
        pilot_ids = {
            key: {row[key] for _, row in data.rows[PILOT]}
            for key in ("batch_id", "rebuild_id")
        }
        for i in range(1, n + 1):
            if (
                f"batch_confirm_{i:02}" in pilot_ids["batch_id"]
                or f"rebuild_confirm_{i:02}" in pilot_ids["rebuild_id"]
            ):
                raise ValueError("planned confirmation ID already present in pilot")
        schedule = _schedule(report, seed, n)
        # Freeze only after selection and schedule construction have finished.
        # Detect edits or confirmation acquired during pilot recomputation.
        for name, original in data.file_hashes.items():
            if digest((root / name).read_bytes()) != original:
                raise ValueError(f"{name} changed during sealing")
        if (root / "pilot_report.json").read_bytes() != report_bytes:
            raise ValueError("pilot report changed during sealing")
        instant = now()
        if any(
            timestamp(row["timestamp"]) >= timestamp(instant)
            for name in (PILOT, PORT, BG)
            for _, row in data.rows[name]
        ):
            raise ValueError("pilot calibration and acquisition must precede seal")
        sealed = dict(
            protocol_version=1,
            track_id=track,
            sealed_at_utc=instant,
            seed=seed,
            max_evals=max_evals,
            data_origin=report["data_origin"],
            dry_run_only=report["dry_run_only"],
            pilot_gate_overridden=overridden,
            pilot_file_hashes=report["file_hashes"],
            pilot_report_sha256=digest(report_bytes),
            hardware=report["hardware"],
            selection_scores=report["selection_scores"],
            **designs,
            primary_endpoint="Within-rebuild worst-probe mean squared Bloch-vector error (Z,X,Y), unit-ball projected. Paired fractional MSE reduction.",
            target_min_improvement=report["target_min_improvement"],
            min_meaningful_effect=report["target_min_improvement"],
            alpha=report["alpha"],
            target_power=report["target_power"],
            primary_test_alpha=report["primary_test_alpha"],
            power_alternative_improvement=report["power_alternative_improvement"],
            required_confirmation_rebuilds=required,
            n_confirm_rebuilds=n,
            incident_budget=report["incident_budget"],
            exposure_s=report["exposure_s"],
            budget_relative_tolerance=0.01,
            stopping_rule="Collect all scheduled rebuilds. Only an intact chronological prefix can receive an underpowered analysis.",
            schedule_sha256=digest(schedule.encode()),
            sealed_intervention=dict(
                name="common_mode_vs_independent_drift",
                contrast="fractional advantage under independent minus common drift",
                predicted_signed_delta=mean,
                expected_sign=int(np.sign(mean)),
                ci_low=mean - radius,
                ci_high=mean + radius,
                flux_or_single_gain_null="Matched incident and exposure budgets, independent flux check, and positive rebuild-level LCB after omission of each APD.",
                low_count_discard_null="Every preassigned exposure, including zero-count records, contributes to the fixed six-probe endpoint and its all-exposure LCB exceeds zero.",
            ),
        )
        sealed["seal_sha256"] = commitment(sealed)
        atomic_write(root / SCHEDULE, schedule)
        atomic_write(root / RECEIPT, sealed["seal_sha256"] + "\n")
        atomic_write(root / MANIFEST, serialized(sealed))
        return sealed
