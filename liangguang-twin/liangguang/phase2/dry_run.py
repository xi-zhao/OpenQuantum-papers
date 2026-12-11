"""Protocol fixtures. Simulated input rotations drive the five scripted scenarios."""

import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from liangguang.discovery.baselines import polar_baselines
from liangguang.discovery.inventory import default_assumed_lab_inventory
from liangguang.discovery.novelty import gaussian_coefficients

from .adjudicate import adjudicate_phase2_confirmation
from .intake import (
    APDS,
    BG,
    CONF,
    FIELDS,
    INV,
    PILOT,
    PORT,
    SYNTH,
    TRACK,
    atomic_write,
    csv_text,
    init_phase2_pack,
    serialized,
    timestamp,
)
from .pilot import ARMS, DEFAULTS, PROBES, run_phase2_pilot
from .seal import MANIFEST, SCHEDULE, create_sealed_preregistration

SCENARIOS = {
    "positive_mechanism",
    "instrument_only",
    "null_effect",
    "tampered_seal",
    "pilot_reuse",
}
N = 100_000_000
EXPOSURE = 100.0
BACKGROUND = 5000.0


def _readings(matrix, label, angle, rng):
    state = Rotation.from_rotvec(np.ones(3) * angle / np.sqrt(3)).apply(PROBES[label])
    signal = np.maximum(0.0, np.r_[1.0, state] @ matrix)
    # Exclusive signal outcomes include no-click. Independent background counts follow.
    observed = rng.multinomial(N, [*signal, 1 - sum(signal)])[:4]
    observed += rng.poisson(BACKGROUND * EXPOSURE, size=4)
    return dict(zip(APDS, observed, strict=True))


def generate_phase2_dry_run_pack(
    out_dir, *, scenario="positive_mechanism", track_id=TRACK, seed=42
):
    if scenario not in SCENARIOS or track_id != TRACK:
        raise ValueError("unknown synthetic scenario or track")
    root = init_phase2_pack(out_dir, track_id=track_id)
    rng = np.random.default_rng(seed)
    start = datetime.now(timezone.utc) - timedelta(days=1)
    inventory = default_assumed_lab_inventory().model_dump(mode="json")
    inventory.update(
        data_origin=SYNTH,
        dry_run_only=True,
        lab_name="Synthetic protocol fixture",
        created_at_utc=start.isoformat(),
    )
    atomic_write(root / INV, serialized(inventory))
    ports, backgrounds = [], []
    for apd in APDS:
        ports.append(
            dict(
                batch_id="calibration",
                timestamp=start.isoformat(),
                component_id=apd,
                input_port="in",
                output_port=apd,
                wavelength_nm=810,
                transmission=1,
                coupling_efficiency=1,
                detector_qe=1,
                reference_plane="effective detector response",
                uncertainty=0,
                provenance="assumed",
            )
        )
        backgrounds.append(
            dict(
                apd_id=apd,
                timestamp=start.isoformat(),
                dark_count_hz=BACKGROUND,
                dead_time_ns=0,
                pump_leakage_hz=0,
                exposure_s=EXPOSURE,
                operating_point="synthetic nominal",
            )
        )

    def write(name, rows):
        atomic_write(root / name, csv_text(FIELDS[name], rows))

    write(PORT, ports)
    write(BG, backgrounds)
    catalog = polar_baselines()
    matrices = {
        role: gaussian_coefficients(catalog[name])[1].T
        for role, name in DEFAULTS.items()
    }
    base = dict(
        flux_ref_counts=N // 2, flux_ref_eff=0.5, incident_trials=N, exposure_s=EXPOSURE
    )
    # Paired rotations preserve the input norm. Signs alternate across rebuilds.
    pilot = []
    for i in range(8):
        split = "pilot_train" if i < 6 else "pilot_holdout"
        for arm in ARMS:
            role = arm.removeprefix("intervention_")
            amplitude = {
                "baseline": 0.030,
                "candidate": 0.009,
                "intervention_baseline": 0.020,
                "intervention_candidate": 0.020,
            }[arm]
            for label in PROBES:
                pilot.append(
                    dict(
                        base,
                        batch_id=f"pilot_{i}",
                        rebuild_id=f"mount_{i}",
                        timestamp=(
                            start + timedelta(seconds=len(pilot) + 1)
                        ).isoformat(),
                        split=split,
                        track_id=track_id,
                        arm_label=arm,
                        input_label=label,
                        setting_json="{}",
                        **_readings(matrices[role], label, (-1) ** i * amplitude, rng),
                    )
                )
    write(PILOT, pilot)
    report = run_phase2_pilot(root, track_id=track_id)
    if not report["pilot_gate_passed"]:
        raise ValueError(f"synthetic pilot failed: {report['gate_blockers']}")
    seal = create_sealed_preregistration(root, track_id=track_id, seed=seed)
    start = timestamp(seal["sealed_at_utc"])
    with (root / SCHEDULE).open() as stream:
        schedule = list(csv.DictReader(stream))
    confirmation = []
    for i, job in enumerate(schedule):
        arm = job["arm_label"]
        role = arm.removeprefix("intervention_")
        if arm == "flux_check":
            role = "candidate"
        amplitude = 0.030 if role == "baseline" else 0.009
        if scenario == "null_effect":
            amplitude = 0.020
        if arm.startswith("intervention_") and scenario != "instrument_only":
            amplitude = 0.020
        if scenario == "instrument_only" and arm.startswith("intervention_"):
            # The intervention strengthens the same gain, opposite the prediction.
            amplitude = 0.05 if role == "baseline" else 0.002
        row = {k: v for k, v in job.items() if k in FIELDS[CONF]}
        row.update(
            base,
            timestamp=(start + timedelta(seconds=(i + 1) * EXPOSURE)).isoformat(),
            **_readings(
                matrices[role],
                job["input_label"],
                amplitude * (-1) ** int(job["batch_id"][-2:]),
                rng,
            ),
        )
        confirmation.append(row)
    if scenario == "pilot_reuse":
        confirmation[0]["rebuild_id"] = pilot[0]["rebuild_id"]
    write(CONF, confirmation)
    if scenario == "tampered_seal":
        seal["target_min_improvement"] += 0.001
        atomic_write(root / MANIFEST, json.dumps(seal))
    return adjudicate_phase2_confirmation(Path(root))
