"""Train-only absolute detector response, blind holdout and rebuild-level power."""

from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import nct, t

from .intake import (
    APDS,
    BG,
    PILOT,
    PORT,
    CONF,
    MEASURED,
    TRACK,
    atomic_write,
    serialized,
    validate_phase2_intake,
)

PROBES = dict(
    zip(
        ("H", "V", "D", "A", "R", "L"),
        np.repeat(np.eye(3), 2, axis=0) * np.tile([1, -1], 3)[:, None],
        strict=True,
    )
)
ROLES = ("candidate", "baseline")
ARMS = (*ROLES, "intervention_candidate", "intervention_baseline")
DEFAULTS = {"candidate": "tetrahedron", "baseline": "binary_analyzer"}


def trials(row):
    if row["incident_trials"]:
        return float(row["incident_trials"])
    return int(row["flux_ref_counts"]) / float(row["flux_ref_eff"])


def counts(row):
    return np.array([float(row[k]) for k in APDS])


def hardware(data):
    arrays = []
    for apd in APDS:
        port = [
            r
            for _, r in data.rows[PORT]
            if apd in (r["output_port"], r["component_id"])
        ]
        bg = [r for _, r in data.rows[BG] if r["apd_id"] == apd]
        if not port or not bg:
            raise ValueError(f"missing end-to-end calibration/background for {apd}")
        # Each row is a repeated calibration of the same physical reference plane.
        if (
            len({(r["reference_plane"], r["wavelength_nm"]) for r in port}) != 1
            or len({r["operating_point"] for r in bg}) != 1
        ):
            raise ValueError(f"incompatible calibrations for {apd}")
        eff = np.mean(
            [
                float(r["transmission"])
                * float(r["coupling_efficiency"])
                * float(r["detector_qe"])
                for r in port
            ]
        )
        if eff <= 0:
            raise ValueError(f"zero efficiency for {apd}")
        arrays.append(
            [
                eff,
                np.mean(
                    [
                        float(r["dark_count_hz"]) + float(r["pump_leakage_hz"])
                        for r in bg
                    ]
                ),
                1e-9 * np.mean([float(r["dead_time_ns"]) for r in bg]),
            ]
        )
    return np.array(arrays).T.tolist()


def response(row, hw):
    eff, bg, dead = np.array(hw)
    exp = float(row["exposure_s"])
    clicks = counts(row)
    live = 1 - clicks / exp * dead
    if np.min(live) <= 0:
        raise ValueError("detector saturated at recorded operating point")
    return (clicks / live - bg * exp) / (eff * trials(row))


def predicted(row, hw, matrix):
    eff, bg, dead = np.array(hw)
    x = np.r_[1, PROBES[row["input_label"]]]
    exp = float(row["exposure_s"])
    photons = np.maximum(0.0, x @ matrix) * eff * trials(row) + bg * exp
    return photons / (1 + dead * photons / exp)


def loss(rows, hw, matrix, keep=slice(None)):
    """Worst probe mean squared Bloch-vector error, including every exposure."""
    m = np.asarray(matrix)[:, keep]
    inverse = np.linalg.pinv(m[1:])
    by_probe = defaultdict(list)
    for row in rows:
        state = (response(row, hw)[keep] - m[0]) @ inverse
        state /= max(1.0, np.linalg.norm(state))
        label = row["input_label"]
        by_probe[label].append(float(np.sum((state - PROBES[label]) ** 2)))
    if by_probe.keys() != PROBES.keys():
        raise ValueError("each optical arm requires all six known input probes")
    return max(np.mean(v) for v in by_probe.values()).item()


def relative(base, candidate):
    if base <= 1e-20:
        raise ValueError("baseline MSE too small for a relative endpoint")
    return (base - candidate) / base


def required_n(sd, effect, alpha, power):
    """Exact noncentral-t survival under the specified distance above H0."""

    def sufficient(n):
        return nct.sf(t.isf(alpha, n - 1), n - 1, np.sqrt(n) * effect / sd) >= power

    if sd == 0 or sufficient(3):
        return 3
    lo, hi = 3, 6
    while not sufficient(hi):
        lo, hi = hi, hi * 2
        if hi > 2**40:
            raise ValueError("required sample size exceeds numerical range")
    while hi - lo > 1:
        mid = (hi + lo) // 2
        if sufficient(mid):
            hi = mid
        else:
            lo = mid
    return hi


def fit(rows, hw):
    # Equal weight for each physical rebuild and probe, regardless of exposure count.
    groups = defaultdict(list)
    for r in rows:
        groups[r["rebuild_id"], r["input_label"]].append(response(r, hw))
    x = [np.r_[1.0, PROBES[label]] for _, label in groups]
    y = [np.mean(v, axis=0) for v in groups.values()]
    if not x or np.linalg.matrix_rank(x) < 4:
        raise ValueError("training probes do not span the affine response")
    return np.linalg.lstsq(x, y, rcond=None)[0]


def _analyse(report, data):
    hw = report["hardware"] = hardware(data)
    groups = defaultdict(lambda: defaultdict(list))
    settings = {}
    budgets, durations = [], []
    for _, row in data.rows[PILOT]:
        arm, label = row["arm_label"], row["input_label"]
        if (
            row["track_id"] != report["track_id"]
            or arm not in ARMS
            or label not in PROBES
        ):
            raise ValueError("unknown pilot track, arm or probe")
        role = arm.removeprefix("intervention_")
        config = json.loads(row["setting_json"])
        design = config.get("design_id", DEFAULTS[role])
        if not isinstance(design, str) or not design:
            raise ValueError("invalid design ID")
        key = (role, design)
        if settings.setdefault((arm, design), config) != config:
            raise ValueError(f"inconsistent design settings for {design}")
        groups[key][row["split"], arm].append(row)
        if row["split"] == "pilot_train":
            budgets.append(trials(row))
            durations.append(float(row["exposure_s"]))
    if not budgets:
        raise ValueError("missing pilot_train")
    report.update(
        incident_budget=float(np.median(budgets)),
        exposure_s=float(np.median(durations)),
    )
    if not (
        np.allclose(budgets, report["incident_budget"], rtol=0.01)
        and np.allclose(durations, report["exposure_s"], rtol=0.01)
    ):
        raise ValueError(
            "pilot designs require matched incident and exposure budgets (1%)"
        )

    pool = defaultdict(list)
    for (role, design), splits in groups.items():
        train = splits["pilot_train", role]
        ids = sorted({r["rebuild_id"] for r in train})
        if len(ids) < 2:
            raise ValueError(
                "need at least two independent pilot_train rebuilds per design"
            )
        matrix = fit(train, hw)
        losses, frozen_losses, interventions, drift = {}, {}, {}, []
        for rid in ids:
            batch = [r for r in train if r["rebuild_id"] == rid]
            cv = fit([r for r in train if r["rebuild_id"] != rid], hw)
            losses[rid] = loss(batch, hw, cv)
            frozen_losses[rid] = loss(batch, hw, matrix)
            inter = [
                r
                for r in splits["pilot_train", "intervention_" + role]
                if r["rebuild_id"] == rid
            ]
            if inter:
                interventions[rid] = loss(inter, hw, matrix)
            observed = np.mean([counts(r) for r in batch], axis=0)
            expected = np.mean([predicted(r, hw, cv) for r in batch], axis=0)
            drift.append((observed - expected) / np.maximum(expected, 1))
        pool[role].append(
            dict(
                design_id=design,
                setting=settings[role, design],
                intervention_setting=settings.get(("intervention_" + role, design)),
                matrix=matrix.tolist(),
                training_cv_mse=float(np.mean(list(losses.values()))),
                rebuild_losses=losses,
                frozen_losses=frozen_losses,
                intervention_losses=interventions,
                drift=drift,
            )
        )
    selections = {}
    for role in ROLES:
        if not pool[role]:
            raise ValueError(f"missing {role} training design")
        selections[role] = min(
            pool[role], key=lambda x: (x["training_cv_mse"], x["design_id"])
        )
    c, b = (selections[r] for r in ROLES)
    if c["rebuild_losses"].keys() != b["rebuild_losses"].keys():
        raise ValueError("candidate and baseline require paired training rebuilds")
    improvements = {
        rid: relative(base, c["rebuild_losses"][rid])
        for rid, base in b["rebuild_losses"].items()
    }
    sd = float(np.std(list(improvements.values()), ddof=1))
    delta = [
        relative(b["frozen_losses"][rid], c["frozen_losses"][rid])
        - relative(b["intervention_losses"][rid], c["intervention_losses"][rid])
        for rid in improvements
        if rid in b["intervention_losses"] and rid in c["intervention_losses"]
    ]
    if len(delta) != len(improvements):
        raise ValueError("missing paired pilot intervention exposures")
    drift = np.array(c.pop("drift"))
    b.pop("drift")
    sd_port = drift.std(axis=0, ddof=1)
    corr = [
        np.corrcoef(drift[:, i], drift[:, j])[0, 1]
        for i in range(4)
        for j in range(i)
        if min(sd_port[i], sd_port[j]) > 1e-12
    ]
    report.update(
        selected=selections,
        selection_scores={
            r: {x["design_id"]: x["training_cv_mse"] for x in pool[r]} for r in ROLES
        },
        pilot_train_rebuilds=len(improvements),
        paired_improvement_sd=sd,
        sigma_batch_squared=float(np.mean(sd_port**2)),
        rho=float(np.mean(corr)) if corr else None,
        pilot_intervention_deltas=delta,
        required_confirmation_rebuilds=required_n(
            sd,
            report["power_alternative_improvement"] - report["target_min_improvement"],
            report["primary_test_alpha"],
            report["target_power"],
        ),
    )
    errors, tvds = [], []
    for role, model in selections.items():
        rows = groups[role, model["design_id"]]["pilot_holdout", role]
        by_id = defaultdict(list)
        for row in rows:
            by_id[row["rebuild_id"]].append(row)
        if not by_id:
            raise ValueError("missing pilot_holdout for selected design")
        for batch in by_id.values():
            if {r["input_label"] for r in batch} != PROBES.keys():
                raise ValueError("missing pilot_holdout probes")
            mape, tvd = [], []
            for row in batch:
                y, pred = counts(row), predicted(row, hw, model["matrix"])
                mape.append(np.mean(abs(y - pred) / np.maximum(y, 1)))
                if y.sum() == 0 or pred.sum() == 0:
                    raise ValueError("undefined holdout TVD at zero total counts")
                tvd.append(0.5 * np.sum(abs(y / y.sum() - pred / pred.sum())))
            errors.append(np.mean(mape))
            tvds.append(np.mean(tvd))
    report.update(
        holdout_abs_count_mape=float(np.mean(errors)), holdout_tvd=float(np.mean(tvds))
    )
    if report["holdout_abs_count_mape"] > report["target_min_improvement"] / 2:
        report["gate_blockers"].append(
            "holdout_abs_count_mape exceeds half the target improvement"
        )
    if report["required_confirmation_rebuilds"] > 50:
        report["gate_blockers"].append("required_confirmation_rebuilds exceeds 50")


def run_phase2_pilot(
    pack_dir,
    *,
    track_id=TRACK,
    target_min_improvement=0.10,
    alpha=0.05,
    target_power=0.80,
):
    data = validate_phase2_intake(pack_dir, require_confirmation=False, pilot_only=True)
    report = pilot_analysis(data, track_id, target_min_improvement, alpha, target_power)
    atomic_write(Path(pack_dir) / "pilot_report.json", serialized(report))
    return report


def pilot_analysis(data, track_id, target_min_improvement, alpha, target_power):
    if track_id != TRACK or not (
        0 < target_min_improvement < 1 and 0 < alpha < 0.5 and 0.5 < target_power < 1
    ):
        raise ValueError("invalid pilot track, effect, alpha or power")
    origin = data.inventory.get("data_origin")
    report = dict(
        track_id=track_id,
        data_origin=origin,
        dry_run_only=origin != MEASURED,
        target_min_improvement=target_min_improvement,
        alpha=alpha,
        target_power=target_power,
        primary_test_alpha=min(alpha, 0.05),
        power_alternative_improvement=min(2 * target_min_improvement, 1.0),
        file_hashes={k: v for k, v in data.file_hashes.items() if k != CONF},
        gate_blockers=[],
        required_confirmation_rebuilds=None,
        holdout_abs_count_mape=None,
        holdout_tvd=None,
        validation_violations=data.violations,
    )
    if data.valid:
        try:
            _analyse(report, data)
            if not math.isfinite(report["holdout_abs_count_mape"]):
                raise ValueError("nonfinite pilot model")
        except (ValueError, TypeError, np.linalg.LinAlgError, OverflowError) as exc:
            report["gate_blockers"].append(str(exc))
    else:
        report["gate_blockers"].append("invalid intake; see validation_violations")
    report["pilot_gate_passed"] = not report["gate_blockers"]
    return report
