"""Five-file intake. Pilot-only validation never opens the confirmation file."""

import csv
import hashlib
import io
import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from pathlib import Path

from liangguang.discovery.inventory import InventorySpec
from liangguang.trajectories.store import atomic_write

TRACK = "track1_drift_4port_polarimetry"
PORT = "port_calibration.csv"
BG = "detector_background.csv"
PILOT = "pilot_batches.csv"
CONF = "confirmation_batches.csv"
INV = "inventory.json"
APDS = [f"apd_{i}" for i in range(4)]
TAIL = [
    "arm_label",
    "input_label",
    "setting_json",
    "flux_ref_counts",
    "flux_ref_eff",
    "incident_trials",
    "exposure_s",
    *APDS,
]
FIELDS = {
    PORT: "batch_id timestamp component_id input_port output_port wavelength_nm transmission coupling_efficiency detector_qe reference_plane uncertainty provenance".split(),
    BG: "apd_id timestamp dark_count_hz dead_time_ns pump_leakage_hz exposure_s operating_point".split(),
    PILOT: ["batch_id", "rebuild_id", "timestamp", "split", "track_id", *TAIL],
    CONF: [
        "batch_id",
        "rebuild_id",
        "timestamp",
        "acquisition_order",
        "arm_label",
        "intervention_label",
        *TAIL[1:],
    ],
}
SYNTH = "synthetic_dry_run"
MEASURED = "partner_lab_measured"
ORIGINS = (SYNTH, MEASURED)


def timestamp(value):
    dt = datetime.fromisoformat(value)
    if "T" not in value or dt.utcoffset() != timedelta(0):
        raise ValueError("expected ISO-8601 UTC")
    return dt


def now():
    return datetime.now(timezone.utc).isoformat()


def serialized(value):
    return (
        json.dumps(value, sort_keys=True, allow_nan=False, ensure_ascii=False, indent=2)
        + "\n"
    )


def digest(data):
    return hashlib.sha256(data).hexdigest()


def csv_text(columns, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def init_phase2_pack(out_dir, *, track_id=TRACK):
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("intake destination must be empty")
    inventory = dict(
        items=[],
        data_origin=SYNTH,
        dry_run_only=True,
        lab_name="",
        created_at_utc=now(),
    )
    atomic_write(root / INV, serialized(inventory))
    for name, columns in FIELDS.items():
        atomic_write(root / name, csv_text(columns, []))
    atomic_write(
        root / "README_INTAKE.txt",
        f"""Phase 2 · {track_id}
空白包默认 synthetic_dry_run / dry_run_only=true。仅真实合作台采数使用 partner_lab_measured / false。
填写 lab_name、UTC 时间和 InventorySpec.items。标定 CSV 中的 component_id 或 output_port
用 apd_0 至 apd_3 标识输入参考面至该 APD 的端到端标定。背景表使用同一 APD ID。
每行保留四端口全部计数，曝光以秒计。给出正入射试次，或参考计数及其效率。
先导 split 为 pilot_train / pilot_holdout。不同 split 必须独立重装。
arm_label 使用 candidate、baseline、intervention_candidate、intervention_baseline。
可在 setting_json.design_id 中指定多个库存内的设计，使用 catalog 名或附完整 bench_json。
input_label 取 H,V,D,A,R,L，依次代表 (Z,X,Y) 的正负轴。设置和 APD 接线在训练和确认间固定。
每个训练重装采集所有设计、六个探针和两种漂移条件。记录独立漂移和共模漂移，保持边际幅度一致。
先导结束后运行 run_phase2_pilot 和 create_sealed_preregistration。将 SHA-256 摘要交独立保管。
封存前确认表保持仅表头。按 acquisition_schedule.csv 逐行采集，复制其中的 ID、标签和 setting_json。
未指定设计时，candidate 使用 tetrahedron，baseline 使用 binary_analyzer。各自 APD ID 按字典序接入四列。
每次 flux_check 须记录独立参考探测器计数及效率。记录每项曝光的 UTC 时间，精度须能区分先后。
相同重装各曝光使用封存试次和曝光时间。保留零计数、低计数及全部已安排曝光。
""",
    )
    return root


@dataclass
class IntakeValidationResult:
    violations: list = field(default_factory=list)
    file_hashes: dict = field(default_factory=dict)
    anti_leakage_passed: bool = True
    # Parsed from the same bytes as the hashes, including physical CSV line numbers.
    rows: dict = field(default_factory=dict, repr=False)
    inventory: dict = field(default_factory=dict, repr=False)

    @property
    def valid(self):
        return not self.violations

    def issue(self, name, line, column, value, reason, leakage=False):
        self.violations.append(
            dict(file=name, line=line, column=column, value=value, reason=reason)
        )
        if leakage:
            self.anti_leakage_passed = False


def _check_row(name, row, line, result):
    def bad(col, reason):
        result.issue(name, line, col, row.get(col), reason)

    optional = {"incident_trials", "flux_ref_counts", "flux_ref_eff"}
    for col in FIELDS[name]:
        if col not in optional and not (row.get(col) or "").strip():
            bad(col, "required")
    for key in ("batch_id", "rebuild_id"):
        if row.get(key) and row[key] != row[key].strip():
            bad(key, "IDs must not have leading or trailing whitespace")
    if None in row:
        bad("header", "extra fields")
    try:
        timestamp(row["timestamp"])
    except (TypeError, ValueError):
        bad("timestamp", "expected ISO-8601 UTC")
    integers = {*APDS, "flux_ref_counts", "incident_trials", "acquisition_order"}
    fractions = {"transmission", "coupling_efficiency", "detector_qe", "flux_ref_eff"}
    positive = {"wavelength_nm", "exposure_s", "flux_ref_eff", "incident_trials"}
    numbers = (
        integers
        | fractions
        | positive
        | {"uncertainty", "dark_count_hz", "dead_time_ns", "pump_leakage_hz"}
    )
    for col in sorted(numbers.intersection(row)):
        val = row[col]
        if not val:
            continue
        try:
            x = float(val)
            if (
                not math.isfinite(x)
                or x < 0
                or col in positive
                and x <= 0
                or col in fractions
                and x > 1
                or col in integers
                and not re.fullmatch(r"[0-9]+", val)
            ):
                raise ValueError
        except ValueError:
            bad(col, "invalid count or physical range")
    if name in (PILOT, CONF):
        ref = bool(row["flux_ref_counts"])
        if (
            ref != bool(row["flux_ref_eff"])
            or not row["incident_trials"]
            and (not ref or not row["flux_ref_counts"].strip("0"))
        ):
            bad(
                "flux_ref_counts",
                "supply positive incident_trials or calibrated positive flux reference",
            )
        try:
            settings = json.loads(row["setting_json"])
            serialized(settings)  # Reject NaN/Infinity even when nested.
            if not isinstance(settings, dict):
                raise ValueError
        except (ValueError, TypeError):
            bad("setting_json", "expected JSON object")
    if name == PILOT and row["split"] not in ("pilot_train", "pilot_holdout"):
        bad("split", "invalid pilot split")
    if name == PORT and row["provenance"] not in ("measured", "spec", "assumed"):
        bad("provenance", "unknown provenance")


def validate_phase2_intake(
    pack_dir, *, require_confirmation=False, sealed_manifest=None, pilot_only=False
):
    if pilot_only and (require_confirmation or sealed_manifest is not None):
        raise ValueError("pilot_only is incompatible with confirmation auditing")
    root, result = Path(pack_dir), IntakeValidationResult()
    for name in (INV, PORT, BG, PILOT, *(() if pilot_only else (CONF,))):
        result.rows[name] = []
        try:
            data = (root / name).read_bytes()
            result.file_hashes[name] = digest(data)
            source = data.decode("utf-8-sig")
            if name == INV:
                obj = json.loads(source)
                if not isinstance(obj, dict):
                    raise ValueError("inventory object required")
                InventorySpec.model_validate(
                    {
                        k: v
                        for k, v in obj.items()
                        if k
                        not in (
                            "data_origin",
                            "dry_run_only",
                            "lab_name",
                            "created_at_utc",
                        )
                    }
                )
                result.inventory = obj
                if (
                    obj.get("data_origin") not in ORIGINS
                    or not isinstance(obj.get("lab_name"), str)
                    or not obj["lab_name"].strip()
                ):
                    raise ValueError("data_origin and lab_name required")
                if obj.get("dry_run_only", False) is not (obj["data_origin"] == SYNTH):
                    raise ValueError("dry_run_only inconsistent with data_origin")
                timestamp(obj["created_at_utc"])
                continue
            reader = csv.DictReader(io.StringIO(source, newline=""), strict=True)
            cols = reader.fieldnames or []
            if len(cols) != len(set(cols)) or set(cols) != set(FIELDS[name]):
                result.issue(
                    name, 1, "header", cols, f"expected columns {FIELDS[name]}"
                )
                continue
            for row in reader:
                _check_row(name, row, reader.line_num, result)
                result.rows[name].append((reader.line_num, row))
        except (OSError, ValueError, TypeError, KeyError, csv.Error) as exc:
            result.issue(name, 1, "file", None, str(exc))
    pilot_ids = {key: {} for key in ("batch_id", "rebuild_id")}
    latest = None
    for line, row in result.rows[PILOT]:
        for key, ids in pilot_ids.items():
            if ids.setdefault((row[key] or "").strip(), row["split"]) != row["split"]:
                result.issue(PILOT, line, key, row[key], "pilot split overlap", True)
        try:
            dt = timestamp(row["timestamp"])
            latest = max(dt, latest or dt)
        except (ValueError, TypeError):
            if result.rows.get(CONF):
                result.issue(
                    PILOT,
                    line,
                    "timestamp",
                    row["timestamp"],
                    "unverifiable chronology",
                    True,
                )
    seen = set()
    for line, row in result.rows.get(CONF, []):
        for key, ids in pilot_ids.items():
            if (row[key] or "").strip() in ids:
                result.issue(CONF, line, key, row[key], "pilot ID reused", True)
        try:
            dt = timestamp(row["timestamp"])
            if (latest and dt <= latest) or (
                sealed_manifest and dt <= timestamp(sealed_manifest["sealed_at_utc"])
            ):
                result.issue(
                    CONF,
                    line,
                    "timestamp",
                    row["timestamp"],
                    "confirmation must follow pilot and seal",
                    True,
                )
        except (ValueError, TypeError, KeyError):
            result.issue(
                CONF,
                line,
                "timestamp",
                row["timestamp"],
                "unverifiable chronology",
                True,
            )
        pair = (row["batch_id"], (row["acquisition_order"] or "").lstrip("0"))
        if pair in seen:
            result.issue(CONF, line, "acquisition_order", pair, "duplicate batch/order")
        seen.add(pair)
    if require_confirmation and not result.rows.get(CONF):
        result.issue(CONF, 1, "batch_id", None, "confirmation data required")
    return result
