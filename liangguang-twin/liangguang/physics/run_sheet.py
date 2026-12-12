"""Compile operator instructions and all-channel predictions from one bench generation."""

from __future__ import annotations

import hashlib
import json
from html import escape

from liangguang.core.optical_graph import bench_to_optical_graph
from liangguang.core.protocol import validate_protocol
from liangguang.physics.engine import QuantumOpticsEngine
from liangguang.physics.layout import (
    compile_blueprint,
    render_tiled_physical_mm_pages,
    write_dual_blueprint,
)
from liangguang.physics.manufacturability import analyze_multipath_opl


def _baseline(bench):
    base = bench.model_copy(deep=True)
    protocol = base.graph_metadata.get("protocol", {})
    saved = protocol.pop("setting_baseline", {})
    active = protocol.pop("active_setting", None)
    device_saved = protocol.pop("device_setting_baseline", {})
    if device_saved or active is not None:
        active_spec = next((s for s in protocol.get("settings", []) if s["id"] == active), {})
        expected = active_spec.get("device_params", {})
        if not isinstance(device_saved, dict) or set(device_saved) != set(expected):
            raise ValueError("Invalid device setting baseline")
        for nid, values in device_saved.items():
            comp = base.get_component(nid)
            if comp is None or not isinstance(values, dict) or set(values) != set(expected[nid]):
                raise ValueError(f"Invalid device setting baseline on {nid}")
            for key, original in values.items():
                if not isinstance(original, list) or len(original) > 1:
                    raise ValueError(f"Invalid saved {key} on {nid}")
                if original:
                    comp.params[key] = original[0]
                else:
                    comp.params.pop(key, None)
    if saved or active is not None:
        _, owners, _, settings = validate_protocol(bench_to_optical_graph(base))
        if not isinstance(active, str):
            raise ValueError("Missing active setting ID.")
        allowed = {n.node_id for pid in settings.get(active, {}) for n in owners[pid]}
        if active not in settings or not isinstance(saved, dict) or set(saved) != allowed:
            raise ValueError("Invalid base settings for the active controls.")
        for node, angle in saved.items():
            comp = base.get_component(node)
            if angle is None:
                comp.params.pop("angle_deg", None)
            elif type(angle) in (float, int) and 0 <= angle <= 180:
                comp.params["angle_deg"] = angle
            else:
                raise ValueError(f"Invalid base angle for {node}.")
    return base


def _expand(base, owners, changes, device_params):
    trial = base.model_copy(deep=True)
    for nid, values in device_params.items():
        trial.get_component(nid).params.update(values)
    for pid, angle in changes.items():
        for n in owners[pid]:
            trial.get_component(n.node_id).params["angle_deg"] = angle
    return trial


def select_setting(bench, setting_id):
    base = _baseline(bench)
    protocol, owners, _, settings = validate_protocol(bench_to_optical_graph(base))
    if setting_id not in settings:
        raise ValueError(f"Unknown protocol setting {setting_id}.")
    changes = settings[setting_id]
    devices = next(s.device_params for s in protocol.settings if s.id == setting_id)
    trial = _expand(base, owners, changes, devices)
    if devices:
        saved = {}
        for nid, values in devices.items():
            original = base.get_component(nid).params
            saved[nid] = {key: [original[key]] if key in original else [] for key in values}
        trial.graph_metadata["protocol"]["device_setting_baseline"] = saved
    trial.graph_metadata["protocol"].update(
        active_setting=setting_id,
        setting_baseline={
            n.node_id: base.get_component(n.node_id).params.get("angle_deg")
            for pid in changes
            for n in owners[pid]
        },
    )
    return trial


def _compile(bench, board_size_mm, engine):
    try:
        base = _baseline(bench)
        baseline_error = None
    except ValueError as exc:
        base = bench
        baseline_error = str(exc)
    blueprint, layout = compile_blueprint(base, board_size_mm=board_size_mm)
    canonical = json.dumps(
        [base.model_dump(mode="json"), layout.model_dump(mode="json", exclude={"bench"})],
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(canonical.encode()).hexdigest()
    sheet = dict(
        version_hash=digest,
        schema_version=1,
        installable=blueprint["export_ok"],
        board_mm=list(layout.breadboard_mm),
        errors=list(blueprint["errors"]),
        hardware=[],
        settings=[],
        checkpoints=[],
        readouts={},
    )
    if baseline_error:
        sheet["installable"] = False
        sheet["errors"].append(dict(code="INVALID_BASELINE", message=baseline_error))
    if not sheet["installable"]:
        return sheet, blueprint, layout
    graph = bench_to_optical_graph(base)
    protocol, owners, roles, changes = validate_protocol(graph)
    execution = layout.bench.model_copy(deep=True)
    for c in execution.components:
        c.hidden_params = dict(base.get_component(c.id).hidden_params)
    hardware = sheet["hardware"]
    for o in layout.physical_optics:
        c = base.get_component(o.logical_node_ids[0])
        role = roles.get(o.physical_id, "fixed")
        angle = c.params.get("angle_deg", 0) if c.type.value in ("HWP", "QWP") else None
        hardware.append(
            dict(
                **o.model_dump(mode="json"),
                role=role,
                angle_deg=angle,
                adjustable_range_deg=[0, 180] if role == "adjustable" else None,
            )
        )
    sheet["checkpoints"] = [c.model_dump() for c in sorted(protocol.checkpoints, key=lambda c: c.order)]
    sheet["readouts"] = protocol.readouts.model_dump()
    engine = engine or QuantumOpticsEngine(intensity_cutoff=0)
    previous = {o["physical_id"]: o["angle_deg"] for o in hardware if o["angle_deg"] is not None}
    schedule = [(s.id, s.label, s.notes) for s in protocol.settings] or [("snapshot", "当前快照", "")]
    for sid, label, notes in schedule:
        devices = next((s.device_params for s in protocol.settings if s.id == sid), {})
        trial = _expand(execution, owners, changes.get(sid, {}), devices)
        trace = {}
        sim = engine.simulate(trial, full_precision=True, deterministic_counts=True, path_trace=trace)
        if sim.multidof:
            sheet["active_dofs"] = sim.active_dofs
        angles = {
            o["physical_id"]: trial.get_component(o["logical_node_ids"][0]).params.get("angle_deg", 0)
            for o in hardware
            if o["angle_deg"] is not None
        }
        delta = {n: a - previous[n] for n, a in angles.items()}
        previous = angles
        audit = analyze_multipath_opl(trial, layout=layout)
        fixed_ok = all(
            o["angle_deg"] == angles[o["physical_id"]]
            for o in hardware
            if o["angle_deg"] is not None and o["role"] == "fixed"
        )
        singles = [
            dict(
                detector_id=a.detector_id,
                arm=a.arm,
                signal_rate_hz=a.signal_rate_hz,
                total_rate_hz=a.total_rate_hz,
                dark_rate_hz=a.dark_count_hz,
                expected_counts=a.total_rate_hz * a.integration_time_s,
                measured=None,
            )
            for a in sim.apds
        ]
        integration = sim.apds[0].integration_time_s if sim.apds else trial.integration_time_s
        coincidences = [
            dict(
                apd_a=c.apd_a,
                apd_b=c.apd_b,
                true_rate_hz=c.true_rate_hz,
                accidental_rate_hz=c.accidental_rate_hz,
                exact_prob=c.exact_prob,
                expected_counts=min(
                    c.true_rate_hz + c.accidental_rate_hz,
                    *(a.total_rate_hz for a in sim.apds if a.detector_id in (c.apd_a, c.apd_b)),
                )
                * integration,
                measured=None,
            )
            for c in sim.coincidences
        ]
        actual = {frozenset((c.apd_a, c.apd_b)) for c in sim.coincidences}
        missing = [p for p in protocol.readouts.coincidence_pairs if frozenset(p) not in actual]
        wrong_arms = [
            a.detector_id
            for a in sim.apds
            if protocol.readouts.detector_arms.get(a.detector_id, a.arm) != a.arm
        ]
        if (
            missing
            or wrong_arms
            or trace.get("truncated")
            or not fixed_ok
            or audit["opl_status"] != "matched"
        ):
            sheet["installable"] = False
            sheet["errors"].append(
                dict(
                    code="NUMERICAL_TRUNCATION" if trace.get("truncated") else "SETTING_VALIDATION",
                    setting_id=sid,
                    message=f"OPL {audit['opl_status']}, missing pairs {missing}, arm mismatch {wrong_arms}, truncated {trace.get('truncated', False)}",
                )
            )
        sheet["settings"].append(
            dict(
                id=sid,
                label=label,
                notes=notes,
                angles_deg=angles,
                **({"device_params":devices} if devices else {}),
                delta_deg=delta,
                fixed_unchanged=fixed_ok,
                integration_time_s=integration,
                delta_opl_um=audit["max_total_mismatch_um"],
                opl_status=audit["opl_status"],
                **({"multidof": sim.multidof} if sim.multidof else {}),
                singles=singles,
                coincidences=coincidences,
            )
        )
    if sheet["installable"] and protocol.readouts.observables:
        probabilities = {}
        for s in sheet["settings"]:
            rates = {frozenset([c["apd_a"], c["apd_b"]]): c["true_rate_hz"] for c in s["coincidences"]}
            total = sum(rates.values())
            if total <= 0:
                sheet["installable"] = False
                sheet["errors"].append(
                    dict(code="UNDEFINED_NORMALIZATION", message=f"No true coincidences in {s['id']}.")
                )
                break
            probabilities[s["id"]] = {k: v / total for k, v in rates.items()}
        else:
            sheet["observables"] = {
                name: sum(
                    term.weight * sum(probabilities[term.setting_id][frozenset(p)] for p in term.pairs)
                    for term in terms
                )
                for name, terms in protocol.readouts.observables.items()
            }
    return sheet, blueprint, layout


def compile_experiment_run_sheet(bench, *, board_size_mm=None, engine=None):
    return _compile(bench, board_size_mm, engine)[0]


def render_run_sheet(sheet, fmt):
    """Both print formats consume exactly the same rows (including empty measurement cells)."""
    if fmt == "json":
        return json.dumps(sheet, ensure_ascii=False, indent=2, allow_nan=False)
    if fmt not in ("html", "md"):
        raise ValueError("Expected json, md or html.")
    html = fmt == "html"
    parts = []

    def clean(v):
        if isinstance(v, float):
            v = f"{v:.7g}"
        return escape(str(v)) if html else str(v).replace("|", "\\|").replace("\n", " ")

    def heading(s, *, new_page=False):
        css = ' class="setting"' if new_page else ""
        parts.append(f"<h2{css}>{clean(s)}</h2>" if html else f"\n## {clean(s)}\n")

    def para(s):
        parts.append(f"<p>{clean(s)}</p>" if html else clean(s) + "\n")

    def table(head, rows):
        if html:
            parts.append(
                "<table><thead><tr>" + "".join(f"<th>{clean(h)}</th>" for h in head) + "</tr></thead><tbody>"
            )
            for row in rows:
                parts.append("<tr>" + "".join(f"<td>{clean(v)}</td>" for v in row) + "</tr>")
            parts.append("</tbody></table>")
        else:
            for row in [head, ["---"] * len(head), *rows]:
                parts.append("| " + " | ".join(clean(v) for v in row) + " |")
            parts.append("")

    heading("多组态实验执行单")
    para(f"{'可安装' if sheet['installable'] else '待解决冲突'} · 台幅 {sheet['board_mm']} mm")
    para("版本 SHA-256 " + sheet["version_hash"])
    for error in sheet["errors"]:
        para(error["message"])
    heading("实物与安装位置")
    table(
        ["物号", "类型", "固定/可调", "角度/范围 °", "M6 孔", "束轴 XYZ mm", "净宽 / 横调余量 mm"],
        [
            (
                o["physical_id"],
                o["type"],
                o["role"],
                o["adjustable_range_deg"] or (o["angle_deg"] if o["angle_deg"] is not None else "—"),
                o["hole_xy"],
                o["beam_axes_mm"],
                f"{o['clear_aperture_mm']:g} / "
                + str((o["narrow_strip_spec"] or {}).get("adjustment_margin_mm", "—")),
            )
            for o in sheet["hardware"]
        ],
    )
    heading("分段装调验收")
    for cp in sheet["checkpoints"]:
        para(
            f"{cp['order']}. {cp['title']} · {cp['injected_state']} · {cp['action']} · {cp['observable']} → "
            f"{cp['target']} · 容差 {cp['tolerance']}（{cp['tolerance_basis']}）　实测 ______"
        )
    for detector, basis in sheet["readouts"].get("dark_port_targets", {}).items():
        para(f"{detector} · 理想真符合目标 0 Hz · {basis}")
    for name, members in sheet["readouts"].get("groups", {}).items():
        para(f"{name} ↔ " + ", ".join(members))
    for name, value in sheet.get("observables", {}).items():
        para(f"{name} = {value:.8g} · 按每组全部真符合之和归一")
    for target in sheet["readouts"].get("targets", []):
        para(target)
    for s in sheet["settings"]:
        heading(s["label"], new_page=True)
        para(
            f"积分 {s['integration_time_s']:g} s · ΔOPL {s['delta_opl_um']:g} μm · "
            f"固定件{'已核对' if s['fixed_unchanged'] else '冲突'} · {s['notes']}"
        )
        if s.get("device_params"):
            table(
                ["器件", "参数", "设定"],
                [
                    (nid, key, val)
                    for nid, params in s["device_params"].items()
                    for key, val in params.items()
                ],
            )
        detectors = s.get("multidof", {}).get("cv", {}).get("detectors", {})
        if detectors:
            table(["零拍探测器","均值","方差 (SNU)","实测"],[(nid,d["mean"],d["variance"],"") for nid,d in detectors.items()])
        angles = [(k, v, s["delta_deg"][k]) for k, v in s["angles_deg"].items()]
        half = (len(angles) + 1) // 2
        table(
            ["波片", "绝对角 °", "相对上组 Δ°"] * 2,
            [angles[i] + (angles[i + half] if i + half < len(angles) else ("", "", "")) for i in range(half)],
        )
        table(
            ["单计数", "光子 Hz", "总 Hz", "预计数", "实测"],
            [
                (a["detector_id"], a["signal_rate_hz"], a["total_rate_hz"], a["expected_counts"], "")
                for a in s["singles"]
            ],
        )
        table(
            ["符合对", "真符合 Hz", "偶然 Hz", "预计数", "实测"],
            [
                (
                    a["apd_a"] + " × " + a["apd_b"],
                    a["true_rate_hz"],
                    a["accidental_rate_hz"],
                    a["expected_counts"],
                    "",
                )
                for a in s["coincidences"]
            ],
        )
    body = "\n".join(parts)
    if not html:
        return body
    return (
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>实验执行单</title>'
        "<style>@page{size:A4;margin:12mm}body{font:12px system-ui;color:#202831}h2{break-after:avoid}"
        "h2.setting{break-before:page}body{overflow-wrap:anywhere}table{width:100%;border-collapse:collapse;margin:10px 0}"
        "th,td{border:1px solid #aaa;text-align:left;padding:3px}tr{break-inside:avoid}</style><body>"
        + body
        + "</body></html>"
    )


def export_experiment_run_sheet(bench, out, *, board_size_mm=None):
    sheet, blueprint, layout = _compile(bench, board_size_mm, None)
    if not sheet["installable"]:
        return {"export_ok": False, "errors": sheet["errors"]}

    def stamp(svg):
        return svg.replace("<svg ", f'<svg data-version-hash="{sheet["version_hash"]}" ', 1)

    for key in ("schematic_svg", "physical_mm_svg"):
        blueprint[key] = stamp(blueprint[key])
    for row in blueprint["physical_layout_summary"]["physical_optics"]:
        row["version_hash"] = sheet["version_hash"]
    pages = [stamp(p) for p in render_tiled_physical_mm_pages(layout)]
    files = write_dual_blueprint(blueprint, out, "run-sheet", run_sheet=sheet, pages=pages)
    if sheet.get("active_dofs") and "export_ok" not in files:
        files.update(export_ok=True, errors=[])
    return files
