"""Compile operator instructions and all-channel predictions from one bench generation."""

from __future__ import annotations

import hashlib
import json
from html import escape

from liangguang.core.optical_graph import bench_to_optical_graph
from liangguang.core.protocol import validate_protocol
from liangguang.physics._mount_layout import PLACEHOLDER
from liangguang.physics._protocol_tables import add_protocol_tables
from liangguang.physics.readiness import STAGES, numerical_checks, update_readiness
from liangguang.physics.engine import QuantumOpticsEngine
from liangguang.physics.hardware_specs import build_wiring_manifest, hardware_spec_for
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
        **{
            k: blueprint[k]
            for k in (
                *STAGES,
                "readiness",
                "installable",
                "export_ok",
                "numerical_converged",
                "numerical_truncation_prob",
                "completeness_residual",
                "interface_status",
                "placeholder_ids",
            )
        },
        board_mm=list(layout.breadboard_mm),
        errors=list(blueprint["errors"]),
        hardware=[],
        settings=[],
        checkpoints=[],
        readouts={},
    )
    if baseline_error:
        sheet.update(export_ok=False, topology_verified=False)
        sheet["errors"].append(dict(code="INVALID_BASELINE", message=baseline_error))
        update_readiness(sheet)
    if not sheet["export_ok"]:
        return sheet, blueprint, layout
    graph = bench_to_optical_graph(base)
    protocol, owners, roles, changes = validate_protocol(graph)
    execution = layout.bench.model_copy(deep=True)
    if "feedforward" in base.graph_metadata:
        execution.graph_metadata["feedforward"] = dict(base.graph_metadata["feedforward"])
    for c in execution.components:
        c.hidden_params = dict(base.get_component(c.id).hidden_params)
    hardware = sheet["hardware"]
    for o in layout.physical_optics:
        c = base.get_component(o.logical_node_ids[0])
        role = roles.get(o.physical_id, "fixed")
        angle = c.params.get("angle_deg", 0) if c.type.value in ("HWP", "QWP") else None
        spec = hardware_spec_for(c.type)
        hardware.append(
            dict(
                **o.model_dump(mode="json"),
                role=role,
                angle_deg=angle,
                adjustable_range_deg=[0, 180] if role == "adjustable" else None,
                vendor_ref=spec["vendor_ref"],
                part_number=spec["part_number"],
                mount_part=spec["mount_part"],
                interface_kind=spec["interface_kind"],
            )
        )
    sheet["wiring_manifest"] = build_wiring_manifest(base, layout)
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
        checks = numerical_checks(sim, trace)
        for key in ("numerical_converged", "topology_verified"):
            sheet[key] = sheet[key] and checks[key]
        for key in ("numerical_truncation_prob", "completeness_residual"):
            sheet[key] = max(sheet[key] or 0, checks[key])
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
                exact_prob=a.exact_prob,
                time_bin_probs=a.time_bin_probs,
                freq_bin_probs=a.freq_bin_probs,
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
            or not checks["topology_verified"]
            or not fixed_ok
            or audit["opl_status"] != "matched"
        ):
            sheet["export_ok"] = False
            sheet["errors"].append(
                dict(
                    code="NUMERICAL_TRUNCATION" if not checks["numerical_converged"] else "SETTING_VALIDATION",
                    setting_id=sid,
                    message=f"OPL {audit['opl_status']}, missing pairs {missing}, arm mismatch {wrong_arms}, truncated {trace.get('truncated', False)}",
                )
            )
        ff_wiring = (
            build_wiring_manifest(trial, layout).get("feedforward_trigger_links")
            if trial.graph_metadata.get("feedforward")
            else None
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
                **checks,
                integration_time_s=integration,
                delta_opl_um=audit["max_total_mismatch_um"],
                opl_status=audit["opl_status"],
                **(
                    {
                        "wiring_timing_margin_ns": ff_wiring[0]["timing_margin_ns"],
                        "wiring_timing_budget": ff_wiring[0]["timing_budget"],
                    }
                    if ff_wiring
                    else {}
                ),
                **({"multidof": sim.multidof} if sim.multidof else {}),
                singles=singles,
                coincidences=coincidences,
            )
        )
    if sheet["export_ok"] and protocol.readouts.observables:
        probabilities = {}
        for s in sheet["settings"]:
            rates = {frozenset([c["apd_a"], c["apd_b"]]): c["true_rate_hz"] for c in s["coincidences"]}
            total = sum(rates.values())
            if total <= 0:
                sheet["export_ok"] = False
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
    if sheet["export_ok"]:
        try:
            add_protocol_tables(sheet, graph.protocol.get("landmark"))
        except (KeyError, IndexError, StopIteration, ValueError) as exc:
            sheet["export_ok"] = False
            sheet["errors"].append(dict(code="PROTOCOL_READOUT", message=f"Missing protocol readout: {exc}"))
    update_readiness(sheet)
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
    status = "可安装（设计核对）" if sheet["installable"] else "仅供设计参考" if sheet["export_ok"] else "待解决冲突"
    para(f"{status} · 台幅 {sheet['board_mm']} mm · 仿真预测，实测栏待填")
    topology_detail = (
        "高斯协方差物理性检查，端口截断不适用"
        if "cv_quadrature" in sheet.get("active_dofs", [])
        else f"完备性残差 {sheet['completeness_residual']}，截断概率 {sheet['numerical_truncation_prob']}，数值收敛 {sheet['numerical_converged']}"
    )
    table(
        ["阶段", "状态", "判据"],
        [
            [label, "通过" if sheet[key] else "待核", detail]
            for (key, label), detail in zip(
                STAGES.items(),
                [
                    topology_detail,
                    "台幅、支座碰撞、水平与竖直通光口径",
                    PLACEHOLDER if sheet["placeholder_ids"] else "M6 目录与接口",
                    "需导入并核验真实实验记录",
                ],
                strict=True,
            )
        ],
    )
    para("版本 SHA-256 " + sheet["version_hash"])
    for error in sheet["errors"]:
        para(error["message"])
    heading("实物与安装位置")
    table(
        [
            "物号",
            "类型",
            "固定/可调",
            "角度/范围 °",
            "M6 孔或占位",
            "束轴 XYZ mm",
            "净宽 / 净高 / 竖直余量 / 横调余量 mm",
        ],
        [
            (
                o["physical_id"],
                o["type"],
                o["role"],
                o["adjustable_range_deg"] or (o["angle_deg"] if o["angle_deg"] is not None else "—"),
                o["hole_xy"] if o["hardware_class"] == "free_space_m6" else PLACEHOLDER,
                o["beam_axes_mm"],
                f"{o['clear_aperture_mm']:g} / {o['vertical_clear_aperture_mm']:g} / {o['vertical_clearance_mm']:.3g} / "
                + str((o["narrow_strip_spec"] or {}).get("adjustment_margin_mm", "—")),
            )
            for o in sheet["hardware"]
        ],
    )
    wiring = sheet.get("wiring_manifest") or {}
    if wiring:
        heading("器件料号与光纤/RF/触发接线表")
        if sheet["hardware"]:
            table(
                ["物号", "参考厂商", "典型型号 / 料号", "推荐装夹支架", "接口类别"],
                [
                    (
                        o["physical_id"],
                        o.get("vendor_ref", "—"),
                        o.get("part_number", "—"),
                        o.get("mount_part", "—"),
                        o.get("interface_kind", "free_space_m6"),
                    )
                    for o in sheet["hardware"]
                ],
            )
        if wiring.get("fiber_patch_cords"):
            table(
                ["光纤端点", "器件", "跳线规格", "用途"],
                [
                    (f["endpoint"], f["type"], f["cable_spec"], f["role"])
                    for f in wiring["fiber_patch_cords"]
                ],
            )
        if wiring.get("rf_and_clock_cables"):
            table(
                ["RF/TTL 端点", "同轴/控制线缆", "对接仪器", "信号参数"],
                [
                    (r["endpoint"], r["cable_type"], r["destination"], r["signal_spec"])
                    for r in wiring["rf_and_clock_cables"]
                ],
            )
        if wiring.get("feedforward_trigger_links"):
            table(
                ["前馈规则", "协议", "触发探测器", "受控调制器", "总线与因果预算"],
                [
                    (
                        lk["rule_id"],
                        lk["protocol"],
                        ", ".join(lk["from_detectors"]),
                        ", ".join(lk["to_modulators"]),
                        f"{lk['cable_type']} · {lk['timing_budget']}",
                    )
                    for lk in wiring["feedforward_trigger_links"]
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
    for block in sheet.get("protocol_tables", []):
        heading(block["title"])
        table(block["columns"], block["rows"])
    for name, value in sheet.get("observables", {}).items():
        basis = "按每组全部真符合之和归一" if name in sheet["readouts"].get("observables", {}) else "模型预测"
        para(f"{name} = {value:.8g} · {basis}")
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
        "h2.setting{break-before:page}body{overflow-wrap:anywhere;font-variant-numeric:tabular-nums}table{width:100%;border-collapse:collapse;margin:10px 0}"
        "th,td{border:1px solid #aaa;text-align:left;padding:3px}tr{break-inside:avoid}</style><body>"
        + body
        + "</body></html>"
    )


def export_experiment_run_sheet(bench, out, *, board_size_mm=None):
    sheet, blueprint, layout = _compile(bench, board_size_mm, None)
    if not sheet["export_ok"]:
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
