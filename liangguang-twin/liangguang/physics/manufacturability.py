"""Physical Manufacturability Diagnostics, Step-by-Step Assembly Planner & 1:1 M6 Blueprint SVG Generator.

Unified single source of truth serving BOTH:
  - AI Agents / RLVR Environments (compact JSON diagnostics: OPL mismatch, mirror shift compensation,
    physical mount collisions, 3D Gaussian aperture clipping, tightest tolerances, manufacturability score)
  - Human Experimentalists (canvas overlay data, 5-stage step-by-step build sequence, and printable
    1:1 M6 optical breadboard engineering blueprint SVG).
"""

from __future__ import annotations

import numpy as np

import html
from dataclasses import replace
import math
import unicodedata
from itertools import combinations
from datetime import datetime, timezone
from typing import Any
from collections import defaultdict

from liangguang.core.types import BenchState, ComponentSpec, ComponentType, SimulationResult
from liangguang.physics.engine import QuantumOpticsEngine
from liangguang.physics.gaussian_3d import match_thorlabs_nir_lens, trace_3d_gaussian_bench
from liangguang.physics.optical_path import (
    _N_AIR_810,
    coherence_length_um,
    mirror_delay_mm,
    temporal_overlap_matrix,
)
from liangguang.physics.lab_engineering import _hardware_mount_spec, generate_alignment_guide

# Real commercial optical mount footprints on 25 mm M6 grid: (axial_mm, transverse_mm, mount_label)
_MOUNT_FOOTPRINT_MM: dict[ComponentType, tuple[float, float, str]] = {
    ComponentType.QPLATE: (32., 32., "Thorlabs RSP 系列旋转架 / M6 转接底座（设计预留）"),
    ComponentType.SLM: (65., 50., "M6 空间调制面板座（设计预留）"),
    ComponentType.DOVE: (50., 32., "棱镜滚转座 / Thorlabs KM100PM 类平台（设计预留）"),
    ComponentType.OAM_SORTER: (64., 50., "M6 模式变换镜组（设计预留）"),
    ComponentType.DELAY_LINE: (75., 50., "M6 光纤延迟线接口 / 自由空间可配 Newport 9848 回射架（接口预留）"),
    ComponentType.EOM: (55., 32., "M6 电光晶体座（设计预留）"),
    ComponentType.PULSE_SHAPER: (75., 50., "M6 光纤整形器接口（设计预留）"),
    ComponentType.WDM: (40., 32., "M6 光栅精调镜架（设计预留）"),
    ComponentType.SQUEEZER: (75., 50., "M6 温控参量腔（设计预留）"),
    ComponentType.HOMODYNE: (65., 50., "M6 平衡接收头（设计预留）"),
    ComponentType.PPKTP: (32.0, 32.0, "TEC 温控炉 32×32 mm (紧凑型)"),
    ComponentType.DM: (18.0, 30.0, "KM100 45° 镜架 Ø30 mm"),
    ComponentType.IF: (12.0, 28.0, "LMR1 滤光片座 Ø28 mm"),
    ComponentType.LENS: (16.0, 30.0, "LMR1/XYZ 透镜架 Ø30 mm"),
    ComponentType.BD: (24.0, 22.0, "BD 五维晶体台 (单路/共享口径)"),
    ComponentType.HWP: (14.0, 30.0, "RSP05/RSP1 波片转台"),
    ComponentType.QWP: (14.0, 30.0, "RSP05/RSP1 波片转台"),
    ComponentType.PBS: (25.4, 25.4, "25.4 mm PBS 棱镜座"),
    ComponentType.BS: (25.4, 25.4, "25.4 mm NPBS 棱镜座"),
    ComponentType.MIRROR: (22.0, 32.0, "KM100 反射镜架 Ø32 mm"),
    ComponentType.FC: (20.0, 22.0, "F240FC/PAF2 光纤耦合器"),
    ComponentType.SMF: (14.0, 14.0, "780HP 单模光纤尾纤"),
    ComponentType.APD: (22.0, 22.0, "SPCM 光纤输入探测头"),
}

_CLEAR_APERTURE_RADIUS_MM: dict[ComponentType, float] = {
    ComponentType.QPLATE: 8.,
    ComponentType.SLM: 6.,
    ComponentType.DOVE: 5.,
    ComponentType.OAM_SORTER: 6.,
    ComponentType.DELAY_LINE: 5.,
    ComponentType.EOM: 2.,
    ComponentType.PULSE_SHAPER: 4.,
    ComponentType.WDM: 5.,
    ComponentType.SQUEEZER: 3.,
    ComponentType.HOMODYNE: 3.,
    ComponentType.PPKTP: 2.0,
    ComponentType.DM: 11.5,
    ComponentType.IF: 11.5,
    ComponentType.LENS: 11.5,
    ComponentType.BD: 5.0,
    ComponentType.HWP: 11.0,
    ComponentType.QWP: 11.0,
    ComponentType.PBS: 11.5,
    ComponentType.BS: 11.5,
    ComponentType.MIRROR: 11.5,
    ComponentType.FC: 4.0,
    ComponentType.SMF: 4.0,
    ComponentType.APD: 4.0,
}


def _mirror_trim(bench, a, b, difference_um):
    # difference = path A minus path B. Move one unique mirror within its signed travel.
    for path, other, sign in sorted(((a, b, -1), (b, a, 1)), key=lambda item: -item[2] * difference_um):
        for mid in path.mirrors_visited:
            mirror = bench.get_component(mid)
            if (
                mid in other.mirrors_visited
                or path.mirrors_visited.count(mid) != 1
                or not {"stage_offset_mm", "stage_travel_mm"}.intersection(mirror.params)
                or mirror.params.get("orientation") not in ("/", "\\")
            ):
                continue
            shift = sign * difference_um / math.sqrt(2)
            initial = mirror.params.get("stage_offset_mm", 0)
            final = initial + shift / 1000
            travel = float(mirror.params.get("stage_travel_mm", 25))
            if math.isfinite(travel) and max(abs(initial), abs(final)) <= travel:
                return mid, shift
    return None, None


def _common_mode(a, b):
    return (a.arm, a.direction, a.environment) == (b.arm, b.direction, b.environment) and all(
        p.recombiner_input is not None or p.coherence * p.mode_quality > 0 for p in (a, b)
    )


def _audit_projections(trace):
    """Contract joint Jones cross terms against the partner's detector projection.

    Keep partner histories separate here as well. Neither a temporal envelope
    nor a dark fringe in an aggregated count can remove a candidate delay pair.
    """
    states = {arm: [rho] for arm, rho in trace.get("rho_arms", {}).items()}
    pair = trace.get("rho_pair")
    if pair is None:
        return states
    rho = pair.reshape(2, 2, 2, 2)
    seen = set()
    for packets in trace["arrivals"].values():
        mats = [p.transfer / np.abs(p.transfer).max() for p in packets]
        for i, left in enumerate(packets):
            for j, right in enumerate(packets):
                if i != j and not _common_mode(left, right):
                    continue
                effect = mats[j].conj().T @ mats[i]
                key = (left.arm, effect.tobytes())
                if key in seen:
                    continue
                seen.add(key)
                if left.arm == "idler":
                    states["signal"].append(np.einsum("ijkl,lj->ik", rho, effect))
                else:
                    states["idler"].append(np.einsum("ijkl,ki->jl", rho, effect))
    return states


def _placed_layout(bench):
    from liangguang.core.optical_graph import bench_to_optical_graph
    from liangguang.physics.layout import compile_physical_layout

    return compile_physical_layout(bench_to_optical_graph(bench))


def _apply_placed_paths(bench, layout, arrivals):
    """Project each station interval onto its ray. Substrates already replace air."""
    axes = {node: pt for o in layout.physical_optics for node, pt in zip(o.logical_node_ids, o.beam_axes_mm)}
    for detector, rays in arrivals.items():
        for ray in rays:
            path = [*ray.stations, (detector, ray.direction)]
            length_mm = math.fsum(
                sum((axes[b][k] - axes[a][k]) * d for k, d in enumerate(direction.delta()))
                for (a, direction), (b, _) in zip(path, path[1:])
            )
            trim_mm = math.fsum(mirror_delay_mm(bench.get_component(n)) for n in ray.mirrors_visited)
            ray.geom_opl_um = 1000 * (_N_AIR_810 * length_mm + trim_mm)


def _discrete_opl(bench, layout):
    """Compare nominal group paths within each source arm on the placed graph.

    Programmed delays define the intended time slots. The residual is measured
    relative to that bin delay, so a deliberately unbalanced temporal analyser
    can still have matched paths within its selected arrival slot.
    """
    from graphlib import TopologicalSorter
    from liangguang.core.optical_graph import bench_to_optical_graph
    from liangguang.physics.optical_path import material_paths_mm

    from liangguang.physics.multidof import bin_width_ps, C_UM_PS

    width = bin_width_ps(bench)
    clock_errors = {
        c.id: (
            0.0
            if "delay_ns" in c.params and int(c.params.get("delay_bins", 1)) == 0
            else C_UM_PS * (c.params.get("delay_ps", 1000.0) - width * c.params.get("delay_bins", 1))
        )
        for c in bench.components
        if c.type == ComponentType.DELAY_LINE
    }
    graph = bench_to_optical_graph(bench)
    nodes = {c.id: c for c in bench.components}
    axes = {
        node: pt for o in layout.physical_optics for node, pt in zip(o.logical_node_ids, o.beam_axes_mm)
    }
    if not axes:
        axes = {
            c.id: (bench.grid_pitch_mm * c.x, bench.grid_pitch_mm * c.y, bench.beam_height_mm + 4 * c.z)
            for c in bench.components
        }
    fwhm = min(
        (c.params.get("fwhm_nm", 3) for c in bench.components if c.type == ComponentType.IF), default=3.0
    )
    tolerance = coherence_length_um(810, fwhm)
    predecessors = defaultdict(list)
    order = TopologicalSorter()
    for e in graph.edges:
        predecessors[e.dst_node].append(e)
        order.add(e.dst_node, e.src_node)
    # Bound each connected family's path length with dynamic programming.
    bounds = {}
    for dst in order.static_order():
        for e in predecessors[dst]:
            source = nodes[e.src_node]
            key = source.id, e.arm, source.z if e.src_z is None else e.src_z
            if source.type in (ComponentType.PPKTP, ComponentType.SQUEEZER):
                bounds[key] = np.zeros((2, 2))
            if key not in bounds:
                continue
            direction = 0 if abs(source.x - nodes[dst].x) >= abs(source.y - nodes[dst].y) else 1
            length = abs(axes[dst][direction] - axes[source.id][direction]) * _N_AIR_810
            if source.type == ComponentType.MIRROR:
                length += mirror_delay_mm(source)
            _, substrate = material_paths_mm(source, e.src_port == "e")
            lengths = bounds[key] + 1000 * np.array([length, length + substrate])
            if source.id in clock_errors:
                mismatch = clock_errors[source.id]
                lengths[:, 1] += [min(0., mismatch), max(0., mismatch)]
            dest = dst, e.arm, nodes[dst].z if e.dst_z is None else e.dst_z
            if dest in bounds:
                lengths = np.stack(
                    (np.minimum(lengths[0], bounds[dest][0]), np.maximum(lengths[1], bounds[dest][1]))
                )
            bounds[dest] = lengths
    reports = []
    for c in bench.components:
        if c.type not in (ComponentType.APD, ComponentType.HOMODYNE):
            continue
        arrivals = [v for (node, arm, z), v in bounds.items() if node == c.id]
        geom, total = np.max([v[1] - v[0] for v in arrivals], axis=0) if arrivals else (0.0, 0.0)
        matched = bool(arrivals and total <= tolerance)
        reports.append(
            dict(
                detector_id=c.id,
                label=c.label or c.id,
                total_matched=matched,
                status="matched" if matched else "mismatched" if arrivals else "unreachable",
                geom_matched=bool(arrivals and geom <= tolerance),
                delta_geom_um=float(geom),
                delta_total_um=float(total),
                coherence_length_um=tolerance,
            )
        )
    matched = bool(reports and all(r["total_matched"] for r in reports))
    return dict(
        geometry_basis="placed_discrete_arm_path_bounds",
        clock_errors_um=clock_errors,
        filter_fwhm_nm=fwhm,
        all_matched=matched,
        geom_all_matched=bool(reports and all(r["geom_matched"] for r in reports)),
        coherence_length_um=tolerance,
        opl_status="matched" if matched else "mismatched",
        max_geom_mismatch_um=max((r["delta_geom_um"] for r in reports), default=0.0),
        max_total_mismatch_um=max((r["delta_total_um"] for r in reports), default=0.0),
        detector_reports=reports,
        mismatched_segments=[],
        recommendations=[],
    )


def analyze_multipath_opl(
    bench: BenchState, *, max_rays: int = 2400, max_hops: int = 72, layout=None
) -> dict[str, Any]:
    from liangguang.core.optical_graph import bench_to_optical_graph

    from liangguang.physics.multidof import requires_multidof
    if requires_multidof(bench):
        return _discrete_opl(bench, layout or _placed_layout(bench))

    trace = {}
    engine = QuantumOpticsEngine(max_hops=max_hops, intensity_cutoff=0.0, max_rays=max_rays)
    engine.simulate(bench, deterministic_counts=True, path_trace=trace, preserve_paths=True)
    arrivals = trace.get("arrivals", {})
    if layout is None:
        layout = _placed_layout(bench)
    if layout.feasible:
        _apply_placed_paths(bench, layout, arrivals)
    states = _audit_projections(trace)
    topology = bench_to_optical_graph(bench)
    source = next((c for c in bench.components if c.type == ComponentType.PPKTP), None)
    reachable = defaultdict(set)
    outgoing = defaultdict(list)
    for edge in topology.edges:
        outgoing[edge.src_node].append(edge)
    pending = [(source.id, arm) for arm in states] if source else []
    while pending:
        node, arm = pending.pop()
        if arm in reachable[node]:
            continue
        reachable[node].add(arm)
        pending.extend((e.dst_node, arm) for e in outgoing[node] if e.arm == arm)
    reports, segments, recommendations = [], [], []
    fwhm = min(
        (float(c.params.get("fwhm_nm", 3)) for c in bench.components if c.type == ComponentType.IF),
        default=3.0,
    )
    default_length = coherence_length_um(810, fwhm)
    for comp in bench.components:
        if comp.type != ComponentType.APD:
            continue
        rays = arrivals.get(comp.id, [])
        pairs = []
        participating = set()
        uncertain_pairs = []
        normalized = [p.transfer / np.abs(p.transfer).max() for p in rays]
        for (i, a), (j, b) in combinations(enumerate(rays), 2):
            if not _common_mode(a, b):
                continue
            left, right = normalized[i], normalized[j]
            cross = right.conj().T @ left
            # The error bound scales with contributing Jones terms, not arm power.
            # A tiny but well-conditioned cross term remains a measurable path pair.
            magnitude = abs(right).T @ abs(left)
            uncertain = False
            for state in states[a.arm]:
                value = abs(np.trace(cross @ state))
                bound = 16 * np.finfo(float).eps * np.trace(magnitude @ abs(state))
                if value > bound:
                    break
                uncertain |= value > 0
            else:
                if uncertain:
                    uncertain_pairs.append([i, j])
                continue
            geom = a.geom_opl_um - b.geom_opl_um
            group = a.group_material_um - b.group_material_um
            total = geom + group
            length = min(a.coherence_length_um, b.coherence_length_um)
            mid, shift = _mirror_trim(bench, a, b, total) if abs(total) > length else (None, None)
            pairs.append(
                dict(
                    path_indices=[i, j],
                    delta_geom_um=geom,
                    delta_substrate_um=group,
                    delta_total_um=total,
                    carrier_mismatch_um=geom + a.material_opl_um - b.material_opl_um,
                    coherence_length_um=length,
                    total_matched=abs(total) <= length,
                    target_mirror_id=mid,
                    recommended_mirror_shift_um=shift,
                )
            )
            participating.update((i, j))
        totals = [p.geom_opl_um + p.group_material_um for p in rays]
        active = [p for p, m in zip(rays, normalized) if np.trace(m @ states[p.arm][0] @ m.conj().T).real > 0]
        power = 0.0
        for arm, inputs in states.items():
            packets = [p for p in rays if p.arm == arm]
            if packets:
                scale = max(np.abs(p.transfer).max() for p in packets)
                scaled = [replace(p, transfer=p.transfer / scale) for p in packets]
                power += np.trace(engine._port_effect(scaled) @ inputs[0]).real
        dark = not active or power == 0
        reason = None
        if trace.get("truncated", True):
            reason = "incomplete_trace"
        elif dark and (
            comp.id not in reachable
            or comp.params.get("expected_bright")
            or comp.id in bench.graph_metadata.get("expected_bright_ports", [])
        ):
            reason = "missing_expected_arrival"
        elif uncertain_pairs:
            reason = "unresolved_polarization_cross_term"
        elif not dark and not pairs and len({p.stations for p in active}) > 1:
            reason = "multiple_paths_without_a_common_projection"
        unknown = reason is not None
        # With different filter bandwidths, the largest raw delay need not be the
        # out-of-tolerance pair. Recommend a correction for an actual violation.
        failed = [p for p in pairs if not p["total_matched"]]
        worst = max(failed or pairs, key=lambda p: abs(p["delta_total_um"]), default={})
        mismatch = bool(failed)
        status = (
            "truncated_or_unknown"
            if unknown
            else "mismatched"
            if mismatch
            else "verified_dark_port"
            if dark
            else "multipath_matched"
            if pairs
            else "single_path"
        )
        geom_ok = all(abs(p["delta_geom_um"]) <= p["coherence_length_um"] for p in pairs)
        mid, shift = worst.get("target_mirror_id"), worst.get("recommended_mirror_shift_um")
        instruction = ""
        if mismatch:
            instruction = f"调整 {mid} 镜台 {shift:+.1f} μm。" if mid else "补偿两臂光程差。"
            recommendations.append(f"[{comp.id}] {instruction}")
            i, j = worst["path_indices"]
            for x1, y1, x2, y2 in sorted(set(rays[i].segments) ^ set(rays[j].segments)):
                segments.append(
                    dict(
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        apd_id=comp.id,
                        delta_opl_um=abs(worst["delta_total_um"]),
                        kind="substrate_dispersion" if geom_ok else "geometry",
                    )
                )
        vis = min(
            (
                temporal_overlap_matrix(
                    [0, p["delta_total_um"]], [rays[k].coherence_length_um for k in p["path_indices"]]
                )[0, 1]
                for p in pairs
            ),
            default=1.0,
        )
        reports.append(
            dict(
                detector_id=comp.id,
                label=comp.label or comp.id,
                status=status,
                reason=reason,
                path_pairs=pairs,
                uncertain_pair_indices=uncertain_pairs,
                paths=[
                    dict(
                        arm=p.arm,
                        direction=p.direction.value,
                        mirrors=p.mirrors_visited,
                        segments=p.segments,
                        stations=[(n, d.value) for n, d in p.stations],
                        geom_um=p.geom_opl_um,
                        group_material_um=p.group_material_um,
                        carrier_material_um=p.material_opl_um,
                    )
                    for p in rays
                ],
                num_interfering_paths=len(participating),
                min_opl_mm=min(totals, default=0) / 1000,
                max_opl_mm=max(totals, default=0) / 1000,
                arm=rays[0].arm
                if rays
                else next(iter(reachable.get(comp.id, ())), comp.params.get("arm", "auto")),
                direction=rays[0].direction.value if rays else None,
                geom_matched=geom_ok and not unknown,
                total_matched=not mismatch and not unknown,
                coherence_length_um=min((p.coherence_length_um for p in rays), default=default_length),
                estimated_visibility_factor=vis,
                target_mirror_id=mid,
                recommended_mirror_shift_um=shift,
                compensation_instruction=instruction,
                **{
                    key: max((abs(p[key]) for p in pairs), default=0.0)
                    for key in (
                        "delta_geom_um",
                        "delta_substrate_um",
                        "delta_total_um",
                        "carrier_mismatch_um",
                    )
                },
            )
        )
    unknown = not reports or any(r["status"] == "truncated_or_unknown" for r in reports)
    matched = not unknown and all(r["total_matched"] for r in reports)
    return dict(
        pair_sign_convention="path_indices[0] minus path_indices[1]",
        geometry_basis="compiled_beam_axes" if layout.feasible else "executable_grid",
        coherence_length_um=min((r["coherence_length_um"] for r in reports), default=default_length),
        filter_fwhm_nm=fwhm,
        all_matched=matched,
        opl_status="unknown" if unknown else "matched" if matched else "mismatched",
        geom_all_matched=not unknown and all(r["geom_matched"] for r in reports),
        max_geom_mismatch_um=round(max((r["delta_geom_um"] for r in reports), default=0.0), 1),
        max_total_mismatch_um=round(max((r["delta_total_um"] for r in reports), default=0.0), 1),
        detector_reports=reports,
        mismatched_segments=segments,
        recommendations=recommendations,
    )


def analyze_mount_collisions(bench: BenchState, *, layout=None) -> dict[str, Any]:
    """Check physical 25 mm M6 optical mount clearances and detect mechanical interference."""
    if layout is None:
        layout = _placed_layout(bench)
    issues = []
    flags = {}
    for c in layout.conflicts:
        severity = (
            "collision" if c.code in ("MOUNT_OVERLAP", "PHYSICAL_SETTING_CONFLICT") else "layout_conflict"
        )
        issues.append(
            dict(
                comp_a=c.node_ids[0] if c.node_ids else None,
                comp_b=c.node_ids[-1] if c.node_ids else None,
                severity=severity,
                code=c.code,
                advice=c.message,
            )
        )
        flags.update(dict.fromkeys(c.node_ids, severity))
    for a, b in combinations(layout.physical_optics, 2):
        margins = [
            abs(x - y) - (wa + wb) / 2
            for x, y, wa, wb in zip(a.hole_mm, b.hole_mm, a.mount_footprint_mm, b.mount_footprint_mm)
        ]
        gap = math.hypot(*(max(0.0, m) for m in margins))
        if max(margins) >= 0 and gap < 3:
            distance = math.dist(a.hole_mm, b.hole_mm)
            issues.append(
                dict(
                    comp_a=a.physical_id,
                    comp_b=b.physical_id,
                    severity="tight",
                    type_a=a.type.value,
                    type_b=b.type.value,
                    clearance_mm=gap,
                    center_distance_mm=distance,
                    required_mm=distance - gap,
                    axis_mode="footprint",
                    advice=f"{a.physical_id} 与 {b.physical_id} 支座边缘间隙 {gap:.1f} mm。",
                )
            )
            for n in a.logical_node_ids + b.logical_node_ids:
                flags.setdefault(n, "tight")
    groups = {
        o.physical_id: dict(members=o.logical_node_ids, ready=layout.feasible)
        for o in layout.physical_optics
        if len(o.logical_node_ids) > 1
    }
    return dict(
        collision_count=sum(i["severity"] == "collision" for i in issues),
        tight_count=sum(i["severity"] == "tight" for i in issues),
        shared_rail_count=sum(g["ready"] for g in groups.values()),
        physical_groups=groups,
        ok=layout.feasible,
        issues=issues,
        component_flags=flags,
        physical_optics=[o.model_dump() for o in layout.physical_optics],
        breadboard_mm=layout.breadboard_mm,
        routes=layout.metrics.get("routes", []),
        placement_status="compiled" if layout.feasible else "infeasible",
    )


def build_assembly_plan(bench: BenchState, *, mounts=None) -> list[dict[str, Any]]:
    """Organize all components into 5 physical laboratory build stages with 1..N assembly order."""
    if mounts is None:
        mounts = analyze_mount_collisions(bench)
    owners = {
        node: optic for optic in mounts.get("physical_optics", []) for node in optic["logical_node_ids"]
    }
    stage_defs = [
        (
            1,
            "阶段 1 · 光源与基准光轴定准",
            "安装 PPKTP 光源、405/810 二向色镜与窄带滤波片，用双光阑标定全桌面水平光轴高度 Z=100 mm。",
            "验证：405 nm 泵浦光被 DM 反射至光束挡板，810 nm 光斑穿过近/远双光阑中心。",
            {ComponentType.PPKTP, ComponentType.DM, ComponentType.IF},
        ),
        (
            2,
            "阶段 2 · 准直透镜与主折返/分光骨架",
            "按 M6 坐标安装 Thorlabs 准直透镜、反射镜与分束棱镜 (BS/PBS)，锁紧主光路框架。",
            "验证：准直光斑在 1 m 传输距离内发散角 < 1 mrad，反射光与 M6 孔列严格平行。",
            {ComponentType.LENS, ComponentType.MIRROR, ComponentType.BS, ComponentType.PBS},
        ),
        (
            3,
            "阶段 3 · 干涉核心与波片角度设定",
            "从上游到下游依次放入冰洲石位移器 (BD) 与零级波片 (HWP/QWP)，并调至目标快轴刻度角。",
            "验证：各级 BD 走离严格在水平/竖直面内，无串扰偏振泄露。",
            {ComponentType.BD, ComponentType.HWP, ComponentType.QWP},
        ),
        (
            4,
            "阶段 4 · 等光程配平与 5 μm 光纤耦合",
            "根据 OPL 报告微调反射镜平移台，反向注入可见激光粗调光纤耦合器 (FC) 与单模光纤 (SMF)。",
            "验证：各通道 810 nm 光纤耦合效率达到目标并观测到稳定干涉条纹。",
            {ComponentType.FC, ComponentType.SMF},
        ),
        (
            5,
            "阶段 5 · 单光子探测与基线标定",
            "接入雪崩光电二极管 (APD)，在暗室条件下采集基线计数并对标数字孪生理论分布。",
            "验证：暗计数 < 200 Hz，泵浦抑制比 > 30 dB，实测与仿真 TVD 达标。",
            {ComponentType.APD},
        ),
    ]

    # Put PPBS (PBS with t_h/t_v) in Stage 3 (interferometer core) rather than Stage 2
    def _stage_for(comp: ComponentSpec) -> int:
        if comp.type == ComponentType.SQUEEZER:
            return 1
        if comp.type == ComponentType.HOMODYNE:
            return 5
        if comp.type == ComponentType.PBS and ("t_h" in comp.params or "t_v" in comp.params):
            return 3
        for sid, _t, _s, _chk, types in stage_defs:
            if comp.type in types:
                return sid
        return 3

    order_counter = 1
    stages: list[dict[str, Any]] = []
    pitch = float(bench.grid_pitch_mm)

    for sid, title, summary, checkpoint, _types in stage_defs:
        matched = [c for c in bench.components if _stage_for(c) == sid]
        # Sort upstream -> downstream (left-to-right x, then top-to-bottom y)
        matched.sort(key=lambda c: (c.x, c.y, c.id))
        items: list[dict[str, Any]] = []
        for comp in matched:
            optic = owners.get(comp.id)
            hole = optic["hole_xy"] if optic else (comp.x, comp.y)
            hw, setting, guide = _hardware_mount_spec(comp)
            if optic and optic["hardware_class"] == "fiber_rf_envelope":
                hw = optic["mount_note"]
            axes = (
                [p for p, r in zip(optic["beam_axes_mm"], optic["beam_envelopes"]) if r["node_id"] == comp.id]
                if optic
                else []
            )
            items.append(
                {
                    "build_order": order_counter,
                    "component_id": comp.id,
                    "physical_id": optic["physical_id"] if optic else comp.params.get("physical_id"),
                    "type": comp.type.value,
                    "label": comp.label or comp.id,
                    "grid": list(hole),
                    "beam_axes_mm": axes,
                    "placement_status": mounts["placement_status"],
                    "position_mm": {
                        "x": round(hole[0] * pitch, 1),
                        "y": round(hole[1] * pitch, 1),
                        "z": optic["post_height_mm"]
                        if optic
                        else round(
                            bench.beam_height_mm + comp.z * bench.graph_metadata.get("walkoff_mm", 4.0), 1
                        ),
                    },
                    "hardware": hw,
                    "setting": setting,
                    "tip": guide,
                }
            )
            order_counter += 1
        if items:
            stages.append(
                {
                    "stage_id": sid,
                    "title": title,
                    "summary": summary,
                    "checkpoint": checkpoint,
                    "component_ids": [it["component_id"] for it in items],
                    "items": items,
                }
            )
    return stages


def diagnose_bench_manufacturability(
    bench: BenchState,
    engine: QuantumOpticsEngine | None = None,
    compact: bool = False,
) -> dict[str, Any]:
    """Complete manufacturability audit combining OPL, mount collisions, 3D Gaussian clipping, tolerances & build plan."""
    eng = engine or QuantumOpticsEngine()
    sim = eng.simulate(bench, seed=42, deterministic_counts=True)
    layout = _placed_layout(bench)
    opl = analyze_multipath_opl(bench, layout=layout)
    mounts = analyze_mount_collisions(bench, layout=layout)
    gauss = trace_3d_gaussian_bench(bench)
    guide = generate_alignment_guide(bench, eng)
    stages = build_assembly_plan(bench, mounts=mounts)

    # Map build_order per component
    build_order_map: dict[str, int] = {}
    for st in stages:
        for it in st["items"]:
            build_order_map[it["component_id"]] = it["build_order"]

    # Map sensitivity / tolerance hotspots per component
    tolerance_hotspots: dict[str, dict[str, Any]] = {}
    for row in guide.get("sensitivities", []):
        cid = row["component_id"]
        tol_str = str(row.get("recommended_max_tolerance", "±1.0 °"))
        sev = str(row.get("severity", "LOW")).upper()
        # Extract numeric value and unit from e.g. "±0.34 μm" or "±0.42 °"
        parts = tol_str.replace("±", "").strip().split()
        try:
            tol_val = float(parts[0])
        except (ValueError, IndexError):
            tol_val = 99.0
        unit = parts[1] if len(parts) > 1 else ""
        if sev in ("CRITICAL", "HIGH"):
            level = "critical"
        elif sev == "MODERATE":
            level = "moderate"
        else:
            level = "relaxed"
        tolerance_hotspots[cid] = {
            "component_id": cid,
            "param": str(row.get("parameter", "")),
            "recommended_max_tolerance": round(tol_val, 3),
            "tolerance_label": tol_str,
            "unit": unit,
            "level": level,
            "severity": sev,
            "impact_score": float(row.get("impact_score", 0.0)),
        }

    # 3D Gaussian beam envelope per component + clear-aperture clipping check
    beam_envelopes: dict[str, dict[str, Any]] = {}
    clipping_warnings: list[dict[str, Any]] = []
    by_node = {n: o for o in layout.physical_optics for n in o.logical_node_ids}
    profiles = defaultdict(list)
    for pt in gauss.get("branch_profile", []):
        if pt["type"] != "FREE_SPACE":
            profiles[pt["component_id"]].append(pt)
    for cid, branches in profiles.items():
        pt = max(branches, key=lambda p: max(p["wx_mm"], p["wy_mm"]))
        comp = bench.get_component(cid)
        if comp is None:
            continue
        wx = float(pt.get("wx_mm", 0.5))
        wy = float(pt.get("wy_mm", 0.5))
        w_max = max(wx, wy)
        ap_r = _CLEAR_APERTURE_RADIUS_MM.get(comp.type, float(pt.get("aperture_mm", 11.5)))
        optic = by_node.get(cid)
        if optic:
            ap_r = min(optic.clear_aperture_mm, optic.vertical_clear_aperture_mm) / 2
        fill_ratio = w_max / ap_r
        is_clipping = fill_ratio > 0.55 or float(pt.get("clipping_transmission", 1.0)) < 0.96
        if optic and optic.vertical_clearance_mm < 0:
            is_clipping = True
        beam_envelopes[cid] = {
            "beam_axes_mm": [p for p, r in zip(optic.beam_axes_mm, optic.beam_envelopes)
                             if r["node_id"] == cid] if optic else [],
            "branches": [{k: b[k] for k in ("layer", "height_mm", "wx_mm", "wy_mm")} for b in branches],
            "wx_mm": round(wx, 3),
            "wy_mm": round(wy, 3),
            "z_mm": pt.get("z_mm", 0.0),
            "aperture_radius_mm": ap_r,
            "fill_ratio": round(fill_ratio, 3),
            "clipping_risk": is_clipping,
        }
        if is_clipping:
            clipping_warnings.append(
                {
                    "component_id": cid,
                    "type": comp.type.value,
                    "beam_radius_mm": round(w_max, 3),
                    "aperture_radius_mm": ap_r,
                    "fill_ratio": round(fill_ratio, 3),
                    "advice": f"{cid} 处光斑半径 {w_max:.2f} mm 接近通光半径 {ap_r:.1f} mm，建议前置短焦 Thorlabs AC254-075-B 缩束。",
                }
            )

    # Recommend optimal Thorlabs lens if a LENS is present and SMF coupling is suboptimal
    lens_advice: str | None = None
    best_smf_eff = max((float(c["eta_total"]) for c in gauss.get("couplings", [])), default=None)
    if not any(c.type in (ComponentType.FC, ComponentType.SMF) for c in bench.components):
        best_smf_eff = None
    lenses = [c for c in bench.components if c.type == ComponentType.LENS]
    if lenses and best_smf_eff is not None and best_smf_eff < 0.50:
        src = next((c for c in bench.components if c.type == ComponentType.PPKTP), None)
        if src:
            dist_mm = math.hypot((lenses[0].x - src.x) * bench.grid_pitch_mm, (lenses[0].y - src.y) * bench.grid_pitch_mm)
            matched = match_thorlabs_nir_lens(dist_mm)
            lens_advice = (
                f"当前 5 μm SMF 耦合效率 {best_smf_eff * 100:.1f}%；"
                f"透镜 '{lenses[0].id}' 距光源 {dist_mm:.0f} mm，推荐改用 Thorlabs {matched['label']} (f={matched['focal_mm']:.0f} mm) 以大幅提升模场匹配。"
            )

    # Overall manufacturability score in [0, 1] (useful for BOTH human traffic-light & RLVR shaping!)
    penalty = 0.0
    if not sim.energy_conserved:
        penalty += 0.50
    if not sim.pump_suppression_ok:
        penalty += 0.25
    if not opl["all_matched"]:
        # Penalize harder if even raw geometry is unbalanced vs pure substrate dispersion mismatch
        penalty += 0.30 if not opl["geom_all_matched"] else 0.14
    physical_errors = sum(i["severity"] in ("layout_conflict", "collision") for i in mounts["issues"])
    penalty += min(0.30, 0.10 * physical_errors)
    penalty += min(0.20, 0.08 * len(clipping_warnings))
    mfg_score = round(max(0.0, 1.0 - penalty), 4)

    if any(o.hardware_class == "fiber_rf_envelope" for o in layout.physical_optics) and mounts["ok"]:
        verdict = "NEEDS_COMPENSATION"
        verdict_zh = "占位图，接口与标定待核"
    elif mfg_score >= 0.85 and opl["all_matched"] and mounts["ok"] and len(clipping_warnings) == 0:
        verdict = "READY_TO_BUILD"
        verdict_zh = "光程与布局自检通过"
    elif mfg_score >= 0.60:
        verdict = "NEEDS_COMPENSATION"
        verdict_zh = "需做光程/公差补偿后搭建"
    else:
        verdict = "REDESIGN_REQUIRED"
        verdict_zh = "存在光程失配或物理冲突，建议先修正"

    critical_tols = [v for v in tolerance_hotspots.values() if v["level"] == "critical"]

    summary = {
        "manufacturability_score": mfg_score,
        "verdict": verdict,
        "verdict_zh": verdict_zh,
        "energy_conserved": sim.energy_conserved,
        "pump_suppression_ok": sim.pump_suppression_ok,
        "global_visibility": round(sim.global_visibility, 4),
        "total_detected_prob": round(sim.total_detected_prob, 4),
        "opl_status": opl["opl_status"],
        "opl_all_matched": opl["all_matched"],
        "opl_geom_matched": opl["geom_all_matched"],
        "max_opl_mismatch_um": opl["max_total_mismatch_um"],
        "coherence_length_um": opl["coherence_length_um"],
        "mount_collision_count": mounts["collision_count"],
        "mount_tight_count": mounts["tight_count"],
        "clipping_warning_count": len(clipping_warnings),
        "critical_tolerance_count": len(critical_tols),
        "best_smf_coupling_efficiency": round(best_smf_eff, 4) if best_smf_eff is not None else None,
        "lens_recommendation": lens_advice,
        "actionable_fixes": (
            list(opl["recommendations"])
            + [i["advice"] for i in mounts["issues"] if i["severity"] in ("collision", "layout_conflict")]
            + [w["advice"] for w in clipping_warnings]
            + ([lens_advice] if lens_advice else [])
        ),
    }

    if compact:
        # Ultra-clean, low-token JSON payload tailored for LLM / RL Agents
        return {
            "summary": summary,
            "opl_mismatches": [r for r in opl["detector_reports"] if not r["total_matched"]],
            "mount_collisions": [i for i in mounts["issues"] if i["severity"] in ("collision", "tight")][:8],
            "clipping_warnings": clipping_warnings[:6],
            "tightest_tolerances": sorted(
                tolerance_hotspots.values(),
                key=lambda x: x["impact_score"],
                reverse=True,
            )[:6],
        }

    return {
        "summary": summary,
        "opl": opl,
        "mounts": mounts,
        "tolerance_hotspots": tolerance_hotspots,
        "beam_envelopes": beam_envelopes,
        "clipping_warnings": clipping_warnings,
        "build_order_map": build_order_map,
        "assembly_stages": stages,
        "gaussian_3d_summary": {
            "lenses_used": gauss.get("lenses_used", []),
            "couplings": gauss.get("couplings", []),
            "profile_points": len(gauss.get("branch_profile", [])),
        },
    }


# ---------------------------------------------------------------------------
# 1:1 Printable M6 Optical Breadboard Engineering Blueprint SVG Generator
# ---------------------------------------------------------------------------

def _svg_component_glyph(comp: ComponentSpec, is_print: bool) -> str:
    p = comp.params or {}
    t = comp.type
    txt_col = "#0f172a" if is_print else "#e2e8f0"
    sub_col = "#475569" if is_print else "#94a3b8"

    if t == ComponentType.PPKTP:
        return (
            f'<rect x="-20" y="-12" width="40" height="24" rx="3" fill="{"#f3e8ff" if is_print else "#1f1232"}" '
            f'stroke="#7e22ce" stroke-width="1.6"/>'
            f'<line x1="-8" y1="-11" x2="-8" y2="11" stroke="#9333ea" stroke-width="0.9"/>'
            f'<line x1="0" y1="-11" x2="0" y2="11" stroke="#9333ea" stroke-width="0.9"/>'
            f'<line x1="8" y1="-11" x2="8" y2="11" stroke="#9333ea" stroke-width="0.9"/>'
            f'<text y="3.5" text-anchor="middle" fill="{txt_col}" font-size="8" font-weight="700" font-family="monospace">PPKTP</text>'
        )
    if t == ComponentType.DM:
        slash = str(p.get("orientation", "/")) == "/"
        y1, y2 = (14, -14) if slash else (-14, 14)
        return (
            f'<line x1="-14" y1="{y1}" x2="14" y2="{y2}" stroke="#7c3aed" stroke-width="3" stroke-linecap="round"/>'
            f'<text y="-16" text-anchor="middle" fill="#6d28d9" font-size="7.5" font-family="monospace">DM</text>'
        )
    if t == ComponentType.IF:
        return (
            f'<rect x="-5" y="-16" width="10" height="32" rx="2" fill="{"#d1fae5" if is_print else "#064e3b"}" stroke="#059669" stroke-width="1.4"/>'
            f'<text y="-19" text-anchor="middle" fill="#047857" font-size="7.5" font-family="monospace">IF</text>'
        )
    if t == ComponentType.LENS:
        f_mm = float(p.get("focal_length_mm", 100.0))
        return (
            f'<path d="M0,-17 C6,-9 6,9 0,17 C-6,9 -6,-9 0,-17 Z" fill="{"#e0f2fe" if is_print else "#0c4a6e"}" stroke="#0284c7" stroke-width="1.4"/>'
            f'<text y="-20" text-anchor="middle" fill="#0369a1" font-size="7.5" font-family="monospace">f={f_mm:.0f}</text>'
        )
    if t == ComponentType.BD:
        ddir = int(p.get("displacement_dir", 1))
        pts = "-13,-14 7,-14 13,14 -7,14" if ddir >= 0 else "-7,-14 13,-14 7,14 -13,14"
        return (
            f'<polygon points="{pts}" fill="{"#e0f2fe" if is_print else "#082f49"}" stroke="#0284c7" stroke-width="1.5"/>'
            f'<text y="3" text-anchor="middle" fill="{txt_col}" font-size="8" font-weight="700" font-family="monospace">BD{"↓" if ddir >= 0 else "↑"}</text>'
        )
    if t == ComponentType.HWP:
        ang = float(p.get("angle_deg", 0.0))
        return (
            f'<rect x="-5" y="-17" width="10" height="34" rx="2" fill="{"#fef3c7" if is_print else "#451a03"}" stroke="#d97706" stroke-width="1.5"/>'
            f'<line x1="-7" y1="0" x2="7" y2="0" stroke="#b45309" stroke-width="1.3" transform="rotate({ang:.1f})"/>'
            f'<text y="-20" text-anchor="middle" fill="{"#92400e" if is_print else "#fde68a"}" font-size="7.8" font-weight="700" font-family="monospace">{ang:.1f}°</text>'
        )
    if t == ComponentType.QWP:
        ang = float(p.get("angle_deg", 0.0))
        return (
            f'<rect x="-4.5" y="-16" width="9" height="32" rx="2" fill="{"#ffedd5" if is_print else "#431407"}" stroke="#ea580c" stroke-width="1.5"/>'
            f'<circle r="3" fill="none" stroke="#c2410c" stroke-width="1.1"/>'
            f'<text y="-19" text-anchor="middle" fill="{"#9a3412" if is_print else "#fdba74"}" font-size="7.6" font-weight="700" font-family="monospace">Q{ang:.0f}°</text>'
        )
    if t == ComponentType.PBS:
        slash = str(p.get("orientation", "/")) == "/"
        y1, y2 = (12, -12) if slash else (-12, 12)
        tag = "PPBS" if ("t_h" in p or "t_v" in p) else "PBS"
        return (
            f'<rect x="-13" y="-13" width="26" height="26" rx="2" fill="{"#dbeafe" if is_print else "#172554"}" stroke="#2563eb" stroke-width="1.5"/>'
            f'<line x1="-12" y1="{y1}" x2="12" y2="{y2}" stroke="#1d4ed8" stroke-width="1.5"/>'
            f'<text y="-16" text-anchor="middle" fill="{"#1e40af" if is_print else "#93c5fd"}" font-size="7.5" font-family="monospace">{tag}</text>'
        )
    if t == ComponentType.BS:
        slash = str(p.get("orientation", "/")) == "/"
        y1, y2 = (12, -12) if slash else (-12, 12)
        return (
            f'<rect x="-13" y="-13" width="26" height="26" rx="2" fill="{"#f1f5f9" if is_print else "#1e293b"}" stroke="#475569" stroke-width="1.5"/>'
            f'<line x1="-12" y1="{y1}" x2="12" y2="{y2}" stroke="#64748b" stroke-width="1.4" stroke-dasharray="3 2"/>'
            f'<text y="-16" text-anchor="middle" fill="{sub_col}" font-size="7.5" font-family="monospace">BS</text>'
        )
    if t == ComponentType.MIRROR:
        slash = str(p.get("orientation", "/")) == "/"
        y1, y2 = (14, -14) if slash else (-14, 14)
        return (
            f'<line x1="-14" y1="{y1}" x2="14" y2="{y2}" stroke="{"#0f172a" if is_print else "#e2e8f0"}" stroke-width="3.2" stroke-linecap="round"/>'
            f'<text y="-17" text-anchor="middle" fill="{sub_col}" font-size="7.5" font-family="monospace">M</text>'
        )
    if t == ComponentType.FC:
        return (
            f'<polygon points="-13,-9 4,-9 13,-4 13,4 4,9 -13,9" fill="{"#e2e8f0" if is_print else "#1e293b"}" stroke="#475569" stroke-width="1.3"/>'
            f'<text y="-13" text-anchor="middle" fill="{sub_col}" font-size="7.3" font-family="monospace">FC</text>'
        )
    if t == ComponentType.SMF:
        return (
            f'<rect x="-12" y="-9" width="24" height="18" rx="3" fill="{"#fef9c3" if is_print else "#422006"}" stroke="#ca8a04" stroke-width="1.3"/>'
            f'<circle r="5" fill="none" stroke="#eab308" stroke-width="1.3"/>'
            f'<text y="-13" text-anchor="middle" fill="{"#854d0e" if is_print else "#fde047"}" font-size="7.3" font-family="monospace">SMF</text>'
        )
    # APD
    lbl = html.escape((comp.label or comp.id)[:10])
    return (
        f'<path d="M-13,-13 H2 A13,13 0 0,1 2,13 H-13 Z" fill="{"#d1fae5" if is_print else "#064e3b"}" stroke="#059669" stroke-width="1.5"/>'
        f'<text y="-16" text-anchor="middle" fill="{"#065f46" if is_print else "#6ee7b7"}" font-size="7.6" font-weight="700" font-family="monospace">{lbl}</text>'
    )


def generate_blueprint_svg(
    bench: BenchState,
    title: str = "量光孪生 · 1:1 M6 光学平台装调工程蓝图",
    theme: str = "print",
    engine: QuantumOpticsEngine | None = None,
) -> str:
    """Generate a self-contained printable 1:1 M6 Optical Breadboard Engineering Blueprint SVG."""
    eng = engine or QuantumOpticsEngine()
    sim: SimulationResult = eng.simulate(bench, seed=42, deterministic_counts=True)
    mfg = diagnose_bench_manufacturability(bench, eng, compact=False)
    summary = mfg["summary"]
    build_order = mfg["build_order_map"]
    tols = mfg["tolerance_hotspots"]
    mounts = mfg["mounts"]
    opl = mfg["opl"]

    is_print = theme != "dark"
    bg = "#ffffff" if is_print else "#080b10"
    plate_bg = "#f8fafc" if is_print else "#0c1018"
    plate_border = "#cbd5e1" if is_print else "#1f293b"
    fg = "#0f172a" if is_print else "#e2e8f0"
    muted = "#475569" if is_print else "#94a3b8"
    hole_col = "#cbd5e1" if is_print else "#243247"
    card_bg = "#f1f5f9" if is_print else "#111827"

    cell = 52
    pad_x = 52
    pad_y = 92
    pitch = bench.grid_pitch_mm
    bw, bh = mounts.get("breadboard_mm", (bench.width * pitch, bench.height * pitch))
    nx, ny = math.ceil(bw / pitch), math.ceil(bh / pitch)
    board_w, board_h = bw / pitch * cell, bh / pitch * cell
    placed = {
        nid: (optic, point)
        for optic in mounts.get("physical_optics", [])
        for nid, point in zip(optic["logical_node_ids"], optic["beam_axes_mm"])
    }
    svg_w = max(980, pad_x * 2 + board_w)
    # Space below breadboard for side-elevation strip + BOM table
    flat_items = [it for stage in mfg["assembly_stages"] for it in stage["items"]]
    bom_rows = len(flat_items)
    groups = mounts["physical_groups"]
    physical_count = bom_rows - sum(len(g["members"]) - 1 for g in groups.values() if g["ready"])
    def column_width(strings):
        return max((sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in v) * 6 + 16
                    for v in strings), default=0)
    hardware_x = 340
    settings_x = hardware_x + max(216, column_width(it["hardware"] for it in flat_items))
    tolerance_x = settings_x + max(258, column_width(it["setting"] for it in flat_items))
    svg_w = max(svg_w, tolerance_x + 200)
    elev_y = pad_y + board_h + 44
    bom_y = elev_y + 92
    svg_h = bom_y + 44 + bom_rows * 20 + len(groups) * 16 + 48

    pitch = float(bench.grid_pitch_mm)
    def cx(gx):
        return pad_x + gx * cell + cell / 2.0
    def cy(gy):
        return pad_y + gy * cell + cell / 2.0

    def _bcol(pol: str) -> str:
        if pol == "PUMP":
            return "#7c3aed" if is_print else "#a855f7"
        if pol == "H":
            return "#0284c7" if is_print else "#38bdf8"
        if pol == "V":
            return "#e11d48" if is_print else "#fb7185"
        return "#d97706" if is_print else "#fbbf24"

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {svg_w * pitch / cell:.6f} {svg_h * pitch / cell:.6f}" '
        f'width="{svg_w * pitch / cell:.6f}mm" height="{svg_h * pitch / cell:.6f}mm">',
        f'<g transform="scale({pitch / cell:.15g})">',
        f'<rect x="0" y="0" width="{svg_w}" height="{svg_h}" fill="{bg}"/>',
        # Header engineering title block
        f'<rect x="20" y="14" width="{svg_w - 40}" height="58" rx="6" fill="{card_bg}" stroke="{plate_border}" stroke-width="1"/>',
        f'<text x="34" y="37" fill="{fg}" font-size="16" font-weight="700" font-family="system-ui, -apple-system, sans-serif">{html.escape(title)}</text>',
        f'<text x="34" y="57" fill="{muted}" font-size="10.5" font-family="monospace">'
        f"M6 孔距 {pitch:.0f} mm · 台面 {bw:.0f}×{bh:.0f} mm · 光轴高度 Z={bench.beam_height_mm:.0f} mm · "
        f"相干长度 Lc={opl['coherence_length_um']:.0f} μm · 器件 {len(bench.components)} 件 · 预测可见度 V={summary['global_visibility']:.3f}"
        f"</text>",
        # Verdict badge on right
        f'<rect x="{svg_w - 236}" y="26" width="202" height="34" rx="5" '
        f'fill="{"#dcfce7" if summary["verdict"] == "READY_TO_BUILD" else "#fef3c7"}" '
        f'stroke="{"#16a34a" if summary["verdict"] == "READY_TO_BUILD" else "#d97706"}" stroke-width="1.2"/>',
        f'<text x="{svg_w - 135}" y="47" text-anchor="middle" '
        f'fill="{"#166534" if summary["verdict"] == "READY_TO_BUILD" else "#92400e"}" '
        f'font-size="11.5" font-weight="700" font-family="system-ui, sans-serif">'
        f"{html.escape(summary['verdict_zh'])} ({summary['manufacturability_score'] * 100:.0f}分)</text>",
        # Breadboard frame
        f'<rect x="{pad_x - 6}" y="{pad_y - 6}" width="{board_w + 12}" height="{board_h + 12}" rx="6" fill="{plate_bg}" stroke="{plate_border}" stroke-width="1.3"/>',
    ]

    # Rulers in M6 hole index + mm
    for gx in range(nx):
        parts.append(
            f'<text x="{cx(gx):.1f}" y="{pad_y - 12}" text-anchor="middle" fill="{muted}" font-size="9" font-family="monospace">'
            f'X{gx} ({gx * int(pitch)})</text>'
            if gx % 2 == 0
            else f'<text x="{cx(gx):.1f}" y="{pad_y - 12}" text-anchor="middle" fill="{muted}" font-size="8.5" font-family="monospace">{gx}</text>'
        )
    for gy in range(ny):
        parts.append(
            f'<text x="{pad_x - 14}" y="{cy(gy) + 3:.1f}" text-anchor="end" fill="{muted}" font-size="9" font-family="monospace">'
            f'Y{gy}·{gy * int(pitch)}</text>'
        )

    # M6 tapped holes
    for gy in range(ny):
        for gx in range(nx):
            parts.append(f'<circle cx="{cx(gx):.1f}" cy="{cy(gy):.1f}" r="1.9" fill="{hole_col}"/>')

    # Optical beams
    for edge in mounts.get("routes", []):
        a, b = [placed[edge[k]][1] for k in ("src_node", "dst_node")]
        parts.append(
            f'<line x1="{cx(a[0] / pitch)}" y1="{cy(a[1] / pitch)}" x2="{cx(b[0] / pitch)}" y2="{cy(b[1] / pitch)}" stroke="#18869c"/>'
        )
    for b in [] if placed else sim.beams:
        col = _bcol(b.pol_label)
        sw = max(1.4, min(4.2, 1.5 + 2.5 * math.sqrt(max(b.intensity, 0.02))))
        x1, y1, x2, y2 = cx(b.x1), cy(b.y1), cx(b.x2), cy(b.y2)
        parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{col}" stroke-width="{sw:.2f}" stroke-linecap="round" opacity="{max(0.35, min(0.95, 0.35 + 0.6 * math.sqrt(max(b.intensity, 0.0)))) :.2f}"/>'
        )
        # Direction chevron at midpoint
        mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
        parts.append(
            f'<polygon points="-3.2,-2.4 3.5,0 -3.2,2.4" fill="{col}" transform="translate({mx:.1f},{my:.1f}) rotate({ang:.1f})"/>'
        )

    # Highlight OPL-mismatched segments in crimson dashed overlay
    for seg in [] if placed else opl.get("mismatched_segments", []):
        x1, y1, x2, y2 = cx(seg["x1"]), cy(seg["y1"]), cx(seg["x2"]), cy(seg["y2"])
        parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="#dc2626" stroke-width="4.2" stroke-dasharray="5 3" opacity="0.85"/>'
        )

    # Components + build order badges + tolerance/collision rings
    for comp in bench.components:
        gx, gy = placed[comp.id][0]["hole_xy"] if comp.id in placed else (comp.x, comp.y)
        px, py = cx(gx), cy(gy)
        tol_info = tols.get(comp.id)
        m_flag = mounts["component_flags"].get(comp.id)
        b_ord = build_order.get(comp.id, 0)

        parts.append(f'<g transform="translate({px:.1f},{py:.1f})">')
        if m_flag == "collision":
            parts.append('<rect x="-24" y="-24" width="48" height="48" rx="4" fill="none" stroke="#dc2626" stroke-width="1.8" stroke-dasharray="3 2"/>')
        elif tol_info and tol_info["level"] == "critical":
            parts.append('<circle r="22" fill="none" stroke="#ea580c" stroke-width="1.5" stroke-dasharray="3 2"/>')
        parts.append(_svg_component_glyph(comp, is_print))
        # Build order circle badge (bottom-right)
        parts.append(
            f'<circle cx="17" cy="17" r="7.5" fill="{"#0f172a" if is_print else "#38bdf8"}"/>'
            f'<text x="17" y="19.8" text-anchor="middle" fill="{"#ffffff" if is_print else "#080b10"}" '
            f'font-size="8" font-weight="700" font-family="monospace">{b_ord}</text>'
        )
        # Critical tolerance callout below
        if tol_info and tol_info["level"] == "critical":
            parts.append(
                f'<text y="25" text-anchor="middle" fill="#dc2626" font-size="7" font-weight="700" font-family="monospace">'
                f'±{tol_info["recommended_max_tolerance"]}{tol_info["unit"]}</text>'
            )
        parts.append("</g>")

    # Legend strip right under breadboard
    ly = pad_y + board_h + 24
    parts.append(
        f'<text x="{pad_x}" y="{ly}" fill="{muted}" font-size="10" font-family="system-ui, sans-serif">'
        f'图例：紫色=405 nm 泵浦 · 蓝色=|H⟩ · 玫红=|V⟩ · 琥珀=叠加态 · 黑色圆标 ①②③=建议物理搭建顺序 · 橙虚圈=严控公差(&lt;±0.5°) · 红虚框=25 mm 占空/光程预警'
        f'</text>'
    )

    # Side-elevation Z = 100 mm optical axis beam height strip
    parts.append(
        f'<rect x="20" y="{elev_y}" width="{svg_w - 40}" height="74" rx="6" fill="{card_bg}" stroke="{plate_border}" stroke-width="1"/>'
        f'<text x="34" y="{elev_y + 18}" fill="{fg}" font-size="11" font-weight="700" font-family="system-ui, sans-serif">'
        f'侧视光轴高度基准 (Z = {bench.beam_height_mm:.0f} mm) 与 1:1 光程/装调要点</text>'
        f'<line x1="34" y1="{elev_y + 58}" x2="{svg_w - 34}" y2="{elev_y + 58}" stroke="{muted}" stroke-width="2"/>'
        f'<line x1="34" y1="{elev_y + 36}" x2="{svg_w - 34}" y2="{elev_y + 36}" stroke="#0284c7" stroke-width="1.6" stroke-dasharray="6 3"/>'
        f'<text x="40" y="{elev_y + 32}" fill="#0284c7" font-size="9" font-family="monospace">光轴 Z = {bench.beam_height_mm:.0f} mm (全桌双光阑锁平)</text>'
        f'<text x="40" y="{elev_y + 53}" fill="{muted}" font-size="9" font-family="monospace">M6 光学平台面 Z = 0 mm · '
        f'ΔOPL 最大={opl["max_total_mismatch_um"]:.1f} μm (Lc={opl["coherence_length_um"]:.0f} μm) · '
        f'碰撞={mounts["collision_count"]} · 截断={len(mfg["clipping_warnings"])}</text>'
    )
    if summary["actionable_fixes"]:
        fix_txt = html.escape(summary["actionable_fixes"][0][:92])
        parts.append(
            f'<text x="{svg_w - 34}" y="{elev_y + 32}" text-anchor="end" fill="#dc2626" font-size="9.5" font-weight="600" font-family="system-ui, sans-serif">'
            f'首要装调建议：{fix_txt}</text>'
        )

    # Bottom BOM & Assembly Order Table
    parts.append(
        f'<text x="24" y="{bom_y + 14}" fill="{fg}" font-size="12" font-weight="700" font-family="system-ui, sans-serif">'
        f'分步物理装调清单 (BOM · {bom_rows} 个安装位置，按经核实共用口径计 {physical_count} 件)</text>'
    )
    cols = [24, 64, 235, hardware_x, settings_x, tolerance_x]
    headers = ["序", "器件 ID", "M6 孔位 (mm)", "推荐架具/晶体规格", "设定参数", "公差/自检"]
    hy = bom_y + 34
    parts.append(f'<rect x="20" y="{hy - 13}" width="{svg_w - 40}" height="20" fill="{card_bg}" stroke="{plate_border}" stroke-width="0.8"/>')
    for hx, htxt in zip(cols, headers):
        parts.append(f'<text x="{hx}" y="{hy}" fill="{fg}" font-size="9.5" font-weight="700" font-family="system-ui, sans-serif">{htxt}</text>')

    for idx, it in enumerate(flat_items):
        ry = hy + 20 + idx * 20
        cid = it["component_id"]
        tol_info = tols.get(cid)
        tol_str = f'±{tol_info["recommended_max_tolerance"]}{tol_info["unit"]}' if tol_info else "常规"
        if mounts["component_flags"].get(cid) == "collision":
            tol_str += " · 占空冲突"
        row_vals = [
            f"#{it['build_order']}",
            f"{cid} ({it['type']})"
            + (f" / {it['physical_id']}" if it["physical_id"] and it["physical_id"] != cid else ""),
            f"({it['grid'][0]},{it['grid'][1]}) {it['position_mm']['x']:.0f},{it['position_mm']['y']:.0f}",
            it["hardware"],
            it["setting"],
            tol_str,
        ]
        if idx % 2 == 1:
            parts.append(f'<rect x="20" y="{ry - 13}" width="{svg_w - 40}" height="19" fill="{card_bg}" opacity="0.55"/>')
        for cx_t, val in zip(cols, row_vals):
            parts.append(
                f'<text x="{cx_t}" y="{ry}" fill="{fg if cx_t == cols[0] else muted}" font-size="9" font-family="monospace">{html.escape(str(val))}</text>'
            )

    for row, (physical_id, group) in enumerate(groups.items()):
        members = html.escape(", ".join(group["members"]))
        status = "共用一件，设定及全跨度净口径已核对" if group["ready"] else "共用条件未满足，按独立件计数并复核架具"
        parts.append(f'<text x="24" y="{hy + (bom_rows + 1)*20 + row*16}" fill="{fg}" font-size="9">'
                     f'physical_id={html.escape(physical_id)} · {members} · {status}</text>')
    bar_end = 24 + 100 * cell / pitch
    parts.extend([
        f'<path d="M24 {svg_h-42} H{bar_end}" stroke="{fg}" stroke-width="2"/>',
        f'<text x="{bar_end+5}" y="{svg_h-39}" fill="{fg}" font-size="10">100 mm</text>',
        f'<text x="24" y="{svg_h-26}" fill="{fg}" font-size="9">公用设施：泵浦激光、对准光阑、符合电子学、光束终端。共享光学件须核实 physical_id、同一光学设定与净口径；独立通道须核实微型架具间隙。</text>',
    ])
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    parts.append(
        f'<text x="24" y="{svg_h - 14}" fill="{muted}" font-size="9" font-family="monospace">'
        f'LiangGuang Twin (量光孪生) · 13-Device Free-Space Quantum Optics Engineering Blueprint · Generated {ts}</text>'
    )
    parts.append("</g></svg>")
    return "\n".join(parts)
