"""Physical Manufacturability Diagnostics, Step-by-Step Assembly Planner & 1:1 M6 Blueprint SVG Generator.

Unified single source of truth serving BOTH:
  - AI Agents / RLVR Environments (compact JSON diagnostics: OPL mismatch, mirror shift compensation,
    physical mount collisions, 3D Gaussian aperture clipping, tightest tolerances, manufacturability score)
  - Human Experimentalists (canvas overlay data, 5-stage step-by-step build sequence, and printable
    1:1 M6 optical breadboard engineering blueprint SVG).
"""

from __future__ import annotations

import html
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from liangguang.core.types import BenchState, ComponentSpec, ComponentType, Direction, SimulationResult
from liangguang.physics.engine import QuantumOpticsEngine, bd_displacement_delta, reflect_dir
from liangguang.physics.gaussian_3d import match_thorlabs_nir_lens, trace_3d_gaussian_bench
from liangguang.physics.lab_engineering import _hardware_mount_spec, generate_alignment_guide

# Refractive indices at 810 nm and nominal physical optical thicknesses (mm)
_N_AIR_810 = 1.00027
_N_BK7_810 = 1.5106
_N_FS_810 = 1.4531
_N_QUARTZ_810 = 1.5382
_N_CALCITE_O_810 = 1.6484
_N_CALCITE_E_810 = 1.4819
_N_YVO4_O_810 = 1.9718
_N_YVO4_E_810 = 2.1856

# Real commercial optical mount footprints on 25 mm M6 grid: (axial_mm, transverse_mm, mount_label)
_MOUNT_FOOTPRINT_MM: dict[ComponentType, tuple[float, float, str]] = {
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


@dataclass
class _OPLRay:
    x: int
    y: int
    direction: Direction
    arm: str
    geom_opl_mm: float = 0.0
    material_opl_mm: float = 0.0
    bd_disp_count: int = 0
    bd_straight_count: int = 0
    path_components: list[str] = field(default_factory=list)
    mirrors_visited: list[str] = field(default_factory=list)
    segments: list[tuple[int, int, int, int]] = field(default_factory=list)
    hops: int = 0


def _component_material_opl_mm(comp: ComponentSpec, bd_displaced: bool = False) -> float:
    """Extra optical path length (n - n_air) * L in mm introduced by passing through comp's substrate."""
    t = comp.type
    p = comp.params or {}
    if t in (ComponentType.PBS, ComponentType.BS):
        # 25.4 mm N-BK7 cube
        return (_N_BK7_810 - _N_AIR_810) * 25.4
    if t in (ComponentType.HWP, ComponentType.QWP):
        # 1.5 mm zero-order quartz waveplate
        return (_N_QUARTZ_810 - _N_AIR_810) * 1.5
    if t in (ComponentType.IF, ComponentType.DM):
        return (_N_FS_810 - _N_AIR_810) * 3.0
    if t == ComponentType.LENS:
        return (_N_BK7_810 - _N_AIR_810) * 4.5
    if t == ComponentType.BD:
        wo = float(p.get("walkoff_mm", 4.0))
        mat = str(p.get("material", "Calcite")).lower()
        if mat == "yvo4":
            length = wo * 9.90
            n_eff = _N_YVO4_E_810 if bd_displaced else _N_YVO4_O_810
        else:
            length = wo * 9.42
            n_eff = _N_CALCITE_E_810 if bd_displaced else _N_CALCITE_O_810
        return (n_eff - _N_AIR_810) * length
    return 0.0


def analyze_multipath_opl(bench: BenchState) -> dict[str, Any]:
    """Trace exact geometric + substrate optical path lengths (OPL) for every coherent path to each APD."""
    pitch = float(bench.grid_pitch_mm)
    grid: dict[tuple[int, int], ComponentSpec] = {(c.x, c.y): c for c in bench.components}
    sources = [c for c in bench.components if c.type == ComponentType.PPKTP]

    if_comps = [c for c in bench.components if c.type == ComponentType.IF]
    fwhm_nm = min((float(c.params.get("fwhm_nm", 3.0)) for c in if_comps), default=3.0)
    lam_nm = float(if_comps[0].params.get("center_nm", 810.0)) if if_comps else 810.0
    # Gaussian spectral filter coherence length: L_c = (2 ln 2 / pi) * lambda^2 / Delta_lambda
    coherence_len_um = (2.0 * math.log(2.0) / math.pi) * (lam_nm * lam_nm) / max(fwhm_nm, 0.05) * 1e-3

    if not sources:
        return {
            "coherence_length_um": round(coherence_len_um, 1),
            "filter_fwhm_nm": fwhm_nm,
            "all_matched": True,
            "max_geom_mismatch_um": 0.0,
            "max_total_mismatch_um": 0.0,
            "detector_reports": [],
            "mismatched_segments": [],
            "recommendations": [],
        }

    src = sources[0]
    queue: list[_OPLRay] = [
        _OPLRay(
            x=src.x,
            y=src.y,
            direction=Direction(str(src.params.get("emit_dir", "E"))),
            arm="signal",
            path_components=[src.id],
        )
    ]
    if str(src.params.get("spdc_mode", "heralded")) == "entangled":
        idler_d = Direction(str(src.params.get("idler_dir", "S")))
        queue.append(_OPLRay(x=src.x, y=src.y, direction=idler_d, arm="idler", path_components=[src.id]))

    arrivals: dict[str, list[_OPLRay]] = {}
    max_rays = 2400
    processed = 0

    while queue and processed < max_rays:
        ray = queue.pop(0)
        processed += 1
        if ray.hops > 72:
            continue
        dx, dy = ray.direction.delta()
        nx, ny = ray.x + dx, ray.y + dy
        if not (0 <= nx < bench.width and 0 <= ny < bench.height):
            continue

        step_geom = pitch * _N_AIR_810
        seg = (ray.x, ray.y, nx, ny)
        comp = grid.get((nx, ny))

        if comp is None:
            queue.append(
                _OPLRay(
                    x=nx,
                    y=ny,
                    direction=ray.direction,
                    arm=ray.arm,
                    geom_opl_mm=ray.geom_opl_mm + step_geom,
                    material_opl_mm=ray.material_opl_mm,
                    bd_disp_count=ray.bd_disp_count,
                    bd_straight_count=ray.bd_straight_count,
                    path_components=ray.path_components,
                    mirrors_visited=ray.mirrors_visited,
                    segments=ray.segments + [seg],
                    hops=ray.hops + 1,
                )
            )
            continue

        if comp.type == ComponentType.APD:
            arrivals.setdefault(comp.id, []).append(
                _OPLRay(
                    x=nx,
                    y=ny,
                    direction=ray.direction,
                    arm=ray.arm,
                    geom_opl_mm=ray.geom_opl_mm + step_geom,
                    material_opl_mm=ray.material_opl_mm,
                    bd_disp_count=ray.bd_disp_count,
                    bd_straight_count=ray.bd_straight_count,
                    path_components=ray.path_components + [comp.id],
                    mirrors_visited=ray.mirrors_visited,
                    segments=ray.segments + [seg],
                    hops=ray.hops + 1,
                )
            )
            continue

        if comp.type == ComponentType.MIRROR:
            orient = str(comp.params.get("orientation", "/"))
            ndir = reflect_dir(ray.direction, orient)
            stage_mm = float(comp.params.get("stage_offset_mm", 0.0))
            piezo_mm = float(comp.params.get("piezo_nm", 0.0)) * 1e-6
            # Mirror on 45-deg linear stage shifts OPL by sqrt(2) * stage_offset
            extra_geom = stage_mm * math.sqrt(2.0) + piezo_mm
            queue.append(
                _OPLRay(
                    x=nx,
                    y=ny,
                    direction=ndir,
                    arm=ray.arm,
                    geom_opl_mm=ray.geom_opl_mm + step_geom + extra_geom,
                    material_opl_mm=ray.material_opl_mm,
                    bd_disp_count=ray.bd_disp_count,
                    bd_straight_count=ray.bd_straight_count,
                    path_components=ray.path_components + [comp.id],
                    mirrors_visited=ray.mirrors_visited + [comp.id],
                    segments=ray.segments + [seg],
                    hops=ray.hops + 1,
                )
            )
            continue

        if comp.type == ComponentType.BS:
            orient = str(comp.params.get("orientation", "/"))
            mat_opl = _component_material_opl_mm(comp)
            # Transmitted branch
            queue.append(
                _OPLRay(
                    x=nx,
                    y=ny,
                    direction=ray.direction,
                    arm=ray.arm,
                    geom_opl_mm=ray.geom_opl_mm + step_geom,
                    material_opl_mm=ray.material_opl_mm + mat_opl,
                    bd_disp_count=ray.bd_disp_count,
                    bd_straight_count=ray.bd_straight_count,
                    path_components=ray.path_components + [comp.id],
                    mirrors_visited=ray.mirrors_visited,
                    segments=ray.segments + [seg],
                    hops=ray.hops + 1,
                )
            )
            # Reflected branch
            rdir = reflect_dir(ray.direction, orient)
            queue.append(
                _OPLRay(
                    x=nx,
                    y=ny,
                    direction=rdir,
                    arm=ray.arm,
                    geom_opl_mm=ray.geom_opl_mm + step_geom,
                    material_opl_mm=ray.material_opl_mm + mat_opl,
                    bd_disp_count=ray.bd_disp_count,
                    bd_straight_count=ray.bd_straight_count,
                    path_components=ray.path_components + [comp.id],
                    mirrors_visited=ray.mirrors_visited,
                    segments=ray.segments + [seg],
                    hops=ray.hops + 1,
                )
            )
            continue

        if comp.type == ComponentType.PBS:
            mat_opl = _component_material_opl_mm(comp)
            # PPBS with beam_dump_reflected only transmits
            queue.append(
                _OPLRay(
                    x=nx,
                    y=ny,
                    direction=ray.direction,
                    arm=ray.arm,
                    geom_opl_mm=ray.geom_opl_mm + step_geom,
                    material_opl_mm=ray.material_opl_mm + mat_opl,
                    bd_disp_count=ray.bd_disp_count,
                    bd_straight_count=ray.bd_straight_count,
                    path_components=ray.path_components + [comp.id],
                    mirrors_visited=ray.mirrors_visited,
                    segments=ray.segments + [seg],
                    hops=ray.hops + 1,
                )
            )
            if not bool(comp.params.get("beam_dump_reflected", False)):
                orient = str(comp.params.get("orientation", "/"))
                rdir = reflect_dir(ray.direction, orient)
                queue.append(
                    _OPLRay(
                        x=nx,
                        y=ny,
                        direction=rdir,
                        arm=ray.arm,
                        geom_opl_mm=ray.geom_opl_mm + step_geom,
                        material_opl_mm=ray.material_opl_mm + mat_opl,
                        bd_disp_count=ray.bd_disp_count,
                        bd_straight_count=ray.bd_straight_count,
                        path_components=ray.path_components + [comp.id],
                        mirrors_visited=ray.mirrors_visited,
                        segments=ray.segments + [seg],
                        hops=ray.hops + 1,
                    )
                )
            continue

        if comp.type == ComponentType.BD:
            disp_dir = int(comp.params.get("displacement_dir", 1))
            ddx, ddy = bd_displacement_delta(ray.direction, disp_dir)
            # Straight branch (ordinary ray)
            queue.append(
                _OPLRay(
                    x=nx,
                    y=ny,
                    direction=ray.direction,
                    arm=ray.arm,
                    geom_opl_mm=ray.geom_opl_mm + step_geom,
                    material_opl_mm=ray.material_opl_mm + _component_material_opl_mm(comp, bd_displaced=False),
                    bd_disp_count=ray.bd_disp_count,
                    bd_straight_count=ray.bd_straight_count + 1,
                    path_components=ray.path_components + [comp.id],
                    mirrors_visited=ray.mirrors_visited,
                    segments=ray.segments + [seg],
                    hops=ray.hops + 1,
                )
            )
            # Displaced branch (extraordinary ray shifted to (nx + ddx - dx, ny + ddy - dy) -> actually next cell is (nx+ddx, ny+ddy) in engine!)
            # Engine steps BD from (nx, ny) directly to (nx+ddx, ny+ddy) for displaced pol.
            tx, ty = nx + ddx, ny + ddy
            if 0 <= tx < bench.width and 0 <= ty < bench.height:
                # In a BD walk, the walkoff lateral displacement is 4 mm (not 25 mm grid), so physical geometric path length equals step_geom;
                # the actual OPL difference comes from birefringent refractive index (n_e vs n_o) in _component_material_opl_mm.
                next_comp = grid.get((tx, ty))
                disp_ray = _OPLRay(
                    x=tx,
                    y=ty,
                    direction=ray.direction,
                    arm=ray.arm,
                    geom_opl_mm=ray.geom_opl_mm + 2.0 * step_geom,
                    material_opl_mm=ray.material_opl_mm + _component_material_opl_mm(comp, bd_displaced=True),
                    bd_disp_count=ray.bd_disp_count + 1,
                    bd_straight_count=ray.bd_straight_count,
                    path_components=ray.path_components + [comp.id],
                    mirrors_visited=ray.mirrors_visited,
                    segments=ray.segments + [seg, (nx, ny, tx, ty)],
                    hops=ray.hops + 2,
                )
                if next_comp is not None and next_comp.type == ComponentType.APD:
                    disp_ray.path_components = disp_ray.path_components + [next_comp.id]
                    arrivals.setdefault(next_comp.id, []).append(disp_ray)
                else:
                    # Back-step x,y so loop advances into (tx, ty) cleanly — instead handle inline if comp at (tx, ty)
                    # Simpler: step ray from (tx - dx, ty - dy) only for clean handling? No, handle comp at (tx, ty) by stepping virtual coordinate:
                    disp_ray.x = tx - dx
                    disp_ray.y = ty - dy
                    disp_ray.geom_opl_mm -= step_geom
                    disp_ray.hops -= 1
                    queue.append(disp_ray)
            continue

        # Straight-through components: DM, IF, LENS, HWP, QWP, FC, SMF
        queue.append(
            _OPLRay(
                x=nx,
                y=ny,
                direction=ray.direction,
                arm=ray.arm,
                geom_opl_mm=ray.geom_opl_mm + step_geom,
                material_opl_mm=ray.material_opl_mm + _component_material_opl_mm(comp),
                bd_disp_count=ray.bd_disp_count,
                bd_straight_count=ray.bd_straight_count,
                path_components=ray.path_components + [comp.id],
                mirrors_visited=ray.mirrors_visited,
                segments=ray.segments + [seg],
                hops=ray.hops + 1,
            )
        )

    detector_reports: list[dict[str, Any]] = []
    mismatched_segments: list[dict[str, Any]] = []
    recommendations: list[str] = []
    max_geom_um = 0.0
    max_total_um = 0.0

    for apd_id, rays in sorted(arrivals.items()):
        # Deduplicate rays by identical (round(geom, 4), round(mat, 4), mirrors)
        unique_rays: list[_OPLRay] = []
        seen_sig: set[tuple[float, float, tuple[str, ...]]] = set()
        for r in rays:
            sig = (round(r.geom_opl_mm, 4), round(r.material_opl_mm, 4), tuple(r.mirrors_visited))
            if sig not in seen_sig:
                seen_sig.add(sig)
                unique_rays.append(r)

        geoms = [r.geom_opl_mm for r in unique_rays]
        totals = [r.geom_opl_mm + r.material_opl_mm for r in unique_rays]
        delta_geom_um = (max(geoms) - min(geoms)) * 1000.0 if len(geoms) >= 2 else 0.0
        delta_total_um = (max(totals) - min(totals)) * 1000.0 if len(totals) >= 2 else 0.0
        delta_mat_um = abs(delta_total_um - delta_geom_um)
        max_geom_um = max(max_geom_um, delta_geom_um)
        max_total_um = max(max_total_um, delta_total_um)

        geom_ok = delta_geom_um <= coherence_len_um
        total_ok = delta_total_um <= coherence_len_um
        vis_est = math.exp(-4.0 * math.log(2.0) * ((delta_total_um / max(coherence_len_um, 1.0)) ** 2)) if len(totals) >= 2 else 1.0

        # Recommend exact mirror stage shift to zero out ΔOPL
        comp_action = "各干涉臂光程自动配平，无需额外光程补偿。"
        recommended_mirror_shift_um: float | None = None
        target_mirror: str | None = None

        if len(unique_rays) >= 2 and not total_ok:
            # Find shortest arm and longest arm
            r_min = min(unique_rays, key=lambda r: r.geom_opl_mm + r.material_opl_mm)
            r_max = max(unique_rays, key=lambda r: r.geom_opl_mm + r.material_opl_mm)
            # Mirrors unique to the shorter arm (extending it matches longer arm)
            short_mirrors = [m for m in r_min.mirrors_visited if m not in r_max.mirrors_visited]
            long_mirrors = [m for m in r_max.mirrors_visited if m not in r_min.mirrors_visited]
            shift_um = delta_total_um / math.sqrt(2.0)  # 45-degree mirror translation stage
            recommended_mirror_shift_um = round(shift_um, 1)

            if short_mirrors:
                target_mirror = short_mirrors[0]
                comp_action = (
                    f"将 45° 反射镜 '{target_mirror}' 平移台向外推进 +{shift_um:.1f} μm "
                    f"(+{shift_um / 1000.0:.3f} mm)，即可精确补偿 ΔOPL = {delta_total_um:.1f} μm"
                    + (f"（其中玻璃/晶体色散光程占 {delta_mat_um:.0f} μm）。" if delta_mat_um > 50.0 else "。")
                )
            elif long_mirrors:
                target_mirror = long_mirrors[0]
                comp_action = (
                    f"将 45° 反射镜 '{target_mirror}' 平移台向内回缩 -{shift_um:.1f} μm "
                    f"(-{shift_um / 1000.0:.3f} mm)，以对齐两臂光程差 ΔOPL = {delta_total_um:.1f} μm。"
                )
            else:
                comp_action = (
                    f"两干涉臂总光程差 ΔOPL = {delta_total_um:.1f} μm > L_c ({coherence_len_um:.0f} μm)；"
                    f"建议在短臂补加匹配厚度玻璃补偿片/等厚冰洲石晶体或增设可调反射镜延迟线。"
                )
            recommendations.append(f"[{apd_id}] {comp_action}")

            # Flag mismatched segments on the longer/shorter arm for canvas overlay
            common_segs = set(r_min.segments) & set(r_max.segments)
            for sx1, sy1, sx2, sy2 in r_max.segments:
                if (sx1, sy1, sx2, sy2) not in common_segs:
                    mismatched_segments.append(
                        {
                            "x1": sx1,
                            "y1": sy1,
                            "x2": sx2,
                            "y2": sy2,
                            "apd_id": apd_id,
                            "delta_opl_um": round(delta_total_um, 1),
                            "kind": "geometry" if not geom_ok else "substrate_dispersion",
                        }
                    )

        apd_comp = bench.get_component(apd_id)
        detector_reports.append(
            {
                "detector_id": apd_id,
                "label": apd_comp.label if apd_comp else apd_id,
                "num_interfering_paths": len(unique_rays),
                "min_opl_mm": round(min(totals), 3) if totals else 0.0,
                "max_opl_mm": round(max(totals), 3) if totals else 0.0,
                "delta_geom_um": round(delta_geom_um, 1),
                "delta_substrate_um": round(delta_mat_um, 1),
                "delta_total_um": round(delta_total_um, 1),
                "coherence_length_um": round(coherence_len_um, 1),
                "geom_matched": geom_ok,
                "total_matched": total_ok,
                "status": "ok" if total_ok else ("warn_substrate" if geom_ok else "error_geom"),
                "estimated_visibility_factor": round(vis_est, 4),
                "target_mirror_id": target_mirror,
                "recommended_mirror_shift_um": recommended_mirror_shift_um,
                "compensation_instruction": comp_action,
            }
        )

    # Deduplicate mismatched segments
    dedup_segs: list[dict[str, Any]] = []
    seen_s: set[tuple[int, int, int, int]] = set()
    for s in mismatched_segments:
        key = (s["x1"], s["y1"], s["x2"], s["y2"])
        if key not in seen_s:
            seen_s.add(key)
            dedup_segs.append(s)

    all_matched = all(r["total_matched"] for r in detector_reports) if detector_reports else True
    geom_all_matched = all(r["geom_matched"] for r in detector_reports) if detector_reports else True

    return {
        "coherence_length_um": round(coherence_len_um, 1),
        "filter_fwhm_nm": fwhm_nm,
        "all_matched": all_matched,
        "geom_all_matched": geom_all_matched,
        "max_geom_mismatch_um": round(max_geom_um, 1),
        "max_total_mismatch_um": round(max_total_um, 1),
        "detector_reports": detector_reports,
        "mismatched_segments": dedup_segs,
        "recommendations": recommendations,
    }


def analyze_mount_collisions(bench: BenchState) -> dict[str, Any]:
    """Check physical 25 mm M6 optical mount clearances and detect mechanical interference."""
    pitch = float(bench.grid_pitch_mm)
    comps = bench.components
    issues: list[dict[str, Any]] = []
    component_flags: dict[str, str] = {}

    for i in range(len(comps)):
        a = comps[i]
        ax_a, tr_a, lbl_a = _MOUNT_FOOTPRINT_MM[a.type]
        for j in range(i + 1, len(comps)):
            b = comps[j]
            dx_cells = abs(a.x - b.x)
            dy_cells = abs(a.y - b.y)
            if dx_cells > 1 or dy_cells > 1:
                continue
            ax_b, tr_b, lbl_b = _MOUNT_FOOTPRINT_MM[b.type]

            # Distance between M6 hole centers
            dist_mm = math.hypot(dx_cells * pitch, dy_cells * pitch)
            if dy_cells == 0:
                # Adjacent along main X optical axis -> compare axial thicknesses
                req_mm = 0.5 * (ax_a + ax_b)
                axis_mode = "axial_x"
            elif dx_cells == 0:
                # Adjacent transversely along Y -> compare transverse mount diameters
                req_mm = 0.5 * (tr_a + tr_b)
                axis_mode = "transverse_y"
            else:
                # Diagonal neighbors (distance ~35.35 mm for 25 mm pitch)
                req_mm = 0.5 * (math.hypot(ax_a, tr_a) * 0.5 + math.hypot(ax_b, tr_b) * 0.5)
                axis_mode = "diagonal"

            clearance_mm = dist_mm - req_mm
            if clearance_mm >= 3.0:
                continue

            # Shared-aperture parallel multi-rail BD/HWP exception note
            shared_rail = (
                axis_mode == "transverse_y"
                and a.type == b.type
                and a.type in (ComponentType.BD, ComponentType.HWP, ComponentType.QWP, ComponentType.PBS)
            )
            if shared_rail:
                severity = "shared_optic_note"
                advice = f"{a.id} 与 {b.id} 为并行光束相邻通道：真实光学台上通常共用单块大口径 {a.type.value} 或采用 Ø12.7 mm 微型波片架并排。"
            elif clearance_mm < 0.0:
                severity = "collision"
                advice = f"{a.id} ({lbl_a}) 与 {b.id} ({lbl_b}) 中心距 {dist_mm:.1f} mm 小于外径和 {req_mm:.1f} mm，建议错开 1 个 M6 孔位（+25 mm）或改用紧凑底座。"
            else:
                severity = "tight"
                advice = f"{a.id} 与 {b.id} 机械间隙仅 {clearance_mm:.1f} mm，建议先拧紧底座压板再装光学镜片。"

            issues.append(
                {
                    "comp_a": a.id,
                    "comp_b": b.id,
                    "type_a": a.type.value,
                    "type_b": b.type.value,
                    "center_distance_mm": round(dist_mm, 1),
                    "required_mm": round(req_mm, 1),
                    "clearance_mm": round(clearance_mm, 1),
                    "axis_mode": axis_mode,
                    "severity": severity,
                    "advice": advice,
                }
            )
            if severity == "collision":
                component_flags[a.id] = "collision"
                component_flags[b.id] = "collision"
            elif severity == "tight":
                component_flags.setdefault(a.id, "tight")
                component_flags.setdefault(b.id, "tight")

    hard_collisions = [x for x in issues if x["severity"] == "collision"]
    tight_pairs = [x for x in issues if x["severity"] == "tight"]
    shared_notes = [x for x in issues if x["severity"] == "shared_optic_note"]

    return {
        "collision_count": len(hard_collisions),
        "tight_count": len(tight_pairs),
        "shared_rail_count": len(shared_notes),
        "ok": len(hard_collisions) == 0,
        "issues": issues,
        "component_flags": component_flags,
    }


def build_assembly_plan(bench: BenchState) -> list[dict[str, Any]]:
    """Organize all components into 5 physical laboratory build stages with 1..N assembly order."""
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
            hw, setting, guide = _hardware_mount_spec(comp)
            items.append(
                {
                    "build_order": order_counter,
                    "component_id": comp.id,
                    "type": comp.type.value,
                    "label": comp.label or comp.id,
                    "grid": [comp.x, comp.y],
                    "position_mm": {
                        "x": round(comp.x * pitch, 1),
                        "y": round(comp.y * pitch, 1),
                        "z": round(bench.beam_height_mm, 1),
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
    opl = analyze_multipath_opl(bench)
    mounts = analyze_mount_collisions(bench)
    gauss = trace_3d_gaussian_bench(bench)
    guide = generate_alignment_guide(bench, eng)
    stages = build_assembly_plan(bench)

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
    for pt in gauss.get("profile", []):
        cid = pt.get("component_id", "")
        if cid.startswith("air_"):
            continue
        comp = bench.get_component(cid)
        if comp is None:
            continue
        wx = float(pt.get("wx_mm", 0.5))
        wy = float(pt.get("wy_mm", 0.5))
        w_max = max(wx, wy)
        ap_r = _CLEAR_APERTURE_RADIUS_MM.get(comp.type, float(pt.get("aperture_mm", 11.5)))
        fill_ratio = w_max / max(ap_r, 0.5)
        is_clipping = fill_ratio > 0.55 or float(pt.get("clipping_transmission", 1.0)) < 0.96
        beam_envelopes[cid] = {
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
    best_smf_eff = max((float(c.get("total_coupling_efficiency", 0.0)) for c in gauss.get("couplings", [])), default=None)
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
    penalty += min(0.30, 0.10 * mounts["collision_count"])
    penalty += min(0.20, 0.08 * len(clipping_warnings))
    mfg_score = round(max(0.0, 1.0 - penalty), 4)

    if mfg_score >= 0.85 and opl["all_matched"] and mounts["ok"] and len(clipping_warnings) == 0:
        verdict = "READY_TO_BUILD"
        verdict_zh = "可直接上台搭建"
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
            + [i["advice"] for i in mounts["issues"] if i["severity"] == "collision"]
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
            "profile_points": len(gauss.get("profile", [])),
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
    board_w = bench.width * cell
    board_h = bench.height * cell
    svg_w = max(980, pad_x * 2 + board_w)
    # Space below breadboard for side-elevation strip + BOM table
    bom_rows = sum(len(s["items"]) for s in mfg["assembly_stages"])
    bom_shown = min(bom_rows, 28)
    elev_y = pad_y + board_h + 44
    bom_y = elev_y + 92
    svg_h = bom_y + 44 + bom_shown * 20 + 48

    pitch = float(bench.grid_pitch_mm)
    cx = lambda gx: pad_x + gx * cell + cell / 2.0
    cy = lambda gy: pad_y + gy * cell + cell / 2.0

    def _bcol(pol: str) -> str:
        if pol == "PUMP":
            return "#7c3aed" if is_print else "#a855f7"
        if pol == "H":
            return "#0284c7" if is_print else "#38bdf8"
        if pol == "V":
            return "#e11d48" if is_print else "#fb7185"
        return "#d97706" if is_print else "#fbbf24"

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {svg_w} {svg_h}" width="{svg_w}" height="{svg_h}">',
        f'<rect x="0" y="0" width="{svg_w}" height="{svg_h}" fill="{bg}"/>',
        # Header engineering title block
        f'<rect x="20" y="14" width="{svg_w - 40}" height="58" rx="6" fill="{card_bg}" stroke="{plate_border}" stroke-width="1"/>',
        f'<text x="34" y="37" fill="{fg}" font-size="16" font-weight="700" font-family="system-ui, -apple-system, sans-serif">{html.escape(title)}</text>',
        f'<text x="34" y="57" fill="{muted}" font-size="10.5" font-family="monospace">'
        f'M6 孔距 {pitch:.0f} mm · 台面 {bench.width * pitch:.0f}×{bench.height * pitch:.0f} mm · 光轴高度 Z={bench.beam_height_mm:.0f} mm · '
        f'相干长度 Lc={opl["coherence_length_um"]:.0f} μm · 器件 {len(bench.components)} 件 · 预测可见度 V={summary["global_visibility"]:.3f}'
        f'</text>',
        # Verdict badge on right
        f'<rect x="{svg_w - 236}" y="26" width="202" height="34" rx="5" '
        f'fill="{"#dcfce7" if summary["verdict"] == "READY_TO_BUILD" else "#fef3c7"}" '
        f'stroke="{"#16a34a" if summary["verdict"] == "READY_TO_BUILD" else "#d97706"}" stroke-width="1.2"/>',
        f'<text x="{svg_w - 135}" y="47" text-anchor="middle" '
        f'fill="{"#166534" if summary["verdict"] == "READY_TO_BUILD" else "#92400e"}" '
        f'font-size="11.5" font-weight="700" font-family="system-ui, sans-serif">'
        f'{html.escape(summary["verdict_zh"])} ({summary["manufacturability_score"]*100:.0f}分)</text>',
        # Breadboard frame
        f'<rect x="{pad_x - 6}" y="{pad_y - 6}" width="{board_w + 12}" height="{board_h + 12}" rx="6" fill="{plate_bg}" stroke="{plate_border}" stroke-width="1.3"/>',
    ]

    # Rulers in M6 hole index + mm
    for gx in range(bench.width):
        parts.append(
            f'<text x="{cx(gx):.1f}" y="{pad_y - 12}" text-anchor="middle" fill="{muted}" font-size="9" font-family="monospace">'
            f'X{gx} ({gx * int(pitch)})</text>'
            if gx % 2 == 0
            else f'<text x="{cx(gx):.1f}" y="{pad_y - 12}" text-anchor="middle" fill="{muted}" font-size="8.5" font-family="monospace">{gx}</text>'
        )
    for gy in range(bench.height):
        parts.append(
            f'<text x="{pad_x - 14}" y="{cy(gy) + 3:.1f}" text-anchor="end" fill="{muted}" font-size="9" font-family="monospace">'
            f'Y{gy}·{gy * int(pitch)}</text>'
        )

    # M6 tapped holes
    for gy in range(bench.height):
        for gx in range(bench.width):
            parts.append(f'<circle cx="{cx(gx):.1f}" cy="{cy(gy):.1f}" r="1.9" fill="{hole_col}"/>')

    # Optical beams
    for b in sim.beams:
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
    for seg in opl.get("mismatched_segments", []):
        x1, y1, x2, y2 = cx(seg["x1"]), cy(seg["y1"]), cx(seg["x2"]), cy(seg["y2"])
        parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="#dc2626" stroke-width="4.2" stroke-dasharray="5 3" opacity="0.85"/>'
        )

    # Components + build order badges + tolerance/collision rings
    for comp in bench.components:
        px, py = cx(comp.x), cy(comp.y)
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
        f'分步物理装调清单 (BOM · 共 {bom_rows} 件，按 ①→{bom_rows} 搭建顺序排列)</text>'
    )
    cols = [24, 64, 154, 274, 490, 748]
    headers = ["序", "器件 ID", "M6 孔位 (mm)", "推荐架具/晶体规格", "设定参数", "公差/自检"]
    hy = bom_y + 34
    parts.append(f'<rect x="20" y="{hy - 13}" width="{svg_w - 40}" height="20" fill="{card_bg}" stroke="{plate_border}" stroke-width="0.8"/>')
    for hx, htxt in zip(cols, headers):
        parts.append(f'<text x="{hx}" y="{hy}" fill="{fg}" font-size="9.5" font-weight="700" font-family="system-ui, sans-serif">{htxt}</text>')

    flat_items = [it for st in mfg["assembly_stages"] for it in st["items"]]
    for idx, it in enumerate(flat_items[:bom_shown]):
        ry = hy + 20 + idx * 20
        cid = it["component_id"]
        tol_info = tols.get(cid)
        tol_str = f'±{tol_info["recommended_max_tolerance"]}{tol_info["unit"]}' if tol_info else "常规"
        if mounts["component_flags"].get(cid) == "collision":
            tol_str += " · 占空冲突"
        row_vals = [
            f'#{it["build_order"]}',
            f'{cid} ({it["type"]})',
            f'({it["grid"][0]},{it["grid"][1]}) {it["position_mm"]["x"]:.0f},{it["position_mm"]["y"]:.0f}',
            it["hardware"][:26],
            it["setting"][:34],
            tol_str,
        ]
        if idx % 2 == 1:
            parts.append(f'<rect x="20" y="{ry - 13}" width="{svg_w - 40}" height="19" fill="{card_bg}" opacity="0.55"/>')
        for cx_t, val in zip(cols, row_vals):
            parts.append(
                f'<text x="{cx_t}" y="{ry}" fill="{fg if cx_t == cols[0] else muted}" font-size="9" font-family="monospace">{html.escape(str(val))}</text>'
            )

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    parts.append(
        f'<text x="24" y="{svg_h - 14}" fill="{muted}" font-size="9" font-family="monospace">'
        f'LiangGuang Twin (量光孪生) · 13-Device Free-Space Quantum Optics Engineering Blueprint · Generated {ts}</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)
