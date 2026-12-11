"""Physical Optical-Table Engineering, Hardware Tolerance Profiles & Alignment Guide Generator.

Translates abstract breadboard layouts into actionable M6 optical-table blueprints (mm coordinates,
recommended mounts, collimation/tilt/waveplate tolerances, path-length & coherence budgets,
perturbation sensitivity rankings, and step-by-step experimental alignment SOPs).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from liangguang.core.catalog import COMPONENT_CATALOG
from liangguang.core.types import BenchState, ComponentSpec, ComponentType
from liangguang.physics.engine import QuantumOpticsEngine


@dataclass(frozen=True)
class LabHardwareProfile:
    """Realistic optical-table hardware tolerance envelope (grounded in published lab error analyses)."""

    id: str
    name_zh: str
    source_reference: str
    waveplate_angle_sigma_deg: float
    waveplate_retardance_sigma_deg: float
    bd_mode_visibility: float
    bd_phase_jitter_deg: float
    pbs_extinction_ratio: float
    mirror_tilt_sigma_mrad: float
    fc_offset_sigma_um: float
    ppktp_werner_visibility: float


LAB_HARDWARE_PROFILES: dict[str, LabHardwareProfile] = {
    "ideal": LabHardwareProfile(
        id="ideal",
        name_zh="理想理论基准 (QuTiP 无硬件误差)",
        source_reference="Ideal textbook Jones / Kraus operators",
        waveplate_angle_sigma_deg=0.0,
        waveplate_retardance_sigma_deg=0.0,
        bd_mode_visibility=1.0,
        bd_phase_jitter_deg=0.0,
        pbs_extinction_ratio=1000.0,
        mirror_tilt_sigma_mrad=0.0,
        fc_offset_sigma_um=0.0,
        ppktp_werner_visibility=0.995,
    ),
    "xue_csrc_bd": LabHardwareProfile(
        id="xue_csrc_bd",
        name_zh="薛鹏组自由空间 BD 实验台标准包络",
        source_reference="Gao & Xue, PRL 132, 176601 (2024) Appendix E (δθ_WP ∈ [-1°,1°], η_BD=0.9995, η_PBS=0.9615)",
        waveplate_angle_sigma_deg=0.28,
        waveplate_retardance_sigma_deg=0.9,
        bd_mode_visibility=0.9995,
        bd_phase_jitter_deg=1.2,
        pbs_extinction_ratio=500.0,
        mirror_tilt_sigma_mrad=0.12,
        fc_offset_sigma_um=0.35,
        ppktp_werner_visibility=0.990,
    ),
    "ustc_collective": LabHardwareProfile(
        id="ustc_collective",
        name_zh="中科大 BD 多步联合测量精密实验台包络",
        source_reference="Hou et al., Nat. Commun. 9, 1414 (2018) (F=0.9946±0.0002) & Zhou et al., PRL 134, 210201 (2025) (F=0.9942±0.0011)",
        waveplate_angle_sigma_deg=0.18,
        waveplate_retardance_sigma_deg=0.75,
        bd_mode_visibility=0.9994,
        bd_phase_jitter_deg=0.9,
        pbs_extinction_ratio=800.0,
        mirror_tilt_sigma_mrad=0.08,
        fc_offset_sigma_um=0.25,
        ppktp_werner_visibility=0.993,
    ),
    "typical_teaching_lab": LabHardwareProfile(
        id="typical_teaching_lab",
        name_zh="常规手动波片架教学 / 研发光学台包络",
        source_reference="Standard manual Thorlabs RSP1 (±0.5°–1.0°) + Calcite BD + 100-TPI kinematic mounts",
        waveplate_angle_sigma_deg=0.65,
        waveplate_retardance_sigma_deg=1.6,
        bd_mode_visibility=0.988,
        bd_phase_jitter_deg=3.0,
        pbs_extinction_ratio=300.0,
        mirror_tilt_sigma_mrad=0.28,
        fc_offset_sigma_um=0.65,
        ppktp_werner_visibility=0.978,
    ),
}


def apply_lab_hardware_profile(
    bench: BenchState,
    profile_id: str | LabHardwareProfile = "xue_csrc_bd",
    seed: int = 42,
) -> BenchState:
    """Return a deep copy of bench with realistic lab hardware tolerances applied via hidden_params."""
    profile = LAB_HARDWARE_PROFILES[profile_id] if isinstance(profile_id, str) else profile_id
    out = bench.model_copy(deep=True)
    if profile.id == "ideal":
        return out

    rng = np.random.default_rng(seed)
    for comp in out.components:
        if comp.type in (ComponentType.HWP, ComponentType.QWP):
            comp.hidden_params["zero_offset_deg"] = float(
                comp.hidden_params.get("zero_offset_deg", 0.0)
                + rng.normal(0.0, profile.waveplate_angle_sigma_deg)
            )
            comp.hidden_params["retardance_err_deg"] = float(
                comp.hidden_params.get("retardance_err_deg", 0.0)
                + rng.normal(0.0, profile.waveplate_retardance_sigma_deg)
            )
        elif comp.type == ComponentType.BD:
            comp.hidden_params["mode_visibility"] = float(
                comp.hidden_params.get("mode_visibility", 1.0) * profile.bd_mode_visibility
            )
            # Exact Kraus Gaussian-phase unraveling of BD dephasing visibility V: sigma_phi = sqrt(-2 ln V)
            deph_sigma_deg = (
                math.degrees(math.sqrt(-2.0 * math.log(max(1e-6, min(1.0, profile.bd_mode_visibility)))))
                if profile.bd_mode_visibility < 1.0
                else 0.0
            )
            tot_phase_sigma = math.hypot(profile.bd_phase_jitter_deg, deph_sigma_deg)
            comp.hidden_params["phase_fault_deg"] = float(
                comp.hidden_params.get("phase_fault_deg", 0.0)
                + rng.normal(0.0, tot_phase_sigma)
            )
        elif comp.type == ComponentType.MIRROR:
            comp.hidden_params["tilt_fault_mrad"] = float(
                comp.hidden_params.get("tilt_fault_mrad", 0.0)
                + rng.normal(0.0, profile.mirror_tilt_sigma_mrad)
            )
            comp.hidden_params["yaw_fault_mrad"] = float(
                comp.hidden_params.get("yaw_fault_mrad", 0.0)
                + rng.normal(0.0, profile.mirror_tilt_sigma_mrad)
            )
        elif comp.type == ComponentType.FC:
            comp.hidden_params["offset_x_um"] = float(
                comp.hidden_params.get("offset_x_um", 0.0)
                + rng.normal(0.0, profile.fc_offset_sigma_um)
            )
            comp.hidden_params["offset_y_um"] = float(
                comp.hidden_params.get("offset_y_um", 0.0)
                + rng.normal(0.0, profile.fc_offset_sigma_um)
            )
        elif comp.type == ComponentType.PBS:
            if "t_h" not in comp.params and "t_v" not in comp.params:
                comp.params["extinction_ratio"] = min(
                    float(comp.params.get("extinction_ratio", 1000.0)),
                    profile.pbs_extinction_ratio,
                )
        elif comp.type == ComponentType.PPKTP:
            if "werner_visibility" not in comp.hidden_params:
                comp.hidden_params["werner_visibility"] = profile.ppktp_werner_visibility
    return out


def _hardware_mount_spec(comp: ComponentSpec) -> tuple[str, str, str]:
    """Return (recommended_hardware, setting_summary, collimation_guide) for lab assembly."""
    p = comp.params
    t = comp.type
    if t == ComponentType.PPKTP:
        mode = str(p.get("spdc_mode", "heralded"))
        temp = float(p.get("crystal_temp_c", 25.0))
        pwr = float(p.get("pump_power_mw", 10.0))
        return (
            "15 mm Type-II PPKTP + TEC 控温炉 (±0.01°C) + 五维微调架",
            f"模式={mode} · 温控={temp:.2f}°C · 泵浦={pwr:.1f} mW · 出射={p.get('emit_dir', 'E')}",
            "405 nm 泵浦光经 f=200 mm 透镜聚焦至晶体中心（腰斑 ~85 μm），先双光阑定准水平光轴 Z 高度",
        )
    if t == ComponentType.DM:
        return (
            "Ø25.4 mm 405R/810T 长通二向色镜 + KM100 45° 精调镜架",
            f"朝向={p.get('orientation', '/')} (45°) · 截止={float(p.get('cutoff_nm', 550.0)):.0f} nm",
            "反射 405 nm 泵浦进入光束挡板 (Beam Dump)，确保 810 nm 透射光斑居中无切边",
        )
    if t == ComponentType.IF:
        c_nm = float(p.get("center_nm", 810.0))
        fwhm = float(p.get("fwhm_nm", 3.0))
        aoi = float(p.get("aoi_deg", 0.0))
        return (
            f"Ø25.4 mm 窄带干涉滤光片 ({c_nm:.0f}±{fwhm:.1f} nm, OD>5) + 俯仰微调镜座",
            f"λ₀={c_nm:.1f} nm · FWHM={fwhm:.1f} nm · 入射倾角 AOI={aoi:.1f}°",
            "垂直入射（背反射回光阑中心）为标称波长；若需微调蓝移通带，可小角度倾斜 AOI（5° 约蓝移 0.7 nm）",
        )
    if t == ComponentType.BD:
        wo = float(p.get("walkoff_mm", 4.0))
        mat = str(p.get("material", "Calcite"))
        length_mm = round(wo * (9.42 if mat.lower() == "calcite" else 9.90), 1)
        ph = float(p.get("phase_offset_deg", 0.0))
        pt = float(p.get("pitch_tilt_mrad", 0.0))
        return (
            f"{mat} 冰洲石/YVO₄ 位移器 (L≈{length_mm} mm, 走离 {wo:.1f} mm) + 精密俯仰/滚转五维台",
            f"平移 {p.get('displaced_pol', 'V')} 偏振 ({'+' if int(p.get('displacement_dir', 1)) > 0 else '-'}1 格) · 目标相位 {ph:.1f}° · 俯仰 {pt:.2f} mrad",
            "先用水平偏振光校准晶体光轴滚转角（保证走离严格在水平/竖直面内），再微调俯仰螺钉锁定干涉相位（~42°/mrad）",
        )
    if t == ComponentType.HWP:
        ang = float(p.get("angle_deg", 0.0))
        return (
            "Ø25.4 mm 810 nm 零级半波片 (λ/2) + PRM1Z8 / RSP1 精密旋转架 (±0.1°)",
            f"快轴刻度角 θ={ang:.2f}° · 零点偏置={float(p.get('zero_offset_deg', 0.0)):.2f}°",
            "安装前在正交 PBS 间找消光最小点标定 0° 零点，确保波片法线与光轴夹角 < 1° 以免引入延迟量偏差",
        )
    if t == ComponentType.QWP:
        ang = float(p.get("angle_deg", 0.0))
        return (
            "Ø25.4 mm 810 nm 零级四分之一波片 (λ/4) + PRM1Z8 / RSP1 精密旋转架 (±0.1°)",
            f"快轴刻度角 θ={ang:.2f}° · 零点偏置={float(p.get('zero_offset_deg', 0.0)):.2f}°",
            "在正交 PBS 间消光标定 0° 零点；验证 45° 时透射/反射 50:50 分光以确认延迟量接近 90°",
        )
    if t == ComponentType.PBS:
        if "t_h" in p or "t_v" in p:
            th = float(p.get("t_h", 1.0))
            tv = float(p.get("t_v", 0.0))
            return (
                f"定制部分偏振分束棱镜 PPBS (T_H={th:.3f}, T_V={tv:.3f}) + 倾斜微调底座",
                f"PPBS 模式 T_H={th:.3f} · T_V={tv:.3f} · 朝向={p.get('orientation', '/')}",
                "核实反射端口进入遮光光阱 (Beam Dump) 或监控 APD，确保入射角 45°±0.5° 以防偏振透过率漂移",
            )
        return (
            "25.4 mm 宽带偏振分束棱镜 PBS (T_H>98%, 消光比 >1000:1) + 精密平移旋转底座",
            f"分光面={p.get('orientation', '/')} · 消光比={float(p.get('extinction_ratio', 1000.0)):.0f}:1",
            "透射光斑居中、90° 反射光与横向 M6 孔列严格平行（双光阑检验）",
        )
    if t == ComponentType.BS:
        r = float(p.get("reflectivity", 0.5))
        return (
            f"25.4 mm 非偏振分束棱镜 NPBS (R:T={r*100:.0f}:{(1-r)*100:.0f}) + 精密旋转底座",
            f"分光面={p.get('orientation', '/')} · 反射率 R={r:.2f}",
            "在等光程干涉仪中，两臂合束前需用双光阑保证两束光在近场与远场完全重合（共线误差 < 0.2 mrad）",
        )
    if t == ComponentType.MIRROR:
        pitch = float(p.get("tip_tilt_mrad", 0.0))
        yaw = float(p.get("yaw_tilt_mrad", 0.0))
        ph = float(p.get("phase_shift_deg", 0.0))
        pzt = float(p.get("piezo_nm", 0.0))
        stage = float(p.get("stage_offset_mm", 0.0))
        return (
            "Ø25.4 mm 810 nm 高反介质镜 (R>99.5%) + KM100 100-TPI 两轴镜架" + (" + PZT 压电位移台" if (abs(ph) > 0.1 or abs(pzt) > 0.1 or stage) else ""),
            f"镜面={p.get('orientation', '/')} (45°) · 俯仰={pitch:.2f} mrad · 偏摆={yaw:.2f} mrad · 相位={ph:.1f}° · 镜台={stage:.5f} mm · PZT={pzt:.2f} nm",
            "采用双镜双光阑法则（近光阑调前一镜、远光阑调后一镜）迭代 2–3 轮锁紧光轴至 < 0.1 mrad",
        )
    if t == ComponentType.LENS:
        f = float(p.get("focal_length_mm", 100.0))
        off = float(p.get("axial_offset_mm", 0.0))
        return (
            f"Ø25.4 mm 消色差双胶合透镜 (f={f:.0f} mm, 810 nm AR 镀膜) + XYZ 透镜平移架",
            f"焦距 f={f:.0f} mm · 轴向微调={off:.1f} mm · 横向偏心={float(p.get('decenter_um', 0.0)):.0f} μm",
            "先撤除透镜定准光轴，放入透镜后微调 XY 使远场光斑回到原光阑中心，再调 Z 轴将发散角压至 < 0.5 mrad",
        )
    if t == ComponentType.FC:
        return (
            "非球面光纤准直耦合器 (f=11 mm, NA=0.12) + 5 轴 XYZ/俯仰精调架",
            f"X={float(p.get('align_x_um', 0.0)):.1f} μm · Y={float(p.get('align_y_um', 0.0)):.1f} μm · 倾角={float(p.get('align_tilt_mrad', 0.0)):.2f} mrad",
            "先从光纤端反打 810 nm/635 nm 指示激光，用两块引导反射镜与信号光近/远场双点重合，再精调耦合器微米丝杆最大化计数",
        )
    if t == ComponentType.SMF:
        return (
            "780HP 单模保偏/单模跳线 (MFD≈5.0 μm @ 810 nm) + 三环手动偏振控制器 (Fiber PC)",
            f"PC 旋转补偿={float(p.get('pc_comp_deg', 0.0)):.1f}° · 相位补偿={float(p.get('pc_phase_deg', 0.0)):.1f}°",
            "固定光纤走线避免温度/应力扰动，输入 |H⟩ 与 |D⟩ 态轮流微调三环桨叶直至输出端 PBS 消光比 > 100:1",
        )
    if COMPONENT_CATALOG[t].tier == "multi_dof":
        from liangguang.physics.manufacturability import _MOUNT_FOOTPRINT_MM
        return (_MOUNT_FOOTPRINT_MM[t][2], ", ".join(f"{k}={v}" for k,v in p.items()),
                f"按安装图固定 M6 底座，在 z={comp.z} 轨道上用参考光校准入射与出射光轴。")
    # APD
    qe = float(p.get("quantum_efficiency", 0.65))
    dk = float(p.get("dark_count_hz", 150.0))
    return (
        f"硅雪崩单光子计数器 SPCM-AQRH (η≈{qe*100:.0f}%, 死时间 {float(p.get('dead_time_ns', 50.0)):.0f} ns)",
        f"暗计数={dk:.0f} cps · 归属光臂={p.get('arm', 'auto')}",
        "遮挡光源先测暗计数本底；多通道测量前须用参考光源标定各 APD 相对探测效率（用于归一化修正）",
    )


def _apd_distribution(sim_result) -> np.ndarray:
    probs = np.array([a.exact_prob for a in sim_result.apds], dtype=np.float64)
    tot = float(np.sum(probs))
    return probs / tot if tot > 1e-12 else probs


def generate_alignment_guide(
    bench: BenchState,
    engine: QuantumOpticsEngine | None = None,
) -> dict[str, Any]:
    """Generate a comprehensive optical-table engineering blueprint & perturbation tolerance audit."""
    eng = engine or QuantumOpticsEngine()
    base_sim = eng.simulate(bench, seed=42, deterministic_counts=True)
    base_dist = _apd_distribution(base_sim)
    base_tot = max(base_sim.total_detected_prob, 1e-9)

    pitch = float(bench.grid_pitch_mm)
    z_mm = float(bench.beam_height_mm)

    # 1) Physical M6 breadboard placement BOM
    placement_bom: list[dict[str, Any]] = []
    sorted_comps = sorted(bench.components, key=lambda c: (c.x, c.y))
    for comp in sorted_comps:
        meta = COMPONENT_CATALOG[comp.type]
        hw_spec, setting, guide = _hardware_mount_spec(comp)
        placement_bom.append(
            {
                "id": comp.id,
                "label": comp.label or comp.id,
                "type": comp.type.value,
                "type_zh": meta.name_zh,
                "grid": [comp.x, comp.y],
                "pos_mm": {
                    "x_mm": round(comp.x * pitch, 1),
                    "y_mm": round(comp.y * pitch, 1),
                    "z_mm": round(z_mm, 1),
                },
                "m6_hole": f"M6({comp.x}, {comp.y}) · ({comp.x * pitch:.0f}, {comp.y * pitch:.0f}) mm",
                "recommended_hardware": hw_spec,
                "setting_summary": setting,
                "alignment_tip": guide,
            }
        )

    # 2) Optical path length & coherence budget
    if_comps = [c for c in bench.components if c.type == ComponentType.IF]
    min_fwhm_nm = min((float(c.params.get("fwhm_nm", 3.0)) for c in if_comps), default=25.0)
    # Gaussian coherence length L_c = (2 ln 2 / pi) * lambda_0^2 / dlambda
    lambda_mm = 810e-6
    dlambda_mm = min_fwhm_nm * 1e-6
    coherence_len_um = ((2.0 * math.log(2.0) / math.pi) * (lambda_mm**2) / max(dlambda_mm, 1e-9)) * 1000.0

    # Estimate beam span in mm
    if base_sim.beams:
        max_x_b = max(max(b.x1, b.x2) for b in base_sim.beams)
        min_x_b = min(min(b.x1, b.x2) for b in base_sim.beams)
        max_y_b = max(max(b.y1, b.y2) for b in base_sim.beams)
        min_y_b = min(min(b.y1, b.y2) for b in base_sim.beams)
        footprint_x_mm = round((max_x_b - min_x_b) * pitch, 1)
        footprint_y_mm = round((max_y_b - min_y_b) * pitch, 1)
    else:
        footprint_x_mm = round(bench.width * pitch, 1)
        footprint_y_mm = round(bench.height * pitch, 1)

    has_bd = any(c.type == ComponentType.BD for c in bench.components)
    has_bs = any(c.type == ComponentType.BS for c in bench.components)
    path_budget = {
        "breadboard_mm": f"{bench.width * pitch:.0f} × {bench.height * pitch:.0f} mm (M6 孔距 {pitch:.0f} mm)",
        "active_footprint_mm": f"{footprint_x_mm:.0f} × {footprint_y_mm:.0f} mm",
        "beam_height_mm": z_mm,
        "wavelength_nm": 810.0,
        "if_bandwidth_fwhm_nm": round(min_fwhm_nm, 2),
        "coherence_length_um": round(coherence_len_um, 1),
        "path_matching_advice": (
            f"当前 810 nm 光子相干长度 L_c ≈ {coherence_len_um:.0f} μm："
            + (
                "马赫-曾德尔 / BS 双臂干涉须配置手动/电动光程延迟线，将双臂光程差 ΔOPL 锁在 ±20 μm 以内。"
                if has_bs
                else "BD 偏振位移器干涉结构天然共光路，单级走离光程差可通过配对同厚度 BD 或微调倾角自动补偿。"
                if has_bd
                else "单臂偏振传输对绝对光程差不敏感，优先保证准直与波片零点精度。"
            )
        ),
    }

    # 3) Live perturbation sensitivity & alignment tolerance audit
    sensitivities: list[dict[str, Any]] = []
    # Cap component perturbations at 28 active tunable elements for fast interactive latency (< 60 ms)
    tunable_types = {
        ComponentType.PPKTP,
        ComponentType.IF,
        ComponentType.HWP,
        ComponentType.QWP,
        ComponentType.BD,
        ComponentType.MIRROR,
        ComponentType.LENS,
        ComponentType.FC,
        ComponentType.SMF,
    }
    tunable_comps = [c for c in sorted_comps if c.type in tunable_types][:28]

    for comp in tunable_comps:
        probe_param: str
        probe_delta: float
        unit: str
        label_param: str
        if comp.type in (ComponentType.HWP, ComponentType.QWP):
            probe_param, probe_delta, unit, label_param = "angle_deg", 0.5, "°", "快轴角度 θ"
        elif comp.type == ComponentType.BD:
            probe_param, probe_delta, unit, label_param = "pitch_tilt_mrad", 0.15, "mrad", "BD 俯仰倾角 (~6.3° 相移)"
        elif comp.type == ComponentType.MIRROR:
            probe_param, probe_delta, unit, label_param = "tip_tilt_mrad", 0.5, "mrad", "镜架俯仰/偏摆"
        elif comp.type == ComponentType.LENS:
            probe_param, probe_delta, unit, label_param = "axial_offset_mm", 2.0, "mm", "轴向离焦"
        elif comp.type == ComponentType.FC:
            probe_param, probe_delta, unit, label_param = "align_x_um", 1.0, "μm", "耦合器 X/Y 偏心"
        elif comp.type == ComponentType.PPKTP:
            if comp.params.get("source_kind") == "tmsv":
                # The temperature probe mixes polarization modes. Its perturbed
                # state is outside the single signal/idler TMSV model.
                continue
            probe_param, probe_delta, unit, label_param = "crystal_temp_c", 0.25, "°C", "晶体温控"
        elif comp.type == ComponentType.IF:
            probe_param, probe_delta, unit, label_param = "aoi_deg", 3.0, "°", "滤光片入射倾角"
        else:  # SMF
            probe_param, probe_delta, unit, label_param = "pc_comp_deg", 3.0, "°", "光纤 PC 双折射漂移"

        test_bench = bench.model_copy(deep=True)
        tc = test_bench.get_component(comp.id)
        if tc is None:
            continue
        cur_val = float(tc.params.get(probe_param, COMPONENT_CATALOG[comp.type].default_params.get(probe_param, 0.0)))
        tc.params[probe_param] = cur_val + probe_delta
        pert_sim = eng.simulate(test_bench, seed=42, deterministic_counts=True)
        pert_dist = _apd_distribution(pert_sim)

        tvd_delta = float(0.5 * np.sum(np.abs(pert_dist - base_dist))) if len(pert_dist) == len(base_dist) else 0.0
        power_loss_rel = abs(pert_sim.total_detected_prob - base_sim.total_detected_prob) / base_tot
        vis_delta = abs(pert_sim.global_visibility - base_sim.global_visibility)
        chsh_delta = abs(pert_sim.chsh_exact - base_sim.chsh_exact) / 2.8284 if base_sim.spdc_mode == "entangled" else 0.0
        impact = max(tvd_delta, power_loss_rel, vis_delta, chsh_delta)

        # Compute max allowable error to stay below 1.0% metric drift (0.01)
        if impact > 1e-5:
            max_tol = min(probe_delta * 10.0, max(probe_delta * 0.05, probe_delta * (0.01 / impact)))
        else:
            max_tol = probe_delta * 10.0

        if impact >= 0.04:
            severity = "CRITICAL"
        elif impact >= 0.015:
            severity = "HIGH"
        elif impact >= 0.004:
            severity = "MODERATE"
        else:
            severity = "LOW"

        sensitivities.append(
            {
                "component_id": comp.id,
                "label": comp.label or comp.id,
                "type": comp.type.value,
                "pos_mm": f"({comp.x * pitch:.0f}, {comp.y * pitch:.0f}) mm",
                "parameter": label_param,
                "probe_step": f"+{probe_delta:g} {unit}",
                "tvd_shift": round(tvd_delta, 5),
                "power_loss_pct": round(power_loss_rel * 100.0, 2),
                "visibility_shift": round(vis_delta, 5),
                "impact_score": round(impact, 5),
                "recommended_max_tolerance": f"±{max_tol:.2g} {unit}",
                "severity": severity,
            }
        )

    sensitivities.sort(key=lambda r: r["impact_score"], reverse=True)

    # 4) Step-by-step experimentalist alignment SOP
    sop = [
        f"1. 光轴基准建立：用双光阑沿 M6 孔列定准 810 nm 引导激光，保持全程高度 Z = {z_mm:.0f} mm ± 0.3 mm，水平平行度 < 0.2 mrad。",
        "2. 光源与杂散光抑制：放入 PPKTP 晶体与控温炉，紧接安装 DM（反射 405 nm 泵浦入 Beam Dump）与 810 nm 窄带 IF，确认泵浦漏光 < 500 cps。",
        "3. 透镜准直与模式匹配：逐个装入聚焦/准直透镜，观察远场光斑不偏移且发散角最小，确保与下游光纤 NA 匹配。",
        "4. 偏振器件零点标定：所有 HWP / QWP 装入旋转架前先在参考 PBS 间消光标定 0° 零点，再旋至目标刻度角（关键波片公差见下方敏感度表）。",
        "5. 干涉网络与相位锁定："
        + (
            "BD 级联网络逐级放入并校验走离共面；用末级相消输出口作为反馈，微调 BD 俯仰倾角锁相使消光比最大。"
            if has_bd
            else "等光程 MZI / BS 合束前先调近/远场共线重合，再扫延迟线找到白光/窄带干涉包络零光程点，最后用 PZT 锁相。"
            if has_bs
            else "在 PBS 分析站前分别输入 |H⟩/|D⟩ 验证双基矢投影消光比 > 100:1。"
        ),
        "6. 光纤耦合与 APD 标定：从光纤耦合器反向打入引导光与信号光重合后精调 XYZ 微分头至计数峰值；记录各 APD 暗计数并标定多通道相对探测效率。",
    ]

    return {
        "summary": {
            "total_components": len(bench.components),
            "spdc_mode": base_sim.spdc_mode,
            "detected_prob": round(base_sim.total_detected_prob, 4),
            "global_visibility": round(base_sim.global_visibility, 4),
            "snr_db": round(base_sim.snr_db, 2),
            "critical_count": sum(1 for s in sensitivities if s["severity"] in ("CRITICAL", "HIGH")),
        },
        "path_budget": path_budget,
        "placement_bom": placement_bom,
        "sensitivities": sensitivities,
        "alignment_sop": sop,
        "hardware_profiles": [
            {
                "id": p.id,
                "name_zh": p.name_zh,
                "source_reference": p.source_reference,
                "waveplate_angle_sigma_deg": p.waveplate_angle_sigma_deg,
                "waveplate_retardance_sigma_deg": p.waveplate_retardance_sigma_deg,
                "bd_mode_visibility": p.bd_mode_visibility,
            }
            for p in LAB_HARDWARE_PROFILES.values()
        ],
    }


def format_alignment_guide_markdown(guide: dict[str, Any], title: str = "量光孪生 · 光学平台装调参考指导书") -> str:
    pb = guide["path_budget"]
    lines = [
        f"# {title}",
        "",
        "## 1. 光学平台物理尺寸与相干光程预算",
        f"- **面包板规格**：{pb['breadboard_mm']}",
        f"- **光路占用区域**：{pb['active_footprint_mm']}（光轴高度 `Z = {pb['beam_height_mm']} mm`）",
        f"- **滤波带宽 / 光子相干长度**：`FWHM = {pb['if_bandwidth_fwhm_nm']} nm` → `L_c ≈ {pb['coherence_length_um']} μm`",
        f"- **光程匹配提示**：{pb['path_matching_advice']}",
        "",
        "## 2. 器件物理摆放清单 (M6 孔位 / 型号 / 准直与角度)",
        "",
        "| 器件 ID | 类型 | M6 物理坐标 (X, Y, Z) | 推荐光学装夹与规格 | 目标设定参数 | 现场准直要点 |",
        "|---|---|---|---|---|---|",
    ]
    for item in guide["placement_bom"]:
        pos = item["pos_mm"]
        lines.append(
            f"| `{item['id']}` | {item['type_zh']} | `({pos['x_mm']}, {pos['y_mm']}, {pos['z_mm']}) mm` "
            f"| {item['recommended_hardware']} | {item['setting_summary']} | {item['alignment_tip']} |"
        )

    lines.extend(
        [
            "",
            "## 3. 装调灵敏度与误差容限排行（按实测扰动影响从高到低）",
            "",
            "| 敏感级别 | 器件 | 物理坐标 | 扰动参数 | 单位扰动步长 | 分布偏移 TVD | 功率损耗 | 建议最大安装公差 |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )
    for s in guide["sensitivities"]:
        lines.append(
            f"| **{s['severity']}** | `{s['component_id']}` ({s['label']}) | `{s['pos_mm']}` "
            f"| {s['parameter']} | `{s['probe_step']}` | `{s['tvd_shift']}` | `{s['power_loss_pct']}%` | **`{s['recommended_max_tolerance']}`** |"
        )

    lines.extend(["", "## 4. 实验室标准装调流程 (SOP)", ""])
    for step in guide["alignment_sop"]:
        lines.append(f"- {step}")
    return "\n".join(lines)
