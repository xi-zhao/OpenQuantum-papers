"""Fine-physics optical phase helpers, 23-device commercial hardware catalog, and wiring manifest.

Provides:
  1. Exact Laguerre–Gaussian ABCD Gouy phase step helper verified vs. LightPipes.Forvard.
  2. Exact Fresnel reflection & Dove-prism TIR polarization Jones matrices (BK7 / Fused Silica / Silver).
  3. Representative commercial hardware specifications for all 23 LiangGuang Twin ComponentTypes.
  4. Automated Fiber / RF / TTL / Feed-Forward Wiring & Interface Manifest generator for Run Sheets.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from liangguang.core.types import BenchState, ComponentType

# Refractive indices at 810 nm (Schott Sellmeier)
_GLASS_N_810NM: dict[str, float] = {
    "BK7": 1.5106,
    "N-BK7": 1.5106,
    "fused_silica": 1.4531,
    "FS": 1.4531,
    "SF11": 1.7642,
}

# Representative mirror reflection p-vs-s phase retardance (deg) at 45° AOI @ 810 nm
_MIRROR_COATING_PHASE_DEG: dict[str, float] = {
    "ideal": 0.0,
    "dielectric_45": 0.0,
    "protected_silver": 15.0,
    "protected_gold": 21.5,
    "protected_aluminum": 18.2,
}


def gouy_abcd_step(
    q_mm: complex,
    distance_mm: float = 0.0,
    focal_length_mm: float | None = None,
) -> tuple[complex, float]:
    """Advance Gaussian complex beam parameter q (mm) through optional thin lens + free space.

    Returns (q_next_mm, delta_gouy_rad) where delta_gouy_rad >= 0 for forward propagation.
    For an LG_p^l mode, the exact modal Gouy phase factor matching LightPipes.Forvard is:
      exp(-1j * (2*p + abs(ell) + 1) * delta_gouy_rad).
    """
    q = complex(q_mm)
    if focal_length_mm is not None and abs(float(focal_length_mm)) > 1e-9:
        f = float(focal_length_mm)
        q = q / (1.0 - q / f)
    d = float(distance_mm)
    if abs(d) < 1e-15:
        return q, 0.0
    factor = 1.0 + d / q
    # Free-space Gouy advance: Δψ_G = -arg(1 + d / q) > 0 for Im(q) > 0, d > 0
    delta_psi = -math.atan2(factor.imag, factor.real)
    return q + d, float(delta_psi)


def spatial_gaussian_overlap_matrix(qs: list[complex], ell: int = 0) -> np.ndarray:
    """Exact complex Hermitian Gram matrix G[i, j] = <u_j | u_i> for coaxial LG_0^ell beams.

    Excludes Gouy phase because gouy_abcd_step accumulates exp(-i*(2p+|ell|+1)*delta_psi)
    along each propagation step.
    """
    n = len(qs)
    gram = np.eye(n, dtype=np.complex128)
    order = abs(int(ell)) + 1
    for i in range(n):
        qi = complex(qs[i])
        for j in range(i + 1, n):
            qj = complex(qs[j])
            g = (
                2.0
                * math.sqrt(max(qi.imag, 1e-18) * max(qj.imag, 1e-18))
                / (-1.0j * (qj - qi.conjugate()))
                * (qi.conjugate() / max(abs(qi), 1e-18))
                * (qj / max(abs(qj), 1e-18))
            )
            val = g**order
            gram[i, j] = val
            gram[j, i] = val.conjugate()
    return gram


def dove_internal_tir_angle_deg(glass_material: str = "BK7", base_angle_deg: float = 45.0) -> float:
    """Internal base incidence angle beta = i + asin(sin(i) / n) for an axial beam entering a Dove prism."""
    n = _GLASS_N_810NM.get(glass_material)
    if n is None:
        raise ValueError(
            f"Unknown Dove glass_material '{glass_material}'. Supported: ideal, {', '.join(_GLASS_N_810NM)}"
        )
    inc = math.radians(float(base_angle_deg))
    refr = math.asin(math.sin(inc) / n)
    return float(math.degrees(inc + refr))


def dove_tir_phase_deg(
    glass_material: str = "BK7",
    aoi_deg: float | None = None,
    *,
    base_angle_deg: float = 45.0,
) -> float:
    """Exact Born & Wolf Fresnel TIR phase retardance delta = arg(r_s / r_p) (deg) at a Dove prism base.

    When aoi_deg is omitted, computes the Snell-refracted internal base angle
    beta = base_angle_deg + asin(sin(base_angle_deg) / n). For a 45 deg N-BK7
    Dove prism (n = 1.5106 @ 810 nm), beta = 72.9108 deg and delta_TIR = 25.0081 deg.
    """
    if glass_material == "ideal":
        return 0.0
    n = _GLASS_N_810NM.get(glass_material)
    if n is None:
        raise ValueError(
            f"Unknown Dove glass_material '{glass_material}'. Supported: ideal, {', '.join(_GLASS_N_810NM)}"
        )
    internal_deg = (
        float(aoi_deg)
        if aoi_deg is not None
        else dove_internal_tir_angle_deg(glass_material, base_angle_deg=base_angle_deg)
    )
    th = math.radians(internal_deg)
    sin2 = math.sin(th) ** 2
    inv_n2 = 1.0 / (n * n)
    if sin2 <= inv_n2:
        return 0.0
    tan_half = math.cos(th) * math.sqrt(sin2 - inv_n2) / sin2
    return float(2.0 * math.degrees(math.atan(tan_half)))


def dove_fresnel_jones(
    angle_deg: float,
    glass_material: str = "BK7",
    *,
    fresnel_tir_deg: float | None = None,
    ar_coated: bool = True,
    base_angle_deg: float = 45.0,
) -> np.ndarray:
    """Local polarization Jones matrix of a rotated Dove prism (AR-coated unitary TIR or bare glass)."""
    if glass_material == "ideal" and fresnel_tir_deg is None:
        return np.eye(2, dtype=np.complex128)
    delta_deg = (
        float(fresnel_tir_deg)
        if fresnel_tir_deg is not None
        else dove_tir_phase_deg(glass_material, base_angle_deg=base_angle_deg)
    )
    tp = 1.0
    ts = 1.0
    if not ar_coated and glass_material != "ideal":
        n = _GLASS_N_810NM.get(glass_material)
        if n is None:
            raise ValueError(
                f"Unknown Dove glass_material '{glass_material}'. Supported: ideal, {', '.join(_GLASS_N_810NM)}"
            )
        inc = math.radians(float(base_angle_deg))
        refr = math.asin(math.sin(inc) / n)
        ci, cr = math.cos(inc), math.cos(refr)
        ts = (2.0 * ci / (ci + n * cr)) * (2.0 * n * cr / (n * cr + ci))
        tp = (2.0 * ci / (n * ci + cr)) * (2.0 * n * cr / (cr + n * ci))
    if abs(delta_deg) < 1e-12 and abs(tp - 1.0) < 1e-12 and abs(ts - 1.0) < 1e-12:
        return np.eye(2, dtype=np.complex128)
    a = math.radians(float(angle_deg))
    c, s = math.cos(a), math.sin(a)
    rot = np.array([[c, s], [-s, c]], dtype=np.complex128)
    rot_inv = np.array([[c, -s], [s, c]], dtype=np.complex128)
    ret = np.diag([complex(tp), ts * np.exp(1.0j * math.radians(delta_deg))])
    return rot_inv @ ret @ rot


def mirror_fresnel_jones(
    coating: str = "ideal",
    fresnel_phase_deg: float | None = None,
) -> np.ndarray:
    """Reflection p-vs-s polarization phase shift diag(1, exp(i * delta)) on a mirror."""
    if fresnel_phase_deg is not None:
        delta_deg = float(fresnel_phase_deg)
    else:
        if coating not in _MIRROR_COATING_PHASE_DEG:
            raise ValueError(
                f"Unknown mirror coating '{coating}'. Supported: {', '.join(_MIRROR_COATING_PHASE_DEG)}"
            )
        delta_deg = _MIRROR_COATING_PHASE_DEG[coating]
    if abs(delta_deg) < 1e-12:
        return np.eye(2, dtype=np.complex128)
    return np.diag([1.0 + 0.0j, np.exp(1.0j * math.radians(delta_deg))])


# Representative commercial hardware catalog covering all 23 ComponentTypes
HARDWARE_CATALOG: dict[ComponentType, dict[str, str]] = {
    ComponentType.PPKTP: {
        "vendor_ref": "Raicol / AdvR",
        "part_number": "PPKTP-TypeII-15mm-810nm + TC200 Oven",
        "mount_part": "PV10 / Custom 5-Axis Oven Stage",
        "post_assembly": "TR75/M + PH75/M + BA2/M (M6)",
        "interface_kind": "free_space_m6",
        "typical_spec": "15 mm Type-II QPM, 405→810 nm, ±0.01 °C TEC",
        "note": "含 405 nm 泵浦准直与温控炉接口",
    },
    ComponentType.DM: {
        "vendor_ref": "Semrock / Thorlabs",
        "part_number": "DMLP567 / FF552-Di02 (405R/810T)",
        "mount_part": "KM100 (Ø25.4 mm Kinematic)",
        "post_assembly": "TR75/M + PH75/M + BA1S/M",
        "interface_kind": "free_space_m6",
        "typical_spec": "R>99.5% @ 405 nm, T>98% @ 810 nm, 45° AOI",
        "note": "分离 405 nm 残余泵浦至光束吸收体",
    },
    ComponentType.IF: {
        "vendor_ref": "Semrock / Chroma",
        "part_number": "LL01-810-12.5 / FBH810-3 (3 nm FWHM)",
        "mount_part": "LMR1/M (Ø25.4 mm Fixed)",
        "post_assembly": "TR75/M + PH75/M + BA1S/M",
        "interface_kind": "free_space_m6",
        "typical_spec": "810 nm, 3 nm FWHM, OD6 阻带抑制",
        "note": "定义相干长度 L_c ≈ 96 μm",
    },
    ComponentType.LENS: {
        "vendor_ref": "Thorlabs",
        "part_number": "AC254-100-B (Ø25.4 mm Achromatic, AR-B)",
        "mount_part": "LMR1/M + SM1Z Translation",
        "post_assembly": "TR75/M + PH75/M + BA1S/M",
        "interface_kind": "free_space_m6",
        "typical_spec": "f = 100 mm, AR 650–1050 nm, R<0.5%",
        "note": "模式匹配与 Gouy 焦点中继",
    },
    ComponentType.HWP: {
        "vendor_ref": "Thorlabs / Union Optic",
        "part_number": "WPH10M-808 (Zero-Order Ø25.4 mm)",
        "mount_part": "RSP1X15/M (Graduated Rotation Mount)",
        "post_assembly": "TR75/M + PH75/M + BA1S/M",
        "interface_kind": "free_space_m6",
        "typical_spec": "λ/2 @ 808–810 nm, 分度 0.1° (窄条版 2.0 mm 定制)",
        "note": "固定/可调角色按 Run Sheet 锁定",
    },
    ComponentType.QWP: {
        "vendor_ref": "Thorlabs / Union Optic",
        "part_number": "WPQ10M-808 (Zero-Order Ø25.4 mm)",
        "mount_part": "RSP1X15/M (Graduated Rotation Mount)",
        "post_assembly": "TR75/M + PH75/M + BA1S/M",
        "interface_kind": "free_space_m6",
        "typical_spec": "λ/4 @ 808–810 nm, 偏振层析与圆偏振转换",
        "note": "与 HWP 组合实现任意 SU(2) 门",
    },
    ComponentType.BD: {
        "vendor_ref": "Thorlabs / Union Optic",
        "part_number": "BD40 / Calcite 37.7 mm (4.0 mm Walk-Off)",
        "mount_part": "KM100B + PRM1/M Pitch/Roll Prism Stage",
        "post_assembly": "TR75/M + PH75/M + BA2/M",
        "interface_kind": "free_space_m6",
        "typical_spec": "方解石 o/e 分束距 4.00 mm @ 810 nm, 消光比 >10^4:1",
        "note": "V-BD 需 90° 滚转装夹实现 Z = 100/104/108 mm 跨层分束",
    },
    ComponentType.PBS: {
        "vendor_ref": "Thorlabs / Edmund",
        "part_number": "PBS252 (25.4 mm Cube, 620–1000 nm)",
        "mount_part": "KM100B + PM3/M Clamping Arm",
        "post_assembly": "TR75/M + PH75/M + BA1S/M",
        "interface_kind": "free_space_m6",
        "typical_spec": "T_p > 95%, T_s < 0.1%, ER > 1000:1",
        "note": "H 透射 / V 反射偏振分析",
    },
    ComponentType.BS: {
        "vendor_ref": "Thorlabs",
        "part_number": "BS014 (50:50 Non-Polarizing Cube, 700–1100 nm)",
        "mount_part": "KM100B + PM3/M",
        "post_assembly": "TR75/M + PH75/M + BA1S/M",
        "interface_kind": "free_space_m6",
        "typical_spec": "50:50 或 95:5 弱分束 (猫态预报)",
        "note": "干涉合束或非高斯弱取样",
    },
    ComponentType.MIRROR: {
        "vendor_ref": "Thorlabs",
        "part_number": "BB1-E03 (Broadband Dielectric 750–1100 nm) / PF10-03-P01 (Silver)",
        "mount_part": "KM100 (+ PT1/M Micrometer Delay Stage)",
        "post_assembly": "TR75/M + PH75/M + BA1S/M",
        "interface_kind": "free_space_m6",
        "typical_spec": "R > 99.5%, λ/10 平整度, 可选压电纳米平移台",
        "note": "银镜 45° 入射引入约 15° p/s Fresnel 相移",
    },
    ComponentType.FC: {
        "vendor_ref": "Thorlabs",
        "part_number": "PAF2P-A10B (FiberPort Collimator, FC/APC)",
        "mount_part": "5-Axis Integrated FiberPort Stage",
        "post_assembly": "TR75/M + PH75/M + BA1S/M",
        "interface_kind": "fiber_fc_apc",
        "typical_spec": "f = 11 mm, NA = 0.25, AR 650–1050 nm",
        "note": "自由空间→SMF 高斯模耦合器",
    },
    ComponentType.SMF: {
        "vendor_ref": "Thorlabs",
        "part_number": "P3-780A-FC-2 (780HP / SMF-28 FC/APC Patch)",
        "mount_part": "Fiber Routing Tray / Strain Relief",
        "post_assembly": "FC/APC Optical Patch Cord",
        "interface_kind": "fiber_fc_apc",
        "typical_spec": "MFD 5.0 μm @ 810 nm, 空间滤波仅通过 LG(p=0,ℓ=0)",
        "note": "连接耦合器与单光子探测器",
    },
    ComponentType.APD: {
        "vendor_ref": "Excelitas / ID Quantique / Swabian",
        "part_number": "SPCM-AQRH-14-FC (or TES/SNSPD PNRD) + Time Tagger Ultra",
        "mount_part": "Benchtop Detector Chassis (FC/APC In, BNC TTL Out)",
        "post_assembly": "FC/APC Fiber + 50 Ω BNC Coax",
        "interface_kind": "electronic_bnc_ttl",
        "typical_spec": "QE ~65% @ 810 nm, 死时间 ~32 ns, 抖动 ~350 ps (SNSPD <30 ps)",
        "note": "输出 TTL 脉冲接入多通道符合计数/时间标记器",
    },
    ComponentType.QPLATE: {
        "vendor_ref": "BeamCo / Altechna",
        "part_number": "Liquid-Crystal q-Plate (q=0.5, 810 nm) + 2 kHz AC Driver",
        "mount_part": "RSP1X15/M + BNC AC Bias Lead",
        "post_assembly": "TR75/M + PH75/M + BA1S/M",
        "interface_kind": "free_space_m6",
        "typical_spec": "电调延迟 δ ∈ [0, 2π], 自旋-轨道角动量耦合",
        "note": "需方波交流偏压标定 δ = π 半波调谐点",
    },
    ComponentType.SLM: {
        "vendor_ref": "Holoeye / Meadowlark",
        "part_number": "PLUTO-2.1-NIR-118 (1920×1080 LCoS Reflective SLM)",
        "mount_part": "KM200PM + HDMI/DVI Phase-LUT Controller",
        "post_assembly": "Heavy-Duty Ø25 mm Pedestal Post",
        "interface_kind": "free_space_m6",
        "typical_spec": "反射式相息图 2π 调制 @ 810 nm, 需记录入射/衍射角与级次光阑",
        "note": "计算相位全息图加载螺旋相位或 OAM 叠加投影",
    },
    ComponentType.DOVE: {
        "vendor_ref": "Thorlabs",
        "part_number": "PS992M-B (N-BK7 Uncoated/AR Dove Prism, 15 mm)",
        "mount_part": "PRM1Z8 Motorized Rotation Stage",
        "post_assembly": "TR75/M + PH75/M + BA2/M",
        "interface_kind": "free_space_m6",
        "typical_spec": "N-BK7 n=1.5106 @ 810 nm, 45° 端面折射后底面内 TIR 角 72.91°, s−p 相对相移 25.01°",
        "note": "旋转角 α 产生 exp(i 2ℓα) 相位并反转 ℓ→−ℓ",
    },
    ComponentType.OAM_SORTER: {
        "vendor_ref": "Custom / Refractive Log-Polar Sorter",
        "part_number": "Unwrapper + Phase Corrector Refractive Pair (f=150 mm)",
        "mount_part": "Dual 5-Axis Kinematic Mounts on Cage Rail",
        "post_assembly": "30 mm Cage System + Ø25 mm Pedestals",
        "interface_kind": "free_space_m6",
        "typical_spec": "折射式对数-极坐标 OAM 模式分选, 串扰 < 5%",
        "note": "对光束中心与共焦间距要求严苛",
    },
    ComponentType.DELAY_LINE: {
        "vendor_ref": "Thorlabs / OZ Optics",
        "part_number": "ODL300/M Free-Space Delay / PM780-HP Fiber Delay Coil",
        "mount_part": "Motorized Rail / Spool Enclosure (设计预留占位)",
        "post_assembly": "FC/APC PM Patch + Sync Reference",
        "interface_kind": "fiber_fc_apc",
        "typical_spec": "时间箱延迟 (1–5 ns) 或前馈光纤缓冲 (50–150 ns, ~0.2–3 dB/km)",
        "note": "光纤/自由空间混合接口，需按实台时钟标定群延迟",
    },
    ComponentType.EOM: {
        "vendor_ref": "Exail (iXblue) / Conoptics",
        "part_number": "NIR-MPX800-LN-20 (RF EOM) / 360-80 Pockels Cell + HV Driver",
        "mount_part": "Fiber-Coupled RF Module / Free-Space HV Mount (设计预留占位)",
        "post_assembly": "FC/APC PM + 50 Ω SMA RF / Fast HV Trigger",
        "interface_kind": "rf_sma",
        "typical_spec": "25 GHz RF 频箱调制或 <50 ns 主动前馈普克尔盒开关",
        "note": "必须与时间标记器/脉冲整形器共享 10 MHz 参考时钟",
    },
    ComponentType.PULSE_SHAPER: {
        "vendor_ref": "Coherent (Finisar)",
        "part_number": "WaveShaper 1000A / Programmable Spectral Phase Shaper",
        "mount_part": "Benchtop Instrument (FC/APC In/Out, 设计预留占位)",
        "post_assembly": "FC/APC PM Fiber + Ethernet Control",
        "interface_kind": "fiber_fc_apc",
        "typical_spec": "10 GHz 频谱分辨率, 独立逐箱相位/衰减编程 (典型插损 4.5 dB)",
        "note": "与 EOM 级联构成量子频率处理器 (QFP)",
    },
    ComponentType.WDM: {
        "vendor_ref": "Thorlabs / LightComm",
        "part_number": "DWDM-25GHz Fiber Demux Module",
        "mount_part": "Fiber Cassette (FC/APC, 设计预留占位)",
        "post_assembly": "FC/APC Patch Array",
        "interface_kind": "fiber_fc_apc",
        "typical_spec": "25 GHz 通道间隔, 隔离度 > 25 dB",
        "note": "分离频率箱路由至对应单光子探测器",
    },
    ComponentType.SQUEEZER: {
        "vendor_ref": "Custom / Menlo-style Bow-Tie OPO",
        "part_number": "PPKTP Bow-Tie OPO Cavity + PDH Lock Servo",
        "mount_part": "Monolithic Invar Cavity Base (设计预留占位)",
        "post_assembly": "4-Point Clamped Baseplate + Piezo/PDH BNC",
        "interface_kind": "cavity_lock",
        "typical_spec": "3–10 dB 单模/双模压缩态源, PDH 腔长伺服锁定",
        "note": "需与本振光共享泵浦相位参考",
    },
    ComponentType.HOMODYNE: {
        "vendor_ref": "Thorlabs / Custom Low-Noise BHD",
        "part_number": "PDB450A / Custom InGaAs/Si High-QE Balanced Photodiode + LO Piezo",
        "mount_part": "Shielded Detector Post + 50:50 BS + SMA RF Out (设计预留占位)",
        "post_assembly": "TR75/M + Piezo Driver + BNC/SMA Oscilloscope",
        "interface_kind": "electronic_bnc_ttl",
        "typical_spec": "量子效率 > 95%, 共模抑制 > 50 dB, 电子噪声 < -15 dB SNU",
        "note": "遮挡信号光先标定 1 SNU 散粒噪声基准",
    },
}


def hardware_spec_for(comp_type: ComponentType) -> dict[str, str]:
    """Return representative commercial part & mounting specification for any ComponentType."""
    return dict(HARDWARE_CATALOG[comp_type])


def build_wiring_manifest(bench: BenchState, layout: Any = None) -> dict[str, Any]:
    """Extract separated Free-Space M6, Optical Fiber, RF/Clock, and Feed-Forward wiring specs."""
    free_space: list[dict[str, Any]] = []
    fiber_links: list[dict[str, Any]] = []
    rf_clock_links: list[dict[str, Any]] = []
    ff_links: list[dict[str, Any]] = []

    height_by_node: dict[str, list[float]] = {}
    if layout is not None:
        for opt in getattr(layout, "physical_optics", []):
            zs = sorted({float(ax[2]) for ax in getattr(opt, "beam_axes_mm", [])})
            for nid in getattr(opt, "logical_node_ids", []):
                height_by_node[nid] = zs

    source_wavelengths = [
        float(c.params["wavelength_nm"])
        for c in bench.components
        if c.type in (ComponentType.PPKTP, ComponentType.SQUEEZER) and "wavelength_nm" in c.params
    ]
    wavelength_nm = source_wavelengths[0] if source_wavelengths else 810.0
    is_telecom = wavelength_nm >= 1260.0

    for comp in bench.components:
        spec = HARDWARE_CATALOG[comp.type]
        zs = height_by_node.get(comp.id, [100.0 + 4.0 * comp.z])
        station = {
            "component_id": comp.id,
            "type": comp.type.value,
            "vendor_ref": spec["vendor_ref"],
            "part_number": spec["part_number"],
            "mount_part": spec["mount_part"],
            "interface_kind": spec["interface_kind"],
            "beam_z_mm": zs,
            "typical_spec": spec["typical_spec"],
        }
        free_space.append(station)

        if comp.type in (
            ComponentType.FC,
            ComponentType.SMF,
            ComponentType.PULSE_SHAPER,
            ComponentType.WDM,
            ComponentType.DELAY_LINE,
        ):
            is_pm = comp.type in (ComponentType.DELAY_LINE, ComponentType.PULSE_SHAPER, ComponentType.WDM)
            if is_telecom:
                cable_spec = (
                    "FC/APC PM1550-XP (1440–1625 nm 保偏)"
                    if is_pm
                    else "FC/APC SMF-28e+ (1260–1625 nm 单模)"
                )
                band_lo, band_hi = (1440.0, 1625.0) if is_pm else (1260.0, 1625.0)
            else:
                cable_spec = (
                    "FC/APC PM780-HP (770–1100 nm 保偏)"
                    if is_pm
                    else "FC/APC 780HP (780–970 nm 单模)"
                )
                band_lo, band_hi = (770.0, 1100.0) if is_pm else (780.0, 970.0)
            fiber_links.append(
                {
                    "endpoint": comp.id,
                    "type": comp.type.value,
                    "cable_spec": cable_spec,
                    "optical_wavelength_nm": wavelength_nm,
                    "fiber_band_nm": [band_lo, band_hi],
                    "band_compatible": bool(band_lo <= wavelength_nm <= band_hi),
                    "role": (
                        f"光纤延迟缓冲 ({comp.params.get('delay_ns', comp.params.get('delay_ps', 1000) / 1000)} ns)"
                        if comp.type == ComponentType.DELAY_LINE
                        else spec["note"]
                    ),
                }
            )

        # RF / Clock / TTL coax links
        if comp.type == ComponentType.APD:
            rf_clock_links.append(
                {
                    "endpoint": comp.id,
                    "cable_type": "50 Ω BNC TTL 同轴线",
                    "destination": "Swabian Time Tagger Ultra (符合/时间标记)",
                    "signal_spec": f"模式={comp.params.get('detector_mode', 'threshold')}, QE={comp.params.get('quantum_efficiency', 0.65)}",
                }
            )
        elif comp.type == ComponentType.EOM:
            mode = str(comp.params.get("mode", "time_pol"))
            rf_clock_links.append(
                {
                    "endpoint": comp.id,
                    "cable_type": "50 Ω SMA 微波线 (25 GHz)" if mode == "rf_freq" else "50 Ω BNC 高压快开关触发线",
                    "destination": "主控 RF 综合器 + 10 MHz 同步时钟" if mode == "rf_freq" else "FPGA 快脉冲驱动器",
                    "signal_spec": (
                        f"RF 调制深度={comp.params.get('rf_mod_depth_rad', 0.8288)} rad, 相位={comp.params.get('rf_phase_deg', 0)}°"
                        if mode == "rf_freq"
                        else f"电学延迟={comp.params.get('electronic_latency_ns', 50.0)} ns"
                    ),
                }
            )
        elif comp.type == ComponentType.HOMODYNE:
            rf_clock_links.append(
                {
                    "endpoint": comp.id,
                    "cable_type": "50 Ω BNC 低噪差分信号线 + Piezo HV 线",
                    "destination": "高速示波器 / DAQ + LO 相位压电伺服",
                    "signal_spec": f"LO 相位={comp.params.get('lo_phase_deg', 0)}°, 电子噪声={comp.params.get('electronic_noise_db', -15)} dB",
                }
            )
        elif comp.type == ComponentType.SQUEEZER:
            rf_clock_links.append(
                {
                    "endpoint": comp.id,
                    "cable_type": "BNC PDH 误差信号线 + TEC 温控线",
                    "destination": "OPO 腔长 PID 锁定伺服箱",
                    "signal_spec": f"压缩模式={comp.params.get('squeeze_mode', 'two_mode')}, {comp.params.get('squeezing_db', 6)} dB",
                }
            )
        elif comp.type in (ComponentType.QPLATE, ComponentType.SLM):
            rf_clock_links.append(
                {
                    "endpoint": comp.id,
                    "cable_type": "BNC 2 kHz 方波偏压线" if comp.type == ComponentType.QPLATE else "HDMI/DVI 相息图控制线",
                    "destination": "液晶 q-plate 驱动器" if comp.type == ComponentType.QPLATE else "SLM 主控主机",
                    "signal_spec": spec["typical_spec"],
                }
            )

    if bench.graph_metadata.get("feedforward"):
        from liangguang.physics.feedforward import resolve_feedforward_bench_config

        cfg = resolve_feedforward_bench_config(bench)
        if cfg is not None:
            rule = cfg["rule"]
            buf = float(rule.fiber_buffer_delay_ns)
            lat = float(rule.electronic_latency_ns)
            target_arr = float(cfg["target_arrival_ns"])
            trig_arr = float(cfg["trigger_arrival_ns"])
            margin = target_arr - (trig_arr + lat)
            status = (
                "ready"
                if (
                    not cfg["missing_triggers"]
                    and not cfg["missing_targets"]
                    and cfg["has_active_buffer"]
                    and cfg["target_arm_reachable"]
                    and margin >= -1e-12
                )
                else "incomplete"
            )
            ff_links.append(
                {
                    "rule_id": rule.rule_id,
                    "protocol": rule.protocol,
                    "from_detectors": list(cfg["present_triggers"]),
                    "missing_detectors": list(cfg["missing_triggers"]),
                    "to_modulators": list(cfg["present_targets"]),
                    "missing_modulators": list(cfg["missing_targets"]),
                    "resolved_buffer_id": cfg["resolved_buffer_id"],
                    "status": status,
                    "target_arrival_ns": round(target_arr, 6),
                    "trigger_arrival_ns": round(trig_arr, 6),
                    "timing_margin_ns": round(margin, 6),
                    "cable_type": "超低延迟 SMA/LVDS FPGA 逻辑前馈总线",
                    "timing_budget": (
                        f"目标到达 {target_arr:.3f} ns (上游缓冲 {buf:.1f} ns) vs "
                        f"触发到达 {trig_arr:.3f} ns + 电学延迟 {lat:.1f} ns (余量 {margin:+.3f} ns)"
                    ),
                }
            )

    return {
        "free_space_stations": free_space,
        "fiber_patch_cords": fiber_links,
        "rf_and_clock_cables": rf_clock_links,
        "feedforward_trigger_links": ff_links,
        "summary": {
            "total_stations": len(free_space),
            "fiber_cords": len(fiber_links),
            "rf_clock_cables": len(rf_clock_links),
            "feedforward_links": len(ff_links),
        },
    }
