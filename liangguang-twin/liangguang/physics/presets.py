"""Canonical laboratory optical bench presets built from all 13 devices."""

from __future__ import annotations

from liangguang.physics.optical_path import balance_reference
from liangguang.core.types import BenchState, ComponentSpec, ComponentType
from .multidof_presets import MULTIDOF_PRESETS


def preset_quantum_walk_3step() -> BenchState:
    """Preset 1: 3-Step Beam-Displacer Photonic Quantum Walk Network (classic Xue Peng / USTC setup)."""
    components = [
        ComponentSpec(
            id="ppktp_1",
            type=ComponentType.PPKTP,
            label="PPKTP (Type-II)",
            x=0,
            y=2,
            params={
                "spdc_mode": "heralded",
                "emit_dir": "E",
                "initial_pol": "H",
                "pump_power_mw": 12.0,
                "pair_rate_hz": 50000.0,
                "crystal_temp_c": 25.0,
                "target_temp_c": 25.0,
            },
        ),
        ComponentSpec(id="dm_1", type=ComponentType.DM, label="DM (405/810)", x=1, y=2, params={"orientation": "/"}),
        ComponentSpec(id="if_1", type=ComponentType.IF, label="IF (810nm 3nm)", x=2, y=2, params={"center_nm": 810.0, "fwhm_nm": 3.0}),
        ComponentSpec(id="lens_1", type=ComponentType.LENS, label="Collimator Lens", x=3, y=2, params={"focal_length_mm": 100.0, "axial_offset_mm": 0.0}),
        # Step 1: Coin 1 + BD 1
        ComponentSpec(id="coin_1", type=ComponentType.HWP, label="Coin 1 (HWP)", x=4, y=2, params={"angle_deg": 22.5}),
        ComponentSpec(id="bd_1", type=ComponentType.BD, label="BD 1", x=5, y=2, params={"displacement_dir": 1, "displaced_pol": "V", "phase_offset_deg": 0.0}),
        # Step 2: Coin 2a/2b + BD 2a/2b
        ComponentSpec(id="coin_2a", type=ComponentType.HWP, label="Coin 2a", x=6, y=2, params={"angle_deg": 22.5}),
        ComponentSpec(id="coin_2b", type=ComponentType.HWP, label="Coin 2b", x=6, y=3, params={"angle_deg": 22.5}),
        ComponentSpec(id="bd_2a", type=ComponentType.BD, label="BD 2a", x=7, y=2, params={"displacement_dir": 1, "displaced_pol": "V", "phase_offset_deg": 0.0}),
        ComponentSpec(id="bd_2b", type=ComponentType.BD, label="BD 2b", x=7, y=3, params={"displacement_dir": 1, "displaced_pol": "V", "phase_offset_deg": 0.0}),
        # Step 3: Coin 3a/3b/3c + BD 3a/3b/3c
        ComponentSpec(id="coin_3a", type=ComponentType.HWP, label="Coin 3a", x=8, y=2, params={"angle_deg": 22.5}),
        ComponentSpec(id="coin_3b", type=ComponentType.HWP, label="Coin 3b", x=8, y=3, params={"angle_deg": 22.5}),
        ComponentSpec(id="coin_3c", type=ComponentType.HWP, label="Coin 3c", x=8, y=4, params={"angle_deg": 22.5}),
        ComponentSpec(id="bd_3a", type=ComponentType.BD, label="BD 3a", x=9, y=2, params={"displacement_dir": 1, "displaced_pol": "V", "phase_offset_deg": 0.0}),
        ComponentSpec(id="bd_3b", type=ComponentType.BD, label="BD 3b", x=9, y=3, params={"displacement_dir": 1, "displaced_pol": "V", "phase_offset_deg": 0.0}),
        ComponentSpec(id="bd_3c", type=ComponentType.BD, label="BD 3c", x=9, y=4, params={"displacement_dir": 1, "displaced_pol": "V", "phase_offset_deg": 0.0}),
        # Fiber coupling & single-photon detection array (x = 0, 1, 2, 3)
        ComponentSpec(id="fc_0", type=ComponentType.FC, label="FC 0", x=12, y=2),
        ComponentSpec(id="fc_1", type=ComponentType.FC, label="FC 1", x=12, y=3),
        ComponentSpec(id="fc_2", type=ComponentType.FC, label="FC 2", x=12, y=4),
        ComponentSpec(id="fc_3", type=ComponentType.FC, label="FC 3", x=12, y=5),
        ComponentSpec(id="smf_0", type=ComponentType.SMF, label="SMF 0", x=13, y=2),
        ComponentSpec(id="smf_1", type=ComponentType.SMF, label="SMF 1", x=13, y=3),
        ComponentSpec(id="smf_2", type=ComponentType.SMF, label="SMF 2", x=13, y=4),
        ComponentSpec(id="smf_3", type=ComponentType.SMF, label="SMF 3", x=13, y=5),
        ComponentSpec(id="apd_0", type=ComponentType.APD, label="D0 (x=0)", x=14, y=2),
        ComponentSpec(id="apd_1", type=ComponentType.APD, label="D1 (x=1)", x=14, y=3),
        ComponentSpec(id="apd_2", type=ComponentType.APD, label="D2 (x=2)", x=14, y=4),
        ComponentSpec(id="apd_3", type=ComponentType.APD, label="D3 (x=3)", x=14, y=5),
    ]
    return BenchState(width=16, height=9, components=components, integration_time_s=1.0)


def preset_bell_chsh() -> BenchState:
    """Preset 2: PPKTP Polarization Entanglement Source & Bell (CHSH) Analyzer."""
    components = [
        ComponentSpec(
            id="ppktp_bell",
            type=ComponentType.PPKTP,
            label="PPKTP (Entangled)",
            x=2,
            y=2,
            params={
                "spdc_mode": "entangled",
                "emit_dir": "E",
                "idler_dir": "S",
                "entangled_state": "psi_minus",
                "pump_power_mw": 15.0,
                "pair_rate_hz": 80000.0,
                "crystal_temp_c": 25.0,
                "target_temp_c": 25.0,
            },
        ),
        # Signal (Alice) Arm along y = 2
        ComponentSpec(id="dm_a", type=ComponentType.DM, label="DM Alice", x=3, y=2, params={"orientation": "/"}),
        ComponentSpec(id="if_a", type=ComponentType.IF, label="IF Alice", x=4, y=2, params={"center_nm": 810.0, "fwhm_nm": 3.0}),
        ComponentSpec(id="lens_a", type=ComponentType.LENS, label="Lens Alice", x=5, y=2),
        ComponentSpec(id="smf_a", type=ComponentType.SMF, label="SMF Alice", x=6, y=2),
        ComponentSpec(id="qwp_a", type=ComponentType.QWP, label="QWP Alice", x=7, y=2, params={"angle_deg": 0.0}),
        ComponentSpec(id="hwp_a", type=ComponentType.HWP, label="Alice HWP", x=8, y=2, params={"angle_deg": 0.0}),
        ComponentSpec(id="pbs_a", type=ComponentType.PBS, label="PBS Alice", x=10, y=2, params={"orientation": "\\"}),
        ComponentSpec(id="fc_a_h", type=ComponentType.FC, label="FC A+", x=12, y=2),
        ComponentSpec(id="apd_a_h", type=ComponentType.APD, label="Alice H+", x=13, y=2, params={"arm": "signal"}),
        ComponentSpec(id="fc_a_v", type=ComponentType.FC, label="FC A-", x=10, y=4),
        ComponentSpec(id="apd_a_v", type=ComponentType.APD, label="Alice V-", x=10, y=5, params={"arm": "signal"}),
        # Idler (Bob) Arm: South to y = 6, folded East by "\" mirror
        ComponentSpec(id="dm_b", type=ComponentType.DM, label="DM Bob", x=2, y=3, params={"orientation": "/"}),
        ComponentSpec(id="if_b", type=ComponentType.IF, label="IF Bob", x=2, y=4, params={"center_nm": 810.0, "fwhm_nm": 3.0}),
        ComponentSpec(id="lens_b", type=ComponentType.LENS, label="Lens Bob", x=2, y=5),
        ComponentSpec(id="m_b", type=ComponentType.MIRROR, label="Mirror Bob", x=2, y=6, params={"orientation": "\\"}),
        ComponentSpec(id="smf_b", type=ComponentType.SMF, label="SMF Bob", x=5, y=6),
        ComponentSpec(id="qwp_b", type=ComponentType.QWP, label="QWP Bob", x=7, y=6, params={"angle_deg": 0.0}),
        ComponentSpec(id="hwp_b", type=ComponentType.HWP, label="Bob HWP", x=8, y=6, params={"angle_deg": 0.0}),
        ComponentSpec(id="pbs_b", type=ComponentType.PBS, label="PBS Bob", x=10, y=6, params={"orientation": "\\"}),
        ComponentSpec(id="fc_b_h", type=ComponentType.FC, label="FC B+", x=12, y=6),
        ComponentSpec(id="apd_b_h", type=ComponentType.APD, label="Bob H+", x=13, y=6, params={"arm": "idler"}),
        ComponentSpec(id="fc_b_v", type=ComponentType.FC, label="FC B-", x=10, y=7),
        ComponentSpec(id="apd_b_v", type=ComponentType.APD, label="Bob V-", x=10, y=8, params={"arm": "idler"}),
    ]
    return BenchState(width=16, height=9, components=components, integration_time_s=1.0)


def preset_mzi() -> BenchState:
    """Preset 3: Equal-Path Mach-Zehnder Interferometer (BS + Mirror + Phase/Waveplate + SMF/APD)."""
    components = [
        ComponentSpec(
            id="ppktp_mzi",
            type=ComponentType.PPKTP,
            label="PPKTP Source",
            x=1,
            y=7,
            params={
                "spdc_mode": "heralded",
                "emit_dir": "E",
                "initial_pol": "H",
                "pump_power_mw": 10.0,
                "pair_rate_hz": 50000.0,
            },
        ),
        ComponentSpec(id="dm_mzi", type=ComponentType.DM, label="DM", x=2, y=7, params={"orientation": "/"}),
        ComponentSpec(id="if_mzi", type=ComponentType.IF, label="IF (810nm)", x=3, y=7, params={"center_nm": 810.0, "fwhm_nm": 3.0}),
        ComponentSpec(id="lens_mzi", type=ComponentType.LENS, label="Lens", x=4, y=7),
        ComponentSpec(id="bs_1", type=ComponentType.BS, label="BS 1 (50:50)", x=5, y=7, params={"orientation": "/", "reflectivity": 0.5}),
        # Upper Arm
        ComponentSpec(id="m_upper", type=ComponentType.MIRROR, label="Mirror Top", x=5, y=3, params={"orientation": "/", "tip_tilt_mrad": 0.0, "phase_shift_deg": 0.0}),
        ComponentSpec(id="hwp_upper", type=ComponentType.HWP, label="HWP Arm 1", x=7, y=3, params={"angle_deg": 0.0}),
        ComponentSpec(id="qwp_upper", type=ComponentType.QWP, label="QWP Arm 1", x=8, y=3, params={"angle_deg": 0.0}),
        # Lower Arm
        ComponentSpec(id="m_lower", type=ComponentType.MIRROR, label="Mirror Bot", x=10, y=7, params={"orientation": "/", "tip_tilt_mrad": 0.0, "phase_shift_deg": 0.0}),
        # Recombiner BS2
        ComponentSpec(id="bs_2", type=ComponentType.BS, label="BS 2 (50:50)", x=10, y=3, params={"orientation": "/", "reflectivity": 0.5}),
        # Bright Port (East)
        ComponentSpec(id="fc_bright", type=ComponentType.FC, label="FC Bright", x=12, y=3),
        ComponentSpec(id="smf_bright", type=ComponentType.SMF, label="SMF Bright", x=13, y=3),
        ComponentSpec(id="apd_bright", type=ComponentType.APD, label="D1 (Bright)", x=14, y=3),
        # Dark Port (North folded East at y = 1)
        ComponentSpec(id="m_dark", type=ComponentType.MIRROR, label="Mirror Dark", x=10, y=1, params={"orientation": "/"}),
        ComponentSpec(id="fc_dark", type=ComponentType.FC, label="FC Dark", x=12, y=1),
        ComponentSpec(id="smf_dark", type=ComponentType.SMF, label="SMF Dark", x=13, y=1),
        ComponentSpec(id="apd_dark", type=ComponentType.APD, label="D2 (Dark)", x=14, y=1),
    ]
    bench = BenchState(width=16, height=9, components=components, integration_time_s=1.0)
    return balance_reference(bench, "m_lower", ("hwp_upper", "qwp_upper"))


def preset_blank() -> BenchState:
    """Preset 4: Clean 16x9 M6 optical breadboard."""
    return BenchState(width=16, height=9, components=[], integration_time_s=1.0)


PRESETS = {
    **MULTIDOF_PRESETS,
    "quantum_walk_3step": {
        "id": "quantum_walk_3step",
        "name": "预设 1：3 步 BD 光子量子行走干涉网络",
        "name_en": "Preset 1: 3-Step BD Photonic Quantum Walk",
        "description": "经典 PPKTP + DM + IF + 3 级 HWP/BD 级联干涉网络，观测 x=1 相长与 x=2 相消量子干涉。",
        "builder": preset_quantum_walk_3step,
    },
    "bell_chsh": {
        "id": "bell_chsh",
        "name": "预设 2：PPKTP 偏振纠缠与 Bell (CHSH) 检验",
        "name_en": "Preset 2: PPKTP Polarization Entanglement & Bell CHSH",
        "description": "II 型 SPDC 产生 |Ψ⁻⟩ 偏振纠缠光子对，双臂 SMF + 波片 + PBS + 四路 APD 符合计数验证 Bell 不等式破缺。",
        "builder": preset_bell_chsh,
    },
    "mzi": {
        "id": "mzi",
        "name": "预设 3：马赫-曾德尔干涉仪 (BS + Mirror)",
        "name_en": "Preset 3: Equal-Path Mach-Zehnder Interferometer",
        "description": "等光程自由空间马赫-曾德尔干涉仪，支持压电相位调节、镜架俯仰微调与明/暗口高可见度干涉。",
        "builder": preset_mzi,
    },
    "blank": {
        "id": "blank",
        "name": "预设 4：空白实验台（自由搭建）",
        "name_en": "Preset 4: Blank 16×9 M6 Optical Breadboard",
        "description": "从零开始在 16×9 M6 光学面包板上拖拽全部 13 种器材自由搭建光路。",
        "builder": preset_blank,
    },
}


def build_preset(preset_id: str) -> BenchState:
    if preset_id in PRESETS:
        return PRESETS[preset_id]["builder"]()
    from liangguang.physics.paper_templates import build_paper_bench, is_paper_template

    if is_paper_template(preset_id):
        return build_paper_bench(preset_id)
    raise ValueError(f"Unknown preset or paper template '{preset_id}'. Available core presets: {list(PRESETS.keys())}")
