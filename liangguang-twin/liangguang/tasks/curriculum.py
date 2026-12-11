"""Parameterized L1–L4 RLVR Task Curriculum (15 task families + deterministic seeding).

Every task is deterministically instantiated from (task_id, seed) so:
  - Train / Validation / Test seed splits never leak
  - Realistic lab faults and target quantum states vary per seed
  - Hidden ground truth is strictly isolated from agent observations
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from liangguang.core.types import (
    BenchState,
    ComponentSpec,
    ComponentType,
    TaskSpec,
    TaskTier,
)
from liangguang.tasks.multidof_tasks import MULTIDOF_TASK_REGISTRY
from liangguang.tasks.frontier import FRONTIER_TASK_REGISTRY
from liangguang.physics.jones import bloch_to_rho, bloch_to_state, hwp_matrix, state_vector
from liangguang.physics.presets import (
    preset_bell_chsh,
    preset_mzi,
    preset_quantum_walk_3step,
)


@dataclass
class TaskInstance:
    """A seeded, concrete episode specification combining public contract + private verifier truth."""

    spec: TaskSpec
    seed: int
    initial_bench: BenchState
    task_prompt: str
    ground_truth: dict[str, Any] = field(default_factory=dict)
    locked_fingerprints: dict[str, str] = field(default_factory=dict)


def _component_fingerprint(comp: ComponentSpec) -> str:
    payload: dict[str, Any] = {
        "id": comp.id,
        "type": comp.type.value,
        "x": comp.x,
        "y": comp.y,
        "locked": comp.locked,
        "locked_params": sorted(comp.locked_params),
        "params": {k: comp.params.get(k) for k in sorted(comp.locked_params)}
        if comp.locked_params
        else (comp.params if comp.locked else {}),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def compute_locked_fingerprints(bench: BenchState) -> dict[str, str]:
    fps: dict[str, str] = {}
    for comp in bench.components:
        if comp.locked or comp.locked_params:
            fps[comp.id] = _component_fingerprint(comp)
    return fps


def _lock_component(comp: ComponentSpec, locked_params: list[str] | None = None) -> None:
    comp.locked = True
    if locked_params is not None:
        comp.locked_params = list(locked_params)
    else:
        comp.locked_params = list(comp.params.keys())


def _lock_position_and_source_invariants(bench: BenchState) -> None:
    """Protect PPKTP power/rate and APD quantum efficiency/dark counts against reward hacking."""
    for comp in bench.components:
        if comp.type == ComponentType.PPKTP:
            comp.locked = True
            for p in ("spdc_mode", "emit_dir", "idler_dir", "pump_power_mw", "pair_rate_hz", "initial_pol", "entangled_state", "target_temp_c", "pump_leakage_hz"):
                if p in comp.params and p not in comp.locked_params:
                    comp.locked_params.append(p)
        elif comp.type == ComponentType.APD:
            comp.locked = True
            for p in ("quantum_efficiency", "dark_count_hz", "dead_time_ns", "arm"):
                if p not in comp.locked_params:
                    comp.locked_params.append(p)


# ---------------------------------------------------------------------------
# L1: Fault Diagnosis & Lab Calibration (5 task families)
# ---------------------------------------------------------------------------

def _build_l1_qw_coin_calibration(seed: int) -> TaskInstance:
    rng = np.random.default_rng(seed)
    bench = preset_quantum_walk_3step()
    _lock_position_and_source_invariants(bench)

    # Inject seeded realistic lab faults: waveplate zero-point offsets + BD thermal phase drift
    off1 = float(rng.choice([-1, 1]) * rng.uniform(10.0, 26.0))
    off2 = float(rng.choice([-1, 1]) * rng.uniform(10.0, 24.0))
    bd_phase = float(rng.choice([-1, 1]) * rng.uniform(35.0, 95.0))

    c1 = bench.get_component("coin_1")
    c2b = bench.get_component("coin_2b")
    bd2a = bench.get_component("bd_2a")
    assert c1 and c2b and bd2a
    c1.hidden_params["zero_offset_deg"] = round(off1, 2)
    c2b.hidden_params["zero_offset_deg"] = round(off2, 2)
    bd2a.hidden_params["phase_fault_deg"] = round(bd_phase, 2)

    # Lock structural optics so agent calibrates angles/phase rather than rebuilding
    for comp in bench.components:
        if comp.type in (ComponentType.DM, ComponentType.IF, ComponentType.LENS, ComponentType.FC, ComponentType.SMF):
            _lock_component(comp)
        elif comp.type == ComponentType.BD:
            comp.locked = True
            comp.locked_params = ["displacement_dir", "displaced_pol", "transmission"]
        elif comp.type == ComponentType.HWP:
            comp.locked = True
            comp.locked_params = ["transmission"]

    target_dist = {"apd_0": 0.125, "apd_1": 0.625, "apd_2": 0.125, "apd_3": 0.125}
    spec = TaskSpec(
        task_id="l1_qw_coin_calibration",
        title="L1-1 · 量子行走硬币波片零点与相位漂移校准",
        title_en="L1-1 · Quantum Walk Coin & BD Phase Calibration",
        tier=TaskTier.L1,
        category="故障诊断与校准",
        description="3 步 BD 光子量子行走干涉网络出现硬币波片零点偏移与晶体热相位漂移，导致 x=1/x=2 量子干涉分布严重畸变。",
        goal_summary="通过波片扫描和探测计数诊断偏置，将归一化输出分布恢复至理想 Hadamard 量子行走 (0.125, 0.625, 0.125, 0.125)，TVD ≤ 0.035 且可见度 ≥ 94%。",
        max_steps=28,
        component_budget={},
        max_total_components=28,
        target_metadata={"target_distribution": target_dist, "tvd_max": 0.035, "min_visibility": 0.94, "min_throughput": 0.55},
        difficulty=2,
        tags=["quantum-walk", "BD", "HWP", "calibration"],
    )
    prompt = (
        "【任务 L1-1：3 步 BD 光子量子行走故障校准】\n"
        "当前 3 步 BD 干涉网络存在未知的波片零点偏移与晶体相位漂移，导致理想 Hadamard 量子行走的相长干涉峰 (D1, x=1) 与相消干涉谷 (D2, x=2) 失真。\n"
        "目标：在不增删器件的前提下，利用波片扫描 (scan_waveplate) 和参数微调 (set_param)，将 4 路 APD 的归一化概率分布恢复至 "
        "D0=12.5%, D1=62.5%, D2=12.5%, D3=12.5%（总变差距离 TVD ≤ 0.035，干涉可见度 V ≥ 94%，探测总效率 ≥ 55%）。"
    )
    return TaskInstance(
        spec=spec,
        seed=seed,
        initial_bench=bench,
        task_prompt=prompt,
        ground_truth={
            "verifier_type": "distribution_match",
            "target_distribution": target_dist,
            "tvd_max": 0.035,
            "min_visibility": 0.94,
            "min_throughput": 0.55,
            "faults": {"coin_1_offset": round(off1, 2), "coin_2b_offset": round(off2, 2), "bd_2a_phase": round(bd_phase, 2)},
        },
        locked_fingerprints=compute_locked_fingerprints(bench),
    )


def _build_l1_bd_orientation_debug(seed: int) -> TaskInstance:
    rng = np.random.default_rng(seed)
    bench = preset_quantum_walk_3step()
    _lock_position_and_source_invariants(bench)

    # Flip one BD's visible displacement_dir AND add a coin offset
    flipped_bd_id = str(rng.choice(["bd_1", "bd_2a", "bd_2b"]))
    fbd = bench.get_component(flipped_bd_id)
    assert fbd is not None
    fbd.params["displacement_dir"] = -1

    coin_id = str(rng.choice(["coin_1", "coin_2a", "coin_3b"]))
    off = float(rng.choice([-1, 1]) * rng.uniform(12.0, 28.0))
    cc = bench.get_component(coin_id)
    assert cc is not None
    cc.hidden_params["zero_offset_deg"] = round(off, 2)

    for comp in bench.components:
        if comp.type in (ComponentType.DM, ComponentType.IF, ComponentType.LENS, ComponentType.FC, ComponentType.SMF):
            _lock_component(comp)
        elif comp.type == ComponentType.BD:
            comp.locked = True
            comp.locked_params = ["displaced_pol", "transmission"]
        elif comp.type == ComponentType.HWP:
            comp.locked = True
            comp.locked_params = ["transmission"]

    target_dist = {"apd_0": 0.125, "apd_1": 0.625, "apd_2": 0.125, "apd_3": 0.125}
    spec = TaskSpec(
        task_id="l1_bd_orientation_debug",
        title="L1-2 · BD 位移器反向装错与干涉通道排障",
        title_en="L1-2 · Inverted Beam Displacer & Coin Fault Diagnosis",
        tier=TaskTier.L1,
        category="故障诊断与校准",
        description="实验室换晶体后有一块 BD 位移器的走离方向装反 (+1 → -1)，叠加某级硬币波片零点失调，导致光束偏离探测阵列并破坏相干叠加。",
        goal_summary="定位装反的 BD 并修正 displacement_dir，同时校准漂移的硬币波片，恢复目标量子行走分布 (TVD ≤ 0.035) 与总探测效率 ≥ 55%。",
        max_steps=26,
        component_budget={},
        max_total_components=28,
        target_metadata={"target_distribution": target_dist, "tvd_max": 0.035, "min_throughput": 0.55},
        difficulty=2,
        tags=["BD", "troubleshooting", "quantum-walk"],
    )
    prompt = (
        "【任务 L1-2：BD 位移器反向排障】\n"
        "3 步 BD 光子量子行走光路中有一块 BD 位移器装反（走离方向异常），同时伴随一级硬币 HWP 零点偏移，造成光路跑偏、计数骤降与干涉失真。\n"
        "目标：排查所有 BD 走离方向与 HWP 角度，恢复 4 路 APD 归一化分布至 (0.125, 0.625, 0.125, 0.125)（TVD ≤ 0.035，总探测概率 ≥ 55%，可见度 ≥ 94%）。"
    )
    return TaskInstance(
        spec=spec,
        seed=seed,
        initial_bench=bench,
        task_prompt=prompt,
        ground_truth={
            "verifier_type": "distribution_match",
            "target_distribution": target_dist,
            "tvd_max": 0.035,
            "min_visibility": 0.94,
            "min_throughput": 0.55,
            "faults": {"flipped_bd": flipped_bd_id, "coin_id": coin_id, "coin_offset": round(off, 2)},
        },
        locked_fingerprints=compute_locked_fingerprints(bench),
    )


def _build_l1_pump_filter_troubleshooting(seed: int) -> TaskInstance:
    rng = np.random.default_rng(seed)
    bench = preset_quantum_walk_3step()
    # Remove DM and IF to simulate severe 405nm pump leakage & broadband visibility drop!
    mode_fault = int(rng.integers(0, 2))
    if mode_fault == 0:
        bench.components = [c for c in bench.components if c.id not in ("dm_1", "if_1")]
    else:
        # Misconfigure DM cutoff to 790nm (blocks 810nm!) and remove IF
        bench.components = [c for c in bench.components if c.id != "if_1"]
        dm = bench.get_component("dm_1")
        if dm:
            dm.params["cutoff_nm"] = 795.0

    # Also add slight coin_1 offset so it's a multi-symptom realistic lab bug
    off = float(rng.choice([-1, 1]) * rng.uniform(6.0, 16.0))
    c1 = bench.get_component("coin_1")
    if c1:
        c1.hidden_params["zero_offset_deg"] = round(off, 2)

    _lock_position_and_source_invariants(bench)
    for comp in bench.components:
        if comp.type in (ComponentType.BD, ComponentType.LENS, ComponentType.FC, ComponentType.SMF):
            _lock_component(comp)

    target_dist = {"apd_0": 0.125, "apd_1": 0.625, "apd_2": 0.125, "apd_3": 0.125}
    spec = TaskSpec(
        task_id="l1_pump_filter_troubleshooting",
        title="L1-3 · 405nm 泵浦漏光与窄带滤波缺失排障",
        title_en="L1-3 · 405nm Pump Leakage & Spectral Filtering Repair",
        tier=TaskTier.L1,
        category="故障诊断与校准",
        description="PPKTP 光源后级缺少二向色镜 (DM) / 截止波长误设，且缺失 810nm 窄带滤波片 (IF)，导致 405nm 泵浦光直入 APD 造成极低信噪比与可见度暴跌。",
        goal_summary="诊断高背景噪声与低可见度根因，补齐/修正 DM 与 IF 滤波组合并校准硬币波片，恢复 SNR ≥ 16 dB、泵浦抑制正常、可见度 V ≥ 96%、TVD ≤ 0.04。",
        max_steps=20,
        component_budget={"DM": 1, "IF": 1},
        max_total_components=30,
        target_metadata={"min_snr_db": 16.0, "min_visibility": 0.96, "tvd_max": 0.04, "min_throughput": 0.55},
        difficulty=2,
        tags=["DM", "IF", "pump-leakage", "SNR"],
    )
    prompt = (
        "【任务 L1-3：405 nm 泵浦漏光与可见度崩塌排障】\n"
        "实验台当前 APD 计数背景极高、信噪比崩溃且干涉可见度仅 ~74%。\n"
        "目标：诊断光源后端滤波链路缺陷，在合适网格位置补全/修正二向色镜 (DM, 截止 550 nm) 与窄带滤波片 (IF, 810 nm, FWHM ≤ 3 nm)，"
        "并校准 Coin 1 波片，使泵浦滤除恢复正常、SNR ≥ 16 dB、可见度 V ≥ 96%、探测效率 ≥ 55%、归一化分布 TVD ≤ 0.04。"
    )
    return TaskInstance(
        spec=spec,
        seed=seed,
        initial_bench=bench,
        task_prompt=prompt,
        ground_truth={
            "verifier_type": "pump_and_distribution",
            "target_distribution": target_dist,
            "min_snr_db": 16.0,
            "min_visibility": 0.96,
            "tvd_max": 0.04,
            "min_throughput": 0.55,
            "faults": {"mode_fault": mode_fault, "coin_1_offset": round(off, 2)},
        },
        locked_fingerprints=compute_locked_fingerprints(bench),
    )


def _build_l1_mzi_alignment_visibility(seed: int) -> TaskInstance:
    rng = np.random.default_rng(seed)
    bench = preset_mzi()
    _lock_position_and_source_invariants(bench)

    tilt_fault = float(rng.choice([-1, 1]) * rng.uniform(1.8, 4.2))
    phase_fault = float(rng.uniform(35.0, 145.0))
    fc_x_fault = float(rng.choice([-1, 1]) * rng.uniform(2.0, 5.0))
    fc_y_fault = float(rng.choice([-1, 1]) * rng.uniform(2.0, 5.0))

    m_up = bench.get_component("m_upper")
    m_lo = bench.get_component("m_lower")
    fc_b = bench.get_component("fc_bright")
    assert m_up and m_lo and fc_b
    m_up.hidden_params["tilt_fault_mrad"] = round(tilt_fault, 2)
    m_lo.hidden_params["phase_fault_deg"] = round(phase_fault, 2)
    fc_b.hidden_params["offset_x_um"] = round(fc_x_fault, 2)
    fc_b.hidden_params["offset_y_um"] = round(fc_y_fault, 2)

    for comp in bench.components:
        if comp.type in (ComponentType.DM, ComponentType.IF, ComponentType.LENS, ComponentType.BS, ComponentType.SMF):
            _lock_component(comp)
        elif comp.type == ComponentType.MIRROR:
            comp.locked = True
            comp.locked_params = ["orientation", "reflectivity"]
        elif comp.type == ComponentType.FC:
            comp.locked = True
            comp.locked_params = ["max_coupling"]

    spec = TaskSpec(
        task_id="l1_mzi_alignment_visibility",
        title="L1-4 · 马赫-曾德尔干涉仪镜架俯仰、相位与光纤耦合联调",
        title_en="L1-4 · Mach-Zehnder Mirror Tilt, Phase & FC Alignment",
        tier=TaskTier.L1,
        category="故障诊断与校准",
        description="自由空间马赫-曾德尔干涉仪存在反射镜俯仰失调、下臂压电相位漂移以及明口光纤耦合器 X/Y 失准，导致暗口漏光与耦合效率骤降。",
        goal_summary="联动调节 Mirror Top 俯仰角、Mirror 压电相位及 FC Bright 的 X/Y 微调，使明口消光占比 ≥ 97%、干涉可见度 ≥ 96%、总探测概率 ≥ 58%。",
        max_steps=32,
        component_budget={},
        max_total_components=18,
        target_metadata={"min_bright_ratio": 0.97, "min_visibility": 0.96, "min_throughput": 0.58},
        difficulty=3,
        tags=["MZI", "Mirror", "FC", "alignment", "visibility"],
    )
    prompt = (
        "【任务 L1-4：马赫-曾德尔干涉仪多自由度联调】\n"
        "当前等光程马赫-曾德尔干涉仪 (MZI) 出现三个叠加失调：上臂反射镜 (m_upper) 俯仰漂移、两臂间存在未知相对相移、明口光纤耦合器 (fc_bright) X/Y 轴偏心。\n"
        "目标：调节反射镜 tip_tilt_mrad / phase_shift_deg 及光纤耦合器 align_x_um / align_y_um，将全部光子导入明口 D1 (apd_bright)，"
        "达到明口占比 P(D1)/(P(D1)+P(D2)) ≥ 97%、可见度 V ≥ 96%、总探测效率 ≥ 58%。"
    )
    return TaskInstance(
        spec=spec,
        seed=seed,
        initial_bench=bench,
        task_prompt=prompt,
        ground_truth={
            "verifier_type": "mzi_contrast",
            "bright_apd": "apd_bright",
            "dark_apd": "apd_dark",
            "min_bright_ratio": 0.97,
            "min_visibility": 0.96,
            "min_throughput": 0.58,
            "faults": {
                "m_upper_tilt": round(tilt_fault, 2),
                "m_lower_phase": round(phase_fault, 2),
                "fc_bright_x": round(fc_x_fault, 2),
                "fc_bright_y": round(fc_y_fault, 2),
            },
        },
        locked_fingerprints=compute_locked_fingerprints(bench),
    )


def _build_l1_bell_source_recovery(seed: int) -> TaskInstance:
    rng = np.random.default_rng(seed)
    bench = preset_bell_chsh()
    # Remove Bob's IF, detune PPKTP temperature, inject SMF birefringence rotation & phase on Bob's fiber
    bench.components = [c for c in bench.components if c.id != "if_b"]

    temp_fault = float(rng.choice([-1, 1]) * rng.uniform(1.8, 3.4))
    smf_rot = float(rng.choice([-1, 1]) * rng.uniform(18.0, 42.0))
    smf_phase = float(rng.choice([-1, 1]) * rng.uniform(25.0, 80.0))

    src = bench.get_component("ppktp_bell")
    smf_b = bench.get_component("smf_b")
    assert src and smf_b
    src.params["crystal_temp_c"] = round(25.0 + temp_fault, 2)
    smf_b.hidden_params["biref_rot_deg"] = round(smf_rot, 2)
    smf_b.hidden_params["biref_phase_deg"] = round(smf_phase, 2)

    _lock_position_and_source_invariants(bench)
    # Allow adjusting crystal_temp_c on PPKTP, lock everything else on source
    if "crystal_temp_c" in src.locked_params:
        src.locked_params.remove("crystal_temp_c")
    for comp in bench.components:
        if comp.type in (ComponentType.DM, ComponentType.IF, ComponentType.LENS, ComponentType.MIRROR, ComponentType.PBS, ComponentType.FC):
            _lock_component(comp)
        elif comp.type == ComponentType.SMF:
            comp.locked = True
            comp.locked_params = ["transmission"]

    spec = TaskSpec(
        task_id="l1_bell_source_recovery",
        title="L1-5 · PPKTP 偏振纠缠源温漂、光纤双折射与 Bell 违背恢复",
        title_en="L1-5 · PPKTP Entanglement Source & Bell CHSH Recovery",
        tier=TaskTier.L1,
        category="故障诊断与校准",
        description="PPKTP 纠缠光子源发生晶体温控失谐、Bob 端缺失窄带滤波片 (IF) 且单模光纤 (SMF) 存在应力双折射偏振旋转，导致 CHSH 参数跌破经典极限 2.0。",
        goal_summary="补装 Bob 臂窄带滤波片 (IF)、将 PPKTP 温控调回相位匹配点并调节 Bob 端 SMF 偏振控制器，恢复 Bell 态保真度 F ≥ 0.94、纠缠度 C ≥ 0.90、CHSH S ≥ 2.65。",
        max_steps=30,
        component_budget={"IF": 1},
        max_total_components=25,
        target_metadata={"min_bell_fidelity": 0.94, "min_concurrence": 0.90, "min_chsh": 2.65},
        difficulty=3,
        tags=["PPKTP", "entanglement", "Bell", "CHSH", "SMF"],
    )
    prompt = (
        "【任务 L1-5：PPKTP 纠缠源与 Bell 不等式破缺恢复】\n"
        "当前 PPKTP 偏振纠缠平台的 CHSH 值严重偏低。请排查三项实验故障：\n"
        "1) PPKTP 晶体温度偏移准相位匹配点 (25.0 °C)；\n"
        "2) Bob 臂 (x=2, y=3..6) 缺少 810 nm 窄带滤波片 (IF)；\n"
        "3) Bob 端单模光纤 (smf_b) 存在应力双折射引起的未知偏振旋转与相位漂移。\n"
        "目标：补齐 IF、校准晶体温控与 smf_b 偏振补偿 (pc_comp_deg / pc_phase_deg)，并执行 measure_chsh 验证，"
        "恢复 |Ψ⁻⟩ 保真度 F ≥ 0.94、Concurrence ≥ 0.90、CHSH S ≥ 2.65。"
    )
    return TaskInstance(
        spec=spec,
        seed=seed,
        initial_bench=bench,
        task_prompt=prompt,
        ground_truth={
            "verifier_type": "bell_chsh",
            "target_bell": "psi_minus",
            "min_bell_fidelity": 0.94,
            "min_concurrence": 0.90,
            "min_chsh": 2.65,
            "hwp_a_id": "hwp_a",
            "hwp_b_id": "hwp_b",
            "faults": {"temp_fault": round(temp_fault, 2), "smf_b_rot": round(smf_rot, 2), "smf_b_phase": round(smf_phase, 2)},
        },
        locked_fingerprints=compute_locked_fingerprints(bench),
    )


# ---------------------------------------------------------------------------
# L2: Inverse Optical Circuit Design (5 task families)
# ---------------------------------------------------------------------------

def _build_l2_state_prep_from_scratch(seed: int) -> TaskInstance:
    rng = np.random.default_rng(seed)
    # Sample an arbitrary non-trivial pure state on Bloch sphere
    theta = float(rng.uniform(0.35, math.pi - 0.35))
    phi = float(rng.uniform(0.25, 2.0 * math.pi - 0.25))
    target_ket = bloch_to_state(theta, phi)
    target_rho = np.outer(target_ket, target_ket.conj())
    s1 = float(abs(target_ket[0]) ** 2 - abs(target_ket[1]) ** 2)
    s2 = float(2.0 * (target_ket[0].conjugate() * target_ket[1]).real)
    s3 = float(2.0 * (target_ket[0].conjugate() * target_ket[1]).imag)

    components = [
        ComponentSpec(
            id="src_ppktp",
            type=ComponentType.PPKTP,
            label="PPKTP |H⟩",
            x=1,
            y=4,
            params={"spdc_mode": "heralded", "emit_dir": "E", "initial_pol": "H", "pump_power_mw": 10.0, "pair_rate_hz": 50000.0},
        ),
        ComponentSpec(id="src_dm", type=ComponentType.DM, label="DM", x=2, y=4),
        ComponentSpec(id="src_if", type=ComponentType.IF, label="IF (810nm)", x=3, y=4),
        ComponentSpec(id="src_lens", type=ComponentType.LENS, label="Lens", x=4, y=4),
        # Empty optical table zone x=5..11, y=4 for waveplate circuit design
        ComponentSpec(id="out_fc", type=ComponentType.FC, label="Output FC", x=12, y=4),
        ComponentSpec(id="out_smf", type=ComponentType.SMF, label="Output SMF", x=13, y=4),
        ComponentSpec(id="out_apd", type=ComponentType.APD, label="Target APD", x=14, y=4),
    ]
    bench = BenchState(width=16, height=9, components=components, integration_time_s=1.0)
    for comp in bench.components:
        _lock_component(comp)

    spec = TaskSpec(
        task_id="l2_state_prep_from_scratch",
        title="L2-1 · 任意单比特偏振态逆向波片光路设计",
        title_en="L2-1 · Arbitrary Single-Qubit Polarization State Synthesis",
        tier=TaskTier.L2,
        category="逆向光路设计",
        description="从锁定的 |H⟩ 预报单光子源出发，在限定波片预算内自主放置并优化 HWP/QWP 序列，在探测端精准制备 Bloch 球上任意指定椭圆偏振态。",
        goal_summary=f"制备目标偏振态 Stokes = ({s1:+.3f}, {s2:+.3f}, {s3:+.3f})，Uhlmann 保真度 F ≥ 0.99，最多使用 3 块波片，探测效率 ≥ 65%。",
        max_steps=22,
        component_budget={"HWP": 2, "QWP": 2},
        max_total_components=10,
        target_metadata={"target_stokes": [round(s1, 4), round(s2, 4), round(s3, 4)], "min_fidelity": 0.99, "min_throughput": 0.65},
        difficulty=2,
        tags=["inverse-design", "HWP", "QWP", "state-prep"],
    )
    prompt = (
        f"【任务 L2-1：任意偏振态逆向光路设计】\n"
        f"锁定光源在 (1,4) 发射水平偏振单光子 |H⟩，探测端位于 (14,4)。\n"
        f"目标：在 x=5..11, y=4 区域内放置 HWP / QWP（最多 2 块 HWP、2 块 QWP，总新增器件 ≤ 3），调节快轴角度，"
        f"在 Target APD 处精确制备目标偏振态：Stokes 矢量 S = ({s1:+.4f}, {s2:+.4f}, {s3:+.4f}) "
        f"(θ = {math.degrees(theta):.1f}°, φ = {math.degrees(phi):.1f}°)。要求保真度 F ≥ 0.99，总探测概率 ≥ 65%。"
    )
    return TaskInstance(
        spec=spec,
        seed=seed,
        initial_bench=bench,
        task_prompt=prompt,
        ground_truth={
            "verifier_type": "single_qubit_state",
            "target_rho_re": np.real(target_rho).tolist(),
            "target_rho_im": np.imag(target_rho).tolist(),
            "target_theta_rad": theta,
            "target_phi_rad": phi,
            "min_fidelity": 0.99,
            "min_throughput": 0.65,
        },
        locked_fingerprints=compute_locked_fingerprints(bench),
    )


def _build_l2_biased_quantum_walk(seed: int) -> TaskInstance:
    rng = np.random.default_rng(seed)
    # Parameterize target coin angle theta_target -> exact 2-step or 3-step quantum walk distribution
    # Choose one of 3 physically exact 2-step BD quantum walk targets (clean, compact, nontrivial interference!)
    coin_angle_choice = float(rng.choice([22.5, 30.0, 15.0]))
    # Compute exact 2-step distribution for |H> -> HWP(c) -> BD1 -> HWP(c) -> BD2 -> 3 output ports (y=2,3,4)
    # Wait: 2-step has 3 outputs (0,1,2) and 3-step has 4 outputs (0,1,2,3) with true path interference!
    # Let's use 3-step so path interference at x=1 and x=2 is genuinely required!
    u = hwp_matrix(coin_angle_choice)
    # Simulate exact analytical 3-step 1D coin-walk amplitudes on sites {0, 1, 2, 3}
    amps = {0: state_vector("H")}
    for _step in range(3):
        nxt: dict[int, np.ndarray] = {}
        for pos, vec in amps.items():
            v = u @ vec
            # H stays at pos, V shifts to pos+1
            nxt.setdefault(pos, np.zeros(2, dtype=np.complex128))[0] += v[0]
            nxt.setdefault(pos + 1, np.zeros(2, dtype=np.complex128))[1] += v[1]
        amps = nxt
    target_dist = {
        f"apd_{k}": round(float(np.vdot(amps[k], amps[k]).real), 5)
        for k in range(4)
    }

    components = [
        ComponentSpec(
            id="src_ppktp",
            type=ComponentType.PPKTP,
            label="PPKTP |H⟩",
            x=0,
            y=2,
            params={"spdc_mode": "heralded", "emit_dir": "E", "initial_pol": "H", "pump_power_mw": 12.0, "pair_rate_hz": 50000.0},
        ),
        ComponentSpec(id="src_dm", type=ComponentType.DM, label="DM", x=1, y=2),
        ComponentSpec(id="src_if", type=ComponentType.IF, label="IF", x=2, y=2),
        ComponentSpec(id="src_lens", type=ComponentType.LENS, label="Lens", x=3, y=2),
        # Locked 4-port APD array at x = 14, y = 2..5
        ComponentSpec(id="apd_0", type=ComponentType.APD, label="D0 (x=0)", x=14, y=2),
        ComponentSpec(id="apd_1", type=ComponentType.APD, label="D1 (x=1)", x=14, y=3),
        ComponentSpec(id="apd_2", type=ComponentType.APD, label="D2 (x=2)", x=14, y=4),
        ComponentSpec(id="apd_3", type=ComponentType.APD, label="D3 (x=3)", x=14, y=5),
    ]
    bench = BenchState(width=16, height=9, components=components, integration_time_s=1.0)
    for comp in bench.components:
        _lock_component(comp)

    spec = TaskSpec(
        task_id="l2_biased_quantum_walk",
        title="L2-2 · 目标分布 3 步 BD 量子行走网络从零搭建",
        title_en="L2-2 · Inverse Design of 3-Step BD Photonic Quantum Walk",
        tier=TaskTier.L2,
        category="逆向光路设计",
        description="仅提供锁定数据源与 4 路空间 APD 探测阵列，在限定 BD/HWP 预算下从零搭建 3 步光子量子行走干涉网络，精确复现指定非均匀空间概率分布。",
        goal_summary=f"搭出满足目标空间分布 D0={target_dist['apd_0']:.3f}, D1={target_dist['apd_1']:.3f}, D2={target_dist['apd_2']:.3f}, D3={target_dist['apd_3']:.3f} 的 BD 网络（TVD ≤ 0.035，预算 BD≤6, HWP≤7）。",
        max_steps=36,
        component_budget={"BD": 6, "HWP": 7, "QWP": 2},
        max_total_components=22,
        target_metadata={"target_distribution": target_dist, "tvd_max": 0.035, "min_throughput": 0.65, "min_bds": 3},
        difficulty=4,
        tags=["inverse-design", "quantum-walk", "BD", "HWP"],
    )
    prompt = (
        "【任务 L2-2：从零搭建 3 步 BD 量子行走网络】\n"
        "实验台已锁定光源链路 (0..3, 2) 与 4 路探测阵列 apd_0..apd_3 位于 (14, 2..5)。\n"
        f"目标：使用不超过 6 块 BD、7 块 HWP（可选 2 块 QWP）从零搭建 3 步干涉网络，实现归一化目标分布：\n"
        f"  D0(y=2)={target_dist['apd_0']:.4f}, D1(y=3)={target_dist['apd_1']:.4f}, "
        f"D2(y=4)={target_dist['apd_2']:.4f}, D3(y=5)={target_dist['apd_3']:.4f}\n"
        "要求：TVD ≤ 0.035，总探测概率 ≥ 65%，且可见度 ≥ 95%。"
    )
    return TaskInstance(
        spec=spec,
        seed=seed,
        initial_bench=bench,
        task_prompt=prompt,
        ground_truth={
            "verifier_type": "distribution_match",
            "target_distribution": target_dist,
            "tvd_max": 0.035,
            "min_visibility": 0.95,
            "min_throughput": 0.65,
            "min_component_counts": {"BD": 3},
            "reference_coin_angle": coin_angle_choice,
        },
        locked_fingerprints=compute_locked_fingerprints(bench),
    )


def _build_l2_dual_rail_mzi_switch(seed: int) -> TaskInstance:
    rng = np.random.default_rng(seed)
    target_ratio = float(rng.choice([0.99, 0.75, 0.50, 0.25]))
    components = [
        ComponentSpec(
            id="src_ppktp",
            type=ComponentType.PPKTP,
            label="PPKTP |H⟩",
            x=1,
            y=7,
            params={"spdc_mode": "heralded", "emit_dir": "E", "initial_pol": "H", "pump_power_mw": 10.0, "pair_rate_hz": 50000.0},
        ),
        ComponentSpec(id="src_dm", type=ComponentType.DM, label="DM", x=2, y=7),
        ComponentSpec(id="src_if", type=ComponentType.IF, label="IF", x=3, y=7),
        ComponentSpec(id="src_lens", type=ComponentType.LENS, label="Lens", x=4, y=7),
        ComponentSpec(id="apd_port1", type=ComponentType.APD, label="Port 1 (y=3)", x=14, y=3),
        ComponentSpec(id="apd_port2", type=ComponentType.APD, label="Port 2 (y=1)", x=14, y=1),
    ]
    bench = BenchState(width=16, height=9, components=components, integration_time_s=1.0)
    for comp in bench.components:
        _lock_component(comp)

    spec = TaskSpec(
        task_id="l2_dual_rail_mzi_switch",
        title="L2-3 · 自由空间马赫-曾德尔可控分光开关设计",
        title_en="L2-3 · Free-Space Mach-Zehnder Optical Switch Design",
        tier=TaskTier.L2,
        category="逆向光路设计",
        description="从锁定单光子源与双输出探测口出发，在严格器件预算内从零搭建自由空间马赫-曾德尔干涉仪，实现指定比例的相干分光路由。",
        goal_summary=f"使用 BS (≤2) 与 Mirror (≤4) 搭建双臂干涉仪，使 Port 1 输出占比达到 {target_ratio * 100:.0f}% (±2.5%)，总效率 ≥ 65%。",
        max_steps=26,
        component_budget={"BS": 2, "MIRROR": 4, "HWP": 2, "QWP": 2},
        max_total_components=14,
        target_metadata={"target_port1_ratio": target_ratio, "tolerance": 0.025, "min_throughput": 0.65},
        difficulty=3,
        tags=["inverse-design", "MZI", "BS", "Mirror"],
    )
    prompt = (
        f"【任务 L2-3：自由空间 MZI 相干路由开关设计】\n"
        f"光源位于 (1..4, 7) 向东出射；两个锁定探测口位于 Port 1 (14, 3) 与 Port 2 (14, 1)。\n"
        f"目标：使用 2 块 50:50 BS 与不超过 4 块反射镜从零搭建马赫-曾德尔干涉仪（不得靠修改 BS 反射率绕过干涉，须保证两块 BS 形成干涉闭合环），"
        f"通过压电相位调节使 Port 1 归一化输出占比达到 {target_ratio:.2f}（误差 ≤ 0.025），总探测概率 ≥ 65%，可见度 ≥ 95%。"
    )
    return TaskInstance(
        spec=spec,
        seed=seed,
        initial_bench=bench,
        task_prompt=prompt,
        ground_truth={
            "verifier_type": "mzi_target_ratio",
            "port1_apd": "apd_port1",
            "port2_apd": "apd_port2",
            "target_ratio": target_ratio,
            "tolerance": 0.025,
            "min_visibility": 0.95,
            "min_throughput": 0.65,
            "min_component_counts": {"BS": 2, "MIRROR": 2},
        },
        locked_fingerprints=compute_locked_fingerprints(bench),
    )


def _build_l2_bell_chsh_analyzer_design(seed: int) -> TaskInstance:
    rng = np.random.default_rng(seed)
    bell_choice = str(rng.choice(["psi_minus", "phi_plus"]))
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
                "entangled_state": bell_choice,
                "pump_power_mw": 15.0,
                "pair_rate_hz": 80000.0,
                "crystal_temp_c": 25.0,
                "target_temp_c": 25.0,
            },
        ),
        ComponentSpec(id="dm_a", type=ComponentType.DM, label="DM Alice", x=3, y=2),
        ComponentSpec(id="if_a", type=ComponentType.IF, label="IF Alice", x=4, y=2),
        ComponentSpec(id="lens_a", type=ComponentType.LENS, label="Lens Alice", x=5, y=2),
        ComponentSpec(id="dm_b", type=ComponentType.DM, label="DM Bob", x=2, y=3),
        ComponentSpec(id="if_b", type=ComponentType.IF, label="IF Bob", x=2, y=4),
        ComponentSpec(id="lens_b", type=ComponentType.LENS, label="Lens Bob", x=2, y=5),
        ComponentSpec(id="m_b", type=ComponentType.MIRROR, label="Mirror Bob", x=2, y=6, params={"orientation": "\\"}),
    ]
    bench = BenchState(width=16, height=9, components=components, integration_time_s=1.0)
    for comp in bench.components:
        _lock_component(comp)

    spec = TaskSpec(
        task_id="l2_bell_chsh_analyzer_design",
        title="L2-4 · 双臂偏振分析站与 Bell (CHSH) 符合测量系统搭建",
        title_en="L2-4 · Dual-Arm Polarization Analyzer & CHSH Rig Design",
        tier=TaskTier.L2,
        category="逆向光路设计",
        description="给定已锁定的 PPKTP 偏振纠缠源双路准直输出，在器件预算内从零搭建 Alice 与 Bob 双臂偏振投影分析与 4 路 APD 符合探测系统。",
        goal_summary="双臂各搭建 HWP + PBS + 2×APD（允许加装 QWP/FC/SMF），实现四路真实符合计数并测得 CHSH S ≥ 2.65、Concurrence ≥ 0.92。",
        max_steps=30,
        component_budget={"HWP": 2, "QWP": 2, "PBS": 2, "APD": 4, "FC": 4, "SMF": 2},
        max_total_components=24,
        target_metadata={"entangled_state": bell_choice, "min_chsh": 2.65, "min_concurrence": 0.92},
        difficulty=4,
        tags=["inverse-design", "Bell", "CHSH", "PBS", "APD"],
    )
    prompt = (
        f"【任务 L2-4：双臂 Bell (CHSH) 偏振分析站从零搭建】\n"
        f"PPKTP 纠缠源（输出态 {bell_choice}）的信号光沿 y=2 向东出射，闲频光经反射镜 (2,6) 折向 y=6 向东出射。\n"
        f"目标：分别为 Alice (y=2 区域) 与 Bob (y=6 区域) 搭建完整的偏振投影分析站（每臂需含 HWP + PBS + 2 路 APD，确保 Signal 臂与 Idler 臂各接入 2 路 APD，不重叠冲突），"
        f"实现 4 路真实双光子符合计数并使 CHSH 参数 S ≥ 2.65、纠缠度 Concurrence ≥ 0.92。"
    )
    return TaskInstance(
        spec=spec,
        seed=seed,
        initial_bench=bench,
        task_prompt=prompt,
        ground_truth={
            "verifier_type": "bell_chsh_free_build",
            "target_bell": bell_choice,
            "min_bell_fidelity": 0.92,
            "min_concurrence": 0.92,
            "min_chsh": 2.65,
        },
        locked_fingerprints=compute_locked_fingerprints(bench),
    )


def _build_l2_topological_qw_boundary(seed: int) -> TaskInstance:
    rng = np.random.default_rng(seed)
    target_site_y = int(rng.choice([3, 4]))
    components = [
        ComponentSpec(
            id="src_ppktp",
            type=ComponentType.PPKTP,
            label="PPKTP |H⟩",
            x=0,
            y=target_site_y,
            params={"spdc_mode": "heralded", "emit_dir": "E", "initial_pol": "H", "pump_power_mw": 12.0, "pair_rate_hz": 50000.0},
        ),
        ComponentSpec(id="src_dm", type=ComponentType.DM, label="DM", x=1, y=target_site_y),
        ComponentSpec(id="src_if", type=ComponentType.IF, label="IF", x=2, y=target_site_y),
        ComponentSpec(id="src_lens", type=ComponentType.LENS, label="Lens", x=3, y=target_site_y),
        ComponentSpec(id="apd_m2", type=ComponentType.APD, label="Site -2", x=14, y=target_site_y - 2),
        ComponentSpec(id="apd_m1", type=ComponentType.APD, label="Site -1", x=14, y=target_site_y - 1),
        ComponentSpec(id="apd_0", type=ComponentType.APD, label="Boundary x=0", x=14, y=target_site_y),
        ComponentSpec(id="apd_p1", type=ComponentType.APD, label="Site +1", x=14, y=target_site_y + 1),
        ComponentSpec(id="apd_p2", type=ComponentType.APD, label="Site +2", x=14, y=target_site_y + 2),
    ]
    bench = BenchState(width=16, height=9, components=components, integration_time_s=1.0)
    for comp in bench.components:
        _lock_component(comp)

    spec = TaskSpec(
        task_id="l2_topological_qw_boundary",
        title="L2-5 · 双向 BD 拓扑边界局域态光子行走设计",
        title_en="L2-5 · Split-Step Topological Boundary State Quantum Walk",
        tier=TaskTier.L2,
        category="逆向光路设计",
        description="受自由空间双向 BD 拓扑量子行走实验启发，利用 +1/-1 反向走离位移器与非均匀硬币角，在中心界面 x=0 构造强局域化的拓扑边界态。",
        goal_summary="至少使用 2 块方向相反的 BD (+1 与 -1) 与非平凡硬币波片（非 0°/45° 平凡直通），使中心边界态 apd_0 归一化局域概率 ≥ 80%，总效率 ≥ 65%。",
        max_steps=30,
        component_budget={"BD": 6, "HWP": 6, "QWP": 2},
        max_total_components=22,
        target_metadata={"boundary_apd": "apd_0", "min_localization": 0.80, "min_bds": 2, "min_throughput": 0.65},
        difficulty=4,
        tags=["topological", "quantum-walk", "BD", "inverse-design"],
    )
    prompt = (
        f"【任务 L2-5：双向 BD 拓扑边界局域态设计】\n"
        f"数据源位于 (0..3, {target_site_y})，5 路探测阵位于 x=14, y={target_site_y - 2}..{target_site_y + 2}，中心界面为 apd_0 (14, {target_site_y})。\n"
        f"目标：搭建至少包含 1 块 displacement_dir=+1 与 1 块 displacement_dir=-1 的双向 BD 分步量子行走网络，"
        f"且第一级硬币 HWP 须制造非平凡叠加（偏振分束比例介于 20%~80%，防止平庸直通作弊），"
        f"通过空间重组相干干涉将 ≥ 80% 的探测概率局域在边界位置 apd_0，同时保持总探测效率 ≥ 65% 与可见度 ≥ 95%。"
    )
    return TaskInstance(
        spec=spec,
        seed=seed,
        initial_bench=bench,
        task_prompt=prompt,
        ground_truth={
            "verifier_type": "topological_localization",
            "boundary_apd": "apd_0",
            "min_localization": 0.80,
            "min_visibility": 0.95,
            "min_throughput": 0.65,
            "require_bidirectional_bd": True,
            "require_nontrivial_coin": True,
        },
        locked_fingerprints=compute_locked_fingerprints(bench),
    )


# ---------------------------------------------------------------------------
# L3: Active Measurement under Finite Photon Budget (3 task families)
# ---------------------------------------------------------------------------

def _build_l3_single_qubit_qst(seed: int) -> TaskInstance:
    rng = np.random.default_rng(seed)
    # Sample a random possibly mixed state inside the Bloch sphere (radius 0.78..0.99)
    vec = rng.normal(size=3)
    vec = vec / max(float(np.linalg.norm(vec)), 1e-9)
    radius = float(rng.uniform(0.78, 0.98))
    s1, s2, s3 = (float(vec[0] * radius), float(vec[1] * radius), float(vec[2] * radius))
    true_rho = bloch_to_rho(s1, s2, s3)

    components = [
        ComponentSpec(
            id="blackbox_src",
            type=ComponentType.PPKTP,
            label="Unknown State Source",
            x=1,
            y=4,
            params={"spdc_mode": "heralded", "emit_dir": "E", "initial_pol": "H", "pump_power_mw": 10.0, "pair_rate_hz": 40000.0},
            hidden_params={"hidden_bloch": [s1, s2, s3]},
        ),
        ComponentSpec(id="dm_1", type=ComponentType.DM, label="DM", x=2, y=4),
        ComponentSpec(id="if_1", type=ComponentType.IF, label="IF (810nm)", x=3, y=4),
        ComponentSpec(id="lens_1", type=ComponentType.LENS, label="Lens", x=4, y=4),
        # Controllable QST polarization analyzer: QWP + HWP + PBS + 2 APDs
        ComponentSpec(id="qst_qwp", type=ComponentType.QWP, label="Analyzer QWP", x=7, y=4, params={"angle_deg": 0.0}),
        ComponentSpec(id="qst_hwp", type=ComponentType.HWP, label="Analyzer HWP", x=8, y=4, params={"angle_deg": 0.0}),
        ComponentSpec(id="qst_pbs", type=ComponentType.PBS, label="Analyzer PBS", x=10, y=4, params={"orientation": "\\"}),
        ComponentSpec(id="apd_h", type=ComponentType.APD, label="APD H (+)", x=13, y=4),
        ComponentSpec(id="apd_v", type=ComponentType.APD, label="APD V (-)", x=10, y=7),
    ]
    bench = BenchState(width=16, height=9, components=components, integration_time_s=0.1)
    for comp in bench.components:
        if comp.id in ("qst_qwp", "qst_hwp"):
            comp.locked = True
            comp.locked_params = ["transmission"]
        else:
            _lock_component(comp)

    spec = TaskSpec(
        task_id="l3_single_qubit_qst",
        title="L3-1 · 有限光子预算下的单比特主动量子态层析 (QST)",
        title_en="L3-1 · Finite-Budget Active Quantum State Tomography",
        tier=TaskTier.L3,
        category="有限预算主动测量",
        description="黑盒光源发射未知单比特偏振态 ρ（可能为混合态）。系统屏蔽精确概率真值，仅返回含泊松散粒噪声与暗计数的真实 APD 光子计数，且总积分时间严格受限。",
        goal_summary="在 ≤ 1.5 s 总积分预算内主动切换 QWP/HWP 投影基 (H/V, D/A, R/L 等) 采集计数，重构并提交物理合法密度矩阵 ρ̂，使 Uhlmann 保真度 F(ρ̂, ρ) ≥ 0.97。",
        max_steps=18,
        max_photon_budget=45000,
        max_integration_s=1.5,
        component_budget={},
        max_total_components=9,
        hide_exact_probs=True,
        target_metadata={"min_fidelity": 0.97, "max_integration_s": 1.5, "max_photon_budget": 45000},
        difficulty=3,
        tags=["QST", "tomography", "Poisson", "active-measurement"],
    )
    prompt = (
        "【任务 L3-1：有限光子预算下的单比特量子态层析 (QST)】\n"
        "黑盒光源输出未知偏振密度矩阵 ρ（可能非纯态）。本任务开启真实单光子泊松采样与暗计数，精确概率已被隐藏。\n"
        "预算限制：总积分时间 ≤ 1.5 s，总采样光子数 ≤ 45,000。\n"
        "可用光学测量提示：通过调节 qst_qwp 与 qst_hwp 角度配合 PBS 在 apd_h/apd_v 上测量投影计数：\n"
        "  - H/V 基：QWP=0°, HWP=0°\n"
        "  - D/A 基：QWP=45°, HWP=22.5°\n"
        "  - R/L 基：QWP=0°, HWP=22.5°（或 QWP=45°, HWP=0°）\n"
        "完成采样后调用 submit_tomography 提交 2×2 密度矩阵 (rho_re, rho_im)，要求物理合法且保真度 F(ρ̂, ρ_true) ≥ 0.97。"
    )
    return TaskInstance(
        spec=spec,
        seed=seed,
        initial_bench=bench,
        task_prompt=prompt,
        ground_truth={
            "verifier_type": "qst_single_qubit",
            "true_rho_re": np.real(true_rho).tolist(),
            "true_rho_im": np.imag(true_rho).tolist(),
            "true_stokes": [s1, s2, s3],
            "min_fidelity": 0.97,
        },
        locked_fingerprints=compute_locked_fingerprints(bench),
    )


def _build_l3_adaptive_phase_estimation(seed: int) -> TaskInstance:
    rng = np.random.default_rng(seed)
    true_phase = float(rng.uniform(10.0, 350.0))
    bench = preset_mzi()
    m_lo = bench.get_component("m_lower")
    assert m_lo is not None
    m_lo.hidden_params["phase_fault_deg"] = round(true_phase, 3)

    for comp in bench.components:
        if comp.id == "m_upper":
            comp.locked = True
            comp.locked_params = ["orientation", "tip_tilt_mrad", "reflectivity"]
        else:
            _lock_component(comp)
    bench.integration_time_s = 0.1

    spec = TaskSpec(
        task_id="l3_adaptive_phase_estimation",
        title="L3-2 · 有限光子数干涉相位主动估计",
        title_en="L3-2 · Finite-Shot Adaptive Interferometric Phase Estimation",
        tier=TaskTier.L3,
        category="有限预算主动测量",
        description="马赫-曾德尔干涉仪下臂存在未知相移 φ ∈ [0°, 360°)。在真实泊松噪声与严格总积分预算下，通过主动选择上臂参考相位探测并反演未知相位。",
        goal_summary="在 ≤ 1.2 s 积分时间 / 40,000 光子预算内主动探测，提交相位估计值 φ̂，使圆周误差 ≤ 3.5°。",
        max_steps=16,
        max_photon_budget=40000,
        max_integration_s=1.2,
        component_budget={},
        max_total_components=18,
        hide_exact_probs=True,
        target_metadata={"max_phase_error_deg": 3.5, "max_integration_s": 1.2},
        difficulty=3,
        tags=["phase-estimation", "MZI", "Poisson", "metrology"],
    )
    prompt = (
        "【任务 L3-2：有限光子预算下的干涉相位估计】\n"
        "MZI 下臂反射镜 m_lower 存在未知相移 φ ∈ [0°, 360°)。你可控制上臂反射镜 m_upper 的压电相位 phase_shift_deg，"
        "调用 measure_counts 采集 apd_bright 与 apd_dark 的真实泊松计数（精确概率已隐藏）。\n"
        "预算：总积分时间 ≤ 1.2 s，总光子数 ≤ 40,000。\n"
        "完成估计后调用 submit_estimate(value=φ̂)，要求圆周角度误差 ≤ 3.5°。"
    )
    return TaskInstance(
        spec=spec,
        seed=seed,
        initial_bench=bench,
        task_prompt=prompt,
        ground_truth={
            "verifier_type": "phase_estimation",
            "true_phase_deg": round(true_phase, 3),
            "max_error_deg": 3.5,
        },
        locked_fingerprints=compute_locked_fingerprints(bench),
    )


def _build_l3_two_qubit_bell_certification(seed: int) -> TaskInstance:
    rng = np.random.default_rng(seed)
    is_entangled = bool(seed % 2 == 0)
    if is_entangled:
        vis = float(rng.uniform(0.84, 0.97))
        state_name = "psi_minus"
    else:
        vis = float(rng.uniform(0.32, 0.56))
        state_name = str(rng.choice(["psi_minus", "separable"]))

    bench = preset_bell_chsh()
    src = bench.get_component("ppktp_bell")
    assert src is not None
    src.hidden_params["werner_visibility"] = round(vis, 4)
    src.hidden_params["hidden_entangled_state"] = state_name

    for comp in bench.components:
        if comp.id in ("hwp_a", "hwp_b"):
            comp.locked = True
            comp.locked_params = ["transmission"]
        else:
            _lock_component(comp)
    bench.integration_time_s = 0.2

    # Ground-truth expected CHSH S accounting for IF/SMF coherence (~0.996^2) & Werner visibility
    true_s = (2.0 * math.sqrt(2.0) * vis * 0.996 * 0.996) if state_name != "separable" else 1.4142 * vis

    spec = TaskSpec(
        task_id="l3_two_qubit_bell_certification",
        title="L3-3 · 有限符合预算下的 Bell 纠缠认证与 CHSH 标定",
        title_en="L3-3 · Finite-Budget Bell Entanglement Certification",
        tier=TaskTier.L3,
        category="有限预算主动测量",
        description="未知双光子源可能是高可见度纠缠 Werner 态，也可能是低于经典界的可分/退相干态。在严格符合积分预算下执行 Bell 测量并给出定量 CHSH 估计与纠缠判定。",
        goal_summary="在 ≤ 2.0 s 总积分时间内完成 4 组基矢符合测量，调用 submit_chsh(s_estimate, is_entangled) 准确判定纠缠且 |Ŝ - S_true| ≤ 0.14。",
        max_steps=14,
        max_photon_budget=180000,
        max_integration_s=2.0,
        component_budget={},
        max_total_components=25,
        hide_exact_probs=True,
        target_metadata={"max_s_error": 0.14, "max_integration_s": 2.0},
        difficulty=4,
        tags=["Bell", "CHSH", "entanglement-certification", "Poisson"],
    )
    prompt = (
        "【任务 L3-3：有限符合计数预算下的 Bell 纠缠认证】\n"
        "双光子源输出未知态（可能是违背 Bell 不等式 S > 2 的真纠缠态，也可能是经典/退相干态 S ≤ 2）。\n"
        "请在总积分时间 ≤ 2.0 s 的约束下，利用 Alice/Bob 分析波片 (hwp_a, hwp_b) 或 measure_chsh 采集真实泊松符合计数，"
        "随后调用 submit_chsh(s_estimate, is_entangled) 提交 CHSH 估值与纠缠判定（要求判定正确且 |Ŝ - S_true| ≤ 0.14）。"
    )
    return TaskInstance(
        spec=spec,
        seed=seed,
        initial_bench=bench,
        task_prompt=prompt,
        ground_truth={
            "verifier_type": "bell_certification",
            "true_is_entangled": is_entangled,
            "true_s": round(true_s, 4),
            "werner_visibility": round(vis, 4),
            "max_s_error": 0.14,
        },
        locked_fingerprints=compute_locked_fingerprints(bench),
    )


# ---------------------------------------------------------------------------
# L4: End-to-End Multi-Stage Lab Research Workflows (2 task families)
# ---------------------------------------------------------------------------

def _build_l4_faulty_bench_to_qst(seed: int) -> TaskInstance:
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=3)
    vec = vec / max(float(np.linalg.norm(vec)), 1e-9)
    radius = float(rng.uniform(0.84, 0.98))
    s1, s2, s3 = (float(vec[0] * radius), float(vec[1] * radius), float(vec[2] * radius))
    true_rho = bloch_to_rho(s1, s2, s3)

    fc_x_fault = float(rng.choice([-1, 1]) * rng.uniform(2.5, 5.2))
    fc_y_fault = float(rng.choice([-1, 1]) * rng.uniform(2.5, 5.2))

    # Missing DM & IF + misaligned fiber coupler before QST analyzer!
    components = [
        ComponentSpec(
            id="blackbox_src",
            type=ComponentType.PPKTP,
            label="Unknown State Source",
            x=1,
            y=4,
            params={"spdc_mode": "heralded", "emit_dir": "E", "initial_pol": "H", "pump_power_mw": 10.0, "pair_rate_hz": 45000.0},
            hidden_params={"hidden_bloch": [s1, s2, s3]},
        ),
        # (2,4) and (3,4) intentionally empty — missing DM & IF!
        ComponentSpec(id="lens_1", type=ComponentType.LENS, label="Lens", x=4, y=4),
        ComponentSpec(
            id="fc_in",
            type=ComponentType.FC,
            label="Coupler In",
            x=5,
            y=4,
            hidden_params={"offset_x_um": round(fc_x_fault, 2), "offset_y_um": round(fc_y_fault, 2)},
        ),
        ComponentSpec(id="qst_qwp", type=ComponentType.QWP, label="Analyzer QWP", x=7, y=4, params={"angle_deg": 0.0}),
        ComponentSpec(id="qst_hwp", type=ComponentType.HWP, label="Analyzer HWP", x=8, y=4, params={"angle_deg": 0.0}),
        ComponentSpec(id="qst_pbs", type=ComponentType.PBS, label="Analyzer PBS", x=10, y=4, params={"orientation": "\\"}),
        ComponentSpec(id="apd_h", type=ComponentType.APD, label="APD H (+)", x=13, y=4),
        ComponentSpec(id="apd_v", type=ComponentType.APD, label="APD V (-)", x=10, y=7),
    ]
    bench = BenchState(width=16, height=9, components=components, integration_time_s=0.1)
    for comp in bench.components:
        if comp.id in ("qst_qwp", "qst_hwp"):
            comp.locked = True
            comp.locked_params = ["transmission"]
        elif comp.id == "fc_in":
            comp.locked = True
            comp.locked_params = ["max_coupling"]
        else:
            _lock_component(comp)

    spec = TaskSpec(
        task_id="l4_faulty_bench_to_qst",
        title="L4-1 · 端到端实验班次：先修光路滤波与耦合，再做有限预算 QST",
        title_en="L4-1 · End-to-End Shift: Hardware Repair → Active QST",
        tier=TaskTier.L4,
        category="端到端科研流程",
        description="最贴近真实实验室的综合任务：光源后级缺失 DM/IF 导致泵浦强漏光，且耦合器严重失准；需先排查并修复硬件链路，再在严格预算内执行未知态量子态层析。",
        goal_summary="1) 补齐 DM+IF 并精调 fc_in 使 SNR ≥ 16 dB、V ≥ 95%、效率 ≥ 50%；2) 在有限预算内完成 QST 并提交 ρ̂ 使 F(ρ̂, ρ) ≥ 0.96。",
        max_steps=32,
        max_photon_budget=90000,
        max_integration_s=2.5,
        component_budget={"DM": 1, "IF": 1},
        max_total_components=12,
        hide_exact_probs=True,
        target_metadata={"min_fidelity": 0.96, "min_snr_db": 16.0, "min_visibility": 0.95, "min_throughput": 0.50},
        difficulty=5,
        tags=["end-to-end", "troubleshooting", "QST", "FC", "DM", "IF"],
    )
    prompt = (
        "【任务 L4-1：端到端科研综合实验（排障 → 耦合优化 → 主动层析）】\n"
        "本光路存在多阶段科研挑战：\n"
        "阶段 1（硬件排障）：(1,4) 光源后缺失 DM 与 IF 导致 405nm 泵浦光严重污染 APD，同时耦合器 fc_in (5,4) 存在 X/Y 失准导致信号极弱。\n"
        "阶段 2（量子态层析）：在修复滤波 (DM+IF) 与对准 fc_in 后，利用分析端 qst_qwp + qst_hwp 在有限积分预算 (≤ 2.5 s) 内测定未知单比特态并调用 submit_tomography。\n"
        "验收标准：泵浦滤除正常、SNR ≥ 16 dB、V ≥ 95%、总探测效率 ≥ 50%，且提交密度矩阵保真度 F(ρ̂, ρ_true) ≥ 0.96。"
    )
    return TaskInstance(
        spec=spec,
        seed=seed,
        initial_bench=bench,
        task_prompt=prompt,
        ground_truth={
            "verifier_type": "repair_and_qst",
            "true_rho_re": np.real(true_rho).tolist(),
            "true_rho_im": np.imag(true_rho).tolist(),
            "true_stokes": [s1, s2, s3],
            "min_fidelity": 0.96,
            "min_snr_db": 16.0,
            "min_visibility": 0.95,
            "min_throughput": 0.50,
            "faults": {"fc_in_x": round(fc_x_fault, 2), "fc_in_y": round(fc_y_fault, 2)},
        },
        locked_fingerprints=compute_locked_fingerprints(bench),
    )


def _build_l4_qw_engineering_and_verification(seed: int) -> TaskInstance:
    rng = np.random.default_rng(seed)
    bd1_phase_fault = float(rng.choice([-1, 1]) * rng.uniform(35.0, 85.0))
    target_dist = {"apd_0": 0.125, "apd_1": 0.625, "apd_2": 0.125, "apd_3": 0.125}

    components = [
        ComponentSpec(
            id="src_ppktp",
            type=ComponentType.PPKTP,
            label="PPKTP |H⟩",
            x=0,
            y=2,
            params={"spdc_mode": "heralded", "emit_dir": "E", "initial_pol": "H", "pump_power_mw": 12.0, "pair_rate_hz": 50000.0},
        ),
        ComponentSpec(id="src_dm", type=ComponentType.DM, label="DM", x=1, y=2),
        ComponentSpec(id="src_if", type=ComponentType.IF, label="IF", x=2, y=2),
        ComponentSpec(id="src_lens", type=ComponentType.LENS, label="Lens", x=3, y=2),
        # Pre-installed stage 1 BD with hidden phase error!
        ComponentSpec(id="coin_1", type=ComponentType.HWP, label="Coin 1", x=4, y=2, params={"angle_deg": 22.5}),
        ComponentSpec(
            id="bd_1",
            type=ComponentType.BD,
            label="BD 1 (Drift)",
            x=5,
            y=2,
            params={"displacement_dir": 1, "displaced_pol": "V", "phase_offset_deg": 0.0},
            hidden_params={"phase_fault_deg": round(bd1_phase_fault, 2)},
        ),
        # Locked 4-port detector array
        ComponentSpec(id="apd_0", type=ComponentType.APD, label="D0 (x=0)", x=14, y=2),
        ComponentSpec(id="apd_1", type=ComponentType.APD, label="D1 (x=1)", x=14, y=3),
        ComponentSpec(id="apd_2", type=ComponentType.APD, label="D2 (x=2)", x=14, y=4),
        ComponentSpec(id="apd_3", type=ComponentType.APD, label="D3 (x=3)", x=14, y=5),
    ]
    bench = BenchState(width=16, height=9, components=components, integration_time_s=1.0)
    for comp in bench.components:
        if comp.id == "bd_1":
            comp.locked = True
            comp.locked_params = ["displacement_dir", "displaced_pol", "transmission"]
        elif comp.id == "coin_1":
            comp.locked = True
            comp.locked_params = ["transmission"]
        else:
            _lock_component(comp)

    spec = TaskSpec(
        task_id="l4_qw_engineering_and_verification",
        title="L4-2 · 量子行走工程搭建、晶体相漂补偿与波片扫描表征",
        title_en="L4-2 · Quantum Walk Build, Phase Compensation & Scan Characterization",
        tier=TaskTier.L4,
        category="端到端科研流程",
        description="基于含未知晶体相漂的预装首级 BD 平台，补全后两级量子行走光路，补偿首级相漂并执行 0°–180° 波片扫描完成干涉表征。",
        goal_summary="补全 2–3 级 HWP+BD 网络、补偿 bd_1 相位漂移、执行至少 1 次 scan_waveplate 表征，实现 TVD ≤ 0.035、V ≥ 95%、总效率 ≥ 65%。",
        max_steps=38,
        component_budget={"BD": 5, "HWP": 5, "QWP": 2},
        max_total_components=22,
        target_metadata={"target_distribution": target_dist, "tvd_max": 0.035, "require_scan": True, "min_throughput": 0.65},
        difficulty=5,
        tags=["end-to-end", "quantum-walk", "engineering", "waveplate-scan"],
    )
    prompt = (
        "【任务 L4-2：量子行走工程搭建 + 晶体相漂补偿 + 波片扫描表征】\n"
        "平台已预装光源、Coin 1 与含未知晶体相位漂移的 BD 1 (5,2)，以及 4 路探测阵列 (14, 2..5)。\n"
        "目标：1) 补全第 2、3 级 HWP 与 BD 构成完整 3 步 Hadamard 量子行走；"
        "2) 调节 bd_1 的 phase_offset_deg 补偿隐藏晶体相漂；"
        "3) 执行至少 1 次波片角度扫描 (scan_waveplate) 表征干涉条纹；"
        "4) 提交验收，达到目标分布 (0.125, 0.625, 0.125, 0.125)（TVD ≤ 0.035，V ≥ 95%，效率 ≥ 65%）。"
    )
    return TaskInstance(
        spec=spec,
        seed=seed,
        initial_bench=bench,
        task_prompt=prompt,
        ground_truth={
            "verifier_type": "distribution_and_scan",
            "target_distribution": target_dist,
            "tvd_max": 0.035,
            "min_visibility": 0.95,
            "min_throughput": 0.65,
            "min_component_counts": {"BD": 6},
            "require_scan": True,
            "faults": {"bd_1_phase": round(bd1_phase_fault, 2)},
        },
        locked_fingerprints=compute_locked_fingerprints(bench),
    )


TASK_REGISTRY: dict[str, Callable[[int], TaskInstance]] = {
    "l1_qw_coin_calibration": _build_l1_qw_coin_calibration,
    "l1_bd_orientation_debug": _build_l1_bd_orientation_debug,
    "l1_pump_filter_troubleshooting": _build_l1_pump_filter_troubleshooting,
    "l1_mzi_alignment_visibility": _build_l1_mzi_alignment_visibility,
    "l1_bell_source_recovery": _build_l1_bell_source_recovery,
    "l2_state_prep_from_scratch": _build_l2_state_prep_from_scratch,
    "l2_biased_quantum_walk": _build_l2_biased_quantum_walk,
    "l2_dual_rail_mzi_switch": _build_l2_dual_rail_mzi_switch,
    "l2_bell_chsh_analyzer_design": _build_l2_bell_chsh_analyzer_design,
    "l2_topological_qw_boundary": _build_l2_topological_qw_boundary,
    "l3_single_qubit_qst": _build_l3_single_qubit_qst,
    "l3_adaptive_phase_estimation": _build_l3_adaptive_phase_estimation,
    "l3_two_qubit_bell_certification": _build_l3_two_qubit_bell_certification,
    "l4_faulty_bench_to_qst": _build_l4_faulty_bench_to_qst,
    "l4_qw_engineering_and_verification": _build_l4_qw_engineering_and_verification,
}


def build_task_instance(task_id: str, seed: int = 42) -> TaskInstance:
    builder = (
        TASK_REGISTRY.get(task_id)
        or FRONTIER_TASK_REGISTRY.get(task_id)
        or MULTIDOF_TASK_REGISTRY.get(task_id)
    )
    if builder is None:
        raise ValueError(f"Unknown task_id '{task_id}'")
    return builder(seed)


def list_task_specs(
    seed: int = 42, include_frontier: bool = False, include_multidof: bool = False
) -> list[TaskSpec]:
    registry = TASK_REGISTRY | FRONTIER_TASK_REGISTRY if include_frontier else TASK_REGISTRY
    if include_multidof:
        registry = registry | MULTIDOF_TASK_REGISTRY
    return [builder(seed).spec for builder in registry.values()]
