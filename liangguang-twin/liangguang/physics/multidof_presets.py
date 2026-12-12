"""Ideal, editable multi-degree-of-freedom landmark optical circuits."""

from functools import partial

import numpy as np

from liangguang.core.types import BenchState, ComponentSpec


def optic(kind, x, y=4, id=None, z=0, **p):
    return ComponentSpec(
        id=id or f"{kind}-{x}-{y}-{z}", type=kind, x=x, y=y, z=z, params=p
    )


def source(x=0, y=4, **p):
    c = optic("PPKTP", x, y, id="s", **p)
    c.hidden_params["werner_visibility"] = 1.0
    return c


def pbs(x, y, id=None, orientation="/"):
    return optic(
        "PBS", x, y, id, orientation=orientation, t_h=1.0, t_v=0.0, transmission=1.0
    )


def hologram(x, y, labels, weights):
    return optic(
        "SLM",
        x,
        y,
        mode="superposition",
        superposition_weights={
            str(k): [float(w.real), float(w.imag)] for k, w in zip(labels, weights)
        },
        diffraction_efficiency=1,
        transmission=1,
    )


def franson(a=0, b=0, gate=None):
    cs = [
        source(
            3,
            3,
            spdc_mode="entangled",
            entangled_state="separable",
            time_bin_state="franson_pair",
        )
    ]
    for i, theta in enumerate((a, b)):

        def put(kind, n, **p):
            return optic(kind, 3 + (1 - i) * n, 3 + i * n, **p)

        if i:
            cs.append(put("HWP", 1, angle_deg=45, transmission=1))
        cs.extend(
            [
                put("EOM", 2, mode="time_pol", angle_deg=22.5, transmission=1),
                put(
                    "DELAY_LINE", 3, pol_selective="V", phase_deg=theta, transmission=1
                ),
                put("HWP", 4, angle_deg=22.5, transmission=1),
                pbs(3 + (1 - i) * 5, 3 + i * 5),
                put("APD", 6, id=f"{i}+", time_gate_bin=gate),
                optic(
                    "APD",
                    8 if i == 0 else 2,
                    2 if i == 0 else 8,
                    id=f"{i}-",
                    time_gate_bin=gate,
                ),
            ]
        )
    return cs


def qfp_bench(paired=False, depth=0.8288, full_step=True):
    cs = [
        source(
            4,
            4,
            spdc_mode="entangled" if paired else "heralded",
            freq_bin_state="bell_psi_plus" if paired else "single",
        )
    ]
    phases = {str(k): 180 for k in (range(1, 11) if full_step else [1])}
    for arm in range(1 + paired):

        def put(kind, n, **p):
            return optic(kind, 4 + n * (1 - arm), 4 + n * arm, **p)

        eom = dict(
            mode="rf_freq", rf_mod_depth_rad=depth, freq_cutoff=10, transmission=1
        )
        cs.extend(
            [
                put("EOM", 1, rf_phase_deg=90, **eom),
                put("PULSE_SHAPER", 2, spectral_phases_deg=phases, transmission=1),
                put("EOM", 3, rf_phase_deg=-90, **eom),
                put("WDM", 4, pass_bin=0, transmission=1),
                put("APD", 5, id=f"{arm}zero"),
                optic(
                    "APD", 8 if arm == 0 else 3, 3 if arm == 0 else 8, id=f"{arm}rest"
                ),
            ]
        )
    return cs


def hyper_bsm(bell="phi_plus"):
    cs = [
        source(
            16,
            12,
            spdc_mode="entangled",
            entangled_state=bell,
            idler_dir="W",
            time_bin_state="early_late_plus",
        )
    ]
    for sign, arm in [(1, "a"), (-1, "b")]:
        # Two local spin/time Bell analysers. The first PBS reads spin/time
        # parity. A time-controlled flip and delay erase the early/late label.
        orient = "/" if sign == 1 else chr(92)

        def put(kind, n, y, id=None, **p):
            return optic(kind, 16 + sign * n, y, id=id, **p)

        switch = dict(mode="time_pol", bin_angles_deg={"1": 45}, transmission=1)
        cs.extend(
            [put("EOM", 1, 12, **switch), pbs(16 + sign * 2, 12, orientation=orient)]
        )
        for path in range(2):

            def station(kind, step, id=None, **p):
                return put(kind, 2 + (1 - path) * step, 12 - path * step, id, **p)

            cs.extend(
                [
                    station("EOM", 1, **switch),
                    station(
                        "DELAY_LINE",
                        2,
                        pol_selective="V" if path else "H",
                        transmission=1,
                    ),
                    station("HWP", 3, angle_deg=22.5, transmission=1),
                ]
            )
            x, y = 16 + sign * (2 + (1 - path) * 4), 12 - path * 4
            cs.extend(
                [
                    pbs(x, y, orientation=orient),
                    station("APD", 5, arm + str(path) + "t"),
                    optic(
                        "APD", x + sign * path, y - (1 - path), arm + str(path) + "r"
                    ),
                ]
            )
    return cs


def spatial_walk(steps=2):
    cs = [source(y=0, waist_um=250)]  # Design waist for the 4 mm rail pitch.
    col = 1
    for stage in range(steps):
        for axis in ("H", "V"):
            for y in range(stage + 1 + (axis == "V")):
                cs.extend(
                    [
                        optic(
                            "HWP", col, y, angle_deg=22.5, span_z=True, transmission=1
                        ),
                        optic(
                            "BD",
                            col + 1,
                            y,
                            walkoff_axis=axis,
                            span_z=True,
                            transmission=1,
                        ),
                    ]
                )
            col += 2
    # Read out planes at staggered longitudinal positions (individual mounts).
    cs.extend(
        optic("APD", col + z, y, z=z) for y, z in np.ndindex(steps + 1, steps + 1)
    )
    return cs


def parity_sorter(ell=0):
    return [
        source(y=6, initial_l=ell),
        optic("QPLATE", 1, 6, q=0.5, delta_deg=180, transmission=1),
        optic("BS", 2, 6, transmission_loss=0),
        optic("DOVE", 4, 6, angle_deg=0, transmission=1),
        optic("MIRROR", 6, 6, reflectivity=1),
        optic("DOVE", 2, 4, angle_deg=90, transmission=1),
        optic("MIRROR", 2, 2, reflectivity=1),
        optic("BS", 6, 2, transmission_loss=0),
        optic("APD", 7, 2, id="even"),
        optic("APD", 6, 1, id="odd"),
    ]


def cglmp(a=0, b=0, k=0, m=0):
    j = np.arange(3)
    left = np.exp(2j * np.pi * j * (k + a / 2) / 3) / np.sqrt(3)
    right = np.exp(2j * np.pi * j * (-m + (1 - 2 * b) / 4) / 3) / np.sqrt(3)
    return [
        source(4, 4, spdc_mode="entangled", oam_entangled_d=3),
        hologram(5, 4, [-1, 0, 1], left),
        optic("SMF", 6, 4, transmission=1),
        optic("APD", 7, 4),
        hologram(4, 5, [1, 0, -1], right),
        optic("SMF", 4, 6, transmission=1),
        optic("APD", 4, 7),
    ]


def time_walk():
    return [
        source(),
        optic("EOM", 1, mode="time_pol", angle_deg=22.5, transmission=1),
        optic("DELAY_LINE", 2, pol_selective="V", loop_steps=6, transmission=1),
        optic("APD", 3),
    ]


def epr_bench():
    return [
        optic("SQUEEZER", 2, 2, squeeze_mode="two_mode", squeezing_db=6),
        optic(
            "HOMODYNE", 4, 2, id="alice", quantum_efficiency=1, electronic_noise_db=-120
        ),
        optic(
            "HOMODYNE", 2, 4, id="bob", quantum_efficiency=1, electronic_noise_db=-120
        ),
    ]


def teleportation_ff():
    return [
        source(
            2,
            4,
            spdc_mode="entangled",
            entangled_state="phi_plus",
            emit_dir="E",
            idler_dir="S",
            teleport_input_state="D",
        ),
        optic("HWP", 4, 4, id="bsm_hwp", angle_deg=22.5, transmission=1),
        pbs(6, 4, id="bsm_pbs", orientation="/"),
        optic("APD", 8, 4, id="bsm_h"),
        optic("APD", 6, 2, id="bsm_v"),
        optic("MIRROR", 2, 7, id="bob_fold", orientation="\\", reflectivity=1),
        optic(
            "DELAY_LINE",
            4,
            7,
            id="ff_buffer",
            pol_selective="all",
            delay_bins=0,
            delay_ps=0.0,
            delay_ns=75.0,
            phase_deg=0,
            transmission=1,
        ),
        optic(
            "EOM",
            6,
            7,
            id="ff_mod",
            mode="time_pol",
            angle_deg=0,
            electronic_latency_ns=50.0,
            switching_efficiency=1.0,
            trigger_error_prob=0.0,
            transmission=1,
        ),
        pbs(8, 7, id="bob_pbs", orientation="/"),
        optic("APD", 10, 7, id="bob_h"),
        optic("APD", 8, 5, id="bob_v"),
    ]


def entanglement_swapping_ff():
    return [
        source(
            2,
            4,
            spdc_mode="entangled",
            entangled_state="phi_plus",
            emit_dir="E",
            idler_dir="S",
        ),
        optic("HWP", 4, 4, id="swap_hwp", angle_deg=22.5, transmission=1),
        pbs(6, 4, id="swap_pbs", orientation="/"),
        optic("APD", 8, 4, id="swap_h"),
        optic("APD", 6, 2, id="swap_v"),
        optic("MIRROR", 2, 7, id="swap_fold", orientation="\\", reflectivity=1),
        optic(
            "DELAY_LINE",
            4,
            7,
            id="swap_buffer",
            pol_selective="all",
            delay_bins=0,
            delay_ps=0.0,
            delay_ns=75.0,
            phase_deg=0,
            transmission=1,
        ),
        optic(
            "EOM",
            6,
            7,
            id="swap_eom",
            mode="time_pol",
            angle_deg=0,
            electronic_latency_ns=50.0,
            switching_efficiency=1.0,
            trigger_error_prob=0.0,
            transmission=1,
        ),
        optic("APD", 9, 7, id="photon4"),
    ]


def nongaussian_cat_subtraction():
    return [
        optic(
            "SQUEEZER",
            2,
            4,
            id="opo",
            squeeze_mode="single",
            squeezing_db=4.78,
            squeeze_angle_deg=0.0,
            emit_dir="E",
        ),
        optic("BS", 6, 4, id="tap_bs", orientation="/", reflectivity=0.05, transmission_loss=0.0),
        optic(
            "APD",
            6,
            1,
            id="herald_pnrd",
            detector_mode="pnrd",
            herald_photons=1,
            quantum_efficiency=1.0,
            dark_count_hz=0.0,
        ),
        optic(
            "HOMODYNE",
            10,
            4,
            id="homodyne",
            quantum_efficiency=1.0,
            electronic_noise_db=-120,
            lo_phase_deg=0.0,
        ),
    ]


# Operator checks are design targets. Actual tolerances come from the local
# calibration record, not from a simulated count distribution.
_ALIGNMENT = {
    spatial_walk: [
        ("第 1 层 H-BD", "校准 250 μm 设计束腰，扫描首块半波片", "水平双轨", "间距 4 mm，Z=100 mm"),
        ("第 1 层 V-BD", "逐轨遮挡，检查跨层波片", "束轴高度", "100 / 104 mm"),
        ("第 2 层 H-BD", "逐层扫描窄条边缘", "三轨旁路", "两层均无遮挡，轨距 4 mm"),
        (
            "第 2 层 V-BD",
            "逐一接入九路 APD 并校正暗计数与效率",
            "分层概率",
            "100 / 104 / 108 mm，缺端、截光或偏离标定误差即停",
        ),
    ],
    franson: [
        ("泵同步", "共用泵触发和时间标记器时钟，测早晚脉冲间隔", "时钟匹配", "两臂介质群延迟均匹配一时隙"),
        ("相位锁定", "分别遮住长短臂，测偏振损耗与侧窗本底", "双臂对比度", "补偿失衡并记录门宽与抖动"),
        (
            "双端门控",
            "保留未筛事件，再对两臂同时选中央时隙",
            "联合概率与 CHSH",
            "分别报告零时差和双端后选择，不能宣称关闭后选择漏洞",
        ),
    ],
    cglmp: [
        ("反射式 SLM", "记录入射角、出射角、反射坐标和灰度相位表", "衍射级次", "中继光阑仅通过选定级次"),
        ("SMF 耦合", "逐一注入三个 LG 模并扫描两臂光纤", "串扰矩阵", "逐模标定收集效率"),
        (
            "四对基",
            "等曝光或按源通量校正后累加每对基的九项",
            "联合概率分母",
            "每对基九项和为 1，禁止逐设置归一",
        ),
    ],
    qfp_bench: [
        ("RF 同钟", "共用 RF 时钟，补偿电缆延迟并测 Vπ", "调制深度与相位", "0.8288 rad，+90° / −90°"),
        (
            "Waveshaper 标定",
            "匹配频箱间隔与整形器分辨率，扫描 WDM 通带",
            "频谱阶跃",
            "正频箱 1 至 10 施加 π 相位",
        ),
        (
            "双输入探测",
            "测量光纤插损并逐箱测泄漏，以相干参考恢复相位",
            "目标箱与桶计数",
            "分开报告 bin-1 和 0rest，桶计数不能恢复门相位",
        ),
    ],
    epr_bench: [
        ("真空标定", "遮住信号，平衡两路零拍并扣除电子噪声", "散粒噪声", "真空 1 SNU，和差判据真空基线 2"),
        (
            "LO 锁相",
            "锁定 OPO 泵浦与腔长，匹配 LO 模式并记录相位漂移",
            "同步正交波形",
            "同钟采集，检查相位锁定",
        ),
        ("交叉象限", "另测两臂相位 (0°,90°) 与 (90°,0°)", "交叉协方差", "同相扫描无法单独辨识 XP 与 PX"),
    ],
    parity_sorter: [
        ("奇偶分选", "校准 q 板延迟和两块道威棱镜相对角", "奇偶端串扰", "相对角 90°，输入 ℓ=0 转换后奇端亮"),
    ],
    time_walk: [
        ("六步行走", "同步 EOM 和延迟环，逐圈测损耗", "到达时隙", "分辨 0 至 6 时隙并核对总概率"),
    ],
    hyper_bsm: [
        (
            "偏振时间联合分析",
            "标定两臂开关窗口，逐一制备四种 Bell 态",
            "八端符合图",
            "四种符合模式可区分且逐态核对总质量",
        ),
    ],
    teleportation_ff: [
        (
            "延迟缓冲因果对准",
            "测量探测器+FPGA+普克尔盒总电学延迟，确保光纤缓冲大于电学延迟",
            "因果余量 Δt_buf",
            "75 ns 缓冲 ≥ 50 ns 电学延迟，欠时延对比组退化为 F = 0.50",
        ),
        (
            "四分支 Pauli 前馈验证",
            "依次输入 H/V/D/A/R/L 六基态并开启 2-bit 主动前馈，对比无前馈基线",
            "无条件平均保真度",
            "理想模型 F = 1.0 > 2/3 经典极限，四分支总成功率 100%",
        ),
    ],
    entanglement_swapping_ff: [
        (
            "纠缠交换 BSM 与前馈同步",
            "对齐两路独立 Bell 源到达时刻，标定中继 BSM 触发到光子 4 电光开关延迟",
            "因果余量与切换效率",
            "75 ns 光纤延迟覆盖 50 ns 电学响应",
        ),
        (
            "无条件纠缠态层析",
            "对所有四组 BSM 分支施加条件 Pauli 修正后执行外端 (1,4) 双光子层析",
            "无条件 Concurrence",
            "理想主动前馈 C = 1.0，无前馈或超延迟退化为 C = 0.0",
        ),
    ],
    nongaussian_cat_subtraction: [
        (
            "弱分束与预报暗计数标定",
            "标定 5% 弱分束比、PNRD 探测效率与预报窗口暗计数概率",
            "预报率与数分辨纯度",
            "单光子减法预报率约 1.52%，对比阈值 APD 混入多光子效应",
        ),
        (
            "零拍层析与 Wigner 负性重构",
            "保持输出总传输效率 η_out > 50%，多相位零拍重构二维 W(x,p) 分布",
            "原点 Wigner 值 W(0,0)",
            "理想无损 W(0,0) = −1/(2π) ≈ −0.1592，50% 损耗处归零",
        ),
    ],
}


def _instructions(circuit, cs):
    rows = _ALIGNMENT[circuit]
    detectors = [c.id for c in cs if c.type.value in ("APD", "HOMODYNE")]
    pairs = []
    if circuit is franson or circuit is cglmp:
        mid = len(detectors) // 2
        pairs = [[a, b] for a in detectors[:mid] for b in detectors[mid:]]
    return dict(
        landmark=circuit.__name__,
        checkpoints=[
            dict(
                order=i,
                module_id="analysis",
                title=title,
                injected_state="参考设置" if i == 1 else "上一级输出",
                action=action,
                observable=observable,
                target=target,
                tolerance="按本台标定不确定度验收",
                tolerance_basis="先记录仪器标定与重复测量误差，缺失时暂停验收",
            )
            for i, (title, action, observable, target) in enumerate(rows, 1)
        ],
        readouts=dict(
            groups={"读出端": detectors}, coincidence_pairs=pairs, targets=[r[2] + " · " + r[3] for r in rows]
        ),
    )


def landmark(circuit, title):
    cs = circuit()
    ids = [c.id for c in cs]
    protocol = dict(
        schema_version=1,
        **_instructions(circuit, cs),
        modules=[
            dict(id="preparation", label="态制备", members=ids[:1], order=0),
            dict(id="analysis", label=title, members=ids[1:], order=1),
        ],
        hardware_roles={key: "fixed" for key in ids},
        settings=[dict(id="reference", label=title, overrides={})],
    )

    def setting(key, label, devices):
        return dict(id=key, label=label, overrides={}, device_params=devices)

    if circuit is franson:
        delays = [c.id for c in cs if c.type.value == "DELAY_LINE"]
        for a, b in ((0, -45), (0, 45), (90, -45), (90, 45)):
            devices = {d: dict(phase_deg=theta) for d, theta in zip(delays, (a, b))}
            devices.update(
                {c.id: dict(time_gate_bin=1) for c in cs if c.type.value == "APD"}
            )
            protocol["settings"].append(
                setting(f"chsh_{a}_{b}", f"双端中央时隙 · {a}° / {b}°", devices)
            )
    elif circuit is cglmp:
        protocol["settings"] = []
        for a, b, k, m in np.ndindex(2, 2, 3, 3):
            devices = {
                c.id: dict(superposition_weights=c.params["superposition_weights"])
                for c in cglmp(a, b, k, m)
                if c.type.value == "SLM"
            }
            protocol["settings"].append(
                setting(f"a{a}_b{b}_k{k}_m{m}", f"A{a} B{b} · {k},{m}", devices)
            )
    elif circuit is hyper_bsm:
        protocol["settings"] = [
            setting(state, state, {"s": dict(entangled_state=state)})
            for state in ("phi_plus", "phi_minus", "psi_plus", "psi_minus")
        ]
    elif circuit is epr_bench:
        protocol["settings"] = [
            setting(
                f"lo_{phase}",
                f"本振 {phase}°",
                {k: dict(lo_phase_deg=phase) for k in ("alice", "bob")},
            )
            for phase in (0, 45, 90, 135)
        ]
    elif circuit is teleportation_ff:
        protocol["settings"] = [
            setting("on_time_D", "准时前馈 · |D⟩（75 ns ≥ 50 ns）", {"ff_buffer": dict(delay_ns=75.0), "s": dict(teleport_input_state="D")}),
            setting("on_time_R", "准时前馈 · |R⟩（75 ns ≥ 50 ns）", {"ff_buffer": dict(delay_ns=75.0), "s": dict(teleport_input_state="R")}),
            setting("late_ff_D", "超延迟对照 · |D⟩（20 ns < 50 ns）", {"ff_buffer": dict(delay_ns=20.0), "s": dict(teleport_input_state="D")}),
        ]
    elif circuit is entanglement_swapping_ff:
        protocol["settings"] = [
            setting("on_time_swap", "准时前馈（75 ns ≥ 50 ns）", {"swap_buffer": dict(delay_ns=75.0)}),
            setting("late_swap", "超延迟对照（20 ns < 50 ns）", {"swap_buffer": dict(delay_ns=20.0)}),
        ]
    elif circuit is nongaussian_cat_subtraction:
        protocol["settings"] = [
            setting("odd_cat_lossless", "单光子减法 · 无损奇猫态（η=1.0）", {"herald_pnrd": dict(herald_photons=1, detector_mode="pnrd"), "homodyne": dict(quantum_efficiency=1.0)}),
            setting("odd_cat_loss_30", "单光子减法 · 30% 损耗（η=0.70）", {"herald_pnrd": dict(herald_photons=1, detector_mode="pnrd"), "homodyne": dict(quantum_efficiency=0.70)}),
            setting("odd_cat_loss_50", "50% 损耗阈值对照（η=0.50）", {"herald_pnrd": dict(herald_photons=1, detector_mode="pnrd"), "homodyne": dict(quantum_efficiency=0.50)}),
            setting("even_cat_2sub", "双光子减法 · 偶猫态（k=2）", {"herald_pnrd": dict(herald_photons=2, detector_mode="pnrd"), "homodyne": dict(quantum_efficiency=1.0)}),
        ]
    metadata = dict(protocol=protocol)
    if circuit is teleportation_ff:
        metadata["feedforward"] = dict(
            rule_id="ff_teleportation",
            protocol="teleportation",
            trigger_detectors=["bsm_h", "bsm_v"],
            target_component_ids=["ff_mod"],
            electronic_latency_ns=50.0,
            fiber_buffer_delay_ns=75.0,
            switching_efficiency=1.0,
            trigger_error_prob=0.0,
            input_state="D",
            bell_state="phi_plus",
        )
    elif circuit is entanglement_swapping_ff:
        metadata["feedforward"] = dict(
            rule_id="ff_swapping",
            protocol="entanglement_swapping",
            trigger_detectors=["swap_h", "swap_v"],
            target_component_ids=["swap_eom"],
            electronic_latency_ns=50.0,
            fiber_buffer_delay_ns=75.0,
            switching_efficiency=1.0,
            trigger_error_prob=0.0,
            bell_state="phi_plus",
        )
    return BenchState(
        width=max(16, max(c.x for c in cs) + 2),
        height=max(9, max(c.y for c in cs) + 2),
        components=cs,
        graph_metadata=metadata,
    )


MULTIDOF_PRESETS = {}
for key, title, en, builder in (
    (
        "3d_2d_walk",
        "三维光路中的二维量子行走",
        "Two-dimensional spatial quantum walk",
        spatial_walk,
    ),
    (
        "oam_parity_sorter",
        "自旋轨道转换与道威棱镜奇偶分选",
        "Spin-orbit parity sorter",
        parity_sorter,
    ),
    (
        "oam_entanglement_cglmp",
        "三维轨道角动量纠缠与 CGLMP 投影",
        "Qutrit OAM CGLMP analyzers",
        cglmp,
    ),
    (
        "franson_time_bin",
        "Franson 时间箱纠缠干涉",
        "Franson time-bin interferometer",
        franson,
    ),
    (
        "time_multiplexed_walk",
        "六步时间复用量子行走",
        "Time-multiplexed quantum walk",
        time_walk,
    ),
    ("qfp_freq_hadamard", "频率箱 Hadamard 门", "Frequency-bin Hadamard", qfp_bench),
    (
        "hyperentangled_bsm",
        "偏振与时间箱超纠缠 Bell 态分析",
        "Hyperentangled Bell analyzer",
        hyper_bsm,
    ),
    (
        "cv_epr_squeezed",
        "双模压缩 EPR 与零拍测量",
        "Gaussian EPR homodyne tomography",
        epr_bench,
    ),
    (
        "teleportation_ff",
        "主动前馈量子隐形传态",
        "Active feed-forward quantum teleportation",
        teleportation_ff,
    ),
    (
        "entanglement_swapping_ff",
        "主动前馈四光子纠缠交换",
        "Active feed-forward entanglement swapping",
        entanglement_swapping_ff,
    ),
    (
        "nongaussian_cat_subtraction",
        "非高斯光子减法薛定谔猫态",
        "Heralded photon-subtracted cat state",
        nongaussian_cat_subtraction,
    ),
):
    key = "dof_" + key
    MULTIDOF_PRESETS[key] = dict(
        id=key,
        name=title,
        name_en=en,
        description=title,
        builder=partial(landmark, builder, title),
    )
