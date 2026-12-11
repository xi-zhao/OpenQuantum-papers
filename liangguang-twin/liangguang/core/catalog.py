"""Authoritative equipment catalog for the core and multi-DOF laboratory optics."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from liangguang.core.types import ComponentType


class ParamSchema(BaseModel):
    name: str
    label: str
    label_en: str
    kind: str  # "float" | "int" | "enum" | "bool"
    default: Any
    min_val: float | None = None
    max_val: float | None = None
    step: float | None = None
    unit: str = ""
    options: list[str] = Field(default_factory=list)
    description: str = ""


class ComponentMeta(BaseModel):
    type: ComponentType
    name_zh: str
    name_en: str
    category: str  # "source_filter" | "polarization_interferometry" | "beam_coupling" | "detection"
    category_zh: str
    short_desc: str
    physics_note: str
    default_params: dict[str, Any]
    param_schemas: list[ParamSchema]
    tier: Literal["core_13", "multi_dof"] = "core_13"
    dof_tags: list[str] = Field(default_factory=list)
    insertion_loss_db: float = 0.05


COMPONENT_CATALOG: dict[ComponentType, ComponentMeta] = {
    ComponentType.PPKTP: ComponentMeta(
        type=ComponentType.PPKTP,
        name_zh="PPKTP 非线性晶体",
        name_en="PPKTP Nonlinear Crystal",
        category="source_filter",
        category_zh="光源与滤波",
        short_desc="通过 II 型自发参量下转换 (Type-II SPDC) 产生偏振纠缠光子对或预报单光子。",
        physics_note="405 nm 泵浦光经周期极化 KTP 晶体产生 810 nm 正交偏振光子对，支持预报单光子 (heralded) 与双光子纠缠态 (entangled) 两种工作模式。",
        default_params={
            "spdc_mode": "heralded",  # "heralded" | "entangled"
            "emit_dir": "E",
            "idler_dir": "S",
            "pump_power_mw": 10.0,
            "pair_rate_hz": 50000.0,
            "initial_pol": "H",  # "H" | "V" | "D" | "A" | "R" | "L"
            "entangled_state": "psi_minus",  # "psi_minus" | "psi_plus" | "phi_plus" | "phi_minus" | "separable"
            "crystal_temp_c": 25.0,
            "target_temp_c": 25.0,
            "pump_leakage_hz": 45000.0,
        },
        param_schemas=[
            ParamSchema(
                name="spdc_mode",
                label="SPDC 模式",
                label_en="SPDC Mode",
                kind="enum",
                default="heralded",
                options=["heralded", "entangled"],
                description="预报单光子模式或双光子偏振纠缠模式",
            ),
            ParamSchema(
                name="emit_dir",
                label="信号光出射方向",
                label_en="Signal Direction",
                kind="enum",
                default="E",
                options=["E", "S", "W", "N"],
            ),
            ParamSchema(
                name="idler_dir",
                label="闲频光出射方向",
                label_en="Idler Direction",
                kind="enum",
                default="S",
                options=["E", "S", "W", "N"],
            ),
            ParamSchema(
                name="initial_pol",
                label="初始偏振",
                label_en="Initial Polarization",
                kind="enum",
                default="H",
                options=["H", "V", "D", "A", "R", "L"],
            ),
            ParamSchema(
                name="nonmax_angle_deg", label="施密特混合角", label_en="Schmidt mixing angle",
                kind="float", default=45.0, min_val=0, max_val=90, step=0.01, unit="°",
                description="非最大纠缠纯态的振幅 cos(θ)、sin(θ)。",
            ),
            ParamSchema(
                name="entangled_state",
                label="双光子目标态",
                label_en="Two-Photon State",
                kind="enum",
                default="psi_minus",
                options=["psi_minus", "psi_plus", "phi_plus", "phi_minus", "separable"],
            ),
            ParamSchema(
                name="crystal_temp_c",
                label="晶体温控",
                label_en="Crystal Temp",
                kind="float",
                default=25.0,
                min_val=20.0,
                max_val=35.0,
                step=0.1,
                unit="°C",
                description="准相位匹配温度（失谐会引入相对相位与退相干）",
            ),
            ParamSchema(
                name="pump_power_mw",
                label="泵浦功率",
                label_en="Pump Power",
                kind="float",
                default=10.0,
                min_val=1.0,
                max_val=50.0,
                step=0.5,
                unit="mW",
            ),
        ],
        insertion_loss_db=0.0,
    ),
    ComponentType.DM: ComponentMeta(
        type=ComponentType.DM,
        name_zh="Dichroic Mirror（二向色镜）",
        name_en="Dichroic Mirror (405/810 nm)",
        category="source_filter",
        category_zh="光源与滤波",
        short_desc="根据波长选择性反射或透射光束（反射 405 nm 泵浦光，透射 810 nm 光子对）。",
        physics_note="在 810 nm 波段透过率 >98%，对 405 nm 泵浦光提供 >35 dB 抑制；缺失将导致泵浦光直入探测器。",
        default_params={
            "orientation": "/",  # "/" | "\\"
            "cutoff_nm": 550.0,
            "pump_rejection_db": 38.0,
            "transmission_810": 0.985,
        },
        param_schemas=[
            ParamSchema(
                name="orientation",
                label="镜面朝向",
                label_en="Orientation",
                kind="enum",
                default="/",
                options=["/", "\\"],
            ),
            ParamSchema(
                name="cutoff_nm",
                label="截止波长",
                label_en="Cutoff Wavelength",
                kind="float",
                default=550.0,
                min_val=450.0,
                max_val=750.0,
                step=10.0,
                unit="nm",
            ),
        ],
        insertion_loss_db=0.06,
    ),
    ComponentType.IF: ComponentMeta(
        type=ComponentType.IF,
        name_zh="IF（滤波片）",
        name_en="Interference Filter (810 nm)",
        category="source_filter",
        category_zh="光源与滤波",
        short_desc="对光源输出进行窄带滤波，抑制背景杂散光并提升光子干涉可见度。",
        physics_note="窄带中心波长 810 nm、FWHM 3 nm，显著拉长光子相干长度并滤除残余荧光与泵浦杂光。",
        default_params={
            "center_nm": 810.0,
            "fwhm_nm": 3.0,
            "aoi_deg": 0.0,
            "peak_transmission": 0.96,
        },
        param_schemas=[
            ParamSchema(
                name="center_nm",
                label="中心波长",
                label_en="Center Wavelength",
                kind="float",
                default=810.0,
                min_val=780.0,
                max_val=840.0,
                step=1.0,
                unit="nm",
            ),
            ParamSchema(
                name="fwhm_nm",
                label="带宽 FWHM",
                label_en="Bandwidth FWHM",
                kind="float",
                default=3.0,
                min_val=1.0,
                max_val=20.0,
                step=0.5,
                unit="nm",
            ),
            ParamSchema(
                name="aoi_deg",
                label="入射倾斜角 AOI",
                label_en="Tilt Angle (AOI)",
                kind="float",
                default=0.0,
                min_val=0.0,
                max_val=20.0,
                step=0.5,
                unit="°",
                description="微调滤波片入射倾角可蓝移通带：λ(θ)=λ₀√(1−sin²θ/n_eff²)",
            ),
        ],
        insertion_loss_db=0.18,
    ),
    ComponentType.BD: ComponentMeta(
        type=ComponentType.BD,
        name_zh="BD（位移器）",
        name_en="Beam Displacer (Calcite / YVO₄)",
        category="polarization_interferometry",
        category_zh="偏振与干涉操控",
        short_desc="分离和组合不同偏振的空间模式（H 透射直行，V 空间平移），构建高稳定性干涉网络。",
        physics_note="冰洲石/YVO₄ 双折射晶体使寻常光 |H⟩ 直行、非常光 |V⟩ 发生横向走离平移 ±1 格，支持多步光子量子行走与相位稳定干涉。",
        default_params={
            "displacement_dir": 1,  # +1 (down/right relative) or -1 (up/left relative)
            "displaced_pol": "V",  # "V" | "H"
            "phase_offset_deg": 0.0,
            "pitch_tilt_mrad": 0.0,
            "walkoff_mm": 4.0,
            "material": "Calcite",
            "mode_visibility": 1.0,
            "transmission": 0.985,
        },
        param_schemas=[
            ParamSchema(
                name="displacement_dir",
                label="走离平移方向",
                label_en="Displacement Dir",
                kind="enum",
                default=1,
                options=["1", "-1"],
                description="+1 向下（+y）平移，-1 向上（-y）平移",
            ),
            ParamSchema(
                name="displaced_pol",
                label="平移偏振分量",
                label_en="Displaced Pol",
                kind="enum",
                default="V",
                options=["V", "H"],
            ),
            ParamSchema(
                name="phase_offset_deg",
                label="晶体相位补偿",
                label_en="Phase Offset",
                kind="float",
                default=0.0,
                min_val=-180.0,
                max_val=180.0,
                step=1.0,
                unit="°",
            ),
            ParamSchema(
                name="pitch_tilt_mrad",
                label="俯仰微调倾角",
                label_en="Pitch Tilt",
                kind="float",
                default=0.0,
                min_val=-5.0,
                max_val=5.0,
                step=0.05,
                unit="mrad",
                description="实验室通过微调 BD 俯仰倾角精细调节 e/o 光相对相位（~42°/mrad @ 4mm 冰洲石）",
            ),
            ParamSchema(
                name="walkoff_mm",
                label="光束走离间距",
                label_en="Walk-off Spacing",
                kind="float",
                default=4.0,
                min_val=1.5,
                max_val=6.0,
                step=0.5,
                unit="mm",
                description="4.0 mm 走离对应约 37.7 mm 长冰洲石或 39.6 mm 长 YVO₄ 晶体",
            ),
            ParamSchema(
                name="mode_visibility",
                label="单级模式可见度",
                label_en="Mode Visibility",
                kind="float",
                default=1.0,
                min_val=0.85,
                max_val=1.0,
                step=0.002,
                description="考虑晶体平行度与高斯光斑重叠（实验台典型值 0.994–0.9995）",
            ),
        ],
        insertion_loss_db=0.06,
    ),
    ComponentType.HWP: ComponentMeta(
        type=ComponentType.HWP,
        name_zh="HWP（半波片）",
        name_en="Half-Wave Plate (λ/2)",
        category="polarization_interferometry",
        category_zh="偏振与干涉操控",
        short_desc="调节光子偏振，实现偏振旋转和所需的单比特量子门操作（如 Hadamard / Pauli-X）。",
        physics_note="Jones 矩阵 J_HWP(θ) = [[cos 2θ, sin 2θ], [sin 2θ, -cos 2θ]]；θ=22.5° 实现 Hadamard 门，θ=45° 实现 H↔V 翻转。",
        default_params={
            "angle_deg": 0.0,
            "zero_offset_deg": 0.0,
            "retardance_err_deg": 0.0,
            "tilt_deg": 0.0,
            "transmission": 0.992,
        },
        param_schemas=[
            ParamSchema(
                name="angle_deg",
                label="快轴角度 θ",
                label_en="Fast-Axis Angle θ",
                kind="float",
                default=0.0,
                min_val=0.0,
                max_val=180.0,
                step=0.5,
                unit="°",
            ),
            ParamSchema(
                name="zero_offset_deg",
                label="零点标定偏置",
                label_en="Zero Offset",
                kind="float",
                default=0.0,
                min_val=-5.0,
                max_val=5.0,
                step=0.1,
                unit="°",
            ),
            ParamSchema(
                name="retardance_err_deg",
                label="延迟量偏差 δΓ",
                label_en="Retardance Error",
                kind="float",
                default=0.0,
                min_val=-10.0,
                max_val=10.0,
                step=0.2,
                unit="°",
                description="真实零级半波片在 810 nm 处的相位延迟制造误差（典型 ±1°–2°）",
            ),
            ParamSchema(
                name="tilt_deg",
                label="波片倾斜角",
                label_en="Mount Tilt",
                kind="float",
                default=0.0,
                min_val=-10.0,
                max_val=10.0,
                step=0.5,
                unit="°",
            ),
        ],
        insertion_loss_db=0.03,
    ),
    ComponentType.QWP: ComponentMeta(
        type=ComponentType.QWP,
        name_zh="QWP（四分之一波片）",
        name_en="Quarter-Wave Plate (λ/4)",
        category="polarization_interferometry",
        category_zh="偏振与干涉操控",
        short_desc="调节偏振态及相对相位，实现线偏振与圆/椭圆偏振之间的变换。",
        physics_note="在快慢轴间引入 π/2 相位差；配合 HWP 可实现 Bloch 球上任意 SU(2) 单比特变换与量子态层析。",
        default_params={
            "angle_deg": 0.0,
            "zero_offset_deg": 0.0,
            "retardance_err_deg": 0.0,
            "tilt_deg": 0.0,
            "transmission": 0.992,
        },
        param_schemas=[
            ParamSchema(
                name="angle_deg",
                label="快轴角度 θ",
                label_en="Fast-Axis Angle θ",
                kind="float",
                default=0.0,
                min_val=0.0,
                max_val=180.0,
                step=0.5,
                unit="°",
            ),
            ParamSchema(
                name="zero_offset_deg",
                label="零点标定偏置",
                label_en="Zero Offset",
                kind="float",
                default=0.0,
                min_val=-5.0,
                max_val=5.0,
                step=0.1,
                unit="°",
            ),
            ParamSchema(
                name="retardance_err_deg",
                label="延迟量偏差 δΓ",
                label_en="Retardance Error",
                kind="float",
                default=0.0,
                min_val=-10.0,
                max_val=10.0,
                step=0.2,
                unit="°",
            ),
        ],
        insertion_loss_db=0.03,
    ),
    ComponentType.PBS: ComponentMeta(
        type=ComponentType.PBS,
        name_zh="PBS（偏振分束器）",
        name_en="Polarizing Beam Splitter",
        category="polarization_interferometry",
        category_zh="偏振与干涉操控",
        short_desc="分离不同偏振分量（透射 |H⟩，反射 |V⟩），辅助偏振分析与投影测量。",
        physics_note="透射水平偏振 |H⟩、90° 反射竖直偏振 |V⟩，典型消光比 1000:1。",
        default_params={
            "orientation": "/",  # "/" or "\\"
            "extinction_ratio": 1000.0,
            "transmission": 0.985,
        },
        param_schemas=[
            ParamSchema(
                name="orientation",
                label="分光面方向",
                label_en="Split Plane",
                kind="enum",
                default="/",
                options=["/", "\\"],
            ),
        ],
        insertion_loss_db=0.06,
    ),
    ComponentType.BS: ComponentMeta(
        type=ComponentType.BS,
        name_zh="BS（分束器）",
        name_en="Non-Polarizing Beam Splitter",
        category="polarization_interferometry",
        category_zh="偏振与干涉操控",
        short_desc="将光子分成透射和反射两个空间模式，构建马赫-曾德尔等路径干涉结构。",
        physics_note="标准幺正分束器：t = √(1-R), r = i√R，透射与反射间存在 π/2 相移。",
        default_params={
            "orientation": "/",  # "/" or "\\"
            "reflectivity": 0.5,
            "transmission_loss": 0.01,
        },
        param_schemas=[
            ParamSchema(
                name="orientation",
                label="分光面方向",
                label_en="Split Plane",
                kind="enum",
                default="/",
                options=["/", "\\"],
            ),
            ParamSchema(
                name="reflectivity",
                label="反射率 R",
                label_en="Reflectivity R",
                kind="float",
                default=0.5,
                min_val=0.05,
                max_val=0.95,
                step=0.05,
            ),
        ],
        insertion_loss_db=0.04,
    ),
    ComponentType.MIRROR: ComponentMeta(
        type=ComponentType.MIRROR,
        name_zh="Mirror（反射镜）",
        name_en="High-Reflectivity Mirror",
        category="beam_coupling",
        category_zh="光束传输与耦合",
        short_desc="改变光束传播方向，调整和折叠自由空间光路。",
        physics_note="45° 高反介质膜反射镜；镜架俯仰/偏摆失调 (tip_tilt_mrad) 会导致下游模式失配与光路跑偏。",
        default_params={
            "orientation": "/",  # "/" or "\\"
            "tip_tilt_mrad": 0.0,
            "yaw_tilt_mrad": 0.0,
            "phase_shift_deg": 0.0,
            "stage_offset_mm": 0.0,
            "piezo_nm": 0.0,
            "reflectivity": 0.995,
        },
        param_schemas=[
            ParamSchema(
                name="orientation",
                label="反射面方向",
                label_en="Mirror Plane",
                kind="enum",
                default="/",
                options=["/", "\\"],
            ),
            ParamSchema(
                name="tip_tilt_mrad",
                label="俯仰微调 (Pitch)",
                label_en="Pitch Tilt",
                kind="float",
                default=0.0,
                min_val=-10.0,
                max_val=10.0,
                step=0.1,
                unit="mrad",
            ),
            ParamSchema(
                name="yaw_tilt_mrad",
                label="偏摆微调 (Yaw)",
                label_en="Yaw Tilt",
                kind="float",
                default=0.0,
                min_val=-10.0,
                max_val=10.0,
                step=0.1,
                unit="mrad",
            ),
            ParamSchema(
                name="phase_shift_deg",
                label="压电相位补偿",
                label_en="Piezo Phase",
                kind="float",
                default=0.0,
                min_val=-180.0,
                max_val=180.0,
                step=1.0,
                unit="°",
            ),
            ParamSchema(
                name="stage_offset_mm", label="镜台平移 (mm)", label_en="Translation (mm)",
                kind="float", default=0.0, min_val=-25.0, max_val=25.0, step=0.001,
            ),
            ParamSchema(
                name="piezo_nm",
                label="PZT 纳米微位移",
                label_en="Piezo Travel",
                kind="float",
                default=0.0,
                min_val=-500.0,
                max_val=500.0,
                step=5.0,
                unit="nm",
                description="45° 镜面 PZT 位移 Δz 对应光程相位 Δφ ≈ 0.629°/nm (@810 nm)",
            ),
        ],
        insertion_loss_db=0.02,
    ),
    ComponentType.LENS: ComponentMeta(
        type=ComponentType.LENS,
        name_zh="Lens（透镜）",
        name_en="Mode-Matching Lens",
        category="beam_coupling",
        category_zh="光束传输与耦合",
        short_desc="对光束进行聚焦或准直，匹配晶体束腰与光纤耦合数值孔径。",
        physics_note="优化自由空间高斯光束束腰与光纤耦合器数值孔径 (NA) 匹配，提升耦合效率。",
        default_params={
            "focal_length_mm": 100.0,
            "axial_offset_mm": 0.0,
            "decenter_um": 0.0,
            "transmission": 0.99,
        },
        param_schemas=[
            ParamSchema(
                name="focal_length_mm",
                label="焦距 f",
                label_en="Focal Length",
                kind="float",
                default=100.0,
                min_val=25.0,
                max_val=300.0,
                step=5.0,
                unit="mm",
            ),
            ParamSchema(
                name="axial_offset_mm",
                label="轴向焦面微调",
                label_en="Axial Offset",
                kind="float",
                default=0.0,
                min_val=-20.0,
                max_val=20.0,
                step=0.5,
                unit="mm",
            ),
            ParamSchema(
                name="decenter_um",
                label="横向偏心误差",
                label_en="Transverse Decenter",
                kind="float",
                default=0.0,
                min_val=-500.0,
                max_val=500.0,
                step=10.0,
                unit="μm",
            ),
        ],
        insertion_loss_db=0.04,
    ),
    ComponentType.FC: ComponentMeta(
        type=ComponentType.FC,
        name_zh="Fiber Coupler（光纤耦合器）",
        name_en="Free-Space Fiber Coupler",
        category="beam_coupling",
        category_zh="光束传输与耦合",
        short_desc="将自由空间光束耦合进入光纤或探测光路。",
        physics_note="对准精度对耦合效率高度敏感：横向偏移与入射角失调按高斯模重叠积分指数衰减。",
        default_params={
            "align_x_um": 0.0,
            "align_y_um": 0.0,
            "align_tilt_mrad": 0.0,
            "max_coupling": 0.92,
        },
        param_schemas=[
            ParamSchema(
                name="align_x_um",
                label="X 轴微调",
                label_en="X Alignment",
                kind="float",
                default=0.0,
                min_val=-10.0,
                max_val=10.0,
                step=0.2,
                unit="μm",
            ),
            ParamSchema(
                name="align_y_um",
                label="Y 轴微调",
                label_en="Y Alignment",
                kind="float",
                default=0.0,
                min_val=-10.0,
                max_val=10.0,
                step=0.2,
                unit="μm",
            ),
            ParamSchema(
                name="align_tilt_mrad",
                label="俯仰耦合微调",
                label_en="Tilt Adjust",
                kind="float",
                default=0.0,
                min_val=-5.0,
                max_val=5.0,
                step=0.1,
                unit="mrad",
            ),
        ],
        insertion_loss_db=0.36,
    ),
    ComponentType.SMF: ComponentMeta(
        type=ComponentType.SMF,
        name_zh="SMF（单模光纤）",
        name_en="Single-Mode Fiber (780HP)",
        category="beam_coupling",
        category_zh="光束传输与耦合",
        short_desc="对光束进行空间模式筛选，使光子耦合至基模，滤除高阶空间模式并实现稳定传输。",
        physics_note="空间滤波恢复干涉可见度；但光纤弯曲双折射会引入偏振旋转，需配合光纤偏振控制器 (PC) 补偿。",
        default_params={
            "pc_comp_deg": 0.0,
            "pc_phase_deg": 0.0,
            "transmission": 0.94,
        },
        param_schemas=[
            ParamSchema(
                name="pc_comp_deg",
                label="偏振控制器旋转补偿",
                label_en="PC Rotation Comp",
                kind="float",
                default=0.0,
                min_val=-180.0,
                max_val=180.0,
                step=1.0,
                unit="°",
            ),
            ParamSchema(
                name="pc_phase_deg",
                label="偏振控制器相位补偿",
                label_en="PC Phase Comp",
                kind="float",
                default=0.0,
                min_val=-180.0,
                max_val=180.0,
                step=1.0,
                unit="°",
            ),
        ],
        insertion_loss_db=0.27,
    ),
    ComponentType.APD: ComponentMeta(
        type=ComponentType.APD,
        name_zh="APD（雪崩光电二极管）",
        name_en="Avalanche Photodiode (SPCM)",
        category="detection",
        category_zh="单光子探测",
        short_desc="单光子探测，记录各输出空间/偏振模式的光子计数与符合计数。",
        physics_note="810 nm 硅雪崩单光子探测器：量子效率 ~65%，暗计数 ~150 cps，死时间 ~50 ns，符合泊松单光子计数统计。",
        default_params={
            "quantum_efficiency": 0.65,
            "dark_count_hz": 150.0,
            "dead_time_ns": 50.0,
            "arm": "auto",  # "auto" | "signal" | "idler"
        },
        param_schemas=[
            ParamSchema(
                name="quantum_efficiency",
                label="量子效率 η",
                label_en="Quantum Efficiency",
                kind="float",
                default=0.65,
                min_val=0.1,
                max_val=0.95,
                step=0.05,
            ),
            ParamSchema(
                name="dark_count_hz",
                label="暗计数率",
                label_en="Dark Count Rate",
                kind="float",
                default=150.0,
                min_val=10.0,
                max_val=2000.0,
                step=10.0,
                unit="cps",
            ),
        ],
        insertion_loss_db=0.0,
    ),
}


CORE_EQUIPMENT_TYPES = tuple(COMPONENT_CATALOG)
# Freeze the historical inventory specification before extending the public catalog.
CORE_INVENTORY_DEFAULTS = {t: dict(m.default_params) for t, m in COMPONENT_CATALOG.items()}

SOURCE_MODE_DEFAULTS = dict(
    initial_l=0,
    initial_p=0,
    initial_time_bin=0,
    initial_freq_bin=0,
    oam_entangled_d=1,
    oam_pump_l=0,
    oam_state="single",
    time_bin_state="single",
    time_bin_phase_deg=0.0,
    freq_bin_state="single",
    freq_bin_phase_deg=0.0,
    freq_comb_d=2,
)

_DEVICES = {
    "QPLATE": (
        "液晶 q 板",
        "Liquid-crystal q-plate",
        ["pol", "oam"],
        dict(q=0.5, delta_deg=180.0, alpha0_deg=0.0, transmission=0.96),
    ),
    "SLM": (
        "空间光调制器",
        "Spatial light modulator",
        ["oam", "radial"],
        dict(
            mode="spp",
            delta_l=1,
            delta_p=0,
            target_l=0,
            superposition_weights={},
            diffraction_efficiency=0.85,
            transmission=0.96,
        ),
    ),
    "DOVE": ("道威棱镜", "Dove prism", ["oam"], dict(angle_deg=0.0, transmission=0.98, preserve_pol=True)),
    "OAM_SORTER": (
        "轨道角动量分选器",
        "OAM mode demultiplexer",
        ["oam", "path_2d"],
        dict(pass_l=0, orientation="/", crosstalk=0.0, transmission=0.92, mode_map={}),
    ),
    "DELAY_LINE": (
        "光学延迟线",
        "Optical delay line",
        ["pol", "time"],
        dict(
            delay_bins=1, delay_ps=1000.0, phase_deg=0.0, pol_selective="all", loss_db=0.1, transmission=0.977
        ),
    ),
    "EOM": (
        "电光调制器",
        "Electro-optic modulator",
        ["pol", "time", "freq"],
        dict(
            mode="time_phase",
            phase_deg=0.0,
            angle_deg=0.0,
            bin_phases_deg={},
            bin_angles_deg={},
            rf_mod_depth_rad=0.8288,
            rf_phase_deg=0.0,
            harmonic=1,
            freq_cutoff=10,
            transmission=0.95,
        ),
    ),
    "PULSE_SHAPER": (
        "可编程脉冲整形器",
        "Programmable spectral pulse shaper",
        ["freq"],
        dict(spectral_phases_deg={}, spectral_attenuation_db={}, bin_spacing_ghz=25.0, transmission=0.90),
    ),
    "WDM": (
        "波分复用器",
        "Wavelength division multiplexer",
        ["freq", "path_2d"],
        dict(pass_bin=0, orientation="/", crosstalk=0.0, transmission=0.95),
    ),
    "SQUEEZER": (
        "光学参量压缩源",
        "Optical parametric squeezer",
        ["gaussian"],
        dict(
            squeeze_mode="two_mode",
            squeezing_db=6.0,
            squeeze_angle_deg=0.0,
            displacement_re=0.0,
            displacement_im=0.0,
            thermal_n=0.0,
            emit_dir="E",
            idler_dir="S",
        ),
    ),
    "HOMODYNE": (
        "平衡零拍探测器",
        "Balanced homodyne detector",
        ["gaussian"],
        dict(
            lo_phase_deg=0.0, quantum_efficiency=0.92, electronic_noise_db=-18.0, n_samples=2000, arm="auto"
        ),
    ),
}
MULTIDOF_EQUIPMENT_TYPES = tuple(map(ComponentType, _DEVICES))

_DEVICE_PHYSICS = {
    "QPLATE": "液晶延迟量设定圆偏振翻转振幅，同时把轨道角动量移动 ±2q。",
    "SLM": "螺旋相位光栅平移 LG 模态，全息权重定义与单模光纤配合的复振幅投影。",
    "DOVE": "像反转令 ℓ 变为 −ℓ，棱镜转角 α 写入相位 2ℓα。",
    "OAM_SORTER": "匹配的角动量模由直通端输出，其余模转入侧端。串扰由双端口酉散射描述。",
    "DELAY_LINE": "设置整数时隙、群延迟和光学相位，可选择单一偏振进入延迟臂。",
    "EOM": "按时隙编程相位或偏振。射频相位调制通过贝塞尔边带振幅耦合离散频率模。",
    "PULSE_SHAPER": "对每个频率槽独立施加相位和以 dB 指定的衰减。",
    "WDM": "选择的频率槽沿直通端输出，其余频率槽从侧端输出。",
    "SQUEEZER": "制备单模压缩态或双模 EPR 态，以真空方差为 1 的协方差矩阵传播。",
    "HOMODYNE": "按本振相位测量正交分量，计入探测效率与电子噪声并生成联合采样。",
}

_OPTIONS = dict(
    oam_state=[
        "single",
        "entangled",
        "anticorrelated",
        "maximally_entangled",
        "bell_psi_plus",
        "bell_psi_minus",
    ],
    walkoff_axis=["H", "V"],
    orientation=["/", chr(92)],
    pol_selective=["all", "H", "V"],
    spdc_mode=["heralded", "entangled"],
    time_bin_state=["single", "early_late_plus", "early_late_minus", "franson_pair"],
    freq_bin_state=["single", "bell_psi_plus", "bell_phi_plus", "comb"],
    detector_mode=["threshold", "pnrd"],
    source_kind=["spdc", "wcs", "tmsv", "fock"],
    squeeze_mode=["single", "two_mode"],
    arm=["auto", "signal", "idler"],
    emit_dir=list("ESWN"),
    idler_dir=list("ESWN"),
)


def _add_parameters(meta, defaults):
    meta.default_params.update(defaults)
    for name, value in defaults.items():
        label = name.replace("_", " ")
        options = _OPTIONS.get(name, [])
        if name == "mode":
            options = (
                ["spp", "hologram", "radial_p", "superposition"]
                if meta.type == ComponentType.SLM
                else ["time_phase", "time_pol", "rf_freq"]
            )
        kind = "enum" if options else "optional_int" if value is None else type(value).__name__
        meta.param_schemas.append(
            ParamSchema(name=name, label=label, label_en=label, default=value, kind=kind, options=options)
        )


for _name, (_zh, _en, _tags, _defaults) in _DEVICES.items():
    _type = ComponentType(_name)
    _meta = ComponentMeta(
        type=_type,
        name_zh=_zh,
        name_en=_en,
        category="multi_dof",
        category_zh="多自由度光学",
        short_desc=_zh,
        physics_note=_DEVICE_PHYSICS[_name],
        default_params={},
        param_schemas=[],
        tier="multi_dof",
        dof_tags=_tags,
    )
    _add_parameters(_meta, _defaults)
    COMPONENT_CATALOG[_type] = _meta

for _type, _defaults in {
    ComponentType.BD: dict(walkoff_axis="H"),
    ComponentType.MIRROR: dict(z_shift=0, flip_oam_on_reflect=True),
    ComponentType.PPKTP: SOURCE_MODE_DEFAULTS | dict(source_kind="spdc", mu=0.1, r=0.3, n_max=12),
    ComponentType.APD: dict(detector_mode="threshold", time_gate_bin=None, time_jitter_ps=350.0),
}.items():
    _add_parameters(COMPONENT_CATALOG[_type], _defaults)

for _type in CORE_EQUIPMENT_TYPES:
    COMPONENT_CATALOG[_type].dof_tags = {
        ComponentType.BD: ["pol", "path_2d", "path_3d"],
        ComponentType.MIRROR: ["path_2d", "path_3d", "oam"],
        ComponentType.PPKTP: ["pol", "oam", "radial", "time", "freq"],
        ComponentType.APD: ["time", "path_3d"],
        ComponentType.SMF: ["oam", "radial"],
    }.get(_type, ["pol", "path_2d"])


def get_component_meta(comp_type: ComponentType | str) -> ComponentMeta:
    if isinstance(comp_type, str):
        comp_type = ComponentType(comp_type)
    return COMPONENT_CATALOG[comp_type]
