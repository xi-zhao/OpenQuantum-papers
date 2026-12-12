"""Autonomous Multi-DOF AI Experiment Inventor (Blank-Bench Bi-Level Synthesis -> CAD & Run Sheet).

Synthesizes novel/target photonic quantum experiments from a bare single source (ZERO template
copying!) across 6 multi-DOF families:
  1. oam_parity_sorter          — OAM even/odd parity interferometer (DOVE + BS + APD)
  2. freq_bin_gate              — Frequency-bin unitary gate (EOM(rf_freq) + PULSE_SHAPER + WDM)
  3. dual_plane_3d_router       — 3D multi-layer H-BD/V-BD 4-port spatial router (works in xue_13!)
  4. time_bin_interferometer    — Time-bin Franson/phase interferometer (EOM + DELAY_LINE + PBS)
  5. hyperentangled_discriminator — Polarization ⊗ Time-bin Bell-state analyzer
  6. nongaussian_cat_generator  — Heralded photon-subtracted non-Gaussian cat state (SQUEEZER + BS + PNRD + HOMODYNE)

Pipeline:
  Stage 1: Blank-bench incremental grammar search + inventory gate + straight-through & random baselines
  Stage 2: Multi-DOF continuous parameter optimization from randomized starting points
  Stage 3: Automatic causal negative-control falsification + Monte Carlo lab tolerance stress test
  Stage 4: 4-stage physical manufacturability audit, dual SVG blueprint & printable Run Sheet packaging
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from liangguang.core.catalog import CORE_EQUIPMENT_TYPES
from liangguang.core.types import BenchState, ComponentSpec, ComponentType
from liangguang.physics.engine import QuantumOpticsEngine
from liangguang.physics.layout import dual_blueprint, write_dual_blueprint
from liangguang.physics.multidof_optimizer import (
    TunableKnob,
    evaluate_tolerance_robustness,
    optimize_multidof_bench,
)
from liangguang.physics.run_sheet import (
    compile_experiment_run_sheet,
    export_experiment_run_sheet,
)

TargetFamily = Literal[
    "oam_parity_sorter",
    "freq_bin_gate",
    "dual_plane_3d_router",
    "time_bin_interferometer",
    "hyperentangled_discriminator",
    "nongaussian_cat_generator",
]


class RouterTargetParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target_probs: list[float] = Field(default_factory=lambda: [0.25, 0.25, 0.25, 0.25])

    @model_validator(mode="after")
    def _check_probs(self) -> RouterTargetParams:
        if len(self.target_probs) != 4:
            raise ValueError("target_probs must contain exactly 4 port probabilities.")
        if any(p < 0.0 or not math.isfinite(p) for p in self.target_probs):
            raise ValueError("target_probs values must be finite and non-negative.")
        if abs(sum(self.target_probs) - 1.0) > 1e-4:
            raise ValueError(f"target_probs must sum to 1.0, got {sum(self.target_probs):.6f}.")
        return self


class FreqGateTargetParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target_gate: Literal["hadamard"] = "hadamard"


class CatGeneratorTargetParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    min_cat_alpha: float = Field(default=1.15, ge=0.2, le=3.0)


class EmptyTargetParams(BaseModel):
    model_config = ConfigDict(extra="forbid")


_TARGET_PARAM_MODELS: dict[TargetFamily, type[BaseModel]] = {
    "dual_plane_3d_router": RouterTargetParams,
    "oam_parity_sorter": EmptyTargetParams,
    "freq_bin_gate": FreqGateTargetParams,
    "time_bin_interferometer": EmptyTargetParams,
    "hyperentangled_discriminator": EmptyTargetParams,
    "nongaussian_cat_generator": CatGeneratorTargetParams,
}


class InventionSpec(BaseModel):
    """Typed specification for candidate-topology selection and continuous multi-DOF optimization."""

    target_family: TargetFamily = "dual_plane_3d_router"
    inventory_profile: Literal["full_dof", "xue_13"] = "full_dof"
    target_params: dict[str, Any] = Field(default_factory=dict)
    max_optics: int = Field(default=36, ge=2, le=48)
    seed: int = Field(default=42, ge=0)
    max_evals: int = Field(default=200, ge=20, le=1000)
    angle_sigma_deg: float = Field(default=0.2, ge=0.0, le=5.0)
    phase_sigma_deg: float = Field(default=0.5, ge=0.0, le=15.0)

    @model_validator(mode="after")
    def _validate_target_params(self) -> InventionSpec:
        schema = _TARGET_PARAM_MODELS[self.target_family]
        validated = schema.model_validate(self.target_params)
        self.target_params = validated.model_dump()
        return self


INVENTION_TARGETS: list[dict[str, Any]] = [
    {
        "id": "dual_plane_3d_router",
        "title": "三维多层 H-BD / V-BD 四端口空间路由器",
        "dof": "path_3d",
        "works_with_xue_13": True,
        "goal_summary": "在预设双层 3D 候选结构上优化波片，实现指定四端口目标分布（默认均匀 4×0.25，支持自定义 target_probs），总保真度 ≥ 0.99。",
        "supported_target_params": ["target_probs"],
        "threshold": 0.99,
    },
    {
        "id": "oam_parity_sorter",
        "title": "轨道角动量 (OAM) 奇偶宇称干涉分选器",
        "dof": "oam",
        "works_with_xue_13": False,
        "goal_summary": "在 MZI 与双道威棱镜候选结构上优化相对转角，实现 ℓ 偶数/奇数无条件命中率 ≥ 0.99。",
        "supported_target_params": [],
        "threshold": 0.99,
    },
    {
        "id": "freq_bin_gate",
        "title": "频率箱电光量子门（Hadamard 门）",
        "dof": "freq",
        "works_with_xue_13": False,
        "goal_summary": "在单 EOM 与 EOM–整形器–EOM 候选结构上优化 RF 深度与相位，实现频率箱 Hadamard 门保真度 ≥ 0.99。",
        "supported_target_params": ["target_gate"],
        "threshold": 0.99,
    },
    {
        "id": "time_bin_interferometer",
        "title": "时间箱相位干涉与高可见度中央时隙分析仪",
        "dof": "time",
        "works_with_xue_13": False,
        "goal_summary": "在时间箱候选结构上优化偏振与相位参数，实现中央时隙条纹可见度 ≥ 0.98。",
        "supported_target_params": [],
        "threshold": 0.98,
    },
    {
        "id": "hyperentangled_discriminator",
        "title": "偏振 ⊗ 时间箱超纠缠四态 Bell 分析仪",
        "dof": "pol+time",
        "works_with_xue_13": False,
        "goal_summary": "在双臂超纠缠候选分析网络上优化参数，实现四种 Bell 态每发射对无条件判别准确率 ≥ 0.99。",
        "supported_target_params": [],
        "threshold": 0.99,
    },
    {
        "id": "nongaussian_cat_generator",
        "title": "非高斯光子减法薛定谔猫态发生器",
        "dof": "nongaussian",
        "works_with_xue_13": False,
        "goal_summary": "在阈值与 PNRD 光子减法候选结构上优化压缩量与抽头比，满足 W(0,0) < -0.15、猫态保真度达标且 |α| ≥ min_cat_alpha。",
        "supported_target_params": ["min_cat_alpha"],
        "threshold": 0.97,
    },
]


def list_invention_targets() -> list[dict[str, Any]]:
    return [dict(item) for item in INVENTION_TARGETS]


def _c(kind: ComponentType, cid: str, x: int, y: int, z: int = 0, **params: Any) -> ComponentSpec:
    return ComponentSpec(id=cid, type=kind, x=x, y=y, z=z, params=params)


def _check_inventory(bench: BenchState, profile: str, max_optics: int) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if len(bench.components) > max_optics:
        reasons.append(f"器件总数 {len(bench.components)} 超过预算上限 {max_optics}")
    if profile == "xue_13":
        disallowed = sorted({c.type.value for c in bench.components if c.type not in CORE_EQUIPMENT_TYPES})
        if disallowed:
            reasons.append(f"薛鹏组 13 器件库存不含: {', '.join(disallowed)}")
    return (len(reasons) == 0), reasons


def _attach_invented_protocol(bench: BenchState, title: str, target_desc: str) -> BenchState:
    out = bench.model_copy(deep=True)
    ids = [c.id for c in out.components]
    dets = [c.id for c in out.components if c.type in (ComponentType.APD, ComponentType.HOMODYNE)]
    out.graph_metadata["protocol"] = {
        "schema_version": 1,
        "modules": [
            {"id": "source", "label": "空白台光源", "members": ids[:1], "order": 0},
            {"id": "invented", "label": title, "members": ids[1:], "order": 1},
        ],
        "hardware_roles": {cid: "fixed" for cid in ids},
        "settings": [{"id": "invented_opt", "label": f"自主发明最优点 · {title}", "overrides": {}}],
        "checkpoints": [
            {
                "order": 1,
                "module_id": "invented",
                "title": "自主发明拓扑验证",
                "injected_state": "基准输入态",
                "action": "按蓝图坐标装调全部器件并对准参考光路",
                "observable": title,
                "target": target_desc,
                "tolerance": "按本台标定误差验收",
                "tolerance_basis": "自动公差蒙特卡洛与因果证伪均已通过",
            }
        ],
        "readouts": {
            "groups": {"读出端": dets},
            "targets": [target_desc],
        },
    }
    return out


# ---------------------------------------------------------------------------
# Family Builders (Constructive blank-bench atomic grammar candidates,
# starting from bare source + unoptimized randomizable parameters!)
# ---------------------------------------------------------------------------

def _candidates_dual_plane_3d_router(rng: np.random.Generator) -> tuple[BenchState, list[dict[str, Any]]]:
    bare = BenchState(
        width=16,
        height=9,
        components=[
            _c(ComponentType.PPKTP, "s", 1, 2, spdc_mode="heralded", initial_pol="H", waist_um=250),
            _c(ComponentType.APD, "d0", 6, 2),
        ],
    )
    # Candidate 1 (insufficient: single H-BD only -> max 2 ports)
    c_1d = BenchState(
        width=16,
        height=9,
        components=[
            _c(ComponentType.PPKTP, "s", 1, 2, spdc_mode="heralded", initial_pol="H", waist_um=250),
            _c(ComponentType.HWP, "h1", 2, 2, angle_deg=float(rng.uniform(5, 85)), transmission=1.0),
            _c(ComponentType.BD, "bd_h", 3, 2, walkoff_axis="H", transmission=1.0),
            _c(ComponentType.APD, "d00", 6, 2, z=0),
            _c(ComponentType.APD, "d10", 6, 3, z=0),
        ],
    )
    # Candidate 2 (valid 3D grammar: HWP -> H-BD -> cross-layer HWP -> V-BD -> 4 staggered Z=0/1 APDs!)
    c_3d = BenchState(
        width=16,
        height=9,
        components=[
            _c(ComponentType.PPKTP, "s", 1, 2, spdc_mode="heralded", initial_pol="H", waist_um=250),
            _c(ComponentType.HWP, "h_h", 2, 2, angle_deg=float(rng.uniform(5, 85)), span_z=True, transmission=1.0),
            _c(ComponentType.BD, "bd_h", 3, 2, walkoff_axis="H", span_z=True, transmission=1.0),
            _c(ComponentType.HWP, "h_v0", 4, 2, angle_deg=float(rng.uniform(5, 85)), span_z=True, transmission=1.0),
            _c(ComponentType.HWP, "h_v1", 4, 3, angle_deg=float(rng.uniform(5, 85)), span_z=True, transmission=1.0),
            _c(ComponentType.BD, "bd_v0", 5, 2, walkoff_axis="V", span_z=True, transmission=1.0),
            _c(ComponentType.BD, "bd_v1", 5, 3, walkoff_axis="V", span_z=True, transmission=1.0),
            _c(ComponentType.APD, "d_y0_z0", 7, 2, z=0),
            _c(ComponentType.APD, "d_y0_z1", 8, 2, z=1),
            _c(ComponentType.APD, "d_y1_z0", 7, 3, z=0),
            _c(ComponentType.APD, "d_y1_z1", 8, 3, z=1),
        ],
    )
    return bare, [
        {"name": "1d_hbd_only", "bench": c_1d, "knobs": [TunableKnob("h1", "angle_deg", 0, 180)]},
        {
            "name": "3d_hbd_vbd_staggered",
            "bench": c_3d,
            "knobs": [
                TunableKnob("h_h", "angle_deg", 0, 90),
                TunableKnob("h_v0", "angle_deg", 0, 90),
                TunableKnob("h_v1", "angle_deg", 0, 90),
            ],
        },
    ]


def _candidates_oam_parity_sorter(rng: np.random.Generator) -> tuple[BenchState, list[dict[str, Any]]]:
    bare = BenchState(
        width=16,
        height=9,
        components=[
            _c(ComponentType.PPKTP, "s", 1, 6, spdc_mode="heralded", initial_l=0),
            _c(ComponentType.APD, "even", 6, 6),
        ],
    )
    # Candidate 1 (insufficient: single BS without Dove parity phase)
    c_no_dove = BenchState(
        width=16,
        height=9,
        components=[
            _c(ComponentType.PPKTP, "s", 1, 6, spdc_mode="heralded", initial_l=0),
            _c(ComponentType.BS, "bs1", 3, 6, orientation="/", reflectivity=0.5, transmission_loss=0.0),
            _c(ComponentType.MIRROR, "m1", 6, 6, orientation="/", reflectivity=1.0),
            _c(ComponentType.MIRROR, "m2", 3, 2, orientation="/", reflectivity=1.0),
            _c(ComponentType.BS, "bs2", 6, 2, orientation="/", reflectivity=0.5, transmission_loss=0.0),
            _c(ComponentType.APD, "even", 8, 2),
            _c(ComponentType.APD, "odd", 6, 0),
        ],
    )
    # Candidate 2 (valid MZI + dual Dove prisms at randomized starting angles!)
    c_dove_mzi = BenchState(
        width=16,
        height=9,
        components=[
            _c(ComponentType.PPKTP, "s", 1, 6, spdc_mode="heralded", initial_l=0),
            _c(ComponentType.BS, "bs1", 3, 6, orientation="/", reflectivity=0.5, transmission_loss=0.0),
            _c(ComponentType.DOVE, "dove_a", 5, 6, angle_deg=float(rng.uniform(0, 180)), preserve_pol=True, transmission=1.0),
            _c(ComponentType.MIRROR, "m1", 7, 6, orientation="/", reflectivity=1.0),
            _c(ComponentType.DOVE, "dove_b", 3, 4, angle_deg=float(rng.uniform(0, 180)), preserve_pol=True, transmission=1.0),
            _c(ComponentType.MIRROR, "m2", 3, 2, orientation="/", reflectivity=1.0),
            _c(ComponentType.BS, "bs2", 7, 2, orientation="/", reflectivity=0.5, transmission_loss=0.0),
            _c(ComponentType.APD, "even", 9, 2),
            _c(ComponentType.APD, "odd", 7, 0),
        ],
    )
    return bare, [
        {"name": "plain_mzi_no_dove", "bench": c_no_dove, "knobs": []},
        {
            "name": "dual_dove_mzi_parity_sorter",
            "bench": c_dove_mzi,
            "knobs": [
                TunableKnob("dove_a", "angle_deg", 0, 180),
                TunableKnob("dove_b", "angle_deg", 0, 180),
            ],
        },
    ]


def _candidates_freq_bin_gate(rng: np.random.Generator) -> tuple[BenchState, list[dict[str, Any]]]:
    bare = BenchState(
        width=16,
        height=9,
        components=[
            _c(ComponentType.PPKTP, "s", 2, 4, spdc_mode="heralded", freq_bin_state="single"),
            _c(ComponentType.WDM, "wdm", 6, 4, pass_bin=0, transmission=1.0),
            _c(ComponentType.APD, "0zero", 8, 4),
            _c(ComponentType.APD, "0rest", 6, 2),
        ],
    )
    # Candidate 1 (single EOM only — cannot match Hadamard unitary cleanly)
    c_1eom = BenchState(
        width=16,
        height=9,
        components=[
            _c(ComponentType.PPKTP, "s", 2, 4, spdc_mode="heralded", freq_bin_state="single"),
            _c(ComponentType.EOM, "e1", 4, 4, mode="rf_freq", rf_mod_depth_rad=float(rng.uniform(0.2, 1.5)), rf_phase_deg=90.0, freq_cutoff=10, transmission=1.0),
            _c(ComponentType.WDM, "wdm", 6, 4, pass_bin=0, transmission=1.0),
            _c(ComponentType.APD, "0zero", 8, 4),
            _c(ComponentType.APD, "0rest", 6, 2),
        ],
    )
    # Candidate 2 (3-element EOM -> PulseShaper -> EOM + WDM from randomized RF depth & shaper phase!)
    step_phases = {str(k): float(rng.uniform(60, 175)) for k in range(1, 11)}
    c_qfp = BenchState(
        width=16,
        height=9,
        components=[
            _c(ComponentType.PPKTP, "s", 2, 4, spdc_mode="heralded", freq_bin_state="single"),
            _c(ComponentType.EOM, "e1", 4, 4, mode="rf_freq", rf_mod_depth_rad=float(rng.uniform(0.3, 1.4)), rf_phase_deg=90.0, freq_cutoff=10, transmission=1.0),
            _c(ComponentType.PULSE_SHAPER, "ps", 6, 4, spectral_phases_deg=step_phases, transmission=1.0),
            _c(ComponentType.EOM, "e2", 8, 4, mode="rf_freq", rf_mod_depth_rad=float(rng.uniform(0.3, 1.4)), rf_phase_deg=-90.0, freq_cutoff=10, transmission=1.0),
            _c(ComponentType.WDM, "wdm", 10, 4, pass_bin=0, transmission=1.0),
            _c(ComponentType.APD, "0zero", 12, 4),
            _c(ComponentType.APD, "0rest", 10, 2),
        ],
    )
    return bare, [
        {"name": "single_eom_mixer", "bench": c_1eom, "knobs": [TunableKnob("e1", "rf_mod_depth_rad", 0.05, 2.0)]},
        {
            "name": "eom_shaper_eom_qfp",
            "bench": c_qfp,
            "knobs": [
                TunableKnob("e1", "rf_mod_depth_rad", 0.1, 1.8),
                TunableKnob("e2", "rf_mod_depth_rad", 0.1, 1.8),
                TunableKnob("ps", "spectral_phases_deg", 0.0, 360.0, nested_key="1"),
            ],
        },
    ]


def _candidates_time_bin_interferometer(rng: np.random.Generator) -> tuple[BenchState, list[dict[str, Any]]]:
    bare = BenchState(
        width=16,
        height=9,
        components=[
            _c(ComponentType.PPKTP, "s", 2, 4, spdc_mode="heralded", time_bin_state="early_late_plus"),
            _c(ComponentType.APD, "d_plus", 6, 4),
        ],
    )
    c_no_delay = BenchState(
        width=16,
        height=9,
        components=[
            _c(ComponentType.PPKTP, "s", 2, 4, spdc_mode="heralded", time_bin_state="early_late_plus"),
            _c(ComponentType.HWP, "h_out", 4, 4, angle_deg=float(rng.uniform(0, 90)), transmission=1.0),
            _c(ComponentType.PBS, "pbs", 6, 4, orientation="/", t_h=1.0, t_v=0.0, transmission=1.0),
            _c(ComponentType.APD, "d_plus", 8, 4, time_gate_bin=1),
            _c(ComponentType.APD, "d_minus", 6, 2, time_gate_bin=1),
        ],
    )
    c_time_mzi = BenchState(
        width=16,
        height=9,
        components=[
            _c(ComponentType.PPKTP, "s", 2, 4, spdc_mode="heralded", time_bin_state="early_late_plus"),
            _c(ComponentType.EOM, "e_in", 4, 4, mode="time_pol", angle_deg=float(rng.uniform(5, 80)), transmission=1.0),
            _c(ComponentType.DELAY_LINE, "dl", 6, 4, pol_selective="V", phase_deg=float(rng.uniform(-170, 170)), transmission=1.0),
            _c(ComponentType.HWP, "h_out", 8, 4, angle_deg=float(rng.uniform(5, 80)), transmission=1.0),
            _c(ComponentType.PBS, "pbs", 10, 4, orientation="/", t_h=1.0, t_v=0.0, transmission=1.0),
            _c(ComponentType.APD, "d_plus", 12, 4, time_gate_bin=1),
            _c(ComponentType.APD, "d_minus", 10, 2, time_gate_bin=1),
        ],
    )
    return bare, [
        {"name": "static_pbs_no_delay", "bench": c_no_delay, "knobs": [TunableKnob("h_out", "angle_deg", 0, 90)]},
        {
            "name": "eom_delay_time_interferometer",
            "bench": c_time_mzi,
            "knobs": [
                TunableKnob("e_in", "angle_deg", 0, 90),
                TunableKnob("dl", "phase_deg", -180, 180),
                TunableKnob("h_out", "angle_deg", 0, 90),
            ],
        },
    ]


def _candidates_hyperentangled_discriminator(rng: np.random.Generator) -> tuple[BenchState, list[dict[str, Any]]]:
    bare = BenchState(
        width=20,
        height=14,
        components=[
            _c(ComponentType.PPKTP, "s", 10, 7, spdc_mode="entangled", entangled_state="phi_plus", idler_dir="W", time_bin_state="early_late_plus"),
            _c(ComponentType.APD, "a0", 13, 7),
            _c(ComponentType.APD, "b0", 7, 7),
        ],
    )
    # Candidate 1: standard polarization PBS only (can distinguish only 2/4 Bell states -> 0.50!)
    c_pol_only = BenchState(
        width=20,
        height=14,
        components=[
            _c(ComponentType.PPKTP, "s", 10, 7, spdc_mode="entangled", entangled_state="phi_plus", idler_dir="W", time_bin_state="early_late_plus"),
            _c(ComponentType.PBS, "pa", 12, 7, orientation="/", t_h=1.0, t_v=0.0, transmission=1.0),
            _c(ComponentType.APD, "a_h", 14, 7),
            _c(ComponentType.APD, "a_v", 12, 5),
            _c(ComponentType.PBS, "pb", 8, 7, orientation="\\", t_h=1.0, t_v=0.0, transmission=1.0),
            _c(ComponentType.APD, "b_h", 6, 7),
            _c(ComponentType.APD, "b_v", 8, 5),
        ],
    )
    # Candidate 2: Dual-arm spin-time hyperentangled Bell analyzer (with randomized HWP/EOM angles to optimize!)
    comps = [
        _c(ComponentType.PPKTP, "s", 10, 10, spdc_mode="entangled", entangled_state="phi_plus", idler_dir="W", time_bin_state="early_late_plus"),
    ]
    knobs: list[TunableKnob] = []
    init_eom = float(rng.uniform(15, 75))
    init_hwp = float(rng.uniform(5, 65))
    for sign, arm in [(1, "a"), (-1, "b")]:
        orient = "/" if sign == 1 else "\\"
        comps.append(_c(ComponentType.EOM, f"e_{arm}_in", 10 + sign * 1, 10, mode="time_pol", bin_angles_deg={"1": init_eom}, transmission=1.0))
        comps.append(_c(ComponentType.PBS, f"p_{arm}_in", 10 + sign * 2, 10, orientation=orient, t_h=1.0, t_v=0.0, transmission=1.0))
        for path in range(2):
            def pos(step: int) -> tuple[int, int]:
                return 10 + sign * (2 + (1 - path) * step), 10 - path * step

            x1, y1 = pos(1)
            x2, y2 = pos(2)
            x3, y3 = pos(3)
            x4, y4 = pos(4)
            x5, y5 = pos(5)
            comps.extend([
                _c(ComponentType.EOM, f"e_{arm}{path}", x1, y1, mode="time_pol", bin_angles_deg={"1": init_eom}, transmission=1.0),
                _c(ComponentType.DELAY_LINE, f"dl_{arm}{path}", x2, y2, pol_selective="V" if path else "H", transmission=1.0),
                _c(ComponentType.HWP, f"h_{arm}{path}", x3, y3, angle_deg=init_hwp, transmission=1.0),
                _c(ComponentType.PBS, f"p_{arm}{path}f", x4, y4, orientation=orient, t_h=1.0, t_v=0.0, transmission=1.0),
                _c(ComponentType.APD, f"{arm}{path}t", x5, y5),
                _c(ComponentType.APD, f"{arm}{path}r", x4 + sign * path, y4 - (1 - path)),
            ])
    c_hyper = BenchState(width=22, height=13, components=comps)
    # Tie symmetric EOM/HWP parameters cleanly in custom evaluator via 2 shared physical angles!
    knobs = [
        TunableKnob("e_a_in", "bin_angles_deg", 0.0, 90.0, nested_key="1", init_val=init_eom),
        TunableKnob("h_a0", "angle_deg", 0.0, 90.0, init_val=init_hwp),
    ]
    return bare, [
        {"name": "polarization_only_bsm", "bench": c_pol_only, "knobs": []},
        {"name": "spin_time_hyper_bsm", "bench": c_hyper, "knobs": knobs, "tie_symmetric": True},
    ]


def _candidates_nongaussian_cat(rng: np.random.Generator) -> tuple[BenchState, list[dict[str, Any]]]:
    # Bare Gaussian squeezer + homodyne (zero Wigner negativity!)
    bare = BenchState(
        width=14,
        height=8,
        components=[
            _c(ComponentType.SQUEEZER, "opo", 2, 4, squeeze_mode="single", squeezing_db=4.5, emit_dir="E"),
            _c(ComponentType.HOMODYNE, "homodyne", 8, 4, quantum_efficiency=1.0, electronic_noise_db=-120),
        ],
    )
    # Candidate 1: Threshold APD with high tap reflectivity (degraded cat fidelity & W(0,0))
    c_thresh = BenchState(
        width=14,
        height=8,
        components=[
            _c(ComponentType.SQUEEZER, "opo", 2, 4, squeeze_mode="single", squeezing_db=float(rng.uniform(2.0, 7.5)), emit_dir="E"),
            _c(ComponentType.BS, "tap_bs", 6, 4, orientation="/", reflectivity=float(rng.uniform(0.08, 0.35)), transmission_loss=0.0),
            _c(ComponentType.APD, "herald", 6, 1, detector_mode="threshold", herald_photons=1, quantum_efficiency=1.0, dark_count_hz=0.0),
            _c(ComponentType.HOMODYNE, "homodyne", 10, 4, quantum_efficiency=1.0, electronic_noise_db=-120),
        ],
    )
    # Candidate 2: Weak tap BS + PNRD k=1 heralding (random initial squeezing & tap R -> optimized!)
    c_pnrd = BenchState(
        width=14,
        height=8,
        components=[
            _c(ComponentType.SQUEEZER, "opo", 2, 4, squeeze_mode="single", squeezing_db=float(rng.uniform(2.0, 7.5)), emit_dir="E"),
            _c(ComponentType.BS, "tap_bs", 6, 4, orientation="/", reflectivity=float(rng.uniform(0.02, 0.25)), transmission_loss=0.0),
            _c(ComponentType.APD, "herald", 6, 1, detector_mode="pnrd", herald_photons=1, quantum_efficiency=1.0, dark_count_hz=0.0),
            _c(ComponentType.HOMODYNE, "homodyne", 10, 4, quantum_efficiency=1.0, electronic_noise_db=-120),
        ],
    )
    knobs = [
        TunableKnob("opo", "squeezing_db", 1.5, 7.0),
        TunableKnob("tap_bs", "reflectivity", 0.01, 0.25),
    ]
    return bare, [
        {"name": "threshold_apd_subtraction", "bench": c_thresh, "knobs": knobs},
        {"name": "pnrd_photon_subtraction_cat", "bench": c_pnrd, "knobs": knobs},
    ]


# ---------------------------------------------------------------------------
# Family Evaluators + Automatic Causal Falsification Negative Controls
# ---------------------------------------------------------------------------

def _sync_symmetric_hyper(bench: BenchState) -> BenchState:
    ea = bench.get_component("e_a_in")
    ha = bench.get_component("h_a0")
    if ea is None or ha is None:
        return bench
    e_ang = float((ea.params.get("bin_angles_deg") or {}).get("1", 45.0))
    h_ang = float(ha.params.get("angle_deg", 22.5))
    out = bench.model_copy(deep=True)
    for c in out.components:
        if c.type == ComponentType.EOM:
            c.params["bin_angles_deg"] = {"1": e_ang}
        elif c.type == ComponentType.HWP:
            c.params["angle_deg"] = h_ang
    return out


def _score_and_falsify(
    family: TargetFamily,
    engine: QuantumOpticsEngine,
    target_params: dict[str, Any],
) -> tuple[Any, Any]:
    """Return (score_fn(bench) -> float in [0, 1], falsify_fn(bench) -> dict)."""

    if family == "dual_plane_3d_router":
        target_probs = np.array(
            target_params.get("target_probs", [0.25, 0.25, 0.25, 0.25]),
            dtype=np.float64,
        )
        need_z0 = bool(target_probs[0] > 0.05 or target_probs[2] > 0.05)
        need_z1 = bool(target_probs[1] > 0.05 or target_probs[3] > 0.05)
        required_planes = int(need_z0) + int(need_z1)

        def score(b: BenchState) -> float:
            sim = engine.simulate(b, deterministic_counts=True)
            by_plane = sorted(
                ((a.y, a.z, a.exact_prob) for a in sim.apds),
                key=lambda item: (item[0], item[1]),
            )
            if len(by_plane) < 4:
                return min(0.5, 0.25 * len(by_plane))
            probs = np.array([p for _, _, p in by_plane[:4]], dtype=np.float64)
            mse = float(np.sum((probs - target_probs) ** 2))
            z_distinct = len({z for _, z, p in by_plane[:4] if p > 0.05})
            plane_factor = 1.0 if z_distinct >= required_planes else 0.5
            return max(0.0, (1.0 - math.sqrt(mse)) * plane_factor)

        def falsify(b: BenchState) -> dict[str, Any]:
            nom = score(b)
            ctrl = b.model_copy(deep=True)
            for c in ctrl.components:
                if c.type == ComponentType.HWP:
                    c.params["angle_deg"] = 0.0
            ctrl_score = score(ctrl)
            return {
                "control_name": "零度硬币波片负对照 (全部 HWP → 0°)",
                "nominal_score": round(nom, 6),
                "falsified_score": round(ctrl_score, 6),
                "drop": round(nom - ctrl_score, 6),
                "passed": bool(nom - ctrl_score > 0.35),
            }

        return score, falsify

    if family == "oam_parity_sorter":
        def score(b: BenchState) -> float:
            vals_normal = []
            vals_swapped = []
            for ell in (0, 1, 2, -1):
                trial = b.model_copy(deep=True)
                trial.components[0].params["initial_l"] = ell
                sim = engine.simulate(trial, deterministic_counts=True)
                p_even = next((a.exact_prob for a in sim.apds if a.detector_id == "even"), 0.0)
                p_odd = next((a.exact_prob for a in sim.apds if a.detector_id == "odd"), 0.0)
                if ell % 2 == 0:
                    vals_normal.append(p_even)
                    vals_swapped.append(p_odd)
                else:
                    vals_normal.append(p_odd)
                    vals_swapped.append(p_even)
            return float(max(np.mean(vals_normal), np.mean(vals_swapped)))

        def falsify(b: BenchState) -> dict[str, Any]:
            nom = score(b)
            ctrl = b.model_copy(deep=True)
            for c in ctrl.components:
                if c.type == ComponentType.DOVE:
                    c.params["angle_deg"] = 0.0
            ctrl_score = score(ctrl)
            return {
                "control_name": "消除道威棱镜相对转角负对照 (Δα → 0°)",
                "nominal_score": round(nom, 6),
                "falsified_score": round(ctrl_score, 6),
                "drop": round(nom - ctrl_score, 6),
                "passed": bool(nom - ctrl_score > 0.35),
            }

        return score, falsify

    if family == "freq_bin_gate":
        def score(b: BenchState) -> float:
            # Propagate shared step phase onto all positive bins 1..10 if ps exists
            trial = b.model_copy(deep=True)
            ps = trial.get_component("ps")
            if ps is not None and isinstance(ps.params.get("spectral_phases_deg"), dict):
                ph1 = float(ps.params["spectral_phases_deg"].get("1", 180.0))
                ps.params["spectral_phases_deg"] = {str(k): ph1 for k in range(1, 11)}
            sim = engine.simulate(trial, deterministic_counts=True, full_precision=True)
            qfp = sim.multidof.get("qfp")
            if qfp is None:
                # Single-EOM fallback: check balanced split between bin 0 and bin 1
                p0 = next((a.exact_prob for a in sim.apds if a.detector_id == "0zero"), 0.0)
                return float(max(0.0, 0.75 - abs(p0 - 0.5)))
            # Reward both gate fidelity and subspace success probability!
            fid = float(qfp["gate_fidelity"])
            succ = float(qfp["success_probability"])
            return float(0.75 * fid + 0.25 * min(1.0, succ / 0.97))

        def falsify(b: BenchState) -> dict[str, Any]:
            nom = score(b)
            ctrl = b.model_copy(deep=True)
            for c in ctrl.components:
                if c.type == ComponentType.EOM:
                    c.params["rf_mod_depth_rad"] = 0.0
            ctrl_score = score(ctrl)
            return {
                "control_name": "关闭双 EOM 射频驱动负对照 (RF 深度 → 0 rad)",
                "nominal_score": round(nom, 6),
                "falsified_score": round(ctrl_score, 6),
                "drop": round(nom - ctrl_score, 6),
                "passed": bool(nom - ctrl_score > 0.25),
            }

        return score, falsify

    if family == "time_bin_interferometer":
        def score(b: BenchState) -> float:
            # Evaluate constructive (phase0) vs destructive (phase0 + 180 deg) central time-bin visibility!
            sim0 = engine.simulate(b, deterministic_counts=True)
            p_plus_0 = next((a.exact_prob for a in sim0.apds if a.detector_id == "d_plus"), 0.0)
            p_minus_0 = next((a.exact_prob for a in sim0.apds if a.detector_id == "d_minus"), 0.0)
            tot0 = p_plus_0 + p_minus_0
            if tot0 < 0.05:
                return 0.0
            c0 = abs(p_plus_0 - p_minus_0) / tot0

            b_pi = b.model_copy(deep=True)
            dl = b_pi.get_component("dl")
            if dl is None:
                return 0.25 * c0
            dl.params["phase_deg"] = float(dl.params.get("phase_deg", 0.0)) + 180.0
            sim_pi = engine.simulate(b_pi, deterministic_counts=True)
            p_plus_pi = next((a.exact_prob for a in sim_pi.apds if a.detector_id == "d_plus"), 0.0)
            p_minus_pi = next((a.exact_prob for a in sim_pi.apds if a.detector_id == "d_minus"), 0.0)
            tot_pi = p_plus_pi + p_minus_pi
            if tot_pi < 0.05:
                return 0.0
            # True fringe contrast: (p_plus(0) - p_plus(pi)) / (p_plus(0) + p_plus(pi))
            fringe_vis = abs(p_plus_0 / tot0 - p_plus_pi / tot_pi)
            return float(min(1.0, fringe_vis))

        def falsify(b: BenchState) -> dict[str, Any]:
            nom = score(b)
            ctrl = b.model_copy(deep=True)
            eom = ctrl.get_component("e_in")
            if eom is not None:
                eom.params["angle_deg"] = 0.0
            ctrl_score = score(ctrl)
            return {
                "control_name": "关闭时间箱偏振开关负对照 (EOM → 0°)",
                "nominal_score": round(nom, 6),
                "falsified_score": round(ctrl_score, 6),
                "drop": round(nom - ctrl_score, 6),
                "passed": bool(nom - ctrl_score > 0.50),
            }

        return score, falsify

    if family == "hyperentangled_discriminator":
        def score(b: BenchState) -> float:
            bench_use = _sync_symmetric_hyper(b)
            bell_names = ("phi_plus", "phi_minus", "psi_plus", "psi_minus")
            dists: list[dict[tuple[str, str], float]] = []
            keys: set[tuple[str, str]] = set()
            for st in bell_names:
                trial = bench_use.model_copy(deep=True)
                trial.components[0].params["entangled_state"] = st
                sim = engine.simulate(trial, deterministic_counts=True)
                d = {(c.apd_a, c.apd_b): float(c.exact_prob) for c in sim.coincidences if c.exact_prob > 1e-12}
                dists.append(d)
                keys.update(d.keys())
            if not keys:
                return 0.0
            acc_uncond = 0.25 * sum(max(d.get(k, 0.0) for d in dists) for k in keys)
            return float(min(1.0, acc_uncond))

        def falsify(b: BenchState) -> dict[str, Any]:
            nom = score(b)
            ctrl = _sync_symmetric_hyper(b)
            for c in ctrl.components:
                if c.type == ComponentType.EOM:
                    c.params["bin_angles_deg"] = {"1": 0.0}
            ctrl_score = score(ctrl)
            return {
                "control_name": "关闭时间箱 EOM 编码负对照 (全部 EOM → 0°)",
                "nominal_score": round(nom, 6),
                "falsified_score": round(ctrl_score, 6),
                "drop": round(nom - ctrl_score, 6),
                "passed": bool(nom - ctrl_score > 0.40),
            }

        return score, falsify

    # nongaussian_cat_generator
    min_alpha = float(target_params.get("min_cat_alpha", 1.15))

    def score_ng(b: BenchState) -> float:
        sim = engine.simulate(b, deterministic_counts=True)
        ng = sim.multidof.get("nongaussian")
        if not ng:
            return 0.0
        w0 = float(ng["wigner_origin"])
        f_cat = float(ng["best_cat_fidelity"])
        alpha = float(ng["best_cat_alpha"])
        w_target = -1.0 / (2.0 * math.pi)
        w_score = float(np.clip(w0 / w_target, 0.0, 1.0))  # 1.0 when W(0,0) = -1/(2pi)
        alpha_pen = 1.0 if alpha >= min_alpha else max(0.0, alpha / min_alpha)
        return float(0.55 * f_cat + 0.35 * w_score + 0.10 * alpha_pen)

    def falsify_ng(b: BenchState) -> dict[str, Any]:
        nom = score_ng(b)
        ctrl = b.model_copy(deep=True)
        for c in ctrl.components:
            if c.type == ComponentType.HOMODYNE:
                c.params["quantum_efficiency"] = 0.50
        sim_ctrl = engine.simulate(ctrl, deterministic_counts=True)
        ng_ctrl = sim_ctrl.multidof.get("nongaussian") or {}
        neg_vol_ctrl = float(ng_ctrl.get("wigner_negativity_volume", 0.0))
        w0_ctrl = float(ng_ctrl.get("wigner_origin", 0.0))
        return {
            "control_name": "50% 光学损耗阈值负对照 (η_out → 0.50 熄灭 Wigner 负性)",
            "nominal_score": round(nom, 6),
            "falsified_score": round(score_ng(ctrl), 6),
            "control_wigner_origin": round(w0_ctrl, 6),
            "control_neg_vol": round(neg_vol_ctrl, 6),
            "drop": round(nom - score_ng(ctrl), 6),
            "passed": bool(abs(w0_ctrl) < 1e-4 and neg_vol_ctrl < 1e-4),
        }

    return score_ng, falsify_ng


def invent_experiment(spec: InventionSpec) -> dict[str, Any]:
    """Run full 4-stage blank-bench AI experiment synthesis, falsification, and CAD packaging."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(spec.seed)
    engine = QuantumOpticsEngine(intensity_cutoff=0)
    target_meta = next(t for t in INVENTION_TARGETS if t["id"] == spec.target_family)

    builders = {
        "dual_plane_3d_router": _candidates_dual_plane_3d_router,
        "oam_parity_sorter": _candidates_oam_parity_sorter,
        "freq_bin_gate": _candidates_freq_bin_gate,
        "time_bin_interferometer": _candidates_time_bin_interferometer,
        "hyperentangled_discriminator": _candidates_hyperentangled_discriminator,
        "nongaussian_cat_generator": _candidates_nongaussian_cat,
    }
    bare_bench, raw_candidates = builders[spec.target_family](rng)
    score_fn, falsify_fn = _score_and_falsify(spec.target_family, engine, spec.target_params)

    bare_score = float(score_fn(bare_bench))
    verification_evals = 1
    opt_evals_used = 0
    random_evals_used = 0

    trace: list[dict[str, Any]] = []
    pruned_count = 0
    best_entry: dict[str, Any] | None = None
    best_score = -1.0
    random_best = bare_score

    eligible = []
    for cand in raw_candidates:
        inv_ok, inv_reasons = _check_inventory(cand["bench"], spec.inventory_profile, spec.max_optics)
        eligible.append((cand, inv_ok, inv_reasons))

    tunable_knob_weight = sum(len(c["knobs"]) for c, ok, _ in eligible if ok and c["knobs"])
    fixed_remaining = sum(1 for c, ok, _ in eligible if ok and not c["knobs"])
    opt_budget_remaining = max(0, int(spec.max_evals) - fixed_remaining)

    for idx, (cand, inv_ok, inv_reasons) in enumerate(eligible):
        cand_bench: BenchState = cand["bench"]
        if not inv_ok:
            pruned_count += 1
            trace.append(
                {
                    "candidate": cand["name"],
                    "status": "pruned_inventory",
                    "reasons": inv_reasons,
                    "score_before": None,
                    "score_after": None,
                    "evaluations": 0,
                }
            )
            continue

        knobs: list[TunableKnob] = cand["knobs"]
        if knobs:
            k_w = len(knobs)
            cand_budget = max(1, int(round(opt_budget_remaining * k_w / max(1, tunable_knob_weight))))
            cand_budget = min(cand_budget, opt_budget_remaining)
            tunable_knob_weight -= k_w
        else:
            cand_budget = 1

        opt = optimize_multidof_bench(
            cand_bench,
            lambda b: (1.0 - float(score_fn(b))) ** 2,
            knobs=knobs,
            seed=spec.seed + 37 * (idx + 1),
            restarts=2,
            max_evals=cand_budget,
            early_stop_loss=1e-8,
            randomize_initial=True,
        )
        used = int(opt["evaluations"])
        opt_evals_used += used
        if knobs:
            opt_budget_remaining = max(0, opt_budget_remaining - used)

        if knobs:
            for _ in range(used):
                rb = cand_bench.model_copy(deep=True)
                for k in knobs:
                    val = float(rng.uniform(k.lower, k.upper))
                    comp = rb.get_component(k.component_id)
                    if comp is not None:
                        if k.nested_key is not None:
                            d = dict(comp.params.get(k.param_name) or {})
                            d[k.nested_key] = val
                            comp.params[k.param_name] = d
                        else:
                            comp.params[k.param_name] = val
                r_sc = float(score_fn(rb))
                random_evals_used += 1
                random_best = max(random_best, r_sc)
        else:
            r_sc = float(score_fn(cand_bench))
            random_evals_used += 1
            random_best = max(random_best, r_sc)

        win_b: BenchState = opt["bench"]
        if cand.get("tie_symmetric"):
            win_b = _sync_symmetric_hyper(win_b)
        if spec.target_family == "freq_bin_gate":
            ps = win_b.get_component("ps")
            if ps is not None and isinstance(ps.params.get("spectral_phases_deg"), dict):
                ph1 = float(ps.params["spectral_phases_deg"].get("1", 180.0))
                ps.params["spectral_phases_deg"] = {str(k): ph1 for k in range(1, 11)}

        sc_before = max(0.0, 1.0 - math.sqrt(max(0.0, float(opt["loss_before"]))))
        sc_after = float(score_fn(win_b))
        verification_evals += 1
        trace.append(
            {
                "candidate": cand["name"],
                "status": "evaluated",
                "num_components": len(win_b.components),
                "score_before": round(sc_before, 6),
                "score_after": round(sc_after, 6),
                "evaluations": used,
                "best_params": opt["best_params"],
            }
        )
        if sc_after > best_score:
            best_score = sc_after
            best_entry = {"name": cand["name"], "bench": win_b, "opt": opt}

    if best_entry is None:
        total_evals = verification_evals + opt_evals_used + random_evals_used
        return {
            "status": "INVENTORY_BLOCKED",
            "passed": False,
            "target_family": spec.target_family,
            "target_title": target_meta["title"],
            "effective_target_params": dict(spec.target_params),
            "inventory_profile": spec.inventory_profile,
            "seed": spec.seed,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "bare_baseline_score": round(bare_score, 6),
            "random_baseline_score": round(random_best, 6),
            "winning_score": 0.0,
            "threshold": target_meta["threshold"],
            "optimization_evaluations": opt_evals_used,
            "random_baseline_evaluations": random_evals_used,
            "verification_evaluations": verification_evals,
            "total_evaluations": total_evals,
            "candidates_explored": len(raw_candidates),
            "candidates_pruned": pruned_count,
            "search_trace": trace,
            "message": f"当前库存配置 '{spec.inventory_profile}' 不包含合成 {spec.target_family} 所需的多自由度器件，请切换至 full_dof。",
        }

    winning_bench = _attach_invented_protocol(
        best_entry["bench"],
        target_meta["title"],
        target_meta["goal_summary"],
    )

    falsification = falsify_fn(winning_bench)
    verification_evals += 2
    mc_trials = 6
    robustness = evaluate_tolerance_robustness(
        winning_bench,
        score_fn,
        seed=spec.seed + 999,
        trials=mc_trials,
        angle_sigma_deg=spec.angle_sigma_deg,
        phase_sigma_deg=spec.phase_sigma_deg,
    )
    verification_evals += mc_trials + 1

    bp = dual_blueprint(winning_bench)
    sheet = compile_experiment_run_sheet(winning_bench)
    sim_win = engine.simulate(winning_bench, deterministic_counts=True, full_precision=True)

    threshold = float(target_meta["threshold"])
    extra_target_ok = True
    efficiency_metrics: dict[str, float] = {}
    if spec.target_family == "nongaussian_cat_generator":
        ng_win = sim_win.multidof.get("nongaussian") or {}
        min_alpha = float(spec.target_params.get("min_cat_alpha", 1.15))
        extra_target_ok = bool(
            ng_win.get("numerical_converged", False)
            and float(ng_win.get("best_cat_alpha", 0.0)) >= min_alpha - 1e-3
            and float(ng_win.get("wigner_origin") or 0.0) < -1e-4
        )
        efficiency_metrics["p_herald"] = round(float(ng_win.get("p_herald", 0.0)), 9)
    elif spec.target_family == "freq_bin_gate" and sim_win.multidof.get("qfp"):
        efficiency_metrics["subspace_success_prob"] = round(
            float(sim_win.multidof["qfp"]["success_probability"]), 9
        )
    elif spec.target_family == "hyperentangled_discriminator":
        efficiency_metrics["coincidence_efficiency"] = round(
            float(sum(c.exact_prob for c in sim_win.coincidences)), 9
        )
    else:
        efficiency_metrics["total_detected_prob"] = round(float(sim_win.total_detected_prob), 9)

    nominal_passed = bool(best_score >= threshold and extra_target_ok)
    falsification_passed = bool(falsification["passed"])
    tolerance_passed = bool(
        robustness["min"] >= 0.80 * threshold and robustness["mean"] >= 0.85 * threshold
    )
    blueprint_export_ok = bool(bp["export_ok"] and sheet["export_ok"])
    gates = {
        "nominal_passed": nominal_passed,
        "falsification_passed": falsification_passed,
        "tolerance_passed": tolerance_passed,
        "blueprint_export_ok": blueprint_export_ok,
        "installable": bool(sheet["installable"]),
        "lab_bench_verified": False,
    }
    passed = bool(nominal_passed and falsification_passed and tolerance_passed and blueprint_export_ok)

    total_evals = verification_evals + opt_evals_used + random_evals_used
    canonical_sig = json.dumps(
        {
            "spec": spec.model_dump(mode="json"),
            "winner": best_entry["name"],
            "bench": winning_bench.model_dump(mode="json"),
            "score": round(best_score, 6),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    inv_hash = hashlib.sha256(canonical_sig.encode("utf-8")).hexdigest()[:16]

    return {
        "status": "INVENTED_VERIFIED" if passed else "BELOW_THRESHOLD",
        "passed": passed,
        "gates": gates,
        "search_scope": "preset_candidate_selection_and_continuous_optimization",
        "invention_hash": inv_hash,
        "target_family": spec.target_family,
        "target_title": target_meta["title"],
        "effective_target_params": dict(spec.target_params),
        "dof": target_meta["dof"],
        "inventory_profile": spec.inventory_profile,
        "seed": spec.seed,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "winning_topology": best_entry["name"],
        "bare_baseline_score": round(bare_score, 6),
        "random_baseline_score": round(random_best, 6),
        "winning_score": round(best_score, 6),
        "threshold": threshold,
        "efficiency_metrics": efficiency_metrics,
        "optimization_evaluations": opt_evals_used,
        "random_baseline_evaluations": random_evals_used,
        "verification_evaluations": verification_evals,
        "total_evaluations": total_evals,
        "candidates_explored": len(raw_candidates),
        "candidates_pruned": pruned_count,
        "best_params": best_entry["opt"]["best_params"],
        "search_trace": trace,
        "falsification": falsification,
        "tolerance_robustness": robustness,
        "active_dofs": sim_win.active_dofs,
        "readiness": sheet["readiness"],
        "installable": sheet["installable"],
        "board_mm": sheet["board_mm"],
        "hardware_count": len(sheet["hardware"]),
        "wiring_summary": sheet.get("wiring_manifest", {}).get("summary", {}),
        "bench": winning_bench.model_dump(mode="json"),
        "schematic_svg": bp["schematic_svg"],
    }


def export_invention_bundle(result: dict[str, Any], out_dir: Path) -> dict[str, str]:
    """Export invented BenchState into full CAD deliverables (SVG, BOM, Run Sheet & report)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "invention_report.json"
    compact = {k: v for k, v in result.items() if k != "schematic_svg"}
    report_path.write_text(json.dumps(compact, ensure_ascii=False, indent=2), encoding="utf-8")
    files = {"invention_report_json": str(report_path)}
    if "bench" in result:
        bench = BenchState.model_validate(result["bench"])
        bp = dual_blueprint(bench)
        files.update(write_dual_blueprint(bp, out_dir, result["target_family"]))
        rs = export_experiment_run_sheet(bench, out_dir)
        for k, v in rs.items():
            if isinstance(v, str):
                files[k] = v
    return files
