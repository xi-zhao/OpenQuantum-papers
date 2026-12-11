"""Public frontier contracts. Detector order is ascending detector ID throughout an episode."""

from functools import partial
import math
import numpy as np
from liangguang.physics.jones import hwp_matrix

from liangguang.core.catalog import COMPONENT_CATALOG, CORE_EQUIPMENT_TYPES
from liangguang.core.types import BenchState, ComponentType, TaskSpec, TaskTier

z, x = 1 / math.sqrt(3), math.sqrt(2 / 3)
TETRA = [[z, x, 0], [z, -x, 0], [-z, 0, x], [-z, 0, -x]]  # Z, X, Y
DOMAIN = [[0.45, 0.75], [0.8, 1.15]]  # beta, phi (radians)
CONTRACTS = {
    "l5_bian_sic_povm": (
        "四端口四面体 SIC-POVM",
        "SIC POVM",
        "以固定端口测量四面体效应，绝对探测效率至少 45%。",
        {
            "stokes_axes": TETRA,
            "outputs": 4,
            "port_order": "ascending APD id",
            "thresholds": {
                "max_prob_err": 0.02,
                "min_similarity": 0.985,
                "completeness_residual": 1e-8,
                "throughput": 0.45,
                "geometry_error": 0.08,
            },
        },
    ),
    "l5_gao_yang_lee_mzi": (
        "杨–李配分函数干涉测量",
        "Yang-Lee interferometry",
        "平衡参考臂，测量 exp(−βH) 的迹并通过遮挡与延迟对照。",
        {
            "transfer_family": "exp(-beta*(cos(phi)*X+i*sin(phi)*Z))",
            "generator_terms": [["X", "cos", [1, 0]], ["Z", "sin", [0, 1]]],
            "domain": DOMAIN,
            "thresholds": {
                "abs_err": 0.05,
                "max_fringe_error": 0.05,
                "blocked_fringe": 0.02,
                "shifted_fringe": 0.02,
            },
            "outputs": 2,
            "controller": "control_grid on each evolution optic: bilinear uniform rectangular setpoint grid (2 to 16 per axis) indexed by beta then phi; angles and mirror phases in degrees, PBS t_v and BS reflectivity in intensity. Scale by largest singular value.",
        },
    ),
    "l5_xue_revival_qw": (
        "时间依赖量子行走复现",
        "Time-dependent revival",
        "四步或六步演化，逐步检验空间分布与末态偏振。",
        {"depths": [4, 6]},
    ),
    "l5_xiao_nhse_walk": (
        "非厄米趋肤行走",
        "Non-Hermitian skin walk",
        "检验有损边界积累与去损耗对照。",
        {"control": "unity PPBS", "min_layers": 4, "direction": "left"},
    ),
    "l5_zhu_quantum_switch": (
        "单次黑箱量子开关",
        "Single-use quantum switch",
        "对易与反对易黑箱须在两个端口呈现相反干涉。",
        {"strict_single_use": True, "slots": ["slot_A", "slot_B"]},
    ),
    "l5_gao_chiral_dissipation": (
        "手性耗散纠缠态制备",
        "Chiral dissipative entanglement",
        "在噪声输入与正反循环下验证符合层析和无条件成功率。",
        {
            "protocol_compilation": "Local filter cycles or engineered parity pumping via paired PBS reservoir_id and reservoir_rate, cycle_index, duration, and waveplate drive_angle_rad",
            "input_calibration": {"nominal_angle_deg": 42, "visibility_range": [0.95, 0.99]},
            "thresholds": {
                "direction_trace_distance": 0.75,
                "min_bell_fidelity": 0.90,
                "unconditional_pair_success": 0.05,
            },
            "cycle_drive": "cycle_track and consecutive cycle_index on repeated waveplates or dump PPBS. Reverse the same drive table. CW target psi_minus, CCW phi_plus.",
        },
    ),
}


def calibrated_params(component, chiral, task_id=""):
    """Nominal factory settings. Spatial routing can change at installation."""
    fixed = dict(COMPONENT_CATALOG[component.type].default_params)
    if chiral and component.type == ComponentType.PPKTP:
        fixed["spdc_mode"] = "entangled"
    if component.type == ComponentType.APD:
        fixed["rel_efficiency"] = 1.0
    ignored = (
        {"physical_id", "arm"}
        if component.type == ComponentType.APD
        else {"physical_id", "emit_dir", "idler_dir"}
    )
    if task_id == "custom_multiphoton_hom" and component.type == ComponentType.PPKTP:
        fixed["spdc_mode"] = "entangled"
        ignored.update(("fock_photons","input_modes","signal_pol","idler_pol"))
    for key, value in component.params.items():
        if key not in ignored and (key not in fixed or value != fixed[key]):
            raise ValueError(f"Frozen {component.type.value} calibration: {key}")
    return {**fixed, **component.params}


def check_calibration(bench, task_id):
    for c in bench.components:
        if c.type in (ComponentType.PPKTP, ComponentType.APD):
            calibrated_params(c, task_id.endswith("chiral_dissipation"), task_id)


def _build(task_id, seed):
    from .curriculum import TaskInstance

    title, english, goal, protocol = CONTRACTS[task_id]
    protocol = dict(protocol)
    truth = {"verifier_type": "frontier"}
    if task_id.endswith("revival_qw"):
        truth["coin_angles_deg"] = {}
        protocol["depth_targets"] = {}
        for depth in protocol["depths"]:
            angles = [90.0 * i / depth for i in range(depth)]
            truth["coin_angles_deg"][depth] = angles
            profiles, coins = {}, {}
            for label, ket in [("H", [1, 0]), ("R", np.array([1, 1j]) / np.sqrt(2))]:
                wave = np.array([ket], complex)
                profiles[label] = []
                for theta in angles:
                    rotated = wave @ hwp_matrix(theta).T
                    wave = np.zeros((len(rotated) + 1, 2), complex)
                    wave[:-1, 0], wave[1:, 1] = rotated[:, 0], rotated[:, 1]
                    profiles[label].append((abs(wave) ** 2).sum(axis=1).tolist())
                central = wave[len(angles) // 2]
                rho = np.outer(central, central.conj())
                coins[label] = [rho.real.tolist(), rho.imag.tolist()]
            protocol["depth_targets"][str(depth)] = dict(spatial_profiles=profiles, final_coin_density=coins)
    source_cal = dict(COMPONENT_CATALOG[ComponentType.PPKTP].default_params)
    if task_id.endswith("chiral_dissipation"):
        source_cal["spdc_mode"] = "entangled"
    protocol.update(
        source_calibration=source_cal,
        detector_calibration={**COMPONENT_CATALOG[ComponentType.APD].default_params, "rel_efficiency": 1.0},
    )
    stock = {kind.value: 16 for kind in CORE_EQUIPMENT_TYPES}
    stock.update(PPKTP=1, APD=protocol.get("outputs", 12), BD=36, HWP=36)
    spec = TaskSpec(
        task_id=task_id,
        title=title,
        title_en=english,
        tier=TaskTier.L5,
        category="薛鹏组前沿从零搭建",
        description=goal,
        goal_summary=goal,
        difficulty=5,
        max_steps=80,
        max_photon_budget=2_000_000,
        max_integration_s=60,
        max_total_components=64,
        component_budget=stock,
        blind_mode=True,
        target_metadata={**protocol, "detector_qe": 0.65, "source": "810 nm calibrated PPKTP"},
    )
    return TaskInstance(spec, seed, BenchState(width=36, height=14), goal, truth)


FRONTIER_TASK_REGISTRY = {key: partial(_build, key) for key in CONTRACTS}
