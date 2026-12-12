"""Seeded landmark calibration challenges. Only the advertised controls may move."""

from functools import partial
import math

import numpy as np

from liangguang.core.types import TaskSpec, TaskTier
from liangguang.physics.multidof_presets import MULTIDOF_PRESETS, optic

# task, discovery template, physical reference, public acceptance criteria
CHALLENGES = {
    "md_franson_chsh": (
        "franson",
        "dof_franson_time_bin",
        {"visibility": 0.98, "chsh": 2.75, "max_side_peak_error": 1e-6},
    ),
    "md_qfp_freq_hadamard": (
        "qfp",
        "dof_qfp_freq_hadamard",
        {
            "gate_fidelity": 0.995,
            "success_probability": 0.95,
            "max_completeness_residual": 1e-6,
        },
    ),
    "md_oam_parity_and_spin_orbit": (
        "oam_parity",
        "dof_oam_parity_sorter",
        {"parity_contrast": 0.99, "spin_orbit_fidelity": 0.99},
    ),
    "md_3d_spatial_walk": (
        "walk_3d",
        "dof_3d_2d_walk",
        {"bhattacharyya": 0.99, "max_completeness_residual": 1e-6},
    ),
    "md_hyperentangled_bsm": (
        "hyper_bsm",
        "dof_hyperentangled_bsm",
        {"worst_bell_accuracy": 0.98},
    ),
    "md_cv_epr_squeezed_metrology": (
        "cv_epr",
        "dof_cv_epr_squeezed",
        {
            "max_duan_simon_normalized": 1.0,
            "min_qfi_over_sql": 2.0,
            "min_uncertainty_eigenvalue": -1e-9,
        },
    ),
}
TEMPLATES = {template: task for task, (template, _, _) in CHALLENGES.items()}


def reference(task):
    _, preset, _ = CHALLENGES[task]
    bench = MULTIDOF_PRESETS[preset]["builder"]()
    if task == "md_cv_epr_squeezed_metrology":
        # Fold both EPR rails onto the same lossless coupler. Its differential-phase
        # generator is evaluated on all input photons, including both source modes.
        alice, bob = bench.get_component("alice"), bench.get_component("bob")
        alice.x, alice.y = 7, 5
        bob.x, bob.y = 5, 7
        turn = dict(orientation=chr(92))
        bench.components.extend(
            [
                optic(
                    "MIRROR",
                    x,
                    y,
                    reflectivity=1.0,
                    transmission=1.0,
                    phase_shift_deg=0.0,
                    **turn,
                )
                for x, y in ((5, 2), (2, 5))
            ]
        )
        bench.components.append(
            optic("BS", 5, 5, id="mix", reflectivity=0.0, transmission_loss=0.0, **turn)
        )
        protocol = bench.graph_metadata["protocol"]
        for c in bench.components[3:]:
            protocol["modules"][1]["members"].append(c.id)
            protocol["hardware_roles"][c.id] = "fixed"
        for c in bench.components:
            if c.type.value == "HOMODYNE":
                c.params.update(lo_phase_deg=0.0, n_samples=0)
    return bench


def control(c):
    """Each tunable device exposes one physical control on these fixed benches."""
    return {
        "DELAY_LINE": "phase_deg",
        "HWP": "angle_deg",
        "QPLATE": "delta_deg",
        "DOVE": "angle_deg",
        "HOMODYNE": "lo_phase_deg",
        "PULSE_SHAPER": "spectral_phases_deg",
        "BD": "displacement_dir",
        "BS": "reflectivity",
        "EOM": "rf_mod_depth_rad" if c.params.get("mode") == "rf_freq" else "angle_deg",
    }.get(c.type.value)


EDITABLE = {
    "franson": {"DELAY_LINE", "EOM"},
    "qfp": {"EOM", "PULSE_SHAPER"},
    "oam_parity": {"DOVE", "QPLATE"},
    "walk_3d": {"HWP", "BD"},
    "hyper_bsm": {"HWP"},
    "cv_epr": {"HOMODYNE", "BS"},
}


def build(task, seed):
    from .curriculum import TaskInstance

    template, preset_id, thresholds = CHALLENGES[task]
    preset = MULTIDOF_PRESETS[preset_id]
    bench = reference(task)
    rng = np.random.default_rng(seed)
    knobs = {}
    for c in bench.components:
        c.locked = True
        key = control(c) if c.type.value in EDITABLE[template] else None
        c.locked_params = sorted(c.params.keys() - {key})
        if key is None:
            continue
        knobs[c.id] = key
        value = c.params.get(key, 1 if key == "displacement_dir" else 0)
        if key in ("spectral_phases_deg","bin_phases_deg","bin_angles_deg"):
            value = {k: float(rng.uniform(50, 105)) for k in value}
        elif key == "rf_mod_depth_rad":
            value = float(rng.uniform(0.15, 0.44))
        elif key == "reflectivity":
            value = float(rng.uniform(0.09, 0.15))
        elif key == "displacement_dir":
            value = -1
        elif template == "hyper_bsm":
            if c.x > 16:
                value += float(rng.uniform(15, 25))
        elif template == "franson":
            if key == "phase_deg":
                c.hidden_params["delay_bias_deg"] = float(rng.uniform(22, 45))
        else:
            value += float(rng.uniform(28, 48))
        c.params[key] = value
    descriptions = {
        "franson": "锁定双端中央时隙。以 0/90° 和 −45/45° 四组附加相位测量 CHSH，并核对两侧峰。",
        "qfp": "输入频箱 0、1，目标矩阵为 [[1,1],[1,-1]]/√2，泄漏计入子空间成功率。",
        "oam_parity": "水平偏振入射，q=½ 全转换产生两支相干圆偏振/OAM 分量。对 ℓ=0、1 验证相反输出端口。",
        "walk_3d": "目标为两轮 H、V 条件位移和 Hadamard 硬币产生的二维分布，保留每个 (y,z) 格点的绝对概率。",
        "hyper_bsm": "四种 Bell 输入逐态盲测。恢复各自的时间箱辅助分析器端口签名，以最差输入准确率验收。",
        "cv_epr": "调节分束器与本振。使实际象限的 [Var(Xa−Xb)+Var(Pa+Pb)]/2 小于 1，或使分束器输出差分相位 QFI 达到总输入光子数 SQL 的两倍。",
    }
    goal = ", ".join(f"{k} {v:g}" for k, v in thresholds.items())
    spec = TaskSpec(
        task_id=task,
        tier=TaskTier.MULTIDOF,
        title=preset["name"],
        title_en=preset["name_en"],
        category="多自由度校准",
        description=descriptions[template],
        goal_summary=goal,
        max_total_components=len(bench.components),
        target_metadata=dict(controls=knobs, thresholds=dict(thresholds)),
        max_steps=100,
    )
    return TaskInstance(
        spec,
        seed,
        bench,
        f"{descriptions[template]} 目标 {goal}。",
        {"verifier_type": "multidof"},
    )


def check_controls(initial, candidate, knobs):
    """Compare the entire bench after normalizing just the permitted control values."""
    copy = candidate.model_copy(deep=True)
    for cid, key in knobs.items():
        c = copy.get_component(cid)
        if c is None or key not in c.params:
            raise ValueError(f"Missing calibration control {cid}.{key}")
        val = c.params[key]
        if key in ("spectral_phases_deg","bin_phases_deg","bin_angles_deg"):
            if not isinstance(val, dict) or set(val) != set(
                initial.get_component(cid).params[key]
            ):
                raise ValueError("Keep the calibrated spectral-bin support")
            values = val.values()
        else:
            values = [val]
        if not all(
            type(v) in (float, int) and math.isfinite(v) and abs(v) <= 3600
            for v in values
        ):
            raise ValueError("Expected finite physical control values")
        if (
            (key == "displacement_dir" and val not in (-1, 1))
            or (key == "reflectivity" and not 0 <= val <= 1)
            or (key == "rf_mod_depth_rad" and abs(val) > 2)
        ):
            raise ValueError(f"Invalid {key}")
        c.params[key] = initial.get_component(cid).params[key]
    if initial != copy:
        raise ValueError("Locked source, optics, geometry or bench calibration changed")


MULTIDOF_TASK_REGISTRY = {task: partial(build, task) for task in CHALLENGES}
