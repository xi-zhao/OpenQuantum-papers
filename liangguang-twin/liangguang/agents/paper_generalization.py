"""Public paper-inspired contracts, blank-board policies and terminal-only grading."""

from contextlib import nullcontext
from dataclasses import asdict, dataclass
from itertools import product
import json
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from liangguang.agents.baselines import OpenAICompatibleLLMAgent
from liangguang.agents.frontier_benchmark import BudgetSpent, Meter, _tree, _walk_search
from liangguang.env.environment import LiangGuangEnv
from liangguang.paths import data_dir
from liangguang.physics.bench_examples import pair_interferometer, qplate_chain
from liangguang.core.types import BenchState, ComponentSpec
from liangguang.physics.continuous_ray import (
    ContinuousBench,
    ContinuousRayEngine,
    fabry_perot_cavity,
)
from liangguang.physics.oam_bench import simulate_oam_bench
from liangguang.trajectories.store import atomic_write, _history_lock
from liangguang.verifier.frontier import holdout_id


@dataclass(frozen=True)
class Paper:
    task_id: str
    citation: str
    doi: str
    system: str
    family: str
    contract: str
    error_metric: str
    environment: str


PAPERS = (
    Paper(
        "paper_bian2015_tetra_povm",
        "Bian et al., PRL 114, 203602 (2015)",
        "10.1103/PhysRevLett.114.203602",
        "单光子",
        "target_povm",
        "四个四面体效应、固定端序、同一效率标定。最大概率误差 < 0.02。",
        "max_prob_err",
        "l5_bian_sic_povm",
    ),
    Paper(
        "paper_xue2015_qw_revival",
        "Xue et al., PRL 114, 140502 (2015)",
        "10.1103/PhysRevLett.114.140502",
        "单光子",
        "target_distribution",
        "拟合公开的 H/R 逐步分布及末态偏振，中心复苏概率 > 0.90。",
        "intermediate_distribution_error",
        "l5_xue_revival_qw",
    ),
    Paper(
        "paper_xiao2020_nhse_walk",
        "Xiao et al., Nature Physics 16, 761 (2020)",
        "10.1038/s41567-020-0836-6",
        "单光子",
        "lossy_walk",
        "至少四层，左边界积累，去损耗对照质心漂移 < 0.25 格。",
        "control_drift",
        "l5_xiao_nhse_walk",
    ),
    Paper(
        "paper_hong1987_hom_dip",
        "Hong, Ou & Mandel, PRL 59, 2044 (1987)",
        "10.1103/PhysRevLett.59.2044",
        "双光子 HOM",
        "multiphoton_hom",
        "等光程零符合，移动单臂镜 1 mm 后符合概率回到 0.50 ± 0.02。",
        "coincidence_probability",
        "multiphoton_hom",
    ),
    Paper(
        "paper_cardano2015_oam_walk",
        "Cardano et al., Science Advances 1, e1500087 (2015)",
        "10.1126/sciadv.1500087",
        "光子 OAM",
        "oam_walk",
        "三级 q-plate，ℓ = −3、−1、1、3 的目标概率为 1/8、1/8、5/8、1/8，TVD ≤ 0.03。",
        "tvd",
        "oam_walk",
    ),
    Paper(
        "paper_gao2026_chiral_lindblad",
        "Gao et al., PRL (2026)",
        "10.1103/gwj5-2932",
        "开放系统",
        "chiral_lindblad",
        "HV 与 I/4 各经同一共享浴，正向收敛到 Ψ−、反向到 Φ+。最小保真度 > 0.92，要求 CPTP。",
        "max_steady_trace_distance",
        "l5_gao_chiral_dissipation",
    ),
)
CAVITY = Paper(
    "paper_fabry_perot_etalon",
    "Pérot & Fabry, Bulletin astronomique 16 (1899)",
    "10.3406/bastr.1899.11401",
    "连续腔",
    "continuous_cavity",
    "在 810 nm 共振，按指定自由光谱范围和反共振透射率合成对称无损腔。",
    "max_power_error",
    "continuous",
)
SOLVERS = ("random_blind", "structured_blind", "llm")
BASENAMES = ("paper_generalization_report.json", "paper_generalization_report.md")
SCOPE = (
    "六项主考题与一项连续腔附题均在本项目 PPO 训练集外。目标是论文启发的公开可观测量。"
    "数字容差、移台距离、有效储库和校准参数属于本平台。结构策略共享光路族、器件模型和物理搜索先验。"
    "公开论文与已有 L5 合同可被预先了解，外部模型的预训练覆盖未知。空板基线直接交卷。"
)


def _reset(env, paper, seed):
    if paper == CAVITY:
        return env.reset(preset_id="blank", seed=seed)
    if paper.environment.startswith("l5_"):
        return env.reset(task_id=paper.environment, seed=seed)
    return env.reset(custom_spec={"family": paper.environment}, seed=seed)


def _public_contract(paper, obs, seed):
    if paper == CAVITY:
        return _cavity_contract(seed)
    metadata = dict(obs.target_metadata)
    if paper.family == "chiral_lindblad":
        metadata.update(
            initial_states=["HV", "I/4"],
            target_kets={"CW": [0, 1, -1, 0], "CCW": [1, 0, 0, 1]},
        )
        metadata["thresholds"] = dict(
            metadata["thresholds"],
            min_bell_fidelity=0.92,
            direction_trace_distance=0.85,
            max_steady_trace_distance=0.05,
        )
    if paper.family == "multiphoton_hom":
        metadata.update(target_coincidence=0.0, shifted_target=0.5, stage_shift_mm=1)
    return metadata


def list_paper_generalization_tasks():
    return [
        dict(
            **asdict(p),
            public_protocol=_public_contract(p, _reset(LiangGuangEnv(), p, 42), 42),
        )
        for p in PAPERS
    ]


def _synthesize_reservoir(public):
    """Compile a drive on either side of a singlet-pumping segment from the desired Bell pair."""
    dark = np.array([0, 1, -1, 0]) / np.sqrt(2)
    pauli = {
        "I": np.eye(2),
        "X": [[0, 1], [1, 0]],
        "Y": [[0, -1j], [1j, 0]],
        "Z": np.diag([1, -1]),
    }
    components = [
        ComponentSpec(
            id="pair", type="PPKTP", x=1, y=1, params={"spdc_mode": "entangled"}
        )
    ]
    stage = 0
    # Last pulse on each traversal sets the corresponding readout basis.
    for operation in ("CCW", "pump", "CW"):
        position = 3 + 2 * stage
        if operation == "pump":
            rate = -2 * math.log((1 - public["thresholds"]["min_bell_fidelity"]) / 10)
            for arm, (x, y) in enumerate(((position, 1), (1, position))):
                components.append(
                    ComponentSpec(
                        id=f"bath{arm}",
                        type="PBS",
                        x=x,
                        y=y,
                        params=dict(
                            reservoir_id="shared",
                            reservoir_rate=rate,
                            cycle_index=stage,
                            beam_dump_reflected=True,
                        ),
                    )
                )
        else:
            ket = np.asarray(public["target_kets"][operation])
            axis = max(
                pauli, key=lambda a: abs(ket @ np.kron(pauli[a], np.eye(2)) @ dark)
            )
            if axis == "I":
                continue
            components.append(
                ComponentSpec(
                    id=f"pulse{stage}",
                    type="HWP",
                    x=position,
                    y=1,
                    params=dict(
                        drive_axis=axis, drive_angle_rad=math.pi, cycle_index=stage
                    ),
                )
            )
        stage += 1
    position = 3 + 2 * stage
    components.extend(
        [
            ComponentSpec(id="A", type="APD", x=position, y=1),
            ComponentSpec(id="B", type="APD", x=1, y=position),
        ]
    )
    return BenchState(components=components)


def _structured(obs, rng):
    public = obs.target_metadata
    if "stokes_axes" in public or "depths" in public or "min_layers" in public:
        meter = Meter(12000)
        try:
            graph = (
                _tree(obs, rng, True, meter)
                if "stokes_axes" in public
                else _walk_search(obs, True, meter, rng)
            )
        except BudgetSpent:
            graph = meter.incumbent
        if graph is None:
            return {"action_type": "submit_solution", "params": {}}
        return {
            "action_type": "apply_optical_graph",
            "params": {"graph": graph.model_dump()},
        }
    if "cycle_drive" in public:
        bench = _synthesize_reservoir(public)
    elif "oam_distribution" in public["custom_spec"]:
        target = public["custom_spec"]["oam_distribution"]
        depth = max(abs(int(k)) for k in target)

        def mismatch(angles):
            rows = simulate_oam_bench(qplate_chain(angles), grid_size=8)["distribution"]
            actual = {str(r["l"]): r["prob"] for r in rows}
            return sum(
                abs(actual.get(k, 0) - target.get(k, 0))
                for k in actual.keys() | target.keys()
            )

        angles = min(product((0, 45), repeat=depth), key=mismatch)
        bench = qplate_chain(angles)
    else:
        # Minimize (T-R)^2 at equal delay; geometry gives equal arms.
        reflectivity = min(
            np.linspace(0.1, 0.9, 17),
            key=lambda r: abs((1 - 2 * r) ** 2 - public["target_coincidence"]),
        )
        bench = pair_interferometer(
            float(reflectivity), span=int(rng.integers(5, 9)), filter_width=None
        )
    operations = [
        dict(
            op="place",
            **c.model_dump(mode="json", include={"id", "type", "x", "y", "params"}),
        )
        for c in bench.components
    ]
    return {"action_type": "batch_edit", "params": {"operations": operations}}


def _cavity_contract(seed):
    rng = np.random.default_rng(seed)
    r = rng.uniform(0.5, 0.8)
    return dict(
        fsr_hz=299792458000 / (2 * rng.uniform(30, 80)),
        antiresonance_T=((1 - r) / (1 + r)) ** 2,
        wavelength_nm=810,
        ports=["R", "T"],
        phase_optic="M2",
        schema=ContinuousBench.model_json_schema(),
        constraints="One source, two BS mirrors and two APDs. Power and relative FSR error < 1e-6.",
        submission="submit_solution with params.continuous_bench (ContinuousBench JSON)",
    )


def _grade_cavity(candidate, contract):
    if candidate is None:
        return {}
    try:
        bench = ContinuousBench.model_validate(candidate)
        if sorted(o.type for o in bench.optics) != ["APD", "APD", "BS", "BS", "PPKTP"]:
            return {}
        mirrors = [o for o in bench.optics if o.type == "BS"]
        if (
            bench.wavelength_nm != 810
            or bench.coherence_length_um is not None
            or any(
                set(o.params)
                - {"reflectivity", "phase_deg", "emit_deg", "polarization"}
                for o in bench.optics
            )
        ):
            return {}
        tuner = next(o for o in mirrors if o.id == "M2")
        phi = tuner.params.get("phase_deg", 0)
        anti = math.sqrt(contract["antiresonance_T"])
        r = (1 - anti) / (1 + anti)
        errors, spacings = [], []
        for phase in (0, 29, 77, 113, 180):
            tuner.params["phase_deg"] = phi + phase
            result = ContinuousRayEngine.simulate(bench)
            expected = (1 - r) ** 2 / (
                1 + r * r - 2 * r * math.cos(math.radians(phase))
            )
            errors.extend(
                [
                    abs(result["detectors"]["T"] - expected),
                    abs(result["detectors"]["R"] - 1 + expected),
                ]
            )
            spacings.append(abs((result["fsr_hz"] or 0) / contract["fsr_hz"] - 1))
        return dict(max_power_error=max(errors), relative_fsr_error=max(spacings))
    except (KeyError, ValueError, StopIteration, ArithmeticError):
        return {}


def _episode(paper, solver, seed, kwargs):
    start = perf_counter()
    env = LiangGuangEnv()
    cavity = paper == CAVITY
    obs = _reset(env, paper, seed)
    candidate = None
    diagnostics = []
    public = _public_contract(paper, obs, seed)

    def public_obs(observation):
        return observation.model_copy(
            update=dict(
                task_id=paper.task_id,
                task_prompt=paper.contract,
                target_metadata=public,
                hide_exact_probs=True,
            )
        )

    if solver == "llm":
        agent = OpenAICompatibleLLMAgent(**kwargs)
        agent.reset(public_obs(obs))
        while not obs.done:
            action = agent.act(public_obs(obs))
            if cavity:
                if action.action_type == "submit_solution":
                    candidate = action.params.get("continuous_bench")
                break
            obs = env.step(action)[0]
        diagnostics = agent.diagnostics
    elif solver == "structured_blind":
        if cavity:
            a = math.sqrt(public["antiresonance_T"])
            candidate = fabry_perot_cavity(
                (1 - a) / (1 + a), 299792458000 / (2 * public["fsr_hz"])
            ).model_dump()
        else:
            obs = env.step(_structured(public_obs(obs), np.random.default_rng(seed)))[0]
    if cavity:
        metrics = _grade_cavity(candidate, public)
        passed = bool(metrics and max(metrics.values()) < 1e-6)
        ready = False  # The continuous engine exports only its physical-mm drawing.
    else:
        if not obs.done:
            env.step({"action_type": "submit_solution"})
        v = env.last_verification
        metrics = dict(v.metrics) if v else {}
        extra = (
            paper.family != "chiral_lindblad"
            or metrics.get("dynamic_protocol_compiled") == 1
        ) and (paper.family != "oam_walk" or metrics.get("qplates") == 3)
        passed = bool(
            extra and v and v.hard_constraints_passed and metrics.get("physics_passed")
        )
        ready = bool(passed and v.passed and metrics.get("dual_svg_valid"))
    return dict(
        seed=seed,
        physics_passed=passed,
        build_ready=ready,
        metrics=metrics,
        wall_time_s=perf_counter() - start,
        diagnostics=diagnostics,
        **({"model": agent.model} if solver == "llm" else {}),
    )


def run_paper_generalization_benchmark(
    solvers=SOLVERS[:2], seeds=(42, 101), llm_kwargs=None
):
    if not solvers or len(set(solvers)) != len(solvers) or set(solvers) - set(SOLVERS):
        raise ValueError("Select distinct solvers from " + ", ".join(SOLVERS))
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or any(type(s) is not int or s < 0 for s in seeds)
    ):
        raise ValueError("Provide distinct nonnegative integer seeds")

    def grade(paper):
        scores = {}
        for solver in solvers:
            runs = [_episode(paper, solver, seed, llm_kwargs or {}) for seed in seeds]
            errors = [
                r["metrics"][paper.error_metric]
                for r in runs
                if paper.error_metric in r["metrics"]
            ]
            scores[solver] = dict(
                physics_pass_rate=sum(r["physics_passed"] for r in runs) / len(runs),
                build_ready_rate=sum(r["build_ready"] for r in runs) / len(runs),
                mean_wall_time_s=sum(r["wall_time_s"] for r in runs) / len(runs),
                mean_error=sum(errors) / len(errors) if errors else None,
                measured=len(errors),
                runs=runs,
            )
        return dict(
            **asdict(paper),
            scores=scores,
            public_protocol=(
                [_cavity_contract(s) for s in seeds]
                if paper == CAVITY
                else _public_contract(
                    paper, _reset(LiangGuangEnv(), paper, seeds[0]), seeds[0]
                )
            ),
        )

    return dict(
        scope=SCOPE,
        holdout_id=holdout_id(),
        seeds=list(seeds),
        solvers=list(solvers),
        tasks=[grade(p) for p in PAPERS],
        supplement=grade(CAVITY),
    )


def frozen_dirs():
    root = Path(__file__).resolve().parents[1]
    bundled = root / "_bundled/benchmarks"
    return (
        Path(os.environ.get("LIANGGUANG_BUNDLED_BENCHMARKS_DIR", bundled)),
        bundled,
        root.parent / "data/benchmarks",
    )


def read_paper_report(directory=None):
    for root in (directory or data_dir() / "benchmarks/runs", *frozen_dirs()):
        path = root / BASENAMES[0]
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    raise FileNotFoundError(BASENAMES[0])


def check_output(directory, *, freeze=False):
    directory = Path(directory).resolve()
    if not freeze and directory in {
        d.resolve() for d in (*frozen_dirs(), data_dir() / "benchmarks")
    }:
        raise ValueError(
            "Choose a run directory outside the frozen benchmark directory"
        )
    return directory


def save_report(report, directory, *, freeze=False):
    directory = check_output(directory, freeze=freeze)
    lines = [
        "# 公开论文目标盲测",
        "",
        report["scope"],
        "",
        "种子 "
        + ", ".join(map(str, report["seeds"]))
        + "。误差均值仅含有读数的提交，空板记为缺测。",
        "",
        "| 论文与体系 | 物理目标 | 策略 | 通过率 | 双蓝图 | 误差指标 | 均值 | 平均秒 |",
        "|---|---|---|---:|---:|---|---:|---:|",
    ]
    for task in [*report["tasks"], report["supplement"]]:
        for solver, row in task["scores"].items():
            error = "—" if row["mean_error"] is None else f"{row['mean_error']:.5g}"
            lines.append(
                f"| [{task['citation']}](https://doi.org/{task['doi']}) · {task['system']} | "
                f"{task['contract']} | {solver} | {row['physics_pass_rate']:.1%} | "
                f"{row['build_ready_rate']:.1%} | {task['error_metric']} | {error} | {row['mean_wall_time_s']:.3f} |"
            )
    with nullcontext() if freeze else _history_lock(directory / BASENAMES[0]):
        atomic_write(directory / BASENAMES[1], "\n".join(lines) + "\n")
        atomic_write(
            directory / BASENAMES[0],
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        )
