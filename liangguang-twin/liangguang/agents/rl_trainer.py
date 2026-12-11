"""Small, on-policy NumPy PPO experiments over numeric Gym action options.

All policies share the rail-placement vocabulary or the measurement instrument.
Only the sampled choices are learned. Tomography uses public Jones calibration
and counts with a shared least-squares readout. Reproduce with python -m liangguang.agents.rl_trainer.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import permutations, product
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.stats import binomtest, t as student_t

from liangguang.verifier.frontier import frozen_replay_probes
from liangguang.paths import data_dir
from liangguang.env.environment import LiangGuangEnv
from liangguang.env.gym_wrapper import GymnasiumOpticalEnv, KINDS
from liangguang.physics.jones import hwp_matrix, qwp_matrix, PAULI_X, PAULI_Y, PAULI_Z
from liangguang.physics.jones import jones_to_stokes, state_vector
from liangguang.tasks.custom import ComplexMatrix, CustomDesignSpec


ORDERS = list(permutations(("PPKTP", "plate", "APD")))
STACKS = [("HWP",), ("QWP", "HWP")]
ANGLES = np.arange(0, 91, 2)
BASES = list(product((0, 45), (0, 22)))
KIND = {k.value: i for i, k in enumerate(KINDS)}
DIM = 10
TRAIN = tuple(range(24))
TEST = tuple(range(8100, 8132))
QST_TEST = tuple(range(9100, 9132))
INIT_SEEDS = (101, 202, 303, 404, 505)
DOMAINS = (
    "same_angle_single_plate",
    "shifted_angle_single_plate",
    "same_angle_double_plate",
    "shifted_angle_double_plate",
)
EPOCHS, BATCH = 28, 24


def stokes(angle, double):
    operator = hwp_matrix(angle)
    if double:
        operator = operator @ qwp_matrix(22)
    s = jones_to_stokes(operator[:, 0])
    return [s.s1, s.s2, s.s3]


CALIBRATION = np.array(
    [[stokes(a, double) for a in ANGLES] for double in (False, True)]
)


@lru_cache(maxsize=256)
def target(seed, domain):
    bounds = (25, 40) if domain.startswith("shifted") else (3, 20)
    angle = np.random.default_rng(seed).uniform(*bounds)
    return CustomDesignSpec(
        family="target_state", bloch=stokes(angle, "double" in domain)
    ), angle


def basis_axes():
    axes = []
    for q, h in BASES:
        row = (hwp_matrix(h) @ qwp_matrix(q))[0]
        axes.append([(row @ p @ row.conj()).real for p in (PAULI_X, PAULI_Y, PAULI_Z)])
    return np.array(axes)


AXES = basis_axes()


def probs(features, theta):
    scores = features @ theta
    weights = np.exp(scores - scores.max())
    return weights / weights.sum()


@dataclass
class Episode:
    env: GymnasiumOpticalEnv
    obs: dict
    theta: np.ndarray
    rng: np.random.Generator
    mode: str
    choices: list = field(default_factory=list)
    rewards: list = field(default_factory=list)
    invalid: int = 0
    report: dict = field(default_factory=dict)

    def choose(self, features, mask=None):
        legal = np.arange(len(features)) if mask is None else np.flatnonzero(mask)
        if len(legal) == 0:
            raise ValueError("No legal policy options")
        features = features[legal]
        p = probs(features, self.theta)
        if self.mode == "random":
            p = np.full(len(p), 1 / len(p))
        choice = int(
            p.argmax() if self.mode == "greedy" else self.rng.choice(len(p), p=p)
        )
        self.choices.append((len(self.rewards), features, choice, p[choice]))
        return int(legal[choice])

    def step(self, verb, kind=0, idx=0, x=0, y=0, setting=0):
        # Check every primitive immediately before dispatch, including options
        # expanded into several consecutive steps.
        if not self.obs["action_mask"][verb]:
            raise ValueError(f"Unavailable verb {verb}")
        if verb == 0 and not self.obs["inventory_mask"][kind]:
            raise ValueError("Unavailable inventory")
        if verb == 3 and not self.obs["node_action_mask"][2, idx]:
            raise ValueError("Unavailable parameter")
        self.obs, r, done, trunc, info = self.env.step(
            np.array([verb, kind, idx, x, y, setting])
        )
        self.invalid += int(not info["action_ok"])
        self.rewards.append(r)
        if done or trunc:
            self.report = info["verification"]

    def angle(self, name, degrees):
        nodes = self.obs["node_features"][:, KIND[name]]
        idx = np.flatnonzero(nodes * self.obs["node_action_mask"][2])[0]
        self.step(3, idx=int(idx), setting=int(degrees))


def categorical(n, offset):
    features = np.zeros((n, DIM))
    features[:, offset : offset + n] = np.eye(n)
    return features


def design(ep):
    # The common menu includes disconnected rail orders and both calibrated stacks.
    order = ORDERS[ep.choose(categorical(len(ORDERS), 0))]
    goal = ep.obs["custom_goal_tensor"][6:9]
    # Calibrated option features are public for all arms. PPO fits both the
    # topology logits and the weight assigned to angular alignment.
    features = categorical(2, 6)
    features[1, 8] = 4 * abs(goal[2])
    double = ep.choose(features)
    stack = STACKS[double]
    parts = [p for slot in order for p in (stack if slot == "plate" else [slot])]
    for i, name in enumerate(parts):
        ep.step(0, kind=KIND[name], x=2 * i, y=4)
    if double:
        ep.angle("QWP", 22)
    features = np.zeros((len(ANGLES), DIM))
    features[:, 9] = CALIBRATION[double] @ goal
    ep.angle("HWP", ANGLES[ep.choose(features)])
    ep.step(6)


INSTRUMENTS = ("distribution", "povm", "transfer")
INSTRUMENT_TEST = {
    task: tuple(range(10100 + i * 100, 10132 + i * 100))
    for i, task in enumerate(INSTRUMENTS)
}
INSTRUMENT_BATCH = 6
PROBES = ("H", "V", "D")
PRIOR = {
    "distribution": "共享 HWP、互补透射 PPBS 与两端口排列，以及 H/V/D 输入的 Born 概率校准。",
    "povm": "共享 HWP、互补透射 PPBS 与两端口排列，以及实对称二效应的 Pauli 系数校准。",
    "transfer": "共享单轨 HWP、等偏振衰减 PPBS 与单端口排列，以及绝对 Jones 矩阵校准。",
}


def instrument_response(task, angle, transmission):
    plate = hwp_matrix(angle)
    if task == "transfer":
        return np.sqrt(0.992 * 0.985 * transmission) * plate
    return plate.conj().T @ np.diag([transmission, 1 - transmission]) @ plate


@lru_cache(maxsize=256)
def instrument_target(task, seed):
    rng = np.random.default_rng(seed)
    response = instrument_response(task, rng.uniform(4, 40), rng.uniform(0.62, 0.90))
    if task == "transfer":
        fields = {"matrix": ComplexMatrix.from_array(response)}
    elif task == "povm":
        fields = {
            "effects": [
                ComplexMatrix.from_array(e) for e in (response, np.eye(2) - response)
            ]
        }
    else:
        fields = {"distributions": {}}
        for probe in PROBES:
            ket = state_vector(probe)
            prob = float(np.vdot(ket, response @ ket).real)
            fields["distributions"][probe] = [prob, 1 - prob]
    return CustomDesignSpec(family="target_" + task, **fields)


@lru_cache(maxsize=3)
def instrument_calibration(task):
    # Retain the best local calibration in each of six equal angle bands.
    # Every policy receives the same menu, independent of the hidden verifier.
    settings, rows = [], []
    for angle in range(0, 48):
        for level in range(108, 165, 2):
            response = instrument_response(task, angle, level / 180)
            settings.append((angle, level))
            if task == "distribution":
                rows.append(
                    [
                        np.vdot(state_vector(k), response @ state_vector(k)).real
                        for k in PROBES
                    ]
                )
            elif task == "povm":
                a, b = response.real
                rows.append([(a[0] + b[1]) / 2, a[1], (a[0] - b[1]) / 2])
            else:
                rows.append(response.real.ravel())
    return settings, np.array(rows)


def instrument(ep, task):
    order = ORDERS[ep.choose(categorical(len(ORDERS), 0))]
    slots = {"PPKTP": ("PPKTP",), "plate": ("HWP", "PBS"), "APD": ("APD",)}
    parts = [p for slot in order for p in slots[slot]]
    for i, name in enumerate(parts):
        ep.step(0, kind=KIND[name], x=2 * i, y=4)
    if task != "transfer":
        ep.step(0, kind=KIND["APD"], x=2 * parts.index("PBS"), y=1)
    goal = ep.obs["custom_goal_tensor"]
    indices = {
        "distribution": [33, 41, 49],
        "povm": [9, 10, 12],
        "transfer": [81, 82, 83, 84],
    }
    settings, calibration = instrument_calibration(task)
    errors = np.linalg.norm(calibration - goal[indices[task]], axis=1).reshape(6, -1)
    local = errors.argmin(axis=1)
    features = np.zeros((6, DIM))
    features[:, 9] = -10 * errors[np.arange(6), local]
    band = ep.choose(features)
    angle, level = settings[band * errors.shape[1] + local[band]]
    ep.angle("HWP", angle)
    idx = parts.index("PBS")
    ep.step(3, idx=idx, setting=level)
    ep.step(3, kind=1, idx=idx, setting=level if task == "transfer" else 180 - level)
    ep.step(6)


def tomography(ep):
    history, contrasts = [], []
    for _ in range(3):
        features = categorical(len(BASES) + 1, 0)
        for i in range(len(BASES)):
            features[i, 5] = history.count(i)
            features[i, 6] = len(history) / 3
            if history:
                features[i, 7] = float(contrasts[-1]) * (i == history[-1])
        verbs = ep.obs["action_mask"]
        can_collect = (
            verbs[3] and verbs[5] and ep.obs["budget_vec"][2] * 1.5 >= 61 / 181
        )
        idx = ep.choose(features, [can_collect] * len(BASES) + [verbs[10]])
        if idx == len(BASES):
            break
        for name, degree in zip(("QWP", "HWP"), BASES[idx]):
            ep.angle(name, degree)
        ep.step(5, setting=60)
        counts = np.expm1(16 * ep.obs["detector_readouts"][:2, 2].astype(float))
        history.append(idx)
        contrasts.append((counts[0] - counts[1]) / max(counts.sum(), 1))
    bloch = (
        np.linalg.lstsq(AXES[history], contrasts, rcond=1e-6)[0]
        if history
        else np.zeros(3)
    )
    bloch /= max(np.linalg.norm(bloch), 1)
    x, y, setting = np.rint((1 + bloch) * [31.5, 31.5, 90]).astype(int)
    ep.step(10, x=x, y=y, setting=setting)


def rollout(env, task, theta, rng, seed, domain=DOMAINS[0], mode="sample"):
    options = (
        {"custom_spec": target(seed, domain)[0]}
        if task == "design"
        else {"custom_spec": instrument_target(task, seed)}
        if task in INSTRUMENTS
        else {"task_id": "l3_single_qubit_qst"}
    )
    obs, _ = env.reset(seed=seed, options=options)
    ep = Episode(env, obs, theta, rng, mode)
    if task in INSTRUMENTS:
        instrument(ep, task)
    else:
        (design if task == "design" else tomography)(ep)
    return ep


def summarize(episodes):
    return dict(
        n=len(episodes),
        mean_return=float(np.mean([sum(e.rewards) for e in episodes])),
        pass_rate=float(np.mean([e.report["passed"] for e in episodes])),
        mean_physics_score=float(
            np.mean([e.report["physics_score"] for e in episodes])
        ),
        mean_fidelity=float(
            np.mean(
                [
                    e.report["metrics"].get(
                        "fidelity", e.report["metrics"].get("qst_fidelity", 0.0)
                    )
                    for e in episodes
                ]
            )
        ),
        invalid_action_rate=sum(e.invalid for e in episodes)
        / sum(len(e.rewards) for e in episodes),
    )


def train(task, init, shaped=False, mixed=False, epochs=EPOCHS, batch=BATCH):
    rng = np.random.default_rng(init)
    theta = rng.normal(0, 0.015, DIM)
    initial = theta.copy()
    env = GymnasiumOpticalEnv(
        obs_mode="numeric_graph", reward_shaping=shaped, shaping_weight=0.2
    )
    # Tabular state-value baseline by option time, fitted to rollout returns.
    value = np.zeros(18)
    first, second = np.zeros(DIM), np.zeros(DIM)
    iteration = 0
    curve = []
    gamma = 0.95 if task == "design" else 1.0
    for epoch in range(epochs):
        seeds = np.resize(rng.permutation(TRAIN), batch)
        episodes = [
            rollout(
                env, task, theta, rng, int(seed), DOMAINS[2 if mixed and i % 2 else 0]
            )
            for i, seed in enumerate(seeds)
        ]
        curve.append(dict(epoch=epoch + 1, **summarize(episodes)))
        samples, by_step = [], {}
        for ep in episodes:
            returns = np.empty(len(ep.rewards))
            future = 0.0
            for k in reversed(range(len(ep.rewards))):
                future = ep.rewards[k] + gamma * future
                returns[k] = future
            for step, features, a, old in ep.choices:
                samples.append((features, a, old, returns[step] - value[step]))
                by_step.setdefault(step, []).append(returns[step])
        for step, targets in by_step.items():
            value[step] = 0.5 * (value[step] + np.mean(targets))
        for _ in range(5):
            grad = np.zeros(DIM)
            for features, a, old, adv in samples:
                p = probs(features, theta)
                ratio = p[a] / old
                if (adv >= 0 and ratio < 1.2) or (adv < 0 and ratio > 0.8):
                    grad += adv * ratio * (features[a] - p @ features)
            grad /= len(samples)
            iteration += 1
            first = 0.9 * first + 0.1 * grad
            second = 0.999 * second + 0.001 * grad**2
            theta += (
                0.1
                * (first / (1 - 0.9**iteration))
                / (np.sqrt(second / (1 - 0.999**iteration)) + 0.001)
            )
    return initial, theta, curve


def evaluate(task, params, seeds, domain, mode, init):
    env = GymnasiumOpticalEnv(obs_mode="numeric_graph")
    episodes = [
        rollout(env, task, params, np.random.default_rng(s + init), s, domain, mode)
        for s in seeds
    ]
    result = summarize(episodes)
    result["episodes"] = [
        dict(
            seed=seed,
            fidelity=e.report["metrics"].get(
                "fidelity", e.report["metrics"].get("qst_fidelity", 0)
            ),
            **(
                {
                    "physics_score": e.report["physics_score"],
                    "physics_error": e.report["metrics"].get(
                        {
                            "distribution": "tvd",
                            "povm": "max_prob_err",
                            "transfer": "transfer_error",
                        }[task]
                    ),
                }
                if task in INSTRUMENTS
                else {}
            ),
            passed=e.report["passed"],
            net_return=sum(e.rewards),
            steps=len(e.rewards),
            invalid_actions=e.invalid,
        )
        for seed, e in zip(seeds, episodes)
    ]
    return result


REPLAY_KEY = b"frozen-ppo-instrument-probes-v1"


@frozen_replay_probes(REPLAY_KEY)
def run_initialization(init):
    training, experiments = {}, {}
    for task in ("design", "tomography", *INSTRUMENTS):
        arms = (
            ("policy_ppo_sparse", "policy_ppo_shaped", "policy_ppo_mixed_topology")
            if task == "design"
            else ("policy_ppo_trained",)
        )
        params = {}
        training[task] = {}
        for name in arms:
            initial, theta, curve = train(
                task,
                init,
                shaped=name.endswith(("shaped", "topology")),
                mixed=name.endswith("topology"),
                batch=INSTRUMENT_BATCH if task in INSTRUMENTS else BATCH,
            )
            params.update(random_masked=initial, policy_untrained=initial)
            params[name] = theta
            training[task][name] = dict(
                curve=curve,
                theta_before=initial.tolist(),
                theta_after=theta.tolist(),
                parameter_delta_l2=float(np.linalg.norm(theta - initial)),
            )
        experiments[task] = {}
        for domain in DOMAINS if task == "design" else ("unseen",):
            seeds = TEST if task == "design" else INSTRUMENT_TEST.get(task, QST_TEST)
            experiments[task][domain] = {
                name: evaluate(
                    task,
                    theta,
                    seeds,
                    domain,
                    "random" if name == "random_masked" else "greedy",
                    init,
                )
                for name, theta in params.items()
            }
    return dict(init_seed=init, training=training, experiments=experiments)


def statistics(values):
    mean, std = float(np.mean(values)), float(np.std(values, ddof=1))
    half = float(student_t.ppf(0.975, len(values) - 1)) * std / np.sqrt(len(values))
    return dict(mean=mean, std=std, ci95=[mean - half, mean + half])


@frozen_replay_probes(REPLAY_KEY)
def verify_domains():
    env = GymnasiumOpticalEnv(obs_mode="numeric_graph")
    witnesses = {}
    for domain in DOMAINS:
        rows = []
        for seed in TEST:
            spec, angle = target(seed, domain)
            obs, _ = env.reset(seed=seed, options={"custom_spec": spec})
            ep = Episode(env, obs, np.zeros(DIM), np.random.default_rng(seed), "greedy")
            double = "double" in domain
            for i, name in enumerate(("PPKTP", *STACKS[int(double)], "APD")):
                ep.step(0, kind=KIND[name], x=i * 2, y=4)
            if double:
                ep.angle("QWP", 22)
            ep.angle("HWP", round(angle))
            ep.step(6)
            if not ep.report["passed"]:
                raise ValueError((seed, domain, ep.report))
            rows.append(
                dict(
                    seed=seed,
                    angle_deg=angle,
                    passed=True,
                    fidelity=ep.report["metrics"]["fidelity"],
                )
            )
        witnesses[domain] = rows
    return witnesses


@frozen_replay_probes(REPLAY_KEY)
def verify_families():
    """Bracket the first verifier failure along one physical knob per family."""
    diagonal = np.diag([0.75, 0.25])
    specs = [
        CustomDesignSpec(family="target_state", bloch=[0, 1, 0]),
        CustomDesignSpec(
            family="target_transfer", matrix=ComplexMatrix.from_array(qwp_matrix(0))
        ),
        CustomDesignSpec(
            family="target_distribution",
            distributions={"H": [0.75, 0.25], "V": [0.25, 0.75], "D": [0.5, 0.5]},
        ),
        CustomDesignSpec(
            family="target_povm",
            effects=[
                ComplexMatrix.from_array(x) for x in (diagonal, np.eye(2) - diagonal)
            ],
        ),
    ]
    rows = {}
    for spec in specs:
        env = LiangGuangEnv()
        env.reset(custom_spec=spec, seed=71)
        splitter = spec.family in ("target_povm", "target_distribution")
        kind = "PBS" if splitter else "HWP" if spec.bloch else "QWP"
        initial = 0.75 if splitter else 22.5 if spec.bloch else 0.0
        knob = "t_h" if splitter else "angle_deg"
        params = {"orientation": "/", "t_v": 0.25} if splitter else {}
        parts = [
            ("PPKTP", "src", 0, 5, {}),
            (kind, "optic", 2, 5, {knob: initial, **params}),
            ("APD", "a", 4, 5, {}),
        ]
        if splitter:
            parts.append(("APD", "b", 2, 3, {}))
        for part, label, x, y, settings in parts:
            info = env.step(
                dict(
                    action_type="place_component",
                    params=dict(type=part, id=label, x=x, y=y, params=settings),
                )
            )[-1]
            if not info["action_ok"]:
                raise ValueError(info)

        def measure(offset):
            env.bench.get_component("optic").params[knob] = initial + offset
            report = env.verifier.verify(env.task, env.bench)
            return dict(
                passed=report.passed,
                knob_value=initial + offset,
                metrics=report.metrics,
            )

        lo, hi = 0.0, 0.2 if splitter else 25.0
        positive, negative = measure(lo), measure(hi)
        if not positive["passed"] or negative["passed"]:
            raise ValueError((spec.family, positive, negative))
        for _ in range(16):
            mid = (lo + hi) / 2
            if measure(mid)["passed"]:
                lo = mid
            else:
                hi = mid
        rows[spec.family] = dict(
            knob=knob,
            positive=positive,
            just_inside=measure(lo),
            just_outside=measure(hi),
        )
    return rows


def generate():
    witnesses = verify_domains()
    with ProcessPoolExecutor(max_workers=len(INIT_SEEDS)) as pool:
        runs = list(pool.map(run_initialization, INIT_SEEDS))
    experiments = {}
    for task, splits in runs[0]["experiments"].items():
        experiments[task] = {}
        for domain, policies in splits.items():
            rows = experiments[task][domain] = {}
            for name in policies:
                samples = [r["experiments"][task][domain][name] for r in runs]
                stats = {
                    k: statistics([s[k] for s in samples])
                    for k in (
                        "pass_rate",
                        "mean_return",
                        "mean_fidelity",
                        "mean_physics_score",
                        "invalid_action_rate",
                    )
                }
                rows[name] = dict(
                    n=samples[0]["n"],
                    across_initializations=stats,
                    **{k: v["mean"] for k, v in stats.items()},
                )
    contrasts = {}
    for domain in DOMAINS[2:]:
        contrasts[domain] = {}
        for baseline in ("policy_ppo_shaped", "policy_ppo_sparse"):
            contrast = contrasts[domain][baseline] = {}
            for metric in ("pass_rate", "mean_fidelity"):
                pairs = [r["experiments"]["design"][domain] for r in runs]
                deltas = [
                    p["policy_ppo_mixed_topology"][metric] - p[baseline][metric]
                    for p in pairs
                ]
                wins, losses = sum(x > 0 for x in deltas), sum(x < 0 for x in deltas)
                contrast[metric] = dict(
                    deltas=deltas,
                    **statistics(deltas),
                    sign_test_p_one_sided=binomtest(
                        wins, wins + losses, alternative="greater"
                    ).pvalue
                    if wins + losses
                    else 1.0,
                )
    paired = {}
    for task in INSTRUMENTS:
        paired[task] = {}
        for baseline in ("random_masked", "policy_untrained"):
            comparison = paired[task][baseline] = {}
            for metric in ("pass_rate", "mean_return", "mean_physics_score"):
                pairs = [r["experiments"][task]["unseen"] for r in runs]
                deltas = [
                    p["policy_ppo_trained"][metric] - p[baseline][metric] for p in pairs
                ]
                nonzero = [d for d in deltas if d != 0]
                comparison[metric] = dict(
                    **statistics(deltas),
                    deltas=deltas,
                    sign_test_p_one_sided=(
                        binomtest(
                            sum(d > 0 for d in nonzero),
                            len(nonzero),
                            alternative="greater",
                        ).pvalue
                        if nonzero
                        else 1.0
                    ),
                )
    return dict(
        paired_instrument_gains=paired,
        init_seeds=INIT_SEEDS,
        train_seeds=TRAIN,
        test_seeds=TEST,
        tomography_test_seeds=QST_TEST,
        instrument_test_seeds=INSTRUMENT_TEST,
        instrument_priors=PRIOR,
        protocol=dict(
            algorithm="PPO-Clip",
            epochs=EPOCHS,
            batch=BATCH,
            instrument_batch=INSTRUMENT_BATCH,
            evaluation_shaping=False,
            clip=0.2,
            shaping_weight=0.2,
            gamma={
                "design": 0.95,
                "tomography": 1.0,
                **dict.fromkeys(INSTRUMENTS, 1.0),
            },
        ),
        mixed_minus_single=contrasts,
        domain_witnesses=witnesses,
        initializations=runs,
        experiments=experiments,
        family_witnesses=verify_families(),
    )


def save(report, directory):
    directory.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    lines = [
        "# 五次 PPO 初始化的留出评测",
        "",
        "目标态和层析每臂每次训练使用 %d × %d 条轨迹，评测关闭塑形。表中为五次初始化的均值 ± 样本标准差，目标态各域与层析各用 32 个冻结种子。JSON 含逐次训练参数、曲线、逐目标结果与初始化均值的双侧 95%% Student t 区间。"
        % (EPOCHS, BATCH),
        "",
        "设计策略共享六种元件排列、单 HWP 或固定 22° QWP 后接 HWP，以及 0–90° 的两度角度网格。所有臂共享 Jones 前向校准特征，PPO 学习选项权重。混合臂采用与塑形臂相同奖励，双拓扑各占一半训练预算。角度留出检验固定校准先验下的迁移。层析策略最多选择三次测量，共享最小二乘读出。",
        "",
        f"新增三族每臂训练 {EPOCHS} × {INSTRUMENT_BATCH} 条轨迹，每族 32 个独立留出目标。六个角度分区各保留 Jones 校准残差最小的一组角度和透射率，策略学习排列与分区选择。",
        *[f"- {task}：{boundary}" for task, boundary in PRIOR.items()],
        "",
        "| 任务 | 留出域 | 策略 | 通过率 | 物理得分 | 净回报 |",
        "|---|---|---|---:|---:|---:|",
    ]
    for task, splits in report["experiments"].items():
        for domain, policies in splits.items():
            for name, row in policies.items():
                stats = row["across_initializations"]
                cells = [
                    f"{stats[k]['mean']:.3f} ± {stats[k]['std']:.3f}"
                    for k in ("pass_rate", "mean_physics_score", "mean_return")
                ]
                lines.append("| " + " | ".join([task, domain, name, *cells]) + " |")
    lines.append("")
    for task, comparisons in report["paired_instrument_gains"].items():
        for baseline, metrics in comparisons.items():
            g = metrics["pass_rate"]
            lo, hi = g["ci95"]
            lines.append(
                f"- {task} 相对 {baseline} 的配对通过率差 {g['mean']:.3f}，95% t 区间 "
                f"[{lo:.3f}, {hi:.3f}]，单侧配对符号检验 p={g['sign_test_p_one_sided']:.5f}。"
            )
    lines.extend(
        [
            "",
            "预算和椭圆率特征尺度经过开发域预实验选择，最终留出使用独立种子。",
            "",
            "四个合成域各有 32 个通过物理验证的构造。四族自定义任务的正构造与临界负例实测指标见 JSON。",
        ]
    )
    lines.extend(
        [
            "",
            "## L3 主动层析逐初始化结果",
            "",
            "| 策略 | "
            + " | ".join(str(n) for n in report["init_seeds"])
            + " | 均值的 95% t 区间 |",
            "|---|" + "---:|" * (len(report["init_seeds"]) + 1),
        ]
    )
    for name, row in report["experiments"]["tomography"]["unseen"].items():
        rates = [
            run["experiments"]["tomography"]["unseen"][name]["pass_rate"]
            for run in report["initializations"]
        ]
        lo, hi = row["across_initializations"]["pass_rate"]["ci95"]
        lines.append(
            "| "
            + " | ".join([name, *[f"{v:.2%}" for v in rates], f"{lo:.2%}–{hi:.2%}"])
            + " |"
        )
    lines.extend(
        [
            "",
            "区间描述固定测试集上不同训练初始化的均值。光路未连接而验证器缺失保真度时按零计。",
            "",
        ]
    )
    for domain, controls in report["mixed_minus_single"].items():
        contrast = controls["policy_ppo_shaped"]
        p = contrast["pass_rate"]["sign_test_p_one_sided"]
        lines.append(
            f"- {domain}：混合训练相对同奖励单拓扑训练，通过率差 {contrast['pass_rate']['mean']:+.3f}，"
            f"保真度差 {contrast['mean_fidelity']['mean']:+.4f}，通过率的单侧配对符号检验 p={p:.5f}。"
        )
    lines.append(
        "配对单位为初始化。各域共用训练参数和目标种子，探索性检验未作多重比较校正。"
    )
    lines.extend(
        [
            "",
            "| 自定义目标 | 物理旋钮 | 正构造 | 临界内通过值 | 临界外拒绝值 |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for family, row in report["family_witnesses"].items():
        lines.append(
            f"| {family} | {row['knob']} | {row['positive']['knob_value']:.6f} | "
            f"{row['just_inside']['knob_value']:.6f} | {row['just_outside']['knob_value']:.6f} |"
        )
    # The Studio can request the JSON during a fresh training run.
    for extension, body in (("md", "\n".join(lines) + "\n"), ("json", encoded)):
        with NamedTemporaryFile(
            "w", dir=directory, delete=False, encoding="utf-8"
        ) as f:
            f.write(body)
        Path(f.name).replace(directory / f"rl_learning_proof.{extension}")


if __name__ == "__main__":
    save(generate(), data_dir() / "benchmarks")
