"""Small, on-policy NumPy PPO experiments over numeric Gym action options.

All policies share the rail-placement vocabulary or the measurement instrument.
Only the sampled choices are learned. Tomography uses public Jones calibration
and counts with a shared least-squares readout. Reproduce with python -m liangguang.agents.rl_trainer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import permutations, product
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.stats import binomtest

from liangguang.paths import data_dir
from liangguang.env.gym_wrapper import GymnasiumOpticalEnv, KINDS
from liangguang.physics.jones import hwp_matrix, qwp_matrix, PAULI_X, PAULI_Y, PAULI_Z
from liangguang.tasks import sample_procedural_design_task


ORDERS = list(permutations(("PPKTP", "plate", "APD")))
STACKS = [("HWP",), ("QWP",), ("HWP", "QWP"), ("QWP", "HWP")]
ANGLES = np.arange(0, 91, 2)
BASES = list(product((0, 45), (0, 22)))
KIND = {k.value: i for i, k in enumerate(KINDS)}
DIM = 70
TRAIN = tuple(range(24))
TEST = tuple(range(4100, 4132))
QST_TEST = tuple(range(6100, 6132))
OOD = tuple(range(5100, 5132))
SEED = 732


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
    # Rail stock and component menu are priors. Every permutation, both plate
    # orders, and the whole half-wave period have support, including bad layouts.
    order = ORDERS[ep.choose(categorical(len(ORDERS), 0))]
    inventory = ep.obs["inventory_mask"]
    available = [all(inventory[KIND[name]] for name in stack) for stack in STACKS]
    stack = STACKS[ep.choose(categorical(len(STACKS), 6), available)]
    parts = [p for slot in order for p in (stack if slot == "plate" else [slot])]
    for i, name in enumerate(parts):
        ep.step(0, kind=KIND[name], x=2 * i, y=4)
    goal = ep.obs["goal_features"][11:14]
    # Separable radial basis functions smooth across nearby angles and goals.
    radial = np.exp(-0.5 * ((ANGLES[:, None] - np.arange(0, 91, 10)) / 7) ** 2)
    context = np.array([1, goal[0] - goal[1], goal[2]])
    for name in stack:
        features = np.zeros((len(ANGLES), DIM))
        start = 10 if name == "HWP" else 40
        features[:, start : start + 30] = (radial[:, :, None] * context).reshape(
            len(ANGLES), -1
        )
        ep.angle(name, ANGLES[ep.choose(features)])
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


def rollout(env, task, theta, rng, seed, holdout=False, mode="sample"):
    options = (
        {"custom_spec": sample_procedural_design_task("target_state", seed, holdout)}
        if task == "design"
        else {"task_id": "l3_single_qubit_qst"}
    )
    obs, _ = env.reset(seed=seed, options=options)
    ep = Episode(env, obs, theta, rng, mode)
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


def train(task, shaped=False, epochs=24, batch=24):
    rng = np.random.default_rng(SEED)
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
        episodes = [rollout(env, task, theta, rng, int(seed)) for seed in seeds]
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


def evaluate(task, params, seeds, holdout, mode):
    env = GymnasiumOpticalEnv(obs_mode="numeric_graph")
    episodes = [
        rollout(env, task, params, np.random.default_rng(s + SEED), s, holdout, mode)
        for s in seeds
    ]
    result = summarize(episodes)
    result["episodes"] = [
        dict(
            seed=seed,
            passed=e.report["passed"],
            net_return=sum(e.rewards),
            steps=len(e.rewards),
            invalid_actions=e.invalid,
        )
        for seed, e in zip(seeds, episodes)
    ]
    return result


def paired_return_test(trained, baseline):
    differences = [
        a["net_return"] - b["net_return"]
        for a, b in zip(trained["episodes"], baseline["episodes"], strict=True)
    ]
    wins = sum(d > 0 for d in differences)
    losses = sum(d < 0 for d in differences)
    p = binomtest(wins, wins + losses).pvalue if wins + losses else 1.0
    return dict(
        wins=wins, losses=losses, ties=len(differences) - wins - losses, sign_test_p=p
    )


def generate():
    report = {
        "seed": SEED,
        "train_seeds": TRAIN,
        "test_seeds": TEST,
        "tomography_test_seeds": QST_TEST,
        "topology_seeds": OOD,
        "experiments": {},
        "training": {},
        "protocol": {
            "algorithm": "PPO-Clip",
            "gamma": {"design": 0.95, "tomography": 1.0},
            "clip": 0.2,
            "epochs": 24,
            "batch": 24,
            "shaping_weight": 0.2,
            "evaluation_shaping": False,
            "design_step_cap": 7,
            "tomography_step_cap": 10,
            "evaluation": "uniform over shared options or greedy trained/untrained",
        },
        "paired_net_return": {},
    }
    for task in ("design", "tomography"):
        params = {}
        for shaped in [False, True] if task == "design" else [False]:
            name = (
                ("policy_ppo_shaped" if shaped else "policy_ppo_sparse")
                if task == "design"
                else "policy_ppo_trained"
            )
            initial, theta, curve = train(task, shaped)
            params.update(random_masked=initial, policy_untrained=initial)
            params[name] = theta
            report["training"].setdefault(task, {})[name] = dict(
                curve=curve,
                theta_before=initial.tolist(),
                theta_after=theta.tolist(),
                parameter_delta_l2=float(np.linalg.norm(theta - initial)),
            )
        splits = report["experiments"][task] = {}
        for split, seeds in (
            [("unseen", TEST), ("topology", OOD)]
            if task == "design"
            else [("unseen", QST_TEST)]
        ):
            splits[split] = {
                name: evaluate(
                    task,
                    p,
                    seeds,
                    split == "topology",
                    "random" if name == "random_masked" else "greedy",
                )
                for name, p in params.items()
            }
            rows = splits[split]
            report["paired_net_return"].setdefault(task, {})[split] = {
                name: {
                    base: paired_return_test(row, rows[base])
                    for base in ("random_masked", "policy_untrained")
                }
                for name, row in rows.items()
                if name.startswith("policy_ppo")
            }
    return report


def save(report, directory):
    directory.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    lines = [
        "# 数值策略训练与留出评测",
        "",
        "NumPy PPO-Clip 使用按步数拟合的价值基线。每轮随机排列 24 个训练目标，各策略共享固定布局动作集或测量动作集。训练使用采样，参数策略评测使用最大概率动作，随机对照均匀采样。评测关闭塑形。",
        "",
        "合成在直线上选取源、波片组、探测器的排列，波片组可选 H、Q、HQ、QH，并从 0–90° 调角。层析策略可提交或从四组分析器设置中选取下一个计数基，最多三次，所有策略共用 Jones 校准的最小二乘读出。",
        "",
        "物理得分取自验证器。不可达光路缺失的保真度计为零。",
        "",
        "| 任务 | 留出域 | 策略 | 种子数 | 通过率 | 净回报 | 物理得分 | 保真度 | 无效动作率 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for task, splits in report["experiments"].items():
        for split, policies in splits.items():
            for name, row in policies.items():
                lines.append(
                    f"| {task} | {split} | {name} | {row['n']} | {row['pass_rate']:.2%} | "
                    f"{row['mean_return']:.6f} | {row['mean_physics_score']:.6f} | "
                    f"{row['mean_fidelity']:.6f} | {row['invalid_action_rate']:.1%} |"
                )
    lines.extend(
        [
            "",
            "## 实验条件与消融",
            "",
            "每臂 24 轮，每轮 24 条轨迹，合成折扣 0.95，层析折扣 1.0，PPO 裁剪 0.2。塑形臂的势能权重为 0.2。"
            "训练曲线记录每次更新前的采样轨迹。所有臂使用共同的训练种子和初始化。",
            "",
            "训练器开发阶段检查过一批预实验样本，最终测试另取连续 32 个种子。"
            "统计单位是配对的目标种子，单次训练初始化。下表给出同域测试的净回报配对符号检验（双侧、未校正）。",
            "",
            "| 任务 | 训练策略 | 对照 | 胜 / 负 / 平 | p |",
            "|---|---|---|---:|---:|",
        ]
    )
    for task, splits in report["paired_net_return"].items():
        for name, comparisons in splits["unseen"].items():
            for base, stats in comparisons.items():
                lines.append(
                    f"| {task} | {name} | {base} | {stats['wins']} / {stats['losses']} / "
                    f"{stats['ties']} | {stats['sign_test_p']:.3g} |"
                )
    design_rows = report["experiments"]["design"]
    for split, desc in [("unseen", "同域新目标"), ("topology", "未见双波片域")]:
        rows = design_rows[split]
        delta = (
            rows["policy_ppo_shaped"]["pass_rate"]
            - rows["policy_ppo_sparse"]["pass_rate"]
        )
        lines.extend(
            [
                "",
                f"{desc}上，塑形相对稀疏奖励的通过率差为 {delta * 100:+.2f} 个百分点。",
            ]
        )
    lines.extend(
        [
            "",
            "复现命令为 `.venv/bin/python -m liangguang.agents.rl_trainer`。"
            "JSON 保留参数、训练曲线、分种子结果及配对检验。",
        ]
    )
    # The Studio can request the JSON during a fresh training run.
    for extension, body in (("md", "\n".join(lines) + "\n"), ("json", encoded)):
        with NamedTemporaryFile(
            "w", dir=directory, delete=False, encoding="utf-8"
        ) as f:
            f.write(body)
        Path(f.name).replace(directory / f"rl_learning_proof.{extension}")


if __name__ == "__main__":
    save(generate(), data_dir() / "benchmarks/runs")
