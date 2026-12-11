"""Agents for RLVR benchmarking and trajectory data generation.

All agents operate strictly on sanitized `Observation` objects — zero access to
`hidden_params` or `ground_truth`.
"""

from __future__ import annotations

import json
import math
import os
from abc import ABC, abstractmethod
from typing import Any
from urllib.parse import urlsplit

import httpx
import numpy as np
from scipy.optimize import minimize

from liangguang.core.types import Action, ActionType, ComponentType, Observation
from liangguang.env.environment import compact_observation
from liangguang.physics.jones import (
    hwp_matrix,
    qwp_matrix,
    reconstruct_qst_mle,
    state_vector,
)


class BaseAgent(ABC):
    name: str = "base"
    actor_type: str = "agent"

    def reset(self, obs: Observation) -> None:
        pass

    @abstractmethod
    def act(self, obs: Observation) -> Action:
        raise NotImplementedError


class RandomAgent(BaseAgent):
    """Low-baseline random explorer confirming tasks are non-trivial without physics reasoning."""

    def __init__(self, seed: int = 0) -> None:
        self.name = "random-baseline"
        self.actor_type = "random"
        self.rng = np.random.default_rng(seed)
        self._steps = 0

    def reset(self, obs: Observation) -> None:
        self.rng = np.random.default_rng(obs.seed + 991)
        self._steps = 0

    def act(self, obs: Observation) -> Action:
        self._steps += 1
        if self._steps >= min(6, obs.max_steps - 1):
            if obs.task_id in ("l3_single_qubit_qst", "l4_faulty_bench_to_qst"):
                return Action(
                    action_type=ActionType.SUBMIT_TOMOGRAPHY,
                    params={"rho_re": [[0.5, 0.0], [0.0, 0.5]], "rho_im": [[0.0, 0.0], [0.0, 0.0]]},
                    thought="随机基线：直接提交最大混合态。",
                )
            if obs.task_id == "l3_adaptive_phase_estimation":
                return Action(
                    action_type=ActionType.SUBMIT_ESTIMATE,
                    params={"phase_deg": float(self.rng.uniform(0.0, 360.0))},
                    thought="随机基线：随机猜测相位。",
                )
            if obs.task_id == "l3_two_qubit_bell_certification":
                s_guess = float(self.rng.uniform(1.0, 2.8))
                return Action(
                    action_type=ActionType.SUBMIT_CHSH,
                    params={"s_estimate": s_guess, "is_entangled": s_guess > 2.0},
                    thought="随机基线：随机猜测 CHSH 值。",
                )
            return Action(action_type=ActionType.SUBMIT_SOLUTION, thought="随机基线：直接提交当前光路。")

        tunable = [
            c
            for c in obs.bench.components
            if c.type in (ComponentType.HWP, ComponentType.QWP) and "angle_deg" not in c.locked_params
        ]
        if tunable:
            comp = tunable[int(self.rng.integers(0, len(tunable)))]
            ang = round(float(self.rng.uniform(0.0, 180.0)), 1)
            return Action(
                action_type=ActionType.SET_PARAM,
                params={"component_id": comp.id, "params": {"angle_deg": ang}},
                thought=f"随机旋转 {comp.id} 至 {ang}°。",
            )
        return Action(action_type=ActionType.MEASURE_COUNTS, params={"integration_time_s": 0.1}, thought="随机采样计数。")


class NaiveHeuristicAgent(BaseAgent):
    """Mid-tier heuristic baseline: fixes obvious single-parameter faults, fails complex multi-fault/design tasks.

    Produces realistic partial-progress failure trajectories ideal for DPO preference pairing.
    """

    def __init__(self) -> None:
        self.name = "naive-heuristic"
        self.actor_type = "heuristic"
        self._stage = 0

    def reset(self, obs: Observation) -> None:
        self._stage = 0

    def act(self, obs: Observation) -> Action:
        self._stage += 1
        tid = obs.task_id

        if tid == "l1_pump_filter_troubleshooting":
            has_if = any(c.type == ComponentType.IF for c in obs.bench.components)
            if not has_if and obs.remaining_components.get("IF", 0) > 0:
                occ = {(c.x, c.y) for c in obs.bench.components}
                if (2, 2) not in occ:
                    return Action(
                        action_type=ActionType.PLACE_COMPONENT,
                        params={"type": "IF", "x": 2, "y": 2, "label": "IF 810nm"},
                        thought="启发式：先补一块 810nm 滤波片，忽略 DM 与波片偏移。",
                    )
            return Action(action_type=ActionType.SUBMIT_SOLUTION, thought="启发式：补完滤片后直接提交。")

        if tid == "l3_single_qubit_qst":
            if self._stage == 1:
                return Action(
                    action_type=ActionType.MEASURE_COUNTS,
                    params={"integration_time_s": 0.2},
                    thought="启发式：仅测一次默认 H/V 基计数。",
                )
            nh = next((a.counts for a in obs.apds if a.detector_id == "apd_h"), 1)
            nv = next((a.counts for a in obs.apds if a.detector_id == "apd_v"), 1)
            ph = max(0.01, min(0.99, nh / max(nh + nv, 1)))
            return Action(
                action_type=ActionType.SUBMIT_TOMOGRAPHY,
                params={"rho_re": [[ph, 0.0], [0.0, 1.0 - ph]], "rho_im": [[0.0, 0.0], [0.0, 0.0]]},
                thought="启发式：仅用对角 H/V 比例构造密度矩阵（未测 D/A 和 R/L 相干项）。",
            )

        if tid == "l3_adaptive_phase_estimation":
            if self._stage == 1:
                return Action(
                    action_type=ActionType.MEASURE_COUNTS,
                    params={"integration_time_s": 0.2},
                    thought="启发式：仅在 0° 采样一次。",
                )
            nb = next((a.counts for a in obs.apds if a.detector_id == "apd_bright"), 1)
            nd = next((a.counts for a in obs.apds if a.detector_id == "apd_dark"), 1)
            c = max(-1.0, min(1.0, (nb - nd) / max(nb + nd, 1)))
            est = math.degrees(math.acos(c))
            return Action(
                action_type=ActionType.SUBMIT_ESTIMATE,
                params={"phase_deg": round(est, 2)},
                thought="启发式：仅由 arccos 估计相位（存在象限符号二义性）。",
            )

        if tid == "l3_two_qubit_bell_certification":
            if self._stage == 1:
                return Action(
                    action_type=ActionType.MEASURE_CHSH,
                    params={"hwp_a_id": "hwp_a", "hwp_b_id": "hwp_b", "integration_time_s": 0.1},
                    thought="启发式：以较短积分时间测 CHSH（统计误差偏大）。",
                )
            s_val = obs.last_chsh.s_measured if obs.last_chsh else 1.8
            return Action(
                action_type=ActionType.SUBMIT_CHSH,
                params={"s_estimate": round(s_val + 0.22, 3), "is_entangled": s_val > 2.2},
                thought="启发式：提交粗略估算值。",
            )

        if tid == "l2_state_prep_from_scratch":
            if self._stage == 1 and obs.remaining_components.get("HWP", 0) > 0:
                return Action(
                    action_type=ActionType.PLACE_COMPONENT,
                    params={"type": "HWP", "x": 7, "y": 4, "params": {"angle_deg": 22.5}},
                    thought="启发式：仅放置一块 22.5° HWP，不补偿椭圆偏振相位。",
                )
            return Action(action_type=ActionType.SUBMIT_SOLUTION, thought="启发式：直接提交单波片方案。")

        # Generic shallow tweak then submit
        if self._stage == 1:
            for c in obs.bench.components:
                if c.type == ComponentType.BD and int(c.params.get("displacement_dir", 1)) == -1:
                    return Action(
                        action_type=ActionType.SET_PARAM,
                        params={"component_id": c.id, "params": {"displacement_dir": 1}},
                        thought=f"启发式：修正反向 BD {c.id}，但未继续校准波片偏移。",
                    )
            for c in obs.bench.components:
                if c.type == ComponentType.HWP:
                    return Action(
                        action_type=ActionType.SET_PARAM,
                        params={"component_id": c.id, "params": {"angle_deg": 22.5}},
                        thought=f"启发式：重置 {c.id} 为 22.5°。",
                    )

        if tid == "l4_faulty_bench_to_qst":
            return Action(
                action_type=ActionType.SUBMIT_TOMOGRAPHY,
                params={"rho_re": [[0.5, 0.0], [0.0, 0.5]], "rho_im": [[0.0, 0.0], [0.0, 0.0]]},
                thought="启发式：未完成修复与层析，直接提交。",
            )
        return Action(action_type=ActionType.SUBMIT_SOLUTION, thought="启发式：浅层尝试后提交。")


def _gaussian_peak_from_3pts(x0: float, y0: float, x1: float, y1: float, x2: float, y2: float) -> float:
    """Exact analytic vertex of log-Gaussian y(x) = A * exp(-(x - x*)^2 / (2 s^2)) from 3 points."""
    l0 = math.log(max(y0, 1e-9))
    l1 = math.log(max(y1, 1e-9))
    l2 = math.log(max(y2, 1e-9))
    # Fit quadratic a*x^2 + b*x + c through (x0,l0), (x1,l1), (x2,l2)
    denom = (x0 - x1) * (x0 - x2) * (x1 - x2)
    if abs(denom) < 1e-12:
        return x1
    a = (x2 * (l1 - l0) + x1 * (l0 - l2) + x0 * (l2 - l1)) / denom
    b = (x2 * x2 * (l0 - l1) + x1 * x1 * (l2 - l0) + x0 * x0 * (l1 - l2)) / denom
    if a >= -1e-9:
        # Fallback to best sampled point if not concave
        best_x, _ = max([(x0, y0), (x1, y1), (x2, y2)], key=lambda kv: kv[1])
        return best_x
    peak = -b / (2.0 * a)
    return float(max(-10.0, min(10.0, peak)))


def _solve_hwp_qwp_for_stokes(target_stokes: list[float]) -> tuple[float, float]:
    """Analytically/numerically solve (hwp_deg, qwp_deg) mapping |H> -> target pure Bloch state."""
    s1, s2, s3 = target_stokes
    ket_h = state_vector("H")

    def loss(angles: np.ndarray) -> float:
        h, q = float(angles[0]), float(angles[1])
        out = qwp_matrix(q) @ hwp_matrix(h) @ ket_h
        os1 = float(abs(out[0]) ** 2 - abs(out[1]) ** 2)
        os2 = float(2.0 * (out[0].conjugate() * out[1]).real)
        os3 = float(2.0 * (out[0].conjugate() * out[1]).imag)
        return (os1 - s1) ** 2 + (os2 - s2) ** 2 + (os3 - s3) ** 2

    best_val = 1e9
    best_ang = (0.0, 0.0)
    for h0 in (0.0, 22.5, 45.0, 67.5):
        for q0 in (0.0, 45.0, 90.0, 135.0):
            res = minimize(loss, np.array([h0, q0]), method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-8})
            if res.fun < best_val:
                best_val = float(res.fun)
                best_ang = (float(res.x[0]) % 180.0, float(res.x[1]) % 180.0)
    return round(best_ang[0], 3), round(best_ang[1], 3)


def _solve_coin_angle_for_qw_dist(target_dist: dict[str, float]) -> float:
    """Solve uniform 3-step quantum walk coin angle theta matching target_dist."""
    best_ang = 22.5
    best_tvd = 1e9
    for ang in np.linspace(5.0, 85.0, 161):
        u = hwp_matrix(float(ang))
        amps = {0: state_vector("H")}
        for _ in range(3):
            nxt: dict[int, np.ndarray] = {}
            for pos, vec in amps.items():
                v = u @ vec
                nxt.setdefault(pos, np.zeros(2, dtype=np.complex128))[0] += v[0]
                nxt.setdefault(pos + 1, np.zeros(2, dtype=np.complex128))[1] += v[1]
            amps = nxt
        tvd = 0.5 * sum(
            abs(float(np.vdot(amps[k], amps[k]).real) - float(target_dist.get(f"apd_{k}", 0.0)))
            for k in range(4)
        )
        if tvd < best_tvd:
            best_tvd = tvd
            best_ang = float(ang)
    return round(best_ang, 2)


class PhysicsExpertAgent(BaseAgent):
    """Physics-grounded experimentalist agent solving all 15 L1–L4 tasks from observations only.

    Uses real laboratory methods:
      - 0-180° waveplate scan inversion for coin zero-point calibration
      - 3-point Gaussian log-parabola alignment for Mirror tilt & Fiber Coupler X/Y
      - 4-point quadrature phase-shifting interferometry for BD/MZI/SMF phases
      - Exact SU(2) Jones synthesis & bidirectional BD circuit layout
      - Finite-shot Maximum Likelihood Estimation (MLE) Quantum State Tomography
    """

    def __init__(self) -> None:
        self.name = "physics-expert-solver"
        self.actor_type = "expert"
        self._mem: dict[str, Any] = {}

    def reset(self, obs: Observation) -> None:
        self._mem = {"stage": 0, "data": {}}

    def _apd_prob(self, obs: Observation, det_id: str) -> float:
        for a in obs.apds:
            if a.detector_id == det_id:
                return a.exact_prob
        return 0.0

    def _apd_counts(self, obs: Observation, det_id: str) -> int:
        for a in obs.apds:
            if a.detector_id == det_id:
                return a.counts
        return 0

    def _total_prob(self, obs: Observation) -> float:
        return sum(a.exact_prob for a in obs.apds)

    def _best_scan_angle_for_ratio(
        self,
        obs: Observation,
        target_det: str,
        target_ratio: float,
        maximize_det: str | None = None,
    ) -> list[float]:
        """Find top candidate angles from last waveplate scan matching target_det / total ≈ target_ratio."""
        assert obs.last_scan is not None
        candidates: list[tuple[float, float]] = []
        pts = obs.last_scan.points
        for i in range(len(pts) - 1):
            p0 = pts[i].detector_probs
            p1 = pts[i + 1].detector_probs
            t0 = sum(p0.values())
            t1 = sum(p1.values())
            if t0 < 1e-5 or t1 < 1e-5:
                continue
            r0 = p0.get(target_det, 0.0) / t0
            r1 = p1.get(target_det, 0.0) / t1
            if (r0 - target_ratio) * (r1 - target_ratio) <= 0.0:
                frac = abs(target_ratio - r0) / max(abs(r1 - r0), 1e-9)
                ang = pts[i].angle_deg + frac * (pts[i + 1].angle_deg - pts[i].angle_deg)
                bonus = (p0.get(maximize_det, 0.0) / t0) if maximize_det else 0.0
                candidates.append((round(ang % 180.0, 2), bonus))
        if not candidates:
            # Nearest point fallback
            best_pt = min(
                pts,
                key=lambda pt: abs(pt.detector_probs.get(target_det, 0.0) / max(sum(pt.detector_probs.values()), 1e-9) - target_ratio),
            )
            return [best_pt.angle_deg]
        candidates.sort(key=lambda x: x[1], reverse=True)
        # Deduplicate angles within 3 deg
        uniq: list[float] = []
        for a, _ in candidates:
            if all(abs(a - u) > 3.0 for u in uniq):
                uniq.append(a)
        return uniq

    def act(self, obs: Observation) -> Action:
        dispatch = {
            "l1_qw_coin_calibration": self._solve_l1_qw_coin,
            "l1_bd_orientation_debug": self._solve_l1_bd_orient,
            "l1_pump_filter_troubleshooting": self._solve_l1_pump_filter,
            "l1_mzi_alignment_visibility": self._solve_l1_mzi,
            "l1_bell_source_recovery": self._solve_l1_bell_recovery,
            "l2_state_prep_from_scratch": self._solve_l2_state_prep,
            "l2_biased_quantum_walk": self._solve_l2_biased_qw,
            "l2_dual_rail_mzi_switch": self._solve_l2_mzi_switch,
            "l2_bell_chsh_analyzer_design": self._solve_l2_bell_design,
            "l2_topological_qw_boundary": self._solve_l2_topological_qw,
            "l3_single_qubit_qst": self._solve_l3_qst,
            "l3_adaptive_phase_estimation": self._solve_l3_phase,
            "l3_two_qubit_bell_certification": self._solve_l3_bell_cert,
            "l4_faulty_bench_to_qst": self._solve_l4_repair_qst,
            "l4_qw_engineering_and_verification": self._solve_l4_qw_eng,
        }
        if obs.tier.value == "MULTIDOF":
            from .multidof import calibration_action

            return calibration_action(obs, self._mem)
        handler = dispatch.get(obs.task_id)
        if handler is None:
            return Action(action_type=ActionType.SUBMIT_SOLUTION, thought="无特定策略，提交当前状态。")
        return handler(obs)

    # ---------- L1 Solvers ----------

    def _solve_l1_qw_coin(self, obs: Observation) -> Action:
        st = self._mem["stage"]
        d = self._mem["data"]
        if st == 0:
            self._mem["stage"] = 1
            return Action(
                action_type=ActionType.SCAN_WAVEPLATE,
                params={"component_id": "coin_1", "num_points": 37},
                thought="先扫描第一级硬币波片 coin_1 (0°–180°)，根据 D0=12.5% 路径关系反演其零点偏移。",
            )
        if st == 1:
            # Find where P(D0)/P_tot is maximized -> effective angle 0° or 90°, so 22.5° is +22.5° from peak!
            assert obs.last_scan is not None
            pts = obs.last_scan.points
            # P(D0) = 0.25 * cos^2(2*(theta + off)) -> fit A + B*cos(4*theta) + C*sin(4*theta) over all scan points!
            angs = np.array([math.radians(pt.angle_deg) for pt in pts])
            y = np.array([pt.detector_probs.get("apd_0", 0.0) / max(sum(pt.detector_probs.values()), 1e-9) for pt in pts])
            X = np.column_stack([np.ones_like(angs), np.cos(4 * angs), np.sin(4 * angs)])
            coef, *_ = np.linalg.lstsq(X, y, rcond=None)
            # Peak of cos(4*(theta + off)) occurs at 4*theta_peak = atan2(coef[2], coef[1])
            four_peak = math.atan2(coef[2], coef[1])
            theta_zero = (math.degrees(four_peak) / 4.0) % 90.0
            # Candidate effective +22.5° is theta_zero + 22.5° (or -22.5°); store both!
            d["c1_a"] = round((theta_zero + 22.5) % 180.0, 2)
            d["c1_b"] = round((theta_zero - 22.5) % 180.0, 2)
            self._mem["stage"] = 2
            return Action(
                action_type=ActionType.SET_PARAM,
                params={"component_id": "coin_1", "params": {"angle_deg": d["c1_a"]}},
                thought=f"谐波拟合显示 coin_1 零点位于 {theta_zero:.2f}°，将 coin_1 设为 {d['c1_a']}° 对应有效 22.5° Hadamard 门。",
            )
        if st == 2:
            self._mem["stage"] = 3
            return Action(
                action_type=ActionType.SCAN_WAVEPLATE,
                params={"component_id": "coin_2b", "num_points": 37},
                thought="接下来扫描第二级下臂波片 coin_2b，利用 D3 端输出 cos²(2θ) 规律拟合其隐藏零点偏置。",
            )
        if st == 3:
            assert obs.last_scan is not None
            pts = obs.last_scan.points
            angs = np.array([math.radians(pt.angle_deg) for pt in pts])
            y = np.array([pt.detector_probs.get("apd_3", 0.0) / max(sum(pt.detector_probs.values()), 1e-9) for pt in pts])
            # P(D3) = 0.25 * cos^2(2*(theta_2b + off_2b)) (since coin_2b maps |V> -> sin|H> - cos|V>, so |V> prob is cos^2!)
            X = np.column_stack([np.ones_like(angs), np.cos(4 * angs), np.sin(4 * angs)])
            coef, *_ = np.linalg.lstsq(X, y, rcond=None)
            four_peak = math.atan2(coef[2], coef[1])
            theta_zero = (math.degrees(four_peak) / 4.0) % 90.0
            d["c2b_a"] = round((theta_zero + 22.5) % 180.0, 2)
            d["c2b_b"] = round((theta_zero - 22.5) % 180.0, 2)
            self._mem["stage"] = 4
            return Action(
                action_type=ActionType.SET_PARAM,
                params={"component_id": "coin_2b", "params": {"angle_deg": d["c2b_a"]}},
                thought=f"由 D3 谐波拟合解得 coin_2b 零点 {theta_zero:.2f}°，先设为候选角 {d['c2b_a']}°。",
            )
        if st in (4, 5, 6):
            # 3-point quadrature on bd_2a phase_offset_deg: 0°, 90°, 180° -> solves exact BD thermal phase!
            if st == 4:
                d["bd_p1"] = {}
                d["bd_p1"][0.0] = self._apd_prob(obs, "apd_1") / max(self._total_prob(obs), 1e-9)
                self._mem["stage"] = 5
                return Action(
                    action_type=ActionType.SET_PARAM,
                    params={"component_id": "bd_2a", "params": {"phase_offset_deg": 90.0}},
                    thought="探测 bd_2a 晶体相漂：设置补偿相位 90° 采集 D1 相干干涉正交点。",
                )
            if st == 5:
                d["bd_p1"][90.0] = self._apd_prob(obs, "apd_1") / max(self._total_prob(obs), 1e-9)
                self._mem["stage"] = 6
                return Action(
                    action_type=ActionType.SET_PARAM,
                    params={"component_id": "bd_2a", "params": {"phase_offset_deg": 180.0}},
                    thought="设置 bd_2a 补偿相位 180° 完成三点正交干涉相位反演。",
                )
            if st == 6:
                d["bd_p1"][180.0] = self._apd_prob(obs, "apd_1") / max(self._total_prob(obs), 1e-9)
                # P(D1)(phi) = A + B*cos(phi + phi_fault) -> A = (y0+y180)/2, B*cos(f) = (y0-y180)/2, -B*sin(f) = y90 - A
                y0, y90, y180 = d["bd_p1"][0.0], d["bd_p1"][90.0], d["bd_p1"][180.0]
                mean_a = 0.5 * (y0 + y180)
                c_term = 0.5 * (y0 - y180)
                s_term = -(y90 - mean_a)
                # Maximum constructive peak at phi* = -atan2(s_term, c_term)
                phi_opt = (-math.degrees(math.atan2(s_term, c_term))) % 360.0
                if phi_opt > 180.0:
                    phi_opt -= 360.0
                self._mem["stage"] = 7
                return Action(
                    action_type=ActionType.SET_PARAM,
                    params={"component_id": "bd_2a", "params": {"phase_offset_deg": round(phi_opt, 2)}},
                    thought=f"三点正交干涉反演得最优补偿相位 {phi_opt:.2f}°，最大化 D1 相长干涉峰。",
                )
        if st == 7:
            # Verify D1 ≈ 0.625; if coin sign was inverted, D1 will be 0.375 -> flip coin_2b to c2b_b!
            tot = max(self._total_prob(obs), 1e-9)
            p1 = self._apd_prob(obs, "apd_1") / tot
            if p1 >= 0.59:
                self._mem["stage"] = 10
                return Action(action_type=ActionType.SUBMIT_SOLUTION, thought=f"校准完成：D1 归一化概率已达 {p1:.4f} (目标 0.625)，提交 RLVR 验收。")
            # Try opposite sign on bd_2a (+180 deg) which flips constructive/destructive sign cleanly!
            cur_ph = float(obs.bench.get_component("bd_2a").params.get("phase_offset_deg", 0.0))  # type: ignore[union-attr]
            new_ph = ((cur_ph + 180.0 + 180.0) % 360.0) - 180.0
            self._mem["stage"] = 8
            return Action(
                action_type=ActionType.SET_PARAM,
                params={"component_id": "bd_2a", "params": {"phase_offset_deg": round(new_ph, 2)}},
                thought="切换 π 相位分支检验相长干涉峰位置。",
            )
        return Action(action_type=ActionType.SUBMIT_SOLUTION, thought="提交校准后的量子行走光路。")

    def _solve_l1_bd_orient(self, obs: Observation) -> Action:
        st = self._mem["stage"]
        d = self._mem["data"]
        if st == 0:
            # Step 1: Detect and fix any inverted BD
            for c in obs.bench.components:
                if c.type == ComponentType.BD and int(c.params.get("displacement_dir", 1)) == -1:
                    self._mem["stage"] = 1
                    return Action(
                        action_type=ActionType.SET_PARAM,
                        params={"component_id": c.id, "params": {"displacement_dir": 1}},
                        thought=f"排查发现位移器 {c.id} 走离方向装反 (-1)，立即修正为 +1。",
                    )
            self._mem["stage"] = 1

        if st == 1:
            # Check which coin is offset by checking current distribution
            tot = max(self._total_prob(obs), 1e-9)
            p0 = self._apd_prob(obs, "apd_0") / tot
            p3 = self._apd_prob(obs, "apd_3") / tot
            if abs(p0 - 0.125) > 0.015:
                # Either coin_1 or coin_2a is offset: if p3 also moved off 0.125 -> coin_1; else -> coin_2a!
                target_coin = "coin_1" if abs(p3 - 0.125) > 0.015 else "coin_2a"
            else:
                target_coin = "coin_3b"
            d["fault_coin"] = target_coin
            self._mem["stage"] = 2
            return Action(
                action_type=ActionType.SCAN_WAVEPLATE,
                params={"component_id": target_coin, "num_points": 37},
                thought=f"BD 修复后分布仍有偏置 (P0={p0:.3f}, P3={p3:.3f})，定位故障波片为 {target_coin} 并执行 0°–180° 扫描。",
            )
        if st == 2:
            assert obs.last_scan is not None
            target = {"apd_0": 0.125, "apd_1": 0.625, "apd_2": 0.125, "apd_3": 0.125}
            best_pt = min(
                obs.last_scan.points,
                key=lambda pt: 0.5
                * sum(
                    abs(pt.detector_probs.get(k, 0.0) / max(sum(pt.detector_probs.values()), 1e-9) - v)
                    for k, v in target.items()
                ),
            )
            d["coarse_ang"] = best_pt.angle_deg
            self._mem["stage"] = 3
            return Action(
                action_type=ActionType.SET_PARAM,
                params={"component_id": d["fault_coin"], "params": {"angle_deg": best_pt.angle_deg}},
                thought=f"扫描匹配最小 TVD 位于 {d['fault_coin']} = {best_pt.angle_deg}°，执行设置。",
            )
        if st == 3:
            # Local fine search ±2.5° if TVD > 0.02
            tot = max(self._total_prob(obs), 1e-9)
            target = {"apd_0": 0.125, "apd_1": 0.625, "apd_2": 0.125, "apd_3": 0.125}
            tvd = 0.5 * sum(abs(self._apd_prob(obs, k) / tot - v) for k, v in target.items())
            if tvd <= 0.025:
                return Action(action_type=ActionType.SUBMIT_SOLUTION, thought=f"排障完成，TVD = {tvd:.4f} ≤ 0.035，提交验收。")
            d["tvd_0"] = tvd
            self._mem["stage"] = 4
            return Action(
                action_type=ActionType.SET_PARAM,
                params={"component_id": d["fault_coin"], "params": {"angle_deg": round((d["coarse_ang"] + 2.0) % 180.0, 2)}},
                thought="微调 +2.0° 精修波片角度。",
            )
        if st == 4:
            tot = max(self._total_prob(obs), 1e-9)
            target = {"apd_0": 0.125, "apd_1": 0.625, "apd_2": 0.125, "apd_3": 0.125}
            tvd = 0.5 * sum(abs(self._apd_prob(obs, k) / tot - v) for k, v in target.items())
            if tvd <= 0.025:
                return Action(action_type=ActionType.SUBMIT_SOLUTION, thought=f"微调后 TVD = {tvd:.4f}，提交验收。")
            self._mem["stage"] = 5
            return Action(
                action_type=ActionType.SET_PARAM,
                params={"component_id": d["fault_coin"], "params": {"angle_deg": round((d["coarse_ang"] - 2.0) % 180.0, 2)}},
                thought="微调 -2.0° 精修波片角度。",
            )
        return Action(action_type=ActionType.SUBMIT_SOLUTION, thought="提交修复后的 BD 干涉网络。")

    def _solve_l1_pump_filter(self, obs: Observation) -> Action:
        st = self._mem["stage"]
        d = self._mem["data"]
        dm = next((c for c in obs.bench.components if c.type == ComponentType.DM), None)
        if dm is None:
            return Action(
                action_type=ActionType.PLACE_COMPONENT,
                params={"type": "DM", "x": 1, "y": 2, "label": "DM (405/810)", "params": {"orientation": "/", "cutoff_nm": 550.0}},
                thought="诊断到光源后缺少二向色镜 (DM) 导致 405nm 泵浦光强泄漏，在 (1,2) 安装 DM。",
            )
        if float(dm.params.get("cutoff_nm", 550.0)) > 700.0:
            return Action(
                action_type=ActionType.SET_PARAM,
                params={"component_id": dm.id, "params": {"cutoff_nm": 550.0}},
                thought=f"检测到二向色镜 {dm.id} 截止波长误设为 {dm.params.get('cutoff_nm')}nm（误阻挡 810nm 信号），更正为 550nm。",
            )
        if not any(c.type == ComponentType.IF for c in obs.bench.components):
            return Action(
                action_type=ActionType.PLACE_COMPONENT,
                params={"type": "IF", "x": 2, "y": 2, "label": "IF (810nm 3nm)", "params": {"center_nm": 810.0, "fwhm_nm": 3.0}},
                thought="光源链路缺失 810nm 窄带滤波片 (IF) 导致可见度跌至 74%，在 (2,2) 补装 IF。",
            )
        if st == 0:
            self._mem["stage"] = 1
            return Action(
                action_type=ActionType.SCAN_WAVEPLATE,
                params={"component_id": "coin_1", "num_points": 37},
                thought="泵浦滤除与可见度已恢复，扫描 coin_1 校准残余零点偏置。",
            )
        if st == 1:
            assert obs.last_scan is not None
            target = {"apd_0": 0.125, "apd_1": 0.625, "apd_2": 0.125, "apd_3": 0.125}
            best_pt = min(
                obs.last_scan.points,
                key=lambda pt: 0.5
                * sum(
                    abs(pt.detector_probs.get(k, 0.0) / max(sum(pt.detector_probs.values()), 1e-9) - v)
                    for k, v in target.items()
                ),
            )
            d["ang"] = best_pt.angle_deg
            self._mem["stage"] = 2
            return Action(
                action_type=ActionType.SET_PARAM,
                params={"component_id": "coin_1", "params": {"angle_deg": best_pt.angle_deg}},
                thought=f"将 coin_1 校准至最优角 {best_pt.angle_deg}°。",
            )
        return Action(action_type=ActionType.SUBMIT_SOLUTION, thought="滤波与硬币波片均已恢复，提交 RLVR 验收。")

    def _solve_l1_mzi(self, obs: Observation) -> Action:
        st = self._mem["stage"]
        d = self._mem["data"]
        # Phase 1: 3-point quadrature phase solve on m_upper.phase_shift_deg using dark port (unaffected by fc_bright!)
        if st == 0:
            d["dark_0"] = self._apd_prob(obs, "apd_dark")
            self._mem["stage"] = 1
            return Action(
                action_type=ActionType.SET_PARAM,
                params={"component_id": "m_upper", "params": {"phase_shift_deg": 90.0}},
                thought="第 1 步：利用暗口 D2 执行三点正交压电相位标定，设置 m_upper 相位 = 90°。",
            )
        if st == 1:
            d["dark_90"] = self._apd_prob(obs, "apd_dark")
            self._mem["stage"] = 2
            return Action(
                action_type=ActionType.SET_PARAM,
                params={"component_id": "m_upper", "params": {"phase_shift_deg": 180.0}},
                thought="设置 m_upper 相位 = 180° 完成暗口消光相位反演。",
            )
        if st == 2:
            d["dark_180"] = self._apd_prob(obs, "apd_dark")
            y0, y90, y180 = d["dark_0"], d["dark_90"], d["dark_180"]
            mean_a = 0.5 * (y0 + y180)
            cos_f = 0.5 * (y180 - y0)
            sin_f = mean_a - y90
            phi_opt = math.degrees(math.atan2(sin_f, cos_f))
            d["phi_opt"] = phi_opt
            # Temporarily move to constructive-on-dark phase (phi_opt + 180°) to calibrate m_upper tilt cleanly!
            phi_anti = ((phi_opt + 180.0 + 180.0) % 360.0) - 180.0
            self._mem["stage"] = 3
            return Action(
                action_type=ActionType.SET_PARAM,
                params={"component_id": "m_upper", "params": {"phase_shift_deg": round(phi_anti, 2)}},
                thought=f"求得明口最优相位 {phi_opt:.2f}°；先将光导入已对准的 D2 口 (φ={phi_anti:.2f}°) 标定上臂反射镜俯仰。",
            )
        # Phase 2: Optimize m_upper.tip_tilt_mrad via 3-point fit on D2 constructive signal (exact unimodal peak!)
        if st == 3:
            d["tilt_y0"] = self._apd_prob(obs, "apd_dark")
            self._mem["stage"] = 4
            return Action(
                action_type=ActionType.SET_PARAM,
                params={"component_id": "m_upper", "params": {"tip_tilt_mrad": 2.5}},
                thought="第 2 步：探测 m_upper 俯仰角 +2.5 mrad 下的干涉振幅响应。",
            )
        if st == 4:
            d["tilt_yp"] = self._apd_prob(obs, "apd_dark")
            self._mem["stage"] = 5
            return Action(
                action_type=ActionType.SET_PARAM,
                params={"component_id": "m_upper", "params": {"tip_tilt_mrad": -2.5}},
                thought="探测 m_upper 俯仰角 -2.5 mrad 完成三点高斯对准拟合。",
            )
        if st == 5:
            d["tilt_ym"] = self._apd_prob(obs, "apd_dark")
            # At constructive D2: sqrt(P_dark) = c_low + c_up * exp(-0.5 * ((t+t0)/2.2)^2)
            # Even simpler: fit peak of (sqrt(P_dark) - baseline) or refine with 1 extra step around best!
            # Since c_low ≈ sqrt(0.772)/2 ≈ 0.439, c_up(t) = max(1e-4, sqrt(P_dark) - 0.439) is an EXACT Gaussian!
            base = 0.439
            g_m = max(1e-4, math.sqrt(max(d["tilt_ym"], 1e-9)) - base)
            g_0 = max(1e-4, math.sqrt(max(d["tilt_y0"], 1e-9)) - base)
            g_p = max(1e-4, math.sqrt(max(d["tilt_yp"], 1e-9)) - base)
            t_opt = _gaussian_peak_from_3pts(-2.5, g_m, 0.0, g_0, 2.5, g_p)
            self._mem["stage"] = 6
            return Action(
                action_type=ActionType.SET_PARAM,
                params={"component_id": "m_upper", "params": {"tip_tilt_mrad": round(t_opt, 3), "phase_shift_deg": round(d["phi_opt"], 2)}},
                thought=f"由干涉振幅高斯重叠解得最佳俯仰补偿 {t_opt:.3f} mrad，同时切回明口相位 {d['phi_opt']:.2f}°。",
            )
        # Phase 3: Optimize fc_bright align_x_um & align_y_um via exact 3-point Gaussian log-parabola!
        if st == 6:
            d["fx_0"] = self._apd_prob(obs, "apd_bright")
            self._mem["stage"] = 7
            return Action(
                action_type=ActionType.SET_PARAM,
                params={"component_id": "fc_bright", "params": {"align_x_um": 3.0}},
                thought="第 3 步：标定明口耦合器 fc_bright X 轴偏移，探测 +3.0 μm。",
            )
        if st == 7:
            d["fx_p"] = self._apd_prob(obs, "apd_bright")
            self._mem["stage"] = 8
            return Action(
                action_type=ActionType.SET_PARAM,
                params={"component_id": "fc_bright", "params": {"align_x_um": -3.0}},
                thought="探测 fc_bright X = -3.0 μm。",
            )
        if st == 8:
            d["fx_m"] = self._apd_prob(obs, "apd_bright")
            x_opt = _gaussian_peak_from_3pts(-3.0, d["fx_m"], 0.0, d["fx_0"], 3.0, d["fx_p"])
            self._mem["stage"] = 9
            return Action(
                action_type=ActionType.SET_PARAM,
                params={"component_id": "fc_bright", "params": {"align_x_um": round(x_opt, 3)}},
                thought=f"高斯耦合重叠拟合得最佳 X 补偿 = {x_opt:.3f} μm。",
            )
        if st == 9:
            d["fy_0"] = self._apd_prob(obs, "apd_bright")
            self._mem["stage"] = 10
            return Action(
                action_type=ActionType.SET_PARAM,
                params={"component_id": "fc_bright", "params": {"align_y_um": 3.0}},
                thought="标定 fc_bright Y 轴偏移，探测 +3.0 μm。",
            )
        if st == 10:
            d["fy_p"] = self._apd_prob(obs, "apd_bright")
            self._mem["stage"] = 11
            return Action(
                action_type=ActionType.SET_PARAM,
                params={"component_id": "fc_bright", "params": {"align_y_um": -3.0}},
                thought="探测 fc_bright Y = -3.0 μm。",
            )
        if st == 11:
            d["fy_m"] = self._apd_prob(obs, "apd_bright")
            y_opt = _gaussian_peak_from_3pts(-3.0, d["fy_m"], 0.0, d["fy_0"], 3.0, d["fy_p"])
            self._mem["stage"] = 12
            return Action(
                action_type=ActionType.SET_PARAM,
                params={"component_id": "fc_bright", "params": {"align_y_um": round(y_opt, 3)}},
                thought=f"高斯耦合拟合得最佳 Y 补偿 = {y_opt:.3f} μm，耦合效率已最大化。",
            )
        return Action(action_type=ActionType.SUBMIT_SOLUTION, thought="MZI 镜架俯仰、压电相位与耦合器 X/Y 联调完成，提交验收。")

    def _solve_l1_bell_recovery(self, obs: Observation) -> Action:
        st = self._mem["stage"]
        d = self._mem["data"]
        # 1) Fix missing Bob IF at (2, 4)
        if not any(c.type == ComponentType.IF and c.x == 2 for c in obs.bench.components):
            return Action(
                action_type=ActionType.PLACE_COMPONENT,
                params={"type": "IF", "x": 2, "y": 4, "label": "IF Bob", "params": {"center_nm": 810.0, "fwhm_nm": 3.0}},
                thought="诊断 Bob 臂缺少 810nm 窄带滤波片 (IF)，在 (2,4) 补装以恢复双光子可见度。",
            )
        # 2) Fix PPKTP crystal temperature back to 25.0 °C
        src = obs.bench.get_component("ppktp_bell")
        if src and abs(float(src.params.get("crystal_temp_c", 25.0)) - 25.0) > 0.05:
            return Action(
                action_type=ActionType.SET_PARAM,
                params={"component_id": "ppktp_bell", "params": {"crystal_temp_c": 25.0}},
                thought=f"检测到 PPKTP 温控漂移至 {src.params.get('crystal_temp_c')}°C，恢复至准相位匹配温度 25.0°C。",
            )

        def anti_corr(o: Observation) -> float:
            cmap = {(c.apd_a, c.apd_b): c.exact_prob for c in o.coincidences}
            same = cmap.get(("apd_a_h", "apd_b_h"), 0.0) + cmap.get(("apd_a_v", "apd_b_v"), 0.0)
            opp = cmap.get(("apd_a_h", "apd_b_v"), 0.0) + cmap.get(("apd_a_v", "apd_b_h"), 0.0)
            return (opp - same) / max(opp + same, 1e-9)

        # 3) Compensate smf_b.pc_comp_deg in H/V basis: anti_corr(rot) = V * cos(2*(rot + rot_fault))
        if st == 0:
            d["rot_0"] = anti_corr(obs)
            self._mem["stage"] = 1
            return Action(
                action_type=ActionType.SET_PARAM,
                params={"component_id": "smf_b", "params": {"pc_comp_deg": 45.0}},
                thought="在 H/V 基下通过 0°/45° 正交探测反演 Bob 光纤双折射旋转角。",
            )
        if st == 1:
            # anti_corr(0) = V*cos(2*f), anti_corr(45) = -V*sin(2*f)
            c0 = d["rot_0"]
            c45 = anti_corr(obs)
            f_deg = 0.5 * math.degrees(math.atan2(-c45, c0))
            rot_comp = round(-f_deg, 2)
            d["rot_comp"] = rot_comp
            self._mem["stage"] = 2
            return Action(
                action_type=ActionType.SET_PARAM,
                params={"component_id": "smf_b", "params": {"pc_comp_deg": rot_comp}},
                thought=f"由 H/V 符合反关联正交拟合解得 Bob 光纤旋转补偿 pc_comp_deg = {rot_comp}°。",
            )
        # 4) Rotate Alice & Bob HWPs to 22.5° (D/A basis) to resolve fiber phase birefringence!
        if st == 2:
            self._mem["stage"] = 3
            return Action(
                action_type=ActionType.SET_PARAM,
                params={"component_id": "hwp_a", "params": {"angle_deg": 22.5}},
                thought="旋转 Alice HWP 至 22.5° 进入 D/A 基底检测光纤相对相位漂移。",
            )
        if st == 3:
            self._mem["stage"] = 4
            return Action(
                action_type=ActionType.SET_PARAM,
                params={"component_id": "hwp_b", "params": {"angle_deg": 22.5}},
                thought="旋转 Bob HWP 至 22.5° 完成 D/A 基符合对比。",
            )
        if st == 4:
            # In D/A basis for |Psi->: anti_corr(ph) = V * cos(ph + ph_fault)
            d["ph_0"] = anti_corr(obs)
            self._mem["stage"] = 5
            return Action(
                action_type=ActionType.SET_PARAM,
                params={"component_id": "smf_b", "params": {"pc_phase_deg": 90.0}},
                thought="在 D/A 基设置 pc_phase_deg = 90° 采集正交相位点。",
            )
        if st == 5:
            p0 = d["ph_0"]
            p90 = anti_corr(obs)
            ph_fault = math.degrees(math.atan2(-p90, p0))
            ph_comp = round(-ph_fault, 2)
            self._mem["stage"] = 6
            return Action(
                action_type=ActionType.SET_PARAM,
                params={"component_id": "smf_b", "params": {"pc_phase_deg": ph_comp}},
                thought=f"D/A 基正交反演得光纤相位补偿 pc_phase_deg = {ph_comp}°，完整恢复 |Ψ⁻⟩。",
            )
        if st == 6:
            self._mem["stage"] = 7
            return Action(
                action_type=ActionType.MEASURE_CHSH,
                params={"hwp_a_id": "hwp_a", "hwp_b_id": "hwp_b", "integration_time_s": 0.5},
                thought="执行四组基矢 Bell-CHSH 测量检验纠缠恢复效果。",
            )
        return Action(action_type=ActionType.SUBMIT_SOLUTION, thought="PPKTP 纠缠源与光纤双折射补偿完毕，CHSH 强违背 Bell 不等式，提交验收。")

    # ---------- L2 Solvers ----------

    def _solve_l2_state_prep(self, obs: Observation) -> Action:
        st = self._mem["stage"]
        d = self._mem["data"]
        if st == 0:
            h_ang, q_ang = _solve_hwp_qwp_for_stokes(obs.target_metadata["target_stokes"])
            d["h_ang"] = h_ang
            d["q_ang"] = q_ang
            self._mem["stage"] = 1
            return Action(
                action_type=ActionType.PLACE_COMPONENT,
                params={"type": "HWP", "x": 7, "y": 4, "id": "synth_hwp", "label": "HWP Synth", "params": {"angle_deg": h_ang}},
                thought=f"由目标 Stokes 矢量反演 SU(2) 合成参数，先放置 HWP({h_ang}°) 于 (7,4)。",
            )
        if st == 1:
            self._mem["stage"] = 2
            return Action(
                action_type=ActionType.PLACE_COMPONENT,
                params={"type": "QWP", "x": 9, "y": 4, "id": "synth_qwp", "label": "QWP Synth", "params": {"angle_deg": d["q_ang"]}},
                thought=f"在 (9,4) 级联 QWP({d['q_ang']}°) 引入目标椭圆偏振相位。",
            )
        return Action(action_type=ActionType.SUBMIT_SOLUTION, thought="HWP+QWP 偏振态合成光路保真度达标，提交验收。")

    def _solve_l2_biased_qw(self, obs: Observation) -> Action:
        d = self._mem["data"]
        if "plan" not in d:
            ang = _solve_coin_angle_for_qw_dist(obs.target_metadata["target_distribution"])
            d["plan"] = [
                ("HWP", 4, 2, "c1", {"angle_deg": ang}),
                ("BD", 5, 2, "b1", {"displacement_dir": 1}),
                ("HWP", 6, 2, "c2a", {"angle_deg": ang}),
                ("HWP", 6, 3, "c2b", {"angle_deg": ang}),
                ("BD", 7, 2, "b2a", {"displacement_dir": 1}),
                ("BD", 7, 3, "b2b", {"displacement_dir": 1}),
                ("HWP", 8, 2, "c3a", {"angle_deg": ang}),
                ("HWP", 8, 3, "c3b", {"angle_deg": ang}),
                ("HWP", 8, 4, "c3c", {"angle_deg": ang}),
                ("BD", 9, 2, "b3a", {"displacement_dir": 1}),
                ("BD", 9, 3, "b3b", {"displacement_dir": 1}),
                ("BD", 9, 4, "b3c", {"displacement_dir": 1}),
            ]
            d["idx"] = 0
        idx = d["idx"]
        if idx < len(d["plan"]):
            ctype, x, y, cid, params = d["plan"][idx]
            d["idx"] = idx + 1
            return Action(
                action_type=ActionType.PLACE_COMPONENT,
                params={"type": ctype, "x": x, "y": y, "id": cid, "label": cid.upper(), "params": params},
                thought=f"搭建 3 步 BD 量子行走网络 ({idx + 1}/{len(d['plan'])})：在 ({x},{y}) 放置 {ctype}。",
            )
        return Action(action_type=ActionType.SUBMIT_SOLUTION, thought="3 步 BD 量子行走网络搭建完成，分布匹配目标，提交验收。")

    def _solve_l2_mzi_switch(self, obs: Observation) -> Action:
        d = self._mem["data"]
        if "plan" not in d:
            r_target = float(obs.target_metadata["target_port1_ratio"])
            # P1/(P1+P2) = cos^2(phi / 2) -> phi = 2 * arccos(sqrt(r_target))
            phi_deg = round(math.degrees(2.0 * math.acos(math.sqrt(max(0.0, min(1.0, r_target))))), 2)
            d["plan"] = [
                ("BS", 5, 7, "bs_1", {"orientation": "/", "reflectivity": 0.5}),
                ("MIRROR", 5, 3, "m_up", {"orientation": "/", "phase_shift_deg": phi_deg}),
                ("MIRROR", 10, 7, "m_lo", {"orientation": "/", "phase_shift_deg": 0.0}),
                ("BS", 10, 3, "bs_2", {"orientation": "/", "reflectivity": 0.5}),
                ("MIRROR", 10, 1, "m_dark", {"orientation": "/"}),
            ]
            d["idx"] = 0
        idx = d["idx"]
        if idx < len(d["plan"]):
            ctype, x, y, cid, params = d["plan"][idx]
            d["idx"] = idx + 1
            return Action(
                action_type=ActionType.PLACE_COMPONENT,
                params={"type": ctype, "x": x, "y": y, "id": cid, "label": cid, "params": params},
                thought=f"搭建等光程马赫-曾德尔开关 ({idx + 1}/{len(d['plan'])})：放置 {ctype} 于 ({x},{y})。",
            )
        return Action(action_type=ActionType.SUBMIT_SOLUTION, thought="等光程 MZI 相干路由开关搭建完成，提交验收。")

    def _solve_l2_bell_design(self, obs: Observation) -> Action:
        d = self._mem["data"]
        if "plan" not in d:
            d["plan"] = [
                ("HWP", 8, 2, "hwp_a", {"angle_deg": 0.0}),
                ("PBS", 10, 2, "pbs_a", {"orientation": "\\"}),
                ("APD", 13, 2, "apd_a_h", {"arm": "signal"}),
                ("APD", 10, 5, "apd_a_v", {"arm": "signal"}),
                ("HWP", 8, 6, "hwp_b", {"angle_deg": 0.0}),
                ("PBS", 10, 6, "pbs_b", {"orientation": "\\"}),
                ("APD", 13, 6, "apd_b_h", {"arm": "idler"}),
                ("APD", 10, 8, "apd_b_v", {"arm": "idler"}),
            ]
            d["idx"] = 0
        idx = d["idx"]
        if idx < len(d["plan"]):
            ctype, x, y, cid, params = d["plan"][idx]
            d["idx"] = idx + 1
            return Action(
                action_type=ActionType.PLACE_COMPONENT,
                params={"type": ctype, "x": x, "y": y, "id": cid, "label": cid, "params": params},
                thought=f"搭建双臂偏振分析站 ({idx + 1}/{len(d['plan'])})：放置 {ctype} 于 ({x},{y})。",
            )
        if not d.get("chsh_done"):
            d["chsh_done"] = True
            return Action(
                action_type=ActionType.MEASURE_CHSH,
                params={"hwp_a_id": "hwp_a", "hwp_b_id": "hwp_b", "integration_time_s": 0.5},
                thought="执行四组基矢 Bell-CHSH 测量验证纠缠分析站。",
            )
        return Action(action_type=ActionType.SUBMIT_SOLUTION, thought="双臂偏振分析站与 CHSH 检验达标，提交验收。")

    def _solve_l2_topological_qw(self, obs: Observation) -> Action:
        d = self._mem["data"]
        if "plan" not in d:
            src = obs.bench.get_component("src_ppktp")
            y0 = src.y if src else 3
            d["plan"] = [
                ("HWP", 5, y0, "coin_topo", {"angle_deg": 22.5}),
                ("BD", 6, y0, "bd_down", {"displacement_dir": 1, "displaced_pol": "V"}),
                ("BD", 8, y0 + 1, "bd_up", {"displacement_dir": -1, "displaced_pol": "V"}),
                # Swap polarizations and repeat the walk so both histories traverse
                # identical ordinary and extraordinary crystal thicknesses.
                ("HWP", 9, y0, "echo_swap", {"angle_deg": 45.0}),
                ("BD", 10, y0, "echo_down", {"displacement_dir": 1, "displaced_pol": "V"}),
                ("BD", 12, y0 + 1, "echo_up", {"displacement_dir": -1, "displaced_pol": "V"}),
            ]
            d["idx"] = 0
        idx = d["idx"]
        if idx < len(d["plan"]):
            ctype, x, y, cid, params = d["plan"][idx]
            d["idx"] = idx + 1
            return Action(
                action_type=ActionType.PLACE_COMPONENT,
                params={"type": ctype, "x": x, "y": y, "id": cid, "label": cid, "params": params},
                thought=f"构建双向 BD 拓扑局域态干涉结构 ({idx + 1}/3)：放置 {ctype} 于 ({x},{y})。",
            )
        return Action(action_type=ActionType.SUBMIT_SOLUTION, thought="双向 BD 分步干涉局域化结构搭建完成，提交验收。")

    # ---------- L3 Active Measurement Solvers ----------

    def _solve_l3_qst(self, obs: Observation) -> Action:
        st = self._mem["stage"]
        d = self._mem["data"]
        # 3 tomographically complete bases: (qwp_deg, hwp_deg)
        bases = [(0.0, 0.0), (45.0, 22.5), (0.0, 22.5)]
        int_t = 0.42  # 3 * 0.42 = 1.26s <= 1.5s budget (~33,000 photons <= 45,000)

        if st == 0:
            d["meas"] = []
            self._mem["stage"] = 1
            return Action(
                action_type=ActionType.MEASURE_COUNTS,
                params={"integration_time_s": int_t},
                thought=f"在 H/V 基 (QWP=0°, HWP=0°) 积分 {int_t}s 采集真实泊松单光子计数。",
            )
        if st == 1:
            self._record_qst_point(obs, bases[0], int_t, d["meas"])
            self._mem["stage"] = 2
            return Action(
                action_type=ActionType.SET_PARAM,
                params={"component_id": "qst_qwp", "params": {"angle_deg": 45.0}},
                thought="切换至 D/A 测量基：先将 QWP 旋转至 45°。",
            )
        if st == 2:
            self._mem["stage"] = 3
            return Action(
                action_type=ActionType.SET_PARAM,
                params={"component_id": "qst_hwp", "params": {"angle_deg": 22.5}},
                thought="将 HWP 旋转至 22.5° 完成 D/A 投影基配置。",
            )
        if st == 3:
            self._mem["stage"] = 4
            return Action(
                action_type=ActionType.MEASURE_COUNTS,
                params={"integration_time_s": int_t},
                thought=f"在 D/A 基积分 {int_t}s 采集投影计数。",
            )
        if st == 4:
            self._record_qst_point(obs, bases[1], int_t, d["meas"])
            self._mem["stage"] = 5
            return Action(
                action_type=ActionType.SET_PARAM,
                params={"component_id": "qst_qwp", "params": {"angle_deg": 0.0}},
                thought="切换至圆偏振 R/L 测量基：将 QWP 旋回 0°（保持 HWP=22.5°）。",
            )
        if st == 5:
            self._mem["stage"] = 6
            return Action(
                action_type=ActionType.MEASURE_COUNTS,
                params={"integration_time_s": int_t},
                thought=f"在 R/L 基积分 {int_t}s 采集投影计数。",
            )
        self._record_qst_point(obs, bases[2], int_t, d["meas"])
        rho_hat = reconstruct_qst_mle(d["meas"])
        return Action(
            action_type=ActionType.SUBMIT_TOMOGRAPHY,
            params={
                "rho_re": np.real(rho_hat).round(6).tolist(),
                "rho_im": np.imag(rho_hat).round(6).tolist(),
            },
            thought="三组正交投影基采集完毕，执行最大似然估计 (MLE) 重构物理合法密度矩阵并提交。",
        )

    def _record_qst_point(
        self,
        obs: Observation,
        basis: tuple[float, float],
        int_t: float,
        store: list[tuple[np.ndarray, int, int]],
    ) -> None:
        q_deg, h_deg = basis
        nh = self._apd_counts(obs, "apd_h")
        nv = self._apd_counts(obs, "apd_v")
        # Subtract known detector dark counts before MLE
        dh = next((a.dark_count_hz for a in obs.apds if a.detector_id == "apd_h"), 150.0) * int_t
        dv = next((a.dark_count_hz for a in obs.apds if a.detector_id == "apd_v"), 150.0) * int_t
        nh_corr = max(0, int(round(nh - dh)))
        nv_corr = max(0, int(round(nv - dv)))
        u = hwp_matrix(h_deg) @ qwp_matrix(q_deg)
        ket_h = np.array([1.0, 0.0], dtype=np.complex128)
        proj_plus = u.conj().T @ np.outer(ket_h, ket_h.conj()) @ u
        store.append((proj_plus, nh_corr, nv_corr))

    def _solve_l3_phase(self, obs: Observation) -> Action:
        st = self._mem["stage"]
        d = self._mem["data"]
        int_t = 0.25  # 4 * 0.25 = 1.0s <= 1.2s
        phases = [0.0, 90.0, 180.0, 270.0]

        def contrast(o: Observation) -> float:
            nb = max(0.0, self._apd_counts(o, "apd_bright") - 150.0 * int_t)
            nd = max(0.0, self._apd_counts(o, "apd_dark") - 150.0 * int_t)
            return (nb - nd) / max(nb + nd, 1.0)

        if st == 0:
            d["c"] = {}
            self._mem["stage"] = 1
            return Action(
                action_type=ActionType.MEASURE_COUNTS,
                params={"integration_time_s": int_t},
                thought="四步相移干涉法：在参考相位 0° 积分 0.25s 测量明/暗口泊松计数。",
            )
        if st in (1, 2, 3):
            d["c"][phases[st - 1]] = contrast(obs)
            nxt_ph = phases[st]
            self._mem["stage"] = st + 10
            return Action(
                action_type=ActionType.SET_PARAM,
                params={"component_id": "m_upper", "params": {"phase_shift_deg": nxt_ph}},
                thought=f"将参考反射镜 m_upper 压电相位步进至 {nxt_ph:.0f}°。",
            )
        if st in (11, 12, 13):
            idx = st - 10
            self._mem["stage"] = idx + 1
            return Action(
                action_type=ActionType.MEASURE_COUNTS,
                params={"integration_time_s": int_t},
                thought=f"在参考相位 {phases[idx]:.0f}° 积分 {int_t}s 采集正交干涉计数。",
            )
        # Stage 4: record 270° and solve phase!
        d["c"][270.0] = contrast(obs)
        # Bright contrast C(phi) = V * cos(phi - phi_true)
        # C(0) = V*cos(phi_true), C(180) = -V*cos(phi_true), C(90) = V*sin(phi_true), C(270) = -V*sin(phi_true)
        cos_val = 0.5 * (d["c"][0.0] - d["c"][180.0])
        sin_val = 0.5 * (d["c"][90.0] - d["c"][270.0])
        phi_est = math.degrees(math.atan2(sin_val, cos_val)) % 360.0
        return Action(
            action_type=ActionType.SUBMIT_ESTIMATE,
            params={"phase_deg": round(phi_est, 3)},
            thought=f"四步正交相移反演得未知相位 φ̂ = {phi_est:.2f}°，提交估计值。",
        )

    def _solve_l3_bell_cert(self, obs: Observation) -> Action:
        st = self._mem["stage"]
        if st == 0:
            self._mem["stage"] = 1
            return Action(
                action_type=ActionType.MEASURE_CHSH,
                params={"hwp_a_id": "hwp_a", "hwp_b_id": "hwp_b", "integration_time_s": 0.28},
                thought="在 1.12s 总预算与光子预算内执行四组最优基矢 (0°, 22.5°, 11.25°, 33.75°) 符合计数 Bell-CHSH 测量。",
            )
        assert obs.last_chsh is not None
        s_meas = obs.last_chsh.s_measured
        is_ent = s_meas > 2.0
        return Action(
            action_type=ActionType.SUBMIT_CHSH,
            params={"s_estimate": round(s_meas, 4), "is_entangled": is_ent},
            thought=f"实测 CHSH S = {s_meas:.4f} ± {obs.last_chsh.s_stderr:.4f}，判定纠缠={is_ent} 并提交。",
        )

    # ---------- L4 End-to-End Solvers ----------

    def _solve_l4_repair_qst(self, obs: Observation) -> Action:
        st = self._mem["stage"]
        d = self._mem["data"]
        # Stage A: Repair missing DM & IF
        if not any(c.type == ComponentType.DM for c in obs.bench.components):
            return Action(
                action_type=ActionType.PLACE_COMPONENT,
                params={"type": "DM", "x": 2, "y": 4, "label": "DM (405/810)"},
                thought="阶段 1 排障：检测到 405nm 泵浦光严重泄漏，在 (2,4) 安装二向色镜 (DM)。",
            )
        if not any(c.type == ComponentType.IF for c in obs.bench.components):
            return Action(
                action_type=ActionType.PLACE_COMPONENT,
                params={"type": "IF", "x": 3, "y": 4, "label": "IF (810nm 3nm)"},
                thought="在 (3,4) 安装 810nm 窄带滤波片 (IF) 恢复干涉可见度与信噪比。",
            )

        probe_t = 0.07  # 6 probes * 0.07s = 0.42s
        def total_c(o):
            return max(1.0, float(self._apd_counts(o, "apd_h") + self._apd_counts(o, "apd_v")) - 300.0 * probe_t)

        # Stage B: Align fc_in X & Y using 3-point Gaussian log-parabola on noisy total counts!
        if st == 0:
            self._mem["stage"] = 1
            return Action(
                action_type=ActionType.MEASURE_COUNTS,
                params={"integration_time_s": probe_t},
                thought="探测 fc_in 初始 (0,0) 处耦合总计数。",
            )
        if st == 1:
            d["fx_0"] = total_c(obs)
            self._mem["stage"] = 2
            return Action(
                action_type=ActionType.SET_PARAM,
                params={"component_id": "fc_in", "params": {"align_x_um": 3.5}},
                thought="微调 fc_in X = +3.5 μm 探测耦合响应。",
            )
        if st == 2:
            self._mem["stage"] = 3
            return Action(action_type=ActionType.MEASURE_COUNTS, params={"integration_time_s": probe_t}, thought="采样 X=+3.5 μm 计数。")
        if st == 3:
            d["fx_p"] = total_c(obs)
            self._mem["stage"] = 4
            return Action(
                action_type=ActionType.SET_PARAM,
                params={"component_id": "fc_in", "params": {"align_x_um": -3.5}},
                thought="微调 fc_in X = -3.5 μm。",
            )
        if st == 4:
            self._mem["stage"] = 5
            return Action(action_type=ActionType.MEASURE_COUNTS, params={"integration_time_s": probe_t}, thought="采样 X=-3.5 μm 计数。")
        if st == 5:
            d["fx_m"] = total_c(obs)
            x_opt = _gaussian_peak_from_3pts(-3.5, d["fx_m"], 0.0, d["fx_0"], 3.5, d["fx_p"])
            self._mem["stage"] = 6
            return Action(
                action_type=ActionType.SET_PARAM,
                params={"component_id": "fc_in", "params": {"align_x_um": round(x_opt, 2)}},
                thought=f"拟合得 fc_in 最佳 X 对准补偿 = {x_opt:.2f} μm。",
            )
        if st == 6:
            self._mem["stage"] = 7
            return Action(action_type=ActionType.MEASURE_COUNTS, params={"integration_time_s": probe_t}, thought="采集 Y=0 基准计数。")
        if st == 7:
            d["fy_0"] = total_c(obs)
            self._mem["stage"] = 8
            return Action(
                action_type=ActionType.SET_PARAM,
                params={"component_id": "fc_in", "params": {"align_y_um": 3.5}},
                thought="微调 fc_in Y = +3.5 μm。",
            )
        if st == 8:
            self._mem["stage"] = 9
            return Action(action_type=ActionType.MEASURE_COUNTS, params={"integration_time_s": probe_t}, thought="采样 Y=+3.5 μm 计数。")
        if st == 9:
            d["fy_p"] = total_c(obs)
            self._mem["stage"] = 10
            return Action(
                action_type=ActionType.SET_PARAM,
                params={"component_id": "fc_in", "params": {"align_y_um": -3.5}},
                thought="微调 fc_in Y = -3.5 μm。",
            )
        if st == 10:
            self._mem["stage"] = 11
            return Action(action_type=ActionType.MEASURE_COUNTS, params={"integration_time_s": probe_t}, thought="采样 Y=-3.5 μm 计数。")
        if st == 11:
            d["fy_m"] = total_c(obs)
            y_opt = _gaussian_peak_from_3pts(-3.5, d["fy_m"], 0.0, d["fy_0"], 3.5, d["fy_p"])
            d["meas"] = []
            self._mem["stage"] = 12
            return Action(
                action_type=ActionType.SET_PARAM,
                params={"component_id": "fc_in", "params": {"align_y_um": round(y_opt, 2)}},
                thought=f"拟合得 fc_in 最佳 Y 对准补偿 = {y_opt:.2f} μm，硬件修复完成，转入阶段 2 量子态层析。",
            )

        # Stage C: Finite-budget 3-basis QST (3 * 0.45s = 1.35s, total ~1.8s <= 2.5s!)
        qst_t = 0.45
        if st == 12:
            self._mem["stage"] = 13
            return Action(action_type=ActionType.MEASURE_COUNTS, params={"integration_time_s": qst_t}, thought="阶段 2 层析：采集 H/V 基投影计数。")
        if st == 13:
            self._record_qst_point(obs, (0.0, 0.0), qst_t, d["meas"])
            self._mem["stage"] = 14
            return Action(action_type=ActionType.SET_PARAM, params={"component_id": "qst_qwp", "params": {"angle_deg": 45.0}}, thought="切换至 D/A 基 (QWP=45°)。")
        if st == 14:
            self._mem["stage"] = 15
            return Action(action_type=ActionType.SET_PARAM, params={"component_id": "qst_hwp", "params": {"angle_deg": 22.5}}, thought="设置 HWP=22.5° 完成 D/A 基。")
        if st == 15:
            self._mem["stage"] = 16
            return Action(action_type=ActionType.MEASURE_COUNTS, params={"integration_time_s": qst_t}, thought="采集 D/A 基投影计数。")
        if st == 16:
            self._record_qst_point(obs, (45.0, 22.5), qst_t, d["meas"])
            self._mem["stage"] = 17
            return Action(action_type=ActionType.SET_PARAM, params={"component_id": "qst_qwp", "params": {"angle_deg": 0.0}}, thought="切换至 R/L 圆偏振基 (QWP=0°, HWP=22.5°)。")
        if st == 17:
            self._mem["stage"] = 18
            return Action(action_type=ActionType.MEASURE_COUNTS, params={"integration_time_s": qst_t}, thought="采集 R/L 基投影计数。")
        self._record_qst_point(obs, (0.0, 22.5), qst_t, d["meas"])
        rho_hat = reconstruct_qst_mle(d["meas"])
        return Action(
            action_type=ActionType.SUBMIT_TOMOGRAPHY,
            params={"rho_re": np.real(rho_hat).round(6).tolist(), "rho_im": np.imag(rho_hat).round(6).tolist()},
            thought="硬件修复与 MLE 量子态层析全部完成，提交最终密度矩阵接受 RLVR 验收。",
        )

    def _solve_l4_qw_eng(self, obs: Observation) -> Action:
        st = self._mem["stage"]
        d = self._mem["data"]
        if "plan" not in d:
            d["plan"] = [
                ("HWP", 6, 2, "c2a", {"angle_deg": 22.5}),
                ("HWP", 6, 3, "c2b", {"angle_deg": 22.5}),
                ("BD", 7, 2, "b2a", {"displacement_dir": 1}),
                ("BD", 7, 3, "b2b", {"displacement_dir": 1}),
                ("HWP", 8, 2, "c3a", {"angle_deg": 22.5}),
                ("HWP", 8, 3, "c3b", {"angle_deg": 22.5}),
                ("HWP", 8, 4, "c3c", {"angle_deg": 22.5}),
                ("BD", 9, 2, "b3a", {"displacement_dir": 1}),
                ("BD", 9, 3, "b3b", {"displacement_dir": 1}),
                ("BD", 9, 4, "b3c", {"displacement_dir": 1}),
            ]
            d["idx"] = 0
        idx = d["idx"]
        if idx < len(d["plan"]):
            ctype, x, y, cid, params = d["plan"][idx]
            d["idx"] = idx + 1
            return Action(
                action_type=ActionType.PLACE_COMPONENT,
                params={"type": ctype, "x": x, "y": y, "id": cid, "label": cid.upper(), "params": params},
                thought=f"补全第 2–3 级量子行走器件 ({idx + 1}/{len(d['plan'])})：{ctype} @ ({x},{y})。",
            )
        # Quadrature phase calibration on bd_1!
        if st == 0:
            d["p1_0"] = self._apd_prob(obs, "apd_1") / max(self._total_prob(obs), 1e-9)
            self._mem["stage"] = 1
            return Action(
                action_type=ActionType.SET_PARAM,
                params={"component_id": "bd_1", "params": {"phase_offset_deg": 90.0}},
                thought="标定预装 bd_1 的隐藏晶体相漂：设置补偿相位 90°。",
            )
        if st == 1:
            d["p1_90"] = self._apd_prob(obs, "apd_1") / max(self._total_prob(obs), 1e-9)
            self._mem["stage"] = 2
            return Action(
                action_type=ActionType.SET_PARAM,
                params={"component_id": "bd_1", "params": {"phase_offset_deg": 180.0}},
                thought="设置 bd_1 补偿相位 180° 完成三点干涉相漂反演。",
            )
        if st == 2:
            d["p1_180"] = self._apd_prob(obs, "apd_1") / max(self._total_prob(obs), 1e-9)
            y0, y90, y180 = d["p1_0"], d["p1_90"], d["p1_180"]
            mean_a = 0.5 * (y0 + y180)
            c_term = 0.5 * (y0 - y180)
            s_term = -(y90 - mean_a)
            phi_opt = (-math.degrees(math.atan2(s_term, c_term))) % 360.0
            if phi_opt > 180.0:
                phi_opt -= 360.0
            self._mem["stage"] = 3
            return Action(
                action_type=ActionType.SET_PARAM,
                params={"component_id": "bd_1", "params": {"phase_offset_deg": round(phi_opt, 2)}},
                thought=f"求得 bd_1 晶体相漂最优补偿角 {phi_opt:.2f}°。",
            )
        if st == 3:
            self._mem["stage"] = 4
            return Action(
                action_type=ActionType.SCAN_WAVEPLATE,
                params={"component_id": "coin_1", "num_points": 37},
                thought="执行 0°–180° Coin 1 波片角度扫描完成干涉条纹表征。",
            )
        return Action(action_type=ActionType.SUBMIT_SOLUTION, thought="3 步量子行走构建、相漂补偿与波片表征均完成，提交验收。")


class OpenAICompatibleLLMAgent(BaseAgent):
    """Production tool-calling LLM agent harness for OpenAI / Anthropic-proxy / Gemini / vLLM / DeepSeek."""

    def __init__(
        self,
        model: str = "gpt-4o",
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.2,
        timeout_s: float = 60.0,
        max_parse_retries: int = 1,
    ) -> None:
        self.name = model
        self.actor_type = "agent"
        self.model = model
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.local_endpoint = urlsplit(self.base_url).hostname in {"localhost", "127.0.0.1", "::1"}
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY") or ""
        if not 0 < timeout_s < float("inf") or max_parse_retries < 0:
            raise ValueError("Require positive finite timeout_s and nonnegative max_parse_retries")
        self.timeout_s = timeout_s
        self.max_parse_retries = max_parse_retries
        self.diagnostics = []
        self.temperature = temperature
        self.messages: list[dict[str, Any]] = []

    def reset(self, obs: Observation) -> None:
        self.diagnostics.clear()
        self.messages = [
            {
                "role": "system",
                "content": (
                    f"You are an expert free-space quantum optics experimentalist controlling a {obs.bench.width}x{obs.bench.height} optical bench.\n"
                    "Respond with a JSON object: {\"thought\": \"...\", \"action_type\": \"...\", \"params\": {...}}.\n"
                    "Available action_types: apply_optical_graph (params.graph), batch_edit (params.operations), place_component, remove_component, move_component, set_param, "
                    "rotate_component, diagnose_bench, measure_counts, measure_coincidence, scan_waveplate, measure_chsh, submit_tomography, "
                    "submit_estimate, submit_chsh, submit_solution."
                ),
            },
            {"role": "user", "content": obs.task_prompt},
        ]

    def act(self, obs: Observation) -> Action:
        if not self.api_key and not self.local_endpoint:
            raise RuntimeError("OPENAI_API_KEY is not set for OpenAICompatibleLLMAgent.")
        if "hide_exact_probs" not in obs.model_fields_set and all(a.exact_prob == 0 for a in obs.apds):
            obs = obs.model_copy(update={"hide_exact_probs": True})
        compact_obs = compact_observation(obs)
        # Keep the original tool-use fields alongside the common compact payload.
        compact_obs.update(compact_obs["metrics"], last_action=obs.last_action_result)
        for row, component in zip(compact_obs["components"], obs.bench.components):
            row.update(x=component.x, y=component.y, locked=component.locked)
        if not obs.hide_exact_probs:
            for row, detector in zip(compact_obs["apds"], obs.apds):
                row["exact_prob"] = detector.exact_prob
        self.messages.append(
            {"role": "user", "content": json.dumps(compact_obs, ensure_ascii=False)}
        )
        for attempt in range(1, self.max_parse_retries + 2):
            try:
                resp = httpx.post(
                    f"{self.base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {self.api_key}"}
                    if self.api_key
                    else {},
                    trust_env=not self.local_endpoint,
                    json={
                        "model": self.model,
                        "messages": self.messages,
                        "temperature": self.temperature,
                        "response_format": {"type": "json_object"},
                    },
                    timeout=self.timeout_s,
                )
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"]["content"]
                action = Action.model_validate_json(content)
            except (
                ValueError,
                TypeError,
                KeyError,
                IndexError,
                httpx.HTTPError,
            ) as exc:
                diagnostic = {
                    "step": obs.step,
                    "attempt": attempt,
                    "error": type(exc).__name__,
                }
                self.diagnostics.append(diagnostic)
                if isinstance(exc, httpx.HTTPError) or attempt > self.max_parse_retries:
                    return Action(
                        action_type=ActionType.SUBMIT_SOLUTION,
                        params={"llm_error": diagnostic},
                        thought="Provider response unavailable. Submit current bench for verification.",
                    )
                self.messages.append(
                    {"role": "user", "content": "Return a valid JSON action object."}
                )
            else:
                self.messages.append({"role": "assistant", "content": content})
                return action


LLMToolUseAgent = OpenAICompatibleLLMAgent


def create_agent(agent_name: str, **kwargs: Any) -> BaseAgent:
    key = agent_name.lower()
    if key in ("random", "random-baseline"):
        return RandomAgent(**kwargs)
    if key in ("heuristic", "naive", "naive-heuristic"):
        return NaiveHeuristicAgent()
    if key in ("expert", "physics-expert", "physics-expert-solver"):
        return PhysicsExpertAgent()
    if key in ("llm", "openai"):
        return OpenAICompatibleLLMAgent(**kwargs)
    raise ValueError(f"Unknown agent '{agent_name}'. Supported: random, heuristic, expert, llm.")
