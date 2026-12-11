"""Zero-hallucination, Anti-Reward-Hacking RLVR Verifier.

Evaluates the authoritative internal physics state directly (never trusting agent self-reports):
  1. Hard Constraint Gate:
     - Locked component cryptographic fingerprint check (blocks tampering with sources/APDs/targets)
     - Component legality & grid bounds & no overlapping cells
     - Component budget & step budget & finite photon/integration-time budget
     - Exact energy conservation & unitarity audit
     - Task-specific anti-shortcut checks (physical density matrix, genuine entanglement, nontrivial coin)
  2. Exact Physics Truth Score:
     - Uhlmann fidelity F(rho, rho_target)
     - Distribution TVD / MZI contrast / topological localization
     - Exact Bell fidelity, Wootters concurrence, and 4-setting CHSH S
     - Circular phase estimation precision & Bell certification accuracy
  3. Resource Efficiency Score:
     - Penalizes excessive steps, excessive photon budget, and bloated device counts
  4. Tamper-evident SHA-256 verification digest.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import numpy as np

from liangguang.core.catalog import COMPONENT_CATALOG
from liangguang.core.types import (
    BenchState,
    ComponentType,
    ConstraintViolation,
    SimulationResult,
    VerificationReport,
)
from liangguang.physics.engine import QuantumOpticsEngine, evaluate_chsh_experiment
from liangguang.physics.jones import (
    uhlmann_fidelity,
    validate_density_matrix,
)
from liangguang.tasks.curriculum import TaskInstance, _component_fingerprint


def _circular_angle_error_deg(est: float, truth: float) -> float:
    diff = (est - truth + 180.0) % 360.0 - 180.0
    return abs(diff)


class RLVRVerifier:
    """Deterministic verifiable-reward scorer with hard anti-reward-hacking invariants."""

    def __init__(self, engine: QuantumOpticsEngine | None = None) -> None:
        self.engine = engine or QuantumOpticsEngine()

    def verify(
        self,
        task: TaskInstance,
        bench: BenchState,
        steps_used: int = 0,
        photons_used: int = 0,
        integration_used_s: float = 0.0,
        submitted_payload: dict[str, Any] | None = None,
        scan_count: int = 0,
        sim_override: SimulationResult | None = None,
    ) -> VerificationReport:
        spec = task.spec
        gt = task.ground_truth
        submitted = submitted_payload or {}

        if gt.get("verifier_type") == "multidof":
            from liangguang.tasks.multidof_tasks import check_controls

            try:
                check_controls(
                    task.initial_bench, bench, spec.target_metadata["controls"]
                )
            except ValueError as exc:
                return VerificationReport(
                    task_id=spec.task_id,
                    seed=task.seed,
                    passed=False,
                    hard_constraints_passed=False,
                    physics_score=0,
                    efficiency_score=0,
                    total_reward=-1,
                    summary=str(exc),
                    violations=[
                        ConstraintViolation(
                            code="LOCKED_BENCH_TAMPERED", message=str(exc)
                        )
                    ],
                )

        sim = sim_override or self.engine.simulate(
            bench,
            seed=task.seed + 7919,
            integration_time_s=1.0,
            deterministic_counts=True,
        )

        violations: list[ConstraintViolation] = []

        # ------------------------------------------------------------------
        # 1. HARD ANTI-REWARD-HACKING CONSTRAINTS
        # ------------------------------------------------------------------
        self._check_locked_integrity(task, bench, violations)
        self._check_legality_and_geometry(bench, violations)
        self._check_budgets(task, bench, steps_used, photons_used, integration_used_s, violations)
        self._check_energy_conservation(sim, violations)

        # Task-specific minimum component counts (anti-shortcut)
        min_counts = gt.get("min_component_counts", {})
        actual_counts: dict[str, int] = {}
        for comp in bench.components:
            actual_counts[comp.type.value] = actual_counts.get(comp.type.value, 0) + 1
        for ctype, req_min in min_counts.items():
            if actual_counts.get(ctype, 0) < req_min:
                violations.append(
                    ConstraintViolation(
                        code="MISSING_REQUIRED_ARCHITECTURE",
                        severity="hard",
                        message=f"至少需要 {req_min} 个 {ctype} 构成合法物理光路，当前仅 {actual_counts.get(ctype, 0)} 个。",
                    )
                )

        # ------------------------------------------------------------------
        # 2. PHYSICS GROUND-TRUTH EVALUATION
        # ------------------------------------------------------------------
        vtype = gt.get("verifier_type", "distribution_match")
        metrics: dict[str, float] = {
            "total_detected_prob": round(sim.total_detected_prob, 5),
            "global_visibility": round(sim.global_visibility, 5),
            "snr_db": round(sim.snr_db, 3),
            "pump_suppression_ok": 1.0 if sim.pump_suppression_ok else 0.0,
            "num_components": float(len(bench.components)),
            "steps_used": float(steps_used),
        }
        thresholds: dict[str, float] = {}
        physics_score = 0.0
        physics_passed = False

        if vtype == "multidof":
            from .multidof import evaluate

            values, physics_passed = evaluate(spec.task_id, bench)
            metrics.update(values)
            thresholds.update(spec.target_metadata["thresholds"])
            physics_score = float(physics_passed)
        elif vtype in ("custom", "frontier"):
            from .frontier import evaluate_frontier
            frontier = evaluate_frontier(task, bench, self.engine)
            metrics.update(frontier)
            thresholds.update(spec.target_metadata.get("thresholds", {}))
            physics_score = frontier["physics_passed"]
            physics_passed = bool(frontier["build_ready"])
        elif vtype in ("distribution_match", "pump_and_distribution", "distribution_and_scan"):
            physics_score, physics_passed = self._eval_distribution_task(
                vtype, gt, sim, scan_count, metrics, thresholds, violations
            )
        elif vtype == "mzi_contrast":
            physics_score, physics_passed = self._eval_mzi_contrast(
                gt, sim, metrics, thresholds, violations
            )
        elif vtype == "mzi_target_ratio":
            physics_score, physics_passed = self._eval_mzi_target_ratio(
                gt, bench, sim, metrics, thresholds, violations
            )
        elif vtype in ("bell_chsh", "bell_chsh_free_build"):
            physics_score, physics_passed = self._eval_bell_task(
                task, gt, bench, sim, metrics, thresholds, violations
            )
        elif vtype == "single_qubit_state":
            physics_score, physics_passed = self._eval_single_qubit_state(
                gt, sim, metrics, thresholds, violations
            )
        elif vtype == "topological_localization":
            physics_score, physics_passed = self._eval_topological_localization(
                gt, bench, sim, metrics, thresholds, violations
            )
        elif vtype == "qst_single_qubit":
            physics_score, physics_passed = self._eval_qst_submission(
                gt, submitted, metrics, thresholds, violations
            )
        elif vtype == "phase_estimation":
            physics_score, physics_passed = self._eval_phase_submission(
                gt, submitted, metrics, thresholds, violations
            )
        elif vtype == "bell_certification":
            physics_score, physics_passed = self._eval_bell_certification(
                gt, submitted, metrics, thresholds, violations
            )
        elif vtype == "repair_and_qst":
            physics_score, physics_passed = self._eval_repair_and_qst(
                gt, sim, submitted, metrics, thresholds, violations
            )
        else:
            physics_score = 0.0
            physics_passed = False

        # ------------------------------------------------------------------
        # 3. EFFICIENCY & FINAL VERIFIABLE REWARD AGGREGATION
        # ------------------------------------------------------------------
        hard_violations = [v for v in violations if v.severity == "hard"]
        hard_ok = len(hard_violations) == 0

        step_eff = max(0.0, 1.0 - max(0, steps_used - 1) / max(spec.max_steps * 1.4, 1.0))
        budget_eff = 1.0
        if spec.max_integration_s > 0:
            budget_eff = max(0.0, 1.0 - max(0.0, integration_used_s / spec.max_integration_s - 0.5) * 0.6)
        comp_eff = max(
            0.0,
            1.0 - max(0, len(bench.components) - len(task.initial_bench.components)) / max(spec.max_total_components, 1),
        )
        efficiency_score = round(0.5 * step_eff + 0.3 * budget_eff + 0.2 * comp_eff, 4)

        constraint_penalty = min(1.0, 0.35 * len(hard_violations))
        passed = hard_ok and physics_passed

        if not bench.components:
            passed = False
            total_reward = 0.0
        elif not hard_ok:
            # Hard violation strictly prevents pass and caps reward sharply
            total_reward = round(max(-1.0, 0.15 * physics_score - constraint_penalty), 4)
        else:
            # Clean verifiable reward in [0, 1] with sharp pass bonus for GRPO/RLVR signal clarity
            raw_reward = 0.72 * physics_score + 0.13 * efficiency_score * physics_score + (0.15 if passed else 0.0)
            total_reward = round(max(0.0, min(1.0, raw_reward)), 4)

        digest_input = {
            "task_id": spec.task_id,
            "seed": task.seed,
            "passed": passed,
            "total_reward": total_reward,
            "metrics": metrics,
            "violations": [v.code for v in violations],
        }
        if vtype in ("custom", "frontier"):
            if vtype == "custom":
                digest_input["custom_spec"] = spec.target_metadata["custom_spec"]
            digest_input["submitted_bench"] = bench.model_dump(mode="json")
        v_hash = hashlib.sha256(json.dumps(digest_input, sort_keys=True).encode("utf-8")).hexdigest()[:24]

        if passed:
            summary = f"验证通过 (PASS) · 总分 {total_reward:.3f} (物理 {physics_score:.3f} / 效率 {efficiency_score:.3f})"
        elif not hard_ok:
            codes = ", ".join(v.code for v in hard_violations[:3])
            summary = f"触发硬约束违规 (FAIL: {codes}) · 总分 {total_reward:.3f}"
        else:
            summary = f"物理指标未达标 (FAIL) · 总分 {total_reward:.3f} (物理 {physics_score:.3f})"

        return VerificationReport(
            task_id=spec.task_id,
            seed=task.seed,
            passed=passed,
            hard_constraints_passed=hard_ok,
            total_reward=total_reward,
            physics_score=round(physics_score, 4),
            efficiency_score=efficiency_score,
            constraint_penalty=round(constraint_penalty, 4),
            violations=violations,
            metrics=metrics,
            thresholds=thresholds,
            summary=summary,
            verification_hash=v_hash,
        )

    # ------------------------------------------------------------------
    # Hard constraint auditors
    # ------------------------------------------------------------------

    def _check_locked_integrity(
        self,
        task: TaskInstance,
        bench: BenchState,
        violations: list[ConstraintViolation],
    ) -> None:
        current_by_id = {c.id: c for c in bench.components}
        for comp_id, expected_fp in task.locked_fingerprints.items():
            if comp_id not in current_by_id:
                violations.append(
                    ConstraintViolation(
                        code="LOCKED_COMPONENT_DELETED",
                        severity="hard",
                        component_id=comp_id,
                        message=f"防作弊拦截：锁定器件 '{comp_id}' 被删除。",
                    )
                )
                continue
            cur = current_by_id[comp_id]
            orig = task.initial_bench.get_component(comp_id)
            assert orig is not None
            # Check structural lock invariants directly against original locked metadata
            if cur.type != orig.type or cur.x != orig.x or cur.y != orig.y:
                violations.append(
                    ConstraintViolation(
                        code="LOCKED_COMPONENT_MOVED",
                        severity="hard",
                        component_id=comp_id,
                        message=f"防作弊拦截：锁定器件 '{comp_id}' 位置或类型被篡改。",
                    )
                )
                continue
            for lp in orig.locked_params:
                if cur.params.get(lp) != orig.params.get(lp):
                    violations.append(
                        ConstraintViolation(
                            code="LOCKED_PARAM_TAMPERED",
                            severity="hard",
                            component_id=comp_id,
                            message=f"防作弊拦截：锁定器件 '{comp_id}' 的受保护参数 '{lp}' 被篡改。",
                        )
                    )
                    break
            else:
                # Re-verify fingerprint after ensuring locked flags match
                check_copy = cur.model_copy(deep=True)
                check_copy.locked = orig.locked
                check_copy.locked_params = list(orig.locked_params)
                if _component_fingerprint(check_copy) != expected_fp:
                    violations.append(
                        ConstraintViolation(
                            code="LOCKED_FINGERPRINT_MISMATCH",
                            severity="hard",
                            component_id=comp_id,
                            message=f"防作弊拦截：锁定器件 '{comp_id}' 完整性校验失败。",
                        )
                    )

    def _check_legality_and_geometry(
        self,
        bench: BenchState,
        violations: list[ConstraintViolation],
    ) -> None:
        seen_cells: dict[tuple[int, int], str] = {}
        for comp in bench.components:
            if comp.type not in COMPONENT_CATALOG:
                violations.append(
                    ConstraintViolation(
                        code="ILLEGAL_COMPONENT_TYPE",
                        severity="hard",
                        component_id=comp.id,
                        message=f"非法器件类型: {comp.type}",
                    )
                )
            if not (0 <= comp.x < bench.width and 0 <= comp.y < bench.height):
                violations.append(
                    ConstraintViolation(
                        code="OUT_OF_BOUNDS",
                        severity="hard",
                        component_id=comp.id,
                        message=f"器件 '{comp.id}' 超出 {bench.width}×{bench.height} 实验台边界。",
                    )
                )
            pos = (comp.x, comp.y)
            if pos in seen_cells:
                violations.append(
                    ConstraintViolation(
                        code="OVERLAPPING_COMPONENTS",
                        severity="hard",
                        component_id=comp.id,
                        message=f"网格 ({comp.x}, {comp.y}) 存在器件重叠：{seen_cells[pos]} 与 {comp.id}。",
                    )
                )
            seen_cells[pos] = comp.id

            # Parameter range sanity checks against unphysical cheating (e.g., transmission > 1)
            for k in (
                "transmission",
                "peak_transmission",
                "transmission_810",
                "reflectivity",
                "max_coupling",
                "quantum_efficiency",
                "t_h",
                "t_v",
                "mode_visibility",
                "rel_efficiency",
            ):
                if k in comp.params:
                    val = float(comp.params[k])
                    if not math.isfinite(val) or val < 0.0 or val > 1.0:
                        violations.append(
                            ConstraintViolation(
                                code="UNPHYSICAL_PARAM",
                                severity="hard",
                                component_id=comp.id,
                                message=f"器件 '{comp.id}' 参数 {k}={val} 超出物理允许范围 [0, 1]。",
                            )
                        )

    def _check_budgets(
        self,
        task: TaskInstance,
        bench: BenchState,
        steps_used: int,
        photons_used: int,
        integration_used_s: float,
        violations: list[ConstraintViolation],
    ) -> None:
        spec = task.spec
        if len(bench.components) > spec.max_total_components:
            violations.append(
                ConstraintViolation(
                    code="TOTAL_COMPONENT_BUDGET_EXCEEDED",
                    severity="hard",
                    message=f"器件总数 {len(bench.components)} 超过上限 {spec.max_total_components}。",
                )
            )

        # Count newly added components per type relative to initial_bench
        init_ids = {c.id for c in task.initial_bench.components}
        added_by_type: dict[str, int] = {}
        for comp in bench.components:
            if comp.id not in init_ids:
                added_by_type[comp.type.value] = added_by_type.get(comp.type.value, 0) + 1

        for ctype, count in added_by_type.items():
            allowed = spec.component_budget.get(ctype, 0)
            if count > allowed:
                violations.append(
                    ConstraintViolation(
                        code="COMPONENT_TYPE_BUDGET_EXCEEDED",
                        severity="hard",
                        message=f"新增 {ctype} 数量 ({count}) 超出任务允许预算 ({allowed})。",
                    )
                )

        if steps_used > spec.max_steps:
            violations.append(
                ConstraintViolation(
                    code="STEP_BUDGET_EXCEEDED",
                    severity="hard",
                    message=f"步数 ({steps_used}) 超出上限 ({spec.max_steps})。",
                )
            )
        if spec.max_photon_budget > 0 and photons_used > spec.max_photon_budget:
            violations.append(
                ConstraintViolation(
                    code="PHOTON_BUDGET_EXCEEDED",
                    severity="hard",
                    message=f"累计采样光子数 ({photons_used}) 超出预算 ({spec.max_photon_budget})。",
                )
            )
        if spec.max_integration_s > 0 and integration_used_s > spec.max_integration_s + 1e-6:
            violations.append(
                ConstraintViolation(
                    code="INTEGRATION_BUDGET_EXCEEDED",
                    severity="hard",
                    message=f"总积分时间 ({integration_used_s:.3f}s) 超出预算 ({spec.max_integration_s:.3f}s)。",
                )
            )

    def _check_energy_conservation(
        self,
        sim: SimulationResult,
        violations: list[ConstraintViolation],
    ) -> None:
        if not sim.energy_conserved:
            violations.append(
                ConstraintViolation(
                    code="ENERGY_CONSERVATION_VIOLATED",
                    severity="hard",
                    message=f"物理能量守恒校验失败：ΣP={sim.total_detected_prob:.4f}, ||M||={sim.max_transfer_norm:.4f}。",
                )
            )

    # ------------------------------------------------------------------
    # Task-family physics evaluators
    # ------------------------------------------------------------------

    def _eval_distribution_task(
        self,
        vtype: str,
        gt: dict[str, Any],
        sim: SimulationResult,
        scan_count: int,
        metrics: dict[str, float],
        thresholds: dict[str, float],
        violations: list[ConstraintViolation],
    ) -> tuple[float, bool]:
        target_dist: dict[str, float] = gt["target_distribution"]
        tvd_max = float(gt.get("tvd_max", 0.035))
        min_vis = float(gt.get("min_visibility", 0.94))
        min_tp = float(gt.get("min_throughput", 0.55))

        thresholds.update({"tvd_max": tvd_max, "min_visibility": min_vis, "min_throughput": min_tp})

        apd_probs = {a.detector_id: a.exact_prob for a in sim.apds}
        total_p = sum(apd_probs.get(k, 0.0) for k in target_dist)
        if total_p <= 1e-6:
            metrics["tvd"] = 1.0
            return 0.0, False

        tvd = 0.5 * sum(abs((apd_probs.get(k, 0.0) / total_p) - p_t) for k, p_t in target_dist.items())
        metrics["tvd"] = round(tvd, 5)
        metrics["target_array_throughput"] = round(total_p, 5)

        tvd_score = max(0.0, 1.0 - tvd / 0.35)
        vis_score = max(0.0, min(1.0, (sim.global_visibility - 0.65) / 0.35))
        tp_score = max(0.0, min(1.0, total_p / max(min_tp, 0.1)))

        passed = (tvd <= tvd_max) and (sim.global_visibility >= min_vis) and (total_p >= min_tp)

        if vtype == "pump_and_distribution":
            min_snr = float(gt.get("min_snr_db", 16.0))
            thresholds["min_snr_db"] = min_snr
            snr_score = max(0.0, min(1.0, sim.snr_db / max(min_snr, 1.0)))
            pump_ok = sim.pump_suppression_ok and (sim.snr_db >= min_snr)
            passed = passed and pump_ok
            score = 0.40 * tvd_score + 0.25 * vis_score + 0.20 * snr_score + 0.15 * tp_score
            return score, passed

        if vtype == "distribution_and_scan":
            metrics["scan_count"] = float(scan_count)
            thresholds["min_scans"] = 1.0
            if gt.get("require_scan", False) and scan_count < 1:
                violations.append(
                    ConstraintViolation(
                        code="MISSING_WAVEPLATE_SCAN",
                        severity="soft",
                        message="任务要求至少执行 1 次波片角度扫描 (scan_waveplate) 完成干涉表征。",
                    )
                )
                passed = False
            scan_score = 1.0 if scan_count >= 1 else 0.0
            score = 0.50 * tvd_score + 0.20 * vis_score + 0.15 * tp_score + 0.15 * scan_score
            return score, passed

        score = 0.60 * tvd_score + 0.25 * vis_score + 0.15 * tp_score
        return score, passed

    def _eval_mzi_contrast(
        self,
        gt: dict[str, Any],
        sim: SimulationResult,
        metrics: dict[str, float],
        thresholds: dict[str, float],
        violations: list[ConstraintViolation],
    ) -> tuple[float, bool]:
        b_id = gt["bright_apd"]
        d_id = gt["dark_apd"]
        min_ratio = float(gt.get("min_bright_ratio", 0.97))
        min_vis = float(gt.get("min_visibility", 0.96))
        min_tp = float(gt.get("min_throughput", 0.58))
        thresholds.update({"min_bright_ratio": min_ratio, "min_visibility": min_vis, "min_throughput": min_tp})

        pmap = {a.detector_id: a.exact_prob for a in sim.apds}
        pb = pmap.get(b_id, 0.0)
        pd = pmap.get(d_id, 0.0)
        tot = pb + pd
        ratio = (pb / tot) if tot > 1e-6 else 0.0
        metrics["bright_ratio"] = round(ratio, 5)
        metrics["mzi_throughput"] = round(tot, 5)

        r_score = max(0.0, min(1.0, (ratio - 0.5) / 0.5))
        v_score = max(0.0, min(1.0, (sim.global_visibility - 0.6) / 0.4))
        t_score = max(0.0, min(1.0, tot / max(min_tp, 0.1)))
        passed = (ratio >= min_ratio) and (sim.global_visibility >= min_vis) and (tot >= min_tp)
        return 0.55 * r_score + 0.25 * v_score + 0.20 * t_score, passed

    def _eval_mzi_target_ratio(
        self,
        gt: dict[str, Any],
        bench: BenchState,
        sim: SimulationResult,
        metrics: dict[str, float],
        thresholds: dict[str, float],
        violations: list[ConstraintViolation],
    ) -> tuple[float, bool]:
        # Anti-shortcut: ensure BS reflectivity wasn't hacked away from ~50:50 to bypass interference
        bs_comps = [c for c in bench.components if c.type == ComponentType.BS]
        for b in bs_comps:
            r = float(b.params.get("reflectivity", 0.5))
            if abs(r - 0.5) > 0.15:
                violations.append(
                    ConstraintViolation(
                        code="MZI_BS_SHORTCUT",
                        severity="hard",
                        component_id=b.id,
                        message=f"反捷径拦截：马赫-曾德尔干涉仪分束器 {b.id} 反射率 R={r:.2f} 偏离 50:50，须通过相位干涉而非单级分光比调节。",
                    )
                )

        p1_id = gt["port1_apd"]
        p2_id = gt["port2_apd"]
        target_r = float(gt["target_ratio"])
        tol = float(gt.get("tolerance", 0.025))
        min_vis = float(gt.get("min_visibility", 0.95))
        min_tp = float(gt.get("min_throughput", 0.65))
        thresholds.update({"target_ratio": target_r, "tolerance": tol, "min_visibility": min_vis, "min_throughput": min_tp})

        pmap = {a.detector_id: a.exact_prob for a in sim.apds}
        p1 = pmap.get(p1_id, 0.0)
        p2 = pmap.get(p2_id, 0.0)
        tot = p1 + p2
        ratio = (p1 / tot) if tot > 1e-6 else 0.0
        err = abs(ratio - target_r)
        metrics["port1_ratio"] = round(ratio, 5)
        metrics["ratio_error"] = round(err, 5)
        metrics["mzi_throughput"] = round(tot, 5)

        r_score = max(0.0, 1.0 - err / 0.35)
        v_score = max(0.0, min(1.0, (sim.global_visibility - 0.6) / 0.4))
        t_score = max(0.0, min(1.0, tot / max(min_tp, 0.1)))
        passed = (err <= tol) and (sim.global_visibility >= min_vis) and (tot >= min_tp)
        return 0.55 * r_score + 0.25 * v_score + 0.20 * t_score, passed

    def _eval_bell_task(
        self,
        task: TaskInstance,
        gt: dict[str, Any],
        bench: BenchState,
        sim: SimulationResult,
        metrics: dict[str, float],
        thresholds: dict[str, float],
        violations: list[ConstraintViolation],
    ) -> tuple[float, bool]:
        min_fid = float(gt.get("min_bell_fidelity", 0.94))
        min_conc = float(gt.get("min_concurrence", 0.90))
        min_chsh = float(gt.get("min_chsh", 2.65))
        target_bell = gt.get("target_bell", "psi_minus")
        thresholds.update({"min_bell_fidelity": min_fid, "min_concurrence": min_conc, "min_chsh": min_chsh})

        sig_apds = [a for a in sim.apds if a.arm == "signal" and a.exact_prob > 0.05]
        idl_apds = [a for a in sim.apds if a.arm == "idler" and a.exact_prob > 0.05]
        if len(sig_apds) < 2 or len(idl_apds) < 2:
            violations.append(
                ConstraintViolation(
                    code="INCOMPLETE_DUAL_ARM_DETECTION",
                    severity="hard",
                    message=f"双臂偏振投影探测不完整：有效 Signal APD={len(sig_apds)}/2, Idler APD={len(idl_apds)}/2。",
                )
            )

        # Find Alice & Bob analyzer HWPs to execute genuine 4-setting CHSH verification
        hwp_a_id = gt.get("hwp_a_id")
        hwp_b_id = gt.get("hwp_b_id")
        if not hwp_a_id or not hwp_b_id:
            hwps = [c for c in bench.components if c.type == ComponentType.HWP]
            a_hwps = [c for c in hwps if c.y <= 4]
            b_hwps = [c for c in hwps if c.y >= 5]
            hwp_a_id = a_hwps[0].id if a_hwps else None
            hwp_b_id = b_hwps[0].id if b_hwps else None

        chsh_4setting = 0.0
        sim_zero_hwps = sim
        if hwp_a_id and hwp_b_id and bench.get_component(hwp_a_id) and bench.get_component(hwp_b_id):
            chsh_res = evaluate_chsh_experiment(
                self.engine,
                bench,
                hwp_a_id,
                hwp_b_id,
                seed=task.seed + 313,
                deterministic_counts=True,
            )
            chsh_4setting = chsh_res.s_exact
            # Evaluate channel Bell-state fidelity with analyzer HWPs set to neutral 0°
            cloned_zero = bench.model_copy(deep=True)
            cloned_zero.get_component(hwp_a_id).params["angle_deg"] = 0.0  # type: ignore[union-attr]
            cloned_zero.get_component(hwp_b_id).params["angle_deg"] = 0.0  # type: ignore[union-attr]
            sim_zero_hwps = self.engine.simulate(cloned_zero, seed=task.seed + 317, deterministic_counts=True)
        else:
            violations.append(
                ConstraintViolation(
                    code="MISSING_ANALYZER_HWPS",
                    severity="hard",
                    message="未在 Alice 与 Bob 双臂检测到分析半波片 (HWP)，无法执行四组基矢 Bell-CHSH 实验。",
                )
            )

        bell_fid = (
            sim_zero_hwps.bell_fidelity_psi_minus
            if target_bell == "psi_minus"
            else sim_zero_hwps.bell_fidelity_phi_plus
        )
        # Anti-shortcut: CHSH must be achieved via genuine 4-setting apparatus AND genuine concurrence
        eff_chsh = min(sim_zero_hwps.chsh_exact, chsh_4setting) if chsh_4setting > 0 else 0.0

        metrics.update(
            {
                "bell_fidelity": round(bell_fid, 5),
                "concurrence": round(sim.concurrence, 5),
                "chsh_rho": round(sim.chsh_exact, 5),
                "chsh_4setting": round(chsh_4setting, 5),
                "chsh_effective": round(eff_chsh, 5),
            }
        )

        f_score = max(0.0, min(1.0, bell_fid))
        c_score = max(0.0, min(1.0, sim.concurrence))
        s_score = max(0.0, min(1.0, (eff_chsh - 1.4) / (2.828 - 1.4)))

        passed = (
            (bell_fid >= min_fid)
            and (sim.concurrence >= min_conc)
            and (eff_chsh >= min_chsh)
            and sim.pump_suppression_ok
        )
        return 0.35 * f_score + 0.25 * c_score + 0.40 * s_score, passed

    def _eval_single_qubit_state(
        self,
        gt: dict[str, Any],
        sim: SimulationResult,
        metrics: dict[str, float],
        thresholds: dict[str, float],
        violations: list[ConstraintViolation],
    ) -> tuple[float, bool]:
        min_fid = float(gt.get("min_fidelity", 0.99))
        min_tp = float(gt.get("min_throughput", 0.65))
        thresholds.update({"min_fidelity": min_fid, "min_throughput": min_tp})

        target_rho = np.array(gt["target_rho_re"], dtype=np.complex128) + 1j * np.array(gt["target_rho_im"], dtype=np.complex128)
        actual_rho = np.array(sim.single_qubit_rho_re, dtype=np.complex128) + 1j * np.array(sim.single_qubit_rho_im, dtype=np.complex128)
        fid = uhlmann_fidelity(actual_rho, target_rho) if sim.total_detected_prob > 1e-4 else 0.0
        metrics["state_fidelity"] = round(fid, 6)

        tp_score = max(0.0, min(1.0, sim.total_detected_prob / max(min_tp, 0.1)))
        passed = (fid >= min_fid) and (sim.total_detected_prob >= min_tp)
        return 0.85 * fid + 0.15 * tp_score, passed

    def _eval_topological_localization(
        self,
        gt: dict[str, Any],
        bench: BenchState,
        sim: SimulationResult,
        metrics: dict[str, float],
        thresholds: dict[str, float],
        violations: list[ConstraintViolation],
    ) -> tuple[float, bool]:
        bds = [c for c in bench.components if c.type == ComponentType.BD]
        dirs = {int(c.params.get("displacement_dir", 1)) for c in bds}
        if gt.get("require_bidirectional_bd", True) and not ({1, -1}.issubset(dirs)):
            violations.append(
                ConstraintViolation(
                    code="MISSING_BIDIRECTIONAL_BD",
                    severity="hard",
                    message="反捷径拦截：拓扑分步量子行走须同时包含 +1 与 -1 两种走离方向的 BD 位移器。",
                )
            )
        hwps = [c for c in bench.components if c.type == ComponentType.HWP]
        nontrivial = any(
            abs(math.sin(2.0 * math.radians(float(h.params.get("angle_deg", 0.0))))) >= 0.45
            and abs(math.cos(2.0 * math.radians(float(h.params.get("angle_deg", 0.0))))) >= 0.45
            for h in hwps
        )
        if gt.get("require_nontrivial_coin", True) and not nontrivial:
            violations.append(
                ConstraintViolation(
                    code="TRIVIAL_COIN_SHORTCUT",
                    severity="hard",
                    message="反捷径拦截：至少需要一块非平凡叠加硬币 HWP（不能全设 0°/45° 让光束平庸直通）。",
                )
            )

        b_id = gt["boundary_apd"]
        min_loc = float(gt.get("min_localization", 0.80))
        min_vis = float(gt.get("min_visibility", 0.95))
        min_tp = float(gt.get("min_throughput", 0.65))
        thresholds.update({"min_localization": min_loc, "min_visibility": min_vis, "min_throughput": min_tp})

        tot = sum(a.exact_prob for a in sim.apds)
        p_bound = next((a.exact_prob for a in sim.apds if a.detector_id == b_id), 0.0)
        loc = (p_bound / tot) if tot > 1e-6 else 0.0
        metrics["boundary_localization"] = round(loc, 5)

        passed = (loc >= min_loc) and (sim.global_visibility >= min_vis) and (tot >= min_tp)
        return 0.65 * loc + 0.20 * sim.global_visibility + 0.15 * min(1.0, tot / min_tp), passed

    def _eval_qst_submission(
        self,
        gt: dict[str, Any],
        submitted: dict[str, Any],
        metrics: dict[str, float],
        thresholds: dict[str, float],
        violations: list[ConstraintViolation],
    ) -> tuple[float, bool]:
        min_fid = float(gt.get("min_fidelity", 0.97))
        thresholds["min_fidelity"] = min_fid

        if "rho_re" not in submitted or "rho_im" not in submitted:
            metrics["qst_fidelity"] = 0.0
            return 0.0, False

        try:
            rho_est = np.array(submitted["rho_re"], dtype=np.complex128) + 1j * np.array(
                submitted["rho_im"], dtype=np.complex128
            )
        except Exception as exc:
            violations.append(
                ConstraintViolation(
                    code="MALFORMED_DENSITY_MATRIX",
                    severity="hard",
                    message=f"提交的密度矩阵格式错误: {exc}",
                )
            )
            return 0.0, False

        valid, msg = validate_density_matrix(rho_est, tol=2e-3)
        if not valid:
            violations.append(
                ConstraintViolation(
                    code="UNPHYSICAL_DENSITY_MATRIX",
                    severity="hard",
                    message=f"反作弊拦截：提交矩阵不满足物理密度矩阵约束 — {msg}",
                )
            )
            return 0.0, False

        rho_true = np.array(gt["true_rho_re"], dtype=np.complex128) + 1j * np.array(gt["true_rho_im"], dtype=np.complex128)
        fid = uhlmann_fidelity(rho_est, rho_true)
        metrics["qst_fidelity"] = round(fid, 6)
        return fid, (fid >= min_fid)

    def _eval_phase_submission(
        self,
        gt: dict[str, Any],
        submitted: dict[str, Any],
        metrics: dict[str, float],
        thresholds: dict[str, float],
        violations: list[ConstraintViolation],
    ) -> tuple[float, bool]:
        max_err = float(gt.get("max_error_deg", 3.5))
        thresholds["max_error_deg"] = max_err
        if "phase_deg" not in submitted:
            metrics["phase_error_deg"] = 180.0
            return 0.0, False
        est = float(submitted["phase_deg"])
        if not math.isfinite(est):
            violations.append(
                ConstraintViolation(code="INVALID_ESTIMATE", severity="hard", message="相位估计值非有限实数。")
            )
            return 0.0, False
        err = _circular_angle_error_deg(est, float(gt["true_phase_deg"]))
        metrics["phase_error_deg"] = round(err, 4)
        score = max(0.0, 1.0 - err / 45.0)
        return score, (err <= max_err)

    def _eval_bell_certification(
        self,
        gt: dict[str, Any],
        submitted: dict[str, Any],
        metrics: dict[str, float],
        thresholds: dict[str, float],
        violations: list[ConstraintViolation],
    ) -> tuple[float, bool]:
        max_err = float(gt.get("max_s_error", 0.14))
        thresholds["max_s_error"] = max_err
        if "s_estimate" not in submitted or "is_entangled" not in submitted:
            metrics["chsh_est_error"] = 2.83
            return 0.0, False
        s_est = float(submitted["s_estimate"])
        pred_ent = bool(submitted["is_entangled"])
        true_s = float(gt["true_s"])
        true_ent = bool(gt["true_is_entangled"])
        err = abs(s_est - true_s)
        cls_ok = pred_ent == true_ent
        metrics["chsh_est_error"] = round(err, 5)
        metrics["entanglement_class_correct"] = 1.0 if cls_ok else 0.0
        err_score = max(0.0, 1.0 - err / 0.8)
        score = 0.55 * err_score + (0.45 if cls_ok else 0.0)
        return score, (cls_ok and err <= max_err)

    def _eval_repair_and_qst(
        self,
        gt: dict[str, Any],
        sim: SimulationResult,
        submitted: dict[str, Any],
        metrics: dict[str, float],
        thresholds: dict[str, float],
        violations: list[ConstraintViolation],
    ) -> tuple[float, bool]:
        min_snr = float(gt.get("min_snr_db", 16.0))
        min_vis = float(gt.get("min_visibility", 0.95))
        min_tp = float(gt.get("min_throughput", 0.50))
        thresholds.update({"min_snr_db": min_snr, "min_visibility": min_vis, "min_throughput": min_tp})

        hw_ok = (
            sim.pump_suppression_ok
            and (sim.snr_db >= min_snr)
            and (sim.global_visibility >= min_vis)
            and (sim.total_detected_prob >= min_tp)
        )
        hw_score = (
            0.35 * min(1.0, max(0.0, sim.snr_db / min_snr))
            + 0.35 * min(1.0, max(0.0, (sim.global_visibility - 0.65) / 0.35))
            + 0.30 * min(1.0, max(0.0, sim.total_detected_prob / min_tp))
        )
        qst_score, qst_ok = self._eval_qst_submission(gt, submitted, metrics, thresholds, violations)
        metrics["hardware_repaired"] = 1.0 if hw_ok else 0.0
        return 0.45 * hw_score + 0.55 * qst_score, (hw_ok and qst_ok)
