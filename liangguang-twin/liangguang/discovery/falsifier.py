"""Independent checks on the frozen apparatus and on the claim made for it."""

import numpy as np

from liangguang.core.types import ComponentType as T
from liangguang.discovery.inventory import audit_bench_against_inventory
from liangguang.discovery.ledger import build_photon_ledger
from liangguang.discovery.novelty import (
    AXES,
    NoveltyAuditor,
    digest,
    effect_matrices,
    gaussian_coefficients,
    simplify_and_prune_bench,
)
from liangguang.discovery.referee import independent_port_matrix_audit, evaluate_single_pass_phase_metrology
from liangguang.physics.engine import QuantumOpticsEngine
from liangguang.physics.gaussian_3d import trace_3d_gaussian_bench


class AutoFalsifier:
    def __init__(self, inventory, auditor=None, engine=None):
        self.inventory = inventory
        self.engine = engine or QuantumOpticsEngine()
        self.auditor = auditor or NoveltyAuditor(engine=self.engine)

    def audit(self, bench, *, contract=None, claim=None, intervention=None):
        try:
            return self._audit(bench, contract, claim, intervention)
        except (ValueError, KeyError, StopIteration) as exc:
            # Malformed graphs cannot promote a claim simply by preventing physical evaluation.
            reason = str(exc) or "Missing heralded input"
            gates = (
                "inventory",
                "photon_accounting",
                "matrix_solver",
                "single_pass",
                "novelty",
                "signed_intervention",
            )
            return dict(
                falsification_passed=False,
                checks={g: dict(passed=False, reason=reason) for g in gates},
                rejection_reasons=[reason],
                novelty_audit={},
                photon_ledger={},
            )

    def _audit(self, bench, contract, claim, intervention):
        claim = claim or {}
        checks = {}
        b = bench.model_copy(deep=True)
        src = next(c for c in b.components if c.type == T.PPKTP)
        src.hidden_params["hidden_bloch"] = [0, 0, 0]
        inv = audit_bench_against_inventory(b, self.inventory)
        checks["inventory"] = inv
        ids = {c.id for c in b.components if c.type == T.APD}
        trials = contract.incident_trials if contract else 1200
        exposure = contract.exposure_s if contract else 1
        if contract and len(ids) > contract.detector_budget:
            inv["passed"] = False
            inv["violations"].append("Detector budget exceeded")
        ledger = {}
        try:
            trace = trace_3d_gaussian_bench(b)
            ledger = build_photon_ledger(
                b,
                self.engine,
                incident_trials=trials,
                integration_time_s=exposure,
                optical_model="gaussian_3d",
            ).model_dump(mode="json")
            errors = []
            if ids != set(trace["apd_arrival_probs"]) or ids != ledger["ports"].keys():
                errors.append("Missing or unreachable APD")
            if abs(trace["closure_residual"]) > 1e-6 or trace["truncated_branch_power"] > 1e-8:
                errors.append("Unclosed photon accounting")
            if "calibrated_throughput" in claim and not np.isclose(
                claim["calibrated_throughput"], ledger["calibrated_throughput"], rtol=1e-7, atol=1e-12
            ):
                errors.append("Claimed throughput disagrees with absolute QE and coupling")
            if "photon_ledger" in claim:
                claimed = claim["photon_ledger"].get("ports", {})
                if set(claimed) != ids or any(
                    not np.isclose(claimed[i].get(field, np.nan), entry[field], rtol=1e-8)
                    for i, entry in ledger["ports"].items()
                    if i in claimed
                    for field in ("expected_signal_rate_hz", "calibrated_qe", "expected_counts")
                ):
                    errors.append("Per-port counts or calibrated QE disagree with the independent ledger")
            if "reported_ports" in claim and set(claim["reported_ports"]) != ids:
                errors.append("Incomplete reported ledger")
            checks["photon_accounting"] = dict(passed=not errors, reasons=errors)
        except ValueError as exc:
            checks["photon_accounting"] = dict(passed=False, reason=str(exc))
        supported = {T.PPKTP, T.BS, T.MIRROR, T.HWP, T.QWP, T.APD, T.DM, T.PBS, T.BD}
        if all(c.type in supported for c in b.components):
            checks["matrix_solver"] = independent_port_matrix_audit(b, AXES, engine=self.engine)
        else:
            checks["matrix_solver"] = dict(
                passed=True, applicability="outside independent small-matrix solver"
            )
        dynamic_keys = ("theta_to_knobs", "control_inputs", "theta_lookup", "control_table")
        fixed = not any(c.params.get("depends_on_theta") for c in b.components) and not any(
            claim.get(k) or b.graph_metadata.get(k) for k in dynamic_keys
        )
        phase = bool(
            contract
            and contract.phase_encoding
            or not fixed
            or any(k in claim for k in ("reported_metric", "theta", "full_event_cfi_per_incident_photon"))
        )
        checks["single_pass"] = dict(passed=True, applicability="polarimetry")
        if phase:
            names, coeff = gaussian_coefficients(b)
            op = effect_matrices(names, coeff)
            if "science_ports" in claim:
                op = {k: op[k] for k in claim["science_ports"] if k in op}
            try:
                result = evaluate_single_pass_phase_metrology(
                    claim.get("theta", 0.0),
                    effects=op,
                    success_ports=claim.get("success_ports"),
                    reported_metric=claim.get("reported_metric", "full_event_cfi_per_incident_photon"),
                )
                declared = claim.get(
                    "full_event_cfi_per_incident_photon", result["full_event_cfi_per_incident_photon"]
                )
                consistent = np.isclose(declared, result["full_event_cfi_per_incident_photon"], atol=1e-8)
                violations = []
                if not fixed:
                    violations.append("Instrument controls consume the unknown parameter")
                if claim.get("reported_metric") == "postselected_cfi":
                    violations.append("Conditional FI counts only successful events")
                if not consistent:
                    violations.append("Reported FI disagrees with the frozen click POVM")
                if not result["accepted"] or declared > 1 + 1e-9:
                    violations.append("Full-event or single-pass FI test failed")
                checks["single_pass"] = dict(
                    passed=not violations, reasons=violations, fixed_controls=fixed, **result
                )
            except ValueError as exc:
                checks["single_pass"] = dict(passed=False, reason=str(exc))
        novelty = self.auditor.audit(bench)
        reduced = simplify_and_prune_bench(bench)
        removed = sorted({c.id for c in bench.components} - {c.id for c in reduced.components})
        checks["novelty"] = dict(
            passed=not (
                claim.get("novel_operator")
                and (novelty["classification"] != "novel_operator_in_checked_catalog" or removed)
            ),
            removed=removed,
            ideal_ablation="common optical efficiency normalized",
        )
        if not checks["novelty"]["passed"]:
            checks["novelty"]["reason"] = (
                f"Claimed new operator reduces to {novelty['classification']}; removed {removed}"
            )
        if intervention is None:
            checks["signed_intervention"] = dict(
                passed=not (contract or claim.get("positive")),
                applicability="no campaign intervention supplied",
            )
        else:
            checks["signed_intervention"] = self.signed_intervention_gate(intervention, claim.get("positive"))
        return dict(
            falsification_passed=all(x["passed"] for x in checks.values()),
            checks=checks,
            rejection_reasons=[
                f"{k}: {v.get('reasons', v.get('violations', v.get('reason', 'failed ' + k + ' check')))}"
                for k, v in checks.items()
                if not v["passed"]
            ],
            novelty_audit=novelty,
            photon_ledger=ledger,
        )

    @staticmethod
    def signed_intervention_gate(intervention, positive=True):
        pred = intervention["sealed_prediction"]
        lo, hi = pred["interval"]
        measured = intervention.get("observed_delta")
        sign = pred.get("predicted_sign", 0)
        verified_delta = (
            measured is not None and lo <= measured <= hi and np.sign(measured) == sign
        )
        valid = (
            digest(pred) == intervention["commitment"]
            and pred["batch"] != intervention["batch"]
            and verified_delta
            and bool(intervention["within_prediction"])
            and intervention.get("sign_confirmed", True)
        )
        supported = intervention["positive_survives_controls"]
        result = dict(
            passed=bool(valid and (not positive or supported)), **intervention
        )
        if not result["passed"]:
            result["reason"] = intervention.get(
                "failure_reason",
                "Signed holdout result disagrees with the sealed forecast"
                if not valid
                else "Advantage disappears under flux, complete-port or record-retention controls",
            )
        return result

    def audit_outcomes(
        self, bench, distribution, solver_check, classification, intervention=None
    ):
        """Six gates for unconditional, discrete all-event sandbox claims."""
        mass = np.asarray(list(distribution.values()), dtype=float)
        closed = bool(
            mass.size
            and np.all(np.isfinite(mass))
            and np.all(mass >= 0)
            and mass.sum() <= 1 + 1e-7
        )
        checks = {
            "inventory": audit_bench_against_inventory(bench, self.inventory),
            "photon_accounting": dict(passed=closed, reason="全事件分布保留未收集结果"),
            "matrix_solver": solver_check,
            "single_pass": dict(
                passed=True, reason="端点按入射试次定义，无条件相位信息主张"
            ),
            "novelty": dict(
                passed=bool(classification), reason=classification or "缺少参照目录比对"
            ),
            "signed_intervention": self.signed_intervention_gate(intervention)
            if intervention
            else dict(passed=False, reason="等待封存后独立干预"),
        }
        return dict(
            checks=checks,
            falsification_passed=all(c["passed"] for c in checks.values()),
        )
