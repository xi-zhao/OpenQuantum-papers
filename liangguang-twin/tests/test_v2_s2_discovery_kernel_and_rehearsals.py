"""Scientific acceptance checks for the two frozen, offline-only searches."""

import ast
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from liangguang.core.types import BenchState, ComponentType as T
from liangguang.discovery.baselines import analyzer, balanced_mzi, part
from liangguang.discovery.falsifier import AutoFalsifier
from liangguang.discovery.inventory import (
    audit_bench_against_inventory,
    default_assumed_lab_inventory,
    small_exhaustive_inventory,
)
from liangguang.discovery.kernel import (
    AtomicOpticalGenerator,
    EVIDENCE,
    enumerate_small_inventory_graphs,
    run_discovery_campaign,
)
from liangguang.discovery.novelty import (
    AXES,
    NoveltyAuditor,
    canonical_topology_hash,
    digest,
    gaussian_coefficients,
    port_coefficients,
    simplify_and_prune_bench,
)
from liangguang.discovery.tracks import (
    OUT,
    track1_drift_4port_polarimetry,
    track2a_correlated_drift_phase_sensing,
)
from liangguang.physics.engine import calibrated_apd_qe
from liangguang.physics.gaussian_3d import trace_3d_gaussian_bench


def test_atomic_module_isolation():
    path = Path(sys.modules[AtomicOpticalGenerator.__module__].__file__)
    tree = ast.parse(path.read_text())
    forbidden = ["paper_templates", "frontier_benchmark", "_walk_search", "_tree"]
    for node in ast.walk(tree):
        text = " ".join(str(v) for _, v in ast.iter_fields(node) if isinstance(v, str))
        assert all(word not in text for word in forbidden)
    # The generator itself has no path to a baseline factory or catalog.
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AtomicOpticalGenerator")
    assert "baseline" not in ast.unparse(cls)
    assert "catalog" not in ast.unparse(cls).lower()


def test_finite_stock_graph_oracle_and_optimum():
    inv = small_exhaustive_inventory()

    def scores(designs):
        best = {}
        for bench in designs:
            assert audit_bench_against_inventory(bench, inv)["passed"]
            key = canonical_topology_hash(bench)
            # Absolute H/V discrimination + cost of insertion. Nonconstant objective.
            _, p = port_coefficients(bench)
            loss = 1 - np.abs(p[:, 1]).sum()
            best[key] = min(loss, best.get(key, 1))
        return best

    search = scores(AtomicOpticalGenerator(inv).exhaustive())
    oracle = scores(enumerate_small_inventory_graphs(inv))
    assert len(search) == 8 and search.keys() == oracle.keys()
    assert search == pytest.approx(oracle, abs=1e-12)
    assert min(search, key=search.get) == min(oracle, key=oracle.get)


def with_pair():
    b = analyzer()
    for c in b.components[1:]:
        c.x += 2
    b.components.extend([part("j1", T.HWP, 1, 4, angle_deg=31.0), part("j2", T.HWP, 2, 4, angle_deg=31.0)])
    return b


def test_renaming_permutation_ablation_and_ideal_operator_classes():
    b = with_pair()
    for c in b.components:
        c.id = "renamed_" + c.id
    a, bport = [c for c in b.components if c.type == T.APD]
    a.id, bport.id = bport.id, a.id
    b.components.reverse()
    audit = NoveltyAuditor({"analyzer": analyzer()}).audit(b)
    assert audit["classification"] == "known_topology_retune"
    assert audit["comparisons"]["analyzer"]["ideal_distance"] < 1e-10
    reduced = simplify_and_prune_bench(b)
    assert not {c.id for c in reduced.components} & {"renamed_j1", "renamed_j2"}
    # Scalar pump rejection changes physical implementation and throughput, preserves the normalized POVM.
    alt = analyzer()
    for c in alt.components[1:]:
        c.x += 1
    alt.components.append(part("pump", T.DM, 1, 4))
    check = NoveltyAuditor({"analyzer": analyzer()}).audit(alt)
    assert check["classification"] == "new_realization_same_ideal_povm"
    assert check["comparisons"]["analyzer"]["ideal_distance"] < 1e-10
    assert (
        NoveltyAuditor({"mzi": balanced_mzi()}).audit(alt)["classification"]
        == "novel_operator_in_checked_catalog"
    )


def test_parallel_rails_on_one_mount_survive_three_layer_audit():
    # The two spots cross one transverse mount on parallel BD rails, then recombine.
    independent = BenchState(
        components=[
            part("s", T.PPKTP, 0, 4),
            part("split", T.BD, 1, 4),
            part("j1", T.HWP, 2, 4, angle_deg=19),
            part("j2", T.HWP, 2, 5, angle_deg=19),
            part("join1", T.BD, 3, 4, displaced_pol="H"),
            part("join2", T.BD, 3, 5, displaced_pol="H"),
            part("q", T.QWP, 4, 5, angle_deg=28),
            part("a", T.APD, 6, 4),
            part("b", T.APD, 6, 5),
            part("c", T.APD, 6, 6),
            part("pbs", T.PBS, 5, 5),
            part("d", T.APD, 5, 3),
        ]
    )
    shared = independent.model_copy(deep=True)
    for name in ("j1", "j2"):
        shared.get_component(name).params["physical_id"] = "common_plate"
    assert audit_bench_against_inventory(shared, default_assumed_lab_inventory())["passed"]
    assert np.max(abs(port_coefficients(shared)[1] - port_coefficients(independent)[1])) < 1e-12
    auditor = NoveltyAuditor({"shared": shared}, (("independent", 19),))
    result = auditor.audit(independent)
    diff = result["comparisons"]["shared"]
    assert diff["same_topology"] and diff["ideal_distance"] < 1e-10
    assert diff["response_distance"] > 1.0
    assert result["drift_classification"] == "ideal_equivalent_distinct_drift_response"
    common = NoveltyAuditor({"shared": shared}, (("common", 19),)).audit(independent)
    assert common["comparisons"]["shared"]["response_distance"] < 1e-9


@pytest.mark.parametrize("source", [analyzer, balanced_mzi, with_pair])
def test_fast_gaussian_operators_against_six_literal_traces(source):
    b = source()
    ids, g = gaussian_coefficients(b)
    for axis in AXES:
        b.get_component("src").hidden_params["hidden_bloch"] = axis.tolist()
        trace = trace_3d_gaussian_bench(b)
        actual = [trace["apd_arrival_probs"].get(k, 0) * calibrated_apd_qe(b.get_component(k)) for k in ids]
        assert g[:, 0] + g[:, 1:] @ axis == pytest.approx(actual, abs=1e-10)


@pytest.mark.parametrize(
    "kind,gate",
    [
        ("postselection", "single_pass"),
        ("ppbs", "inventory"),
        ("qe", "photon_accounting"),
        ("parameter_leak", "single_pass"),
        ("disguised_known", "novelty"),
    ],
)
def test_five_injected_winners_are_rejected_for_specific_reasons(kind, gate):
    b = analyzer()
    inv = default_assumed_lab_inventory()
    referee = AutoFalsifier(inv, NoveltyAuditor({"known": b.model_copy(deep=True)}))
    claim = {}
    if kind == "postselection":
        claim = dict(
            reported_metric="postselected_cfi", success_ports=["a"], full_event_cfi_per_incident_photon=100.0
        )
    elif kind == "ppbs":
        b.get_component("split").params.update(t_h=0.74, t_v=0.23)
    elif kind == "qe":
        claim["calibrated_throughput"] = referee.audit(b)["photon_ledger"]["calibrated_throughput"]
        for c in b.components:
            if c.type == T.APD:
                c.params["quantum_efficiency"] = 0.0065
    elif kind == "parameter_leak":
        b.graph_metadata["theta_to_knobs"] = {"h.angle_deg": "theta/2"}
        claim["theta"] = 0.7
    else:
        b = with_pair()
        for c in b.components:
            c.id = "other_" + c.id
        claim["novel_operator"] = True
    result = referee.audit(b, claim=claim)
    assert not result["falsification_passed"] and not result["checks"][gate]["passed"]
    assert any(s.startswith(gate) for s in result["rejection_reasons"])


def test_honest_stop_calls_no_generator(monkeypatch):
    def forbidden(*_):
        pytest.fail("Candidate generated after the known benchmark attained its bound")

    monkeypatch.setattr(AtomicOpticalGenerator, "propose", forbidden)

    def noiseless(b, seed, stage):
        # Noiseless prediction task on actual stock optics; compare the two solvers.
        from liangguang.discovery.referee import independent_port_matrix_audit

        agreement = independent_port_matrix_audit(b, AXES)
        return {"mse": agreement["max_probability_error"] ** 2}

    def invariant(b, control, seed, action, sealed, inventory):
        if action == "seal":
            return {"batch": "prediction", "interval": [0, 0]}
        return dict(
            batch="holdout",
            sealed_prediction=sealed,
            commitment=digest(sealed),
            observed_delta=0.0,
            within_prediction=True,
            positive_survives_controls=False,
        )

    contract = replace(
        track1_drift_4port_polarimetry(),
        optimistic_bound=0.0,
        objective=noiseless,
        strong_baseline_factory=lambda: {"reference": balanced_mzi()},
        signed_intervention=invariant,
        tune_baseline=None,
    )
    result = run_discovery_campaign(contract, default_assumed_lab_inventory(), seeds=(7,), max_evals=4)
    assert result.stop_reason == "baseline_saturates_bound"
    assert result.eval_count == 0 and not result.candidates_evaluated and result.best_candidate is None
    assert result.falsification_report["checks"]["matrix_solver"]["max_probability_error"] < 1e-6


def test_freeze_uses_same_campaign_and_reproduces_in_fresh_interpreter(tmp_path):
    subprocess.run(
        [sys.executable, "-m", "liangguang.discovery.tracks", "--output-dir", str(tmp_path)], check=True
    )
    name = "v2_discovery_rehearsal.json"
    raw = (tmp_path / name).read_bytes()
    assert hashlib.sha256(raw).digest() == hashlib.sha256((OUT / name).read_bytes()).digest()
    assert (tmp_path / name.replace(".json", ".md")).read_bytes() == (
        OUT / name.replace(".json", ".md")
    ).read_bytes()
    report = json.loads(raw)
    assert report["evidence_status"] == EVIDENCE and len(report["campaigns"]) == 4
    assert len(set(report["batch_domains"].values())) == 5
    for c in report["campaigns"]:
        assert c["evidence_status"] == EVIDENCE and c["eval_count"] == len(c["candidates_evaluated"])
        assert c["best_candidate"] and c["photon_ledger"]["incident_trials"] == 1200
        assert c["photon_ledger"]["optical_model"] == "gaussian_3d"
        assert len(c["falsification_report"]["checks"]) == 6
        test = c["falsification_report"]["checks"]["signed_intervention"]
        assert digest(test["sealed_prediction"]) == test["commitment"]
        assert test["sealed_prediction"]["batch"] != test["batch"]
        assert any(x["status"] == "pruned" and x["reason"] for x in c["candidates_evaluated"])
        if c["task_id"] == track2a_correlated_drift_phase_sensing().task_id:
            assert [x["rho"] for x in test["curve"]] == [0, 0.25, 0.5, 0.75, 0.95]
            assert all(
                x["delta"] == pytest.approx(x["control_mse"] - x["candidate_mse"]) for x in test["curve"]
            )
            assert all(x["retained_trials"] == 384 for x in test["curve"])
            assert max(test["cfi_per_incident_nominal"].values()) <= 1 + 1e-9
            assert c["best_candidate"]["holdout"]["dump_monitor_ports"]
        else:
            assert len(c["strong_baselines"]) == 4 and "gain_matched_delta" in test


def test_correlation_scan_holds_both_arm_noise_marginals_fixed():
    from liangguang.discovery.tracks import RHO, correlated_arm_pair

    for rho in RHO:
        samples = correlated_arm_pair(48, rho, np.random.default_rng(42))
        assert np.max(np.abs(samples.mean(axis=0))) < 1e-14
        assert samples.var(axis=0) == pytest.approx([0.5, 0.5], abs=1e-14)
        assert np.corrcoef(samples.T)[0, 1] == pytest.approx(rho, abs=1e-14)


def test_signed_gate_rejects_fabricated_pass_flag():
    sealed = dict(interval=[0.1, 0.3], predicted_sign=1, batch="calibration")
    planted = dict(
        sealed_prediction=sealed,
        commitment=digest(sealed),
        batch="holdout",
        observed_delta=-0.2,
        within_prediction=True,
        positive_survives_controls=True,
    )
    judge = AutoFalsifier(default_assumed_lab_inventory(), NoveltyAuditor({}))
    assert not judge.audit(analyzer(), intervention=planted)["checks"]["signed_intervention"]["passed"]
    assert not judge.audit(BenchState())["falsification_passed"]
