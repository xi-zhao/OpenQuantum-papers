from __future__ import annotations

import json

import pytest

from liangguang.paths import published_source_dir
from liangguang.physics.multidof_calibration import (
    calibrate_dada2011_oam_cglmp,
    calibrate_eberle2013_cv_epr,
    calibrate_lu2018_qfp_freqbin,
    calibrate_neergaard2006_cat_state,
)
from liangguang.validation.level3_sim2real import run_level3_sim2real_validation


def test_published_benchmark_json_tags_measured_derived_and_model_assumptions():
    bundle = json.loads(
        (published_source_dir() / "multidof_published_benchmarks.json").read_text(encoding="utf-8")
    )
    assert "model_assumption" in bundle["provenance_note"].lower() or "假设" in bundle["provenance_note"]
    for ds in bundle["datasets"].values():
        assert "field_provenance" in ds and ds["field_provenance"]

    nn = bundle["datasets"]["neergaard2006_cat_state"]
    assert nn["field_provenance"]["squeezing_db_nominal"] == "model_assumption"
    assert nn["measurements"]["state_a"]["opo_parametric_gain"] == pytest.approx(1.8)
    assert nn["measurements"]["state_b"]["opo_parametric_gain"] == pytest.approx(2.3)

    lu = bundle["datasets"]["lu2018_qfp_freqbin"]
    assert lu["field_provenance"]["fiber_and_pc_loss_db"] == "derived"


def test_dada_train_chi2_uses_true_dof_n_minus_3():
    res = calibrate_dada2011_oam_cglmp("table5_unconcentrated_all_p")
    assert res["train"]["dof"] == 3
    assert res["train"]["calibrated_chi2_per_dof"] == pytest.approx(0.471, abs=0.01)
    assert res["holdout"]["dof"] == 7
    assert res["holdout"]["calibrated_chi2_per_dof"] == pytest.approx(2.227, abs=0.02)


def test_lu2018_scopes_to_hadamard_and_uses_calibrated_throughput():
    res = calibrate_lu2018_qfp_freqbin()
    assert res["validation_scope"] == "hadamard_only"
    assert res["tritter_validated"] is False
    expected_tp = res["observables"]["hadamard_success_calibrated"] * (10.0 ** (-12.5 / 10.0))
    assert res["observables"]["end_to_end_throughput"] == pytest.approx(expected_tp, abs=1e-6)


def test_eberle2013_reports_true_relative_gap_and_sigma_residual():
    res = calibrate_eberle2013_cv_epr()
    hold = res["holdout_observable"]
    assert res["fitted_params"]["inferred_opo_squeezing_db"] == pytest.approx(17.965, abs=0.02)
    assert hold["rel_gap_pct"] == pytest.approx(4.529, abs=0.05)
    assert hold["gap_pct"] == pytest.approx(4.529, abs=0.05)
    assert hold["residual_sigma"] == pytest.approx(7.0, abs=0.2)
    assert hold["within_paper_errorbar"] is False
    assert hold["within_engineering_tolerance"] is True


def test_neergaard2006_reports_fixed_paper_alpha_fidelity_separately():
    res = calibrate_neergaard2006_cat_state()
    st_a = res["train_state_a"]
    st_b = res["holdout_state_b"]
    assert st_a["cat_fidelity_at_paper_alpha"] == pytest.approx(0.5173, abs=0.005)
    assert st_b["cat_fidelity_at_paper_alpha"] == pytest.approx(0.4746, abs=0.005)
    assert st_b["cat_fidelity_scan_opt"] == pytest.approx(0.5503, abs=0.005)
    assert st_b["best_cat_alpha_scan"] == pytest.approx(0.807, abs=0.01)
    assert res["model_assumptions"]["state_a_squeezing_db"] == pytest.approx(2.4)
    assert res["model_assumptions"]["state_b_squeezing_db"] == pytest.approx(3.0)


def test_level3_summary_declares_mean_gap_members():
    l3 = run_level3_sim2real_validation()
    assert l3["all_passed"] is True
    assert "published_exp_mean_gap_members" in l3
    assert len(l3["published_exp_mean_gap_members"]) == 3
    eberle = next(c for c in l3["checks"] if c["id"] == "S3-9-Eberle2013-CV-EPR")
    assert eberle["calibrated_gap_pct"] == pytest.approx(4.529, abs=0.05)


def test_neergaard_single_source_assumptions_and_provenance(monkeypatch):
    import copy
    import liangguang.physics.multidof_calibration as mc

    bundle = json.loads(
        (published_source_dir() / "multidof_published_benchmarks.json").read_text(encoding="utf-8")
    )
    nn = bundle["datasets"]["neergaard2006_cat_state"]
    assert "squeezing_db_nominal" not in nn["measurements"]["state_a"]
    assert "squeezing_db_nominal" not in nn["measurements"]["state_b"]
    assert nn["field_provenance"]["state_b.eta_out"] == "derived_dark_corrected"

    base = mc.calibrate_neergaard2006_cat_state()
    assert base["gate_scope"] == "wigner_origin_1sigma_only"
    assert base["holdout_state_b"]["cat_fidelity_within_tol"] is False

    mutated = copy.deepcopy(bundle)
    mutated["datasets"]["neergaard2006_cat_state"]["model_assumptions"]["state_b_squeezing_db"] = 2.0
    monkeypatch.setattr(mc, "_load_bundle", lambda: mutated)
    res_mut = mc.calibrate_neergaard2006_cat_state()
    assert res_mut["model_assumptions"]["state_b_squeezing_db"] == 2.0
    assert abs(
        res_mut["holdout_state_b"]["wigner_origin_hbar1_cal"]
        - base["holdout_state_b"]["wigner_origin_hbar1_cal"]
    ) > 0.01


def test_validation_markdown_exposes_s3_members_eberle_sigma_and_dynamic_neergaard_note(monkeypatch):
    import copy
    import liangguang.physics.multidof_calibration as mc
    from liangguang.validation.level3_sim2real import _eval_s3_10_neergaard2006_cat
    from liangguang.validation.runner import generate_markdown_report

    bundle = json.loads(
        (published_source_dir() / "multidof_published_benchmarks.json").read_text(encoding="utf-8")
    )
    mutated = copy.deepcopy(bundle)
    mutated["datasets"]["neergaard2006_cat_state"]["measurements"]["state_b"]["cat_alpha"] = 4.0
    monkeypatch.setattr(mc, "_load_bundle", lambda: mutated)
    s10_mut = _eval_s3_10_neergaard2006_cat()
    assert "4.00" in s10_mut["note"]
    assert "1.30" not in s10_mut["note"]
    assert s10_mut["gate_scope"] == "wigner_origin_1sigma_only"
    assert s10_mut["cat_fidelity_within_tol"] is False

    monkeypatch.undo()
    l3 = run_level3_sim2real_validation()
    md = generate_markdown_report(
        {
            "generated_at": "2026-12-12T00:00:00Z",
            "elapsed_s": 0.1,
            "all_passed": True,
            "level1": {"qutip_version": "5.x", "passed_count": 0, "total_count": 0, "checks": []},
            "level2": {"passed_count": 0, "total_count": 0, "papers": []},
            "level3": l3,
        }
    )
    for member_id in l3["published_exp_mean_gap_members"]:
        assert member_id in md
    assert "+7.0σ" in md
    assert "仅判 W(0,0)" in md

    s3_9_row = next(line for line in md.splitlines() if line.startswith("| `S3-9-Eberle2013-CV-EPR` |"))
    unescaped_pipes = len(s3_9_row.replace("\\|", "").split("|")) - 2
    assert unescaped_pipes == 8


def test_neergaard_out_of_1sigma_note_and_assumption_note_stay_honest(monkeypatch):
    import copy
    import liangguang.physics.multidof_calibration as mc
    from liangguang.validation.level3_sim2real import _eval_s3_10_neergaard2006_cat

    bundle = json.loads(
        (published_source_dir() / "multidof_published_benchmarks.json").read_text(encoding="utf-8")
    )
    assert "3.0 dB" not in bundle["datasets"]["neergaard2006_cat_state"]["model_assumptions"]["note"]

    mutated = copy.deepcopy(bundle)
    mutated["datasets"]["neergaard2006_cat_state"]["model_assumptions"]["state_b_squeezing_db"] = 2.0
    monkeypatch.setattr(mc, "_load_bundle", lambda: mutated)
    s10_fail = _eval_s3_10_neergaard2006_cat()
    assert s10_fail["passed"] is False
    assert "超出 1σ" in s10_fail["note"]
    assert "落入 1σ" not in s10_fail["note"]
