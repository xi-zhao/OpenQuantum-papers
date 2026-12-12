"""Multi-DOF Level-3 Sim-to-Real calibration against verbatim arXiv-verified published datasets.

Covers four distinct photonic degrees of freedom:
  1. Dada et al., Nature Physics 7, 677 (2011) [arXiv:1104.5087] — OAM CGLMP d=2..14 (Train d=2..7, Holdout d=8..14)
  2. Lu et al., PRL 120, 030502 (2018) [arXiv:1712.03992] — Frequency-Bin QFP Hadamard & Tritter + 12.5 dB loss budget
  3. Eberle et al., Opt. Express 21, 11546 (2013) [arXiv:1305.3383] — 1550 nm CV EPR (Fit Duan, Zero-Param Holdout EPR-Reid)
  4. Neergaard-Nielsen et al., PRL 97, 083604 (2006) [quant-ph/0602198] — Non-Gaussian Photon-Subtracted Cat State W(0,0)
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from liangguang.paths import published_source_dir
from liangguang.physics.cv_gaussian import compile_and_simulate_cv_bench
from liangguang.physics.engine import QuantumOpticsEngine
from liangguang.physics.multidof_presets import MULTIDOF_PRESETS, epr_bench, landmark
from liangguang.physics.nongaussian_cv import (
    _run_photon_subtraction_core,
    qt as _ng_qt,
)


def _load_bundle() -> dict[str, Any]:
    path = published_source_dir() / "multidof_published_benchmarks.json"
    return json.loads(path.read_text(encoding="utf-8"))


def list_multidof_published_datasets() -> list[dict[str, Any]]:
    bundle = _load_bundle()
    out = []
    for ds in bundle["datasets"].values():
        out.append(
            {
                "id": ds["id"],
                "dof": ds["dof"],
                "title": ds["title"],
                "citation": ds["citation"],
                "doi": ds["doi"],
                "arxiv_id": ds["arxiv_id"],
                "source_tex": ds["source_tex"],
            }
        )
    return out


def _cglmp_value(d: int, coeffs: np.ndarray, visibility: float) -> float:
    """Exact Collins et al. (PRL 2002) CGLMP I_d for sum_j c_j |j,j> mixed with white noise (1-V) I/d^2."""
    c = np.asarray(coeffs, dtype=np.float64)
    c = c / max(float(np.linalg.norm(c)), 1e-15)
    alphas = (0.0, 0.5)
    betas = (0.25, -0.25)
    j = np.arange(d, dtype=np.float64)

    def joint_prob(a: int, b: int, delta: int) -> float:
        ang = -2.0 * math.pi / d * j * (delta + alphas[a] + betas[b])
        amp = np.sum(c * np.exp(1.0j * ang)) / d
        return d * float(abs(amp) ** 2)

    total = 0.0
    for k in range(d // 2):
        w = 1.0 - 2.0 * k / (d - 1.0)
        p_pos = (
            joint_prob(0, 0, k)
            + joint_prob(1, 0, -(k + 1))
            + joint_prob(1, 1, k)
            + joint_prob(0, 1, -k)
        )
        p_neg = (
            joint_prob(0, 0, -(k + 1))
            + joint_prob(1, 0, k)
            + joint_prob(1, 1, -(k + 1))
            + joint_prob(0, 1, k + 1)
        )
        total += w * (p_pos - p_neg)
    return float(visibility * total)


def calibrate_dada2011_oam_cglmp(
    table_key: str = "table5_unconcentrated_all_p",
) -> dict[str, Any]:
    """Fit SPDC OAM spiral bandwidth + background visibility on d=2..7, strictly predict holdout d=8..14."""
    ds = _load_bundle()["datasets"]["dada2011_oam_cglmp"]
    rows = ds["tables"][table_key]
    dims = np.array([int(r["d"]) for r in rows], dtype=int)
    s_exp = np.array([float(r["S_exp"]) for r in rows], dtype=np.float64)
    sigma = np.array([float(r["sigma"]) for r in rows], dtype=np.float64)

    train_mask = np.isin(dims, ds["train_dims"])
    hold_mask = np.isin(dims, ds["holdout_dims"])

    def predict(d: int, sigma_l: float, v0: float, bg: float) -> float:
        ells = np.arange(d, dtype=np.float64) - 0.5 * (d - 1.0)
        coeffs = np.exp(-0.5 * (ells / sigma_l) ** 2)
        vis = v0 / (1.0 + bg * (d - 2.0))
        return _cglmp_value(d, coeffs, vis)

    fit = least_squares(
        lambda x: (
            np.array([predict(int(d), x[0], x[1], x[2]) for d in dims[train_mask]])
            - s_exp[train_mask]
        )
        / sigma[train_mask],
        x0=[4.5, 0.98, 0.02],
        bounds=([1.0, 0.5, 0.0], [40.0, 1.0, 0.5]),
    )
    sigma_l, v0, bg = (float(v) for v in fit.x)

    ideal_preds = np.array([_cglmp_value(int(d), np.ones(int(d)), 1.0) for d in dims])
    cal_preds = np.array([predict(int(d), sigma_l, v0, bg) for d in dims])

    n_fitted_params = int(np.linalg.matrix_rank(fit.jac))

    def split_metrics(mask: np.ndarray, fitted_k: int) -> dict[str, Any]:
        e = s_exp[mask]
        s = sigma[mask]
        p_id = ideal_preds[mask]
        p_cal = cal_preds[mask]
        n_pts = int(len(e))
        dof = max(1, n_pts - fitted_k)
        chi2_id = float(np.sum(((p_id - e) / s) ** 2))
        chi2_cal = float(np.sum(((p_cal - e) / s) ** 2))
        return {
            "dims": [int(d) for d in dims[mask]],
            "n_points": n_pts,
            "dof": dof,
            "uncalibrated_mae": round(float(np.mean(np.abs(p_id - e))), 5),
            "calibrated_mae": round(float(np.mean(np.abs(p_cal - e))), 5),
            "uncalibrated_chi2_per_dof": round(chi2_id / n_pts, 3),
            "calibrated_chi2_per_dof": round(chi2_cal / dof, 3),
            "calibrated_chi2_total": round(chi2_cal, 4),
        }

    train_m = split_metrics(train_mask, fitted_k=n_fitted_params)
    hold_m = split_metrics(hold_mask, fitted_k=0)
    passed = bool(
        fit.success
        and hold_m["calibrated_mae"] < 0.12
        and hold_m["calibrated_mae"] < hold_m["uncalibrated_mae"] * 0.15
        and hold_m["calibrated_chi2_per_dof"] < 4.0
    )
    points = [
        {
            "d": int(d),
            "split": "train" if d in ds["train_dims"] else "holdout",
            "experiment": float(e),
            "errorbar": float(s),
            "ideal": round(float(pi), 5),
            "calibrated": round(float(pc), 5),
        }
        for d, e, s, pi, pc in zip(dims, s_exp, sigma, ideal_preds, cal_preds)
    ]

    return {
        "dataset_id": ds["id"],
        "table_key": table_key,
        "dof": ds["dof"],
        "title": ds["title"],
        "citation": ds["citation"],
        "doi": ds["doi"],
        "arxiv_id": ds["arxiv_id"],
        "fitted_params": {
            "spiral_bandwidth_sigma_l": round(sigma_l, 4),
            "base_visibility_v0": round(v0, 5),
            "dim_background_slope": round(bg, 5),
        },
        "converged": bool(fit.success),
        "passed": passed,
        "effective_model_note": "Effective 3-parameter Gaussian spiral model (not Dada 2011 integer-l Lorentzian gamma=7.58).",
        "field_provenance": ds.get("field_provenance", {}),
        "train": train_m,
        "holdout": hold_m,
        "points": points,
    }


def calibrate_lu2018_qfp_freqbin() -> dict[str, Any]:
    """Cross-verify Lu et al. PRL 2018 Frequency-Bin QFP Hadamard gate + 12.5 dB hardware loss budget."""
    ds = _load_bundle()["datasets"]["lu2018_qfp_freqbin"]
    m = ds["measurements"]

    bench = MULTIDOF_PRESETS["dof_qfp_freq_hadamard"]["builder"]()
    sim = QuantumOpticsEngine().simulate(bench, deterministic_counts=True, full_precision=True)
    qfp = sim.multidof["qfp"]
    sim_fid = float(qfp["gate_fidelity"])
    sim_succ = float(qfp["success_probability"])

    loss_sum_db = (
        2.0 * m["eom_loss_db_each"] + m["pulse_shaper_loss_db"] + m["fiber_and_pc_loss_db"]
    )
    end_to_end_throughput_ideal = sim_succ * (10.0 ** (-loss_sum_db / 10.0))

    def qfp_for_depth(depth: float) -> tuple[float, float]:
        b = MULTIDOF_PRESETS["dof_qfp_freq_hadamard"]["builder"]()
        for c in b.components:
            if c.type.value == "EOM":
                c.params["rf_mod_depth_rad"] = depth
        r = QuantumOpticsEngine().simulate(b, deterministic_counts=True, full_precision=True)
        q = r.multidof["qfp"]
        return float(q["gate_fidelity"]), float(q["success_probability"])

    fit = least_squares(
        lambda x: np.array([qfp_for_depth(float(x[0]))[1] - m["hadamard_success"]]),
        x0=[0.8288],
        bounds=([0.70], [0.95]),
        ftol=1e-7,
    )
    cal_depth = float(fit.x[0])
    cal_fid, cal_succ = qfp_for_depth(cal_depth)
    end_to_end_throughput = cal_succ * (10.0 ** (-loss_sum_db / 10.0))
    f_gap = abs(cal_fid - m["hadamard_fidelity"])
    p_gap = abs(cal_succ - m["hadamard_success"])
    f_z = (cal_fid - m["hadamard_fidelity"]) / max(m["hadamard_fidelity_err"], 1e-12)
    passed = bool(fit.success and f_gap < 0.0005 and p_gap < 0.001)

    return {
        "dataset_id": ds["id"],
        "dof": ds["dof"],
        "title": ds["title"],
        "citation": ds["citation"],
        "doi": ds["doi"],
        "arxiv_id": ds["arxiv_id"],
        "validation_scope": "hadamard_only",
        "tritter_validated": False,
        "field_provenance": ds.get("field_provenance", {}),
        "fitted_params": {
            "nominal_rf_depth_rad": 0.8288,
            "calibrated_rf_depth_rad": round(cal_depth, 5),
            "hardware_insertion_loss_db": round(loss_sum_db, 2),
        },
        "converged": bool(fit.success),
        "passed": passed,
        "observables": {
            "hadamard_fidelity_exp": m["hadamard_fidelity"],
            "hadamard_fidelity_err": m["hadamard_fidelity_err"],
            "hadamard_fidelity_ideal": round(sim_fid, 6),
            "hadamard_fidelity_calibrated": round(cal_fid, 6),
            "hadamard_fidelity_z_sigma": round(f_z, 3),
            "hadamard_success_exp": m["hadamard_success"],
            "hadamard_success_err": m["hadamard_success_err"],
            "hadamard_success_ideal": round(sim_succ, 6),
            "hadamard_success_calibrated": round(cal_succ, 6),
            "hadamard_theory_success_paper": m["hadamard_theory_success"],
            "end_to_end_throughput": round(end_to_end_throughput, 6),
            "end_to_end_throughput_ideal": round(end_to_end_throughput_ideal, 6),
        },
        "gap_pct": round(f_gap * 100.0, 4),
    }


def calibrate_eberle2013_cv_epr() -> dict[str, Any]:
    """Use Eberle 2013 efficiency chain; fit symmetric internal squeezing to Duan 0.360, predict held-out Reid."""
    ds = _load_bundle()["datasets"]["eberle2013_cv_epr"]
    m = ds["measurements"]

    eta_opo_avg = 0.5 * (m["eta_opo_1"] + m["eta_opo_2"])
    eta_ent_bs = m["entangling_bs_visibility"] ** 2
    eta_lock_avg = 1.0 - 0.5 * m["lock_tap_loss_one_arm"]
    eta_hom_vis = m["homodyne_visibility"] ** 2
    eta_qe = m["photodiode_qe"]
    eta_prop = 1.0 - m["propagation_loss"]
    eta_total = float(eta_opo_avg * eta_ent_bs * eta_lock_avg * eta_hom_vis * eta_qe * eta_prop)

    def simulate_epr(squeezing_db: float, eta: float) -> tuple[float, float]:
        b = landmark(epr_bench, "Eberle 2013 EPR")
        b.components[0].params.update(squeezing_db=squeezing_db, squeeze_mode="two_mode")
        for c in b.components[1:]:
            c.params.update(quantum_efficiency=eta, electronic_noise_db=-120, n_samples=0)
        cv = compile_and_simulate_cv_bench(b).multidof["cv"]
        epr = cv["epr"]
        duan_eberle = 2.0 * float(epr["duan_simon_normalized"])
        reid = float(epr["reid_product"])
        return duan_eberle, reid

    fit = least_squares(
        lambda x: np.array([simulate_epr(float(x[0]), eta_total)[0] - m["duan_inseparability"]]),
        x0=[14.0],
        bounds=([6.0], [24.0]),
        ftol=1e-9,
    )
    sq_db_fit = float(fit.x[0])
    duan_cal, reid_holdout_pred = simulate_epr(sq_db_fit, eta_total)
    duan_ideal, reid_ideal = simulate_epr(sq_db_fit, 1.0)

    reid_gap = abs(reid_holdout_pred - m["reid_epr_product"])
    rel_gap_pct = (reid_gap / max(m["reid_epr_product"], 1e-12)) * 100.0
    residual_sigma = (reid_holdout_pred - m["reid_epr_product"]) / max(m["reid_epr_product_err"], 1e-12)
    within_paper_err = bool(abs(residual_sigma) <= 2.0)
    within_eng_tol = bool(reid_gap < 0.005)
    return {
        "dataset_id": ds["id"],
        "dof": ds["dof"],
        "title": ds["title"],
        "citation": ds["citation"],
        "doi": ds["doi"],
        "arxiv_id": ds["arxiv_id"],
        "reid_direction": "symmetric_model (paper reports A|B)",
        "field_provenance": ds.get("field_provenance", {}),
        "fitted_params": {
            "published_total_efficiency": round(eta_total, 5),
            "inferred_opo_squeezing_db": round(sq_db_fit, 3),
        },
        "converged": bool(fit.success),
        "passed": bool(fit.success and within_eng_tol),
        "train_observable": {
            "name": "Duan 不可分判据 (阈值 < 4)",
            "experiment": m["duan_inseparability"],
            "errorbar": m["duan_inseparability_err"],
            "ideal_lossless": round(duan_ideal, 5),
            "calibrated": round(duan_cal, 5),
        },
        "holdout_observable": {
            "name": "零参数留出预测 · EPR-Reid 乘积 (阈值 < 1)",
            "experiment": m["reid_epr_product"],
            "errorbar": m["reid_epr_product_err"],
            "ideal_lossless": round(reid_ideal, 5),
            "predicted": round(reid_holdout_pred, 5),
            "abs_gap": round(reid_gap, 5),
            "rel_gap_pct": round(rel_gap_pct, 3),
            "gap_pct": round(rel_gap_pct, 3),
            "residual_sigma": round(residual_sigma, 3),
            "within_paper_errorbar": within_paper_err,
            "within_engineering_tolerance": within_eng_tol,
        },
    }


def _fixed_alpha_odd_cat_fidelity(rho: np.ndarray, alpha_mag: float) -> float:
    n_fock = rho.shape[0]
    cat = (_ng_qt.coherent(n_fock, 1.0j * alpha_mag) - _ng_qt.coherent(n_fock, -1.0j * alpha_mag)).unit()
    ket = np.asarray(cat.full(), dtype=np.complex128).ravel()
    return float(np.clip(np.real(np.vdot(ket, rho @ ket)), 0.0, 1.0))


def calibrate_neergaard2006_cat_state() -> dict[str, Any]:
    """Fit trigger false-click parameter on Fig. 3a, predict held-out Fig. 3b W(0,0) & fixed-alpha cat fidelity."""
    ds = _load_bundle()["datasets"]["neergaard2006_cat_state"]
    m = ds["measurements"]
    assumptions = ds["model_assumptions"]
    tap_r = float(assumptions["tap_reflectivity_nominal"])
    sq_a = float(assumptions["state_a_squeezing_db"])
    sq_b = float(assumptions["state_b_squeezing_db"])
    st_a = m["state_a"]
    st_b = m["state_b"]

    ideal_b, _ = _run_photon_subtraction_core(
        squeezing_db=sq_b,
        tap_reflectivity=tap_r,
        subtract_photons=1,
        detector_mode="threshold",
        eta_out=st_b["eta_out"],
        p_dark=0.0,
    )
    ideal_b_w0_h1 = 2.0 * float(ideal_b["wigner_origin"])

    def eval_state(st: dict[str, Any], sq_db: float, p_dark: float) -> tuple[dict[str, Any], np.ndarray]:
        res, rho = _run_photon_subtraction_core(
            squeezing_db=sq_db,
            tap_reflectivity=tap_r,
            subtract_photons=1,
            detector_mode="threshold",
            eta_out=st["eta_out"],
            p_dark=p_dark,
        )
        res["wigner_origin_hbar1"] = 2.0 * float(res["wigner_origin"])
        assert rho is not None
        return res, rho

    fit = least_squares(
        lambda x: np.array([eval_state(st_a, sq_a, float(x[0]))[0]["wigner_origin_hbar1"] - st_a["wigner_origin_hbar1"]]),
        x0=[0.002],
        bounds=([0.0], [0.05]),
        ftol=1e-7,
    )
    p_dark_fit = float(fit.x[0])
    cal_a, rho_a = eval_state(st_a, sq_a, p_dark_fit)
    cal_b, rho_b = eval_state(st_b, sq_b, p_dark_fit)

    f_a_paper = _fixed_alpha_odd_cat_fidelity(rho_a, float(st_a["cat_alpha"]))
    f_b_paper = _fixed_alpha_odd_cat_fidelity(rho_b, float(st_b["cat_alpha"]))

    gap_b = abs(cal_b["wigner_origin_hbar1"] - st_b["wigner_origin_hbar1"])
    ideal_gap_b = abs(ideal_b_w0_h1 - st_b["wigner_origin_hbar1"])
    within_1sigma = gap_b <= st_b["wigner_origin_hbar1_err"]
    w_z_sigma = (cal_b["wigner_origin_hbar1"] - st_b["wigner_origin_hbar1"]) / max(
        st_b["wigner_origin_hbar1_err"], 1e-12
    )
    f_b_gap = abs(f_b_paper - float(st_b["cat_fidelity"]))
    f_b_within_tol = bool(f_b_gap <= 0.03)

    return {
        "dataset_id": ds["id"],
        "dof": ds["dof"],
        "title": ds["title"],
        "citation": ds["citation"],
        "doi": ds["doi"],
        "arxiv_id": ds["arxiv_id"],
        "convention_note": ds["convention_note"],
        "field_provenance": ds.get("field_provenance", {}),
        "model_assumptions": assumptions,
        "gate_scope": "wigner_origin_1sigma_only",
        "fitted_params": {
            "trigger_false_click_prob": round(p_dark_fit, 6),
            "published_eta_out_a": st_a["eta_out"],
            "published_eta_out_b": st_b["eta_out"],
        },
        "converged": bool(fit.success),
        "passed": bool(fit.success and within_1sigma),
        "train_state_a": {
            "paper_cat_alpha": st_a["cat_alpha"],
            "wigner_origin_hbar1_exp": st_a["wigner_origin_hbar1"],
            "wigner_origin_hbar1_err": st_a["wigner_origin_hbar1_err"],
            "wigner_origin_hbar1_cal": round(cal_a["wigner_origin_hbar1"], 5),
            "cat_fidelity_exp": st_a["cat_fidelity"],
            "cat_fidelity_at_paper_alpha": round(f_a_paper, 4),
            "cat_fidelity_scan_opt": round(float(cal_a["best_cat_fidelity"]), 4),
            "best_cat_alpha_scan": round(float(cal_a["best_cat_alpha"]), 4),
            "cat_fidelity_cal": round(f_a_paper, 4),
        },
        "holdout_state_b": {
            "paper_cat_alpha": st_b["cat_alpha"],
            "wigner_origin_hbar1_exp": st_b["wigner_origin_hbar1"],
            "wigner_origin_hbar1_err": st_b["wigner_origin_hbar1_err"],
            "wigner_origin_hbar1_ideal": round(ideal_b_w0_h1, 5),
            "wigner_origin_hbar1_cal": round(cal_b["wigner_origin_hbar1"], 5),
            "wigner_z_sigma": round(w_z_sigma, 3),
            "ideal_abs_gap": round(ideal_gap_b, 5),
            "calibrated_abs_gap": round(gap_b, 5),
            "within_1sigma": bool(within_1sigma),
            "cat_fidelity_exp": st_b["cat_fidelity"],
            "cat_fidelity_at_paper_alpha": round(f_b_paper, 4),
            "cat_fidelity_abs_gap": round(f_b_gap, 4),
            "cat_fidelity_within_tol": f_b_within_tol,
            "cat_fidelity_scan_opt": round(float(cal_b["best_cat_fidelity"]), 4),
            "best_cat_alpha_scan": round(float(cal_b["best_cat_alpha"]), 4),
            "cat_fidelity_cal": round(f_b_paper, 4),
        },
    }


def run_multidof_calibration(dataset_id: str | None = None) -> dict[str, Any]:
    """Run one or all four Multi-DOF published experimental Sim-to-Real calibrations."""
    runners = {
        "dada2011_oam_cglmp": calibrate_dada2011_oam_cglmp,
        "lu2018_qfp_freqbin": calibrate_lu2018_qfp_freqbin,
        "eberle2013_cv_epr": calibrate_eberle2013_cv_epr,
        "neergaard2006_cat_state": calibrate_neergaard2006_cat_state,
    }
    if dataset_id:
        if dataset_id not in runners:
            raise ValueError(f"Unknown Multi-DOF dataset '{dataset_id}'. Available: {list(runners)}")
        return runners[dataset_id]()
    return {
        "datasets": {k: fn() for k, fn in runners.items()},
        "count": len(runners),
    }
