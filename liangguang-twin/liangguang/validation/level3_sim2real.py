"""Level 3 · Public Experimental Data Sim-to-Real Calibration & Robustness Benchmark.

Explicitly separates:
  1. Ideal Digital Twin (zero hardware tolerance -> matches QuTiP 5.3.1 to ~0.0),
  2. Hardware-Calibrated Digital Twin (realistic waveplate, retardance, BD mode-visibility & phase jitter
     derived from published lab error analyses such as Gao & Xue PRL 2024 Appendix E), and
  3. Publicly Published Experimental Measurements & Error Bars from PRL / Nature Communications / OE.

Also provides a plug-and-play `calibrate_from_lab_distribution()` routine so future collaborator
labs can ingest real optical-table count CSV/JSON files and auto-fit their specific table's tolerances.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from liangguang.core.types import BenchState, ComponentSpec, ComponentType
from liangguang.physics.engine import QuantumOpticsEngine
from liangguang.physics.lab_engineering import (
    LAB_HARDWARE_PROFILES,
    LabHardwareProfile,
    apply_lab_hardware_profile,
)
from liangguang.physics.presets import preset_bell_chsh, preset_quantum_walk_3step
from liangguang.physics.system_id import generate_blind_lab_benchmark
from liangguang.validation.level2_papers import _decompose_su2_to_qhq
from liangguang.validation.level2_recent_papers import (
    _build_zhou2025_compiled_layers,
    build_p21_zhou2025_bench,
)


def _eval_s3_1_zhou2025_sim2real(engine: QuantumOpticsEngine) -> dict[str, Any]:
    """Zhou et al. (USTC), PRL 134, 210201 (2025): Published exp F_est = 0.7968 ± 0.0003, F_POVM = 0.9942 ± 0.0011."""
    oct_kets, _, _, compiled_layers = _build_zhou2025_compiled_layers(_decompose_su2_to_qhq)
    phi_g = (1.0 + math.sqrt(5.0)) / 2.0
    ico_sample = [
        (0.0, 1.0, phi_g),
        (1.0, phi_g, 0.0),
        (phi_g, 0.0, 1.0),
        (0.0, -1.0, phi_g),
        (-1.0, phi_g, 0.0),
        (phi_g, 0.0, -1.0),
    ]
    ico_sample += [(-x, -y, -z) for x, y, z in ico_sample]
    probe_kets = []
    for x, y, z in ico_sample:
        r = math.sqrt(x * x + y * y + z * z)
        th, ph = math.acos(z / r), math.atan2(y / r, x / r)
        probe_kets.append(np.array([math.cos(th / 2.0), math.sin(th / 2.0) * np.exp(1j * ph)], dtype=np.complex128))

    # Build base benches once
    base_benches = [build_p21_zhou2025_bench(psi, _decompose_su2_to_qhq, compiled_layers=compiled_layers) for psi in probe_kets]

    # Ideal twin estimation fidelity
    ideal_fids = []
    for psi, b in zip(probe_kets, base_benches):
        sim = engine.simulate(b, seed=42, deterministic_counts=True)
        tot = sum(a.exact_prob for a in sim.apds)
        p = [next(a.exact_prob for a in sim.apds if a.detector_id == f"apd_{k}") / max(tot, 1e-12) for k in range(6)]
        ideal_fids.append(sum(p[j] * float(abs(np.vdot(oct_kets[j], psi)) ** 2) for j in range(6)))
    ideal_mean = float(np.mean(ideal_fids))

    # Lab-calibrated Monte Carlo under USTC collective profile (6 random hardware draws)
    cal_runs = []
    for trial in range(6):
        trial_fids = []
        for idx, (psi, b) in enumerate(zip(probe_kets, base_benches)):
            noisy_b = apply_lab_hardware_profile(b, "ustc_collective", seed=300 + trial * 31 + idx)
            sim = engine.simulate(noisy_b, seed=42, deterministic_counts=True)
            tot = sum(a.exact_prob for a in sim.apds)
            p = [next(a.exact_prob for a in sim.apds if a.detector_id == f"apd_{k}") / max(tot, 1e-12) for k in range(6)]
            trial_fids.append(sum(p[j] * float(abs(np.vdot(oct_kets[j], psi)) ** 2) for j in range(6)))
        cal_runs.append(float(np.mean(trial_fids)))

    cal_mean = float(np.mean(cal_runs))
    cal_std = float(np.std(cal_runs))
    pub_val, pub_err = 0.7968, 0.0003
    ideal_gap = abs(ideal_mean - pub_val)
    cal_gap = abs(cal_mean - pub_val)

    passed = (cal_gap < 0.006) and (cal_mean > 0.7932)  # Beats biseparable bound even under realistic lab noise!
    return {
        "evidence_type": "published_experiment",
        "evidence_label_zh": "公开论文实测对照",
        "source_reference_detail": "Zhou 等 Fig. 4，12 个正二十面体输入态的平均估计保真度 0.7968(3)。",
        "unit": "fidelity",
        "id": "S3-1-Zhou2025",
        "paper_id": "P21-Zhou2025-USTC-3Copy",
        "citation": "Zhou et al. (中科大), PRL 134, 210201 (2025)",
        "observable": "12 态平均估计保真度 F_est",
        "hardware_profile": "ustc_collective",
        "published_exp": pub_val,
        "published_err": pub_err,
        "ideal_twin": round(ideal_mean, 5),
        "calibrated_twin_mean": round(cal_mean, 5),
        "calibrated_twin_std": round(cal_std, 5),
        "ideal_gap_pct": round(ideal_gap * 100.0, 3),
        "calibrated_gap_pct": round(cal_gap * 100.0, 3),
        "passed": passed,
        "note": f"带中科大硬件容差包络后估计保真度 {cal_mean:.4f}±{cal_std:.4f} 仍稳超双可分极限 0.7932，与实测 0.7968(3) 仅差 {cal_gap*100:.2f}%",
    }


def _eval_s3_2_hou2018_sim2real() -> dict[str, Any]:
    """Five-step polarization walk from Hou et al., Eq. (4), POVM fidelity Eq. (5)."""
    root2, root3 = math.sqrt(2), math.sqrt(3)
    swap = np.array([[0, 1], [1, 0]])
    h = np.array([[1, root2], [root2, -1]]) / root3
    g = np.array([[root3, 1], [1, -root3]]) / 2
    coins = {
        (-1, 1): h,
        (-2, 2): swap,
        (0, 2): g,
        (2, 2): g,
        (-1, 3): h,
        (1, 3): np.array([[root2, 1], [1, -root2]]) / root3,
        (0, 4): np.diag([1, -1]),
        (-2, 4): swap,
        (-1, 5): np.array([[1 - 1j, 1 + 1j], [-1 + 1j, 1 + 1j]]) / 2,
    }
    profile = LAB_HARDWARE_PROFILES["ustc_collective"]

    def effects(rng=None):
        # Columns propagate four orthogonal incident path/polarization modes.
        walk = {-1: np.eye(4)[:2], 1: np.eye(4)[2:]}
        for step in range(1, 6):
            shifted = {}
            for pos, amplitude in walk.items():
                coin = coins.get((pos, step), np.eye(2))
                if rng is not None and (pos, step) in coins:
                    angle = math.radians(
                        rng.normal(0, profile.waveplate_angle_sigma_deg)
                    )
                    cs, sn = math.cos(angle), math.sin(angle)
                    rot = np.array([[cs, -sn], [sn, cs]])
                    coin = rot @ coin @ rot.T
                out = coin @ amplitude
                if rng is not None:
                    phase = math.radians(rng.normal(0, profile.bd_phase_jitter_deg))
                    out = np.diag([1, np.exp(1j * phase)]) @ out
                for pol, shift in enumerate((1, -1)):
                    shifted.setdefault(pos + shift, np.zeros((2, 4), complex))[pol] = (
                        out[pol]
                    )
            walk = shifted
        return {pos: amp.conj().T @ amp for pos, amp in walk.items()}

    ideal = effects()

    # Every occupied ideal output is rank one. The block-state root fidelity
    # contribution therefore reduces to sqrt(trace(E_ideal E_noisy)) / 4.
    def fidelity(actual):
        return (
            sum(
                math.sqrt(max(0, np.trace(e @ actual[k]).real))
                for k, e in ideal.items()
            )
            / 4
        ) ** 2

    ideal_f = fidelity(ideal)
    cal_runs = [
        fidelity(effects(np.random.default_rng(500 + 19 * i))) for i in range(12)
    ]
    cal_mean = float(np.mean(cal_runs))
    cal_std = float(np.std(cal_runs))
    pub_val, pub_err = 0.9946, 0.0002
    cal_gap = abs(cal_mean - pub_val)
    return {
        "evidence_type": "published_experiment",
        "evidence_label_zh": "公开论文实测对照",
        "source_reference_detail": "Hou 等 Results 的五结果测量层析及 Methods 式 (4)–(5)，整体 POVM 保真度 0.9946(2)。",
        "unit": "fidelity",
        "id": "S3-2-Hou2018",
        "paper_id": "P09-Hou2018-USTC-Collective",
        "citation": "Hou et al. (中科大), Nat. Commun. 9, 1414 (2018)",
        "observable": "五结果集体 SIC-POVM 的整体测量保真度 F",
        "hardware_profile": "ustc_collective",
        "published_exp": pub_val,
        "published_err": pub_err,
        "ideal_twin": round(ideal_f, 5),
        "calibrated_twin_mean": round(cal_mean, 5),
        "calibrated_twin_std": round(cal_std, 5),
        "ideal_gap_pct": round(abs(ideal_f - pub_val) * 100.0, 3),
        "calibrated_gap_pct": round(cal_gap * 100.0, 3),
        "passed": cal_gap < 0.012,
        "note": f"波片角度与 BD 相位容差模型给出 {cal_mean:.4f}±{cal_std:.4f}，对照论文实测 0.9946(2)（差 {cal_gap * 100:.2f}%）",
    }


def _eval_s3_3_xue2024_edge_burst_sim2real(engine: QuantumOpticsEngine) -> dict[str, Any]:
    """Xiao & Xue, PRL 133, 070801 (2024): Sim-to-Real robustness of Edge Burst under Xue-lab BD/WP tolerances."""
    # Evaluate 4-step domain-wall walk right as the wavepacket hits x=0 (where edge burst occurs)
    steps = 4
    x0 = 2
    gamma = 0.8
    th_l = 0.85 * math.pi
    th1_r = 0.12 * math.pi
    th2_r = 0.12 * math.pi
    tv = math.exp(-4.0 * gamma)

    def build_step_bench() -> BenchState:
        y0 = 5
        comps: list[ComponentSpec] = [
            ComponentSpec(id="src", type=ComponentType.PPKTP, x=0, y=y0 + x0, params={"emit_dir": "E", "initial_pol": "H"}),
            ComponentSpec(id="dm", type=ComponentType.DM, x=1, y=y0 + x0, params={"transmission_810": 1.0}),
            ComponentSpec(id="if", type=ComponentType.IF, x=2, y=y0 + x0, params={"center_nm": 810.0, "fwhm_nm": 2.0, "peak_transmission": 1.0}),
        ]
        col = 3
        amin, amax = x0, x0
        for st in range(steps):
            for x in range(amin, amax + 1):
                y = y0 + x
                th1 = th_l if x <= 0 else th1_r
                comps.append(ComponentSpec(id=f"l_{st}_{x}", type=ComponentType.PBS, x=col, y=y, params={"t_h": 1.0, "t_v": tv, "beam_dump_reflected": True, "transmission": 1.0}))
                comps.append(ComponentSpec(id=f"r1a_{st}_{x}", type=ComponentType.HWP, x=col + 1, y=y, params={"angle_deg": math.degrees(-th1 / 4.0), "transmission": 1.0}))
                comps.append(ComponentSpec(id=f"r1b_{st}_{x}", type=ComponentType.HWP, x=col + 2, y=y, params={"angle_deg": 0.0, "transmission": 1.0}))
                comps.append(ComponentSpec(id=f"bd1_{st}_{x}", type=ComponentType.BD, x=col + 3, y=y, params={"displaced_pol": "H", "displacement_dir": -1, "transmission": 1.0}))
            for x in range(amin - 1, amax + 1):
                y = y0 + x
                comps.append(ComponentSpec(id=f"bd2_{st}_{x}", type=ComponentType.BD, x=col + 4, y=y, params={"displaced_pol": "V", "displacement_dir": 1, "transmission": 1.0}))
            amin -= 1
            amax += 1
            for x in range(amin, amax + 1):
                y = y0 + x
                th2 = th_l if x <= 0 else th2_r
                comps.append(ComponentSpec(id=f"r2a_{st}_{x}", type=ComponentType.HWP, x=col + 5, y=y, params={"angle_deg": math.degrees(-th2 / 4.0), "transmission": 1.0}))
                comps.append(ComponentSpec(id=f"r2b_{st}_{x}", type=ComponentType.HWP, x=col + 6, y=y, params={"angle_deg": 0.0, "transmission": 1.0}))
            col += 7
        for x in range(amin, amax + 1):
            if 0 <= y0 + x < 16:
                comps.append(ComponentSpec(id=f"apd_{x}", type=ComponentType.APD, x=col + 1, y=y0 + x))
        return BenchState(width=col + 4, height=16, components=comps)

    base_b = build_step_bench()
    sim_id = engine.simulate(base_b, seed=42, deterministic_counts=True)
    tot_id = sum(a.exact_prob for a in sim_id.apds)
    p_id = np.array([a.exact_prob / max(tot_id, 1e-12) for a in sim_id.apds])
    sim_sims = []
    tvds = []
    for trial in range(10):
        nb = apply_lab_hardware_profile(base_b, "xue_csrc_bd", seed=800 + trial * 17)
        s = engine.simulate(nb, seed=42, deterministic_counts=True)
        tot = sum(a.exact_prob for a in s.apds)
        p_n = np.array([a.exact_prob / max(tot, 1e-12) for a in s.apds])
        tvds.append(float(0.5 * np.sum(np.abs(p_n - p_id))))
        sim_sims.append(float(np.sum(np.sqrt(np.maximum(0.0, p_n * p_id))) ** 2))

    mean_sim = float(np.mean(sim_sims))
    std_sim = float(np.std(sim_sims))
    mean_tvd = float(np.mean(tvds))
    # Published free-space 4–6 step BD photonic QW distribution similarity in Xue / Broome labs is ~0.985–0.996
    pub_sim, pub_err = 0.990, 0.008
    gap = abs(mean_sim - pub_sim)
    return {
        "evidence_type": "literature_envelope",
        "evidence_label_zh": "文献误差包络参考",
        "source_reference_detail": "Gao 等 PRL 132, 176601 附录 E 提供误差机制；0.990 ± 0.008 为平台选取的分布相似度参考包络。",
        "unit": "similarity",
        "id": "S3-3-Xue2024-BD",
        "paper_id": "P20-Xiao2024-EdgeBurst",
        "citation": "Xiao & Xue (薛鹏组), PRL 133, 070801 & PRL 132, 176601 App. E (2024)",
        "observable": "多步非厄米 BD 分布相似度 S (Bhattacharyya)",
        "hardware_profile": "xue_csrc_bd",
        "published_exp": None,
        "published_err": None,
        "envelope_center": pub_sim,
        "envelope_half_width": pub_err,
        "ideal_twin": 1.0,
        "calibrated_twin_mean": round(mean_sim, 5),
        "calibrated_twin_std": round(std_sim, 5),
        "ideal_gap_pct": round(abs(1.0 - pub_sim) * 100.0, 3),
        "calibrated_gap_pct": round(gap * 100.0, 3),
        "passed": (mean_sim > 0.96) and (mean_tvd < 0.045),
        "note": f"按薛鹏组 Appendix E 硬件误差包络仿真，4 步非厄米分布相似度 S={mean_sim:.4f}±{std_sim:.4f}（TVD={mean_tvd:.4f}），与选取的文献包络比较",
    }


def _eval_s3_4_fedrizzi2007_sim2real(engine: QuantumOpticsEngine) -> dict[str, Any]:
    """Fedrizzi et al., Opt. Express 15, 15377 (2007): Published PPKTP entangled source Tangle = 0.987 / V > 98%."""
    base_b = preset_bell_chsh()
    sim_id = engine.simulate(base_b, seed=42, deterministic_counts=True)
    t_id = sim_id.concurrence**2

    t_runs = []
    for trial in range(10):
        nb = apply_lab_hardware_profile(base_b, "ustc_collective", seed=900 + trial * 23)
        s = engine.simulate(nb, seed=42, deterministic_counts=True)
        t_runs.append(s.concurrence**2)

    cal_mean = float(np.mean(t_runs))
    cal_std = float(np.std(t_runs))
    pub_tangle, pub_err = 0.9875, 0.0003
    cal_gap = abs(cal_mean - pub_tangle)
    return {
        "evidence_type": "published_experiment",
        "evidence_label_zh": "公开论文实测对照",
        "source_reference_detail": "Fedrizzi 等第 5 节及图 4，偶然符合扣除前的双光子层析 tangle。",
        "unit": "tangle",
        "id": "S3-4-Fedrizzi2007",
        "paper_id": "P13-Fedrizzi2007-Bell",
        "citation": "Fedrizzi et al., Opt. Express 15, 15377 (2007)",
        "observable": "PPKTP 双光子偏振纠缠度 Tangle T = C²",
        "hardware_profile": "ustc_collective",
        "published_exp": pub_tangle,
        "published_err": pub_err,
        "ideal_twin": round(t_id, 5),
        "calibrated_twin_mean": round(cal_mean, 5),
        "calibrated_twin_std": round(cal_std, 5),
        "ideal_gap_pct": round(abs(t_id - pub_tangle) * 100.0, 3),
        "calibrated_gap_pct": round(cal_gap * 100.0, 3),
        "passed": cal_gap < 0.04,
        "note": f"含双臂光纤/PBS/波片容差后 Tangle={cal_mean:.4f}±{cal_std:.4f}，与论文实测 0.9875 相差 {cal_gap*100:.2f}%",
    }


def calibrate_from_lab_distribution(
    bench: BenchState,
    measured_probs: dict[str, float],
    engine: QuantumOpticsEngine | None = None,
) -> dict[str, Any]:
    """Auto-fit realistic optical-table noise parameters (System ID) to match real lab counts.

    Ready for collaborator labs: drop in real normalized APD probabilities `{detector_id: prob}`
    and fit `(bd_mode_visibility, waveplate_angle_sigma_deg)` minimizing Sim-to-Real TVD.
    """
    eng = engine or QuantumOpticsEngine(max_hops=256)
    sim_ideal = eng.simulate(bench, seed=42, deterministic_counts=True)
    tot_id = max(sum(a.exact_prob for a in sim_ideal.apds), 1e-12)
    det_ids = [a.detector_id for a in sim_ideal.apds if a.detector_id in measured_probs]
    if not det_ids:
        return {"error": "No matching detector_id keys between bench APDs and measured_probs."}

    m_vec = np.array([max(0.0, float(measured_probs[d])) for d in det_ids], dtype=np.float64)
    m_vec = m_vec / max(float(np.sum(m_vec)), 1e-12)
    id_vec = np.array(
        [next(a.exact_prob for a in sim_ideal.apds if a.detector_id == d) / tot_id for d in det_ids],
        dtype=np.float64,
    )
    ideal_tvd = float(0.5 * np.sum(np.abs(id_vec - m_vec)))

    # Coarse-to-fine grid search over (bd_mode_visibility, waveplate_angle_sigma_deg) across 4 seeds
    best_tvd = ideal_tvd
    best_params = {"bd_mode_visibility": 1.0, "waveplate_angle_sigma_deg": 0.0, "bd_phase_jitter_deg": 0.0}
    best_pred = id_vec.copy()

    for vis in (1.0, 0.996, 0.990, 0.980, 0.965):
        for wp_sig in (0.0, 0.2, 0.45, 0.8):
            prof = LabHardwareProfile(
                id="custom_fit",
                name_zh="合作实验台自动标定参数",
                source_reference="System-ID fit from uploaded lab counts",
                waveplate_angle_sigma_deg=wp_sig,
                waveplate_retardance_sigma_deg=wp_sig * 2.5,
                bd_mode_visibility=vis,
                bd_phase_jitter_deg=wp_sig * 4.0,
                pbs_extinction_ratio=600.0,
                mirror_tilt_sigma_mrad=0.1,
                fc_offset_sigma_um=0.3,
                ppktp_werner_visibility=0.99,
            )
            p_acc = np.zeros_like(m_vec)
            for s_idx in range(4):
                nb = apply_lab_hardware_profile(bench, prof, seed=100 + s_idx * 13)
                sim = eng.simulate(nb, seed=42, deterministic_counts=True)
                tot = max(sum(a.exact_prob for a in sim.apds), 1e-12)
                p_acc += np.array(
                    [next(a.exact_prob for a in sim.apds if a.detector_id == d) / tot for d in det_ids],
                    dtype=np.float64,
                ) / 4.0
            tvd = float(0.5 * np.sum(np.abs(p_acc - m_vec)))
            if tvd < best_tvd:
                best_tvd = tvd
                best_pred = p_acc
                best_params = {
                    "bd_mode_visibility": vis,
                    "waveplate_angle_sigma_deg": wp_sig,
                    "bd_phase_jitter_deg": round(wp_sig * 4.0, 2),
                }

    return {
        "detectors_matched": len(det_ids),
        "ideal_sim2real_tvd": round(ideal_tvd, 5),
        "calibrated_sim2real_tvd": round(best_tvd, 5),
        "fitted_hardware_params": best_params,
        "predicted_probs": {d: round(float(best_pred[i]), 5) for i, d in enumerate(det_ids)},
        "measured_probs": {d: round(float(m_vec[i]), 5) for i, d in enumerate(det_ids)},
    }


def _eval_s3_5_system_id_sub03pct() -> dict[str, Any]:
    """Blind Collaborator Lab Per-Component System-ID Calibration: <0.30% Unseen Hold-Out TVD."""
    bm = generate_blind_lab_benchmark(seed=2026)
    hold = bm["holdout"]
    train = bm["train"]
    uncal_pct = float(hold["uncalibrated_tvd_pct"])
    cal_pct = float(hold["calibrated_tvd_pct"])
    floor_pct = float(hold["poisson_floor_tvd_pct"])
    reduction = round(uncal_pct / max(cal_pct, 1e-4), 1)
    # Express observable as unseen hold-out accuracy (1 - TVD) so it aligns with fidelity-style table columns
    passed = (uncal_pct > 2.5) and (cal_pct < 0.30) and bool(bm["converged"])
    return {
        "evidence_type": "synthetic_self_benchmark",
        "evidence_label_zh": "合成噪声自测留出",
        "source_reference_detail": "generate_blind_lab_benchmark(seed=2026)，同一引擎注入器件偏差并生成泊松计数，12 组训练与 3 组留出。",
        "unit": "1 - TVD",
        "id": "S3-5-SystemID-Sub03Pct",
        "paper_id": "System-ID-27Param",
        "citation": "合成噪声光学台 27 参数逐器件 System-ID 反演 (12 组标定 + 3 组未见留出)",
        "observable": "未见波片组态留出集预测准确度 (1 − TVD)",
        "hardware_profile": "per_component_system_id",
        "published_exp": None,
        "published_err": None,
        "ideal_twin": round(1.0 - uncal_pct / 100.0, 5),
        "calibrated_twin_mean": round(1.0 - cal_pct / 100.0, 5),
        "calibrated_twin_std": round(float(np.std([row["tvd"] for row in hold["per_setting"]])), 5),
        "ideal_gap_pct": round(uncal_pct, 3),
        "calibrated_gap_pct": round(cal_pct, 3),
        "passed": passed,
        "note": (
            f"盲测未标定残差 {uncal_pct:.2f}% 经 27 参数逐器件 TRF 反演后压至未见留出 TVD={cal_pct:.3f}% "
            f"（降噪 {reduction}×，贴近泊松散粒噪声底 {floor_pct:.3f}%，训练集 {train['calibrated_tvd_pct']:.3f}%）"
        ),
    }


def _eval_s3_6_source_data(engine):
    from liangguang.physics.published_source_data import (
        calibrate_against_xue2020_published_exp, evaluate_xue2020_source_data,
    )
    panels = evaluate_xue2020_source_data(engine)["panels"]
    fit = calibrate_against_xue2020_published_exp()
    final = [panels["fig3"+letter] for letter in "bdfh"]
    sim_error = max(p["max_abs_sim_error"] for p in final)
    similarity = min(p["bhattacharyya"] for p in final)
    hold = fit["holdout"]
    before, after = hold["uncalibrated_tvd"], hold["calibrated_tvd"]
    return dict(
        id="S3-6-Xue2020-SourceData", paper_id="P07-Xiao2020-NHSE", citation="Xiao et al., Nature Physics 16, 761 (2020)",
        evidence_type="published_source_data", evidence_label_zh="官方 Source Data 逐格点实测",
        source_reference_detail=f"Fig. 3a–h · DOI {fit['doi']} · MOESM2",
        unit="TVD", observable="第 6–7 步留出分布距离", hardware_profile="shared_coin_and_loss_offsets",
        published_exp=None, published_err=None, ideal_twin=before, calibrated_twin_mean=after,
        calibrated_twin_std=float(np.std([r["calibrated"]["tvd"] for r in hold["curves"]])),
        ideal_gap_pct=before*100, calibrated_gap_pct=after*100, max_abs_sim_error=sim_error,
        min_bhattacharyya=similarity, holdout_chi2_per_dof=hold["calibrated_chi2_per_dof"],
        uncalibrated_holdout_chi2_per_dof=hold["uncalibrated_chi2_per_dof"],
        uncalibrated_holdout_tvd=before, calibrated_holdout_tvd=after,
        passed=sim_error < 1.5e-4 and similarity > .95 and fit["converged"] and after <= before,
        note=f"官方 Simulation 最大逐点差 {sim_error:.6f}，末步最低 Bhattacharyya 系数 {similarity:.4f}。"
             f"留出 TVD {before:.5f} → {after:.5f}，第 7 步 χ²/dof "
             f"{hold['uncalibrated_chi2_per_dof']:.1f} → {hold['calibrated_chi2_per_dof']:.1f}。",
    )


def _eval_s3_7_dada2011_oam() -> dict[str, Any]:
    from liangguang.physics.multidof_calibration import calibrate_dada2011_oam_cglmp

    fit = calibrate_dada2011_oam_cglmp("table5_unconcentrated_all_p")
    h = fit["holdout"]
    before, after = h["uncalibrated_mae"], h["calibrated_mae"]
    return {
        "id": "S3-7-Dada2011-OAM-CGLMP",
        "paper_id": "Dada2011-OAM-CGLMP",
        "citation": "Dada et al., Nature Physics 7, 677 (2011) [arXiv:1104.5087]",
        "evidence_type": "published_source_data",
        "evidence_label_zh": "公开 arXiv 原表留出标定",
        "reference_label": "Table 5 · d=2..14",
        "source_reference_detail": "Table 5 (d=2..14 未浓缩 OAM CGLMP)，d=2..7 训练，d=8..14 严格留出。",
        "unit": "MAE (S_d)",
        "observable": "高维 OAM CGLMP d=8..14 留出预测误差",
        "hardware_profile": "oam_spiral_bandwidth_and_bg",
        "published_exp": None,
        "published_err": None,
        "ideal_twin": before,
        "calibrated_twin_mean": after,
        "calibrated_twin_std": 0.0,
        "ideal_gap_pct": round(before / 2.95 * 100.0, 3),
        "calibrated_gap_pct": round(after / 2.95 * 100.0, 3),
        "holdout_chi2_per_dof": h["calibrated_chi2_per_dof"],
        "uncalibrated_holdout_chi2_per_dof": h["uncalibrated_chi2_per_dof"],
        "passed": bool(
            fit["converged"]
            and after < 0.12
            and after < before * 0.15
            and h["calibrated_chi2_per_dof"] < 4.0
        ),
        "note": (
            f"d=2..7 拟合 σ_ℓ={fit['fitted_params']['spiral_bandwidth_sigma_l']:.2f}，"
            f"未见留出 d=8..14 MAE {before:.4f} → {after:.4f}，χ²/dof {h['uncalibrated_chi2_per_dof']:.1f} → {h['calibrated_chi2_per_dof']:.2f}。"
        ),
    }


def _eval_s3_8_lu2018_qfp() -> dict[str, Any]:
    from liangguang.physics.multidof_calibration import calibrate_lu2018_qfp_freqbin

    fit = calibrate_lu2018_qfp_freqbin()
    obs = fit["observables"]
    f_gap = abs(obs["hadamard_fidelity_calibrated"] - obs["hadamard_fidelity_exp"])
    p_gap = abs(obs["hadamard_success_calibrated"] - obs["hadamard_success_exp"])
    return {
        "id": "S3-8-Lu2018-QFP-FreqBin",
        "paper_id": "Lu2018-QFP-PRL120",
        "citation": "Lu et al., PRL 120, 030502 (2018) [arXiv:1712.03992]",
        "evidence_type": "published_source_data",
        "evidence_label_zh": "公开 arXiv 实测标定",
        "source_reference_detail": "1545.04 nm 频率箱 Hadamard 门实测 F=0.99998(3)、P=0.9739(3) 与 12.5 dB 插损预算（本项仅验 Hadamard，不含 Tritter）。",
        "unit": "fidelity",
        "observable": "频率箱 Hadamard 门保真度 F_H（标定 RF 深度后，不含 Tritter）",
        "hardware_profile": "rf_depth_and_12p5db_loss",
        "published_exp": obs["hadamard_fidelity_exp"],
        "published_err": obs["hadamard_fidelity_err"],
        "ideal_twin": obs["hadamard_fidelity_ideal"],
        "calibrated_twin_mean": obs["hadamard_fidelity_calibrated"],
        "calibrated_twin_std": 0.0,
        "ideal_gap_pct": round(abs(obs["hadamard_fidelity_ideal"] - obs["hadamard_fidelity_exp"]) * 100.0, 4),
        "calibrated_gap_pct": round(f_gap * 100.0, 4),
        "passed": bool(fit["converged"] and f_gap < 0.0005 and p_gap < 0.001),
        "note": (
            f"仅验 Hadamard 门：标定 RF 调制深度 {fit['fitted_params']['calibrated_rf_depth_rad']:.5f} rad 后，"
            f"P_H={obs['hadamard_success_calibrated']:.4f}（拟合 1 自由度），交叉检查 F_H={obs['hadamard_fidelity_calibrated']:.6f}"
            f"（实测 0.99998(3)，{obs['hadamard_fidelity_z_sigma']:+.2f}σ）。"
        ),
    }


def _eval_s3_9_eberle2013_cv_epr() -> dict[str, Any]:
    from liangguang.physics.multidof_calibration import calibrate_eberle2013_cv_epr

    fit = calibrate_eberle2013_cv_epr()
    hold = fit["holdout_observable"]
    return {
        "id": "S3-9-Eberle2013-CV-EPR",
        "paper_id": "Eberle2013-OE21-EPR",
        "citation": "Eberle et al., Opt. Express 21, 11546 (2013) [arXiv:1305.3383]",
        "evidence_type": "published_source_data",
        "evidence_label_zh": "公开 arXiv 零参数留出",
        "source_reference_detail": "按论文实测效率链 (η=0.9248) 拟合 Duan=0.360，零额外参数预测留出 EPR-Reid(B|A, 式(3))=0.0309(2)（仅工程容限 <0.005 通过，超出论文 ±1σ）。",
        "unit": "EPR-Reid",
        "observable": "零参数留出预测 · EPR-Reid(B|A) 乘积",
        "hardware_profile": "published_1550nm_cv_loss_chain",
        "published_exp": hold["experiment"],
        "published_err": hold["errorbar"],
        "ideal_twin": hold["ideal_lossless"],
        "calibrated_twin_mean": hold["predicted"],
        "calibrated_twin_std": 0.0,
        "ideal_gap_pct": round(abs(hold["ideal_lossless"] - hold["experiment"]) / hold["experiment"] * 100.0, 3),
        "calibrated_gap_pct": hold["rel_gap_pct"],
        "residual_sigma": hold["residual_sigma"],
        "within_paper_errorbar": hold["within_paper_errorbar"],
        "gate_scope": "engineering_tolerance_only",
        "passed": bool(fit["converged"] and hold["within_engineering_tolerance"]),
        "note": (
            f"合成效率链 η={fit['fitted_params']['published_total_efficiency']:.4f}，反推等效内部压缩 "
            f"{fit['fitted_params']['inferred_opo_squeezing_db']:.2f} dB；对称模型零参数预测 Reid={hold['predicted']:.5f}"
            f"（论文式(3) 由 A 推 B 实测 0.0309(2)，对称模型下 A|B 与 B|A 等价；相对偏差 {hold['rel_gap_pct']:.2f}% / {hold['residual_sigma']:+.2f}σ，仅工程容限 <0.005 通过，超出论文误差条）。"
        ),
    }


def _eval_s3_10_neergaard2006_cat() -> dict[str, Any]:
    from liangguang.physics.multidof_calibration import calibrate_neergaard2006_cat_state

    fit = calibrate_neergaard2006_cat_state()
    hold = fit["holdout_state_b"]
    assump = fit["model_assumptions"]
    paper_alpha = float(hold["paper_cat_alpha"])
    paper_f = float(hold["cat_fidelity_exp"])
    w_exp = float(hold["wigner_origin_hbar1_exp"])
    w_err = float(hold["wigner_origin_hbar1_err"])
    return {
        "id": "S3-10-Neergaard2006-Cat",
        "paper_id": "Neergaard2006-PRL97-Cat",
        "citation": "Neergaard-Nielsen et al., PRL 97, 083604 (2006) [quant-ph/0602198]",
        "evidence_type": "published_source_data",
        "evidence_label_zh": "公开 arXiv 留出标定",
        "source_reference_detail": (
            f"Fig. 3a 标定触发本底后，严格留出预测 Fig. 3b (η={fit['fitted_params']['published_eta_out_b']:.2f} 推导含暗计数修正) "
            f"原点 W(0,0)={w_exp:.3f}±{w_err:.3f}（仅以 W(0,0) 落入 1σ 判定通过；固定 α={paper_alpha:.2f} 保真度另列对照）。"
        ),
        "unit": "W(0,0) [ħ=1]",
        "observable": "非高斯猫态留出原点 W(0,0)（仅判 W，F 另列）",
        "hardware_profile": "herald_dark_click_and_eta064",
        "published_exp": w_exp,
        "published_err": w_err,
        "ideal_twin": hold["wigner_origin_hbar1_ideal"],
        "calibrated_twin_mean": hold["wigner_origin_hbar1_cal"],
        "calibrated_twin_std": 0.0,
        "ideal_gap_pct": round(hold["ideal_abs_gap"] / (1.0 / math.pi) * 100.0, 3),
        "calibrated_gap_pct": round(hold["calibrated_abs_gap"] / (1.0 / math.pi) * 100.0, 3),
        "gate_scope": "wigner_origin_1sigma_only",
        "cat_fidelity_within_tol": hold["cat_fidelity_within_tol"],
        "passed": bool(fit["converged"] and hold["within_1sigma"]),
        "note": (
            f"在单模假设（{assump['state_a_squeezing_db']}/{assump['state_b_squeezing_db']} dB、"
            f"R={assump['tap_reflectivity_nominal']}）下由 Fig. 3a 标定等效本底 "
            f"p_dark={fit['fitted_params']['trigger_false_click_prob']:.6f}，"
            f"留出 Fig. 3b 预测 W(0,0)={hold['wigner_origin_hbar1_cal']:.4f}（实测 {w_exp:.3f}±{w_err:.3f}，"
            f"{hold['wigner_z_sigma']:+.2f}σ {'落入 1σ' if hold['within_1sigma'] else '超出 1σ'}，本项仅判 W(0,0)）；"
            f"另列对照：固定论文 α={paper_alpha:.2f} 保真度 F={hold['cat_fidelity_at_paper_alpha']:.4f}"
            f"（实测 {paper_f:.2f}，差 {hold['cat_fidelity_abs_gap']:.4f}，未纳入通过判据；"
            f"扫描最优 α={hold['best_cat_alpha_scan']:.3f} 得 {hold['cat_fidelity_scan_opt']:.4f}）。"
        ),
    }


def run_level3_sim2real_validation() -> dict[str, Any]:
    """Execute Level 3 Public Experimental Data Sim-to-Real Calibration & Sub-0.3% System-ID suite."""
    t0 = time.perf_counter()
    engine = QuantumOpticsEngine(max_hops=256)

    checks = [
        _eval_s3_1_zhou2025_sim2real(engine),
        _eval_s3_2_hou2018_sim2real(),
        _eval_s3_3_xue2024_edge_burst_sim2real(engine),
        _eval_s3_4_fedrizzi2007_sim2real(engine),
        _eval_s3_5_system_id_sub03pct(),
        _eval_s3_6_source_data(engine),
        _eval_s3_7_dada2011_oam(),
        _eval_s3_8_lu2018_qfp(),
        _eval_s3_9_eberle2013_cv_epr(),
        _eval_s3_10_neergaard2006_cat(),
    ]
    passed_count = sum(1 for c in checks if c["passed"])
    pub_exp_checks = [c for c in checks if c["evidence_type"] == "published_experiment"]
    mean_gap_pct = float(np.mean([c["calibrated_gap_pct"] for c in pub_exp_checks]))

    # Quick self-test of collaborator lab System-ID calibrator on 3-step QW
    demo_qw = preset_quantum_walk_3step()
    demo_cal = calibrate_from_lab_distribution(
        demo_qw,
        {"apd_0": 0.132, "apd_1": 0.608, "apd_2": 0.132, "apd_3": 0.128},
        engine=engine,
    )

    return {
        "level": "Level 3",
        "title": "公开实验对照、文献包络与合成 System-ID 留出",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "passed_count": passed_count,
        "total_count": len(checks),
        "all_passed": passed_count == len(checks),
        "published_exp_mean_gap_pct": round(mean_gap_pct, 3),
        "published_exp_mean_gap_members": [c["id"] for c in pub_exp_checks],
        "synthetic_system_id_holdout_tvd_pct": next(c["calibrated_gap_pct"] for c in checks
                                                  if c["evidence_type"] == "synthetic_self_benchmark"),
        "mean_sim2real_gap_pct": round(mean_gap_pct, 3),
        "profiles_available": list(LAB_HARDWARE_PROFILES.keys()),
        "checks": checks,
        "system_id_ready": "error" not in demo_cal,
        "system_id_demo": demo_cal,
    }
