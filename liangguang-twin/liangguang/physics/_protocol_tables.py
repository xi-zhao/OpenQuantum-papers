"""Model readouts with explicit denominators for the eight landmark protocols."""

from collections import defaultdict
from math import fsum


def _windows(setting):
    joint = defaultdict(float)
    for pair in setting["multidof"]["time_tagger"]:
        for entry in pair["joint_bins"]:
            joint[entry["signal_bin"], entry["idler_bin"], pair["apd_a"], pair["apd_b"]] += entry[
                "probability"
            ]
    return joint


def _correlation(joint, select):
    accepted = [(a[-1] == b[-1], p) for (ta, tb, a, b), p in joint.items() if select(ta, tb)]
    mass = fsum(p for _, p in accepted)
    if mass <= 0:
        raise ValueError("No accepted events in Franson window.")
    return mass, fsum(p if same else -p for same, p in accepted) / mass


def _franson(settings, obs, table):
    by_id = {s["id"]: s for s in settings}
    joint = _windows(by_id["reference"])
    bins = sorted({(a, b) for a, b, _, _ in joint})
    pairs = sorted({(a, b) for _, _, a, b in joint})
    table(
        "参考设置 · 联合时间窗（每对发射光子）",
        ["t_A", "t_B", "Δt", *(a + " × " + b for a, b in pairs), "双端中央门"],
        [
            [a, b, a - b, *(joint[a, b, x, y] for x, y in pairs), "收入" if a == b == 1 else "排除"]
            for a, b in bins
        ],
    )

    def equal(a, b):
        return a == b

    def central(a, b):
        return a == b == 1

    zero_mass, zero_v = _correlation(joint, equal)
    gate_mass, gate_v = _correlation(joint, central)
    # joint_bins include detector jitter at a physical gate. Use the
    # hard-gated optical probabilities for the ideal CHSH calculation.
    correlations, jittered = [], []
    for sid in ("chsh_0_-45", "chsh_0_45", "chsh_90_-45", "chsh_90_45"):
        setting = by_id[sid]
        ideal = {(1, 1, p["apd_a"], p["apd_b"]): p["exact_prob"] for p in setting["coincidences"]}
        correlations.append(_correlation(ideal, central)[1])
        jittered.append(_correlation(_windows(setting), central)[1])
    chsh = abs(sum(correlations[:3]) - correlations[3])
    gate_chsh = abs(sum(jittered[:3]) - jittered[3])
    obs.update(
        delta_t_zero_mass=zero_mass,
        delta_t_zero_visibility=zero_v,
        central_slot_mass=gate_mass,
        central_slot_visibility=gate_v,
        gated_chsh=chsh,
        jittered_gate_chsh=gate_chsh,
    )
    table(
        "理想相位零点相关（正弦条纹模型 V）与双端后选择 CHSH",
        ["窗口", "概率质量", "V", "S（四组相位）"],
        [["Δt = 0", zero_mass, zero_v, "未计算"], ["t_A = t_B = 1", gate_mass, gate_v, chsh]],
    )
    table(
        "双端中央门 · 理想相关",
        ["相位设置", "理想 E", "含抖动门 E"],
        [
            [s, v, j]
            for s, v, j in zip(("0° / −45°", "0° / 45°", "90° / −45°", "90° / 45°"), correlations, jittered)
        ],
    )


def add_protocol_tables(sheet, landmark):
    if not landmark:
        return
    settings = sheet["settings"]
    first = settings[0]
    obs = sheet.setdefault("observables", {})

    def table(title, columns, rows):
        sheet.setdefault("protocol_tables", []).append(dict(title=title, columns=columns, rows=rows))

    if landmark == "franson":
        _franson(settings, obs, table)
    elif landmark == "cglmp":
        values = {s["id"]: s["coincidences"][0]["exact_prob"] for s in settings}
        rows = []
        outcomes = [f"k{k}_m{m}" for k in range(3) for m in range(3)]
        for basis in ("a0_b0", "a0_b1", "a1_b0", "a1_b1"):
            terms = [values[f"{basis}_{km}"] for km in outcomes]
            total = fsum(terms)
            obs[basis + "_denominator"] = total
            rows.append([basis, *terms, total])
        table("CGLMP · 每个基对的九项联合概率", ["基对", *outcomes, "归一分母 Σ"], rows)
    elif landmark == "qfp_bench":
        rest = next(a for a in first["singles"] if a["detector_id"] == "0rest")
        success = first["multidof"]["qfp"]["success_probability"]
        loss_db = 12.5
        throughput = success * 10 ** (-loss_db / 10)
        target = rest["freq_bin_probs"].get(1, 0)
        obs.update(
            bin_1=target,
            **{"0rest": rest["exact_prob"]},
            leakage=rest["exact_prob"] - target,
            subspace_success=success,
            end_to_end_throughput=throughput,
        )
        table(
            "QFP · 输入箱 0 与双输入传递矩阵",
            ["bin-1", "0rest（全部非零箱）", "双输入子空间成功率", "额外 12.5 dB 插损后端到端估计"],
            [[f"{target:.6f}", f"{rest['exact_prob']:.6f}", f"{success:.2%}", f"{throughput:.2%}"]],
        )
    elif landmark == "epr_bench":
        rows = []
        for s in settings:
            cv = s["multidof"]["cv"]
            fixed = cv["epr"]["duan_simon_normalized"]
            rotated = cv["epr_at_lo"]["duan_simon_normalized"]
            cov = cv["covariance_at_lo"]
            obs[s["id"] + "_epr_at_lo"] = rotated
            rows.append(
                [s["label"], f"{fixed:.4f}", f"{rotated:.4f}", cov[0][2], cov[0][3], cov[1][2], cov[1][3]]
            )
        table(
            "双模协方差 · 模型预测（SNU）",
            ["相位", "固定系 Duan–Simon", "epr_at_lo", "XX", "XP", "PX", "PP"],
            rows,
        )
    elif landmark == "hyper_bsm":
        for s in settings:
            obs[s["id"] + "_joint_mass"] = fsum(c["exact_prob"] for c in s["coincidences"])
        table(
            "逐态联合概率",
            ["输入态", "端口 A", "端口 B", "理想概率"],
            [[s["id"], c["apd_a"], c["apd_b"], c["exact_prob"]] for s in settings for c in s["coincidences"]],
        )
    elif landmark == "time_walk":
        obs.update({f"time_bin_{k}": v for k, v in sorted(first["singles"][0]["time_bin_probs"].items())})
    elif landmark in ("spatial_walk", "parity_sorter"):
        obs.update({a["detector_id"]: a["exact_prob"] for a in first["singles"]})
        heights = {r["node_id"]: r["height_mm"] for o in sheet["hardware"] for r in o["beam_envelopes"]}
        table(
            "逐端概率 · 每入射光子",
            ["APD", "Z 高度 mm", "理想概率", "实测"],
            [[k, heights[k], v, ""] for k, v in obs.items() if k in heights],
        )
    elif landmark in ("teleportation_ff", "entanglement_swapping_ff"):
        rows = []
        for s in settings:
            ff = s["multidof"]["feedforward"]
            obs[s["id"] + "_uncond_fidelity"] = ff["unconditional_fidelity"]
            if ff.get("unconditional_concurrence") is not None:
                obs[s["id"] + "_concurrence"] = ff["unconditional_concurrence"]
            buf_tag = ff.get("resolved_buffer_id") or "无上游缓冲"
            rows.append(
                [
                    s["label"],
                    "准时" if ff["causal_on_time"] else "超延迟",
                    f"{buf_tag}: {ff['fiber_buffer_delay_ns']:.1f} / {ff['electronic_latency_ns']:.1f} ns (Δt={ff['timing_margin_ns']:+.2f} ns)",
                    f"{ff['unconditional_fidelity']:.6f}",
                    f"{ff['no_feedforward_fidelity']:.6f}",
                ]
            )
        table(
            "主动前馈因果时序与无条件保真度",
            ["组态", "因果状态", "解析上游缓冲 / 电学延迟 (余量)", "前馈无条件 F", "无前馈基线 F"],
            rows,
        )
    elif landmark == "nongaussian_cat_subtraction":
        rows = []
        for s in settings:
            ng = s["multidof"]["nongaussian"]
            obs[s["id"] + "_wigner_origin"] = ng["wigner_origin"]
            obs[s["id"] + "_cat_fidelity"] = ng["best_cat_fidelity"]
            rows.append(
                [
                    s["label"],
                    f"{ng['p_herald']:.6f}",
                    f"{ng['wigner_origin']:.6f}",
                    f"{ng['wigner_negativity_volume']:.6f}",
                    f"{ng['best_cat_fidelity']:.6f}",
                ]
            )
        table(
            "非高斯光子减法猫态 · Wigner 负性与猫态保真度",
            ["组态", "预报概率 P_herald", "原点 W(0,0)", "Wigner 负体积 δ_W", "最优猫态保真度"],
            rows,
        )
