"""Independent tensor-space and Fock-space checks for the editable landmark circuits."""

from math import sqrt

import numpy as np
import qutip as qt

from liangguang.core.types import BenchState
from liangguang.physics import multidof_presets as circuits
from liangguang.physics.engine import QuantumOpticsEngine
from liangguang.physics.multiphoton_bench import ghz_pbs_fusion, multidof_hom
from liangguang.physics.optical_path import material_paths_mm
from liangguang.physics.photon_number import (
    pnrd_povm,
    source_statistics,
    spdc_visibility,
)


def simulate(cs):
    return QuantumOpticsEngine().simulate(
        BenchState(width=48, height=32, components=cs),
        full_precision=True,
        deterministic_counts=True,
    )


def row(letter, name, reference, passed, threshold, **metrics):
    return dict(
        id="L1-" + letter,
        name=name,
        reference=reference,
        passed=bool(passed),
        threshold=threshold,
        metrics=metrics,
    )


def spatial():
    n = 3
    cs = circuits.spatial_walk(n - 1)
    psi = qt.tensor(qt.basis(2, 0), qt.basis(n, 0), qt.basis(n, 0))
    inc = qt.Qobj(np.roll(np.eye(n), 1, axis=0))
    ident = qt.qeye(n)
    had = (qt.sigmax() + qt.sigmaz()) / sqrt(2)
    for col in (2, 4, 6, 8):
        bd = next(c for c in cs if c.x == col and c.type.value == "BD")
        phases = [
            np.exp(2j * np.pi * (material_paths_mm(bd, i)[0] / 0.000810 % 1)) for i in (False, True)
        ]
        axes = [inc, ident] if bd.params["walkoff_axis"] == "H" else [ident, inc]
        shift = phases[0] * qt.tensor(qt.basis(2, 0).proj(), ident, ident) + phases[1] * qt.tensor(
            qt.basis(2, 1).proj(), *axes
        )
        psi = shift * qt.tensor(had, ident, ident) * psi
    ref = (abs(psi.full().reshape(2, n, n)) ** 2).sum(0)
    err = max(abs(d.exact_prob - ref[d.y, d.z]) for d in simulate(cs).apds)
    return row(
        "N",
        "二维空间量子行走",
        "QuTiP spin × y × z",
        err < 1e-10,
        "误差 < 1e-10",
        max_prob_err=err,
    )


def oam():
    import LightPipes as lp

    field = lp.Begin(8 * lp.mm, 810 * lp.nm, 65)
    beams = [lp.GaussLaguerre(field, 0.7 * lp.mm, p=0, l=ell, A=1, ecs=0).field for ell in (1, -1)]
    overlap = abs(np.vdot(beams[0][::-1], beams[1])) ** 2 / np.prod(
        [np.linalg.norm(v) ** 2 for v in beams]
    )
    diffraction_error = abs(overlap - 1)
    for ell in (0, 1):
        apd = next(
            d
            for d in simulate(circuits.parity_sorter(ell)).apds
            if d.detector_id == ("even" if ell % 2 else "odd")
        )
        diffraction_error = max(diffraction_error, abs(1 - apd.exact_prob))
        # Full q-plate conversion of linear input splits the two circular components equally.
        diffraction_error = max(
            diffraction_error,
            *(abs(apd.oam_probs.get(k, 0) - 0.5) for k in (-ell - 1, 1 - ell)),
        )
    table = np.zeros((2, 2, 3, 3))
    ket = sum(qt.tensor(qt.basis(3, j), qt.basis(3, j)) for j in range(3)).unit()
    err = 0.0
    for a, b, k, m in np.ndindex(table.shape):
        cs = circuits.cglmp(a, b, k, m)
        table[a, b, k, m] = simulate(cs).coincidences[0].exact_prob
        u, v = [
            qt.Qobj(np.exp(2j * np.pi * np.arange(3) * phase / 3)).unit()
            for phase in (k + a / 2, -m + (1 - 2 * b) / 4)
        ]
        err = max(err, abs(table[a, b, k, m] - abs(qt.tensor(u, v).overlap(ket)) ** 2))

    i3 = cglmp_statistic(table)
    return row(
        "O",
        "轨道角动量分选与三维 Bell 检验",
        "LightPipes LG reflection, QuTiP qutrit projections",
        max(err, diffraction_error) < 1e-10 and i3 > 2.85,
        "误差 < 1e-10, I₃ > 2.85",
        cglmp=i3,
        projector_error=err,
        parity_error=diffraction_error,
    )


def time_bins():
    hist = simulate(circuits.franson()).multidof["delta_t_probs"]
    err = max(abs(hist.get(i, 0) - v) for i, v in zip((-1, 0, 1), (0.25, 0.5, 0.25)))
    correlations = []
    for a, b in ((0, -45), (0, 45), (90, -45), (90, 45)):
        pairs = simulate(circuits.franson(a, b, 1)).coincidences
        correlations.append(
            sum((1 if c.apd_a[-1] == c.apd_b[-1] else -1) * c.exact_prob for c in pairs)
            / sum(c.exact_prob for c in pairs)
        )
    chsh = sum(correlations[:3]) - correlations[3]
    n = 7
    shift = qt.tensor(qt.basis(2, 0).proj(), qt.qeye(n)) + qt.tensor(
        qt.basis(2, 1).proj(), qt.Qobj(np.roll(np.eye(n), 1, axis=0))
    )
    psi = (shift * qt.tensor((qt.sigmax() + qt.sigmaz()) / sqrt(2), qt.qeye(n))) ** 6 * qt.tensor(
        qt.basis(2, 0), qt.basis(n, 0)
    )
    obs = simulate(circuits.time_walk()).apds[0].time_bin_probs
    walk = max(abs(x - obs.get(i, 0)) for i, x in enumerate(psi.ptrace(1).diag()))
    return row(
        "P",
        "Franson 门控与时间复用行走",
        "Bell correlators and QuTiP cyclic conditional shifts",
        max(err, walk, abs(chsh - sqrt(8))) < 1e-10,
        "误差 < 1e-10",
        chsh=chsh,
        hist_error=err,
        walk_error=walk,
    )


def frequency():
    gate = simulate(circuits.qfp_bench()).multidof["qfp"]
    shift = qt.Qobj(np.diag(np.ones(50), -1))
    mod = (0.8288 * (shift.dag() - shift) / 2).expm()
    shaper = qt.Qobj(np.diag(np.where(np.arange(51) > 25, -1.0, 1.0)))
    u = (mod.dag() * shaper * mod).full()[25:27, 25:27]
    success = np.linalg.norm(u) ** 2 / 2
    fid = abs(np.vdot((qt.sigmax() + qt.sigmaz()).full() / sqrt(2), u)) ** 2 / (4 * success)
    pair = simulate(circuits.qfp_bench(True)).coincidences
    corr = {k: v for c in pair for k, v in c.freq_corr.items()}
    ref = u @ qt.sigmax().full() @ u.T / sqrt(2)
    err = max(abs(corr.get(f"{i},{j}", 0) - abs(ref[i, j]) ** 2) for i, j in np.ndindex(2, 2))
    err = max(
        err,
        abs(fid - gate["gate_fidelity"]),
        abs(success - gate["success_probability"]),
    )
    return row(
        "Q",
        "频率箱 Hadamard 与双光子干涉",
        "QuTiP 51-bin modulator exponentials",
        err < 1e-10 and fid > 0.9999 and abs(success - 0.976) < 0.002,
        "误差 < 1e-10, F > .9999",
        gate_fidelity=fid,
        success_probability=success,
        max_error=err,
    )


def bell_analyzer():
    signatures = []
    for state in ("phi_plus", "phi_minus", "psi_plus", "psi_minus"):
        pairs = simulate(circuits.hyper_bsm(state)).coincidences
        signatures.append({(c.apd_a, c.apd_b) for c in pairs if c.exact_prob > 1e-12})
    resolved = sum(
        len(s) == 4 and all(s.isdisjoint(t) for t in signatures if t is not s) for s in signatures
    )
    correlations = np.zeros((2, 2, 2))
    for a, b in np.ndindex(2, 2):
        for pa, pb, oa, ob in np.ndindex(2, 2, 2, 2):
            cs = [
                circuits.source(
                    4,
                    4,
                    spdc_mode="entangled",
                    entangled_state="phi_plus",
                    oam_entangled_d=2,
                )
            ]
            for arm, theta, spin, orb in (
                (0, a * np.pi / 4, pa, oa),
                (1, (1 - 2 * b) * np.pi / 8, pb, ob),
            ):

                def pos(k):
                    return 4 + (1 - arm) * k, 4 + arm * k

                phi = theta + orb * np.pi / 2
                cs.extend(
                    [
                        circuits.hologram(
                            *pos(1),
                            [1, -1] if arm else [-1, 1],
                            [np.cos(phi), np.sin(phi)],
                        ),
                        circuits.optic("SMF", *pos(2), transmission=1),
                        circuits.optic(
                            "HWP",
                            *pos(3),
                            angle_deg=np.rad2deg(theta + spin * np.pi / 2) / 2,
                            transmission=1,
                        ),
                        circuits.pbs(*pos(4)),
                        circuits.optic("APD", *pos(5)),
                    ]
                )
            correlations[a, b] += simulate(cs).coincidences[0].exact_prob * np.array(
                [(-1) ** (pa + pb), (-1) ** (oa + ob)]
            )
    s = np.tensordot([[1, 1], [1, -1]], correlations, axes=2)
    return row(
        "R",
        "超纠缠 Bell 分析与双自由度 CHSH",
        "Orthogonal click signatures and Tsirelson bound",
        resolved == 4 and max(abs(s - sqrt(8))) < 1e-10,
        "四组正交读数, S = √8",
        resolved_states=resolved,
        spin_chsh=s[0],
        oam_chsh=s[1],
    )


def number_statistics():
    n = np.arange(120)
    err = 0.0
    for p in (0.001, 0.1, 0.55):
        a, b = 0.6, 0.82
        weights = (1 - p) * p**n
        left, right = [1 - (1 - eta) ** n for eta in (a, b)]
        good = weights @ (left * right)
        bad = (weights @ left) * (weights @ right)
        err = max(
            err,
            abs((good - bad) / (good + bad) - spdc_visibility(p, a, b)["visibility"]),
        )
        cond = weights * right
        cond /= sum(cond)
        g = (cond @ (n * (n - 1))) / (cond @ n) ** 2
        err = max(
            err,
            abs(g - source_statistics(dict(source_kind="tmsv", p=p, eta_i=b))["g2_heralded"]),
        )
    coherent = qt.coherent(24, 0.7)
    op = qt.destroy(24)
    g = qt.expect(op.dag() ** 2 * op**2, coherent) / qt.expect(op.dag() * op, coherent) ** 2
    err = max(
        err,
        abs(g - source_statistics(dict(source_kind="wcs", mu=0.49))["g2_zero"]),
        np.max(abs(pnrd_povm(30, 0.41).sum(axis=0) - 1)),
    )
    ghz = ghz_pbs_fusion()
    hom = multidof_hom(delay_fs=150, pol_angle_deg=28, detuning_ghz=70)
    err = max(err, abs(hom["coincidence_probability"] - (1 - hom["indistinguishability"]) / 2))
    return row(
        "S",
        "光子数分布、多对发射与 GHZ 融合",
        "QuTiP coherent state, Fock sums, Perceval SLOS",
        max(err, abs(ghz["fourfold_probability"] - 0.5), abs(ghz["ghz_fidelity"] - 1)) < 1e-12,
        "Fock 概率与矩误差 < 1e-12",
        max_error=err,
        **ghz,
    )


def gaussian():
    op = qt.destroy(26)
    r = 0.40
    state = qt.displace(26, 0.44 + 0.16j) * qt.squeeze(26, r) * qt.basis(26, 0)
    eta = 0.74
    err = 0.0
    for angle in (0, 37, 90):
        quad = op * np.exp(-1j * np.deg2rad(angle))
        quad += quad.dag()
        cv = simulate(
            [
                circuits.optic(
                    "SQUEEZER",
                    1,
                    squeeze_mode="single",
                    squeezing_db=20 * r / np.log(10),
                    displacement_re=0.44,
                    displacement_im=0.16,
                ),
                circuits.optic(
                    "HOMODYNE",
                    3,
                    id="h",
                    lo_phase_deg=angle,
                    quantum_efficiency=eta,
                    electronic_noise_db=None,
                    n_samples=0,
                ),
            ]
        ).multidof["cv"]
        d = cv["detectors"]["h"]
        err = max(
            err,
            abs(d["mean"] - sqrt(eta) * qt.expect(quad, state)),
            abs(d["variance"] - (eta * qt.variance(quad, state) + 1 - eta)),
        )
    # Pure differential-phase generator at the two inputs of a balanced MZI.
    jy = (qt.tensor(op.dag(), op) - qt.tensor(op, op.dag())) / (2j)
    psi = qt.tensor(qt.coherent(26, 0.44), qt.squeeze(26, r) * qt.basis(26, 0))
    from liangguang.physics.cv_gaussian import squeezed_mzi_qfi

    mzi = squeezed_mzi_qfi(0.44, r)
    mixer = simulate(
        [
            circuits.optic(
                "SQUEEZER",
                1,
                4,
                squeeze_mode="single",
                squeezing_db=0,
                displacement_im=0.44,
            ),
            circuits.optic(
                "SQUEEZER",
                3,
                6,
                squeeze_mode="single",
                emit_dir="N",
                squeezing_db=20 * r / np.log(10),
            ),
            circuits.optic("BS", 3, 4, id="mix", reflectivity=0.5, transmission_loss=0),
        ]
    ).multidof["cv"]["differential_phase_qfi"]["mix"]
    err = max(
        err,
        abs(4 * qt.variance(jy, psi) - mixer["qfi"]),
        abs(mixer["qfi"] - mzi["qfi"]),
        abs(mixer["sql"] - mzi["sql"]),
    )
    cs = circuits.epr_bench()
    cs[0].params["squeezing_db"] = 20 * r / np.log(10)
    epr = simulate(cs).multidof["cv"]["epr"]
    coeff = np.tanh(r) ** np.arange(26)
    ket = sum(v * qt.tensor(qt.basis(26, i), qt.basis(26, i)) for i, v in enumerate(coeff)).unit()
    x, p = op + op.dag(), -1j * (op - op.dag())
    raw = sum(
        qt.variance(qt.tensor(o, qt.qeye(26)) + s * qt.tensor(qt.qeye(26), o), ket)
        for o, s in ((x, -1), (p, 1))
    )
    logneg = 2 * np.log2(sum(np.linalg.svd(ket.full().reshape(26, 26), compute_uv=False)))
    err = max(
        err,
        abs(epr["duan_simon_raw"] - raw),
        abs(epr["duan_simon_normalized"] - raw / 2),
        abs(epr["log_negativity"] - logneg),
        abs(epr["reid_product"] - 1 / np.cosh(2 * r) ** 2),
    )
    return row(
        "T",
        "连续变量零拍、EPR 与干涉测量",
        "QuTiP N=26 Fock quadratures, Schmidt spectrum and 4 Var(Jy)",
        err < 1e-4 and mzi["qfi"] > mzi["sql"],
        "误差 < 1e-4 且 QFI > SQL",
        max_error=err,
        **epr,
        **mzi,
    )


def stress():
    rng = np.random.default_rng(42)
    residual = 0.0
    eigen = 1.0
    trials = 0
    for entry in circuits.MULTIDOF_PRESETS.values():
        for lossy in (False, True):
            bench = entry["builder"]()
            if lossy:
                for c in bench.components:
                    for key in ("transmission", "quantum_efficiency", "reflectivity"):
                        if key in c.params:
                            c.params[key] = rng.uniform(0.52, 0.98)
            obs = QuantumOpticsEngine().simulate(bench)
            if "cv" in obs.multidof:
                from liangguang.physics.cv_gaussian import omega

                cov = np.asarray(obs.multidof["cv"]["covariance"])
                eigen = min(eigen, np.linalg.eigvalsh(cov + 1j * omega(len(cov) // 2))[0])
            elif "nongaussian" in obs.multidof:
                ng = obs.multidof["nongaussian"]
                residual = max(residual, float(obs.multidof.get("completeness_residual", 0.0)))
                eigen = min(eigen, float(ng["purity"]))
            else:
                residual = max(
                    residual,
                    float(
                        obs.multidof.get(
                            "completeness_residual",
                            obs.port_accounting.get("completeness_residual", 0.0),
                        )
                    ),
                )
            trials += 1
    return row(
        "U",
        "八种台面的损耗与物理性审计",
        "Arm transfer completeness and covariance uncertainty",
        residual < 1e-10 and eigen >= -1e-10,
        "完备性误差 < 1e-10, 最小本征值 ≥ -1e-10",
        trials=trials,
        max_residual=residual,
        min_eigenvalue=eigen,
    )


def feedforward_protocols():
    import qutip as qt
    from liangguang.physics.feedforward import (
        simulate_entanglement_swapping_ff,
        simulate_mbqc_cluster_ff,
        simulate_teleportation_ff,
    )

    # Independent QuTiP 3-qubit teleportation cross-check on |R>
    h_q, v_q = qt.basis(2, 0), qt.basis(2, 1)
    r_ket = (h_q + 1j * v_q).unit()
    phi_plus = (qt.tensor(h_q, h_q) + qt.tensor(v_q, v_q)).unit()
    psi_123 = qt.tensor(r_ket, phi_plus)
    bell_ops = [
        (phi_plus, qt.qeye(2)),
        ((qt.tensor(h_q, h_q) - qt.tensor(v_q, v_q)).unit(), qt.sigmaz()),
        ((qt.tensor(h_q, v_q) + qt.tensor(v_q, h_q)).unit(), qt.sigmax()),
        ((qt.tensor(h_q, v_q) - qt.tensor(v_q, h_q)).unit(), qt.sigmax() * qt.sigmaz()),
    ]
    rho_qt = 0 * qt.ket2dm(h_q)
    for b_ket, corr in bell_ops:
        proj = qt.tensor(b_ket.dag(), qt.qeye(2))
        branch = proj * psi_123
        p_m = float((branch.dag() * branch).real)
        ket_b = corr * qt.Qobj(branch.full(), dims=[[2], [1]]).unit()
        rho_qt = rho_qt + p_m * qt.ket2dm(ket_b)
    qt_tele_fid = float(qt.expect(qt.ket2dm(r_ket), rho_qt))

    tele_ok = simulate_teleportation_ff(input_state="R", electronic_latency_ns=50, fiber_buffer_delay_ns=75)
    tele_late = simulate_teleportation_ff(input_state="R", electronic_latency_ns=50, fiber_buffer_delay_ns=20)
    swap_ok = simulate_entanglement_swapping_ff(electronic_latency_ns=50, fiber_buffer_delay_ns=75)
    swap_late = simulate_entanglement_swapping_ff(electronic_latency_ns=50, fiber_buffer_delay_ns=10)
    mbqc_ok = simulate_mbqc_cluster_ff(angles_deg=(27.5, -41.0, 68.0), electronic_latency_ns=50, fiber_buffer_delay_ns=75)

    # Independent QuTiP reference for MBQC target state H Rz(γ) H Rz(β) H Rz(α) |+>
    h_gate = (qt.sigmax() + qt.sigmaz()) / np.sqrt(2.0)
    plus = (h_q + v_q).unit()

    def _rz(deg):
        return (-0.5j * np.deg2rad(deg) * qt.sigmaz()).expm()

    mbqc_target_qt = h_gate * _rz(68.0) * h_gate * _rz(-41.0) * h_gate * _rz(27.5) * plus
    mbqc_qt_bloch = [
        float(qt.expect(qt.sigmax(), mbqc_target_qt)),
        float(qt.expect(qt.sigmay(), mbqc_target_qt)),
        float(qt.expect(qt.sigmaz(), mbqc_target_qt)),
    ]
    mbqc_bloch_err = float(np.max(np.abs(np.array(mbqc_ok.output_bloch) - np.array(mbqc_qt_bloch))))

    ok = (
        abs(tele_ok.unconditional_fidelity - qt_tele_fid) < 1e-8
        and abs(tele_ok.cardinal_avg_fidelity - 1.0) < 1e-8
        and abs(tele_late.unconditional_fidelity - 0.5) < 1e-8
        and not tele_late.causal_on_time
        and abs(swap_ok.unconditional_concurrence - 1.0) < 1e-8
        and abs(swap_late.unconditional_concurrence) < 1e-8
        and abs(mbqc_ok.unconditional_fidelity - 1.0) < 1e-8
        and mbqc_bloch_err < 1e-8
    )
    return row(
        "V",
        "主动经典前馈（隐形传态、纠缠交换与 4 比特 MBQC）",
        "QuTiP 3-qubit/4-qubit CPTP quantum-instrument cross-check & causal buffer threshold",
        ok,
        "准时 F = 1.0, C = 1.0, MBQC 误差 < 1e-8; 超延迟退化 F = 0.5, C = 0",
        tele_uncond_fid=tele_ok.unconditional_fidelity,
        tele_late_fid=tele_late.unconditional_fidelity,
        swap_concurrence=swap_ok.unconditional_concurrence,
        swap_late_concurrence=swap_late.unconditional_concurrence,
        mbqc_uncond_fid=mbqc_ok.unconditional_fidelity,
        mbqc_bloch_err=mbqc_bloch_err,
    )


def nongaussian_cv_hybrid():
    import qutip as qt
    from liangguang.physics.nongaussian_cv import (
        _bs_kraus_operators,
        _pdc_addition_kraus_operators,
        simulate_photon_addition,
        simulate_photon_subtraction,
    )

    # 1. Independent 2-mode QuTiP tensor unitary cross-check (BS subtraction & PDC addition)
    n_a, n_b = 20, 12
    r_sq, r_tap, g_add = 0.45, 0.08, 0.12
    a = qt.tensor(qt.destroy(n_a), qt.qeye(n_b))
    b = qt.tensor(qt.qeye(n_a), qt.destroy(n_b))
    proj1 = qt.tensor(qt.qeye(n_a), qt.basis(n_b, 1).dag())

    u_bs = (np.arcsin(np.sqrt(r_tap)) * (a.dag() * b - a * b.dag())).expm()
    psi_sub = proj1 * (u_bs * qt.tensor(qt.squeeze(n_a, r_sq) * qt.basis(n_a, 0), qt.basis(n_b, 0)))
    p_sub_qt = float((psi_sub.dag() * psi_sub).real)
    rho_sub_qt = (psi_sub * psi_sub.dag() / p_sub_qt).full()
    k1 = _bs_kraus_operators(n_a, r_tap)[1]
    rho0 = qt.ket2dm(qt.squeeze(n_a, r_sq) * qt.basis(n_a, 0)).full()
    r_sub_k = k1 @ rho0 @ k1.conj().T
    p_sub_k = float(np.real(np.trace(r_sub_k)))
    bs_err = float(max(abs(p_sub_qt - p_sub_k), np.max(np.abs(rho_sub_qt - r_sub_k / p_sub_k))))

    u_pdc = (g_add * (a.dag() * b.dag() - a * b)).expm()
    psi_add = proj1 * (u_pdc * qt.tensor(qt.coherent(n_a, 0.4), qt.basis(n_b, 0)))
    p_add_qt = float((psi_add.dag() * psi_add).real)
    rho_add_qt = (psi_add * psi_add.dag() / p_add_qt).full()
    a1 = _pdc_addition_kraus_operators(n_a, g_add)[1]
    rho_c = qt.ket2dm(qt.coherent(n_a, 0.4)).full()
    r_add_k = a1 @ rho_c @ a1.conj().T
    p_add_k = float(np.real(np.trace(r_add_k)))
    pdc_err = float(max(abs(p_add_qt - p_add_k), np.max(np.abs(rho_add_qt - r_add_k / p_add_k))))

    # 2. Cat-state Wigner negativity, 50% optical loss threshold & photon addition
    sub1 = simulate_photon_subtraction(squeezing_db=4.78, tap_reflectivity=0.05, subtract_photons=1)
    sub50 = simulate_photon_subtraction(squeezing_db=4.78, tap_reflectivity=0.05, subtract_photons=1, eta_out=0.50)
    add1 = simulate_photon_addition(input_kind="coherent", coherent_alpha=0.5, gain_g=0.10, add_photons=1)
    w0_exact = -1.0 / (2.0 * np.pi)
    w0_err = abs(sub1["wigner_origin"] - w0_exact)

    ok = (
        bs_err < 1e-10
        and pdc_err < 1e-10
        and w0_err < 1e-5
        and sub1["best_cat_fidelity"] > 0.98
        and sub1["wigner_negativity_volume"] > 0.15
        and sub1["numerical_converged"]
        and abs(sub50["wigner_origin"]) < 1e-5
        and sub50["wigner_negativity_volume"] < 1e-5
        and add1["wigner_min"] < -0.05
        and add1["wigner_negativity_volume"] > 0.05
    )
    return row(
        "W",
        "非高斯 CV-DV 混合态（光子减法/加法猫态与 Wigner 负性）",
        "2-mode QuTiP Fock tensor BS/PDC cross-check, W(0,0)=-1/(2π), 50% loss threshold",
        ok,
        "2-mode 误差 < 1e-10, W(0,0) 误差 < 1e-5, F_cat > 0.98, η=0.50 负性归零",
        bs_2mode_err=bs_err,
        pdc_2mode_err=pdc_err,
        wigner_origin=sub1["wigner_origin"],
        wigner_neg_vol=sub1["wigner_negativity_volume"],
        best_cat_fidelity=sub1["best_cat_fidelity"],
        loss50_neg_vol=sub50["wigner_negativity_volume"],
        add1_wigner_min=add1["wigner_min"],
    )


def fine_physics_gouy_and_fresnel():
    import LightPipes as lp
    from scipy.special import eval_genlaguerre

    from liangguang.core.types import BenchState, ComponentSpec, ComponentType
    from liangguang.physics.hardware_specs import (
        dove_fresnel_jones,
        dove_tir_phase_deg,
        gouy_abcd_step,
    )
    from liangguang.physics.jones import qwp_matrix, hwp_matrix, state_vector

    # 1. LG Gouy phase vs LightPipes.Forvard across (p=0,l=1), (p=0,l=2), (p=1,l=0)
    wl = 810e-9
    w0 = 0.4e-3
    z_r = np.pi * w0 * w0 / wl
    z_prop = z_r  # arctan(1) = pi/4 rad
    size = 12e-3
    grid_n = 192
    ax = np.linspace(-size / 2, size / 2, grid_n, endpoint=False)
    xx, yy = np.meshgrid(ax, ax)
    rr = np.sqrt(xx * xx + yy * yy)
    phi = np.arctan2(yy, xx)

    def lg(p, ell, w):
        rho2 = 2 * rr * rr / (w * w)
        return (
            (np.sqrt(2) * rr / w) ** abs(ell)
            * eval_genlaguerre(p, abs(ell), rho2)
            * np.exp(-rr * rr / (w * w))
            * np.exp(1j * ell * phi)
        )

    wz = w0 * np.sqrt(1 + (z_prop / z_r) ** 2)
    rz = z_prop * (1 + (z_r / z_prop) ** 2)
    lp_phases = {}
    for p, ell in ((0, 0), (0, 1), (0, 2), (1, 0)):
        u0 = lg(p, ell, w0)
        field = lp.Begin(size, wl, grid_n)
        field = lp.SubIntensity(np.abs(u0) ** 2, field)
        field = lp.SubPhase(np.angle(u0), field)
        u1 = lp.Forvard(z_prop, field).field
        u_ref = lg(p, ell, wz) * np.exp(1j * (np.pi / (wl * rz)) * rr * rr)
        ov = np.sum(np.conj(u_ref) * u1)
        lp_phases[(p, ell)] = float(np.arctan2(ov.imag, ov.real))

    _, dpsi = gouy_abcd_step(1j * (z_r * 1e3), distance_mm=z_prop * 1e3)
    max_gouy_err = 0.0
    for p, ell in ((0, 1), (0, 2), (1, 0)):
        lp_diff = (lp_phases[(p, ell)] - lp_phases[(0, 0)] + np.pi) % (2 * np.pi) - np.pi
        pred_diff = -(2 * p + abs(ell)) * dpsi
        max_gouy_err = max(max_gouy_err, abs(lp_diff - pred_diff))

    # 2. Exact 2f Fourier lens Gouy phase jump = pi/2 in engine.simulate()
    # Prepare (|l=0> + |l=1>)/sqrt(2), propagate 2f (f=100mm = 4 cells before + 4 cells after),
    # then project onto (|0> - i|1>)/sqrt(2) -> exact P = 1.0!
    inv_s2 = 1.0 / np.sqrt(2.0)
    bench_2f = BenchState(
        width=12,
        height=5,
        components=[
            ComponentSpec(
                id="src",
                type=ComponentType.PPKTP,
                x=0,
                y=2,
                params={
                    "spdc_mode": "heralded",
                    "initial_pol": "H",
                    "waist_mm": 0.4,
                    "input_terms": [
                        {"signal": {"l": 0}, "amp": [inv_s2, 0.0]},
                        {"signal": {"l": 1}, "amp": [inv_s2, 0.0]},
                    ],
                },
            ),
            ComponentSpec(
                id="lens",
                type=ComponentType.LENS,
                x=4,
                y=2,
                params={"focal_length_mm": 100.0, "transmission": 1.0},
            ),
            ComponentSpec(
                id="proj",
                type=ComponentType.SLM,
                x=8,
                y=2,
                params={
                    "mode": "superposition",
                    "superposition_weights": {"0": [inv_s2, 0.0], "1": [0.0, -inv_s2]},
                    "diffraction_efficiency": 1.0,
                    "transmission": 1.0,
                },
            ),
            ComponentSpec(id="apd", type=ComponentType.APD, x=9, y=2),
        ],
        graph_metadata={"gouy_phase_enabled": True},
    )
    sim_2f = QuantumOpticsEngine().simulate(bench_2f, deterministic_counts=True)
    # Between x=0 and x=8 (exact 2f=200mm), l=1 acquires -pi/2 relative to l=0 => (|0> - i|1>)/sqrt(2)
    # Wait: proj at x=8 measures before hop 8->9; so P_apd == 1.0!
    p_2f_match = sim_2f.apds[0].exact_prob

    # 3. BK7 Dove prism Fresnel TIR phase shift (~38.73 deg) & waveplate compensation
    tir_deg = dove_tir_phase_deg("BK7")
    j_dove = dove_fresnel_jones(22.5, "BK7")
    # Compensate J_dove(22.5°) = R(-22.5) diag(1, e^{i delta}) R(22.5) with QWP-HWP-QWP or inverse unitary
    d_in = state_vector("D")
    v_distorted = j_dove @ d_in
    fid_uncomp = float(abs(np.vdot(d_in, v_distorted)) ** 2)
    # Exact SU(2) QWP(22.5+45) * HWP(22.5 + delta/4) * QWP(22.5+45) phase compensator up to global phase
    # Specifically R(-a) QWP(45) HWP(theta) QWP(45) R(a) = diag(1, e^{i (4*theta - pi)})
    comp_angle = 22.5 + 45.0 - tir_deg / 4.0
    u_comp = qwp_matrix(22.5 + 45.0) @ hwp_matrix(comp_angle) @ qwp_matrix(22.5 + 45.0)
    v_comp = u_comp @ v_distorted
    fid_comp = float(abs(np.vdot(d_in, v_comp)) ** 2)

    ok = (
        max_gouy_err < 1e-3
        and abs(p_2f_match - 1.0) < 1e-6
        and abs(tir_deg - 38.7317) < 0.05
        and fid_uncomp < 0.95
        and fid_comp > 0.9999
    )
    return row(
        "X",
        "LG 模 Gouy 相位 (LightPipes 对拍) 与 BK7 道威棱镜 Fresnel TIR 相移",
        "LightPipes.Forvard (2p+|ℓ|+1)Δarctan(s/z_R), 2f lens π/2 shift, Born-Wolf BK7 TIR",
        ok,
        "LightPipes 误差 < 1e-3 rad, 2f 透镜匹配 = 1.0, BK7 TIR ≈ 38.73°, 波片补偿 F > 0.9999",
        max_gouy_err_rad=max_gouy_err,
        lens_2f_projection_prob=p_2f_match,
        bk7_tir_deg=tir_deg,
        uncompensated_fidelity=fid_uncomp,
        compensated_fidelity=fid_comp,
    )


def run_multidof_checks():
    return [
        check()
        for check in (
            spatial,
            oam,
            time_bins,
            frequency,
            bell_analyzer,
            number_statistics,
            gaussian,
            stress,
            feedforward_protocols,
            nongaussian_cv_hybrid,
            fine_physics_gouy_and_fresnel,
        )
    ]


def cglmp_statistic(table):
    def diff(a, b, k):
        return sum(table[a, b, (i + k) % 3, i] for i in range(3))

    return sum(diff(*t) for t in ((0, 0, 0), (1, 0, -1), (1, 1, 0), (0, 1, 0))) - sum(
        diff(*t) for t in ((0, 0, -1), (1, 0, 0), (1, 1, -1), (0, 1, 1))
    )


def hom_exchange_scan():
    """Gaussian product controls and a two-frequency-bin exchange doublet.

    Use the same transform-limited source in both solvers: for a 3 nm
    *intensity* FWHM, the field autocorrelation FWHM is 2 L_c. No extra IF.
    """
    from liangguang.physics.bench_examples import pair_interferometer
    from liangguang.physics.multiphoton_bench import simulate_multiphoton_bench
    from liangguang.physics.optical_path import coherence_length_um

    b = pair_interferometer(0.5, 5, None)
    lc = 2 * coherence_length_um(810, 3)
    src = b.components[0]
    src.params.update(initial_coherence=1.0, coherence_length_um=lc)
    b.graph_metadata.update(oam_reflection_parity=False, freq_bin_spacing_ghz=2500.0)
    for c in b.components:
        if c.type.value == "MIRROR":
            c.params.update(reflectivity=1.0)
        elif c.type.value == "BS":
            c.params.update(transmission_loss=0.0)

    def split(terms):
        trial = b.model_copy(deep=True)
        trial.components[0].params["input_terms"] = terms
        r = QuantumOpticsEngine().simulate(trial, deterministic_counts=True)
        entries = r.coincidences
        return sum(c.exact_prob for c in entries if c.apd_a != c.apd_b) / sum(
            c.exact_prob for c in entries
        )

    def slos():
        return simulate_multiphoton_bench(b)["metrics"]["coincidence_probability"]

    hh = [dict(signal={}, idler={})]
    doublet = [dict(signal=dict(f=f), idler=dict(f=1 - f)) for f in (0, 1)]
    matched = split(hh)
    orthogonal = split([dict(signal={}, idler=dict(pol="V"))])
    resolved = split(doublet[:1])
    plate = circuits.optic("SLM", 3, 1, mode="spp", delta_l=1, transmission=1, diffraction_efficiency=1)
    b.components.append(plate)
    shifted, reference = split(hh), slos()
    b.components.pop()
    err = max(
        abs(matched), abs(orthogonal - 0.5), abs(resolved - 0.5), abs(shifted - 0.5), abs(reference - 0.5)
    )
    scan = []
    for delay in (-1000, -110, -80, -60, -36, 0, 36, 60, 80, 110, 1000):
        b.get_component("stage").params["stage_offset_mm"] = delay / (1000 * sqrt(2))
        overlap = np.exp(-8 * np.log(2) * (delay / lc) ** 2)
        cosine = np.cos(2 * np.pi * 2.5 * delay / 299.792458)
        prob = split(hh)
        scan.append(prob)
        err = max(
            err,
            abs(prob - (1 - overlap) / 2),
            abs(prob - slos()),
            abs(split(doublet) - (1 - overlap * cosine) / 2),
        )
    return dict(
        matched=matched,
        orthogonal=orthogonal,
        orthogonal_frequency=resolved,
        shifted=shifted,
        perceval_shifted=reference,
        visibility=1 - min(scan) / max(scan),
        max_error=float(err),
    )
