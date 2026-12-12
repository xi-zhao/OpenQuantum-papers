"""Verify measured marginals, independent Fock references and normal user entry points."""

import numpy as np
import pytest
import qutip as qt
from scipy.stats import binom, poisson

from liangguang.core.types import BenchState
from liangguang.env.environment import LiangGuangEnv
from liangguang.physics.cv_gaussian import (
    check_uncertainty,
    epr_metrics,
    squeezed_mzi_qfi,
)
from liangguang.physics.engine import QuantumOpticsEngine
from liangguang.physics.layout import dual_blueprint
from liangguang.physics.multidof_presets import MULTIDOF_PRESETS, optic, source
from liangguang.physics.multiphoton_bench import ghz_pbs_fusion, multidof_hom
from liangguang.physics.paper_templates import build_paper_bench
from liangguang.physics.photon_number import (
    analyze_decoy_state_wcs,
    detector_statistics,
    pnrd_povm,
    source_statistics,
    spdc_visibility,
)
from liangguang.physics.presets import build_preset
from liangguang.physics.run_sheet import compile_experiment_run_sheet, select_setting


def simulate(cs, seed=42):
    return QuantumOpticsEngine().simulate(
        BenchState(components=cs), seed=seed, deterministic_counts=True
    )


@pytest.mark.parametrize("kind", ["wcs", "tmsv", "fock"])
@pytest.mark.parametrize("mode", ["threshold", "pnrd"])
def test_pulse_statistics_on_bench(kind, mode):
    cs = [
        source(
            1,
            1,
            source_kind=kind,
            mu=0.7,
            p=0.26,
            fock_photons=3,
            n_max=4,
            pulse_rate_hz=10000,
        ),
        optic("IF", 2, 1, peak_transmission=0.82),
        optic(
            "APD",
            4,
            1,
            id="a",
            quantum_efficiency=0.6,
            detector_mode=mode,
            dark_count_hz=0,
            dead_time_ns=0,
        ),
        # Both live fractions must be unity for the ideal pulse formula below.
        optic("APD", 1, 4, id="b", quantum_efficiency=0.55, dead_time_ns=0),
    ]
    obs = simulate(cs)
    a = obs.apds[0]
    efficiency = a.exact_prob * 0.6
    assert 0 < efficiency < 0.6
    n = np.arange(5)
    if kind == "wcs":
        mean = 0.7 * efficiency
        ref = poisson.pmf(n, mean)
    elif kind == "fock":
        mean = 3 * efficiency
        ref = binom.pmf(n, 3, efficiency)
    else:
        mean = 0.26 / 0.74 * efficiency
        ref = (mean / (1 + mean)) ** n / (1 + mean)
        k = np.arange(100)
        click = (1 - (1 - efficiency) ** k) * (1 - (1 - 0.55) ** k)
        assert obs.coincidences[0].true_rate_hz == pytest.approx(
            10000 * np.dot(0.74 * 0.26**k, click)
        )
    assert list(a.photon_number_probs.values()) == pytest.approx(ref)
    det = obs.multidof["photon_number"]["pnrd_vs_threshold"]["a"]
    assert det["tail_probability"] == pytest.approx(1 - sum(ref))
    assert a.signal_rate_hz == pytest.approx(
        10000 * ((1 - ref[0]) if mode == "threshold" else mean)
    )


def test_both_tmsv_arms_collected_and_squeezed_output_after_bs():
    from liangguang.physics.photon_number import collected_tmsv

    p = 0.24
    cs = [
        source(1, 1, source_kind="tmsv", p=p, idler_dir="E", n_max=10),
        optic("APD", 3, 1, quantum_efficiency=1, detector_mode="pnrd"),
    ]
    r = simulate(cs)
    for k, prob in r.apds[0].photon_number_probs.items():
        assert prob == pytest.approx(0 if k % 2 else (1 - p) * p ** (k // 2))
    # A balanced splitter maps identical-mode TMSV inputs to two independent
    # squeezed vacua. Collecting its + output acts as this rank-one projector.
    measured = collected_tmsv(p, np.full((2, 2), 0.5), 14)
    ref = qt.squeeze(48, np.arctanh(np.sqrt(p))) * qt.basis(48, 0)
    assert list(measured["photon_number_probs"].values()) == pytest.approx(
        abs(ref.full().ravel()[:15]) ** 2, abs=1e-9
    )


def test_weighted_heralding_visibility_and_decoy_yields():
    n = np.arange(120)
    for p in (0.012, 0.3, 0.7):
        weights = (1 - p) * p**n
        click_a, click_b = [1 - (1 - e) ** n for e in (0.6, 0.8)]
        same = weights @ (click_a * click_b)
        diff = (weights @ click_a) * (weights @ click_b)
        v = spdc_visibility(p, 0.6, 0.8)
        assert v["visibility"] == pytest.approx((same - diff) / (same + diff))
        cond = weights * click_b
        obs = source_statistics(dict(source_kind="tmsv", p=p, eta_i=0.8))
        assert obs["g2_heralded"] == pytest.approx(
            (cond @ (n * (n - 1))) * sum(cond) / (cond @ n) ** 2
        )
    assert spdc_visibility(0.012)["chsh"] > 2 > spdc_visibility(0.7)["chsh"]
    eta, y0, mu, nu = 0.12, 0.0001, 0.5, 0.1
    result = analyze_decoy_state_wcs(mu, nu, eta, y0, 0.01)
    yields = 1 - (1 - y0) * (1 - eta) ** n
    assert result["Q_mu"] == pytest.approx(poisson.pmf(n, mu) @ yields)
    assert result["Q_nu"] == pytest.approx(poisson.pmf(n, nu) @ yields)
    assert eta * 0.95 < result["Y1_lower"] <= yields[1]
    assert result["E_mu"] == pytest.approx(
        (0.5 * y0 * np.exp(-eta * mu) + 0.01 * (1 - np.exp(-eta * mu))) / result["Q_mu"]
    )
    with pytest.raises(ValueError):
        analyze_decoy_state_wcs(nu, mu, eta)


@pytest.mark.parametrize("eta", [0, 0.28, 1])
def test_povm_and_cutoff(eta):
    povm = pnrd_povm(20, eta)
    assert max(abs(povm.sum(axis=0) - 1)) < 1e-12
    assert povm[:, 7] == pytest.approx(binom.pmf(np.arange(21), 7, eta))
    d = detector_statistics("wcs", 40, eta, n_max=3)
    assert sum(d["photon_number_probs"].values()) + d[
        "tail_probability"
    ] == pytest.approx(1)


def test_multidof_slos_and_fusion():
    for params in [
        {},
        {"pol_angle_deg": 90},
        {"idler_l": -1},
        {"delay_fs": 180, "detuning_ghz": 80, "pol_angle_deg": 20},
    ]:
        obs = multidof_hom(**params)
        assert obs["coincidence_probability"] == pytest.approx(
            (1 - np.prod(list(obs["factors"].values()))) / 2
        )
    assert ghz_pbs_fusion() == dict(
        backend="Perceval SLOS", fourfold_probability=0.5, ghz_fidelity=1.0
    )


def test_single_mode_rotations_loss_histogram_and_wigner():
    r = 0.4
    alpha = 0.3 + 0.14j
    cs = [
        optic(
            "SQUEEZER",
            1,
            squeeze_mode="single",
            squeezing_db=20 * r / np.log(10),
            displacement_re=alpha.real,
            displacement_im=alpha.imag,
            squeeze_angle_deg=15,
        ),
        optic("EOM", 2, phase_deg=30, transmission=0.75),
        optic(
            "HOMODYNE",
            3,
            id="h",
            quantum_efficiency=0.8,
            electronic_noise_db=-20,
            n_samples=512,
        ),
    ]
    psi = (
        qt.displace(26, alpha)
        * qt.squeeze(26, r * np.exp(2j * np.deg2rad(15)))
        * qt.basis(26, 0)
    )
    for angle in (0, 45, 90, 150):
        cs[-1].params["lo_phase_deg"] = angle
        a = qt.destroy(26) * np.exp(-1j * np.deg2rad(angle - 30))
        x = a + a.dag()
        cv = simulate(cs).multidof["cv"]
        det = cv["detectors"]["h"]
        assert det["mean"] == pytest.approx(np.sqrt(0.6) * qt.expect(x, psi), abs=1e-8)
        assert det["variance"] == pytest.approx(
            0.6 * qt.variance(x, psi) + 0.4 + 0.01, abs=1e-8
        )
        assert det["squeezing_db"] == pytest.approx(-10*np.log10(det["variance"]))
        ellipse = det["wigner_ellipse"]
        assert ellipse["semi_b"] ** 2 == pytest.approx(0.6 * np.exp(-2 * r) + 0.4)
        assert ellipse["angle_deg"] == pytest.approx(135)
        assert sum(det["histogram"]["counts"]) == 512
        assert (
            det["samples"] == simulate(cs).multidof["cv"]["detectors"]["h"]["samples"]
        )


def test_bs_vacuum_port_and_tmsv_covariance():
    cs = [
        optic("SQUEEZER", 1, 4, squeeze_mode="single", squeezing_db=6),
        optic("BS", 3, 4, reflectivity=0.25, transmission_loss=0.1),
        optic("HOMODYNE", 5, 4, id="t", quantum_efficiency=1, electronic_noise_db=None),
        optic("HOMODYNE", 3, 2, id="r", quantum_efficiency=1, electronic_noise_db=None),
    ]
    cv = simulate(cs).multidof["cv"]
    for key, eta in (("t", 0.675), ("r", 0.225)):
        assert cv["detectors"][key]["variance"] == pytest.approx(
            1 + eta * (10 ** (-0.6) - 1)
        )
    assert cv["covariance"][0][2] == pytest.approx(
        0.9 * np.sqrt(0.75 * 0.25) * (10 ** (-0.6) - 1)
    )
    b = build_preset("dof_cv_epr_squeezed")
    cv = QuantumOpticsEngine().simulate(b).multidof["cv"]
    r = 0.3 * np.log(10)
    assert cv["epr"] == pytest.approx(
        dict(
            duan_simon_raw=4 * np.exp(-2 * r),
            duan_simon_normalized=2 * np.exp(-2 * r),
            log_negativity=2 * r / np.log(2),
            reid_product=1 / np.cosh(2 * r) ** 2,
        )
    )
    samples = np.array([d["samples"] for d in cv["detectors"].values()])
    assert np.var(samples[0] - samples[1]) == pytest.approx(
        2 * np.exp(-2 * r), abs=0.05
    )
    assert epr_metrics(np.eye(4))["duan_simon_raw"] == 4
    assert squeezed_mzi_qfi(2, r)["qfi"] > squeezed_mzi_qfi(2, r)["sql"]
    with pytest.raises(ValueError, match="Heisenberg"):
        check_uncertainty(np.diag([0.5, 1]))


def test_phase_matched_coherent_and_squeezed_mzi_inputs():
    cs = [
        optic(
            "SQUEEZER", 1, 4, squeeze_mode="single", squeezing_db=0, displacement_im=2
        ),
        optic("SQUEEZER", 3, 6, squeeze_mode="single", emit_dir="N", squeezing_db=6),
        optic("BS", 3, 4, id="mix", transmission_loss=0),
    ]
    measured = simulate(cs).multidof["cv"]["differential_phase_qfi"]["mix"]
    assert measured == pytest.approx(squeezed_mzi_qfi(2, 0.3 * np.log(10)))
    cs[0] = source(1, 4, source_kind="wcs", mu=4, phase_deg=90)
    assert simulate(cs).multidof["cv"]["differential_phase_qfi"][
        "mix"
    ] == pytest.approx(measured)


@pytest.mark.parametrize("preset", list(MULTIDOF_PRESETS))
def test_preset_public_entry_and_layout(preset):
    bench = build_paper_bench(preset)
    obs = LiangGuangEnv().reset(preset_id=preset)
    assert obs.bench == bench.sanitized()
    sim = QuantumOpticsEngine().simulate(bench)
    assert sim.energy_conserved
    blueprint = dual_blueprint(bench)
    assert (
        blueprint["export_ok"]
        and blueprint["physical_layout_summary"]["physical_optics"]
    )
    sheet = compile_experiment_run_sheet(bench)
    assert sheet["export_ok"] and len(sheet["hardware"]) > 0
    assert sheet["installable"] == sheet["interface_and_calibration_ready"]
    protocol = bench.graph_metadata["protocol"]
    assert len(sheet["settings"]) == len(protocol["settings"])
    for setting in protocol["settings"]:
        trial = select_setting(bench, setting["id"])
        for nid, params in setting.get("device_params", {}).items():
            for key, value in params.items():
                assert trial.get_component(nid).params[key] == value


def test_studio_alignment_for_single_mode_pair_source():
    from liangguang.physics.dof_analysis import MultiExperiment, capabilities
    from liangguang.physics.manufacturability import diagnose_bench_manufacturability

    example = next(row for row in capabilities()["dofs"] if row["id"] == "photon_number")
    bench = MultiExperiment(**example["example_request"]).resolve()
    report = diagnose_bench_manufacturability(bench)
    assert report["summary"]["energy_conserved"]
    assert "s" not in report["tolerance_hotspots"]
