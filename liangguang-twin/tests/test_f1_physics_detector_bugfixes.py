"""Counterexamples from the 3.0.0 physics audit."""

from math import erf, log, sqrt

import pytest

from liangguang.core.types import BenchState
from liangguang.env.exploration_multidof import measure, template
from liangguang.physics.bench_examples import hom_bench
from liangguang.physics.engine import QuantumOpticsEngine
from liangguang.physics.gaussian_3d import trace_3d_gaussian_bench
from liangguang.physics.layout import dual_blueprint
from liangguang.physics.multidof_presets import MULTIDOF_PRESETS, optic, source, cglmp
from liangguang.physics.multiphoton_bench import compile_bench_to_perceval, simulate_multiphoton_bench
from liangguang.physics.run_sheet import compile_experiment_run_sheet
from liangguang.validation.level2_recent_papers import multidof_paper_checks


def sim(b, seed=None, **kwargs):
    return QuantumOpticsEngine().simulate(
        b, seed=seed or 42, deterministic_counts=seed is None, full_precision=True, **kwargs
    )


@pytest.mark.parametrize(
    "stage,piezo,coherence,filters",
    [(0, 0, 1, False), (1, 0, 1, False), (0.012, 55, 0.4, False), (0.011, 222, 0.74, True)],
)
def test_translation_preserves_gram(stage, piezo, coherence, filters):
    cs = [
        source(0, 6, initial_coherence=coherence, coherence_length_um=100),
        optic("BS", 2, 6, transmission_loss=0),
        optic("MIRROR", 6, 6, reflectivity=1, stage_offset_mm=stage, piezo_nm=piezo),
        optic("MIRROR", 2, 2, reflectivity=1),
        optic("BS", 6, 2, transmission_loss=0),
        optic("APD", 7, 2, id="bright"),
        optic("APD", 6, 1, id="dark"),
    ]
    if filters:
        cs.extend([optic("IF", 4, 6, fwhm_nm=1), optic("IF", 2, 4, fwhm_nm=2)])
    b = BenchState(components=cs)
    planar = {a.detector_id: a.exact_prob for a in sim(b).apds}
    if stage in (0, 1):
        assert planar["bright"] == pytest.approx(1 - stage / 2, abs=1e-10)
    for height in [-1, 1]:
        for c in b.components:
            c.z = height
        raised = sim(b)
        assert {a.detector_id: a.exact_prob for a in raised.apds} == pytest.approx(planar, abs=1e-8)
        assert raised.energy_conserved


def hom():
    b = hom_bench()
    b.graph_metadata["oam_reflection_parity"] = False
    for c in b.components:
        if c.type.value == "MIRROR":
            c.params["reflectivity"] = 1
        if c.type.value == "IF":
            c.params["peak_transmission"] = 1
        if c.type.value == "BS":
            c.params["transmission_loss"] = 0
        if c.type.value == "APD":
            c.params.update(quantum_efficiency=1, dark_count_hz=0, dead_time_ns=0)
    return b


@pytest.mark.parametrize(
    "idler,labeled",
    [
        ({}, False),
        ({"pol": "V"}, False),
        ({"l": 1}, False),
        ({"p": 1}, False),
        ({"f": 1}, False),
        ({"t": 1}, False),
        ({}, True),
    ],
)
def test_exchange_and_double_occupation(idler, labeled):
    b = hom()
    b.components[0].params.update(
        input_terms=[dict(signal={}, idler=idler)], distinguishable_arms=labeled
    )
    r = sim(b)
    split = 0.5 if idler or labeled else 0.0
    assert sum(c.exact_prob for c in r.coincidences) == pytest.approx(1, abs=1e-12)
    assert sum(c.exact_prob for c in r.coincidences if c.apd_a != c.apd_b) == pytest.approx(
        split, abs=1e-12
    )
    for a in r.apds:
        assert a.photon_number_probs == pytest.approx(
            {0: (1 - split) / 2, 1: split, 2: (1 - split) / 2}, abs=1e-12
        )
    prov = r.multidof["provenance"]
    assert prov["input_photons"] == 2
    assert prov["distinguishability_model"] == (
        "disjoint_arm_labeled" if labeled else "indistinguishable_bosonic"
    )


def test_exchange_complex_ensemble_and_loss():
    b = hom()
    hv = dict(signal={"pol": "H"}, idler={"pol": "V"})
    vh = dict(signal={"pol": "V"}, idler={"pol": "H"})
    b.components[0].params["input_ensemble"] = [
        dict(weight=w, terms=[hv, vh | {"amplitude": [s, 0]}]) for w, s in [(1, 1), (3, -1)]
    ]
    b.get_component("stage").params["reflectivity"] = 0.4
    r = sim(b)
    assert sum(c.exact_prob for c in r.coincidences) == pytest.approx(0.4)
    assert sum(c.exact_prob for c in r.coincidences if c.apd_a != c.apd_b) == pytest.approx(0.3)


def test_perceval_spp_and_rejected_projections():
    b = hom()

    def split():
        return simulate_multiphoton_bench(b)["metrics"]["coincidence_probability"]

    assert split() == pytest.approx(0, abs=1e-12)
    b.components.append(
        optic("SLM", 3, 1, mode="spp", delta_l=1, transmission=1, diffraction_efficiency=1)
    )
    assert split() == pytest.approx(0.5, abs=1e-10)
    for k, expected in enumerate([0.276448208, 0.019848088, 0.037037037]):
        b = BenchState(components=cglmp(0, 0, k, 0))
        assert sim(b).coincidences[0].exact_prob == pytest.approx(expected, abs=1e-8)
        with pytest.raises(ValueError, match="s .*oam_entangled_d"):
            compile_bench_to_perceval(b)


@pytest.mark.parametrize(
    "key,value",
    [
        ("time_bin_state", "franson_pair"),
        ("freq_bin_state", "comb"),
        ("input_terms", []),
        ("input_ensemble", []),
    ],
)
def test_perceval_rejects_uncompiled_sources(key, value):
    b = hom()
    b.components[0].params[key] = value
    with pytest.raises(ValueError, match=f"pair .*{key}"):
        compile_bench_to_perceval(b)


@pytest.mark.parametrize(
    "kind",
    ["SLM", "QPLATE", "DOVE", "OAM_SORTER", "EOM", "PULSE_SHAPER", "WDM", "BD", "SQUEEZER", "HOMODYNE"],
)
def test_perceval_rejects_uncompiled_optics(kind):
    b = hom()
    b.components.append(optic(kind, 3, 1, id="unsupported1", mode="hologram"))
    with pytest.raises(ValueError, match=f"unsupported1.*{kind}"):
        compile_bench_to_perceval(b)


@pytest.mark.parametrize("cutoff", [1, 10])
def test_convergence_required_for_export(cutoff):
    b = MULTIDOF_PRESETS["dof_qfp_freq_hadamard"]["builder"]()
    for c in b.components:
        if c.type.value == "EOM":
            c.params["freq_cutoff"] = cutoff
    trace = {}
    r = sim(b, path_trace=trace)
    prov = r.multidof["provenance"]
    good = cutoff == 10
    trunc = prov["numerical_truncation_prob"]
    assert trunc == r.port_accounting["truncated_prob"]
    assert r.port_accounting["absorption_loss_prob"] == 0
    if good:
        assert trunc < 1e-10
    else:
        assert trunc == pytest.approx(0.06889585738)
        assert any("unconverged" in w for w in r.warnings)
    assert prov["numerical_converged"] == r.energy_conserved == good
    assert trace["truncated"] != good
    sheet = compile_experiment_run_sheet(b)
    assert sheet["export_ok"] == dual_blueprint(b)["export_ok"] == good
    assert not sheet["installable"]  # RF interfaces still require review.


def franson(jitter=0, dead=0):
    b = MULTIDOF_PRESETS["dof_franson_time_bin"]["builder"]()
    b.components[0].params.update(pair_rate_hz=2e8, pump_power_mw=10)
    for c in b.components:
        if c.type.value == "APD":
            c.params.update(
                time_gate_bin=1,
                time_jitter_ps=jitter,
                dead_time_ns=dead,
                dark_count_hz=0,
                quantum_efficiency=1,
            )
    return b


def test_joint_live_time_and_sampling():
    b = franson(dead=50)
    r = sim(b)
    e = r.coincidences[0]
    assert e.true_rate_hz == pytest.approx(25e6 / 3.5**2)
    assert e.accidental_rate_hz == pytest.approx((50e6 / 3.5) ** 2 * 3e-9)
    for seed in (None, 1, 4, 9, 73):
        for rate in (2e8, 5):
            b.components[0].params["pair_rate_hz"] = rate
            r = sim(b, seed)
            apds = {a.detector_id: a for a in r.apds}
            for e in r.coincidences:
                a, c = apds[e.apd_a], apds[e.apd_b]
                assert e.true_rate_hz <= min(a.total_rate_hz, c.total_rate_hz)
                assert e.counts == sum(e.delta_t_counts.values()) <= min(a.counts, c.counts)


def test_clock_shift_and_jitter():
    ideal = sim(franson()).coincidences[0]
    blurred = sim(franson(jitter=4000)).coincidences[0]
    assert ideal.exact_prob == blurred.exact_prob == pytest.approx(0.125)
    assert 0 < blurred.counts < ideal.counts / 4
    b = franson()
    next(c for c in b.components if c.type.value == "DELAY_LINE").params["delay_ps"] = 9700
    assert sim(b).coincidences[0].exact_prob == pytest.approx(0.0625)
    sheet = compile_experiment_run_sheet(b)
    assert not sheet["installable"]
    assert sheet["settings"][0]["delta_opl_um"] == pytest.approx(8700 * 299.792458)


def test_integrated_gaussian_gate():
    b = BenchState(
        components=[
            source(),
            optic("APD", 1, time_gate_bin=0, gate_width_ps=200, time_jitter_ps=350, quantum_efficiency=1),
        ]
    )
    assert sim(b).apds[0].photon_number_probs[1] == pytest.approx(erf(200 * sqrt(log(2)) / 350))


@pytest.mark.parametrize("family", ["franson", "hyper_bsm", "qfp", "oam_parity", "walk_3d"])
def test_zero_qe_in_engine_and_agent(family):
    b = template(family)
    for c in b.components:
        if c.type.value == "APD":
            c.params.update(quantum_efficiency=0, dark_count_hz=0)
    r = sim(b, 3)
    assert not any(a.counts for a in r.apds)
    assert not any(c.counts for c in r.coincidences)
    shot = measure(b, 20000, 7, 11)
    assert shot["counts"]["uncollected"] == shot["event_trials"]


@pytest.mark.parametrize("mode", ["threshold", "pnrd"])
def test_number_readout_after_qe(mode):
    b = BenchState(
        components=[source(initial_l=1), optic("APD", 1, detector_mode=mode, quantum_efficiency=0.2)]
    )
    r = sim(b)
    assert r.apds[0].photon_number_probs == pytest.approx({0: 0.8, 1: 0.2})
    assert "QE" in r.multidof["readout_semantics"]["photon_number_probs"]


def test_gaussian_layer_order_and_vertical_walk():
    b = BenchState(components=[source(), optic("APD", 2, id="low"), optic("APD", 2, id="high", z=1)])
    for _ in range(2):
        assert trace_3d_gaussian_bench(b)["apd_arrival_probs"] == {"low": 1.0}
        b.components.reverse()
    walk = template("walk_3d")
    assert len(trace_3d_gaussian_bench(walk)["apd_arrival_probs"]) == 9


def test_published_controls():
    rows = multidof_paper_checks(QuantumOpticsEngine())
    assert len(rows) == 4
    assert all(row["passed"] for row in rows)


def test_mounted_pair_and_merged_tmsv_denominators():
    b = hom()
    r = sim(b)
    assert sum(c.exact_prob for c in r.coincidences if c.apd_a != c.apd_b) == pytest.approx(0, abs=1e-12)
    b.components[0].params.update(source_kind="tmsv", p=0.02, input_terms=[dict(signal={}, idler={})])
    r = sim(b)
    assert r.coincidences[0].exact_prob == pytest.approx((1 - sqrt(0.98)) ** 2)
    assert r.multidof["provenance"]["readout_denominator"] == "pulse"
    assert "per pulse" in r.multidof["readout_semantics"]["coincidence_exact_prob"]


def test_disjoint_tmsv_default_dead_time():
    b = BenchState(
        components=[
            source(1, 1, source_kind="tmsv", p=0.26, pulse_rate_hz=10000),
            optic("APD", 4, 1, id="a", quantum_efficiency=0.6, dead_time_ns=0),
            optic("APD", 1, 4, id="b", quantum_efficiency=0.55),
        ]
    )
    r = sim(b)
    entry = r.coincidences[0]
    raw = r.multidof["observed_coincidences"]["a,b"]["gated_true_rate_hz"]
    expected = 10000 * (
        1 - 0.74 / (1 - 0.26 * 0.4) - 0.74 / (1 - 0.26 * 0.45) + 0.74 / (1 - 0.26 * 0.4 * 0.45)
    )
    assert raw == pytest.approx(expected)
    assert entry.true_rate_hz == pytest.approx(expected / (1 + (r.apds[1].signal_rate_hz + 150) * 50e-9))
    assert entry.true_rate_hz < raw


def test_held_out_degradation_fails_even_when_fit_converges(monkeypatch):
    from liangguang.physics import published_source_data as data
    from liangguang.validation.level3_sim2real import _eval_s3_6_source_data

    hold = dict(
        uncalibrated_tvd=0.02,
        calibrated_tvd=0.03,
        uncalibrated_chi2_per_dof=1.0,
        calibrated_chi2_per_dof=2.0,
        curves=[dict(calibrated=dict(tvd=0.03))],
    )
    monkeypatch.setattr(
        data,
        "calibrate_against_xue2020_published_exp",
        lambda: dict(holdout=hold, doi="fixture", converged=True),
    )
    monkeypatch.setattr(
        data,
        "evaluate_xue2020_source_data",
        lambda engine: dict(
            panels={"fig3" + k: dict(max_abs_sim_error=0.0, bhattacharyya=1.0) for k in "bdfh"}
        ),
    )
    row = _eval_s3_6_source_data(QuantumOpticsEngine())
    assert row["calibrated_holdout_tvd"] > row["uncalibrated_holdout_tvd"]
    assert not row["passed"]


def test_slm_realigns_reflected_oam():
    b = hom()
    b.graph_metadata["oam_reflection_parity"] = True
    b.components[0].params["idler_l"] = 1
    b.components.append(
        optic("SLM", 3, 1, mode="spp", delta_l=-1, transmission=1, diffraction_efficiency=1)
    )
    assert simulate_multiphoton_bench(b)["metrics"]["coincidence_probability"] == pytest.approx(
        0, abs=1e-12
    )
    assert sum(e.exact_prob for e in sim(b).coincidences if e.apd_a != e.apd_b) == pytest.approx(
        0, abs=1e-12
    )
