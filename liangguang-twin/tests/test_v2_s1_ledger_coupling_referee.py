"""Sprint S1 physical controls. Each comparison uses the emitted photon as its resource."""

import math

import numpy as np
import pytest
from pydantic import ValidationError

from liangguang.core.types import BenchState, ComponentSpec, ComponentType as T, Direction
from liangguang.discovery.inventory import (
    InventoryItem,
    audit_bench_against_inventory,
    default_assumed_lab_inventory,
    small_exhaustive_inventory,
)
from liangguang.discovery.ledger import build_photon_ledger
from liangguang.discovery.referee import (
    CachedPortOperatorEvaluator,
    evaluate_single_pass_phase_metrology,
    independent_port_matrix_audit,
)
from liangguang.physics.engine import QuantumOpticsEngine
from liangguang.physics.gaussian_3d import trace_3d_gaussian_bench
from liangguang.physics.jones import state_vector
from liangguang.physics.paper_templates import build_paper_bench
from liangguang.physics.presets import preset_quantum_walk_3step
from liangguang.physics.system_id import calibrate_bench_absolute_counts


def part(name, kind, x, y, **params):
    return ComponentSpec(id=name, type=kind, x=x, y=y, params=params)


def interferometer(*, split_only=False, coupled=False):
    components = [
        part("src", T.PPKTP, 0, 4, initial_coherence=1.0),
        part("bs", T.BS, 2, 4, transmission_loss=0.0),
    ]
    if split_only:
        components += [part("east", T.APD, 4, 4), part("north", T.APD, 2, 2)]
    else:
        components += [
            part("up", T.MIRROR, 2, 2, reflectivity=1.0),
            part("ref", T.MIRROR, 5, 4, reflectivity=1.0),
            part("join", T.BS, 5, 2, transmission_loss=0.0),
            part("east", T.APD, 7, 2),
            part("north", T.APD, 5, 0),
        ]
        if coupled:
            components += [part("fc_e", T.FC, 6, 2), part("fc_n", T.FC, 5, 1)]
    return BenchState(width=9, height=6, components=components)


def test_inventory_quantity_fixed_knobs_and_provenance():
    assert audit_bench_against_inventory(preset_quantum_walk_3step(), default_assumed_lab_inventory())["passed"]
    stock = small_exhaustive_inventory()
    plate = next(i for i in stock.items if i.component_type == T.HWP)
    assert all(i.provenance == "assumed" and i.source_note and i.unknown_fields for i in stock.items)
    with pytest.raises(ValidationError):
        InventoryItem.model_validate(plate.model_dump() | {"provenance": "estimated"})
    with pytest.raises(ValidationError):
        InventoryItem.model_validate({k: v for k, v in plate.model_dump().items() if k != "unknown_fields"})
    b = BenchState(components=[part("a", T.HWP, 1, 1, angle_deg=22.5), part("b", T.HWP, 1, 2, angle_deg=22.5)])
    assert "quantity" in str(audit_bench_against_inventory(b, stock)["violations"])
    for c in b.components:
        c.params.update(physical_id="plate1", inventory_item_id=plate.item_id)
    audit = audit_bench_against_inventory(b, stock)
    assert audit["passed"] and audit["usage"][plate.item_id] == ["plate1"]
    assert audit["shared_paths"]["plate1"] == ["a", "b"]
    b.components[0].params["angle_deg"] = 900.0
    assert "outside" in str(audit_bench_against_inventory(b, stock)["violations"])
    b.components = [part("ppbs", T.PBS, 1, 1, t_h=1.0, t_v=0.13)]
    assert "t_v" in str(audit_bench_against_inventory(b, stock)["violations"])


def test_absolute_qe_drop_and_reference_identifiability():
    bench = build_paper_bench("P02-Bian2015-SICPOVM")
    eng = QuantumOpticsEngine()
    bench.get_component("ppktp").params["pump_leakage_hz"] = 0.0
    dim = bench.model_copy(deep=True)
    for c in dim.components:
        if c.type == T.APD:
            c.params["quantum_efficiency"] = 0.0065
    ref = {"reference_counts": 50000, "reference_efficiency": 0.5, "exposure_s": 100.0}
    ledgers = [
        build_photon_ledger(b, eng, flux_reference=ref, integration_time_s=10000.0) for b in (bench, dim)
    ]
    bright, faint = ledgers
    for k, p in bright.ports.items():
        q = faint.ports[k]
        assert q.optical_arrival_prob == p.optical_arrival_prob
        assert q.expected_signal_rate_hz == pytest.approx(p.expected_signal_rate_hz / 100, rel=1e-13)
        assert q.expected_counts == q.deadtime_corrected_rate_hz * faint.exposure_s
    assert faint.total_detected_signal_prob == pytest.approx(bright.total_detected_signal_prob / 100, rel=1e-13)
    assert faint.calibrated_throughput == pytest.approx(bright.calibrated_throughput / 100, rel=1e-13)
    assert faint.unclicked_prob + faint.calibrated_throughput == pytest.approx(1.0)
    settings = [
        {
            "integration_time_s": faint.exposure_s,
            "measured_counts": {d: p.observed_counts for d, p in faint.ports.items()},
        }
    ]
    fit = calibrate_bench_absolute_counts(bench, settings, flux_reference=ref, fit_optics=False)
    assert fit["flux_efficiency_identifiable"]
    assert list(fit["absolute_qe"].values()) == pytest.approx([0.0065] * 4, rel=1e-3)
    missing = calibrate_bench_absolute_counts(bench, settings)
    assert not missing["flux_efficiency_identifiable"] and missing["absolute_qe"] is None
    unknown = build_photon_ledger(dim, eng)
    assert unknown.trial_model == "unknown_flux_poisson" and unknown.unclicked_prob is None


def test_gaussian_all_ports_and_local_offset():
    bench = preset_quantum_walk_3step()
    before = trace_3d_gaussian_bench(bench)
    bench.get_component("fc_2").hidden_params["offset_x_um"] = 8.0
    after = trace_3d_gaussian_bench(bench)
    left, right = ({p["component_id"]: p for p in r["couplings"]} for r in (before, after))
    assert left.keys() == right.keys() == {f"fc_{k}" for k in range(4)}
    for k in left:
        branches = left[k]["branches"]
        assert len({p["branch_id"] for p in branches}) == len(branches)
        assert all(p["wx_mm"] > 0 and p["eta_mode_overlap"] > 0 for p in branches)
        if k == "fc_2":
            assert right[k]["eta_total"] < 0.65 * left[k]["eta_total"]
        else:
            assert right[k]["eta_total"] == left[k]["eta_total"]
    assert max(abs(r["closure_residual"]) for r in (before, after)) < 1e-12


@pytest.mark.parametrize("offset,expected", [(0.0, (1.0, 0.0)), (1.0, (0.5, 0.5))])
def test_gaussian_interference_and_single_fiber_projection(offset, expected):
    bench = interferometer(coupled=True)
    bench.get_component("ref").params["stage_offset_mm"] = offset
    result = trace_3d_gaussian_bench(bench, initial_waist_um=500)
    for fc, prob, det in zip(("fc_e", "fc_n"), expected, ("east", "north")):
        row = next(r for r in result["couplings"] if r["component_id"] == fc)
        assert row["incident_prob"] == pytest.approx(prob, abs=1e-10)
        # Identical envelopes at both BS inputs; compare to one independently reported branch projection.
        assert result["apd_arrival_probs"][det] == pytest.approx(
            prob * row["branches"][0]["eta_total"], abs=1e-10
        )
    assert abs(result["closure_residual"]) < 1e-10
    assert result["truncated_branch_power"] == 0.0


@pytest.mark.parametrize(
    "mode,expected",
    [("bs", (0.5, 0.5)), ("blocked", (0.25, 0.25)), ("coherent", (1.0, 0.0)), ("delayed", (0.5, 0.5))],
)
def test_independent_matrix_limits(mode, expected):
    b = interferometer(split_only=mode == "bs")
    if mode == "delayed":
        b.get_component("ref").params["stage_offset_mm"] = 1.0
    audit = independent_port_matrix_audit(
        b, ["H", "D", "R"], blocked_incidence=("join", Direction.N) if mode == "blocked" else None
    )
    assert audit["passed"] and audit["max_probability_error"] < 1e-6
    for r in audit["states"]:
        assert [r["port_probs"][k] for k in ("east", "north")] == pytest.approx(expected, abs=1e-9)
        assert r["unclicked_prob"] + r["detected_signal_prob"] == pytest.approx(1.0)


def test_cache_matches_native_and_invalidates():
    b = build_paper_bench("P02-Bian2015-SICPOVM")
    plate = next(c for c in b.components if c.type == T.HWP)
    states = [[1, 0, 0], [0, 0.6, 0.8], [-0.2, 0.1, 0.4]]
    e = CachedPortOperatorEvaluator()

    def check():
        results = e.evaluate_batch(b, states, full_precision=True)
        public = e.evaluate_batch(b, states)
        for state, result, rounded in zip(states, results, public):
            native = b.model_copy(deep=True)
            native.get_component("ppktp").hidden_params["hidden_bloch"] = state
            for a in e.engine.simulate(native).apds:
                assert abs(rounded[a.detector_id] - a.exact_prob) < 1e-12
            for a in e.engine.simulate(native, full_precision=True).apds:
                assert abs(result[a.detector_id] - a.exact_prob) < 1e-12
        return results

    first = check()
    assert first == check() and e.cache_misses == 1
    plate.params["angle_deg"] += 8
    second = check()
    assert first != second and e.cache_misses == 2
    plate.hidden_params["zero_offset_deg"] = -3.0
    assert check() != second and e.cache_misses == 3
    b.graph_metadata["calibration_version"] = "new"
    check()
    assert e.cache_misses == 4


def test_single_pass_postselection_counterexample():
    baseline = evaluate_single_pass_phase_metrology(math.pi / 2)
    assert abs(baseline["full_event_cfi_per_incident_photon"] - 1) < 1e-6
    ket = state_vector("D")
    # Attenuate D by amplitude 0.1, leave its orthogonal derivative untouched.
    filt = np.eye(2) - 0.9 * np.outer(ket, ket.conj())
    effects = {k: filt @ np.outer(state_vector(k), state_vector(k).conj()) @ filt for k in ("R", "L")}
    answer = evaluate_single_pass_phase_metrology(0.0, effects=effects, reported_metric="postselected_cfi")
    assert answer["success_prob"] == pytest.approx(0.01)
    assert answer["postselected_cfi"] == pytest.approx(100.0)
    assert answer["postselection_cheat_detected"] and not answer["accepted"]
    for theta in np.linspace(-2, 2, 51):
        r = evaluate_single_pass_phase_metrology(theta, effects=effects)
        assert r["full_event_cfi_per_incident_photon"] <= 1 + 1e-9
        assert r["accepted"]


def test_joint_absolute_waveplate_and_apd_calibration():
    b = BenchState(
        components=[
            part("src", T.PPKTP, 0, 2, pump_leakage_hz=0.0),
            part("plate", T.QWP, 1, 2),
            part("split", T.BD, 2, 2),
            part("h", T.APD, 3, 2),
            part("v", T.APD, 3, 3),
        ]
    )
    eng = QuantumOpticsEngine()
    truth = b.model_copy(deep=True)
    truth.get_component("plate").hidden_params.update(zero_offset_deg=1.2, retardance_err_deg=-2.0)
    for d, qe in [("h", 0.37), ("v", 0.56)]:
        truth.get_component(d).params["quantum_efficiency"] = qe
    settings = []
    for angle, pol in [(0.0, "D"), (10.0, "R"), (22.0, "V"), (57.0, "D"), (73.0, "L")]:
        truth.get_component("plate").params["angle_deg"] = angle
        truth.get_component("src").params["initial_pol"] = pol
        forward = build_photon_ledger(truth, eng, flux_reference=20000.0, integration_time_s=100.0)
        settings.append(
            {
                "overrides": {"plate": {"angle_deg": angle}, "src": {"initial_pol": pol}},
                "integration_time_s": 100.0,
                "measured_counts": {d: p.observed_counts for d, p in forward.ports.items()},
            }
        )
    # This geometry measures orthogonal BD output rails separately. BD phase is
    # invisible and its insertion loss is confounded with both detector QEs.
    result = calibrate_bench_absolute_counts(
        b, settings, flux_reference=20000.0, fixed_params=["split.phase_fault_deg", "split.transmission_scale"]
    )
    assert result["flux_efficiency_identifiable"]
    assert result["absolute_qe"] == pytest.approx({"h": 0.37, "v": 0.56}, abs=1e-5)
    assert result["fitted_parameters"]["plate.zero_offset_deg"] == pytest.approx(1.2, abs=0.001)
    assert result["fitted_parameters"]["plate.retardance_err_deg"] == pytest.approx(-2.0, abs=0.001)
    ambiguous = calibrate_bench_absolute_counts(b, settings, flux_reference=20000.0)
    assert not ambiguous["flux_efficiency_identifiable"]
    assert ambiguous["absolute_qe"] == {"h": None, "v": None}


def test_gaussian_ppbs_truncation_and_absolute_readout():
    b = interferometer(split_only=True)
    b.get_component("src").params.update(initial_pol="D", pump_leakage_hz=0.0)
    splitter = b.get_component("bs")
    splitter.type = T.PBS
    splitter.params = dict(t_h=0.9, t_v=0.3, transmission=1.0)
    report = trace_3d_gaussian_bench(b, initial_waist_um=500)
    assert report["apd_arrival_probs"] == pytest.approx({"east": 0.6, "north": 0.4}, abs=1e-9)
    cut = trace_3d_gaussian_bench(b, max_depth=1, initial_waist_um=500)
    assert cut["truncated_branch_power"] == pytest.approx(1.0, abs=1e-9)
    assert abs(cut["closure_residual"]) < 1e-9
    b = preset_quantum_walk_3step()
    before = build_photon_ledger(b, QuantumOpticsEngine(), optical_model="gaussian_3d", flux_reference=1200.0)
    b.get_component("fc_2").hidden_params["offset_x_um"] = 8.0
    after = build_photon_ledger(b, QuantumOpticsEngine(), optical_model="gaussian_3d", flux_reference=1200.0)
    assert (
        0 < after.ports["apd_2"].expected_signal_rate_hz < 0.65 * before.ports["apd_2"].expected_signal_rate_hz
    )
    for k in ("apd_0", "apd_1", "apd_3"):
        assert after.ports[k].expected_counts == before.ports[k].expected_counts


@pytest.mark.parametrize("theta", [0.0, 1e-7, math.pi - 1e-8])
def test_phase_information_near_dark_port(theta):
    result = evaluate_single_pass_phase_metrology(theta)
    assert result["full_event_cfi_per_incident_photon"] == pytest.approx(1.0, abs=1e-9)
    assert result["accepted"]


def test_cfi_resolved_and_merged_failure_readouts():
    effects = {
        k: w * np.outer(state_vector(k), state_vector(k).conj())
        for k, w in (("D", 0.45), ("A", 0.45), ("R", 0.35), ("L", 0.35))
    }
    theta = 0.45
    result = evaluate_single_pass_phase_metrology(theta, effects=effects, success_ports=["D", "R"])
    merged = evaluate_single_pass_phase_metrology(
        theta, effects=effects, success_ports=["D", "R"], resolve_failures=False
    )
    failure = evaluate_single_pass_phase_metrology(theta, effects=effects, success_ports=["A", "L"])
    ps, pf = result["success_prob"], failure["success_prob"]
    ds = (-0.45 * math.sin(theta) + 0.35 * math.cos(theta)) / 2
    # These are three observable groups: success, resolved failure clicks, no click.
    expected = ps * result["postselected_cfi"] + pf * failure["postselected_cfi"] + ds**2 * (1 / ps + 1 / pf)
    assert expected == pytest.approx(result["full_event_cfi_per_incident_photon"])
    assert merged["full_event_cfi_per_incident_photon"] == pytest.approx(
        expected - pf * failure["postselected_cfi"]
    )


def test_known_trial_budget_and_background_free_counts():
    b = interferometer(split_only=True)
    b.get_component("src").params["pump_leakage_hz"] = 0.0
    for cid in ("east", "north"):
        b.get_component(cid).params.update(quantum_efficiency=1.0, dark_count_hz=0.0, dead_time_ns=0.0)
    for deterministic in (True, False):
        ledger = build_photon_ledger(
            b,
            QuantumOpticsEngine(),
            incident_trials=37,
            integration_time_s=2.0,
            deterministic_counts=deterministic,
        )
        assert ledger.trial_model == "known_incident_trials" and ledger.incident_flux_hz == 18.5
        assert ledger.unclicked_prob == pytest.approx(0.0, abs=1e-14)
        assert sum(p.observed_counts for p in ledger.ports.values()) == 37


def test_independent_cutoff_energy():
    audit = independent_port_matrix_audit(
        interferometer(split_only=True), ["R"], engine=QuantumOpticsEngine(max_hops=2)
    )
    assert audit["passed"]
    row = audit["states"][0]
    assert row["optical_accounting"]["truncated_prob"] == pytest.approx(1.0)
    assert row["unclicked_prob"] == pytest.approx(1.0)


def test_transverse_distinguishability_at_bare_detectors():
    b = interferometer()
    b.get_component("ref").params["tip_tilt_mrad"] = 1.5
    result = trace_3d_gaussian_bench(b, initial_waist_um=500)
    p = result["apd_arrival_probs"]
    # A relative 3 mrad optical deflection resolves the paths inside each
    # detector aperture despite identical optical lengths and polarization.
    assert abs(p["east"] - p["north"]) < 1e-6
    assert sum(p.values()) + result["optical_loss_prob"] == pytest.approx(1.0, abs=1e-10)
