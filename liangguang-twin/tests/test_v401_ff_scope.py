from __future__ import annotations

import pytest

from liangguang.core.types import Direction
from liangguang.physics.engine import QuantumOpticsEngine
from liangguang.physics.feedforward import simulate_mbqc_cluster_ff, simulate_teleportation_ff
from liangguang.physics.hardware_specs import build_wiring_manifest
from liangguang.physics.multidof_presets import MULTIDOF_PRESETS, optic
from liangguang.physics.run_sheet import compile_experiment_run_sheet


def _fresh(key: str):
    return MULTIDOF_PRESETS[key]["builder"]()


@pytest.mark.parametrize(
    ("preset_key", "prefix", "fold_id", "mod_id", "buf_id"),
    [
        ("dof_teleportation_ff", "bsm", "bob_fold", "ff_mod", "ff_buffer"),
        ("dof_entanglement_swapping_ff", "swap", "swap_fold", "swap_eom", "swap_buffer"),
    ],
)
@pytest.mark.parametrize(
    "fault",
    [
        "no_source",
        "separable",
        "no_pbs",
        "no_hwp",
        "rot0",
        "rot45",
        "no_mirror",
        "block_hwp",
        "qe0",
        "no_triggers",
        "bad_trigger_id",
        "no_mod",
        "no_buf",
    ],
)
def test_broken_feedforward_bench_cannot_report_unit_fidelity(
    preset_key: str,
    prefix: str,
    fold_id: str,
    mod_id: str,
    buf_id: str,
    fault: str,
):
    bench = _fresh(preset_key)
    meta = bench.graph_metadata["feedforward"]
    blocked = None

    if fault == "no_source":
        bench.components = [c for c in bench.components if c.type.value != "PPKTP"]
    elif fault == "separable":
        bench.get_component("s").params["entangled_state"] = "separable"
    elif fault == "no_pbs":
        bench.components = [c for c in bench.components if c.id != f"{prefix}_pbs"]
    elif fault == "no_hwp":
        bench.components = [c for c in bench.components if c.id != f"{prefix}_hwp"]
    elif fault == "rot0":
        bench.get_component(f"{prefix}_hwp").params["angle_deg"] = 0.0
    elif fault == "rot45":
        bench.get_component(f"{prefix}_hwp").params["angle_deg"] = 45.0
    elif fault == "no_mirror":
        bench.components = [c for c in bench.components if c.id != fold_id]
    elif fault == "block_hwp":
        blocked = (f"{prefix}_hwp", Direction("E"))
    elif fault == "qe0":
        for det_id in meta["trigger_detectors"]:
            bench.get_component(det_id).params["quantum_efficiency"] = 0.0
    elif fault == "no_triggers":
        bench.components = [c for c in bench.components if c.id not in meta["trigger_detectors"]]
    elif fault == "bad_trigger_id":
        meta["trigger_detectors"] = ["DNE"]
    elif fault == "no_mod":
        bench.components = [c for c in bench.components if c.id != mod_id]
    elif fault == "no_buf":
        bench.components = [c for c in bench.components if c.id != buf_id]

    sim = QuantumOpticsEngine().simulate(
        bench, deterministic_counts=True, full_precision=True, blocked_incidence=blocked
    )
    ff = sim.multidof["feedforward"]

    assert ff["bench_ready"] is False
    assert ff["bench_diagnostics"]
    assert ff["unconditional_fidelity"] <= 0.5 + 1e-9
    assert ff["beats_classical_limit"] is False
    if preset_key == "dof_entanglement_swapping_ff":
        assert (ff["unconditional_concurrence"] or 0.0) <= 1e-9
        if fault in ("no_source", "separable", "no_mirror", "block_hwp", "qe0", "no_triggers"):
            assert sim.concurrence <= 1e-9
    if fault in ("no_source", "no_mirror", "block_hwp", "qe0", "no_triggers", "bad_trigger_id"):
        assert ff["unconditional_success_prob"] == pytest.approx(0.0, abs=1e-9)
        assert ff["unconditional_fidelity"] == pytest.approx(0.0, abs=1e-9)
    if fault == "no_buf":
        assert ff["causal_on_time"] is False


@pytest.mark.parametrize(
    ("preset_key", "mod_id", "expected_f"),
    [
        ("dof_teleportation_ff", "ff_mod", 0.5),
        ("dof_entanglement_swapping_ff", "swap_eom", 0.25),
    ],
)
def test_explicit_identity_outcome_actions_are_actually_executed(
    preset_key: str, mod_id: str, expected_f: float
):
    bench = _fresh(preset_key)
    bench.graph_metadata["feedforward"]["outcome_actions"] = {
        o: {mod_id: {"pauli": "I"}} for o in ("Phi+", "Phi-", "Psi+", "Psi-")
    }
    sim = QuantumOpticsEngine().simulate(bench, deterministic_counts=True, full_precision=True)
    ff = sim.multidof["feedforward"]
    assert ff["unconditional_fidelity"] == pytest.approx(expected_f, abs=1e-9)
    assert all(b["correction_label"] == "I" for b in ff["branches"])
    if preset_key == "dof_entanglement_swapping_ff":
        assert ff["unconditional_concurrence"] == pytest.approx(0.0, abs=1e-9)


def test_unrelated_delay_line_does_not_override_active_buffer():
    bench = _fresh("dof_teleportation_ff")
    bench.components.append(optic("DELAY_LINE", 12, 8, id="unrelated_delay", delay_ns=1.0))
    sim = QuantumOpticsEngine().simulate(bench, deterministic_counts=True, full_precision=True)
    ff = sim.multidof["feedforward"]
    assert ff["resolved_buffer_id"] == "ff_buffer"
    assert ff["timing_margin_ns"] == pytest.approx(25.0)
    assert ff["causal_on_time"] is True
    assert ff["unconditional_fidelity"] == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize(
    ("preset_key", "comp_id", "bad_params"),
    [
        ("dof_teleportation_ff", "ff_mod", {"switching_efficiency": 1.4}),
        ("dof_teleportation_ff", "ff_mod", {"trigger_error_prob": 1.4}),
        ("dof_teleportation_ff", "ff_buffer", {"buffer_loss_db": -3.0}),
        ("dof_entanglement_swapping_ff", "swap_eom", {"switching_efficiency": 1.4}),
        ("dof_entanglement_swapping_ff", "swap_buffer", {"buffer_loss_db": -3.0}),
    ],
)
def test_out_of_bounds_component_overrides_are_rejected(
    preset_key: str, comp_id: str, bad_params: dict
):
    bench = _fresh(preset_key)
    bench.get_component(comp_id).params.update(bad_params)
    with pytest.raises(ValueError):
        QuantumOpticsEngine().simulate(bench, deterministic_counts=True)


def test_custom_protocol_does_not_silently_fallback_to_teleportation():
    bench = _fresh("dof_entanglement_swapping_ff")
    bench.graph_metadata["feedforward"]["protocol"] = "custom"
    with pytest.raises(ValueError, match="custom"):
        QuantumOpticsEngine().simulate(bench, deterministic_counts=True)


def test_swapping_ideal_protocol_does_not_overwrite_top_level_bench_concurrence():
    bench = _fresh("dof_entanglement_swapping_ff")
    sim = QuantumOpticsEngine().simulate(bench, deterministic_counts=True, full_precision=True)
    ff = sim.multidof["feedforward"]
    assert ff["evaluation_scope"] == "bench_gated_protocol"
    assert ff["ideal_protocol"]["unconditional_concurrence"] == pytest.approx(1.0, abs=1e-9)
    assert sim.bell_fidelity_phi_plus != pytest.approx(1.0, abs=1e-3)


def test_edited_timing_syncs_arrival_bounds_wiring_manifest_and_run_sheet():
    bench = _fresh("dof_teleportation_ff")
    bench.get_component("ff_buffer").params["delay_ns"] = 20.0
    bench.get_component("ff_mod").params["electronic_latency_ns"] = 80.0

    sim = QuantumOpticsEngine().simulate(bench, deterministic_counts=True, full_precision=True)
    ff = sim.multidof["feedforward"]
    assert ff["timing_margin_ns"] == pytest.approx(-60.0)
    assert ff["causal_on_time"] is False

    bob_arrivals = [
        row["min_ps"]
        for row in sim.multidof["arrival_delay_bounds_ps"]
        if row["detector_id"] in ("bob_h", "bob_v")
    ]
    assert bob_arrivals and min(bob_arrivals) > 20_000.0

    wiring = build_wiring_manifest(bench)
    link = wiring["feedforward_trigger_links"][0]
    assert "-60.0 ns" in link["timing_budget"]
    assert "20.0 ns" in link["timing_budget"]
    assert "80.0 ns" in link["timing_budget"]

    sheet = compile_experiment_run_sheet(bench)
    assert sheet["export_ok"] is True
    for row in sheet["settings"]:
        assert "wiring_timing_margin_ns" in row

    bench.components = [c for c in bench.components if c.id != "ff_mod"]
    wiring_missing = build_wiring_manifest(bench)
    link_missing = wiring_missing["feedforward_trigger_links"][0]
    assert "ff_mod" not in link_missing["to_modulators"]
    assert "ff_mod" in link_missing["missing_modulators"]


def test_mbqc_per_stage_causality_and_zero_switching_actions():
    partial = simulate_mbqc_cluster_ff(
        angles_deg=(30.0, 45.0, 60.0),
        electronic_latency_ns=50.0,
        stage_buffer_delays_ns=(75.0, 20.0, 75.0),
    )
    assert partial.causal_on_time is False
    assert partial.stage_causal_margins_ns == [25.0, -30.0, 25.0]
    assert partial.unconditional_fidelity < 1.0 - 1e-3

    zero_sw = simulate_teleportation_ff(switching_efficiency=0.0)
    assert zero_sw.unconditional_fidelity == pytest.approx(0.5, abs=1e-9)
    assert all(b.applied_actions == {} for b in zero_sw.branches)
    assert all(b.correction_label.startswith("UNSWITCHED(") for b in zero_sw.branches)
