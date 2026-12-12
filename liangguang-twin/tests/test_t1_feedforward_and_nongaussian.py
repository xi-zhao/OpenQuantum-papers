"""Track 1 regression tests: Active Classical Feed-Forward & Non-Gaussian CV-DV Hybrid Photonics."""

from __future__ import annotations

import json
import math

import pytest
from fastapi.testclient import TestClient

from liangguang.api.server import create_app
from liangguang.core.types import BenchState, ComponentSpec, ComponentType
from liangguang.mcp_server import server as mcp_server
from liangguang.physics.engine import QuantumOpticsEngine
from liangguang.physics.feedforward import (
    simulate_entanglement_swapping_ff,
    simulate_mbqc_cluster_ff,
    simulate_teleportation_ff,
)
from liangguang.physics.layout import dual_blueprint
from liangguang.physics.multidof_presets import MULTIDOF_PRESETS
from liangguang.physics.nongaussian_cv import (
    simulate_photon_addition,
    simulate_photon_subtraction,
)
from liangguang.physics.run_sheet import compile_experiment_run_sheet, select_setting


@pytest.mark.parametrize("state", ["H", "V", "D", "A", "R", "L"])
def test_teleportation_six_cardinal_states_and_causal_latency(state: str):
    on_time = simulate_teleportation_ff(
        input_state=state,
        electronic_latency_ns=50.0,
        fiber_buffer_delay_ns=75.0,
    )
    assert on_time.causal_on_time is True
    assert on_time.unconditional_fidelity == pytest.approx(1.0, abs=1e-9)
    assert on_time.no_feedforward_fidelity == pytest.approx(0.5, abs=1e-9)
    assert on_time.cardinal_avg_fidelity == pytest.approx(1.0, abs=1e-9)
    assert on_time.beats_classical_limit is True
    assert len(on_time.branches) == 4
    assert sum(b.probability for b in on_time.branches) == pytest.approx(1.0, abs=1e-9)

    late = simulate_teleportation_ff(
        input_state=state,
        electronic_latency_ns=50.0,
        fiber_buffer_delay_ns=20.0,
    )
    assert late.causal_on_time is False
    assert late.timing_margin_ns == pytest.approx(-30.0)
    assert late.unconditional_fidelity == pytest.approx(0.5, abs=1e-9)
    assert late.beats_classical_limit is False


def test_teleportation_trigger_error_and_arbitrary_bloch_vector():
    bloch = [0.6, -0.48, 0.64]  # unit vector (0.36 + 0.2304 + 0.4096 = 1.0)
    ideal = simulate_teleportation_ff(input_bloch=bloch, fiber_buffer_delay_ns=80.0)
    assert ideal.unconditional_fidelity == pytest.approx(1.0, abs=1e-8)
    assert ideal.output_bloch == pytest.approx(bloch, abs=1e-7)

    noisy = simulate_teleportation_ff(
        input_bloch=bloch,
        fiber_buffer_delay_ns=80.0,
        switching_efficiency=0.9,
        trigger_error_prob=0.1,
    )
    assert 0.5 < noisy.unconditional_fidelity < 1.0
    assert noisy.unconditional_purity < 1.0


@pytest.mark.parametrize("bell", ["phi_plus", "phi_minus", "psi_plus", "psi_minus"])
def test_entanglement_swapping_unconditional_concurrence(bell: str):
    ok = simulate_entanglement_swapping_ff(
        bell_state=bell, electronic_latency_ns=50.0, fiber_buffer_delay_ns=75.0
    )
    assert ok.causal_on_time is True
    assert ok.unconditional_fidelity == pytest.approx(1.0, abs=1e-9)
    assert ok.unconditional_concurrence == pytest.approx(1.0, abs=1e-9)
    assert ok.no_feedforward_concurrence == pytest.approx(0.0, abs=1e-9)
    assert ok.beats_classical_limit is True

    late = simulate_entanglement_swapping_ff(
        bell_state=bell, electronic_latency_ns=50.0, fiber_buffer_delay_ns=15.0
    )
    assert late.causal_on_time is False
    assert late.unconditional_concurrence == pytest.approx(0.0, abs=1e-9)
    assert late.unconditional_fidelity == pytest.approx(0.25, abs=1e-9)


@pytest.mark.parametrize(
    "angles",
    [(30.0, 45.0, 60.0), (17.5, -42.0, 113.0), (0.0, 90.0, 45.0), (-25.0, 72.0, -15.0)],
)
def test_mbqc_4qubit_linear_cluster_eight_branches(angles: tuple[float, float, float]):
    res = simulate_mbqc_cluster_ff(
        angles_deg=angles, electronic_latency_ns=50.0, fiber_buffer_delay_ns=75.0
    )
    assert res.causal_on_time is True
    assert len(res.branches) == 8
    assert sum(b.probability for b in res.branches) == pytest.approx(1.0, abs=1e-9)
    assert res.unconditional_fidelity == pytest.approx(1.0, abs=1e-9)
    assert all(b.branch_fidelity == pytest.approx(1.0, abs=1e-9) for b in res.branches)

    late = simulate_mbqc_cluster_ff(
        angles_deg=angles, electronic_latency_ns=50.0, fiber_buffer_delay_ns=10.0
    )
    assert late.causal_on_time is False
    assert late.unconditional_fidelity < 0.75


def test_nongaussian_photon_subtraction_cat_and_50pct_loss_threshold():
    sub1 = simulate_photon_subtraction(
        squeezing_db=4.78, tap_reflectivity=0.05, subtract_photons=1, detector_mode="pnrd"
    )
    w0_exact = -1.0 / (2.0 * math.pi)
    assert sub1["wigner_origin"] == pytest.approx(w0_exact, abs=1e-5)
    assert sub1["wigner_negativity_volume"] > 0.15
    assert sub1["wigner_is_nonclassical"] is True
    assert sub1["cat_parity"] == "odd"
    assert sub1["best_cat_fidelity"] > 0.98
    assert sub1["numerical_converged"] is True
    assert sub1["tail_probability"] < 1e-6
    assert len(sub1["wigner_grid"]["axis"]) == 33
    assert len(sub1["wigner_grid"]["values"]) == 33

    # Exact 50% optical loss threshold kills Wigner negativity
    loss50 = simulate_photon_subtraction(
        squeezing_db=4.78, tap_reflectivity=0.05, subtract_photons=1, eta_out=0.50
    )
    assert loss50["wigner_origin"] == pytest.approx(0.0, abs=1e-5)
    assert loss50["wigner_negativity_volume"] < 1e-5
    assert loss50["wigner_is_nonclassical"] is False

    # Above 50% transmission (eta_out = 0.70) retains Wigner negativity
    loss30 = simulate_photon_subtraction(
        squeezing_db=4.78, tap_reflectivity=0.05, subtract_photons=1, eta_out=0.70
    )
    assert loss30["wigner_origin"] < -0.04
    assert loss30["wigner_is_nonclassical"] is True

    # 2-photon subtraction produces even cat with negative side lobes
    sub2 = simulate_photon_subtraction(
        squeezing_db=4.78, tap_reflectivity=0.05, subtract_photons=2, detector_mode="pnrd"
    )
    assert sub2["cat_parity"] == "even"
    assert sub2["wigner_origin"] > 0.15
    assert sub2["wigner_min"] < -0.05
    assert sub2["wigner_is_nonclassical"] is True
    assert sub2["best_cat_fidelity"] > 0.94


def test_nongaussian_photon_addition_and_pnrd_vs_threshold_degradation():
    add1 = simulate_photon_addition(
        input_kind="coherent", coherent_alpha=0.5, gain_g=0.10, add_photons=1
    )
    assert add1["wigner_min"] < -0.05
    assert add1["wigner_negativity_volume"] > 0.05
    assert add1["wigner_is_nonclassical"] is True
    assert add1["numerical_converged"] is True

    # Higher tap reflectivity + dark counts degrade threshold APD vs PNRD
    cmp_res = simulate_photon_subtraction(
        squeezing_db=5.5,
        tap_reflectivity=0.15,
        subtract_photons=1,
        detector_mode="pnrd",
        p_dark=0.005,
    )
    pnrd = cmp_res["pnrd_vs_threshold"]["pnrd"]
    thresh = cmp_res["pnrd_vs_threshold"]["threshold"]
    assert pnrd["wigner_origin"] < thresh["wigner_origin"]
    assert pnrd["best_cat_fidelity"] > thresh["best_cat_fidelity"]


def test_bench_auto_routing_for_nongaussian_and_feedforward_presets():
    engine = QuantumOpticsEngine()

    # Auto-routing SQUEEZER + BS + APD without raising Unsupported Gaussian component
    custom_ng = BenchState(
        width=12,
        height=6,
        components=[
            ComponentSpec(id="sq", type=ComponentType.SQUEEZER, x=1, y=3, params={"squeeze_mode": "single", "squeezing_db": 4.78}),
            ComponentSpec(id="bs", type=ComponentType.BS, x=4, y=3, params={"reflectivity": 0.05, "transmission_loss": 0.0}),
            ComponentSpec(id="apd", type=ComponentType.APD, x=4, y=1, params={"detector_mode": "pnrd", "herald_photons": 1, "quantum_efficiency": 1.0, "dark_count_hz": 0.0}),
            ComponentSpec(id="hd", type=ComponentType.HOMODYNE, x=7, y=3, params={"quantum_efficiency": 1.0}),
        ],
    )
    sim = engine.simulate(custom_ng, deterministic_counts=True)
    assert "nongaussian" in sim.active_dofs
    assert sim.multidof["nongaussian"]["wigner_origin"] < -0.15

    # All 3 new Track 1 presets: simulation, setting selection, dual blueprint & run sheet
    for pid in (
        "dof_teleportation_ff",
        "dof_entanglement_swapping_ff",
        "dof_nongaussian_cat_subtraction",
    ):
        bench = MULTIDOF_PRESETS[pid]["builder"]()
        bp = dual_blueprint(bench)
        sheet = compile_experiment_run_sheet(bench)
        assert bp["export_ok"] and sheet["export_ok"]
        assert sheet["topology_verified"] and sheet["mechanical_clearance_verified"]
        assert sheet["observables"] and sheet["protocol_tables"]

    # Verify late setting on teleportation preset collapses unconditional fidelity to 0.50
    tele = MULTIDOF_PRESETS["dof_teleportation_ff"]["builder"]()
    late_tele = select_setting(tele, "late_ff_D")
    late_sim = engine.simulate(late_tele, deterministic_counts=True)
    assert late_sim.multidof["feedforward"]["causal_on_time"] is False
    assert late_sim.multidof["feedforward"]["unconditional_fidelity"] == pytest.approx(0.5, abs=1e-9)


def test_track1_rest_api_and_mcp_tools(tmp_path):
    app = create_app(trajectory_dir=tmp_path / "trajs")
    client = TestClient(app)

    caps = client.get("/api/dof/capabilities")
    assert caps.status_code == 200
    body = caps.json()
    assert len(body["dofs"]) == 8
    assert {p["id"] for p in body["hybrid_protocols"]} == {"feedforward", "nongaussian_cv"}

    ff_resp = client.post(
        "/api/physics/feedforward",
        json={
            "protocol": "mbqc_cluster",
            "mbqc_angles_deg": [20.0, 35.0, 50.0],
            "electronic_latency_ns": 50.0,
            "fiber_buffer_delay_ns": 75.0,
        },
    )
    assert ff_resp.status_code == 200
    assert ff_resp.json()["unconditional_fidelity"] == pytest.approx(1.0, abs=1e-9)

    ng_resp = client.post(
        "/api/physics/nongaussian-cv",
        json={
            "operation": "photon_subtraction",
            "squeezing_db": 4.78,
            "tap_reflectivity": 0.05,
            "herald_photons": 1,
            "eta_out": 1.0,
        },
    )
    assert ng_resp.status_code == 200
    assert ng_resp.json()["wigner_origin"] < -0.15

    # Compact MCP tools
    mcp_ff = json.loads(
        mcp_server.simulate_feedforward_protocol(
            protocol="entanglement_swapping",
            electronic_latency_ns=50.0,
            fiber_buffer_delay_ns=75.0,
        )
    )
    assert mcp_ff["unconditional_concurrence"] == pytest.approx(1.0, abs=1e-9)

    mcp_ng = json.loads(
        mcp_server.simulate_nongaussian_cat(
            operation="photon_subtraction",
            squeezing_db=4.78,
            tap_reflectivity=0.05,
            eta_out=1.0,
        )
    )
    assert "wigner_grid" not in mcp_ng  # stripped for compact MCP token footprint
    assert mcp_ng["wigner_origin"] < -0.15
    assert mcp_ng["best_cat_fidelity"] > 0.98
