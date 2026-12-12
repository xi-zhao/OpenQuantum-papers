"""Track 2 regression tests: LG Gouy phase vs LightPipes, Fresnel Mirror/Dove shifts, 23-device hardware catalog & wiring manifest."""

from __future__ import annotations

import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from liangguang.api.server import create_app
from liangguang.core.types import BenchState, ComponentSpec, ComponentType
from liangguang.physics.engine import QuantumOpticsEngine
from liangguang.physics.hardware_specs import (
    HARDWARE_CATALOG,
    build_wiring_manifest,
    dove_fresnel_jones,
    dove_tir_phase_deg,
    gouy_abcd_step,
    mirror_fresnel_jones,
)
from liangguang.physics.jones import hwp_matrix, qwp_matrix, state_vector
from liangguang.physics.multidof_presets import MULTIDOF_PRESETS
from liangguang.physics.paper_templates import build_paper_bench
from liangguang.physics.run_sheet import compile_experiment_run_sheet, render_run_sheet


def test_gouy_abcd_2f_lens_and_free_space_engine():
    # Exact analytical 2f identity: regardless of z_R and f, total Gouy shift = pi/2
    for z_r in (150.0, 420.0, 950.0):
        for f in (50.0, 100.0, 250.0):
            q1, d1 = gouy_abcd_step(1j * z_r, distance_mm=f)
            q2, d2 = gouy_abcd_step(q1, distance_mm=f, focal_length_mm=f)
            assert d1 + d2 == pytest.approx(math.pi / 2.0, abs=1e-12)
            assert q2.real == pytest.approx(0.0, abs=1e-9)

    # Engine OAM superposition interference shifts cleanly with Gouy phase across 2f lens
    inv = 1.0 / math.sqrt(2.0)

    def make_bench(gouy_on: bool, target_imag: float) -> BenchState:
        return BenchState(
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
                            {"signal": {"l": 0}, "amp": [inv, 0.0]},
                            {"signal": {"l": 1}, "amp": [inv, 0.0]},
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
                        "superposition_weights": (
                            {"0": [inv, 0.0], "1": [0.0, target_imag]}
                            if target_imag != 0.0
                            else {"0": [inv, 0.0], "1": [inv, 0.0]}
                        ),
                        "diffraction_efficiency": 1.0,
                        "transmission": 1.0,
                    },
                ),
                ComponentSpec(id="apd", type=ComponentType.APD, x=9, y=2),
            ],
            graph_metadata={"gouy_phase_enabled": gouy_on},
        )

    eng = QuantumOpticsEngine()
    # Without Gouy phase: (|0> + |1>) stays in-phase -> P(|0> + |1>) = 1.0
    assert eng.simulate(make_bench(False, 0.0), deterministic_counts=True).apds[0].exact_prob == pytest.approx(1.0, abs=1e-9)
    # With Gouy phase across 2f=200mm: l=1 acquires -pi/2 -> state is (|0> - i|1>)/sqrt(2)!
    assert eng.simulate(make_bench(True, -inv), deterministic_counts=True).apds[0].exact_prob == pytest.approx(1.0, abs=1e-6)
    assert eng.simulate(make_bench(True, +inv), deterministic_counts=True).apds[0].exact_prob == pytest.approx(0.0, abs=1e-6)


def test_fresnel_mirror_and_bk7_dove_polarization_shifts():
    # Born & Wolf TIR at 45 deg for BK7 (n=1.5106) and fused silica (n=1.4531)
    tir_bk7 = dove_tir_phase_deg("BK7")
    tir_fs = dove_tir_phase_deg("fused_silica")
    assert tir_bk7 == pytest.approx(38.7317, abs=0.05)
    assert tir_fs == pytest.approx(25.8833, abs=0.05)
    assert dove_tir_phase_deg("ideal") == 0.0

    # Protected silver mirror shifts |D> -> elliptical Stokes s3 != 0; ideal mirror keeps |D> (s2 = 1)
    eng = QuantumOpticsEngine()

    def mirror_bench(coating: str) -> BenchState:
        return BenchState(
            width=8,
            height=6,
            components=[
                ComponentSpec(id="s", type=ComponentType.PPKTP, x=1, y=2, params={"spdc_mode": "heralded", "initial_pol": "D"}),
                ComponentSpec(id="m", type=ComponentType.MIRROR, x=4, y=2, params={"orientation": "/", "reflectivity": 1.0, "coating": coating}),
                ComponentSpec(id="d", type=ComponentType.APD, x=4, y=0),
            ],
        )

    sim_ideal = eng.simulate(mirror_bench("ideal"), deterministic_counts=True)
    sim_silver = eng.simulate(mirror_bench("protected_silver"), deterministic_counts=True)
    assert abs(sim_ideal.apds[0].stokes.s3) < 1e-6
    assert abs(sim_silver.apds[0].stokes.s3) == pytest.approx(math.sin(math.radians(15.0)), abs=1e-4)
    assert mirror_fresnel_jones("ideal").shape == (2, 2)

    # Dove prism with glass_material="BK7" inside full engine + waveplate compensation
    dove_bench = BenchState(
        width=8,
        height=5,
        components=[
            ComponentSpec(id="s", type=ComponentType.PPKTP, x=1, y=2, params={"spdc_mode": "heralded", "initial_pol": "D"}),
            ComponentSpec(id="dv", type=ComponentType.DOVE, x=3, y=2, params={"angle_deg": 22.5, "preserve_pol": True, "glass_material": "BK7", "transmission": 1.0}),
            ComponentSpec(id="d", type=ComponentType.APD, x=6, y=2),
        ],
    )
    sim_dove = eng.simulate(dove_bench, deterministic_counts=True)
    assert abs(sim_dove.apds[0].stokes.s3) > 0.40  # Strong elliptical polarization distortion from TIR

    # Verify QWP-HWP-QWP exact compensation restores |D> fidelity > 0.9999
    j_d = dove_fresnel_jones(22.5, "BK7")
    d_ket = state_vector("D")
    u_comp = qwp_matrix(67.5) @ hwp_matrix(67.5 - tir_bk7 / 4.0) @ qwp_matrix(67.5)
    assert float(abs(np.vdot(d_ket, u_comp @ j_d @ d_ket)) ** 2) > 0.9999


def test_hardware_catalog_all_23_devices_and_wiring_manifest(tmp_path):
    # All 23 ComponentTypes have commercial hardware catalog entries
    assert set(HARDWARE_CATALOG.keys()) == set(ComponentType)
    for comp_type, spec in HARDWARE_CATALOG.items():
        for field in ("vendor_ref", "part_number", "mount_part", "post_assembly", "interface_kind", "typical_spec"):
            assert spec.get(field), f"Missing {field} for {comp_type}"

    # Verify Run Sheet hardware vendor refs & wiring manifest across diverse presets + paper template
    for key in ("dof_3d_2d_walk", "dof_qfp_freq_hadamard", "dof_teleportation_ff", "he2026_hardy_kcbs"):
        bench = (
            MULTIDOF_PRESETS[key]["builder"]()
            if key in MULTIDOF_PRESETS
            else build_paper_bench(key)
        )
        sheet = compile_experiment_run_sheet(bench)
        assert sheet["export_ok"]
        wm = sheet["wiring_manifest"]
        assert wm["summary"]["total_stations"] == len(bench.components)
        assert all(row["vendor_ref"] and row["part_number"] for row in sheet["hardware"])
        html = render_run_sheet(sheet, "html")
        md = render_run_sheet(sheet, "md")
        assert "器件料号与光纤/RF/触发接线表" in html
        assert "器件料号与光纤/RF/触发接线表" in md
        if key == "dof_qfp_freq_hadamard":
            assert wm["summary"]["fiber_cords"] >= 2
            assert wm["summary"]["rf_clock_cables"] >= 2
        if key == "dof_teleportation_ff":
            assert wm["summary"]["feedforward_links"] == 1
        direct = build_wiring_manifest(bench)
        assert direct["summary"]["total_stations"] == len(bench.components)

    # REST endpoint /api/hardware-catalog
    app = create_app(trajectory_dir=tmp_path / "trajs")
    client = TestClient(app)
    r = client.get("/api/hardware-catalog")
    assert r.status_code == 200
    assert len(r.json()) == 23
