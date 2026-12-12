from __future__ import annotations

import math

import numpy as np
import pytest

from liangguang.core.types import BenchState
from liangguang.physics.engine import QuantumOpticsEngine
from liangguang.physics.hardware_specs import (
    build_wiring_manifest,
    dove_fresnel_jones,
    dove_tir_phase_deg,
)
from liangguang.physics.jones import hwp_matrix, qwp_matrix, state_vector
from liangguang.physics.multidof_presets import MULTIDOF_PRESETS, optic, source
from liangguang.physics.optical_path import balance_reference


def _asymmetric_mzi(ell: int, mode: str, phi_deg: float) -> BenchState:
    src_kw = {} if mode == "unbalanced" else {"coherence_length_um": 1e6}
    cs = [
        source(
            1,
            6,
            initial_pol="H",
            spdc_mode="heralded",
            initial_l=ell,
            waist_mm=0.4,
            wavelength_nm=810.0,
            initial_coherence=1.0,
            **src_kw,
        ),
        optic("BS", 3, 6, id="bs1", orientation="/", reflectivity=0.5, transmission_loss=0.0),
        optic("MIRROR", 7, 6, id="m1", orientation="/", reflectivity=1.0, phase_shift_deg=phi_deg),
        optic("MIRROR", 3, 2, id="m2", orientation="/", reflectivity=1.0),
        optic("BS", 7, 2, id="bs2", orientation="/", reflectivity=0.5, transmission_loss=0.0),
        optic("APD", 9, 2, id="a"),
        optic("APD", 7, 0, id="b"),
    ]
    if mode != "none":
        cs.append(optic("LENS", 5, 6, id="lens", focal_length_mm=100.0, transmission=1.0))
    if mode == "symmetric":
        cs.append(optic("LENS", 3, 4, id="lens2", focal_length_mm=100.0, transmission=1.0))
    b = BenchState(
        width=14,
        height=9,
        grid_pitch_mm=25.0,
        components=cs,
        graph_metadata={"gouy_phase_enabled": True},
    )
    if mode == "compensated":
        balance_reference(b, "m2", ["lens"])
    return b


@pytest.mark.parametrize(
    ("ell", "expected_vis"),
    [
        (0, 0.29936905),
        (1, 0.08962183),
        (-1, 0.08962183),
        (2, 0.02683000),
    ],
)
def test_asymmetric_lens_mzi_visibility_matches_gaussian_transverse_overlap(
    ell: int, expected_vis: float
):
    eng = QuantumOpticsEngine()
    probs = []
    for phi in (0.0, 90.0, 180.0, 270.0):
        sim = eng.simulate(_asymmetric_mzi(ell, "compensated", phi), deterministic_counts=True, full_precision=True)
        assert sim.total_detected_prob == pytest.approx(1.0, abs=1e-9)
        probs.append(next(a.exact_prob for a in sim.apds if a.detector_id == "a"))
    a0, a90, a180, a270 = probs
    vis = float(np.hypot(a0 - a180, a90 - a270) / (a0 + a180))
    assert vis == pytest.approx(expected_vis, abs=1e-4)


def test_symmetric_mzi_retains_unit_visibility():
    eng = QuantumOpticsEngine()
    for mode in ("none", "symmetric"):
        probs = [
            next(
                a.exact_prob
                for a in eng.simulate(_asymmetric_mzi(0, mode, phi), deterministic_counts=True, full_precision=True).apds
                if a.detector_id == "a"
            )
            for phi in (0.0, 90.0, 180.0, 270.0)
        ]
        vis = float(np.hypot(probs[0] - probs[2], probs[1] - probs[3]) / (probs[0] + probs[2]))
        assert vis == pytest.approx(1.0, abs=1e-9)


def test_bk7_dove_prism_uses_snell_internal_angle_and_supports_uncoated_dichroism():
    n = 1.5106
    inc = math.radians(45.0)
    refr = math.asin(math.sin(inc) / n)
    beta_deg = math.degrees(inc + refr)

    delta_default = dove_tir_phase_deg("BK7")
    delta_explicit = dove_tir_phase_deg("BK7", beta_deg)
    assert delta_default == pytest.approx(25.008057856, abs=1e-6)
    assert delta_explicit == pytest.approx(25.008057856, abs=1e-6)

    d_in = state_vector("D")
    j_ar = dove_fresnel_jones(22.5, "BK7", ar_coated=True)
    v_ar = j_ar @ d_in
    power_ar = float(np.real(np.vdot(v_ar, v_ar)))
    s3_ar = float(2.0 * np.imag(v_ar[0].conj() * v_ar[1]) / power_ar)
    assert power_ar == pytest.approx(1.0, abs=1e-12)
    assert s3_ar == pytest.approx(0.298926363, abs=1e-5)

    comp = qwp_matrix(67.5) @ hwp_matrix(67.5 - delta_default / 4.0) @ qwp_matrix(67.5)
    assert float(abs(np.vdot(d_in, comp @ v_ar)) ** 2) > 0.999999

    j_bare = dove_fresnel_jones(22.5, "BK7", ar_coated=False)
    v_bare = j_bare @ d_in
    power_bare = float(np.real(np.vdot(v_bare, v_bare)))
    s3_bare = float(2.0 * np.imag(v_bare[0].conj() * v_bare[1]) / power_bare)
    assert power_bare == pytest.approx(0.958443577, abs=1e-5)
    assert s3_bare == pytest.approx(0.279886332, abs=1e-5)

    bench = BenchState(
        width=8,
        height=5,
        components=[
            source(1, 2, spdc_mode="heralded", initial_pol="D"),
            optic(
                "DOVE",
                3,
                2,
                id="dv",
                angle_deg=22.5,
                preserve_pol=True,
                glass_material="BK7",
                ar_coated=False,
                transmission=1.0,
            ),
            optic("APD", 6, 2, id="d"),
        ],
    )
    sim = QuantumOpticsEngine().simulate(bench, deterministic_counts=True, full_precision=True)
    assert sim.apds[0].exact_prob == pytest.approx(0.958443577, abs=1e-5)
    assert sim.port_accounting["completeness_residual"] == pytest.approx(0.0, abs=1e-9)


def test_wiring_manifest_selects_telecom_fiber_at_1545nm_and_nir_at_810nm():
    b810 = MULTIDOF_PRESETS["dof_qfp_freq_hadamard"]["builder"]()
    b810.components[0].params["wavelength_nm"] = 810.0
    w810 = build_wiring_manifest(b810)
    assert all("780" in c["cable_spec"] for c in w810["fiber_patch_cords"])
    assert all(c["band_compatible"] is True for c in w810["fiber_patch_cords"])

    b1545 = MULTIDOF_PRESETS["dof_qfp_freq_hadamard"]["builder"]()
    b1545.components[0].params["wavelength_nm"] = 1545.04
    w1545 = build_wiring_manifest(b1545)
    assert all("1550" in c["cable_spec"] or "SMF-28" in c["cable_spec"] for c in w1545["fiber_patch_cords"])
    assert all("PM780" not in c["cable_spec"] for c in w1545["fiber_patch_cords"])
    assert all(c["band_compatible"] is True for c in w1545["fiber_patch_cords"])


@pytest.mark.parametrize("transmission", [None, 0.98, 0.73])
def test_uncoated_bk7_dove_conserves_energy_with_default_and_partial_transmission(
    transmission: float | None,
):
    dove_kwargs: dict = dict(
        id="dove", angle_deg=22.5, preserve_pol=True, glass_material="BK7", ar_coated=False
    )
    if transmission is not None:
        dove_kwargs["transmission"] = transmission
    bench = BenchState(
        width=8,
        height=5,
        components=[
            optic("PPKTP", 1, 2, id="s", spdc_mode="single_photon", emit_dir="E", pol="D"),
            optic("DOVE", 4, 2, **dove_kwargs),
            optic("APD", 6, 2, id="d"),
        ],
    )
    sim = QuantumOpticsEngine().simulate(bench, deterministic_counts=True, full_precision=True)
    eta = 0.98 if transmission is None else transmission
    expected_det = eta * 0.958443577
    assert sim.energy_conserved is True
    assert sim.apds[0].exact_prob == pytest.approx(expected_det, abs=1e-5)
    assert (
        sim.port_accounting["detected_prob"] + sim.port_accounting["absorption_loss_prob"]
        == pytest.approx(1.0, abs=1e-9)
    )
    assert sim.port_accounting["completeness_residual"] == pytest.approx(0.0, abs=1e-9)


def test_hardware_catalog_dove_spec_reports_snell_internal_tir_phase():
    from liangguang.core.types import ComponentType
    from liangguang.physics.hardware_specs import hardware_spec_for

    spec = hardware_spec_for(ComponentType.DOVE)["typical_spec"]
    assert "38.73" not in spec
    assert "25.01" in spec or "72.91" in spec
