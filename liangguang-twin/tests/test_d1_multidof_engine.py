"""Instrument-level reference calculations. All quoted ideal protocols disable insertion loss."""

from math import sqrt
from xml.etree import ElementTree

import numpy as np
import pytest
import qutip as qt

from liangguang.core.catalog import COMPONENT_CATALOG, CORE_EQUIPMENT_TYPES, MULTIDOF_EQUIPMENT_TYPES
from liangguang.core.types import BenchState, ComponentSpec
from liangguang.discovery.inventory import audit_bench_against_inventory, default_assumed_lab_inventory
from liangguang.physics.engine import QuantumOpticsEngine
from liangguang.physics.jones import hwp_matrix, state_vector
from liangguang.physics.multidof import requires_multidof
from liangguang.physics.oam import qplate_operator
from liangguang.physics.optical_path import material_paths_mm
from liangguang.physics.run_sheet import export_experiment_run_sheet


def optic(kind, x, y=4, id=None, z=0, **p):
    return ComponentSpec(id=id or f"{kind}-{x}-{y}-{z}", type=kind, x=x, y=y, z=z, params=p)


def source(x=0, y=4, **p):
    c = optic("PPKTP", x, y, id="s", **p)
    c.hidden_params["werner_visibility"] = 1.0
    return c


def simulate(cs):
    result = QuantumOpticsEngine().simulate(
        BenchState(width=48, height=32, components=cs), deterministic_counts=True, full_precision=True
    )
    assert result.multidof["completeness_residual"] < 1e-10
    return result


def pbs(x, y, id=None, orientation="/"):
    return optic("PBS", x, y, id, orientation=orientation, t_h=1.0, t_v=0.0, transmission=1.0)


def test_catalog_profiles_and_unchanged_dispatch():
    assert (len(COMPONENT_CATALOG), len(CORE_EQUIPMENT_TYPES), len(MULTIDOF_EQUIPMENT_TYPES)) == (23, 13, 10)
    bench = BenchState(components=[source(), optic("APD", 1)])
    assert not requires_multidof(bench)
    assert QuantumOpticsEngine().simulate(bench).multidof == {}
    bench.components.append(optic("QPLATE", 2))
    assert not audit_bench_against_inventory(bench, default_assumed_lab_inventory())["passed"]
    assert audit_bench_against_inventory(bench, default_assumed_lab_inventory("full_dof"))["passed"]


@pytest.mark.parametrize("steps", [2, 3])
def test_vertical_and_horizontal_walk_against_qutip(steps):
    n = steps + 1
    inc = qt.Qobj(np.roll(np.eye(n), 1, axis=0))
    ident = qt.qeye(n)
    h, v = [qt.basis(2, i).proj() for i in range(2)]
    coin = qt.tensor(qt.Qobj(hwp_matrix(22.5)), ident, ident)
    psi = qt.tensor(qt.basis(2, 0), qt.basis(n, 0), qt.basis(n, 0))
    cs = [source(y=0)]
    col = 1
    for stage in range(steps):
        for axis in ("H", "V"):
            for y in range(stage + 2):
                cs.extend(
                    [
                        optic("HWP", col, y, angle_deg=22.5, span_z=True, transmission=1.0),
                        optic("BD", col + 1, y, walkoff_axis=axis, span_z=True, transmission=1.0),
                    ]
                )
            bd = cs[-1]
            ordinary, extraordinary = [
                np.exp(2j * np.pi * (material_paths_mm(bd, i)[0] / 0.000810 % 1)) for i in (False, True)
            ]
            shift = (
                qt.tensor(h, ident, ident) * ordinary
                + qt.tensor(v, inc if axis == "H" else ident, inc if axis == "V" else ident) * extraordinary
            )
            psi = shift * coin * psi
            col += 2
    for y, z in np.ndindex(n, n):
        cs.append(optic("APD", col, y, z=z))
    result = simulate(cs)
    reference = np.sum(abs(psi.full().reshape(2, n, n)) ** 2, axis=0)
    for a in result.apds:
        assert a.exact_prob == pytest.approx(reference[a.y, a.z], abs=1e-11)


def test_z_exact_match_precedes_shared_aperture():
    result = simulate(
        [
            source(initial_pol="D"),
            optic("BD", 1, walkoff_axis="V", transmission=1),
            optic("HWP", 2, span_z=True, angle_deg=45, transmission=1),
            optic("APD", 2, z=1, id="upper"),
            optic("APD", 3, id="lower"),
        ]
    )
    for a in result.apds:
        assert a.v_prob == pytest.approx(0.5)
    assert result.multidof["z_plane_probs"] == pytest.approx({0: 0.5, 1: 0.5})


def test_qplate_walk_against_finite_oam_operator():
    n = 7
    psi = np.kron(np.eye(2 * n + 1)[n], state_vector("D"))
    coin = np.kron(np.eye(2 * n + 1), hwp_matrix(17))
    q = qplate_operator(n, 0.5, np.deg2rad(134), np.deg2rad(27))
    cs = [source(initial_pol="D")]
    for i in range(4):
        cs.extend(
            [
                optic("HWP", 2 * i + 1, angle_deg=17, transmission=1),
                optic("QPLATE", 2 * i + 2, alpha0_deg=27, delta_deg=134, transmission=1),
            ]
        )
        psi = q @ coin @ psi
    obs = simulate(cs + [optic("APD", 10)]).apds[0]
    for ell, v in enumerate((abs(psi.reshape(-1, 2)) ** 2).sum(axis=1), -n):
        assert obs.oam_probs.get(ell, 0) == pytest.approx(v, abs=1e-12)


@pytest.mark.parametrize("ell", range(-3, 4))
def test_dove_mzi_parity(ell):
    # Both mirrors and both BS reflections invert OAM. Two equal arms recombine.
    cs = [
        source(y=6, initial_l=ell),
        optic("BS", 1, 6, transmission_loss=0),
        optic("DOVE", 3, 6, angle_deg=0, transmission=1),
        optic("MIRROR", 5, 6, reflectivity=1),
        optic("DOVE", 1, 4, angle_deg=90, transmission=1),
        optic("MIRROR", 1, 2, reflectivity=1),
        optic("BS", 5, 2, transmission_loss=0),
        optic("APD", 6, 2, id="even"),
        optic("APD", 5, 1, id="odd"),
    ]
    clicks = {a.detector_id: a.exact_prob for a in simulate(cs).apds}
    assert clicks["even" if ell % 2 == 0 else "odd"] > 0.999


@pytest.mark.parametrize("mode,ell,p,expected", [("spp", -1, 0, 1), ("spp", 1, 0, 0), ("radial_p", -1, 1, 0)])
def test_real_spatial_filter(mode, ell, p, expected):
    r = simulate(
        [
            source(initial_l=ell, initial_p=p),
            optic("SLM", 1, mode=mode, diffraction_efficiency=1, transmission=1),
            optic("SMF", 2, transmission=1),
            optic("APD", 3),
        ]
    )
    assert r.apds[0].exact_prob == pytest.approx(expected)
    assert r.port_accounting["rejected_dump_prob"] == pytest.approx(1 - expected)


def hologram(x, y, labels, weights):
    return optic(
        "SLM",
        x,
        y,
        mode="superposition",
        superposition_weights={str(k): [float(w.real), float(w.imag)] for k, w in zip(labels, weights)},
        diffraction_efficiency=1,
        transmission=1,
    )


def test_qutrit_cglmp_from_36_joint_projectors():
    d = 3
    ket = sum(qt.tensor(qt.basis(d, j), qt.basis(d, j)) for j in range(d)).unit()
    tables = np.zeros((2, 2, 3, 3))
    js = np.arange(d)
    for a, b, k, m in np.ndindex(2, 2, 3, 3):
        left = np.exp(2j * np.pi * js * (k + a / 2) / d) / sqrt(d)
        right = np.exp(2j * np.pi * js * (-m + (0.25 if b == 0 else -0.25)) / d) / sqrt(d)
        r = simulate(
            [
                source(4, 4, spdc_mode="entangled", oam_entangled_d=3),
                hologram(5, 4, [-1, 0, 1], left),
                optic("SMF", 6, 4, transmission=1),
                optic("APD", 7, 4),
                hologram(4, 5, [1, 0, -1], right),
                optic("SMF", 4, 6, transmission=1),
                optic("APD", 4, 7),
            ]
        )
        pair = r.coincidences[0].exact_prob
        assert pair == pytest.approx(
            abs(qt.tensor(qt.Qobj(left), qt.Qobj(right)).overlap(ket)) ** 2, abs=1e-12
        )
        tables[a, b, k, m] = pair

    def diff(a, b, k):
        return sum(tables[a, b, (i + k) % d, i] for i in range(d))

    statistic = (
        diff(0, 0, 0)
        + diff(1, 0, -1)
        + diff(1, 1, 0)
        + diff(0, 1, 0)
        - diff(0, 0, -1)
        - diff(1, 0, 0)
        - diff(1, 1, -1)
        - diff(0, 1, 1)
    )
    assert statistic == pytest.approx(2.872934051, abs=1e-8)


def test_six_step_compact_walk_and_gate():
    cs = [
        source(),
        optic("EOM", 1, mode="time_pol", angle_deg=22.5, transmission=1),
        optic("DELAY_LINE", 2, pol_selective="V", loop_steps=6, transmission=1),
        optic("APD", 3, time_gate_bin=4),
    ]
    result = simulate(cs).apds[0]
    n = 7
    shift = qt.tensor(qt.basis(2, 0).proj(), qt.qeye(n)) + qt.tensor(
        qt.basis(2, 1).proj(), qt.Qobj(np.roll(np.eye(n), 1, axis=0))
    )
    psi = (shift * qt.tensor(qt.Qobj(hwp_matrix(22.5)), qt.qeye(n))) ** 6 * qt.tensor(
        qt.basis(2, 0), qt.basis(n, 0)
    )
    ref = (abs(psi.full().reshape(2, n)) ** 2).sum(0)
    assert result.time_bin_probs == pytest.approx(dict(enumerate(ref)), abs=1e-12)
    assert result.exact_prob == pytest.approx(ref[4], abs=1e-12)
    assert set(result.time_bin_counts) == {4}


def franson(a, b, gate=None):
    cs = [source(3, 3, spdc_mode="entangled", entangled_state="separable", time_bin_state="franson_pair")]
    for i, theta in enumerate((a, b)):

        def put(kind, n, **p):
            return optic(kind, 3 + (1 - i) * n, 3 + i * n, **p)

        if i:
            cs.append(put("HWP", 1, angle_deg=45, transmission=1))
        cs.extend(
            [
                put("HWP", 2, angle_deg=22.5, transmission=1),
                put("DELAY_LINE", 3, pol_selective="V", phase_deg=theta, transmission=1),
                put("HWP", 4, angle_deg=22.5, transmission=1),
                pbs(3 + (1 - i) * 5, 3 + i * 5),
                put("APD", 6, id=f"{i}+", time_gate_bin=gate),
                optic("APD", 8 if i == 0 else 2, 2 if i == 0 else 8, id=f"{i}-", time_gate_bin=gate),
            ]
        )
    return simulate(cs)


def test_franson_resolved_histogram_and_postselected_chsh():
    for theta in (0, 57, 180):
        pairs = franson(theta, 0).coincidences
        for side in (-1, 1):
            assert sum(c.delta_t_probs.get(side, 0) for c in pairs) == pytest.approx(0.25, abs=1e-12)
        pp = next(c for c in pairs if (c.apd_a, c.apd_b) == ("0+", "1+"))
        assert pp.delta_t_probs[0] == pytest.approx((2 + np.cos(np.deg2rad(theta))) / 16, abs=1e-12)

    def correlation(a, b):
        pairs = franson(a, b, 1).coincidences
        pp = next(c for c in pairs if c.apd_a == "0+" and c.apd_b == "1+")
        assert pp.exact_prob == pytest.approx((1 + np.cos(np.deg2rad(a + b))) / 16, abs=1e-12)
        return sum((1 if c.apd_a[-1] == c.apd_b[-1] else -1) * c.exact_prob for c in pairs) / sum(
            c.exact_prob for c in pairs
        )

    assert correlation(0, -45) + correlation(0, 45) + correlation(90, -45) - correlation(
        90, 45
    ) == pytest.approx(2 * sqrt(2), abs=1e-10)


def qfp_bench(paired=False, depth=0.8288, full_step=True):
    cs = [
        source(
            4,
            4,
            spdc_mode="entangled" if paired else "heralded",
            freq_bin_state="bell_psi_plus" if paired else "single",
        )
    ]
    phases = {str(k): 180 for k in (range(1, 11) if full_step else [1])}
    for arm in range(1 + paired):

        def put(kind, n, **p):
            return optic(kind, 4 + n * (1 - arm), 4 + n * arm, **p)

        eom = dict(mode="rf_freq", rf_mod_depth_rad=depth, freq_cutoff=10, transmission=1)
        cs.extend(
            [
                put("EOM", 1, rf_phase_deg=90, **eom),
                put("PULSE_SHAPER", 2, spectral_phases_deg=phases, transmission=1),
                put("EOM", 3, rf_phase_deg=-90, **eom),
                put("WDM", 4, pass_bin=0, transmission=1),
                put("APD", 5, id=f"{arm}zero"),
                optic("APD", 8 if arm == 0 else 3, 3 if arm == 0 else 8, id=f"{arm}rest"),
            ]
        )
    return cs


@pytest.mark.parametrize("depth,full_step", [(0.8288, True), (0.8169, True), (0.8288, False)])
def test_frequency_hadamard_against_qutip_exponential(depth, full_step):
    r = simulate(qfp_bench(depth=depth, full_step=full_step))
    n = 51
    shift = qt.Qobj(np.diag(np.ones(n - 1), -1))
    mod = (depth * (shift.dag() - shift) / 2).expm()
    bins = np.arange(n) - n // 2
    shaper = qt.Qobj(np.diag(np.where((bins >= 1) if full_step else (bins == 1), -1.0, 1.0)))
    block = (mod.dag() * shaper * mod).full()[25:27, 25:27]
    had = hwp_matrix(22.5)
    success = np.linalg.norm(block) ** 2 / 2
    fidelity = abs(np.vdot(had, block)) ** 2 / (4 * success)
    assert r.multidof["qfp"]["success_probability"] == pytest.approx(success, abs=1e-12)
    assert r.multidof["qfp"]["gate_fidelity"] == pytest.approx(fidelity, abs=1e-12)
    assert r.apds[0].freq_bin_probs.keys() == {0}
    if full_step:
        assert fidelity > 0.99989 and abs(success - 0.976) < 0.0015
    else:
        assert fidelity < 0.97


def test_frequency_bell_pair_bunching():
    r = simulate(qfp_bench(True))
    corr = {k: v for c in r.coincidences for k, v in c.freq_corr.items()}
    assert corr["0,1"] + corr["1,0"] < 1e-7
    assert corr["0,0"] == pytest.approx(corr["1,1"], abs=1e-12)
    assert corr["0,0"] > 0.47


def hyper_bsm(bell):
    cs = [
        source(
            16,
            12,
            spdc_mode="entangled",
            entangled_state=bell,
            idler_dir="W",
            time_bin_state="early_late_plus",
        )
    ]
    for sign, arm in [(1, "a"), (-1, "b")]:
        # Two local spin/time Bell analysers. The first PBS reads spin/time
        # parity. A time-controlled flip and delay erase the early/late label.
        orient = "/" if sign == 1 else chr(92)

        def put(kind, n, y, id=None, **p):
            return optic(kind, 16 + sign * n, y, id=id, **p)

        switch = dict(mode="time_pol", bin_angles_deg={"1": 45}, transmission=1)
        cs.extend([put("EOM", 1, 12, **switch), pbs(16 + sign * 2, 12, orientation=orient)])
        for path in range(2):

            def station(kind, step, id=None, **p):
                return put(kind, 2 + (1 - path) * step, 12 - path * step, id, **p)

            cs.extend(
                [
                    station("EOM", 1, **switch),
                    station("DELAY_LINE", 2, pol_selective="V" if path else "H", transmission=1),
                    station("HWP", 3, angle_deg=22.5, transmission=1),
                ]
            )
            x, y = 16 + sign * (2 + (1 - path) * 4), 12 - path * 4
            cs.extend(
                [
                    pbs(x, y, orientation=orient),
                    station("APD", 5, arm + str(path) + "t"),
                    optic("APD", x + sign * path, y - (1 - path), arm + str(path) + "r"),
                ]
            )
    return simulate(cs)


def test_four_orthogonal_hyperentangled_bell_click_signatures():
    signatures = []
    for state in ("phi_plus", "phi_minus", "psi_plus", "psi_minus"):
        r = hyper_bsm(state)
        assert sum(c.exact_prob for c in r.coincidences) == pytest.approx(1, abs=1e-12)
        signatures.append({(c.apd_a, c.apd_b) for c in r.coincidences if c.exact_prob > 1e-12})
    assert all(len(s) == 4 for s in signatures)
    assert len(set.union(*signatures)) == 16


def test_same_bench_spin_and_oam_chsh_from_joint_clicks():
    # Each arm measures one product projector. Enumerate both binary
    # outcomes per DOF to reconstruct the two Bell correlators.
    state = source(4, 4, spdc_mode="entangled", entangled_state="phi_plus", oam_entangled_d=2)
    correlations = np.zeros((2, 2, 2))
    for a, b in np.ndindex(2, 2):
        angles = [a * np.pi / 4, (1 - 2 * b) * np.pi / 8]
        for pa, pb, oa, ob in np.ndindex(2, 2, 2, 2):
            cs = [state]
            for arm, spin, orb in ((0, pa, oa), (1, pb, ob)):

                def pos(k):
                    return 4 + (1 - arm) * k, 4 + arm * k

                theta = angles[arm]
                w = np.array([np.cos(theta + orb * np.pi / 2), np.sin(theta + orb * np.pi / 2)])
                cs.extend(
                    [
                        hologram(*pos(1), [-1, 1] if arm == 0 else [1, -1], w),
                        optic("SMF", *pos(2), transmission=1),
                        optic(
                            "HWP", *pos(3), angle_deg=np.rad2deg(theta + spin * np.pi / 2) / 2, transmission=1
                        ),
                        pbs(*pos(4)),
                        optic("APD", *pos(5)),
                    ]
                )
            prob = simulate(cs).coincidences[0].exact_prob
            correlations[a, b] += prob * np.array([(-1) ** (pa + pb), (-1) ** (oa + ob)])
    assert np.tensordot([[1, 1], [1, -1]], correlations, axes=2) == pytest.approx([sqrt(8)] * 2, abs=1e-10)


def test_full_equipment_run_sheet(tmp_path):
    cs = [source(y=3)]
    for n, kind in enumerate(
        ("QPLATE", "SLM", "DOVE", "DELAY_LINE", "EOM", "PULSE_SHAPER", "OAM_SORTER", "WDM", "APD"), 1
    ):
        cs.append(optic(kind, n, 3))
    for n in (7, 8):
        cs.append(optic("APD", n, 2))
    exported = export_experiment_run_sheet(BenchState(components=cs), tmp_path, board_size_mm=(1200, 600))
    assert exported["export_ok"], exported
    import json

    for f in ("schematic.svg", "physical_mm.svg"):
        ElementTree.parse(tmp_path / f)
    bom = json.loads((tmp_path / "bom.json").read_text())
    assert all(c.type.value in str(bom) for c in cs)
    for ext in ("md", "html", "json"):
        assert (tmp_path / f"run_sheet.{ext}").stat().st_size > 100


def test_wdm_and_oam_binary_router_cascade():
    cs = [
        source(
            2,
            2,
            input_terms=[
                {"signal": {"l": ell, "f": f}, "amplitude": [1, 0]} for ell, f in ((-1, 2), (0, 0), (1, 2))
            ],
        ),
        optic("WDM", 4, 2, transmission=1),
        optic("APD", 6, 2, id="freq0"),
        optic("OAM_SORTER", 4, 1, pass_l=1, transmission=1),
        optic("APD", 4, 0, id="plus"),
        optic("APD", 5, 1, id="minus"),
    ]
    r = simulate(cs)
    assert {a.detector_id: a.exact_prob for a in r.apds} == pytest.approx(
        dict(freq0=1 / 3, plus=1 / 3, minus=1 / 3)
    )
    assert r.apds[1].oam_probs == pytest.approx({1: 1 / 3})
    assert r.apds[2].oam_probs == pytest.approx({-1: 1 / 3})


def test_lightpipes_reflection_of_radial_lg_mode():
    import LightPipes as lp

    base = lp.Begin(8 * lp.mm, 810 * lp.nm, 65)

    def field(ell):
        u = lp.GaussLaguerre(base, 0.7 * lp.mm, p=1, l=ell, A=1.0, ecs=0).field
        return u / np.linalg.norm(u)

    beam = field(2)
    # Mirror about y=0 on the odd, origin-centred Cartesian sampling grid.
    reflected = beam[::-1, :]
    overlap = abs(np.vdot(field(-2), reflected)) ** 2
    r = simulate([source(initial_l=2, initial_p=1), optic("DOVE", 1, transmission=1), optic("APD", 2)])
    assert r.apds[0].oam_probs[-2] == pytest.approx(overlap, abs=1e-10)
    assert r.apds[0].radial_p_probs == pytest.approx({1: 1.0})


def test_radial_saturation_and_mixed_state():
    # Two input orders reach the same radial floor in distinguishable
    # environmental states. The off-diagonal spin coherence vanishes.
    cs = [
        source(input_terms=[{"signal": {"p": 0, "pol": "H"}}, {"signal": {"p": 1, "pol": "V"}}]),
        optic("SLM", 1, mode="radial_p", delta_l=0, delta_p=-1, transmission=1, diffraction_efficiency=1),
        optic("APD", 2),
    ]
    a = simulate(cs).apds[0]
    assert a.radial_p_probs == pytest.approx({0: 1.0})
    assert a.stokes.dop < 1e-12
    cs[0] = source(
        input_ensemble=[
            {"weight": 0.25, "terms": [{"signal": {"t": 1}}]},
            {"weight": 0.75, "terms": [{"signal": {"t": 0}}]},
        ]
    )
    assert simulate(cs).apds[0].time_bin_probs == pytest.approx({1: 0.25, 0: 0.75})


def test_chromatic_waveplate_uses_bin_wavelength():
    c = [source(initial_freq_bin=2), optic("HWP", 1, angle_deg=45, transmission=1), optic("APD", 2)]
    b = BenchState(components=c, graph_metadata={"chromatic_waveplates": True, "freq_bin_spacing_nm": 5})
    a = QuantumOpticsEngine().simulate(b).apds[0]
    assert a.v_prob == pytest.approx(np.sin(np.pi * 810 / 820 / 2) ** 2, abs=1e-12)


def test_gaussian_layout_with_simulated_homodynes(tmp_path):
    cs = [optic("SQUEEZER", 2, 2), optic("HOMODYNE", 4, 2, id="a"), optic("HOMODYNE", 2, 4, id="b")]
    bench = BenchState(components=cs)
    out = export_experiment_run_sheet(bench, tmp_path)
    assert out["export_ok"], out
    import json

    sheet = json.loads((tmp_path / "run_sheet.json").read_text())
    assert set(sheet["settings"][0]["multidof"]["cv"]["detectors"]) == {"a", "b"}
    assert {c["type"] for c in sheet["hardware"]} == {"SQUEEZER", "HOMODYNE"}


def test_periscope_height_and_physical_drawing(tmp_path):
    cs = [source(), optic("MIRROR", 2, z_shift=1, reflectivity=1), optic("APD", 2, 2, z=1)]
    sim = simulate(cs)
    assert sim.apds[0].exact_prob == pytest.approx(1)
    out = export_experiment_run_sheet(BenchState(components=cs), tmp_path)
    assert out["export_ok"], out
    assert "z=+1" in (tmp_path / "schematic.svg").read_text()
    assert "104 mm" in (tmp_path / "physical_mm.svg").read_text()


def test_api_catalog_filters(tmp_path):
    from fastapi.testclient import TestClient
    from liangguang.api.server import create_app

    with TestClient(create_app(tmp_path)) as api:
        assert len(api.get("/api/catalog?tier=multi_dof").json()) == 10
        rows = api.get("/api/catalog?tier=core_13&dof=path_3d").json()
        assert rows and all(r["tier"] == "core_13" and "path_3d" in r["dof_tags"] for r in rows)
        assert api.get("/api/health").json()["multidof_equipment_count"] == 10


def test_vertical_walkoff_graph_preserves_both_rails_and_delay(tmp_path):
    from liangguang.core.optical_graph import bench_to_optical_graph

    cs = [
        source(initial_pol="D"),
        optic("BD", 1, walkoff_axis="V", transmission=1),
        optic("HWP", 2, span_z=True, transmission=1),
        optic("APD", 3),
        optic("APD", 3, z=1),
    ]
    bench = BenchState(components=cs)
    graph = bench_to_optical_graph(bench)
    assert {(e.src_z, e.dst_node) for e in graph.edges if e.src_node == cs[2].id} == {
        (None, cs[3].id),
        (1, cs[4].id),
    }
    sim = simulate(cs)
    delays = {row["detector_id"]: row["min_ps"] for row in sim.multidof["arrival_delay_bounds_ps"]}
    expect = (material_paths_mm(cs[1], True)[1] - material_paths_mm(cs[1], False)[1]) / 0.299792458
    assert delays[cs[4].id] - delays[cs[3].id] == pytest.approx(expect, abs=1e-10)
    assert export_experiment_run_sheet(bench, tmp_path)["export_ok"]


def test_arbitrary_joint_ensemble_phase_and_number_resolution():
    # Rows are a mixture of two coherent, spin/frequency-correlated pair states.
    arms = [
        {"signal": {"pol": "H", "f": 0}, "idler": {"pol": "V", "f": 1}},
        {"signal": {"pol": "V", "f": 1}, "idler": {"pol": "H", "f": 0}},
    ]
    src = source(
        spdc_mode="entangled",
        idler_dir="E",
        input_ensemble=[
            {"weight": p, "terms": [arms[0], arms[1] | {"amplitude": [sign, 0]}]}
            for p, sign in ((0.75, 1), (0.25, -1))
        ],
    )
    apd = optic("APD", 1, detector_mode="pnrd", quantum_efficiency=1)
    r = simulate([src, apd])
    assert r.apds[0].photon_number_probs == pytest.approx({0: 0, 1: 0, 2: 1})
    assert r.apds[0].signal_rate_hz == pytest.approx(100000)
    apd.params["detector_mode"] = "threshold"
    assert simulate([src, apd]).apds[0].signal_rate_hz == pytest.approx(50000)
    assert r.multidof["source_negativity"]["freq"] == pytest.approx(0)


def test_frequency_truncation_is_a_coherent_reservoir():
    src = source(freq_bin_state="bell_phi_plus")
    cs = [
        src,
        optic("EOM", 1, mode="rf_freq", freq_cutoff=1, rf_mod_depth_rad=1.8, transmission=0.76),
        optic("APD", 2),
    ]
    r = simulate(cs)
    assert r.port_accounting["truncated_prob"] > 0.1
    assert r.port_accounting["absorption_loss_prob"] == pytest.approx(0.24)
    assert r.apds[0].exact_prob + r.port_accounting["truncated_prob"] == pytest.approx(0.76, abs=1e-12)


def test_api_free_bench_readout_and_edit_rollback(tmp_path):
    from fastapi.testclient import TestClient
    from liangguang.api.server import create_app

    bench = BenchState(components=[source(), optic("QPLATE", 1, id="q"), optic("APD", 2)])
    with TestClient(create_app(tmp_path)) as api:
        payload = api.post("/api/sessions/from-bench", json={"bench": bench.model_dump(mode="json")})
        assert payload.status_code == 200, payload.text
        session = payload.json()
        assert session["simulation_meta"]["multidof"]["completeness_residual"] < 1e-10
        step = api.post(
            f"/api/sessions/{session['session_id']}/step",
            json={"action_type": "set_param", "params": {"component_id": "q", "params": {"q": 0.25}}},
        )
        assert step.status_code == 200, step.text
        corrected = step.json()["observation"]
        assert not corrected["last_action_result"]["ok"]
        assert next(c for c in corrected["bench"]["components"] if c["id"] == "q")["params"].get("q", .5) == .5
