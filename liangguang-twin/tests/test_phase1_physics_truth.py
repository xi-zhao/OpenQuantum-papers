"""Independent checks at optical ports, detector readouts and challenge interfaces."""

import math
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import qutip as qt
from fastapi.testclient import TestClient

from liangguang.api.server import create_app
from liangguang.core.types import BenchState, ComponentSpec, ComponentType, Direction
from liangguang.env.environment import LiangGuangEnv
from liangguang.mcp_server import server as mcp
from liangguang.physics.engine import QuantumOpticsEngine, _WavePacket
from liangguang.physics.manufacturability import (
    analyze_mount_collisions,
    analyze_multipath_opl,
    generate_blueprint_svg,
)
from liangguang.physics.paper_templates import build_paper_bench, list_paper_templates
from liangguang.physics.presets import preset_mzi


def ports(bench):
    result = QuantumOpticsEngine().simulate(bench, deterministic_counts=True)
    return np.array([a.exact_prob for a in result.apds])


def test_yang_lee_phase_scan_block_and_restore():
    bench = build_paper_bench("P18-Gao2024-YangLee")
    ref = bench.get_component("m_up")
    evolution = bench.get_component("m_lo")
    offset = ref.params["stage_offset_mm"]

    def scan():
        values = []
        for phase in range(0, 360, 45):
            ref.params["phase_shift_deg"] = phase
            values.append(ports(bench))
        ref.params["phase_shift_deg"] = 0
        return np.array(values)

    aligned = scan()
    assert np.all(np.ptp(aligned, axis=0) / (aligned.max(axis=0) + aligned.min(axis=0)) > 0.97)
    ref.params["stage_offset_mm"] += 1
    shifted = scan()
    assert np.all(np.ptp(shifted, axis=0) < 1e-7)
    diagnostic = analyze_multipath_opl(bench)
    assert diagnostic["opl_status"] == "mismatched"
    assert diagnostic["max_total_mismatch_um"] == pytest.approx(math.sqrt(2) * 1000, abs=0.6)
    ref.params["stage_offset_mm"] = offset
    np.testing.assert_allclose(scan(), aligned, atol=1e-8)
    ref.params["transmission"] = 0
    arm_a = scan()
    assert np.ptp(arm_a, axis=0).max() == 0
    ref.params["transmission"] = 1
    evolution.params["transmission"] = 0
    arm_b = scan()
    assert np.ptp(arm_b, axis=0).max() == 0
    np.testing.assert_allclose(arm_a + arm_b, shifted, atol=2e-8)
    assert analyze_multipath_opl(bench)["max_total_mismatch_um"] == 0

    # A half-wavelength OF OPTICAL PATH swaps the bright and dark fringes.
    evolution.params["transmission"] = 1
    ref.params["stage_offset_mm"] += 0.000810 / (2 * math.sqrt(2))
    np.testing.assert_allclose(ports(bench), aligned[4], atol=1e-4)


def test_p18_absolute_partition_function():
    bench = build_paper_bench("P18-Gao2024-YangLee")
    phi = math.pi * 0.38
    target = (-0.2 * (math.cos(phi) * qt.sigmax() + 1j * math.sin(phi) * qt.sigmaz())).expm()
    scale = np.linalg.norm(target.full(), ord=2)
    east = 0.92 * 0.94 * (0.65 + 0.35 * 0.96)
    north = 0.995 * 0.92
    gain = 0.985 * 0.96 * 0.99**3 * 0.995 * math.sqrt(0.992**6 * 0.985) * 0.996
    z = 0.0
    for pol in ("H", "V"):
        bench.get_component("ppktp").params["initial_pol"] = pol
        pe, pn = ports(bench)
        z += scale * (pe / east - pn / north) / gain
    assert z == pytest.approx(target.tr().real, abs=2e-5)


@pytest.mark.parametrize("label,ket", list(zip("HVDARL", ([1, 0], [0, 1], [1, 1], [1, -1], [1, 1j], [1, -1j]))))
def test_sic_fixed_ports_absolute_clicks_and_no_click(label, ket):
    bench = build_paper_bench("P02-Bian2015-SICPOVM")
    bench.get_component("ppktp").params["initial_pol"] = label
    result = QuantumOpticsEngine().simulate(bench, deterministic_counts=True)
    ket = np.array(ket) / np.linalg.norm(ket)
    tetrahedron = [[1, 0]] + [[1 / math.sqrt(3), math.sqrt(2 / 3) * np.exp(2j * np.pi * k / 3)] for k in range(3)]
    ideal = np.array([0.5 * abs(np.vdot(v, ket)) ** 2 for v in tetrahedron])
    eta = (
        0.985
        * 0.96
        * 0.99
        * 0.92
        * np.array([0.992**plates * 0.985**crystals for plates, crystals in [(1, 2), (3, 4), (5, 5), (5, 5)]])
    )
    outputs = {a.detector_id: a for a in result.apds}
    arrival = np.array([outputs[f"apd_{i}"].exact_prob for i in range(4)])
    click = np.array([outputs[f"apd_{i}"].signal_rate_hz / 50000 for i in range(4)])
    np.testing.assert_allclose(arrival, eta * ideal, atol=1e-6)
    np.testing.assert_allclose(click, 0.65 * eta * ideal, atol=1e-6)
    ledger = result.port_accounting
    assert ledger["absorption_loss_prob"] == pytest.approx(1 - sum(eta * ideal), abs=1e-6)
    assert 1 - click.sum() == pytest.approx(ledger["absorption_loss_prob"] + 0.35 * arrival.sum(), abs=1e-6)
    assert ledger["completeness_residual"] < 1e-9


def test_escaped_dump_absorption_and_operator_closure():
    bench = BenchState(
        width=5,
        height=5,
        components=[
            ComponentSpec(id="source", type="PPKTP", x=0, y=2, params={"initial_pol": "D"}),
            ComponentSpec(
                id="loss",
                type="PBS",
                x=1,
                y=2,
                params={"t_h": 1, "t_v": 0, "beam_dump_reflected": True, "transmission": 0.8},
            ),
            ComponentSpec(id="bs", type="BS", x=2, y=2, params={"orientation": "/", "transmission_loss": 0}),
            ComponentSpec(id="a", type="APD", x=4, y=2),
        ],
    )
    sim = QuantumOpticsEngine().simulate(bench)
    assert sim.port_accounting == pytest.approx(
        dict(
            detected_prob=0.2,
            rejected_dump_prob=0.4,
            escaped_edge_prob=0.2,
            absorption_loss_prob=0.2,
            truncated_prob=0,
            completeness_residual=0,
        ),
        abs=1e-12,
    )
    assert {(b.reason, b.arm, b.pol_label) for b in sim.dangling_beams} == {
        ("beam_dump", "signal", "V"),
        ("escaped_edge", "signal", "H"),
    }
    cut = QuantumOpticsEngine(max_hops=2).simulate(bench)
    assert cut.port_accounting["truncated_prob"] == pytest.approx(0.4)
    assert cut.port_accounting["completeness_residual"] < 1e-12
    assert any(b.reason == "truncated" for b in cut.dangling_beams)


def test_psd_gaussian_packet_instrument():
    rng = np.random.default_rng(229)
    mats = rng.normal(size=(4, 2, 2)) + 1j * rng.normal(size=(4, 2, 2))
    delays = np.array([0.0, 32.4, 81.0, 162.0])
    coherence = np.array([0.2, 0.95, 0.64, 0.9])
    modes = np.array([1.0, 0.9, 0.85, 0.82])
    packets = [
        _WavePacket(
            1, 1, Direction.E, "signal", m, geom_opl_um=t, coherence=c, mode_quality=q, coherence_length_um=100.0
        )
        for m, t, c, q in zip(mats, delays, coherence, modes)
    ]
    g = np.sqrt(np.outer(coherence * modes, coherence * modes)) * np.exp(
        -4 * np.log(2) * ((delays[:, None] - delays) / 100) ** 2
    )
    np.fill_diagonal(g, 1.0)
    rho = np.array([[0.4, 0.2j], [-0.2j, 0.6]])
    expected = sum(g[i, j] * mats[i] @ rho @ mats[j].conj().T for i in range(4) for j in range(4))
    actual, _, _ = QuantumOpticsEngine()._combine_detector_packets(packets, rho)
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    assert np.linalg.eigvalsh(actual).min() >= 0


def test_two_photon_mzi_delay_affects_coincidences():
    bench = preset_mzi()
    source = bench.get_component("ppktp_mzi")
    source.params.update(spdc_mode="entangled", idler_dir="S", entangled_state="phi_plus")
    bench.components.append(ComponentSpec(id="herald", type="APD", x=source.x, y=source.y + 1))
    # H/V would acquire different Jones phases in the single-arm waveplates.
    # Use the symmetric interferometer to isolate temporal distinguishability.
    bench.components = [c for c in bench.components if c.id not in ("hwp_upper", "qwp_upper")]
    mirror = bench.get_component("m_lower")
    mirror.params.update(stage_offset_mm=0, piezo_nm=0)

    def rates():
        sim = QuantumOpticsEngine().simulate(bench)
        rho = np.array(sim.two_qubit_rho_re) + 1j * np.array(sim.two_qubit_rho_im)
        assert np.linalg.eigvalsh(rho).min() >= -1e-8
        assert sim.port_accounting["completeness_residual"] < 1e-8
        return {c.apd_a: c.exact_prob for c in sim.coincidences}

    high = rates()
    mirror.params["stage_offset_mm"] = 1.0
    low = rates()
    assert high["apd_bright"] > 100 * high["apd_dark"]
    assert low["apd_bright"] / low["apd_dark"] == pytest.approx(1 / 0.995, abs=1e-6)


def test_truncated_and_empty_trace_never_certify_matching():
    bench = preset_mzi()
    for kwargs in ({"max_hops": 3}, {"max_rays": 4}):
        report = analyze_multipath_opl(bench, **kwargs)
        assert report["opl_status"] == "unknown" and not report["all_matched"]
    bench.components = [c for c in bench.components if c.type == ComponentType.APD]
    assert analyze_multipath_opl(bench)["opl_status"] == "unknown"


def test_printable_blueprint_full_bom_and_shared_optics():
    bench = build_paper_bench("P01-Xue2015-Revival")
    svg = ET.fromstring(generate_blueprint_svg(bench))
    w, h = [float(svg.get(key).removesuffix("mm")) for key in ("width", "height")]
    assert svg.get("width").endswith("mm") and svg.get("height").endswith("mm")
    assert list(map(float, svg.get("viewBox").split())) == [0, 0, w, h]
    texts = set(svg.itertext())
    assert {"100 mm", *[f"{c.id} ({c.type.value})" for c in bench.components]} <= texts
    holes = svg.findall(".//{*}circle[@r='1.9']")
    scale = float(svg.find("{*}g").get("transform")[6:-1])
    assert (float(holes[1].get("cx")) - float(holes[0].get("cx"))) * scale == pytest.approx(25)
    c1 = ComponentSpec(id="a", type="HWP", x=1, y=1, params={"angle_deg": 0})
    c2 = c1.model_copy(update={"id": "b", "y": 2}, deep=True)
    shared = BenchState(components=[c1, c2])
    assert analyze_mount_collisions(shared)["collision_count"] == 1
    for c in shared.components:
        c.params.update(physical_id="plate", clear_aperture_mm=30)
    assert analyze_mount_collisions(shared)["shared_rail_count"] == 1
    assert analyze_mount_collisions(shared)["physical_groups"]["plate"]["ready"]
    assert "按经核实共用口径计 1 件" in generate_blueprint_svg(shared)
    shared.components.append(c2.model_copy(update={"id": "c", "y": 3}, deep=True))
    assert analyze_mount_collisions(shared)["shared_rail_count"] == 0
    shared.components.pop()
    c2.params["angle_deg"] = 22.5
    assert analyze_mount_collisions(shared)["collision_count"] == 1


def test_hidden_observation_oracles_and_real_scan_budget(monkeypatch, tmp_path):
    env = LiangGuangEnv()
    obs = env.reset(task_id="l3_single_qubit_qst")
    assert obs.beams and all(b.intensity == b.h_fraction == b.v_fraction == 0.5 for b in obs.beams)
    env.bench.components = [c for c in env.bench.components if c.type != ComponentType.APD]
    env.last_sim = env.engine.simulate(env.bench)
    obs = env.observe()
    assert obs.dangling_beams and all(b.intensity == 0.5 and b.pol_label == "SUPER" for b in obs.dangling_beams)
    assert env.observe_compact()["port_accounting"] == obs.port_accounting == {}
    monkeypatch.setitem(mcp._SESSIONS, "blind", env)
    with pytest.raises(ValueError, match="sandbox"):
        mcp.sweep_2d_parameters("blind", "x", "angle_deg", "y", "angle_deg")
    with pytest.raises(ValueError, match="sandbox"):
        mcp.inverse_design_experiment("blind")
    env.task.spec.blind_mode = True
    with pytest.raises(ValueError):
        mcp.list_paper_templates("blind")
    with pytest.raises(ValueError):
        mcp.list_paper_templates()
    with pytest.raises(ValueError):
        mcp.load_shared_design("blind", "anything")
    client = TestClient(create_app(trajectory_dir=tmp_path))
    session = client.post("/api/sessions", json={"task_id": "l3_single_qubit_qst"}).json()
    assert session["simulation_meta"] == {} and session["verification"] is None
    prefix = "/api/sessions/" + session["session_id"]
    assert (
        client.post(prefix + "/sweep-2d", json=dict(comp_x_id="x", param_x="a", comp_y_id="y", param_y="a")).status_code
        == 403
    )
    assert client.post(prefix + "/inverse-design", json={}).status_code == 403
    env.reset(task_id="l3_single_qubit_qst")
    hwp = next(c for c in env.bench.components if c.type == ComponentType.HWP)
    _, _, _, _, info = env.step(
        dict(action_type="scan_waveplate", params=dict(component_id=hwp.id, num_points=-1, integration_time_s=0.01))
    )
    assert info["action_ok"] and env.integration_used_s == pytest.approx(0.05)


def test_stock_boards_and_template_provenance():
    env = LiangGuangEnv()
    for size in [(16, 9), (24, 9), (28, 9), (32, 12)]:
        obs = env.reset(preset_id="blank", bench_size=size)
        assert (obs.bench.width, obs.bench.height) == size
    with pytest.raises(ValueError):
        env.reset(preset_id="blank", bench_size=(1024, 1024))
    for item in list_paper_templates():
        assert "功能等效实现" in item["implementation_note"]
        assert set(item["devices_used"]) == {c.type.value for c in build_paper_bench(item["id"]).components}
