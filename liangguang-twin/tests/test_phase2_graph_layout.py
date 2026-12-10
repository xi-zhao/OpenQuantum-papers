"""End-to-end optical graph audits against analytic probabilities and phase scans."""

import json
import math
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy.linalg import expm

from liangguang.api.server import create_app
from liangguang.core.optical_graph import (
    OpticalGraph,
    OpticalNode,
    add_bd_rail_layer,
    add_detector_bank,
    add_mzi_core,
    add_polarization_analyzer,
    add_source_chain,
    bench_to_optical_graph,
    validate_optical_graph,
)
from liangguang.core.types import Action, ActionType, ComponentType as T
from liangguang.env.environment import LiangGuangEnv
from liangguang.mcp_server import server as mcp
from liangguang.physics.engine import QuantumOpticsEngine
from liangguang.physics.experiment_design import optimize_optical_graph_continuous
from liangguang.physics.jones import hwp_matrix, qwp_matrix
from liangguang.physics.layout import (
    compile_physical_layout,
    render_physical_mm_blueprint_svg,
    render_schematic_svg,
)
from liangguang.physics.paper_benches import _decompose_su2_to_qhq


def sic():
    graph = OpticalGraph(graph_id="four-crystal-sic", family="bd_array", breadboard_stock="36x14")
    add_source_chain(graph, rail=2, with_lens=True)
    split = math.degrees(math.acos(math.sqrt(2 / 3))) / 2
    for rails, coins in [
        ([2], {}),
        ([2, 3], {2: 22.5, 3: 45}),
        ([3, 4], {3: 22.5}),
        ([3, 4], {3: split, 4: 45}),
    ]:
        add_bd_rail_layer(graph, rails, coins, "V", 1)
    add_polarization_analyzer(
        graph, rail=4, qwp_angle_deg=36.24626, hwp_angle_deg=130.62313, reflected_clearance=2
    )
    cube = next(n for n in graph.nodes if n.type == T.PBS)
    cube.params.update(t_h=1.0, t_v=0.0)
    add_detector_bank(graph, [2, 3])
    return graph


def checked(graph):
    result = compile_physical_layout(graph)
    assert result.feasible, result.conflicts
    return result


def test_four_crystal_sic():
    graph = sic()
    layout = checked(graph)
    devices = layout.physical_optics
    assert len([o for o in devices if o.type == T.BD]) == 4
    assert len({o.physical_id for o in devices}) == len(devices) < len(graph.nodes)
    for optic in devices:
        assert optic.hole_mm == tuple(25 * v for v in optic.hole_xy)
    crystal = next(o for o in devices if o.type == T.BD and len(o.logical_node_ids) == 2)
    assert abs(crystal.beam_axes_mm[1][1] - crystal.beam_axes_mm[0][1]) == 4.0
    rays = [[1, 0]] + [[1 / math.sqrt(3), math.sqrt(2 / 3) * np.exp(2j * np.pi * k / 3)] for k in range(3)]
    # Absolute incident probabilities, including independently specified device insertion losses.
    base = 0.985 * 0.96 * 0.99 * 0.92 * 0.94 * (0.65 + 0.35 * 0.96)
    eta = base * np.array(
        [0.992 * 0.985**2, 0.992**3 * 0.985**4, 0.992**5 * 0.985**4 * 0.985, 0.992**5 * 0.985**4 * 0.985]
    )
    maximum = 0.0
    for label, ket in zip("HVDARL", [[1, 0], [0, 1], [1, 1], [1, -1], [1, 1j], [1, -1j]]):
        layout.bench.get_component("ppktp").params["initial_pol"] = label
        sim = QuantumOpticsEngine().simulate(layout.bench, deterministic_counts=True)
        measured = {d.detector_id: d.exact_prob for d in sim.apds}
        probs = np.array([measured[k] for k in ("apd_2", "apd_3", "an_t_APD", "an_r_APD")])
        ideal = np.array([abs(np.vdot(v, ket)) ** 2 / (2 * np.vdot(ket, ket).real) for v in rays])
        maximum = max(maximum, np.max(np.abs(probs - eta * ideal)))
    print(f"SIC six-state maximum absolute error {maximum:.10g}")
    assert maximum < 1e-6


def yang_lee(dispersion_matched=False):
    phi = math.pi * 0.38
    matrix = expm(
        -0.2 * np.array([[1j * math.sin(phi), math.cos(phi)], [math.cos(phi), -1j * math.sin(phi)]])
    )
    u, s, vh = np.linalg.svd(matrix)

    def qhq(prefix, unitary):
        return [
            OpticalNode(node_id=f"{prefix}{i}", type=t, params={"angle_deg": v})
            for i, (t, v) in enumerate(zip([T.QWP, T.HWP, T.QWP], _decompose_su2_to_qhq(unitary)))
        ]

    graph = OpticalGraph(graph_id="yang-lee", family="mzi", breadboard_stock="32x12")
    add_source_chain(graph, rail=6, with_lens=True)
    ppbs = OpticalNode(
        node_id="attenuator",
        type=T.PBS,
        params={"t_h": 1.0, "t_v": (s[1] / s[0]) ** 2, "beam_dump_reflected": True},
    )
    inserts = qhq("v", vh) + [ppbs] + qhq("u", u)
    reference = []
    if dispersion_matched:
        # Q(0)H(0)Q(0) is identity up to phase; a unity PPBS matches the cube substrate.
        reference = [
            OpticalNode(
                node_id="ref_" + n.node_id,
                type=n.type,
                params=(
                    {"t_h": 1.0, "t_v": 1.0, "beam_dump_reflected": True}
                    if n.type == T.PBS
                    else {"angle_deg": 0.0}
                ),
            )
            for n in inserts
        ]
        graph.protocol["match_absolute_carrier_opl"] = True
    add_mzi_core(graph, reference, inserts)
    evo = next(n for n in graph.nodes if n.node_id == "M_evo")

    def jones(triplet):
        a, b, c = [n.params["angle_deg"] for n in triplet]
        return qwp_matrix(c) @ hwp_matrix(b) @ qwp_matrix(a)

    optical = jones(inserts[-3:]) @ np.diag([1.0, s[1] / s[0]]) @ jones(inserts[:3])
    evo.params["phase_shift_deg"] = np.degrees(np.angle(np.vdot(optical, matrix)))
    if dispersion_matched:
        evo.params["stage_offset_mm"] = 3.0
    add_detector_bank(graph, [3])
    end = next(n for n in graph.nodes if n.node_id == "BS2")
    add_detector_bank(graph, [end.rail - 1], stage=end.stage_hint, prefix="north_", direction="N")
    return graph


def test_mzi_group_delay_and_fringe():
    graph = yang_lee()
    layout = checked(graph)
    report = layout.opl_summary
    assert 2 < report["stage_offset_mm"] < 25
    assert report["delta_opl_um"] < 1
    mirror = layout.bench.get_component("M_ref")

    def visibility():
        samples = []
        for phase in range(0, 360, 15):
            mirror.params["phase_shift_deg"] = phase
            sim = QuantumOpticsEngine().simulate(layout.bench, deterministic_counts=True)
            samples.append(sim.apds[0].exact_prob)
        return np.ptp(samples) / (max(samples) + min(samples))

    aligned = visibility()
    mirror.params["stage_offset_mm"] += 1
    shifted = visibility()
    print(
        f"MZI stage {report['stage_offset_mm']:.8f} mm, residual {report['delta_opl_um']:.8f} um, fringe {aligned:.8f} -> {shifted:.8f}"
    )
    assert aligned > 0.95 and shifted == pytest.approx(0, abs=1e-12)
    failed = compile_physical_layout(graph, stage_travel_mm=2.0)
    assert not failed.feasible and "STAGE_TRAVEL_EXCEEDED" in {c.code for c in failed.conflicts}


def test_sharing_occlusion_and_bom():
    graph = OpticalGraph(graph_id="rails", family="bd_array", breadboard_stock="24x9")
    add_source_chain(graph)
    add_bd_rail_layer(graph, [0], {}, "V", 1)
    add_bd_rail_layer(graph, [0, 1], {0: 22.5, 1: 22.5}, "V", 1)
    grouped = checked(graph)
    plates = [o for o in grouped.physical_optics if o.type == T.HWP]
    assert len(plates) == 1 and len(plates[0].logical_node_ids) == 2
    waveplates = [n for n in graph.nodes if n.type == T.HWP]
    waveplates[1].params["angle_deg"] = 45
    assert "PHYSICAL_SETTING_CONFLICT" in {c.code for c in validate_optical_graph(graph).conflicts}
    waveplates[1].physical_id = waveplates[1].node_id
    layout = checked(graph)
    plates = [o for o in layout.physical_optics if o.type == T.HWP]
    assert len({o.station_index for o in plates}) == 2
    for theme in ("print", "dark"):
        physical = ET.fromstring(render_physical_mm_blueprint_svg(layout, theme=theme))
        assert physical.get("width").endswith("mm") and physical.get("height").endswith("mm")
        assert "100 mm" in "".join(physical.itertext())
        rows = [n.attrib["data-physical-id"] for n in physical.iter() if "data-physical-id" in n.attrib]
        assert rows == [o.physical_id for o in layout.physical_optics]
    ET.fromstring(render_schematic_svg(graph, layout))
    for n in waveplates:
        n.params["clear_aperture_mm"] = 0.2
    assert any(c.code == "APERTURE_EXCEEDED" for c in compile_physical_layout(graph).conflicts)


def test_all_declared_controls_and_rest_mcp(tmp_path, monkeypatch):
    graph = OpticalGraph(graph_id="many-knobs", family="general", breadboard_stock="28x9")
    add_source_chain(graph, rail=4, with_lens=True)
    for i in range(13):
        graph.nodes.append(
            OpticalNode(
                node_id=f"w{i}",
                type=T.HWP,
                stage_hint=4 + i,
                rail=4,
                params={"angle_deg": 1.0 + i},
                tunable_params=["angle_deg"],
            )
        )
    add_polarization_analyzer(graph, rail=4, hwp_angle_deg=0)
    result = optimize_optical_graph_continuous(graph, "apd_distribution", [0.8, 0.2], max_iter=2)
    assert len(result["optimized_params"]) == len(result["robustness"]) == 13
    assert result["after"]["loss"] < result["before"]["loss"]
    print(
        f"13 controls TVD {result['before']['loss']:.8f} -> {result['after']['loss']:.8f}; worst drift {result['max_loss_increase']:.8f}"
    )
    assert result["lens_recommendation"]
    env = LiangGuangEnv()
    env.reset(preset_id="blank")
    action = Action(action_type=ActionType.APPLY_OPTICAL_GRAPH, params={"graph": graph.model_dump()})
    assert env.step(action)[-1]["action_ok"]
    monkeypatch.setenv("LIANGGUANG_BLUEPRINT_DIR", str(tmp_path))
    mcp._SESSIONS[env.episode_id] = env
    try:
        assert json.loads(mcp.apply_optical_graph(env.episode_id, graph.model_dump_json()))["info"][
            "action_ok"
        ]
        files = json.loads(mcp.export_dual_blueprint(env.episode_id, str(tmp_path)))
        assert len(json.loads((tmp_path / (env.episode_id + "_bom.json")).read_text())) == len(graph.nodes)
        assert len(files) == 3
    finally:
        del mcp._SESSIONS[env.episode_id]
    client = TestClient(create_app(tmp_path / "trajs"))
    response = client.post("/api/optical-graph/compile", json=graph.model_dump())
    assert response.status_code == 200 and response.json()["physical_layout"]["feasible"]
    sid = client.post("/api/sessions", json={"preset_id": "blank"}).json()["session_id"]
    assert client.post(f"/api/sessions/{sid}/step", json=action.model_dump()).json()["info"]["action_ok"]
    drawings = client.get(f"/api/sessions/{sid}/dual-blueprint").json()
    assert drawings["physical_layout_summary"]["feasible"]
    ET.fromstring(drawings["schematic_svg"])
    ET.fromstring(drawings["physical_mm_svg"])


def test_challenge_atomic_rejection():
    env = LiangGuangEnv()
    env.reset(task_id="l1_qw_coin_calibration")
    snapshot = env.bench.model_dump()
    graph = OpticalGraph(graph_id="removed", breadboard_stock="36x14")
    info = env.step(Action(action_type=ActionType.APPLY_OPTICAL_GRAPH, params={"graph": graph.model_dump()}))[
        -1
    ]
    assert not info["action_ok"]
    assert {"BREADBOARD_STOCK", "LOCKED_COMPONENT_DELETED"} <= {c["code"] for c in info["layout_conflicts"]}
    assert snapshot == env.bench.model_dump() and env.step_count == 1


def test_absolute_carrier_and_group_match():
    g = yang_lee(dispersion_matched=True)
    layout = checked(g)
    report = layout.opl_summary
    assert report["stage_offset_mm"] == pytest.approx(3.0)
    assert abs(report["carrier_opl_difference_um"]) < 1.0
    assert abs(report["group_opl_difference_um"]) < 1.0
    # Independently recompute both arm lengths from physical intersections.
    points = {n: o.beam_axes_mm[i] for o in layout.physical_optics for i, n in enumerate(o.logical_node_ids)}

    def length(route):
        return sum(math.dist(points[a], points[b]) for a, b in zip(route, route[1:]))

    assert length(["BS1", "M_ref", "BS2"]) == pytest.approx(length(["BS1", "M_evo", "BS2"]))
    for i, a in enumerate(layout.physical_optics):
        for b in layout.physical_optics[:i]:
            assert any(
                abs(a.hole_mm[k] - b.hole_mm[k]) >= (a.mount_footprint_mm[k] + b.mount_footprint_mm[k]) / 2
                for k in (0, 1)
            )
    g = yang_lee()
    g.protocol["match_absolute_carrier_opl"] = True
    assert any(c.code == "DISPERSION_COMPENSATION_REQUIRED" for c in compile_physical_layout(g).conflicts)


def test_challenge_budget_and_hidden_round_trip():
    env = LiangGuangEnv()
    env.reset(task_id="l3_single_qubit_qst")
    before = env.bench.model_copy(deep=True)
    graph = bench_to_optical_graph(env.observe().bench)

    def apply():
        return env.step(
            Action(action_type=ActionType.APPLY_OPTICAL_GRAPH, params={"graph": graph.model_dump()})
        )[-1]

    assert apply()["action_ok"]
    assert all(env.bench.get_component(c.id).hidden_params == c.hidden_params for c in before.components)
    # A logical component still consumes its own budget even when hardware is shared.
    env.task.spec.max_total_components = len(graph.nodes)
    graph.nodes.extend(
        [
            OpticalNode(
                node_id=f"extra{i}",
                type=T.HWP,
                physical_id="same",
                stage_hint=6,
                rail=i,
                params={"angle_deg": 0, "clear_aperture_mm": 32},
            )
            for i in (2, 3)
        ]
    )
    previous = env.bench.model_dump()
    info = apply()
    assert not info["action_ok"]
    assert "TOTAL_COMPONENT_BUDGET_EXCEEDED" in {v["code"] for v in info["layout_conflicts"]}
    assert env.bench.model_dump() == previous


def test_grid_routing_without_hints_and_invalid_ports():
    g = OpticalGraph.model_validate(
        {
            "graph_id": "free",
            "nodes": [
                {"node_id": "source", "type": "PPKTP"},
                {"node_id": "split", "type": "PBS"},
                {"node_id": "A", "type": "APD"},
                {"node_id": "B", "type": "APD"},
            ],
            "edges": [
                {"src_node": "source", "src_port": "signal", "dst_node": "split"},
                {"src_node": "split", "src_port": "t", "dst_node": "A"},
                {"src_node": "split", "src_port": "r", "dst_node": "B"},
            ],
        }
    )
    layout = checked(g)
    assert len(QuantumOpticsEngine().simulate(layout.bench).apds) == 2
    g.edges[1].src_port = "o"
    assert not validate_optical_graph(g).valid

    # Passive analyzer fragments can be routed and reimported before attaching a source.
    passive = OpticalGraph.model_validate(
        {
            "graph_id": "fragment",
            "nodes": [{"node_id": "wp", "type": "HWP"}, {"node_id": "apd", "type": "APD"}],
            "edges": [{"src_node": "wp", "src_port": "out", "dst_node": "apd"}],
        }
    )
    assert bench_to_optical_graph(checked(passive).bench).edges == passive.edges


def test_entangled_round_trip():
    from liangguang.physics.presets import preset_bell_chsh

    bench = preset_bell_chsh()
    bench.ambient_temp_c = 19.3
    bench.integration_time_s = 0.23
    g = bench_to_optical_graph(bench)
    g.breadboard_stock = "36x14"
    layout = checked(g)
    assert g.family == "entangled_dual_arm"
    assert {e.arm for e in g.edges} == {"idler", "signal"}
    recompiled = checked(bench_to_optical_graph(layout.bench))
    assert recompiled.physical_optics == layout.physical_optics
    assert layout.bench.ambient_temp_c == 19.3 and layout.bench.integration_time_s == 0.23
    engine = QuantumOpticsEngine()
    expected = engine.simulate(bench, deterministic_counts=True)
    actual = engine.simulate(layout.bench, deterministic_counts=True)
    assert [p.exact_prob for p in actual.coincidences] == [p.exact_prob for p in expected.coincidences]
    assert actual.chsh_exact == expected.chsh_exact


def test_stage_phase_and_ppbs_controls():
    g = yang_lee()
    for n in g.nodes:
        if n.node_id == "M_ref":
            n.tunable_params = ["stage_offset_mm", "phase_shift_deg"]
            n.params["stage_offset_mm"] = 40.0
        if n.node_id == "attenuator":
            n.tunable_params = ["t_v"]
    res = optimize_optical_graph_continuous(g, "max_contrast", max_iter=1)
    assert {p["param"] for p in res["robustness"]} == {"stage_offset_mm", "phase_shift_deg", "t_v"}
    for p in res["optimized_params"]:
        if p["param"] == "stage_offset_mm":
            assert abs(p["after"]) <= 25 and p["before"] == 25.0
        elif p["param"] == "t_v":
            assert 0 <= p["after"] <= 1
    assert res["physical_layout"].feasible


def test_parallel_walkoff_and_board_overflow():
    g = OpticalGraph(graph_id="reversed", family="bd_array", breadboard_stock="24x9")
    add_source_chain(g, rail=2)
    add_bd_rail_layer(g, [2], {2: 22.5}, "H", 1)
    add_bd_rail_layer(g, [2, 3], {2: 22.5, 3: 22.5}, "V", -1)
    add_detector_bank(g, [1, 2, 3], with_fc_smf=False)
    layout = checked(g)
    assert layout.opl_summary["same_direction"] and len(layout.opl_summary["normalized_stations"]) == 1
    assert all(c.params["displacement_dir"] == 1 for c in layout.bench.components if c.type == T.BD)
    g = sic()
    g.breadboard_stock = "16x9"
    layout = compile_physical_layout(g)
    assert not layout.feasible and "BOARD_SIZE_EXCEEDED" in {v.code for v in layout.conflicts}
