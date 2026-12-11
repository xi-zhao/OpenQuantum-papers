"""Physical build and diagnostic contracts on authored optics, with faults in SI-derived units."""

import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from liangguang.core.optical_graph import bench_to_optical_graph
from liangguang.core.types import BenchState, ComponentSpec
from liangguang.physics.engine import QuantumOpticsEngine
from liangguang.physics.jones import hwp_matrix
from liangguang.physics.layout import compile_physical_layout, dual_blueprint, write_dual_blueprint
from liangguang.physics.manufacturability import analyze_mount_collisions, analyze_multipath_opl
from liangguang.physics.presets import preset_mzi


def optic(name, kind, x, y, **params):
    return ComponentSpec(id=name, type=kind, x=x, y=y, params=params)


def rails():
    # Two parallel-input crystals at x=6 share an exit axis into the coin at y=4.
    parts = [
        optic("s", "PPKTP", 1, 3, spdc_mode="entangled", idler_dir="N"),
        optic("alice", "APD", 1, 1),
        optic("split", "BD", 3, 3),
    ]
    for row, angle in [(3, 45), (4, 135)]:
        parts.extend([optic(f"coin{row}", "HWP", 5, row, angle_deg=angle), optic(f"bd{row}", "BD", 6, row)])
    parts.extend(optic(f"d{row}", "APD", 10, row) for row in [3, 4, 5])
    return BenchState(width=16, height=12, components=parts)


@pytest.mark.parametrize("angle", [-45, 0, 45, 90, 135, 180])
def test_special_angles(angle):
    j = hwp_matrix(angle)
    assert np.count_nonzero(j) == 2 and set(j.ravel()) <= {-1, 0, 1}
    z, x = np.diag([1, -1]), np.array([[0, 1], [1, 0]])
    assert np.array_equal(j, (z, x, -z, -x)[(angle // 45) % 4])
    for matrix in [
        hwp_matrix(angle + 1e-6),
        hwp_matrix(angle + 0.01),
        hwp_matrix(45, 0.001),
        hwp_matrix(44, zero_offset_deg=1),
    ]:
        assert np.count_nonzero(matrix) > 2


def test_opl_zero_and_faults():
    three_modes = rails()
    three_modes.components.remove(three_modes.get_component("alice"))
    three_modes.get_component("s").params = {"initial_pol": "D"}
    three_modes.components.extend(
        [
            optic("analyzer", "HWP", 8, 4),
            optic("polarizer", "PBS", 9, 4, t_h=1, t_v=0, beam_dump_reflected=True),
        ]
    )
    for angle in range(5, 55, 5):
        three_modes.get_component("analyzer").params["angle_deg"] = angle + 0.5
        report = analyze_multipath_opl(three_modes)
        assert report["max_total_mismatch_um"] == 0 and report["all_matched"]
        assert {r["status"] for r in report["detector_reports"]} == {
            "verified_dark_port",
            "multipath_matched",
        }
    b = preset_mzi()

    def measure():
        r = analyze_multipath_opl(b)["detector_reports"][0]
        (pair,) = r["path_pairs"]
        # Fix the sign to lower-arm minus upper-arm, independent of queue order.
        sign = 1 if "m_lower" in r["paths"][pair["path_indices"][0]]["mirrors"] else -1
        return sign * pair["delta_total_um"], r

    baseline, r = measure()
    assert r["status"] == "multipath_matched" and abs(baseline) < 1
    mirror = b.get_component("m_lower")
    datum = mirror.params["stage_offset_mm"]
    for sign in [-1, 1]:
        mirror.params["stage_offset_mm"] = datum + sign
        total, r = measure()
        assert total - baseline == pytest.approx(sign * 1414.21, abs=1)
        assert r["status"] == "mismatched" and r["target_mirror_id"] == "m_lower"
        assert r["recommended_mirror_shift_um"] == pytest.approx(-sign * 1000, abs=1.0)
    mirror.params["stage_offset_mm"] = datum
    b.components.append(optic("extra", "HWP", 9, 3, angle_deg=0))
    for transmission in [1, 1e-10]:
        b.get_component("extra").params["transmission"] = transmission
        total, r = measure()
        assert total - baseline == pytest.approx(-830.454, abs=1)
        assert abs(total) == pytest.approx(830.8, abs=1)
        assert r["target_mirror_id"] == "m_lower" and r["recommended_mirror_shift_um"] > 0
    for mirror in ["m_upper", "m_lower"]:
        b.get_component(mirror).params["stage_travel_mm"] = 0.01
    assert measure()[1]["recommended_mirror_shift_um"] is None
    for limit in [{"max_hops": 3}, {"max_rays": 4}]:
        rep = analyze_multipath_opl(b, **limit)
        assert not rep["all_matched"]
        assert {r["status"] for r in rep["detector_reports"]} == {"truncated_or_unknown"}


def test_local_crystals_and_axes():
    b = rails()
    layout = compile_physical_layout(bench_to_optical_graph(b))
    assert layout.feasible, layout.conflicts
    (shared,) = [o for o in layout.physical_optics if len(o.logical_node_ids) > 1]
    assert set(shared.logical_node_ids) == {"bd3", "bd4"}
    assert abs(shared.beam_axes_mm[1][1] - shared.beam_axes_mm[0][1]) == 4
    assert shared.hole_mm == tuple(25 * x for x in shared.hole_xy)
    audit = analyze_mount_collisions(b)
    assert audit["physical_optics"] == [o.model_dump() for o in layout.physical_optics]
    assert len([o for o in layout.physical_optics if o.type.value == "HWP"]) == 2
    incompatible = b.model_copy(deep=True)
    incompatible.get_component("bd3").hidden_params["phase_fault_deg"] = 1.0
    assert not dual_blueprint(incompatible)["export_ok"]
    for name in ("bd3", "bd4"):
        incompatible.get_component(name).params["physical_id"] = "shared"
    assert "PHYSICAL_SETTING_CONFLICT" in {e["code"] for e in dual_blueprint(incompatible)["errors"]}
    graph = bench_to_optical_graph(b)
    for n in graph.nodes:
        if n.node_id in ("bd3", "bd4"):
            n.params["clear_aperture_mm"] = 1
    assert not compile_physical_layout(graph).feasible


def test_illegal_merged_sources():
    # Two consecutive crystals on the same input track both populate y=3 via e.
    b = BenchState(
        components=[
            optic("s", "PPKTP", 1, 2),
            optic("a", "BD", 3, 2),
            optic("b", "BD", 5, 2),
            optic("target", "APD", 7, 3),
        ]
    )
    layout = compile_physical_layout(bench_to_optical_graph(b))
    (conflict,) = layout.conflicts
    assert conflict.code == "PORT_FAN_IN" and set(conflict.node_ids) == {"a", "b", "target"}
    assert "target.in" in conflict.message
    opposing = BenchState(
        components=[
            optic("left", "PPKTP", 1, 2, fock_photons=1),
            optic("right", "PPKTP", 9, 2, emit_dir="W", fock_photons=1),
            optic("target", "APD", 6, 2),
        ]
    )
    (conflict,) = compile_physical_layout(bench_to_optical_graph(opposing)).conflicts
    assert conflict.code == "PORT_FAN_IN" and set(conflict.node_ids) == {"left", "right", "target"}
    graph = bench_to_optical_graph(rails())
    edges = [e for e in graph.edges if e.dst_node == "d4"]
    graph.edges.append(edges[0].model_copy(update={"dst_node": "alice"}))
    assert "PORT_FAN_OUT" in {c.code for c in compile_physical_layout(graph).conflicts}


def test_remote_and_perpendicular_rails():
    b = BenchState(
        width=16,
        height=15,
        components=[
            optic("source", "PPKTP", 2, 1, spdc_mode="entangled", idler_dir="S"),
            optic("turn", "MIRROR", 2, 9, orientation=chr(92)),
            optic("north", "BD", 8, 1),
            optic("south", "BD", 8, 9),
            optic("a", "APD", 11, 1),
            optic("b", "APD", 11, 9),
        ],
    )
    graph = bench_to_optical_graph(b)
    layout = compile_physical_layout(graph, board_size_mm=(1000, 900))
    assert layout.feasible, layout.conflicts
    assert {o.physical_id for o in layout.physical_optics if o.type.value == "BD"} == {"north", "south"}
    b.components.append(optic("vertical", "BD", 2, 5))
    b.components.append(optic("idle_exit", "APD", 3, 7))
    layout = compile_physical_layout(bench_to_optical_graph(b), board_size_mm=(1000, 900))
    assert layout.feasible, layout.conflicts
    xy = {n: p for o in layout.physical_optics for n, p in zip(o.logical_node_ids, o.beam_axes_mm)}
    assert xy["idle_exit"][0] - xy["vertical"][0] == 4


def test_narrow_plate_and_bypass_clearance():
    from liangguang.physics.presets import preset_quantum_walk_3step

    b = preset_quantum_walk_3step()
    layout = compile_physical_layout(bench_to_optical_graph(b))
    strip = next(o for o in layout.physical_optics if o.type.value == "HWP" and o.narrow_strip_spec)
    spec = strip.narrow_strip_spec
    assert spec["clear_width_mm"] == strip.clear_aperture_mm and spec["adjustment_margin_mm"] >= 0
    plate = b.get_component(strip.logical_node_ids[0])
    plate.params["clear_aperture_mm"] = 25
    blocked = compile_physical_layout(bench_to_optical_graph(b))
    assert "RAIL_OCCLUSION" in {c.code for c in blocked.conflicts}


def test_transactional_board_and_consistency(tmp_path):
    b = BenchState(width=60, height=16, components=[optic("s", "PPKTP", 1, 2), optic("d", "APD", 55, 2)])
    small = dual_blueprint(b)
    assert not small["export_ok"] and small["required_board_mm"][0] > 900
    assert any("d" in e["node_ids"] for e in small["errors"])
    assert not write_dual_blueprint(small, tmp_path, "board")["export_ok"]
    assert not list(tmp_path.rglob("*bom.json"))
    success = dual_blueprint(b, board_size_mm=(1600, 900))
    assert success["export_ok"]
    files = write_dual_blueprint(success, tmp_path, "board")
    bom = json.loads(Path(files["bom_json"]).read_text())
    assert {o["physical_id"] for o in bom} == {"s", "d"}
    for key in ["schematic_svg", "physical_mm_svg"]:
        assert {
            e.get("data-physical-id") for e in ET.parse(files[key]).iter() if e.get("data-physical-id")
        } == {"s", "d"}
    latest = (tmp_path / "board_bom.json").resolve()
    for invalid in [small, dual_blueprint(BenchState()), dict(success, physical_mm_svg="<svg/>")]:
        assert not write_dual_blueprint(invalid, tmp_path, "board")["export_ok"]
        assert (tmp_path / "board_bom.json").resolve() == latest
    b.components[1].x = 4
    newer = dual_blueprint(b)
    assert newer["export_ok"] and newer["physical_layout_summary"]["breadboard_mm"][0] < 1600
    write_dual_blueprint(newer, tmp_path, "board")
    assert latest != (tmp_path / "board_bom.json").resolve() and json.loads(latest.read_text()) == bom


def test_full_dark_coincidences():
    parts = [
        optic("s", "PPKTP", 2, 7, spdc_mode="entangled", idler_dir="N"),
        optic("splitA", "PBS", 2, 3, orientation="/"),
        optic("A1", "APD", 6, 3),
        optic("A2", "APD", 2, 1),
    ]
    for i in range(5):
        row = 7 + i
        parts.append(optic(f"bd{i}", "BD", 4 + 3 * i, row))
        if i:
            parts.append(optic(f"wave{i}", "HWP", 3 + 3 * i, row, angle_deg=0 if i == 4 else 22.5))
        parts.append(optic("DB6" if i == 4 else f"B{i}", "APD", 22, row))
    parts.append(optic("B5", "APD", 22, 12))
    b = BenchState(width=25, height=16, components=parts)
    s = QuantumOpticsEngine().simulate(b, deterministic_counts=True)
    singles = {p.detector_id: p for p in s.apds}
    assert len(s.coincidences) == 12 and singles["DB6"].arm == "signal"
    dark = [c for c in s.coincidences if c.apd_a == "DB6"]
    assert len(dark) == 2
    for c in dark:
        assert c.true_rate_hz == c.exact_prob == 0
        assert (
            c.accidental_rate_hz
            == singles["DB6"].total_rate_hz
            * singles[c.apd_b].total_rate_hz
            * (b.coincidence_window_ns * 1e-9)
            > 0
        )
    dark_report = next(r for r in analyze_multipath_opl(b)["detector_reports"] if r["detector_id"] == "DB6")
    assert dark_report["status"] == "verified_dark_port"
    b.graph_metadata["expected_bright_ports"] = ["DB6"]
    assert not analyze_multipath_opl(b)["all_matched"]


def test_independent_same_mode_collision():
    from liangguang.core.optical_graph import OpticalEdge, OpticalGraph, OpticalNode

    graph = OpticalGraph(
        graph_id="collision",
        nodes=[
            OpticalNode(node_id=n, type=t, stage_hint=x, rail=1)
            for n, t, x in [("a", "HWP", 1), ("b", "HWP", 3), ("target", "APD", 9)]
        ],
        edges=[OpticalEdge(src_node=n, src_port="out", dst_node="target") for n in ("a", "b")],
    )
    (conflict,) = compile_physical_layout(graph).conflicts
    assert conflict.code == "PORT_FAN_IN" and set(conflict.node_ids) == {"a", "b", "target"}


def test_declared_arms_survive_layout_round_trip():
    b = BenchState(
        components=[
            optic("s", "PPKTP", 3, 3, spdc_mode="entangled", idler_dir="N"),
            optic("lit", "APD", 6, 3),
            optic("param", "APD", 8, 8, arm="signal"),
            optic("meta", "APD", 9, 8),
        ],
        graph_metadata={"detector_arms": {"meta": "idler"}},
    )
    layout = compile_physical_layout(bench_to_optical_graph(b), board_size_mm=(1200, 900))
    assert layout.feasible
    for bench in (b, layout.bench):
        sim = QuantumOpticsEngine().simulate(bench)
        assert {(c.apd_a, c.apd_b) for c in sim.coincidences} == {("lit", "meta"), ("param", "meta")}
    assert dual_blueprint(layout.bench)["physical_layout_summary"]["breadboard_mm"] == (1200.0, 900.0)


def test_concurrent_publish_and_staging_failure(monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from liangguang.physics import layout

    def make(name):
        return dual_blueprint(BenchState(components=[optic("s", "PPKTP", 1, 1), optic(name, "APD", 4, 1)]))

    versions = [make(n) for n in ("left", "right")]
    with ThreadPoolExecutor(max_workers=2) as pool:
        published = list(pool.map(lambda d: write_dual_blueprint(d, tmp_path, "plan"), versions))
    for bundle, name in zip(published, ("left", "right")):
        paths = [Path(v) for v in bundle.values()]
        assert len({p.parent for p in paths}) == 1
        assert {r["physical_id"] for r in json.loads(Path(bundle["bom_json"]).read_text())} == {"s", name}
    before = (tmp_path / "plan_bom.json").resolve()
    verify = layout._verify_blueprint
    count = 0

    def fail_readback(*args):
        nonlocal count
        count += 1
        if count == 2:
            raise ValueError("Injected readback failure")
        return verify(*args)

    monkeypatch.setattr(layout, "_verify_blueprint", fail_readback)
    result = write_dual_blueprint(versions[0], tmp_path, "plan")
    assert not result["export_ok"] and (tmp_path / "plan_bom.json").resolve() == before
    assert len(list(tmp_path.glob(".plan-*/bom.json"))) == 2
