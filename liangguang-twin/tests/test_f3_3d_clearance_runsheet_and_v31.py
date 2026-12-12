"""Sprint F3 regression tests for the exported artifacts seen by an experimentalist."""

import base64
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pytest

from liangguang import __version__
from liangguang.core.types import BenchState
from liangguang.physics.gaussian_3d import trace_3d_gaussian_bench
from liangguang.physics.layout import dual_blueprint
from liangguang.physics.manufacturability import diagnose_bench_manufacturability
from liangguang.physics.multidof_presets import MULTIDOF_PRESETS, optic, source
from liangguang.physics.run_sheet import compile_experiment_run_sheet, export_experiment_run_sheet

ROOT = Path(__file__).resolve().parents[1]


def preset(key):
    return MULTIDOF_PRESETS["dof_" + key]["builder"]()


def test_three_dimensional_rays_survive_reordering_and_export(tmp_path):
    bench = preset("3d_2d_walk")
    expected = trace_3d_gaussian_bench(bench)
    bench.components.reverse()
    actual = trace_3d_gaussian_bench(bench)
    assert expected["apd_arrival_probs"] == actual["apd_arrival_probs"]
    assert len(actual["apd_arrival_probs"]) == 9
    assert actual["branch_profile"] == expected["branch_profile"]
    report = diagnose_bench_manufacturability(bench)
    for cid in expected["apd_arrival_probs"]:
        branches = report["beam_envelopes"][cid]["branches"]
        assert {p["layer"] for p in branches} == {bench.get_component(cid).z}
        assert {p["wx_mm"] for p in branches} == {
            p["wx_mm"] for p in actual["branch_profile"] if p["component_id"] == cid
        }
    paths = export_experiment_run_sheet(bench, tmp_path)
    assert paths["export_ok"], paths
    rows = json.loads(Path(paths["bom_json"]).read_text())
    plate = next(o for o in rows if o["physical_id"] == "HWP-5-0-0")
    assert [p[2] for p in plate["beam_axes_mm"]] == [100, 104]
    assert plate["required_vertical_mm"] == 5.5
    assert plate["post_height_mm"] == 102
    assert [p["gaussian_radius_mm"] for p in plate["beam_envelopes"]] == pytest.approx(
        [
            max(pt["wx_mm"], pt["wy_mm"])
            for pt in expected["branch_profile"]
            if pt["component_id"] == "HWP-5-0-0"
        ]
    )
    svg = ET.parse(paths["physical_mm_svg"])
    assert {float(e.get("data-height-mm")) for e in svg.findall(".//*[@data-station='HWP-5-0-0']")} == {
        100,
        104,
    }
    assert sorted(
        float(p.get("r")) for p in svg.findall(".//*[@data-gaussian-station='HWP-5-0-0']")
    ) == pytest.approx(sorted(r["gaussian_radius_mm"] for r in plate["beam_envelopes"]))
    assert svg.findall(".//*[@data-post-height-mm]") and svg.findall(".//*[@data-vertical-clearance-mm]")
    assert {float(e.get("data-z-out-mm")) for e in svg.findall(".//*[@data-beam-to]")} == {100, 104, 108}
    bench.get_component("s").params["waist_um"] = 25
    assert not dual_blueprint(bench)["mechanical_clearance_verified"]


@pytest.mark.parametrize(
    "diameter, height, ok", [(2, None, False), (16, None, True), (2, 5.49, False), (2, 5.5, True)]
)
def test_vbd_common_window_and_strip(diameter, height, ok):
    bd = optic("BD", 2, walkoff_axis="V", span_z=True, transmission=1, clear_aperture_mm=diameter)
    if height is not None:
        bd.params["vertical_clear_aperture_mm"] = height
    b = BenchState(components=[source(initial_pol="D"), bd, optic("APD", 4), optic("APD", 6, z=1)])
    for data in (dual_blueprint(b), compile_experiment_run_sheet(b)):
        assert data["export_ok"] == data["installable"] == data["mechanical_clearance_verified"] == ok
        assert data["topology_verified"] and data["interface_and_calibration_ready"]
        if not ok:
            assert any(
                e["code"] == "VERTICAL_APERTURE_EXCEEDED" and "5.5 mm" in e["message"] for e in data["errors"]
            )


def test_shared_circular_window_must_clear_corners():
    b = preset("3d_2d_walk")
    for c in b.components:
        if c.x == 8:
            c.params["clear_aperture_mm"] = 10
    assert any(e["code"] == "APERTURE_EXCEEDED" for e in dual_blueprint(b)["errors"])
    for c in b.components:
        if c.x == 8:
            c.params["vertical_clear_aperture_mm"] = 10
    assert dual_blueprint(b)["mechanical_clearance_verified"]


@pytest.mark.parametrize("kind", ["HWP", "QWP"])
def test_explicit_cross_layer_aperture(kind):
    plate = optic(kind, 3, span_z_levels=[1], clear_aperture_mm=3)
    b = BenchState(
        components=[
            source(initial_pol="D"),
            optic("BD", 2, walkoff_axis="V"),
            plate,
            optic("APD", 4),
            optic("APD", 6, z=1),
        ]
    )
    d = dual_blueprint(b)
    assert not d["export_ok"] and d["errors"][0]["node_ids"] == [plate.id]
    plate.params["vertical_clear_aperture_mm"] = 6
    # At this station the traced radius exceeds the 0.75 mm design floor.
    assert not dual_blueprint(b)["mechanical_clearance_verified"]
    plate.params["vertical_clear_aperture_mm"] = 6.5
    assert dual_blueprint(b)["installable"]


@pytest.mark.parametrize("key", MULTIDOF_PRESETS)
def test_reference_export_vs_installable_and_protocol_denominators(key, tmp_path):
    b = MULTIDOF_PRESETS[key]["builder"]()
    d = dual_blueprint(b)
    result = export_experiment_run_sheet(b, tmp_path)
    assert d["export_ok"] and result["export_ok"], result
    s = json.loads((tmp_path / "run_sheet.json").read_text())
    assert s["checkpoints"] and s["readouts"]["targets"] and s["observables"]
    assert d["readiness"] == s["readiness"]
    assert s["topology_verified"] and s["mechanical_clearance_verified"] and s["numerical_converged"]
    assert s["completeness_residual"] < 1e-6 and s["numerical_truncation_prob"] <= 1e-6
    assert not s["lab_bench_verified"]
    pending = {"DELAY_LINE", "EOM", "PULSE_SHAPER", "WDM", "SQUEEZER", "HOMODYNE"}
    ready = not any(c.type.value in pending for c in b.components)
    assert d["installable"] == s["installable"] == s["interface_and_calibration_ready"] == ready
    for row in s["hardware"]:
        envelope = row["type"] in pending
        assert row["hardware_class"] == ("fiber_rf_envelope" if envelope else "free_space_m6")
        assert row["interface_status"] == (
            "placeholder_envelope_review_required" if envelope else "catalog_ready"
        )
    obs = s["observables"]
    labels = ["拓扑", "机械净空", "接口标定", "实台"]
    if not ready:
        labels.append("设计预留占位")
    if "3d" in key:
        assert len(obs) == 9 and sum(obs.values()) == pytest.approx(1)
        assert next(row for row in s["hardware"] if row["physical_id"] == "HWP-5-0-0")["beam_axes_mm"] == [
            [175, 17, 100],
            [175, 17, 104],
        ]
        labels.extend(["H-BD", "V-BD", "100 / 104 / 108 mm"])
    if "cglmp" in key:
        assert len(obs) == 4 and list(obs.values()) == pytest.approx([1] * 4)
        assert all(
            len(row[1:-1]) == 9 and sum(row[1:-1]) == pytest.approx(1)
            for row in s["protocol_tables"][0]["rows"]
        )
        labels.extend(["反射式 SLM", "衍射级次", "SMF", "归一分母"])
    if "franson" in key:
        assert obs["delta_t_zero_mass"] == pytest.approx(0.5)
        assert obs["delta_t_zero_visibility"] == pytest.approx(0.5)
        assert obs["central_slot_mass"] == pytest.approx(0.25)
        assert obs["central_slot_visibility"] == pytest.approx(1)
        assert obs["gated_chsh"] == pytest.approx(2 * math.sqrt(2))
        assert obs["jittered_gate_chsh"] < obs["gated_chsh"]
        assert len(s["protocol_tables"][0]["rows"]) == 9
        labels.extend(["t_A", "t_B", "Δt = 0", "双端中央门", "泵同步", "2.828427"])
    if "qfp" in key:
        assert obs["bin_1"] == pytest.approx(0.487382, abs=5e-7)
        assert obs["0rest"] == pytest.approx(0.512698, abs=5e-7)
        assert obs["end_to_end_throughput"] == pytest.approx(obs["subspace_success"] * 10**-1.25)
        labels.extend(["0.487382", "0.512698", "97.47%", "5.48%", "12.5 dB", "Vπ", "Waveshaper"])
    if "cv_epr" in key:
        cv = [row["multidof"]["cv"] for row in s["settings"]]
        assert [v["epr"]["duan_simon_normalized"] for v in cv] == pytest.approx([0.502377] * 4, abs=1e-6)
        assert [v["epr_at_lo"]["duan_simon_normalized"] for v in cv] == pytest.approx(
            [0.5024, 4.2323, 7.9621, 4.2323], abs=5e-5
        )
        labels.extend(["epr_at_lo", "XP", "PX", "4.2323", "7.9621", "1 SNU", "LO 锁相"])
    for fmt in ("html", "md"):
        body = (tmp_path / f"run_sheet.{fmt}").read_text()
        assert all(label in body for label in labels)


def test_v31_wheel_record_and_studio(tmp_path):
    assert __version__ == "4.0.0"
    subprocess.run(["uv", "build", "--wheel", "--out-dir", str(tmp_path)], cwd=ROOT, check=True)
    with ZipFile(tmp_path / "liangguang_twin-4.0.0-py3-none-any.whl") as wheel:
        prefix = "liangguang_twin-4.0.0.dist-info/"
        assert b"Version: 4.0.0" in wheel.read(prefix + "METADATA")
        assert "liangguang/_bundled/frontend_dist/index.html" in wheel.namelist()
        assert "liangguang/physics/readiness.py" in wheel.namelist()
        assert any(
            "含探测器抖动".encode() in wheel.read(f) or b"Jittered" in wheel.read(f)
            for f in wheel.namelist()
            if f.endswith(".js")
        )
        records = list(csv.reader(wheel.read(prefix + "RECORD").decode().splitlines()))
        assert {r[0] for r in records} == set(wheel.namelist())
        for name, digest, size in records:
            if name == prefix + "RECORD":
                continue
            content = wheel.read(name)
            assert len(content) == int(size)
            assert digest == "sha256=" + base64.urlsafe_b64encode(
                hashlib.sha256(content).digest()
            ).decode().rstrip("=")
