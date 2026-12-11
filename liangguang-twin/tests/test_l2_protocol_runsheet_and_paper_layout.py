"""Cross-check the optical model, printable inventory and transaction boundaries."""

import json
from io import BytesIO
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from liangguang.api.server import create_app
from liangguang.cli import app
from liangguang.core.optical_graph import bench_to_optical_graph, validate_optical_graph
from liangguang.physics.he2026 import build_he2026
from liangguang.physics.layout import compile_blueprint, render_tiled_physical_mm_pages
from liangguang.physics.presets import build_preset
from liangguang.physics.run_sheet import compile_experiment_run_sheet, select_setting


@pytest.mark.parametrize("ideal", [True, False], ids=["ideal", "catalog"])
def test_ten_settings_and_compatible_marginals(ideal):
    bench = build_he2026(ideal)
    before = bench.model_dump()
    sheet = compile_experiment_run_sheet(bench)
    assert bench.model_dump() == before
    assert sheet["installable"] and len(sheet["settings"]) == 10
    assert sum(len(s["singles"]) for s in sheet["settings"]) == 80
    assert sum(len(s["coincidences"]) for s in sheet["settings"]) == 120
    fixed = {
        c["physical_id"] for c in sheet["hardware"] if c["role"] == "fixed" and c["angle_deg"] is not None
    }
    assert fixed
    probs = {}
    for s in sheet["settings"]:
        assert s["delta_opl_um"] == 0 and s["opl_status"] == "matched" and s["fixed_unchanged"]
        assert all(s["delta_deg"][n] == 0 for n in fixed)
        dark = [c for c in s["coincidences"] if c["apd_a"] == "DB6"]
        assert len(dark) == 2 and all(abs(c["true_rate_hz"]) < 1e-20 < c["accidental_rate_hz"] for c in dark)
        rates = {(c["apd_a"], c["apd_b"]): c["true_rate_hz"] for c in s["coincidences"]}
        probs[s["id"]] = {k: v / sum(rates.values()) for k, v in rates.items()}
        for c in s["coincidences"]:
            assert c["expected_counts"] == pytest.approx(
                (c["true_rate_hz"] + c["accidental_rate_hz"]) * s["integration_time_s"]
            )

    def event(i, j, bobs, alices=(1, 2)):
        return sum(probs[f"A{i}-C{j}"][f"DB{b}", f"DA{a}"] for b in bobs for a in alices)

    k = sum(2 * event(1, j, [3, 4, 5]) - 1 for j in range(1, 6))
    margin = (
        event(2, 3, [1, 2, 6], [2])
        - event(1, 1, [4, 5, 6], [2])
        - event(1, 3, [1, 2, 6], [1])
        - event(2, 1, [1, 2, 3], [2])
    )
    assert k == pytest.approx(sheet["observables"]["K"]) and k > 3.35
    assert margin == pytest.approx(sheet["observables"]["hardy_margin"]) and margin > 0.05
    tol = 1e-10 if ideal else 0.005
    for i in (1, 2):
        for j in range(1, 6):
            assert abs(event(i, j, [4, 5, 6]) - event(i, (j - 2) % 5 + 1, [3, 6])) < tol
            for b in range(1, 7):
                assert abs(event(1, j, [b]) - event(2, j, [b])) < tol
            for a in (1, 2):
                assert abs(event(i, j, range(1, 7), [a]) - event(i, 1, range(1, 7), [a])) < tol
    if ideal:
        # Independent qutrit projectors and four-decimal coefficients from Table 1.
        C = np.array([[-0.1340, 0.0973, -0.5179], [0.2909, -0.2113, -0.7583]])
        C /= np.linalg.norm(C)

        def projector(index):
            phi = 4 * np.pi * index / 5
            v = np.array([np.cos(phi), np.sin(phi), np.sqrt(np.cos(np.pi / 5))])
            return np.outer(v, v) / (v @ v)

        for i, alpha in enumerate([-4.4317, 2.5637], 1):
            for j in range(1, 6):
                first, second = projector(j), projector(j % 5 + 1)
                for a, ket in [(1, [np.cos(alpha), -np.sin(alpha)]), (2, [np.sin(alpha), np.cos(alpha)])]:
                    bob = np.array(ket) @ C
                    for bobs, effect in [
                        ([1, 2], np.eye(3) - first - second),
                        ([3], second),
                        ([4, 5], first),
                    ]:
                        assert event(i, j, bobs, [a]) == pytest.approx(bob @ effect @ bob, abs=1.6e-4)


def test_independent_order_and_partial_selection():
    b = build_he2026()
    settings = b.graph_metadata["protocol"]["settings"]
    del settings[1]["overrides"]["WA2"]
    settings[0]["overrides"]["WA2"] = {"angle_deg": 45}
    assert select_setting(select_setting(b, settings[0]["id"]), settings[1]["id"]) == select_setting(
        b, settings[1]["id"]
    )
    active = select_setting(b, settings[0]["id"])
    _, layout = compile_blueprint(active)
    restored = select_setting(layout.bench, settings[1]["id"])
    assert restored.get_component("WA2").params == b.get_component("WA2").params
    first = compile_experiment_run_sheet(b)["settings"]
    settings.reverse()
    reverse = compile_experiment_run_sheet(b)["settings"]
    for a, z in zip(first, reversed(reverse)):
        for field in ("id", "singles", "coincidences", "angles_deg"):
            assert a[field] == z[field]


@pytest.mark.parametrize(
    "fault", ["bad_member", "fixed_control", "wrong_version", "unknown_pair", "ambiguous_angles"]
)
def test_protocol_validation_and_export_gate(fault):
    b = build_he2026()
    p = b.graph_metadata["protocol"]
    if fault == "bad_member":
        p["modules"][0]["members"].append("missing")
    elif fault == "fixed_control":
        p["settings"][0]["overrides"]["WB2"] = {"angle_deg": 22}
    elif fault == "wrong_version":
        p["schema_version"] = 2
    elif fault == "unknown_pair":
        p["readouts"]["coincidence_pairs"][0][1] = "missing"
    else:
        b.get_component("WB6").params["physical_id"] = "shared"
        p["settings"][0]["overrides"]["shared"] = {"angle_deg": 1}
    assert not validate_optical_graph(bench_to_optical_graph(b)).valid
    s = compile_experiment_run_sheet(b)
    assert not s["installable"] and s["errors"]


def test_fig3_inventory_and_registered_page_geometry():
    b = build_preset("he2026_hardy_kcbs")
    data, layout = compile_blueprint(b, board_size_mm=(1500, 900))
    assert data["export_ok"], data["errors"]
    ids = {o.physical_id for o in layout.physical_optics}
    assert {o.physical_id for o in layout.physical_optics if o.type.value == "BD"} == {
        f"BD{i}" for i in range(1, 12)
    }
    assert len([o for o in layout.physical_optics if o.type.value == "APD"]) == 8
    svg = ET.fromstring(data["schematic_svg"])
    labels = [e.text for e in svg.iter() if e.tag.endswith("}text")]
    assert all(labels.count(f"BD{i}") == 1 for i in range(1, 12))
    assert all(m["label"] in labels for m in b.graph_metadata["protocol"]["modules"])
    assert {"&", "可调波片", "固定波片"} <= set(labels)
    assert {e.get("data-physical-id") for e in svg.iter() if "data-logical-id" in e.attrib} == ids
    marks = []
    for page in render_tiled_physical_mm_pages(layout):
        root = ET.fromstring(page)
        assert (
            root.get("width") == "297mm"
            and root.get("height") == "210mm"
            and root.get("viewBox") == "0 0 297 210"
        )
        marks.append({e.get("data-registration") for e in root.iter() if "data-registration" in e.attrib})
        assert any(e.get("x1") == "12" and e.get("x2") == "112" for e in root.iter())
    assert len(marks[0] & marks[1]) == 2
    assert not compile_experiment_run_sheet(b, board_size_mm=[100, 100])["installable"]


@pytest.mark.parametrize("preset", ["mzi", "quantum_walk_3step"])
def test_single_snapshot_compatibility(preset):
    s = compile_experiment_run_sheet(build_preset(preset))
    assert s["installable"] and [v["id"] for v in s["settings"]] == ["snapshot"]
    _, layout = compile_blueprint(build_preset(preset))
    assert render_tiled_physical_mm_pages(layout)


def test_run_sheet_rest_and_transactional_cli(tmp_path):
    client = TestClient(create_app(trajectory_dir=tmp_path / "traj"))
    session = client.post("/api/sessions", json={"preset_id": "he2026_hardy_kcbs"}).json()
    base = "/api/sessions/" + session["session_id"]
    data = client.get(base + "/run-sheet").json()
    assert data["installable"]
    for fmt in ("md", "html"):
        response = client.get(base + "/run-sheet", params={"format": fmt})
        assert response.status_code == 200
        assert data["version_hash"] in response.text and "DB6" in response.text
    selected = client.post(base + "/select-setting", json={"setting_id": "A2-C3"})
    obs = selected.json()["observation"]
    assert len(obs["coincidences"]) == 12 and obs["bench"]["graph_metadata"]["protocol"]["active_setting"] == "A2-C3"
    assert client.post(base + "/select-setting", json={"setting_id": "missing"}).status_code == 422
    tiled = client.get(base + "/dual-blueprint?board_width_mm=1500&board_height_mm=900&tiled=zip")
    assert tiled.status_code == 200 and len(ZipFile(BytesIO(tiled.content)).namelist()) > 1
    out = tmp_path / "delivery"
    cli = CliRunner()
    args = ["run-sheet", "--preset", "he2026_hardy_kcbs", "--out", str(out)]
    success = cli.invoke(app, args)
    assert success.exit_code == 0, success.output
    rows = json.loads((out / "bom.json").read_text())
    sheet = json.loads((out / "run_sheet.json").read_text())
    ids = {r["physical_id"] for r in rows}
    assert ids
    for name in ("physical_mm.svg", "schematic.svg"):
        root = ET.parse(out / name).getroot()
        assert root.get("data-version-hash") == sheet["version_hash"]
        assert {e.get("data-physical-id") for e in root.iter() if "data-physical-id" in e.attrib} == ids
    current = (out / "bom.json").resolve()
    assert cli.invoke(app, args + ["--board-width-mm", "100", "--board-height-mm", "100"]).exit_code == 1
    assert (out / "bom.json").resolve() == current
    assert list((out / "tiled_pages").glob("*.svg"))
