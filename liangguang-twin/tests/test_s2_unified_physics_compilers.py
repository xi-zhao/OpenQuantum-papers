"""End-to-end physics contracts from mounted devices to submitted measurements."""

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from liangguang.api.server import create_app
from liangguang.cli import app
from liangguang.core.optical_graph import bench_to_optical_graph
from liangguang.core.types import BenchState, ComponentSpec, ComponentType
from liangguang.env.environment import LiangGuangEnv
from liangguang.mcp_server import server as mcp
from liangguang.physics.bench_examples import hom_bench, oam_walk_bench, reservoir_bench
from liangguang.physics.layout import compile_physical_layout
from liangguang.physics.multiphoton_bench import simulate_multiphoton_bench
from liangguang.physics.oam_bench import simulate_oam_bench
from liangguang.physics.open_system_bench import simulate_open_system_bench
from liangguang.validation.level1_cross_solver import (
    _qutip_boson_sampling_probs,
    _qutip_oam_walk,
)


def test_hom_source_spectrum_stage_polarization_and_cube():
    b = hom_bench()

    def measurement():
        return simulate_multiphoton_bench(b)["metrics"]

    assert measurement()["hom_visibility"] > 0.95
    b.get_component("stage").params["stage_offset_mm"] = 1
    delayed = measurement()
    assert abs(delayed["delay_fs"]) == pytest.approx(1000 * np.sqrt(2) / 0.299792458)
    assert delayed["indistinguishability"] < 1e-8
    assert delayed["coincidence_probability"] == pytest.approx(0.5)
    b.get_component("stage").params["stage_offset_mm"] = 0.02
    narrow = measurement()["indistinguishability"]
    for c in b.components:
        if c.type == "IF":
            c.params["fwhm_nm"] = 10
    assert measurement()["indistinguishability"] < narrow
    b.get_component("stage").params["stage_offset_mm"] = 0
    b.get_component("cube").params["reflectivity"] = 0.2
    assert measurement()["coincidence_probability"] == pytest.approx(0.6**2)
    b.get_component("cube").params["reflectivity"] = 0.5
    b.get_component("pair").params["idler_pol"] = "V"
    assert measurement()["coincidence_probability"] == pytest.approx(0.5)
    b.components.append(ComponentSpec(id="align", type="HWP", x=3, y=6, params={"angle_deg": 45}))
    b.components.append(ComponentSpec(id="match", type="HWP", x=6, y=3, params={"angle_deg": 0}))
    assert measurement()["coincidence_probability"] < 1e-9
    b = hom_bench()
    del b.components[0].params["fock_photons"]
    b.components[0].params["entangled_state"] = "psi_minus"
    assert measurement()["coincidence_probability"] == pytest.approx(1)


@pytest.mark.parametrize("modes", [3, 4])
def test_physical_splitter_mesh_vs_independent_fock_operators(modes):
    # One horizontal rail and successive illuminated vertical input ports.
    # External port phases of this tree cancel in Fock probabilities.
    b = BenchState(width=24, height=9)

    def place(kind, name, x, y, **params):
        b.components.append(ComponentSpec(id=name, type=kind, x=x, y=y, params=params))

    place("PPKTP", "s0", 1, 5, emit_dir="E", fock_photons=1)
    u = np.eye(modes, dtype=complex)
    for j in range(1, modes):
        x = 1 + 4 * j
        r = 0.17 * j
        place("PPKTP", f"s{j}", x, 1, emit_dir="S", fock_photons=1)
        place("BS", f"cube{j}", x, 5, orientation=chr(92), reflectivity=r)
        place("APD", f"d{j}", x, 8)
        beam_splitter = np.array([[np.sqrt(1 - r), 1j * np.sqrt(r)], [1j * np.sqrt(r), np.sqrt(1 - r)]])
        u[[0, j]] = beam_splitter @ u[[0, j]]
    place("APD", "d0", x + 3, 5)
    graph = bench_to_optical_graph(b)
    layout = compile_physical_layout(graph)
    assert layout.feasible, layout.conflicts
    result = simulate_multiphoton_bench(layout.bench)
    probs = {tuple(row["occupation"]): row["prob"] for row in result["distribution"]}
    reference = _qutip_boson_sampling_probs(u, list(range(modes)))
    assert sum(probs.values()) == pytest.approx(1)
    assert max(abs(probs.get(k, 0) - reference.get(k, 0)) for k in probs.keys() | reference.keys()) < 1e-6


def test_mirror_phase_changes_fock_output():
    def part(name, typ, x, y, **p):
        return ComponentSpec(id=name, type=typ, x=x, y=y, params=p)

    b = BenchState(
        components=[
            part("s", "PPKTP", 1, 6, fock_photons=2),
            part("split", "BS", 3, 6),
            part("fold", "MIRROR", 3, 2),
            part("stage", "MIRROR", 7, 6),
            part("combine", "BS", 7, 2),
            part("a", "APD", 9, 2),
            part("b", "APD", 7, 0),
        ]
    )

    def probability():
        rows = simulate_multiphoton_bench(b)["distribution"]
        return sum(row["prob"] for row in rows if row["occupation"] == [2, 0])

    before = probability()
    b.get_component("stage").params["phase_shift_deg"] = 180
    assert abs(probability() - before) == pytest.approx(1, abs=1e-9)


def test_oam_walk_tensor_and_detector_field():
    b = oam_walk_bench()
    out = simulate_oam_bench(b)
    reference = _qutip_oam_walk((0, 0, 45))
    assert max(abs(reference[r["l"]] - r["prob"]) for r in out["distribution"]) < 1e-6
    intensity = np.array(out["intensity"])
    assert intensity.shape == (36, 36) and intensity.sum() == pytest.approx(1, abs=1e-10)
    assert np.std(out["phase_h_rad"]) > 0.1
    b.get_component("q1").params["clear_aperture_mm"] = 0.8
    clipped = simulate_oam_bench(b)
    assert 0 < clipped["metrics"]["detected_power"] < 0.9
    b.get_component("q1").params["prop_z_mm"] = 1200
    assert not np.allclose(simulate_oam_bench(b)["intensity"], clipped["intensity"])
    b.get_component("q2").y += 1
    assert simulate_oam_bench(b)["metrics"]["qplates"] == 2


@pytest.mark.parametrize("preparation", ["HV", "mixed"])
def test_reversed_shared_bath_is_cptp_and_has_distinct_attractors(preparation):
    b = reservoir_bench()
    states = []
    for direction, label in (("CW", "psi_minus"), ("CCW", "phi_plus")):
        out = simulate_open_system_bench(b, preparation, direction=direction)
        m = out["metrics"]
        states.append(np.array(out["rho_re"]) + 1j * np.array(out["rho_im"]))
        assert m["fidelity_" + label] > 0.92 and m["steady_trace_distance"] < 0.01
        assert m["cptp"] and max(m["trace_error"], m["tp_error"], m["hermiticity_error"]) < 1e-10
        assert m["propagator_error"] < 1e-10
        assert min(m["choi_min_eigenvalue"], m["min_eigenvalue"]) >= -1e-10
        assert min(m["dissipative_gap"], m["floquet_gap"]) > 0
    assert np.linalg.norm(states[0] - states[1], ord="nuc") / 2 > 0.85
    initial = simulate_open_system_bench(b, preparation, total_time=0)
    expected = np.eye(4) / 4 if preparation == "mixed" else np.diag([0, 1, 0, 0])
    assert np.allclose(initial["rho_re"], expected)
    b.get_component("coupler_i").params["reservoir_id"] = "other"
    with pytest.raises(ValueError, match="same bath"):
        simulate_open_system_bench(b)


def submit(mode, bench):
    env = LiangGuangEnv()
    options = {"task_id": mode} if mode.startswith("l5") else {"custom_spec": {"family": mode}}
    assert not env.reset(**options).bench.components
    for c in bench.components:
        params = c.model_dump(mode="json", include={"id", "type", "x", "y", "params"})
        info = env.step(dict(action_type="place_component", params=params))[-1]
        assert info["action_ok"], info
    return env.step(dict(action_type="submit_solution"))[-1]["verification"]


@pytest.mark.parametrize(
    "mode,example",
    [
        ("multiphoton_hom", hom_bench),
        ("oam_walk", oam_walk_bench),
        ("l5_gao_chiral_dissipation", reservoir_bench),
    ],
)
def test_blank_board_submit_and_shortcut_rejection(mode, example):
    b = example()
    report = submit(mode, b)
    assert report["passed"] and report["metrics"]["dual_svg_valid"] and report["metrics"]["build_ready"]
    if mode == "multiphoton_hom":
        b.get_component("stage").params["stage_offset_mm"] = 1
    elif mode == "oam_walk":
        b.get_component("q1").params["oam_delta_deg"] = 0
    else:
        assert report["metrics"]["dynamic_protocol_compiled"] == 1
        b.get_component("control").params["drive_angle_rad"] = 0
    assert not submit(mode, b)["passed"]


@pytest.mark.parametrize(
    "mode,endpoint,solver,example",
    [
        ("multiphoton", "multiphoton", "simulate_multiphoton_bench", hom_bench),
        ("oam", "oam-bench", "simulate_oam_bench", oam_walk_bench),
        ("lindblad", "open-system", "simulate_open_system_bench", reservoir_bench),
    ],
)
@pytest.mark.asyncio
async def test_rest_mcp_cli_run_submitted_bench_and_enforce_blindness(
    mode, endpoint, solver, example, tmp_path, monkeypatch
):
    client = TestClient(create_app(trajectory_dir=tmp_path / "trajs"))
    sid = client.post("/api/sessions", json={"preset_id": "blank"}).json()["session_id"]
    url = f"/api/sessions/{sid}/simulate-{endpoint}"
    b = example()
    assert (
        client.post(f"/api/sessions/{sid}/import-bench", json={"bench": b.model_dump()}).status_code
        == 200
    )
    response = client.post(url)
    assert response.status_code == 200, response.text
    expected = response.json()
    cli = CliRunner().invoke(app, ["bench-physics", "--mode", mode])
    assert cli.exit_code == 0 and json.loads(cli.stdout) == expected
    assert client.post("/api/sessions", json={"custom_spec": {"family": "oam_walk"}}).status_code == 200
    assert client.post(url).status_code == 403

    monkeypatch.setattr(mcp, "_SESSIONS", {})
    sid = json.loads(mcp.reset_episode(preset_id="blank", bench_size=(24, 9)))["session_id"]
    for c in b.components:
        result = json.loads(
            mcp.place_component(sid, c.type.value, c.x, c.y, component_id=c.id, params=c.params)
        )
        assert result["info"]["action_ok"]
    result = await mcp.mcp.call_tool(solver, {"session_id": sid})
    assert not result.is_error
    assert json.loads(result.content[0].text)["backend"] == expected["backend"]
    mcp.reset_episode(task_id="l5_gao_chiral_dissipation")
    with pytest.raises(mcp.ToolError, match="active blind episode"):
        await mcp.mcp.call_tool(solver, {"session_id": sid})


def test_pbs_loss_is_counted_without_postselection():
    b = hom_bench()
    cube = b.get_component("cube")
    cube.type = ComponentType.PBS
    cube.params.update(t_h=0.5, t_v=0.5, transmission=0.4)
    b.get_component("stage").params["stage_offset_mm"] = 1
    m = simulate_multiphoton_bench(b)["metrics"]
    assert m["coincidence_probability"] == pytest.approx(0.5)
    assert m["unconditional_coincidence_probability"] == pytest.approx(0.5 * 0.4**2)
    assert m["full_detection_probability"] == pytest.approx(0.4**2)


def test_spiral_plate_shifts_charge_and_preserves_input_norm():
    b = BenchState(
        components=[
            ComponentSpec(id="s", type="PPKTP", x=0, y=2),
            ComponentSpec(id="plate", type="IF", x=2, y=2, params={"spp_charge": 3}),
            ComponentSpec(id="a", type="APD", x=4, y=2),
        ]
    )
    out = simulate_oam_bench(b, initial_l=-1)
    assert out["distribution"] == [{"l": 2, "prob": 1}]
    assert out["metrics"]["detected_power"] == pytest.approx(1)


@pytest.mark.parametrize("family", ["multiphoton_hom", "oam_walk"])
def test_extended_family_numeric_gym_observation(family):
    from liangguang.env.gym_wrapper import GymnasiumOpticalEnv

    gym = GymnasiumOpticalEnv(obs_mode="numeric_graph")
    obs, info = gym.reset(seed=42, options={"custom_spec": {"family": family}})
    assert gym.observation_space.contains(obs)
    assert info["custom_spec"]["family"] == family
