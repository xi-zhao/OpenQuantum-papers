"""Blind-channel interventions exercise the submitted optics and the public entry points."""

import json
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from fastapi.testclient import TestClient

from liangguang.agents.frontier_benchmark import PRIMARY, SOLVERS, run_frontier_ablation, solve_frontier
from liangguang.api.server import create_app
from liangguang.core.types import BenchState, ComponentSpec, ComponentType as T
from liangguang.env.environment import LiangGuangEnv
from liangguang.env.gym_wrapper import GymnasiumOpticalEnv
from liangguang.mcp_server import server as mcp
from liangguang.physics.presets import preset_bell_chsh
from liangguang.tasks.curriculum import build_task_instance, list_task_specs
from liangguang.tasks.frontier import FRONTIER_TASK_REGISTRY
from liangguang.verifier.verifier import RLVRVerifier


@pytest.mark.parametrize("task_id", FRONTIER_TASK_REGISTRY)
def test_blind_discovery_and_reset(task_id, monkeypatch):
    env = LiangGuangEnv()
    obs = env.reset(task_id=task_id, seed=42)
    assert obs.bench.components == [] and obs.tier == "L5" and env.task.spec.blind_mode
    assert len(list_task_specs()) == 15 and len(list_task_specs(include_frontier=True)) == 21
    assert len(json.loads(mcp.list_frontier_tasks())) == 6
    assert obs.max_steps and obs.max_photon_budget and obs.max_integration_s
    monkeypatch.setitem(mcp._SESSIONS, "active-l5", env)
    for call, args in [
        (mcp.list_paper_templates, ("active-l5",)),
        (mcp.list_shared_designs, ()),
        (mcp.sweep_2d_parameters, ("active-l5", "c", "angle", "d", "angle")),
        (mcp.inverse_design_experiment, ("active-l5",)),
        (mcp.load_shared_design, ("active-l5", "x")),
    ]:
        with pytest.raises(ValueError):
            call(*args)
    with pytest.raises(ValueError, match="Submit"):
        env.verify()


def test_frozen_calibration_and_batch_rollback():
    env = LiangGuangEnv()
    env.reset(task_id=PRIMARY[0])

    def edit(verb, **params):
        return env.step(dict(action_type=verb, params=params))[-1]["action_ok"]

    assert edit("place_component", type="APD", x=2, y=2, id="d")
    assert not edit("set_param", component_id="d", param="quantum_efficiency", value=0.99)
    assert not edit(
        "batch_edit",
        operations=[
            dict(op="place", type="HWP", x=1, y=1),
            dict(op="set", component_id="d", params={"rel_efficiency": 0.5}),
        ],
    )
    assert len(env.bench.components) == 1 and env.bench.components[0].params["quantum_efficiency"] == 0.65


@pytest.fixture(scope="module")
def primary_report():
    return run_frontier_ablation(PRIMARY, [42])


def score(task, bench):
    return RLVRVerifier().verify(build_task_instance(task, seed=42), bench)


@pytest.mark.parametrize("task_id", PRIMARY)
def test_live_synthesis_and_denominators(primary_report, task_id):
    rows = [r for r in primary_report["rows"] if r["task_id"] == task_id]
    assert {r["solver_name"] for r in rows} == set(SOLVERS)
    trials = [r for r in primary_report["runs"] if r["task_id"] == task_id]
    for row, trial in zip(rows, trials):
        assert trial["sim_calls"] <= primary_report["max_sim_calls"]
        assert trial["steps"] <= primary_report["max_steps"]
        assert (
            0 <= row["build_ready_rate"] <= row["manufacturable_pass_rate"] <= row["physics_pass_rate"] <= 1
        )
        assert sum(row["failure_taxonomy"].values()) == 1 - int(trial["build_ready"])
        assert row["physics_wilson95"][0] <= row["physics_pass_rate"] <= row["physics_wilson95"][1] + 1e-12
    winner = trials[-1]
    assert winner["physics_passed"] and winner["manufacturable"] and winner["build_ready"]
    assert ET.fromstring(winner["schematic_svg"]).tag.endswith("}svg")
    assert ET.fromstring(winner["physical_mm_svg"]).get("width").endswith("mm")
    assert winner["metrics"]["hard_collisions"] == 0
    assert not trials[0]["build_ready"]


def test_sic_port_swap_and_trivial_splitter(primary_report):
    result = next(r for r in primary_report["runs"] if r["task_id"] == PRIMARY[0] and r["build_ready"])
    b = BenchState.model_validate(result["bench"])
    a, c = [b.get_component(k) for k in ("p0", "p1")]
    a.id, c.id = c.id, a.id
    assert score(PRIMARY[0], b).metrics["max_prob_err"] > 0.02
    b.components = [
        ComponentSpec(id="src", type=T.PPKTP, x=0, y=2),
        ComponentSpec(id="cube", type=T.PBS, x=2, y=2),
        ComponentSpec(id="p0", type=T.APD, x=3, y=2),
        ComponentSpec(id="p1", type=T.APD, x=2, y=0),
    ]
    assert not score(PRIMARY[0], b).passed


@pytest.mark.parametrize("setting", [{"stage_offset_mm": 1.0}, {"transmission": 0.0}])
def test_reference_path_counterexamples(primary_report, setting):
    result = next(r for r in primary_report["runs"] if r["task_id"] == PRIMARY[1] and r["build_ready"])
    assert result["metrics"]["abs_err"] < 0.05 and result["metrics"]["blocked_fringe"] < 0.02
    assert result["metrics"]["shifted_fringe"] < 0.02
    b = BenchState.model_validate(result["bench"])
    ref = b.get_component("M_ref")
    if "stage_offset_mm" in setting:
        ref.params["stage_offset_mm"] += setting["stage_offset_mm"]
    else:
        ref.params.update(setting)
    assert not score(PRIMARY[1], b).passed


@pytest.mark.parametrize(
    "task,change", [("l5_xue_revival_qw", "straight"), ("l5_xiao_nhse_walk", "lossless")]
)
def test_walk_interventions(task, change):
    solved = solve_frontier(task, seed=42)
    assert solved["build_ready"]
    b = BenchState.model_validate(solved["bench"])
    for c in b.components:
        if c.type == T.HWP and change == "straight":
            c.params["angle_deg"] = 0
        if c.type == T.PBS and change == "lossless":
            c.params.update(t_h=1.0, t_v=1.0)
    report = score(task, b)
    assert not report.passed
    if change == "straight":
        assert report.metrics["intermediate_distribution_error"] > 0.04
    else:
        assert report.metrics["rejected_dump_prob"] == 0


def reciprocal_switch():
    b = BenchState(width=36, height=14)

    def add(cid, kind, x, y, **params):
        b.components.append(ComponentSpec(id=cid, type=kind, x=x, y=y, params=params))

    for x, t in enumerate((T.PPKTP, T.DM, T.IF, T.LENS)):
        add(t.value, t, x, 8)
    add("tap", T.BS, 5, 8, orientation="/")
    add("p0", T.APD, 5, 10)
    add("loop", T.BS, 9, 8, orientation="/")
    for name, x, y, orient in [("right", 15, 8, "/"), ("top", 15, 3, "\\"), ("left", 9, 3, "/")]:
        add(name, T.MIRROR, x, y, orientation=orient)
    add("a", T.HWP, 11, 8, slot_id="slot_A")
    add("b", T.HWP, 13, 8, slot_id="slot_B")
    add("tap2", T.BS, 9, 10, orientation="\\")
    add("p1", T.APD, 9, 12)
    return b


def test_single_use_loop_and_duplicate_rejection():
    b = reciprocal_switch()
    assert score("l5_zhu_quantum_switch", b).passed
    b.components.append(ComponentSpec(id="copy", type=T.HWP, x=14, y=8, params={"slot_id": "slot_A"}))
    report = score("l5_zhu_quantum_switch", b)
    assert not report.passed and report.metrics["strict_single_use"] == 0


def test_static_entanglement_rejected_despite_real_coincidences():
    b = preset_bell_chsh()
    for c in b.components:
        if c.type == T.APD:
            c.params = {}
        if c.type == T.PPKTP:
            c.params = {"spdc_mode": "entangled", "emit_dir": "E", "idler_dir": "S"}
    b.components.append(
        ComponentSpec(
            id="filter", type=T.PBS, x=6, y=2, params={"t_h": 0.9, "t_v": 0.6, "beam_dump_reflected": True}
        )
    )
    report = score("l5_gao_chiral_dissipation", b)
    assert not report.passed and report.metrics["static_source_rejected"] == 1
    assert (
        report.metrics["direction_trace_distance"] == 0 and report.metrics["dynamic_protocol_compiled"] == 0
    )
    assert report.metrics["unconditional_pair_success"] > 0


def test_numeric_ppo_actions_and_padding():
    env = GymnasiumOpticalEnv(task_id=PRIMARY[0], obs_mode="numeric_graph")
    obs, _ = env.reset(seed=42)
    assert env.observation_space.contains(obs)
    for kind, x in [(T.PPKTP, 0), (T.APD, 2)]:
        obs = env.step(np.array([0, list(T).index(kind), 0, x, 4, 0]))[0]
        assert env.observation_space.contains(obs)
    assert obs["adjacency"][0, 1] and obs["detector_readouts"][0, 0]
    obs, _, done, _, _ = env.step(dict(action_type="submit_solution"))
    assert done and env.observation_space.contains(obs) and not obs["action_mask"].any()
    for kw in ({"compact_obs": True}, {"obs_mode": "compact_json"}, {}):
        assert isinstance(GymnasiumOpticalEnv(**kw).reset()[0], str)


def test_frontier_rest_and_live_report(tmp_path):
    client = TestClient(create_app(tmp_path / "trajectories"))
    assert len(client.get("/api/tasks").json()) == 15
    assert len(client.get("/api/tasks?include_frontier=true").json()) == 21
    assert len(client.get("/api/frontier/tasks").json()) == 6
    sid = client.post("/api/sessions", json={"task_id": PRIMARY[0]}).json()["session_id"]
    assert client.post(f"/api/sessions/{sid}/verify").status_code == 403
    assert client.get("/api/workspaces", params={"session_id": sid}).status_code == 403
    assert len(client.get("/api/frontier/benchmark/latest").json()["rows"]) == 18
    drawings = client.get(f"/api/sessions/{sid}/dual-blueprint").json()
    assert ET.fromstring(drawings["physical_mm_svg"]).get("height").endswith("mm")
    report = client.post("/api/frontier/benchmark", json={"tasks": [PRIMARY[0]], "seeds": [42]}).json()
    assert len(report["rows"]) == 3 and "runs" not in report
    assert report == client.get("/api/frontier/benchmark/latest").json()


def test_physics_can_pass_a_mechanically_impossible_submission(primary_report):
    trial = next(r for r in primary_report["runs"] if r["task_id"] == PRIMARY[0] and r["build_ready"])
    bench = BenchState.model_validate(trial["bench"])
    next(c for c in bench.components if c.type == T.HWP).params["clear_aperture_mm"] = 0.1
    report = score(PRIMARY[0], bench)
    assert report.metrics["physics_passed"] == 1
    assert report.metrics["manufacturable"] == report.metrics["build_ready"] == 0
    assert not report.passed


def test_budget_stops_optimizer_before_submission():
    result = solve_frontier(PRIMARY[0], max_steps=2, max_sim_calls=5)
    assert result["sim_calls"] <= 5 and result["steps"] <= 2
    assert result["failure"] == "budget_exceeded" and not result["physics_passed"]
