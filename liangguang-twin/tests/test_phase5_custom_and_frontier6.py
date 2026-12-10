"""Blind build contracts exercised through the same submission paths agents use."""

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from liangguang.agents.frontier_benchmark import ALL_FRONTIER, PRIMARY, solve_frontier
from liangguang.api.server import create_app
from liangguang.core.optical_graph import (
    OpticalGraph,
    add_source_chain,
    add_mzi_core,
    add_detector_bank,
    bench_to_optical_graph,
)
from liangguang.core.types import BenchState, ComponentType as T
from liangguang.env.environment import LiangGuangEnv
from liangguang.env.gym_wrapper import GymnasiumOpticalEnv
from liangguang.mcp_server import server as mcp
from liangguang.physics.layout import compile_physical_layout
from liangguang.tasks import CustomDesignSpec, build_task_instance, sample_procedural_design_task
from liangguang.verifier.verifier import RLVRVerifier


@pytest.mark.parametrize("task", ALL_FRONTIER)
def test_independent_frontier_split(task, monkeypatch):
    monkeypatch.setenv("LIANGGUANG_HOLDOUT_KEY", "regression-only-split-custom-frontier6")
    trial = solve_frontier(task, seed=101)
    assert trial["build_ready"]
    bench = BenchState.model_validate(trial["bench"])
    instance = build_task_instance(task, seed=101)
    verifier = RLVRVerifier()
    assert (
        verifier.verify(instance, bench, steps_used=trial["steps"]).verification_hash
        == trial["verification_hash"]
    )
    if "chiral" in task:
        metrics = trial["metrics"]
        assert metrics["optical_cycle_compiled"] == 1 and metrics["dynamic_protocol_compiled"] == 0
        assert metrics["min_bell_fidelity"] > 0.90 and metrics["direction_trace_distance"] > 0.75
        assert metrics["unconditional_pair_success"] > 0.05
        for c in bench.components:
            c.params.pop("cycle_index", None)
        static = verifier.verify(instance, bench)
        assert not static.passed and static.metrics["static_source_rejected"] == 1


def test_alternative_evolution_arm_and_controls():
    task = PRIMARY[1]
    bench = BenchState.model_validate(solve_frontier(task)["bench"])
    plate = bench.get_component("elem1")
    assert plate.type == T.HWP
    for c in bench.components:
        if c.x > plate.x:
            c.x += 1
    # Two quarter-wave retarders on the same axis implement one half-wave retarder.
    plate.type = T.QWP
    twin = plate.model_copy(deep=True)
    twin.id, twin.x = "second_quarter", plate.x + 1
    bench.components.append(twin)
    graph = bench_to_optical_graph(bench)
    graph.protocol["retain_stage_setting"] = False
    bench = compile_physical_layout(graph).bench
    verifier, instance = RLVRVerifier(), build_task_instance(task, 42)
    scored = verifier.verify(instance, bench)
    assert scored.passed and scored.metrics["build_ready"] and scored.metrics["identity_contrast"] >= 0.3
    for key in ("blocked_fringe", "shifted_fringe"):
        assert scored.metrics[key] < 0.02
    for name, value in [
        ("transmission", 0),
        ("stage_offset_mm", bench.get_component("M_ref").params["stage_offset_mm"] + 1),
    ]:
        wrong = bench.model_copy(deep=True)
        wrong.get_component("M_ref").params[name] = value
        assert not verifier.verify(instance, wrong).passed
    bench.get_component("second_quarter").params["control_grid"] = [[1.0, 2.0], ["oops", 3.0]]
    assert not verifier.verify(instance, bench).passed


def matrix(a):
    a = np.asarray(a, complex)
    return dict(real=a.real.tolist(), imag=a.imag.tolist())


SPECS = [
    dict(family="target_state", bloch=[0.0, 1.0, 0.0]),
    dict(family="target_povm", effects=[matrix(np.diag([0.75, 0.25])), matrix(np.diag([0.25, 0.75]))]),
    dict(
        family="target_distribution", distributions={"H": [0.75, 0.25], "V": [0.25, 0.75], "D": [0.5, 0.5]}
    ),
    dict(family="target_transfer", matrix=matrix(np.diag([1.0, 1j]))),
]


@pytest.mark.parametrize("spec", SPECS)
def test_custom_contract_end_to_end(spec):
    env = LiangGuangEnv()
    assert not env.reset(custom_spec=spec).bench.components
    _, reward, done, _, info = env.step({"action_type": "submit_solution"})
    assert done and reward == 0 and not info["verification"]["passed"]
    env.reset(custom_spec=spec)

    def place(t, name, x, y, **params):
        assert env.step(
            dict(action_type="place_component", params=dict(type=t, id=name, x=x, y=y, params=params))
        )[-1]["action_ok"]

    place("PPKTP", "source", 0, 5)
    if spec["family"] in ("target_povm", "target_distribution"):
        place("PBS", "cube", 2, 5, t_h=0.75, t_v=0.25, orientation="/")
        place("APD", "b", 2, 3)
    elif spec["family"] == "target_state":
        place("HWP", "plate", 2, 5, angle_deg=22.5)
    else:
        place("QWP", "plate", 2, 5, angle_deg=0.0)
    place("APD", "a", 4, 5)
    report = env.step({"action_type": "submit_solution"})[-1]["verification"]
    assert report["passed"] and report["metrics"]["build_ready"], report
    assert report["metrics"]["dual_svg_valid"] and report["metrics"]["throughput"] > 0
    optic = env.bench.get_component("cube") or env.bench.get_component("plate")
    if optic.type == T.PBS:
        optic.params.update(t_h=0.1, t_v=0.9)
    else:
        optic.params.update(angle_deg=45)
    assert not RLVRVerifier().verify(env.task, env.bench).passed


def test_custom_interferometric_phase():
    graph = OpticalGraph(graph_id="relative-phase", family="mzi", breadboard_stock="36x14")
    add_source_chain(graph, rail=8, with_lens=True)
    add_mzi_core(graph, [], [])
    end = next(n for n in graph.nodes if n.node_id == "BS2")
    next(n for n in graph.nodes if n.node_id == "M_evo").params["phase_shift_deg"] = 90.0
    add_detector_bank(graph, [end.rail], with_fc_smf=False, prefix="a")
    add_detector_bank(
        graph, [end.rail - 1], stage=end.stage_hint, direction="N", with_fc_smf=False, prefix="b"
    )
    env = LiangGuangEnv()
    for phase, accepted in [(1j, True), (-1j, False)]:
        env.reset(
            custom_spec=dict(
                family="target_transfer", matrix=matrix(phase * np.eye(2)), interferometric=True
            )
        )
        assert env.step(dict(action_type="apply_optical_graph", params={"graph": graph.model_dump()}))[-1][
            "action_ok"
        ]
        report = env.step(dict(action_type="submit_solution"))[-1]["verification"]
        assert report["passed"] == accepted, report


@pytest.mark.parametrize("family", [s["family"] for s in SPECS])
def test_sampling_and_numeric_observations(family):
    gym = GymnasiumOpticalEnv(obs_mode="numeric_graph")
    goals = []
    for seed, holdout in [(18, False), (19, False), (18, True)]:
        spec = sample_procedural_design_task(family, seed, holdout)
        assert spec == sample_procedural_design_task(family, seed, holdout)
        obs = gym.reset(options={"custom_spec": spec})[0]
        assert gym.observation_space.contains(obs)
        goals.append(obs["goal_features"].tobytes())
        assert gym.observation_space.contains(gym.step({"action_type": "submit_solution"})[0])
    assert len(set(goals)) == 3


@pytest.mark.parametrize(
    "bad",
    [
        dict(family="target_state", bloch=[1, 1, 1]),
        dict(family="target_state", bloch=[0, float("nan"), 0]),
        dict(family="target_povm", effects=[matrix(np.eye(2))] * 2),
        dict(family="target_povm", effects=[matrix(np.diag([-1, 0])), matrix(np.diag([2, 1]))]),
        dict(family="target_distribution", distributions={"H": [0.2, 0.3]}),
        dict(family="target_transfer", matrix=matrix(1.01 * np.eye(2))),
        {**SPECS[0], "solution": []},
    ],
)
def test_invalid_specs(bad):
    with pytest.raises(ValidationError):
        CustomDesignSpec.model_validate(bad)


def test_rest_mcp_custom_episode(tmp_path, monkeypatch):
    client = TestClient(create_app(tmp_path / "trajectories"))
    payload = dict(family="target_distribution", seed=73, holdout_topology=True)
    spec = client.post("/api/custom-tasks/sample", json=payload).json()
    assert CustomDesignSpec.model_validate(spec) == CustomDesignSpec.model_validate_json(
        mcp.sample_custom_design_task(**payload)
    )
    session = client.post("/api/sessions", json={"custom_spec": spec}).json()
    assert not session["observation"]["bench"]["components"] and session["verification"] is None
    sid = session["session_id"]
    assert client.post(f"/api/sessions/{sid}/verify").status_code == 403
    monkeypatch.setattr(mcp, "_SESSIONS", {})
    session = json.loads(mcp.reset_custom_design_episode(custom_spec=spec))
    assert session["observation"]["public_protocol"]["custom_spec"]["family"] == payload["family"]
    with pytest.raises(ValueError):
        mcp.list_paper_templates(session["session_id"])


@pytest.mark.parametrize(("family", "ports"), [("target_povm", 6), ("target_distribution", 8)])
def test_maximum_port_count(family, ports):
    spec = dict(family=family)
    weights = np.arange(1, ports + 1, dtype=float)
    weights /= weights.sum()
    if family == "target_povm":
        spec["effects"] = [matrix(w * np.eye(2)) for w in weights]
    else:
        spec["distributions"] = {k: weights.tolist() for k in ("H", "R")}
    env = LiangGuangEnv()
    env.reset(custom_spec=spec)
    ops = [dict(op="place", type="PPKTP", id="source", x=0, y=4)]
    for i in range(ports - 1):
        x = 2 * (i + 1)
        ops.append(
            dict(
                op="place",
                type="BS",
                id=f"tap{i}",
                x=x,
                y=4,
                params={
                    "orientation": "/",
                    "reflectivity": weights[i] / weights[i:].sum(),
                    "transmission_loss": 0,
                },
            )
        )
        ops.append(dict(op="place", type="APD", id=f"p{i}", x=x, y=2))
    ops.append(dict(op="place", type="APD", id=f"p{ports - 1}", x=2 * ports, y=4))
    assert env.step(dict(action_type="batch_edit", params={"operations": ops}))[-1]["action_ok"]
    report = env.step(dict(action_type="submit_solution"))[-1]["verification"]
    assert report["passed"], report


def test_generated_state_completed_via_rest_and_mcp(tmp_path, monkeypatch):
    client = TestClient(create_app(tmp_path / "rest"))
    args = {"family": "target_state", "seed": 57}
    spec = client.post("/api/custom-tasks/sample", json=args).json()
    # A linear target can be synthesized directly from its public Stokes azimuth.
    angle = float(np.rad2deg(np.arctan2(spec["bloch"][1], spec["bloch"][0])) / 4)
    sid = client.post("/api/sessions", json={"custom_spec": spec}).json()["session_id"]
    monkeypatch.setattr(mcp, "_SESSIONS", {})
    monkeypatch.setattr(mcp, "_STORE", mcp.TrajectoryStore(tmp_path / "mcp"))
    mid = json.loads(mcp.reset_custom_design_episode(json.loads(mcp.sample_custom_design_task(**args))))[
        "session_id"
    ]
    for kind, x, params in [("PPKTP", 0, {}), ("HWP", 2, {"angle_deg": angle}), ("APD", 4, {})]:
        action = dict(
            action_type="place_component", params=dict(type=kind, id=kind, x=x, y=4, params=params)
        )
        assert client.post(f"/api/sessions/{sid}/step", json=action).json()["info"]["action_ok"]
        mcp.place_component(mid, kind, x, 4, kind, params=params)
    r = client.post(f"/api/sessions/{sid}/step", json={"action_type": "submit_solution"}).json()
    m = json.loads(mcp.submit_solution(mid))
    assert r["verification"]["passed"] and m["verification"]["passed"]
    assert r["verification"]["verification_hash"] == m["verification"]["verification_hash"]


def test_quick_rest_run_preserves_six_task_report(tmp_path):
    from pathlib import Path
    from shutil import copyfile

    target = tmp_path / "benchmarks" / "l5_ablation_report.json"
    target.parent.mkdir()
    saved = Path(__file__).resolve().parents[1] / "data" / "benchmarks" / target.name
    copyfile(saved, target)
    client = TestClient(create_app(tmp_path / "trajectories"))
    original = client.get("/api/frontier/benchmark/latest").json()
    assert {row["task_id"] for row in original["rows"]} == set(ALL_FRONTIER)
    response = client.post("/api/frontier/benchmark", json={"tasks": [PRIMARY[0]], "seeds": [101]})
    assert len(response.json()["rows"]) == 3
    assert client.get("/api/frontier/benchmark/latest").json() == original


def test_mixed_state_and_lossy_nonnormal_transfer():
    env = LiangGuangEnv()
    cases = [
        (
            dict(family="target_state", bloch=[0.0, 0.0, 0.0]),
            [
                ("BS", 2, 5, {"orientation": "/"}),
                ("HWP", 2, 4, {"angle_deg": 45.0}),
                ("APD", 2, 2, {}),
                ("APD", 4, 5, {}),
            ],
        ),
        (
            dict(family="target_transfer", matrix=matrix([[0, 0.8], [0, 0]])),
            [
                ("HWP", 2, 5, {"angle_deg": 45.0}),
                ("PBS", 4, 5, {"t_h": 0.64, "t_v": 0.0, "beam_dump_reflected": True}),
                ("APD", 6, 5, {}),
            ],
        ),
    ]
    for spec, optics in cases:
        env.reset(custom_spec=spec)
        ops = [
            dict(op="place", id=str(i), type=kind, x=x, y=y, params=params)
            for i, (kind, x, y, params) in enumerate([("PPKTP", 0, 5, {}), *optics])
        ]
        assert env.step(dict(action_type="batch_edit", params={"operations": ops}))[-1]["action_ok"]
        assert env.step(dict(action_type="submit_solution"))[-1]["verification"]["passed"]


def test_fringe_identity_alone_does_not_certify_the_transfer():
    from liangguang.core.optical_graph import OpticalNode

    graph = OpticalGraph(graph_id="common-rotation", family="mzi", breadboard_stock="36x14")
    add_source_chain(graph, rail=8, with_lens=True)

    def plate(name):
        return OpticalNode(node_id=name, type=T.HWP, params={"angle_deg": 45.0})

    add_mzi_core(graph, [plate("reference_plate")], [plate("evolution_plate")])
    end = next(n for n in graph.nodes if n.node_id == "BS2")
    add_detector_bank(graph, [end.rail], prefix="a", with_fc_smf=False)
    add_detector_bank(
        graph, [end.rail - 1], stage=end.stage_hint, direction="N", prefix="b", with_fc_smf=False
    )
    env = LiangGuangEnv()
    env.reset(custom_spec=dict(family="target_transfer", matrix=matrix(np.eye(2)), interferometric=True))
    assert env.step(dict(action_type="apply_optical_graph", params={"graph": graph.model_dump()}))[-1][
        "action_ok"
    ]
    report = env.step(dict(action_type="submit_solution"))[-1]["verification"]
    assert not report["passed"] and report["metrics"]["transfer_error"] > 1.5
