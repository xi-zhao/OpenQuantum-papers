"""F2 replay of the exploration counterexamples and blind routing controls."""

import hashlib
import json

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from liangguang.core.optical_graph import bench_to_optical_graph, validate_optical_graph
from liangguang.core.types import ComponentType as T
from liangguang.discovery import multidof_discovery as blank
from liangguang.discovery.inventory import (
    default_assumed_lab_inventory,
    audit_bench_against_inventory,
)
from liangguang.discovery.kernel import AtomicOpticalGenerator
from liangguang.env import exploration_multidof as md
from liangguang.env.exploration import (
    ScientificExplorationEnv,
    GymnasiumExplorationEnv,
    frozen_trace_bytes,
)
from liangguang.env.gym_wrapper import GymnasiumOpticalEnv, KINDS
from liangguang.physics.bench_network import BenchNetwork
from liangguang.physics.dof_analysis import simulate


def action(lab, stage, **params):
    result = lab.step(dict(action_type=stage, params=params))
    assert result["ok"], result.get("error")
    return result


def test_qfp_shortcut_fails_both_probes_and_zero_qe():
    lab = ScientificExplorationEnv(md.ARENA)
    action(lab, "propose_bench", template="qfp")
    b = lab.observe()["current_bench_summary"]["bench"]
    parts = [c for c in b["components"] if c["type"] in ("PPKTP", "APD")]
    parts[1]["x"] = 6
    parts[2].update(x=4, y=6)
    action(lab, "propose_bench", bench=dict(b, components=parts))
    r = action(lab, "measure_pilot", trials=1200)
    assert r["compact_observation"]["metrics"]["candidate_mse"] >= 0.4
    assert r["reward"] == 0 and not r["record"]["result"]["solved"]
    assert r["record"]["result"]["qfp"]["input_bins"] == [0, 1]
    assert not lab.observe()["available_actions"].get("run_intervention")
    rejected = lab.step(dict(action_type="seal_and_submit_claim", params={}))
    assert rejected["record"]["verdict_card"]["discovery_score"] == 0
    q = md.template("qfp")
    read = md.measure(q, 12000, 42, 42)
    assert read["qfp"]["gate_fidelity"] > 0.99
    assert read["qfp"]["success_probability"] > 0.95
    assert np.allclose(read["qfp"]["transfer_probabilities"], 0.487, atol=0.01)
    assert np.sum(read["counts_by_input"], axis=1).tolist() == [6000, 6000]
    q.get_component("0zero").params["quantum_efficiency"] = 0
    assert md.measure(q, 12000, 42, 42)["counts"]["0zero"] == 0


def test_alias_and_individual_spectral_controls():
    gym = GymnasiumExplorationEnv(md.ARENA)
    gym.reset(seed=42)
    a, *_ = gym.step(gym.action_names.index("template_qfp"))
    b = gym.lab.observe()["current_bench_summary"]["bench"]
    table = b["components"][2]["params"]["spectral_phases_deg"]
    table.update({"1": 90, "2": 270})
    obs, _, _, _, info = gym.step(
        dict(action_type="propose_bench", params=dict(bench=b))
    )
    assert info["ok"]
    assert np.linalg.norm(a["control_settings"] - obs["control_settings"]) > 0.1
    assert md.measure(gym.lab._bench, 1200, 42, 42)["qfp"]["gate_fidelity"] < 0.55
    keys = [
        name
        for name, act in gym._choices.items()
        if name.endswith("_up")
        and act["params"]["params"]["param"] == "spectral_phases_deg"
    ]
    assert len(keys) == len(table)
    for name in keys:
        new = gym._choices[name]["params"]["params"]["value"]
        assert sum(v != new[k] for k, v in table.items()) == 1
    _, _, _, _, info = gym.step(gym.action_names.index(keys[1]))
    assert info["ok"]
    assert gym.lab._bench.components[2].params["spectral_phases_deg"] == dict(
        table, **{"2": 275}
    )


@pytest.mark.parametrize(
    ("mode", "field"),
    [("time_phase", "bin_phases_deg"), ("time_pol", "bin_angles_deg")],
)
def test_time_cell_tuning(mode, field):
    gym = GymnasiumExplorationEnv(md.ARENA)
    _, info = gym.reset(seed=42, options=dict(blank_task=blank.PLANE))
    socket = info["observation"]["current_bench_summary"]["open_sockets"][0]["socket"]
    params = dict(
        operation="append_optic",
        params=dict(
            socket=socket,
            kind="EOM",
            settings={"mode": mode, field: {"0": 10, "1": 80}},
        ),
    )
    obs, _, _, _, r = gym.step(dict(action_type="propose_bench", params=params))
    assert r["ok"]
    i = gym.action_names.index("tune_64_down")
    assert obs["action_mask"][i]
    changed, _, _, _, r = gym.step(i)
    assert r["ok"] and gym.lab._bench.components[1].params[field] == {"0": 10, "1": 75}
    assert np.flatnonzero(
        np.any(obs["control_settings"] != changed["control_settings"], axis=1)
    ).tolist() == [64]


def test_franson_only_confirms_intervention():
    lab = ScientificExplorationEnv.reference_fixture(md.ARENA, 0)
    for stage in (
        "propose_bench",
        "prune_and_simplify",
        "measure_pilot",
        "run_intervention",
        "check_novelty_and_baselines",
        "record_hypothesis",
        "seal_and_submit_claim",
    ):
        r = action(lab, stage, **lab.observe(True)["available_actions"][stage])
    card = r["record"]["verdict_card"]
    assert card["verdict_category"] == "CALIBRATED_INTERVENTION_ONLY"
    assert (
        card["intervention_verified"]
        and not card["beats_baseline"]
        and not card["novel_topology"]
    )
    assert card["discovery_score"] == r["reward"] == 0
    assert card["completed_rebuilds"] == 6
    assert blank.paired_advantage([0.1, -0.1, 0.1, 0, 0, 0.1])[0] < 0
    assert blank.paired_advantage([0.1, 0.08, 0.05, 0.09, 0.03, 0.08])[0] > 0


def generator():
    return AtomicOpticalGenerator(
        default_assumed_lab_inventory("full_dof"), full_dof=True
    )


def test_two_plane_addresses_and_network():
    gen = generator()
    b = gen.start()
    ends = gen.branch_splitter(
        b, gen.open_sockets(b)[0]["socket"], T.BD, walkoff_axis="V"
    )
    rows = gen.open_sockets(b)
    assert [r["port"] for r in rows] == ["o", "e"]
    assert [r["socket"][:4] for r in rows] == [[3, 16, 0, "E"], [3, 16, 1, "E"]]
    assert all(len(r["socket"]) == 5 for r in rows)
    for end in reversed(ends):
        gen.append_optic(b, end, T.APD)
    assert [c.z for c in b.components[-2:]] == [1, 0]
    assert not gen.open_sockets(b)
    for _ in range(2):
        net = BenchNetwork(b)
        assert net.outputs["n1"] == {"o": ("n3", "in"), "e": ("n2", "in")}
        assert net.positions["n2"] == (3, 16, 1)
        b.components.reverse()
    with pytest.raises(ValueError):
        gen.append_optic(b, ends[0], T.APD)


@pytest.mark.parametrize("kind", list(T))
def test_every_device_has_an_incremental_compatible_domain(kind):
    gen = generator()
    cv = kind in (T.SQUEEZER, T.HOMODYNE)
    b = gen.start(T.SQUEEZER if cv else T.PPKTP)
    if kind not in (T.PPKTP, T.APD, T.SQUEEZER, T.HOMODYNE):
        gen.append_optic(b, gen.open_sockets(b)[0]["socket"], kind)
    for s in gen.open_sockets(b):
        gen.append_optic(b, s["socket"], T.HOMODYNE if cv else T.APD)
    assert any(c.type == kind for c in b.components)
    assert validate_optical_graph(bench_to_optical_graph(b)).valid
    assert audit_bench_against_inventory(b, gen.inventory)["passed"]
    sim = simulate(b)
    assert ("cv" in sim.multidof) if cv else bool(sim.apds)


def test_full_grammar_and_numeric_node_features():
    gen = generator()
    rng = np.random.default_rng(42)
    draws = [gen.propose(rng, 4) for _ in range(200)]
    assert {c.type for b, _, err in draws if not err for c in b.components} == set(T)
    assert len(AtomicOpticalGenerator(default_assumed_lab_inventory()).stock) == 13
    assert KINDS == list(T) and len(KINDS) == 23
    for task in ("md_3d_spatial_walk", "md_qfp_freq_hadamard"):
        gym = GymnasiumOpticalEnv(task_id=task, obs_mode="numeric_graph")
        check_env(gym, skip_render_check=True)
        obs, _ = gym.reset(seed=42)
        for c, row in zip(gym._env.bench.components, obs["node_features"]):
            assert np.flatnonzero(row[: len(T)]).tolist() == [KINDS.index(c.type)]
            assert row[len(T) + 2] == c.z / 8


@pytest.mark.parametrize(
    ("task", "steps"),
    [
        (blank.OAM, ["QPLATE", "SORT_1"]),
        (blank.FREQ, ["EOM_plus", "SHAPER", "EOM_minus", "WDM"]),
        (blank.PLANE, ["V_BD"]),
    ],
)
def test_gym_builds_without_templates(task, steps):
    gym = GymnasiumExplorationEnv(md.ARENA)
    obs, info = gym.reset(seed=42, options={"blank_task": task})
    summary = info["observation"]["current_bench_summary"]
    assert not summary["valid_templates"] and not summary["template"]
    assert [c["type"] for c in summary["bench"]["components"]] == ["PPKTP"]
    assert not any(
        obs["action_mask"][i]
        for i, n in enumerate(gym.action_names)
        if n.startswith("template_")
    )
    for op in ["append_0_" + v for v in steps + ["APD", "APD"]] + [
        "measure_pilot",
        "seal_and_submit_claim",
    ]:
        i = gym.action_names.index(op)
        assert obs["action_mask"][i], op
        obs, reward, _, _, info = gym.step(i)
        assert info["ok"] and gym.observation_space.contains(obs)
        if op == "append_0_V_BD":
            assert obs["sockets"][:2, 2].tolist() == [0, 1 / 8]
    card = info["record"]["verdict_card"]
    assert card["solved"] and reward == card["discovery_score"] == 0
    assert gym.lab.remaining == gym.lab.photon_budget - blank.TOTAL_TRIALS
    assert set(card["baseline_ci_95"]) == set(blank.METHODS[1:])


def test_benchmark_equal_budget_and_controls():
    report = blank.run_benchmark()
    assert len(set(report["seeds"])) == 20
    for task, methods in report["tasks"].items():
        assert set(methods) == set(blank.METHODS)
        assert methods["incremental"]["solve_rate"] > 0
        assert methods["straight"]["solve_rate"] == 0
        assert methods["incremental"]["unique_valid_topologies"] >= 1
        for k, m in methods.items():
            assert len(m["instances"]) == 20 and m["worst_case"]["seed"] in blank.SEEDS
            assert m["photon_budget"] == 20 * blank.TRIALS * (
                blank.SEARCH + blank.REBUILDS
            )
            assert (
                m["forward_evaluations"]
                == 20
                * (blank.SEARCH + blank.REBUILDS)
                * {blank.OAM: 10, blank.FREQ: 1, blank.PLANE: 2}[task]
            )
            if k in ("rename", "redundant", "straight"):
                assert m["discoveries"] == 0
                assert all(
                    not r["novel_topology"] and r["discovery_score"] == 0
                    for r in m["instances"]
                )
        rerun = blank.run_instance(task, blank.SEEDS[0])
        assert rerun == {k: m["instances"][0] for k, m in methods.items()}
    json.dumps(report, allow_nan=False)


def test_legacy_frozen_trace_bytes():
    assert (
        hashlib.sha256(frozen_trace_bytes()).hexdigest()
        == "84ffe84412a2d7bb0e6f47594ab8a43a1cfd8f551d38c657c3eeda4b228da73c"
    )


def test_shared_aperture_keeps_both_wires():
    gen = generator()
    b = gen.start()
    o, e = gen.append_optic(b, gen.open_sockets(b)[0]["socket"], T.BD, walkoff_axis="V")
    gen.append_optic(b, o, T.HWP, span_z=True)
    for s in gen.open_sockets(b):
        gen.append_optic(b, s["socket"], T.APD)
    net = BenchNetwork(b)
    assert net.outputs["n2"] == {"out": ("n3", "in"), ("out", 1): ("n4", "in")}
    assert [c.id for c in net.path("n1", "o")] == ["n2", "n3"]
    assert [c.id for c in net.path("n1", "e")] == ["n2", "n4"]
    assert [a.z for a in b.components[-2:]] == [0, e[2]]


def test_blank_budget_and_tamper_boundaries():
    lab = ScientificExplorationEnv(md.ARENA)
    action(lab, "propose_bench", blank_task=blank.FREQ)
    b = lab.observe()["current_bench_summary"]
    assert b["inventory_remaining"]["APD"] == 2
    socket = b["open_sockets"][0]["socket"]
    for p in (
        dict(template="qfp"),
        dict(bench=b["bench"]),
        dict(
            operation="append_optic",
            params=dict(kind="APD", socket=socket, settings={"quantum_efficiency": 1}),
        ),
        dict(operation="append_optic", params=dict(kind="APD", socket=[2, 16, 1, "E"])),
    ):
        assert not lab.step(dict(action_type="propose_bench", params=p))["ok"]
    assert lab.candidate_id == b["candidate_id"]
    action(
        lab,
        "propose_bench",
        operation="append_optic",
        params=dict(kind="APD", socket=socket),
    )
    for _ in range(blank.SEARCH):
        trial = action(lab, "measure_pilot", trials=blank.TRIALS)
        assert trial["compact_observation"]["metrics"]["candidate_mse"] >= 0.4
    assert not lab.step(
        dict(action_type="measure_pilot", params=dict(trials=blank.TRIALS))
    )["ok"]
    r = action(lab, "seal_and_submit_claim", candidate_id=lab.candidate_id)
    assert r["record"]["verdict_card"]["verdict_category"] == "ROUTING_FAILED"
    assert r["reward"] == 0 and lab.remaining == lab.photon_budget - blank.TOTAL_TRIALS
    supplied = lab._bench.model_copy(deep=True)
    supplied.components[0].params["initial_pol"] = "V"
    with pytest.raises(ValueError):
        blank.run_instance(blank.FREQ, 42, candidate=supplied)
