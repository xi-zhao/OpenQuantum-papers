"""Agent contract, calibrated physics, blind acquisitions and public transports for Sprint D3."""

import asyncio
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from gymnasium.utils.env_checker import check_env
from typer.testing import CliRunner

from liangguang.agents.baselines import PhysicsExpertAgent
from liangguang.api.server import create_app
from liangguang.cli import app
from liangguang.env.environment import LiangGuangEnv
from liangguang.env.exploration import ScientificExplorationEnv
from liangguang.env.gym_wrapper import GymnasiumExplorationEnv, GymnasiumOpticalEnv
from liangguang.env.exploration_multidof import ARENA, TEMPLATES
from liangguang.mcp_server import server as mcp
from liangguang.physics.multidof_presets import MULTIDOF_PRESETS
from liangguang.tasks import MULTIDOF_TASK_REGISTRY, list_task_specs


@pytest.mark.parametrize("task_id", MULTIDOF_TASK_REGISTRY)
@pytest.mark.parametrize("seed", [7, 42, 101])
def test_agent_solves_and_verifier_rejects_tampering(task_id, seed):
    env = LiangGuangEnv()
    obs = env.reset(task_id=task_id, seed=seed)
    first = env.verify()
    assert first.hard_constraints_passed and not first.passed
    agent = PhysicsExpertAgent()
    agent.reset(obs)
    assert env.observe_compact()["active_dofs"]
    assert "delay_bias_deg" not in obs.model_dump_json()
    while not obs.done:
        action = agent.act(obs)
        assert action.action_type.value in {
            "set_param",
            "batch_edit",
            "submit_solution",
        }
        obs, reward, _, _, info = env.step(action)
        assert info["action_ok"]
    assert env.verify().passed and reward >= 0.98

    # A missing key on an editable optic, hidden calibration, unlisted source param,
    # and geometry/stock metadata must all be covered by the verifier.
    initial = env.bench.model_copy(deep=True)
    for tamper in ("hidden", "source", "height", "component", "readout"):
        env.bench = initial.model_copy(deep=True)
        if tamper == "hidden":
            env.bench.components[0].hidden_params["werner_visibility"] = 0.2
        elif tamper == "source":
            env.bench.components[0].params["input_terms"] = []
        elif tamper == "height":
            env.bench.components[-1].z += 1
        elif tamper == "component":
            env.bench.components.pop()
        else:
            env.bench.graph_metadata["reward"] = 1.0
        report = env.verify()
        assert not report.hard_constraints_passed and report.total_reward < 0


def test_reject_atomic_batch_and_ignore_self_reported_metrics():
    env = LiangGuangEnv()
    obs = env.reset(task_id="md_qfp_freq_hadamard")
    cid, key = next(iter(obs.target_metadata["controls"].items()))
    original = obs.bench
    for operations in (
        [
            dict(op="set", component_id=cid, param=key, value=0.8),
            dict(op="set", component_id="s", param="source_kind", value="fock"),
        ],
        [dict(op="set", component_id=cid, param=key, value=1e15)],
    ):
        obs, _, _, _, info = env.step(
            dict(action_type="batch_edit", params=dict(operations=operations))
        )
        assert not info["action_ok"] and obs.bench == original
    env.step(
        dict(
            action_type="submit_solution",
            params={"gate_fidelity": 1, "success_probability": 1},
        )
    )
    assert not env.last_verification.passed


@pytest.mark.parametrize("name", TEMPLATES)
def test_blind_sequence_through_public_observations(name):
    lab = ScientificExplorationEnv(ARENA, seed=42)
    obs = lab.observe(True)
    for stage in (
        "propose_bench",
        "prune_and_simplify",
        "measure_pilot",
        "run_intervention",
        "check_novelty_and_baselines",
        "record_hypothesis",
        "seal_and_submit_claim",
    ):
        p = (
            dict(template=name)
            if stage == "propose_bench"
            else obs["available_actions"][stage]
        )
        r = lab.step(dict(action_type=stage, params=p))
        assert r["ok"], r.get("error")
        obs = r["compact_observation"]
        assert len(json.dumps(obs, ensure_ascii=False, allow_nan=False).encode()) < 3500
    assert r["record"]["falsification_gates"]["paired_acquisition"]["passed"]
    card = r["record"]["verdict_card"]
    assert (
        r["terminated"]
        and card["completed_rebuilds"] == 6
        and len(card["seal_sha256"]) == 64
    )
    assert (
        obs["budget_remaining"]["photon_trials"] == 100000 - 1200 - 2400 - 2400 - 21600
    )


def test_gym_public_encodings_and_inventory():
    env = GymnasiumExplorationEnv(arena_id=ARENA)
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=47)
    for name in ("template_cv_epr", "tune_1_up", "measure_pilot", "homodyne_lo_shift"):
        i = env.action_names.index(name)
        assert obs["action_mask"][i]
        obs, _, _, _, info = env.step(i)
        assert info["ok"] and env.observation_space.contains(obs)
    lab = GymnasiumOpticalEnv(task_id="md_qfp_freq_hadamard", obs_mode="numeric_graph")
    obs, _ = lab.reset(seed=123)
    assert lab.observation_space.contains(obs)
    obs, _, _, _, info = lab.step(np.array([3, 0, 1, 0, 0, 75]))
    assert info["action_ok"] and lab.observation_space.contains(obs)


def test_rest_catalog_physics_and_inputs(tmp_path):
    client = TestClient(create_app(tmp_path / "trajectories"))
    counts = client.get("/api/health").json()
    assert [
        counts[k]
        for k in (
            "tasks_count",
            "frontier_tasks_count",
            "total_tasks_count",
            "multidof_tasks_count",
            "all_tasks_count",
        )
    ] == [15, 6, 21, 6, 27]
    for frontier, multi, count in (
        (False, False, 15),
        (True, False, 21),
        (False, True, 21),
        (True, True, 27),
    ):
        assert (
            len(list_task_specs(include_frontier=frontier, include_multidof=multi))
            == count
        )
        tasks = client.get(
            "/api/tasks", params=dict(include_frontier=frontier, include_multidof=multi)
        ).json()
        ids = {t["task_id"] for t in tasks}
        assert len(ids) == count and (set(MULTIDOF_TASK_REGISTRY) <= ids) == multi
    cat = client.get("/api/dof/capabilities").json()
    assert len(cat["dofs"]) == 8 and all(
        d["devices"] and d["observables"] for d in cat["dofs"]
    )
    for entry in cat["dofs"]:
        r = client.post("/api/physics/multidof", json=entry["example_request"])
        assert r.status_code == 200 and set(entry["engine_tags"]).intersection(
            r.json()["active_dofs"]
        )
    assert set(cat["presets"]) == MULTIDOF_PRESETS.keys()
    assert len(client.get("/api/exploration/arenas?include_multidof=true").json()) == 4
    url = "/api/physics/multidof"
    name = "dof_qfp_freq_hadamard"
    bench = MULTIDOF_PRESETS[name]["builder"]().model_dump(mode="json")
    for req in (name, dict(preset_id=name), bench, dict(bench=bench)):
        value = client.post(url, json=req)
        assert (
            value.status_code == 200
            and value.json()["multidof"]["qfp"]["gate_fidelity"] > 0.995
        )
    for req in (
        dict(preset_id="absent"),
        dict(bench=bench, preset_id=name),
        dict(foo="unknown"),
    ):
        assert client.post(url, json=req).status_code == 422
    cv = client.post("/api/physics/cv-gaussian", json=dict(coherent_n=5)).json()
    assert cv["epr"]["duan_simon_normalized"] < 1 and cv["epr"]["log_negativity"] > 0
    assert cv["epr"]["reid_product"] < 1 and cv["min_uncertainty_eigenvalue"] >= -1e-9
    assert cv["ideal_mzi_reference"]["qfi"] > 2 * cv["ideal_mzi_reference"]["sql"]
    rotated = client.post("/api/physics/cv-gaussian", json=dict(lo_phase_deg=45)).json()
    assert rotated["epr_at_lo"]["duan_simon_normalized"] > 2
    assert cv["epr_at_lo"]["duan_simon_normalized"] < 1
    assert len(cv["lo_phase_sweep"]) == 13
    single = client.post(
        "/api/physics/cv-gaussian", json=dict(squeeze_mode="single", loss_db=3)
    ).json()
    assert (
        single["lo_phase_sweep"][0]["variance"]
        < 1
        < single["lo_phase_sweep"][6]["variance"]
    )
    url = "/api/physics/photon-number"
    results = {
        k: client.post(url, json=dict(source_kind=k)).json()
        for k in ("wcs", "tmsv", "fock", "ghz")
    }
    assert results["wcs"]["decoy"]["Y1_lower"] > 0
    high = client.post(url, json=dict(param_value=0.5)).json()
    assert (
        high["polarization_spdc"]["threshold_chsh"]
        < results["tmsv"]["polarization_spdc"]["threshold_chsh"]
    )
    assert results["fock"]["pnrd_vs_threshold"]["threshold_click"] > 0.9
    assert results["ghz"]["ghz_fidelity"] == pytest.approx(1)


def test_registered_multidof_tools_and_cli_bundle(tmp_path):
    async def check():
        cases = dict(
            list_dof_capabilities={},
            list_multidof_tasks={},
            simulate_multidof_experiment=dict(
                preset_id_or_bench_json="dof_qfp_freq_hadamard"
            ),
            analyze_cv_gaussian={},
            analyze_photon_number_statistics={},
        )
        assert cases.keys() <= {t.name for t in await mcp.mcp.list_tools()}
        for name, args in cases.items():
            result = await mcp.mcp.call_tool(name, args)
            content = (
                result.content
                if hasattr(result, "content")
                else result[0]
                if isinstance(result, tuple)
                else result
            )
            assert json.loads(content[0].text)

    asyncio.run(check())
    result = CliRunner().invoke(
        app, ["dof-demo", "--preset", "dof_qfp_freq_hadamard", "--out", str(tmp_path)]
    )
    assert result.exit_code == 0 and "gate_fidelity" in result.stdout
    assert all(
        (tmp_path / k).is_file()
        for k in (
            "schematic.svg",
            "physical_mm.svg",
            "bom.json",
            "run_sheet.json",
            "run_sheet.md",
            "run_sheet.html",
        )
    )


def test_arena_accepts_stocked_optics_and_prunes_redundant_mount():
    lab = ScientificExplorationEnv(ARENA)
    r = lab.step(dict(action_type="propose_bench", params=dict(template="oam_parity")))
    b = r["observation"]["current_bench_summary"]["bench"]
    # An unused physical optic on an unilluminated rail should be removable.
    b["components"].append(
        dict(id="spare", type="SLM", x=0, y=0, params=dict(mode="radial_p", delta_p=1))
    )
    r = lab.step(dict(action_type="propose_bench", params=dict(bench=b)))
    assert r["ok"], r.get("error")
    r = lab.step(dict(action_type="prune_and_simplify", params={}))
    assert r["ok"] and r["record"]["result"]["removed"] == ["spare"]
    b["components"][0]["params"]["pair_rate_hz"] = 1e10
    assert not lab.step(dict(action_type="propose_bench", params=dict(bench=b)))["ok"]


def test_cv_metrology_alternative_uses_both_rails_and_total_photon_budget():
    env = LiangGuangEnv()
    env.reset(task_id="md_cv_epr_squeezed_metrology")
    env.step(
        dict(
            action_type="set_param",
            params=dict(component_id="mix", param="reflectivity", value=0.5),
        )
    )
    report = env.verify()
    m = report.metrics
    # Balanced mixing of a pure TMSV gives F_Q = N(N+2) for the relative phase.
    assert report.passed and m["max_duan_simon_normalized"] > 1.0
    assert m["min_qfi_over_sql"] == pytest.approx(m["sql"] + 2.0)
    assert m["min_uncertainty_eigenvalue"] >= -1e-9
