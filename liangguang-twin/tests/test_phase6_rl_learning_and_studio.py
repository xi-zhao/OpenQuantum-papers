"""Re-run learning through the public numeric Gym and exercise the Studio read path."""

import json
from pathlib import Path
from shutil import copyfile
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from fastapi.testclient import TestClient

from liangguang.agents.rl_trainer import generate
from liangguang.api.server import create_app


DATA = Path(__file__).resolve().parents[1] / "data" / "benchmarks"


def test_learning_evidence_replays():
    saved = json.loads((DATA / "rl_learning_proof.json").read_text())
    markdown = (DATA / "rl_learning_proof.md").read_text()
    replay = generate()
    json.dumps(replay, allow_nan=False)
    json.dumps(saved, allow_nan=False)
    assert len(saved["train_seeds"]) >= 16
    for key in ("test_seeds", "topology_seeds", "tomography_test_seeds"):
        assert len(set(saved[key])) >= 10
        assert not set(saved["train_seeds"]).intersection(saved[key])

    for task, training in replay["training"].items():
        for policy, evidence in training.items():
            assert policy in markdown
            assert not np.allclose(evidence["theta_before"], evidence["theta_after"])
            assert evidence["parameter_delta_l2"] > 0
            assert len(evidence["curve"]) == saved["protocol"]["epochs"]
            assert all(row["invalid_action_rate"] == 0 for row in evidence["curve"])
            rows = replay["experiments"][task]["unseen"]
            for base in ("policy_untrained", "random_masked"):
                for metric in ("mean_return", "pass_rate", "mean_physics_score"):
                    assert rows[policy][metric] > rows[base][metric]
                paired = replay["paired_net_return"][task]["unseen"][policy][base]
                assert (
                    paired["wins"] > paired["losses"] and paired["sign_test_p"] < 0.05
                )
        for split, rows in replay["experiments"][task].items():
            for policy, row in rows.items():
                assert row["invalid_action_rate"] == 0
                for metric in (
                    "pass_rate",
                    "mean_return",
                    "mean_fidelity",
                    "mean_physics_score",
                ):
                    assert row[metric] == pytest.approx(
                        saved["experiments"][task][split][policy][metric]
                    )
                assert len(row["episodes"]) == row["n"]


@pytest.mark.parametrize("quick", [False, True])
def test_design_to_sandbox_and_blind_gate(tmp_path, quick):
    directory = tmp_path / "benchmarks"
    if quick:
        directory = directory / "quick"
    directory.mkdir(parents=True)
    filename = "l5_ablation_report.json"
    copyfile(DATA / filename, directory / filename)
    client = TestClient(create_app(tmp_path / "trajectories"))
    summary = client.get("/api/frontier/benchmark/latest").json()
    assert "runs" not in summary
    key = summary["design_keys"][0]
    endpoint = "/api/frontier/benchmark/design"
    design = client.get(endpoint, params=key)
    assert design.status_code == 200 and design.json()["metrics"]["build_ready"]
    assert design.json()["verification_hash"] == key["verification_hash"]
    assert client.get(endpoint, params={**key, "seed": -1}).status_code == 404
    assert (
        client.get(endpoint, params={**key, "verification_hash": "stale"}).status_code
        == 404
    )
    sid = client.post("/api/sessions", json={"preset_id": "blank"}).json()["session_id"]
    bench = design.json()["bench"]
    result = client.post(f"/api/sessions/{sid}/import-bench", json={"bench": bench})
    assert result.status_code == 200
    assert len(result.json()["observation"]["bench"]["components"]) == len(
        bench["components"]
    )
    blueprint = client.get(f"/api/sessions/{sid}/dual-blueprint").json()
    assert ET.fromstring(blueprint["physical_mm_svg"]).attrib["width"].endswith("mm")

    blind = client.post("/api/sessions", json={"task_id": key["task_id"]}).json()[
        "session_id"
    ]
    for context in ({}, {"session_id": sid}, {"session_id": blind}):
        assert client.get(endpoint, params={**key, **context}).status_code == 403
    client.post(f"/api/sessions/{blind}/step", json={"action_type": "submit_solution"})
    assert client.get(endpoint, params=key).status_code == 200


def test_rl_endpoint(tmp_path):
    client = TestClient(create_app(tmp_path / "trajectories"))
    url = "/api/rl/learning-proof"
    assert set(client.get(url).json()["experiments"]) == {"design", "tomography"}
    target = tmp_path / "benchmarks" / "rl_learning_proof.json"
    target.parent.mkdir(exist_ok=True)
    updated = json.loads((DATA / target.name).read_text())
    updated["run_label"] = "local rerun"
    target.write_text(json.dumps(updated))
    reply = client.get(url)
    assert reply.status_code == 200
    assert reply.json() == json.loads(target.read_text())
    assert set(reply.json()["experiments"]) == {"design", "tomography"}
