from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from liangguang.api.server import create_app
from liangguang.core.types import BenchState
from liangguang.discovery import inventor as inv
from liangguang.physics.engine import QuantumOpticsEngine


def test_router_actually_optimizes_nonuniform_target_probs():
    target = [0.7, 0.1, 0.1, 0.1]
    res = inv.invent_experiment(
        inv.InventionSpec(
            target_family="dual_plane_3d_router",
            seed=42,
            max_evals=200,
            target_params={"target_probs": target},
        )
    )
    assert res["passed"] is True
    assert res["effective_target_params"]["target_probs"] == pytest.approx(target)
    bench = BenchState.model_validate(res["bench"])
    sim = QuantumOpticsEngine(intensity_cutoff=0).simulate(bench, deterministic_counts=True)
    probs = [p for _, _, p in sorted((a.y, a.z, a.exact_prob) for a in sim.apds)]
    tvd = 0.5 * float(np.sum(np.abs(np.array(probs) - np.array(target))))
    assert tvd < 0.02


def test_unknown_or_unsupported_target_params_rejected_with_validation_error_and_http_422(tmp_path):
    with pytest.raises(ValueError):
        inv.InventionSpec(
            target_family="freq_bin_gate",
            target_params={"target_unitary": [[1, 0], [0, 1]]},
        )
    with pytest.raises(ValueError):
        inv.InventionSpec(
            target_family="freq_bin_gate",
            target_params={"angle_deg": 10},
        )
    with pytest.raises(ValueError):
        inv.InventionSpec(
            target_family="nongaussian_cat_generator",
            target_params={"target_cat_alpha": 2.5},
        )

    client = TestClient(create_app(trajectory_dir=tmp_path / "trajs"))
    resp = client.post(
        "/api/inventor/run",
        json={
            "target_family": "freq_bin_gate",
            "target_params": {"target_unitary": [[1, 0], [0, 1]]},
        },
    )
    assert resp.status_code == 422


def test_cat_min_alpha_is_hard_gate_not_soft_only():
    res = inv.invent_experiment(
        inv.InventionSpec(
            target_family="nongaussian_cat_generator",
            seed=42,
            max_evals=64,
            target_params={"min_cat_alpha": 1.5},
        )
    )
    bench = BenchState.model_validate(res["bench"])
    sim = QuantumOpticsEngine(intensity_cutoff=0).simulate(bench, deterministic_counts=True)
    alpha = float(sim.multidof["nongaussian"]["best_cat_alpha"])
    if alpha < 1.5 - 1e-3:
        assert res["passed"] is False
        assert res["status"] == "BELOW_THRESHOLD"
    else:
        assert alpha >= 1.5 - 1e-3


def test_oam_zero_transmission_and_hyperentangled_1pct_transmission_cannot_score_one():
    eng = QuantumOpticsEngine(intensity_cutoff=0)
    score_oam, _ = inv._score_and_falsify("oam_parity_sorter", eng, {})
    _, cands = inv._candidates_oam_parity_sorter(np.random.default_rng(42))
    q = cands[1]["bench"].model_copy(deep=True)
    for c in q.components:
        if c.type.value == "DOVE":
            c.params.update(angle_deg=0.0, transmission=0.0)
    assert score_oam(q) == pytest.approx(0.0, abs=1e-9)

    for c in q.components:
        if c.type.value == "DOVE":
            c.params.update(angle_deg=0.0, transmission=0.01)
    assert score_oam(q) < 0.02

    score_hyp, _ = inv._score_and_falsify("hyperentangled_discriminator", eng, {})
    res_hyp = inv.invent_experiment(inv.InventionSpec(target_family="hyperentangled_discriminator", seed=42))
    b_hyp = BenchState.model_validate(res_hyp["bench"])
    for c in b_hyp.components:
        if c.type.value == "HWP":
            c.params["transmission"] = 0.1
    assert score_hyp(b_hyp) < 0.05


def test_budget_hard_cap_equal_random_budget_and_tolerance_gate():
    res20 = inv.invent_experiment(
        inv.InventionSpec(target_family="dual_plane_3d_router", seed=42, max_evals=20)
    )
    assert res20["optimization_evaluations"] <= 20
    assert res20["random_baseline_evaluations"] == res20["optimization_evaluations"]

    res_tol = inv.invent_experiment(
        inv.InventionSpec(
            target_family="dual_plane_3d_router",
            seed=42,
            max_evals=200,
            angle_sigma_deg=5.0,
        )
    )
    assert res_tol["gates"]["tolerance_passed"] is False
    assert res_tol["passed"] is False
    assert res_tol["status"] == "BELOW_THRESHOLD"
