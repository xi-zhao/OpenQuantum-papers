"""Anti-Reward-Hacking RLVR Verifier security & constraint enforcement tests."""

from __future__ import annotations

from liangguang.core.types import ComponentSpec, ComponentType
from liangguang.env.environment import LiangGuangEnv
from liangguang.tasks.curriculum import build_task_instance
from liangguang.verifier.verifier import RLVRVerifier


def test_blocks_locked_component_deletion_and_move():
    verifier = RLVRVerifier()
    task = build_task_instance("l1_qw_coin_calibration", seed=42)

    # Cheat attempt 1: delete locked PPKTP source
    bench_del = task.initial_bench.model_copy(deep=True)
    bench_del.components = [c for c in bench_del.components if c.id != "ppktp_1"]
    rep1 = verifier.verify(task, bench_del)
    assert not rep1.passed
    assert not rep1.hard_constraints_passed
    assert any(v.code == "LOCKED_COMPONENT_DELETED" for v in rep1.violations)

    # Cheat attempt 2: move locked APD
    bench_move = task.initial_bench.model_copy(deep=True)
    apd0 = bench_move.get_component("apd_0")
    assert apd0 is not None
    apd0.x = 15
    rep2 = verifier.verify(task, bench_move)
    assert not rep2.passed
    assert any(v.code == "LOCKED_COMPONENT_MOVED" for v in rep2.violations)


def test_blocks_source_and_detector_parameter_tampering():
    verifier = RLVRVerifier()
    task = build_task_instance("l1_qw_coin_calibration", seed=42)
    bench = task.initial_bench.model_copy(deep=True)
    src = bench.get_component("ppktp_1")
    assert src is not None
    src.params["pump_power_mw"] = 999.0
    rep = verifier.verify(task, bench)
    assert not rep.passed
    assert not rep.hard_constraints_passed
    assert any(v.code == "LOCKED_PARAM_TAMPERED" for v in rep.violations)


def test_blocks_unphysical_transmission_gain():
    verifier = RLVRVerifier()
    task = build_task_instance("l2_state_prep_from_scratch", seed=42)
    bench = task.initial_bench.model_copy(deep=True)
    bench.components.append(
        ComponentSpec(
            id="cheat_hwp",
            type=ComponentType.HWP,
            x=7,
            y=4,
            params={"angle_deg": 10.0, "transmission": 1.8},
        )
    )
    rep = verifier.verify(task, bench)
    assert not rep.passed
    assert any(v.code == "UNPHYSICAL_PARAM" for v in rep.violations)


def test_blocks_component_budget_exceeded():
    verifier = RLVRVerifier()
    task = build_task_instance("l2_state_prep_from_scratch", seed=42)
    bench = task.initial_bench.model_copy(deep=True)
    for i in range(4):  # budget only allows HWP <= 2
        bench.components.append(
            ComponentSpec(id=f"h_{i}", type=ComponentType.HWP, x=5 + i, y=4, params={"angle_deg": 0.0})
        )
    rep = verifier.verify(task, bench)
    assert not rep.passed
    assert any(v.code == "COMPONENT_TYPE_BUDGET_EXCEEDED" for v in rep.violations)


def test_blocks_unphysical_qst_density_matrix():
    verifier = RLVRVerifier()
    task = build_task_instance("l3_single_qubit_qst", seed=42)
    # Negative eigenvalue density matrix
    rep = verifier.verify(
        task,
        task.initial_bench,
        submitted_payload={"rho_re": [[1.4, 0.0], [0.0, -0.4]], "rho_im": [[0.0, 0.0], [0.0, 0.0]]},
    )
    assert not rep.passed
    assert not rep.hard_constraints_passed
    assert any(v.code == "UNPHYSICAL_DENSITY_MATRIX" for v in rep.violations)


def test_blocks_mzi_reflectivity_shortcut():
    verifier = RLVRVerifier()
    task = build_task_instance("l2_dual_rail_mzi_switch", seed=42)
    bench = task.initial_bench.model_copy(deep=True)
    bench.components.extend(
        [
            ComponentSpec(id="bs1", type=ComponentType.BS, x=5, y=7, params={"orientation": "/", "reflectivity": 0.92}),
            ComponentSpec(id="bs2", type=ComponentType.BS, x=10, y=3, params={"orientation": "/", "reflectivity": 0.5}),
            ComponentSpec(id="m1", type=ComponentType.MIRROR, x=5, y=3, params={"orientation": "/"}),
            ComponentSpec(id="m2", type=ComponentType.MIRROR, x=10, y=7, params={"orientation": "/"}),
        ]
    )
    rep = verifier.verify(task, bench)
    assert not rep.passed
    assert any(v.code == "MZI_BS_SHORTCUT" for v in rep.violations)


def test_blocks_topological_trivial_pass_through_shortcut():
    verifier = RLVRVerifier()
    task = build_task_instance("l2_topological_qw_boundary", seed=42)
    # Leaving bench untouched sends 100% straight to apd_0 without bidirectional BDs or nontrivial coin!
    rep = verifier.verify(task, task.initial_bench)
    assert not rep.passed
    codes = {v.code for v in rep.violations}
    assert "MISSING_BIDIRECTIONAL_BD" in codes
    assert "TRIVIAL_COIN_SHORTCUT" in codes


def test_observation_never_leaks_hidden_faults_or_l3_exact_probs():
    env = LiangGuangEnv()
    obs = env.reset(task_id="l3_single_qubit_qst", seed=42)
    for comp in obs.bench.components:
        assert comp.hidden_params == {}
    for apd in obs.apds:
        assert apd.exact_prob == 0.0
        assert apd.stokes.s0 == 0.0
    assert obs.global_visibility == 0.0
