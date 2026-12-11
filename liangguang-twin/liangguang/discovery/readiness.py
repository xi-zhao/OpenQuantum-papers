"""Public discovery contracts and free-bench diagnostics shared by REST and MCP."""

from liangguang.discovery.inventory import audit_bench_against_inventory, default_assumed_lab_inventory
from liangguang.discovery.ledger import build_photon_ledger
from liangguang.discovery.novelty import audit_candidate_novelty
from liangguang.discovery.tracks import TRACKS
from liangguang.physics.engine import QuantumOpticsEngine
from liangguang.physics.gaussian_3d import trace_3d_gaussian_bench


def discovery_tracks():
    contracts = []
    for factory in TRACKS.values():
        c = factory()
        contracts.append(
            dict(
                task_id=c.task_id,
                detector_budget=c.detector_budget,
                incident_trials=c.incident_trials,
                exposure_s=c.exposure_s,
                eval_budget=c.eval_budget,
                observation=c.observation,
                optimistic_bound=c.optimistic_bound,
                bound_basis=c.bound_basis,
                min_resolvable_margin=c.min_resolvable_margin,
                strong_baselines=list(c.strong_baseline_factory()),
            )
        )
    inventory = default_assumed_lab_inventory()
    return dict(
        tracks=contracts,
        inventory=dict(
            provenance="assumed",
            items=inventory.model_dump(mode="json")["items"],
            unknown_fields=sorted({field for item in inventory.items for field in item.unknown_fields}),
        ),
        phase2_gates=[
            "逐件清点实物，记录型号、数量、可调范围与证据来源",
            "逐端口标定绝对传输、耦合效率与探测效率",
            "记录入射参考通量或已知试次及曝光时长",
            "逐探测器测量暗计数率与死时间",
            "提供带时间戳的先导与独立重装确认批次，冻结方案后交错采集",
        ],
    )


def audit_discovery_readiness(bench, *, incident_trials=None, flux_reference=None):
    engine = QuantumOpticsEngine()
    inventory = audit_bench_against_inventory(bench, default_assumed_lab_inventory())
    ledger = build_photon_ledger(
        bench,
        engine,
        optical_model="gaussian_3d",
        incident_trials=incident_trials,
        flux_reference=flux_reference,
    )
    return dict(
        inventory=inventory,
        photon_ledger=ledger.model_dump(mode="json"),
        gaussian_3d=trace_3d_gaussian_bench(bench),
        novelty_audit=audit_candidate_novelty(bench, engine=engine),
    )
