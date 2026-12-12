"""Evidence shared by the drawing, the build inspector and every scheduled setting."""

STAGES = {
    "topology_verified": "拓扑",
    "mechanical_clearance_verified": "机械净空",
    "interface_and_calibration_ready": "接口标定",
    "lab_bench_verified": "实台",
}


def numerical_checks(sim, trace):
    ports = sim.port_accounting
    provenance = sim.multidof.get("provenance", {})
    truncation = max(
        ports["truncated_prob"],
        provenance.get("numerical_truncation_prob", 0),
        trace.get("numerical_truncation_prob", 0),
    )
    residual = max(
        ports["completeness_residual"], sim.multidof.get("qfp", {}).get("probe_completeness_residual", 0)
    )
    converged = (
        0 <= truncation <= 1e-6
        and provenance.get("numerical_converged", True)
        and not trace.get("truncated", False)
    )
    return dict(
        numerical_truncation_prob=truncation,
        numerical_converged=converged,
        completeness_residual=residual,
        topology_verified=bool(converged and 0 <= residual < 1e-6),
    )


def update_readiness(data):
    data["readiness"] = {key: data[key] for key in STAGES}
    data["installable"] = bool(
        data["topology_verified"]
        and data["mechanical_clearance_verified"]
        and data["interface_and_calibration_ready"]
        and data["numerical_converged"]
        and not data.get("errors")
    )
