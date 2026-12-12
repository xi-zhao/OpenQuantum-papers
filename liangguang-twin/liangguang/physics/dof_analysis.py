"""Shared public experiment operations for agent interfaces."""

from math import cos, radians, sin, sqrt
import json

import numpy as np
from pydantic import BaseModel, Field, model_validator
from typing import Literal

from liangguang.core.catalog import COMPONENT_CATALOG
from liangguang.core.types import BenchState
from .cv_gaussian import (
    compile_and_simulate_cv_bench,
    squeezed_mzi_qfi,
)
from .engine import QuantumOpticsEngine
from .multidof_presets import MULTIDOF_PRESETS, epr_bench, landmark
from .photon_number import (
    analyze_decoy_state_wcs,
    detector_statistics,
    source_statistics,
)


# Spatial rails include both on-board paths and out-of-plane walks.
CATALOG = {
    "pol": (
        ["pol"],
        ["stokes", "concurrence", "chsh_exact", "unconditional_fidelity"],
        ["hyperentangled_bsm", "oam_parity_sorter", "3d_2d_walk", "teleportation_ff", "entanglement_swapping_ff"],
    ),
    "spatial": (
        ["path_2d", "path_3d"],
        ["exact_prob", "z_plane_probs"],
        ["3d_2d_walk"],
    ),
    "oam": (
        ["oam"],
        ["oam_probs", "oam_corr"],
        ["oam_parity_sorter", "oam_entanglement_cglmp"],
    ),
    "radial": (["radial"], ["radial_p_probs"], []),
    "time": (
        ["time"],
        ["time_bin_probs", "delta_t_probs", "franson_middle_slot_probs"],
        ["franson_time_bin", "time_multiplexed_walk", "hyperentangled_bsm"],
    ),
    "freq": (["freq"], ["freq_bin_probs", "freq_corr", "qfp"], ["qfp_freq_hadamard"]),
    "photon_number": (
        ["photon_number"],
        ["g2_zero", "g2_heralded", "photon_number_probs", "threshold_click"],
        [],
    ),
    "cv_quadrature": (
        ["gaussian", "cv_quadrature"],
        ["wigner_ellipse", "epr", "differential_phase_qfi", "wigner_negativity_volume"],
        ["cv_epr_squeezed", "nongaussian_cat_subtraction"],
    ),
}


def capabilities():
    rows = []
    for key, (tags, observables, presets) in CATALOG.items():
        devices = [
            c.type.value
            for c in COMPONENT_CATALOG.values()
            if set(c.dof_tags).intersection(tags)
        ]
        if key == "photon_number":
            devices = ["PPKTP", "BS", "APD"]
        rows.append(
            dict(
                id=key,
                engine_tags=tags,
                devices=devices,
                observables=observables,
                presets=["dof_" + p for p in presets],
            )
        )
    radial = dict(
        components=[
            dict(id="s", type="PPKTP", x=0, y=4),
            dict(
                id="hologram",
                type="SLM",
                x=1,
                y=4,
                params=dict(mode="radial_p", delta_l=0, delta_p=1),
            ),
            dict(id="readout", type="APD", x=2, y=4),
        ]
    )
    number = dict(
        components=[
            dict(
                id="s", type="PPKTP", x=0, y=4, params=dict(source_kind="tmsv", p=0.05)
            ),
            dict(id="signal", type="APD", x=2, y=4, params=dict(detector_mode="pnrd")),
            dict(id="idler", type="APD", x=0, y=6),
        ]
    )
    for row in rows:
        row["example_request"] = (
            dict(preset_id=row["presets"][0])
            if row["presets"]
            else dict(bench=radial if row["id"] == "radial" else number)
        )
    return dict(
        dofs=rows,
        presets=list(MULTIDOF_PRESETS),
        exploration_arena="multidof_discovery",
        hybrid_protocols=[
            dict(
                id="feedforward",
                name="主动经典前馈与自适应 MBQC",
                protocols=["teleportation", "entanglement_swapping", "mbqc_cluster"],
                endpoint="/api/physics/feedforward",
                presets=["dof_teleportation_ff", "dof_entanglement_swapping_ff"],
            ),
            dict(
                id="nongaussian_cv",
                name="非高斯 CV-DV 混合光子学（光子减法/加法猫态）",
                operations=["photon_subtraction", "photon_addition"],
                endpoint="/api/physics/nongaussian-cv",
                presets=["dof_nongaussian_cat_subtraction"],
            ),
        ],
    )


class MultiExperiment(BaseModel, extra="forbid"):
    preset_id: str | None = None
    bench: BenchState | None = None
    setting_overrides: dict[str, dict] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def from_bench_or_id(cls, value):
        if isinstance(value, str):
            return dict(preset_id=value)
        if (
            isinstance(value, dict)
            and "components" in value
            and value.keys() <= BenchState.model_fields.keys()
        ):
            return dict(bench=value)
        return value

    @model_validator(mode="after")
    def one_input(self):
        if (self.preset_id is None) == (self.bench is None):
            raise ValueError("Provide one preset_id or bench")
        return self

    def resolve(self):
        if self.bench is not None:
            b = self.bench.model_copy(deep=True)
        elif self.preset_id in MULTIDOF_PRESETS:
            b = MULTIDOF_PRESETS[self.preset_id]["builder"]()
        else:
            raise ValueError(f"Unknown multi-DOF preset {self.preset_id}")
        for cid, values in self.setting_overrides.items():
            c = b.get_component(cid)
            if not c:
                raise ValueError(f"Unknown component {cid}")
            c.params.update(values)
        return b


def readouts(sim):
    data = sim.multidof
    out = {
        k: data[k]
        for k in (
            "qfp",
            "delta_t_probs",
            "franson_middle_slot_probs",
            "z_plane_probs",
            "completeness_residual",
            "feedforward",
            "nongaussian",
        )
        if k in data
    }
    if "cv" in data:
        cv = data["cv"]
        out.update(
            epr=cv.get("epr"),
            epr_at_lo=cv.get("epr_at_lo"),
            quadrature_variance={k: v["variance"] for k, v in cv["detectors"].items()},
        )
    if "photon_number" in data:
        out.update(
            {
                k: data["photon_number"].get(k)
                for k in ("g2_zero", "g2_heralded", "multipair_chsh_factor")
            }
        )
    if sim.coincidences:
        out["coincidence_probs"] = {
            f"{c.apd_a},{c.apd_b}": c.exact_prob
            for c in sim.coincidences
            if c.exact_prob > 1e-12
        }
    modes = {}
    for d in sim.apds:
        row = {
            key: dist
            for tag, key in (
                ("oam", "oam_probs"),
                ("radial", "radial_p_probs"),
                ("time", "time_bin_probs"),
                ("freq", "freq_bin_probs"),
            )
            if tag in sim.active_dofs and (dist := getattr(d, key))
        }
        if "photon_number" in sim.active_dofs:
            row["photon_number_probs"] = d.photon_number_probs
        if row:
            modes[d.detector_id] = {
                key: dict(sorted(dist.items(), key=lambda item: -item[1])[:6])
                for key, dist in row.items()
            }
    if modes:
        out["leading_detector_bins"] = modes
    return out


def simulate(bench):
    return QuantumOpticsEngine().simulate(
        bench, deterministic_counts=True, full_precision=True
    )


def experiment(req):
    return simulate(req.resolve()).model_dump(mode="json")


class CVRequest(BaseModel, extra="forbid", allow_inf_nan=False):
    squeezing_db: float = Field(default=6.0, ge=0, le=60)
    loss_db: float = Field(default=0.0, ge=0)
    lo_phase_deg: float = 0.0
    squeeze_mode: Literal["single", "two_mode"] = "two_mode"
    coherent_n: float = Field(default=0.0, ge=0)


def gaussian(req):
    b = landmark(epr_bench, "LO sweep")
    if req.squeeze_mode == "single":
        b.components.remove(b.get_component("bob"))
    b.components[0].params.update(
        squeezing_db=req.squeezing_db, squeeze_mode=req.squeeze_mode
    )
    for c in b.components[1:]:
        c.params.update(
            quantum_efficiency=10 ** (-req.loss_db / 10),
            lo_phase_deg=req.lo_phase_deg,
            n_samples=0,
        )
    cv = compile_and_simulate_cv_bench(b).multidof["cv"]
    cov = np.asarray(cv["covariance"])
    sweep = []
    for offset in range(0, 181, 15):
        phase = req.lo_phase_deg + offset
        u = np.array([cos(radians(phase)), sin(radians(phase))])
        row = dict(lo_phase_deg=phase, variance=float(u @ cov[:2, :2] @ u))
        if req.squeeze_mode == "two_mode":
            row["difference_variance"] = float(np.r_[u, -u] @ cov @ np.r_[u, -u])
        sweep.append(row)
    for detector in cv["detectors"].values():
        detector.pop("samples")
        detector.pop("histogram")
    cv["lo_phase_sweep"] = sweep
    cv["ideal_mzi_reference"] = squeezed_mzi_qfi(
        sqrt(req.coherent_n), req.squeezing_db * np.log(10) / 20
    )
    ideal = cv["ideal_mzi_reference"]
    ideal["qfi_over_sql"] = ideal["qfi"] / ideal["sql"] if ideal["sql"] else None
    return cv


class PhotonRequest(BaseModel, extra="forbid", allow_inf_nan=False):
    source_kind: Literal["wcs", "tmsv", "fock", "ghz"] = "tmsv"
    param_value: float = Field(default=0.05, ge=0)
    detector_eff: float = Field(default=0.65, ge=0, le=1)
    n_photons: int = Field(default=4, ge=0, le=128)


def photon(req):
    from .multiphoton_bench import ghz_pbs_fusion

    kind, v, eff = req.source_kind, req.param_value, req.detector_eff
    if kind == "ghz":
        if req.n_photons != 4:
            raise ValueError("PBS fusion requires four input photons")
        fusion = ghz_pbs_fusion()
        fusion["detected_fourfold_probability"] = (
            fusion["fourfold_probability"] * eff**4
        )
        return fusion
    stats = source_statistics(
        dict(
            source_kind=kind,
            p=v,
            mu=v,
            eta_i=eff,
            eta_a=eff,
            eta_b=eff,
            fock_photons=req.n_photons,
            n_max=req.n_photons,
        )
    )
    stats["pnrd_vs_threshold"] = detector_statistics(
        kind, req.n_photons if kind == "fock" else v, eff, req.n_photons
    )
    if req.source_kind == "wcs":
        stats["decoy"] = analyze_decoy_state_wcs(v, v / 2, eff)
    return stats


class FeedForwardRequest(BaseModel, extra="forbid", allow_inf_nan=False):
    protocol: Literal["teleportation", "entanglement_swapping", "mbqc_cluster"] = "teleportation"
    input_state: str = "D"
    input_bloch: list[float] | None = None
    bell_state: Literal["phi_plus", "phi_minus", "psi_plus", "psi_minus"] = "phi_plus"
    mbqc_angles_deg: list[float] = Field(default_factory=lambda: [30.0, 45.0, 60.0])
    electronic_latency_ns: float = Field(default=50.0, ge=0.0, le=1e6)
    fiber_buffer_delay_ns: float = Field(default=75.0, ge=0.0, le=1e6)
    stage_buffer_delays_ns: list[float] | None = None
    buffer_loss_db: float | None = Field(default=None, ge=0.0, le=60.0)
    switching_efficiency: float = Field(default=1.0, ge=0.0, le=1.0)
    trigger_error_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    enabled: bool = True


def feedforward_analysis(req: FeedForwardRequest) -> dict:
    from .feedforward import FeedForwardRule, simulate_feedforward_protocol

    rule = FeedForwardRule(
        rule_id=f"ff_{req.protocol}",
        protocol=req.protocol,
        input_state=req.input_state,
        input_bloch=req.input_bloch,
        bell_state=req.bell_state,
        mbqc_angles_deg=req.mbqc_angles_deg,
        electronic_latency_ns=req.electronic_latency_ns,
        fiber_buffer_delay_ns=req.fiber_buffer_delay_ns,
        stage_buffer_delays_ns=req.stage_buffer_delays_ns,
        buffer_loss_db=req.buffer_loss_db,
        switching_efficiency=req.switching_efficiency,
        trigger_error_prob=req.trigger_error_prob,
        enabled=req.enabled,
    )
    return simulate_feedforward_protocol(rule).model_dump(mode="json")


class NonGaussianCVRequest(BaseModel, extra="forbid", allow_inf_nan=False):
    operation: Literal["photon_subtraction", "photon_addition"] = "photon_subtraction"
    input_kind: Literal["squeezed", "coherent", "vacuum", "thermal"] = "squeezed"
    squeezing_db: float = Field(default=4.78, ge=0.0, le=15.0)
    squeeze_angle_deg: float = 0.0
    tap_reflectivity: float = Field(default=0.05, gt=0.0, lt=1.0)
    coherent_alpha: float = Field(default=0.6, ge=0.0, le=4.0)
    thermal_n: float = Field(default=0.5, ge=0.0, le=5.0)
    gain_g: float = Field(default=0.15, gt=0.0, le=0.8)
    herald_photons: int = Field(default=1, ge=1, le=2)
    detector_mode: Literal["pnrd", "threshold"] = "pnrd"
    eta_out: float = Field(default=1.0, gt=0.0, le=1.0)
    eta_herald: float = Field(default=1.0, gt=0.0, le=1.0)
    p_dark: float = Field(default=0.0, ge=0.0, le=0.5)
    fock_cutoff: int = Field(default=32, ge=24, le=128)


def nongaussian_cv_analysis(req: NonGaussianCVRequest) -> dict:
    from .nongaussian_cv import simulate_photon_addition, simulate_photon_subtraction

    if req.operation == "photon_addition":
        return simulate_photon_addition(
            input_kind=req.input_kind,
            squeezing_db=req.squeezing_db,
            squeeze_angle_deg=req.squeeze_angle_deg,
            coherent_alpha=req.coherent_alpha,
            thermal_n=req.thermal_n,
            gain_g=req.gain_g,
            add_photons=req.herald_photons,
            detector_mode=req.detector_mode,
            eta_out=req.eta_out,
            eta_herald=req.eta_herald,
            p_dark=req.p_dark,
            fock_cutoff=req.fock_cutoff,
        )
    return simulate_photon_subtraction(
        squeezing_db=req.squeezing_db,
        squeeze_angle_deg=req.squeeze_angle_deg,
        tap_reflectivity=req.tap_reflectivity,
        subtract_photons=req.herald_photons,
        detector_mode=req.detector_mode,
        eta_out=req.eta_out,
        eta_herald=req.eta_herald,
        p_dark=req.p_dark,
        fock_cutoff=req.fock_cutoff,
    )


def tool_json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
