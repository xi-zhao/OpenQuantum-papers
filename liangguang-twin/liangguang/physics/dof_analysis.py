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
    epr_metrics,
    homodyne_frame,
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
        ["stokes", "concurrence", "chsh_exact"],
        ["hyperentangled_bsm", "oam_parity_sorter", "3d_2d_walk"],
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
        ["wigner_ellipse", "epr", "differential_phase_qfi"],
        ["cv_epr_squeezed"],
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
        )
        if k in data
    }
    if "cv" in data:
        cv = data["cv"]
        out.update(
            epr=cv.get("epr"),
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
    if req.squeeze_mode == "two_mode":
        cv["epr_at_lo"] = epr_metrics(homodyne_frame(b, cv))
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
    if kind == "wcs":
        stats["decoy"] = analyze_decoy_state_wcs(v, v / 2, eff)
    return stats


def tool_json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
