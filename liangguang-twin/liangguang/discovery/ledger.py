"""Single-photon trials and absolute Poisson singles forecasts at the APD reference plane."""

from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, model_validator

from liangguang.core.types import BenchState, ComponentType
from liangguang.physics.engine import QuantumOpticsEngine, _dead_time_rate, _get_param, calibrated_apd_qe


class FluxReference(BaseModel):
    """Counts are integrated over the reference exposure, at the input reference plane."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    incident_flux_hz: PositiveFloat | None = None
    reference_counts: int | None = Field(None, ge=0, strict=True)
    reference_efficiency: float | None = Field(None, gt=0, le=1)
    exposure_s: PositiveFloat | None = None

    @model_validator(mode="after")
    def check_reference(self):
        if self.incident_flux_hz is None:
            if self.reference_counts is None or self.reference_efficiency is None or self.exposure_s is None:
                raise ValueError("Reference channel needs counts, efficiency and exposure_s")
        elif any(v is not None for v in (self.reference_counts, self.reference_efficiency, self.exposure_s)):
            raise ValueError("Specify one flux reference")
        return self

    def rate(self):
        if self.incident_flux_hz is not None:
            return self.incident_flux_hz
        return self.reference_counts / (self.reference_efficiency * self.exposure_s)

    @classmethod
    def parse(cls, value):
        if isinstance(value, (float, int)):
            return cls(incident_flux_hz=value)
        return cls.model_validate(value)


class PortEventRecord(BaseModel):
    detector_id: str
    optical_arrival_prob: float
    calibrated_qe: float
    expected_signal_rate_hz: float
    pump_leakage_hz: float
    dark_count_hz: float
    dead_time_ns: float
    deadtime_corrected_rate_hz: float
    expected_counts: float
    observed_counts: int


class PhotonLedger(BaseModel):
    count_origin: Literal["synthetic_deterministic", "synthetic_sampled"]
    seed: int
    trial_model: Literal["known_incident_trials", "referenced_poisson", "unknown_flux_poisson"]
    incident_trials: int | None
    optical_model: Literal["engine", "gaussian_3d"]
    flux_basis: Literal["trial_count", "reference", "nominal_source_forecast"]
    incident_flux_hz: float
    exposure_s: float
    expected_incident_photons: float
    reference_channel: FluxReference | None
    ports: dict[str, PortEventRecord]
    total_optical_arrival_prob: float
    total_detected_signal_prob: float
    calibrated_throughput: float
    # Signal-only no-click probability per incident photon, before electronic dead time.
    unclicked_prob: float | None
    optical_accounting: dict[str, float]


def build_photon_ledger(
    bench: BenchState,
    engine: QuantumOpticsEngine,
    *,
    integration_time_s=None,
    deterministic_counts=True,
    flux_reference=None,
    incident_trials=None,
    seed=42,
    optical_model="engine",
) -> PhotonLedger:
    """Observed counts here are synthetic. Without reference, rates use the labeled source forecast."""
    exposure = bench.integration_time_s if integration_time_s is None else integration_time_s
    if not np.isfinite(exposure) or exposure <= 0:
        raise ValueError("Exposure must be positive and finite")
    sources = [c for c in bench.components if c.type == ComponentType.PPKTP]
    if len(sources) != 1 or _get_param(sources[0], "spdc_mode") != "heralded":
        raise ValueError("Single-photon accounting requires one heralded source")
    ref = FluxReference.parse(flux_reference) if flux_reference is not None else None
    src = sources[0]
    flux = (
        ref.rate()
        if ref
        else float(_get_param(src, "pair_rate_hz")) * float(_get_param(src, "pump_power_mw")) / 10
    )
    if incident_trials is not None:
        if type(incident_trials) is not int or incident_trials < 0 or ref is not None:
            raise ValueError("Specify a nonnegative incident trial count or a flux reference")
        flux = incident_trials / exposure
    if not np.isfinite(flux) or flux < 0:
        raise ValueError("Invalid source flux")
    sim = engine.simulate(bench, deterministic_counts=True, full_precision=True)
    arrival = {port.detector_id: port.exact_prob for port in sim.apds}
    optical_accounting = sim.port_accounting
    if optical_model == "gaussian_3d":
        from liangguang.physics.gaussian_3d import trace_3d_gaussian_bench

        trace = trace_3d_gaussian_bench(bench)
        arrival = trace["apd_arrival_probs"]
        optical_accounting = {
            "detected_prob": sum(arrival.values()),
            "absorption_loss_prob": trace["optical_loss_prob"],
            "escaped_or_dumped_prob": trace["escaped_or_dumped_prob"],
            "truncated_prob": trace["truncated_branch_power"],
            "completeness_residual": abs(trace["closure_residual"]),
        }
    elif optical_model != "engine":
        raise ValueError("Unknown optical arrival model")
    rng = np.random.default_rng(seed)
    ports = {}
    for a in sim.apds:
        detector = bench.get_component(a.detector_id)
        qe = calibrated_apd_qe(detector)
        dark = float(_get_param(detector, "dark_count_hz"))
        dead = float(_get_param(detector, "dead_time_ns"))
        probability = arrival.get(a.detector_id, 0.0)
        if probability < -1e-12 or dark < 0 or dead < 0 or not np.isfinite([dark, dead, probability]).all():
            raise ValueError(f"Invalid detector rate model at {a.detector_id}")
        probability = max(0.0, probability)
        signal = flux * probability * qe
        rate = _dead_time_rate(signal + a.pump_leakage_hz + dark, dead)
        mean = exposure * rate
        ports[a.detector_id] = PortEventRecord(
            detector_id=a.detector_id,
            optical_arrival_prob=probability,
            calibrated_qe=qe,
            expected_signal_rate_hz=signal,
            pump_leakage_hz=a.pump_leakage_hz,
            dark_count_hz=dark,
            dead_time_ns=dead,
            deadtime_corrected_rate_hz=rate,
            expected_counts=mean,
            observed_counts=round(mean)
            if deterministic_counts or incident_trials is not None
            else int(rng.poisson(mean)),
        )
    arrived = sum(p.optical_arrival_prob for p in ports.values())
    clicked = sum(p.optical_arrival_prob * p.calibrated_qe for p in ports.values())
    if arrived > 1 + 1e-9 or clicked > 1 + 1e-9:
        raise ValueError("Optical probabilities exceed one incident photon")
    trial_model = "referenced_poisson" if ref else "unknown_flux_poisson"
    basis = "reference" if ref else "nominal_source_forecast"
    if incident_trials is not None:
        trial_model, basis = "known_incident_trials", "trial_count"
        # Effective live fraction matches the nonparalyzable mean-rate model
        # above. Simultaneously sample exclusive photon events, then backgrounds.
        live = [
            1 / (1 + (p.expected_signal_rate_hz + p.pump_leakage_hz + p.dark_count_hz) * p.dead_time_ns * 1e-9)
            for p in ports.values()
        ]
        click = [p.optical_arrival_prob * p.calibrated_qe * f for p, f in zip(ports.values(), live)]
        partition = np.asarray([*click, max(0.0, 1 - sum(click))])
        partition /= partition.sum()
        if deterministic_counts:
            expected = incident_trials * partition
            trials = np.floor(expected).astype(int)
            # Largest remainder allocation preserves the incident trial budget.
            order = np.argsort(trials - expected, kind="stable")
            trials[order[: incident_trials - trials.sum()]] += 1
        else:
            trials = rng.multinomial(incident_trials, partition)
        for p, count, f in zip(ports.values(), trials, live):
            bg = exposure * (p.dark_count_hz + p.pump_leakage_hz) * f
            p.observed_counts = int(count + (round(bg) if deterministic_counts else rng.poisson(bg)))
    return PhotonLedger(
        count_origin="synthetic_deterministic" if deterministic_counts else "synthetic_sampled",
        seed=seed,
        optical_model=optical_model,
        trial_model=trial_model,
        incident_trials=incident_trials,
        flux_basis=basis,
        reference_channel=ref,
        exposure_s=exposure,
        incident_flux_hz=flux,
        expected_incident_photons=exposure * flux,
        ports=ports,
        total_optical_arrival_prob=arrived,
        total_detected_signal_prob=clicked,
        calibrated_throughput=clicked,
        unclicked_prob=max(0, 1 - clicked) if ref or incident_trials is not None else None,
        optical_accounting=optical_accounting,
    )
