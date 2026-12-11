"""Single-photon instrument caching, independent two-path controls and resource-normalized CFI."""

from collections import defaultdict, deque
import hashlib
import json
import math

import numpy as np

from liangguang.core.catalog import COMPONENT_CATALOG
from liangguang.core.types import ComponentType as T, Direction
from liangguang.physics.engine import QuantumOpticsEngine, calibrated_apd_qe
from liangguang.physics.jones import bloch_to_rho, state_vector
from liangguang.physics.optical_path import WAVELENGTH_UM, _N_AIR_810, coherence_length_um, material_paths_mm


def canonical_bench_signature(bench, *, calibration_version=None):
    data = bench.evidence_snapshot(mode="json")
    data["components"].sort(key=lambda c: c["id"])
    data["calibration_version"] = calibration_version
    data["carrier_wavelength_um"] = WAVELENGTH_UM
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _source(bench):
    sources = [c for c in bench.components if c.type == T.PPKTP]
    if len(sources) != 1 or sources[0].params.get("spdc_mode", "heralded") != "heralded":
        raise ValueError("Expected one heralded single-photon input")
    if len({(c.x, c.y) for c in bench.components}) != len(bench.components) or len(
        {c.id for c in bench.components}
    ) != len(bench.components):
        raise ValueError("Ambiguous component placement or ID")
    return sources[0]


def _rho(state):
    if isinstance(state, str):
        if state.upper() not in {"H", "V", "D", "A", "R", "L"}:
            raise ValueError("Unknown input polarization")
        state = state_vector(state)
    a = np.asarray(state)
    if a.shape == (3,) and np.isrealobj(a) and np.linalg.norm(a) <= 1 + 1e-12:
        return bloch_to_rho(*a)
    if a.shape == (2,) and abs(np.linalg.norm(a) - 1) < 1e-12:
        return np.outer(a, a.conj())
    if (
        a.shape == (2, 2)
        and np.allclose(a, a.conj().T, atol=1e-12, rtol=0)
        and abs(a.trace() - 1) < 1e-12
        and np.linalg.eigvalsh(a)[0] >= -1e-12
    ):
        return a
    raise ValueError("Expected a physical optical Stokes vector, ket, or qubit density matrix")


class CachedPortOperatorEvaluator:
    """Last-instrument cache. Inputs are prepared states at the source output plane."""

    def __init__(self, engine=None):
        self.engine = engine or QuantumOpticsEngine()
        self._key = None
        self.cache_misses = 0

    def evaluate_batch(self, bench, input_states, *, calibration_version=None, full_precision=False):
        """Match native APD output precision; full_precision exposes the raw Born probabilities."""
        signature = canonical_bench_signature(bench, calibration_version=calibration_version)
        key = (signature, self.engine.max_hops, self.engine.max_rays, self.engine.intensity_cutoff)
        if key != self._key:
            _source(bench)
            paths = {}
            sim = self.engine.simulate(bench, deterministic_counts=True, path_trace=paths)
            ids = [p.detector_id for p in sim.apds]
            effects = [self.engine._port_effect(paths["arrivals"].get(d, [])) for d in ids]
            self._ids, self._effects = ids, np.asarray(effects).reshape(-1, 2, 2)
            self._key = key
            self.cache_misses += 1
        states = np.asarray([_rho(s) for s in input_states]).reshape(-1, 2, 2)
        values = np.einsum("dab,nba->nd", self._effects, states).real
        return [
            dict(zip(self._ids, (float(p) if full_precision else round(float(p), 8) for p in row)))
            for row in values
        ]


def _independent_paths(bench, src, engine, blocked):
    """Enumerate spatial scattering matrices for the BS / mirror control family.

    Each exit has its own environment. A lost input and an observed output
    cannot interfere. Delayed histories in the same exit overlap continuously.
    """
    grid = {(c.x, c.y): c for c in bench.components}
    ports = defaultdict(list)
    air = _N_AIR_810 * bench.grid_pitch_mm * 1000
    dx, dy = Direction(src.params.get("emit_dir", "E")).delta()
    todo = deque([(src.x + dx, src.y + dy, dx, dy, np.eye(2, dtype=complex), air, air, 0)])
    processed = 0
    while todo:
        x, y, dx, dy, mat, phase, delay, depth = todo.popleft()
        c = grid.get((x, y))
        here = (mat, phase, delay)
        if not (0 <= x < bench.width and 0 <= y < bench.height):
            ports["escaped_edge_prob", x, y, dx, dy].append(here)
            continue
        if (
            depth >= engine.max_hops
            or processed >= engine.max_rays
            or np.vdot(mat, mat).real / 2 < engine.intensity_cutoff
        ):
            ports["truncated_prob", x, y, dx, dy].append(here)
            continue
        processed += 1
        if c and blocked and c.id == blocked[0] and (dx, dy) == Direction(blocked[1]).delta():
            ports["rejected_dump_prob", x, y, dx, dy].append(here)
            continue
        if c and c.type == T.APD:
            ports["detected_prob", c.id, dx, dy].append(here)
            continue
        outputs = [(dx, dy, mat)]
        if c:
            p = COMPONENT_CATALOG[c.type].default_params | c.params
            sign = -1 if p.get("orientation", "/") == "/" else 1
            rx, ry = sign * dy, sign * dx
            if c.type == T.BS:
                refl = p["reflectivity"]
                transmission = 1 - p["transmission_loss"]
                outputs = [(dx, dy, math.sqrt(1 - refl) * mat), (rx, ry, 1j * math.sqrt(refl) * mat)]
            elif c.type == T.DM:
                transmission = p["transmission_810"] * (0.15 if p["cutoff_nm"] > 770 else 1)
            elif c.type in (T.PBS, T.BD):
                transmission = float(
                    np.clip(p["transmission"] * c.hidden_params.get("transmission_scale", 1), 0.05, 1)
                )
                if c.type == T.PBS:
                    leak = 1 / max(p["extinction_ratio"], 10)
                    weights = np.array([1, leak]) / (1 + leak)
                    if "t_h" in p or "t_v" in p:
                        weights = np.array([p.get("t_h", 1), p.get("t_v", leak)])
                    outputs = [
                        (dx, dy, np.diag(np.sqrt(weights)) @ mat),
                        (rx, ry, 1j * np.diag(np.sqrt(1 - weights)) @ mat),
                    ]
                else:
                    extraordinary = np.diag([1.0, 0.0] if p.get("displaced_pol", "V") == "H" else [0.0, 1.0])
                    pitch = p["pitch_tilt_mrad"] + c.hidden_params.get("pitch_tilt_mrad", 0)
                    angle = (
                        p["phase_offset_deg"]
                        + c.hidden_params.get("phase_fault_deg", 0)
                        + 10.5 * p["walkoff_mm"] * pitch
                    )
                    outputs = [
                        (dx, dy, (np.eye(2) - extraordinary) @ mat),
                        (dx, dy, np.exp(1j * np.deg2rad(angle)) * extraordinary @ mat),
                    ]
            elif c.type == T.MIRROR:
                tilt = math.hypot(
                    p["tip_tilt_mrad"] + c.hidden_params.get("tilt_fault_mrad", 0),
                    p["yaw_tilt_mrad"] + c.hidden_params.get("yaw_fault_mrad", 0),
                )
                transmission = (
                    p["reflectivity"] * p.get("transmission", 1) * math.exp(-0.5 * (tilt / 2.2) ** 2)
                )
                angle = p["phase_shift_deg"] + c.hidden_params.get("phase_fault_deg", 0)
                outputs = [(rx, ry, np.exp(1j * np.deg2rad(angle)) * mat)]
                stage = math.sqrt(2) * (p["stage_offset_mm"] * 1000 + p["piezo_nm"] * 0.001)
                phase += stage
                delay += stage
            elif c.type in (T.HWP, T.QWP):
                angle = np.deg2rad(
                    p["angle_deg"] + p["zero_offset_deg"] + c.hidden_params.get("zero_offset_deg", 0)
                )
                axis = np.array([-np.sin(angle), np.cos(angle)])
                retardance = np.deg2rad(
                    (180 if c.type == T.HWP else 90)
                    + p["retardance_err_deg"]
                    + c.hidden_params.get("retardance_err_deg", 0)
                    + 0.015 * (p["tilt_deg"] + c.hidden_params.get("tilt_deg", 0)) ** 2
                )
                outputs = [(dx, dy, (np.eye(2) + np.expm1(1j * retardance) * np.outer(axis, axis)) @ mat)]
                transmission = p["transmission"]
            else:
                raise ValueError(f"Unsupported optic in independent two-path control: {c.type.value}")
            if transmission < 1:
                ports["absorption_loss_prob", c.id, dx, dy].append(
                    (math.sqrt(1 - transmission) * mat, here[1], here[2])
                )
            phase_mm, group_mm = material_paths_mm(c)
            phase += 1000 * phase_mm
            delay += 1000 * group_mm
        else:
            transmission = 1
        for index, (u, v, m) in enumerate(outputs):
            step_x, step_y = u, v
            phase_out, delay_out = phase + air, delay + air
            m = m * math.sqrt(transmission)
            if index and c.type == T.BD:
                offset = int(p.get("displacement_dir", 1)) * (
                    -1 if c.hidden_params.get("flip_displacement") else 1
                )
                step_x += abs(v) * offset
                step_y += abs(u) * offset
                ep, eg = material_paths_mm(c, True)
                phase_out += 1000 * (ep - phase_mm)
                delay_out += 1000 * (eg - group_mm)
            if index and c.type == T.PBS and p.get("beam_dump_reflected"):
                ports["rejected_dump_prob", c.id, u, v].append((m, phase_out, delay_out))
            elif transmission:
                todo.append((x + step_x, y + step_y, u, v, m, phase_out, delay_out, depth + 1))
    return ports


def independent_port_matrix_audit(
    bench, input_states, *, engine=None, blocked_incidence=None, tolerance=1e-6
):
    """Compare all output, loss, dump and cutoff channels against an independent small-matrix solver."""
    eng = engine or QuantumOpticsEngine()
    b = bench.model_copy(deep=True)
    src = _source(b)
    paths = _independent_paths(b, src, eng, blocked_incidence)
    length = src.params.get("coherence_length_um", coherence_length_um(810.0, 30.0))
    dt = (
        src.params.get("crystal_temp_c", 25)
        - src.params.get("target_temp_c", 25)
        - src.hidden_params.get("temp_offset_c", 0)
    )
    visibility = (
        src.params.get("initial_coherence", 0.74)
        * math.exp(-0.5 * (dt / 2.2) ** 2)
        * src.hidden_params.get("initial_mode_quality", 1)
    )
    effects = {}
    for key, entries in paths.items():
        operator = np.zeros((2, 2), complex)
        for i, (left, carrier, group) in enumerate(entries):
            operator += left.conj().T @ left
            for right, cp, gp in entries[:i]:
                overlap = visibility * np.exp(
                    -4 * math.log(2) * ((group - gp) / length) ** 2
                    + 2j * np.pi * (carrier - cp) / WAVELENGTH_UM
                )
                cross = overlap * right.conj().T @ left
                operator += cross + cross.conj().T
        effects[key] = operator
    closure = float(np.linalg.norm(sum(effects.values()) - np.eye(2), 2))
    rows, errors = [], []
    for state in input_states:
        rho = _rho(state)
        src.hidden_params["hidden_bloch"] = [
            float((rho[0, 0] - rho[1, 1]).real),
            2 * rho[1, 0].real,
            2 * rho[1, 0].imag,
        ]
        sim = eng.simulate(
            b, deterministic_counts=True, blocked_incidence=blocked_incidence, full_precision=True
        )
        probs = {p.detector_id: 0.0 for p in sim.apds}
        totals = defaultdict(float)
        for key, op in effects.items():
            value = float(np.trace(op @ rho).real)
            totals[key[0]] += value
            if key[0] == "detected_prob":
                probs[key[1]] += value
        errors.extend(abs(probs[a.detector_id] - a.exact_prob) for a in sim.apds)
        errors.extend(
            abs(totals[k] - v) for k, v in sim.port_accounting.items() if k != "completeness_residual"
        )
        missed = sum(v for k, v in totals.items() if k != "detected_prob")
        clicked = 0.0
        for cid, val in probs.items():
            qe = calibrated_apd_qe(b.get_component(cid))
            clicked += qe * val
            missed += (1 - qe) * val
        errors.extend([abs(clicked + missed - 1), sim.port_accounting["completeness_residual"]])
        rows.append(
            {
                "port_probs": probs,
                "unclicked_prob": missed,
                "detected_signal_prob": clicked,
                "optical_accounting": dict(totals),
            }
        )
    if not rows:
        raise ValueError("At least one input state is required")
    err = max(errors)
    return {
        "passed": max(err, closure) < tolerance,
        "max_probability_error": err,
        "completeness_residual": closure,
        "states": rows,
    }


def evaluate_single_pass_phase_metrology(
    theta,
    *,
    input_state="D",
    effects=None,
    success_ports=None,
    resolve_failures=True,
    reported_metric="full_event_cfi_per_incident_photon",
):
    """Phase in radians encoded once by diag(1, exp(i theta)). Effects follow encoding.

    Supply the observable click POVM (including any resolved failure clicks).
    The complement is the no-click effect for known incident trials.
    """
    if effects is None:
        effects = {k: _rho(k) for k in ("D", "A")}
    if not effects or "unclicked" in effects:
        raise ValueError("Supply named click effects; unclicked is reserved")
    operators = {k: np.asarray(v, dtype=complex) for k, v in effects.items()}
    operators["unclicked"] = np.eye(2) - sum(operators.values())
    for op in operators.values():
        if (
            op.shape != (2, 2)
            or not np.isfinite(op).all()
            or not np.allclose(op, op.conj().T, atol=1e-12, rtol=0)
            or np.linalg.eigvalsh(op)[0] < -1e-12
        ):
            raise ValueError("Nonphysical qubit POVM")
    if not np.isfinite(theta):
        raise ValueError("Phase must be finite")
    u = np.diag([1, np.exp(1j * theta)])
    eigenvalues, eigenvectors = np.linalg.eigh(_rho(input_state))
    # Columns form a purification. Evaluate probabilities as squared norms to
    # avoid catastrophic cancellation at an almost-dark interferometer port.
    field = u @ (eigenvectors * np.sqrt(np.maximum(eigenvalues, 0)))
    derivative = np.diag([0, 1j]) @ field
    success = set(effects) if success_ports is None else set(success_ports)
    if not success or not success <= effects.keys():
        raise ValueError("Unknown or empty success ports")
    success_ops = [operators[k] for k in operators if k in success]
    failure_ops = [operators[k] for k in effects if k not in success]
    if not resolve_failures and failure_ops:
        failure_ops = [sum(failure_ops)]
    failure_ops.append(operators["unclicked"])

    def stats(ops):
        rows = []
        for op in ops:
            eigenvalues, basis = np.linalg.eigh(op)
            root = np.sqrt(np.maximum(eigenvalues, 0))[:, None] * basis.conj().T
            amp, slope = root @ field, root @ derivative
            p = np.vdot(amp, amp).real
            dp = 2 * np.vdot(amp, slope).real
            dark_limit = 4 * np.vdot(slope, slope).real
            rows.append((p, dp, dark_limit))
        return np.array(rows)

    def information(events):
        # At a quadratic dark fringe take the continuous local limit 2 p''.
        return sum(d * d / p if p > np.finfo(float).eps ** 2 * limit else limit for p, d, limit in events)

    selected = stats(success_ops)
    ps, ds, _ = selected.sum(axis=0)
    total = information(selected) + information(stats(failure_ops))
    conditional = None
    if ps > 0:
        conditional = information([(p / ps, (d - p * ds / ps) / ps, dd / ps) for p, d, dd in selected])
    bound = bool(total > 1 + 1e-9)
    if reported_metric not in {"full_event_cfi_per_incident_photon", "postselected_cfi"}:
        raise ValueError("Unknown CFI reporting metric")
    cheat = bool(reported_metric == "postselected_cfi" and ps < 1 - 1e-12)
    return {
        "full_event_cfi_per_incident_photon": float(total),
        "postselected_cfi": conditional,
        "success_prob": float(ps),
        "violates_single_pass_qfi_bound": bound,
        "postselection_cheat_detected": cheat,
        "accepted": not (cheat or bound),
    }
