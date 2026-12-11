"""Thin, finite-aperture geometric optics. Coordinates and optical paths are in mm.

The source emits one normalized Jones mode. Distinct positions/directions on a
bucket detector are orthogonal spatial modes. Null coherence length denotes CW.
"""

from __future__ import annotations

import cmath
import math
from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Any, Literal
from xml.etree import ElementTree as ET

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from liangguang.physics.jones import hwp_matrix, qwp_matrix, state_vector

Kind = Literal["PPKTP", "MIRROR", "BS", "PBS", "HWP", "QWP", "BD", "LENS", "IF", "APD"]
Preset = Literal["fabry_perot", "triangular_sagnac", "bowtie_ring"]
EPS = 1e-9
H = np.diag([1.0, 0.0])
V = np.diag([0.0, 1.0])


class ContinuousOptic(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    id: str = Field(min_length=1)
    type: Kind
    x_mm: float
    y_mm: float
    normal_deg: float
    aperture_mm: float = Field(default=25.4, gt=0)
    params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_params(self):
        for key, val in self.params.items():
            if key == "polarization":
                if val not in ("H", "V", "D", "A", "L", "R"):
                    raise ValueError("Unknown source polarization")
            elif key in {
                "emit_deg",
                "reflectivity",
                "angle_deg",
                "bandwidth_nm",
                "focal_length_mm",
                "carrier_delay_mm",
                "group_delay_mm",
                "phase_deg",
                "forward_phase_deg",
            } and (
                isinstance(val, bool)
                or not isinstance(val, (float, int))
                or not math.isfinite(val)
            ):
                raise ValueError(f"{key} must be finite and numeric")
        if not 0 <= self.params.get("reflectivity", 0.5) <= 1:
            raise ValueError("reflectivity must be between 0 and 1")
        if (
            self.params.get("bandwidth_nm", 1) <= 0
            or self.params.get("focal_length_mm", 1) == 0
        ):
            raise ValueError("Invalid bandwidth or focal length")
        return self


class ContinuousBench(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    width_mm: float = Field(default=900.0, gt=0)
    height_mm: float = Field(default=600.0, gt=0)
    wavelength_nm: float = Field(default=810.0, gt=0)
    coherence_length_um: float | None = Field(default=None, gt=0)
    optics: list[ContinuousOptic] = Field(max_length=256)

    @model_validator(mode="after")
    def validate_layout(self):
        if sum(o.type == "PPKTP" for o in self.optics) != 1:
            raise ValueError("Exactly one PPKTP source is required")
        if len({o.id for o in self.optics}) != len(self.optics):
            raise ValueError("Optic IDs must be unique")
        if any(
            not (0 <= o.x_mm <= self.width_mm and 0 <= o.y_mm <= self.height_mm)
            for o in self.optics
        ):
            raise ValueError("Optic center outside bench")
        return self


def _direction(angle):
    a = math.radians(angle)
    return np.array([math.cos(a), math.sin(a)])


def _angle(vec):
    return math.degrees(math.atan2(vec[1], vec[0]))


def _perp(vec):
    return np.array([-vec[1], vec[0]])


@dataclass
class Ray:
    pos: np.ndarray
    direction: np.ndarray
    transfer: (
        np.ndarray
    )  # Includes the carrier phase, accumulated modulo a wavelength per segment.
    group: float
    carrier: float
    lc: float | None
    history: tuple
    seen: dict
    stop: tuple | None = None
    train: tuple | None = None


def _mode(pos, direction):
    return tuple(round(float(x), 8) for x in (*pos, *direction))


def _scatter(optic, ray, normal):
    """Return direction, Jones transfer, and exit displacement for each port."""
    p, d = optic.params, ray.direction
    matrix = ray.transfer
    reflected = d - 2 * np.dot(d, normal) * normal
    kind = optic.type
    if kind == "BS" or (kind == "MIRROR" and "reflectivity" in p):
        r = p.get("reflectivity", 0.5)
        return [
            (d, math.sqrt(1 - r) * matrix, 0),
            (reflected, 1j * math.sqrt(r) * matrix, 0),
        ]
    if kind == "PBS":
        return [(d, H @ matrix, 0), (reflected, 1j * V @ matrix, 0)]
    if kind == "BD":
        return [(d, H @ matrix, 0), (d, V @ matrix, 4.0)]
    if kind == "MIRROR":
        d = reflected
    elif kind in ("HWP", "QWP"):
        plate = hwp_matrix if kind == "HWP" else qwp_matrix
        matrix = plate(p.get("angle_deg", 0)) @ matrix
    elif kind == "LENS":
        # Ideal thin lens in local slope coordinates, with reversible propagation.
        axis = normal if np.dot(normal, d) > 0 else -normal
        t = _perp(axis)
        height = np.dot(ray.pos - [optic.x_mm, optic.y_mm], t)
        slope = np.dot(d, t) / np.dot(d, axis) - height / p.get(
            "focal_length_mm", 100.0
        )
        d = axis + slope * t
        d /= np.linalg.norm(d)
    return [(d, matrix, 0)]


def _lag_sum(delta, period, ratio, width):
    """Positive lags of a Gaussian-weighted geometric series, lengths in mm."""
    if not ratio:
        return 0j
    # Bound the omitted tails in field amplitude using both Gaussian and
    # geometric decay. Narrow pulses need only a few lags even at high finesse.
    log_tol = math.log(1e-15 * (1 - abs(ratio)))
    radius = width * math.sqrt(-log_tol / (4 * math.log(2)))
    first = max(1, math.ceil((-radius - delta) / period))
    last = min(
        math.floor((radius - delta) / period), math.ceil(log_tol / math.log(abs(ratio)))
    )
    value = 0j
    for start in range(first, last + 1, 4096):
        lag = np.arange(start, min(start + 4096, last + 1))
        value += np.sum(
            ratio**lag
            * np.exp(-4 * math.log(2) * ((delta + lag * period) / width) ** 2)
        )
    return value


def _temporal_pair(left, right):
    """Sum all Gaussian packet pairs of two decaying periodic pulse trains."""
    _, g1, l1, train1 = left
    _, g2, l2, train2 = right
    q1, p1 = train1 or (0j, 0.0)
    q2, p2 = train2 or (0j, 0.0)
    if q1 and q2 and not math.isclose(p1, p2, rel_tol=1e-13, abs_tol=1e-12):
        # Different cavities may feed the same output mode. Expand the more
        # rapidly decaying train; sum the other one by Gaussian lags.
        if abs(q1) > abs(q2):
            return _temporal_pair(right, left).conjugate()
        count = math.ceil(math.log(1e-15 * (1 - abs(q1))) / math.log(abs(q1)))
        return sum(
            q1.conjugate() ** n * _temporal_pair((None, g1 + n * p1, l1, None), right)
            for n in range(count)
        )
    delta = g2 - g1
    width = math.hypot(l1, l2) / math.sqrt(2) / 1000
    overlap = math.exp(-4 * math.log(2) * (delta / width) ** 2)
    period = p1 or p2
    # For equal periods, summing along each diagonal m-n=k is geometric.
    overlap += _lag_sum(delta, period, q2, width)
    overlap += _lag_sum(-delta, period, q1.conjugate(), width)
    normalization = math.sqrt(l1 / 1000 / width) * math.sqrt(l2 / 1000 / width)
    return normalization * overlap / (1 - q1.conjugate() * q2)


def _packet_power(packets):
    cw = [
        v / (1 - train[0]) if train else v for v, _, lc, train in packets if lc is None
    ]
    field = np.sum(cw, axis=0)
    power = float(np.vdot(field, field).real)
    # A normalized finite pulse and an infinite-duration CW mode have zero overlap.
    finite = [p for p in packets if p[2] is not None]
    for i, left in enumerate(finite):
        for j in range(i + 1):
            right = finite[j]
            weight = _temporal_pair(left, right)
            term = np.vdot(left[0], right[0]) * weight
            power += float(term.real) * (1 if i == j else 2)
    return power


class ContinuousRayEngine:
    @staticmethod
    def simulate(
        bench: ContinuousBench, max_bounces: int = 128, min_intensity: float = 1e-9
    ):
        """Trace explicit ray segments up to the depth and branch-power limits.

        A repeated scalar feedback path contributes its full converged series.
        Each terminal train records its representative path and round-trip delay.
        """
        if (
            not isinstance(max_bounces, int)
            or max_bounces < 1
            or not 0 <= min_intensity < 1
        ):
            raise ValueError("Invalid tracing limits")
        source = next(o for o in bench.optics if o.type == "PPKTP")
        optics = [
            (o, np.array([o.x_mm, o.y_mm]), _direction(o.normal_deg))
            for o in bench.optics
            if o.type != "PPKTP"
        ]
        pol = state_vector(source.params.get("polarization", "H"))
        wavelength = bench.wavelength_nm * 1e-6
        segments, dangling, arrivals = [], [], []
        detectors = {o.id: 0.0 for o, _, _ in optics if o.type == "APD"}
        modes = defaultdict(list)
        truncated = 0.0
        folded = 0
        stack = [
            Ray(
                np.array([source.x_mm, source.y_mm]),
                _direction(source.params.get("emit_deg", 0)),
                np.eye(2, dtype=complex),
                0.0,
                0.0,
                bench.coherence_length_um,
                (source.id,),
                {},
            )
        ]

        def next_hit(pos, d):
            bounds = [
                ((limit if v > 0 else 0) - x) / v
                for x, v, limit in zip(pos, d, (bench.width_mm, bench.height_mm))
                if abs(v) > 1e-14
            ]
            distance = max(0.0, min(bounds))
            optic = normal = None
            for obj, center, n in optics:
                dot = np.dot(d, n)
                if abs(dot) < 1e-14:
                    continue
                step = np.dot(center - pos, n) / dot
                if (
                    EPS < step <= distance + EPS
                    and np.linalg.norm(pos + step * d - center)
                    <= obj.aperture_mm / 2 + EPS
                ):
                    distance, optic, normal = step, obj, n
            return distance, optic, normal

        def leads_to_feedback(child):
            # Follow single-port output optics as well: a waveplate between
            # a cavity coupler and its APD does not create another feedback arm.
            pos, direction = child.pos, child.direction
            for _ in range(max_bounces):
                distance, obj, normal = next_hit(pos, direction)
                if obj is None or obj.type == "APD":
                    return False
                if obj.type in ("BS", "PBS", "BD") or "reflectivity" in obj.params:
                    return True
                pos = pos + direction * distance
                probe = replace(child, pos=pos, direction=direction)
                direction = _scatter(obj, probe, normal)[0][0]
            return True

        while stack:
            ray = stack.pop()
            d = ray.direction
            field = ray.transfer @ pol
            power = float(np.vdot(field, field).real)
            if power == 0:
                continue
            if len(ray.history) - 1 > max_bounces:
                truncated += power
                continue
            if len(segments) >= 50_000:
                raise ValueError("Ray budget exhausted, increase the intensity cutoff")
            step, optic, normal = next_hit(ray.pos, d)
            end = ray.pos + step * d
            mode = _mode(end, d)
            # Account for terminal leakage even below the branch threshold.
            # A returning mode can have a large steady-state gain despite
            # the small power of its first individual packet.
            if (
                optic
                and optic.type != "APD"
                and power < min_intensity
                and ray.train is None
                and (optic.id, mode, ray.lc) not in ray.seen
            ):
                truncated += power
                continue
            segments.append(
                dict(
                    start_mm=ray.pos.tolist(),
                    end_mm=end.tolist(),
                    from_id=ray.history[-1],
                    to_id=optic.id if optic else None,
                    intensity=power,
                    h_fraction=float(abs(field[0]) ** 2 / power),
                )
            )
            p = optic.params if optic else {}
            lens_opl = 0.0
            if optic and optic.type == "LENS":
                height = np.dot(end - [optic.x_mm, optic.y_mm], _perp(normal))
                lens_opl = -(height**2) / (2 * p.get("focal_length_mm", 100.0))
            extra = p.get("carrier_delay_mm", 0.0) + lens_opl
            phase = p.get("phase_deg", 0.0)
            if optic and np.dot(normal, d) > 0:
                phase += p.get("forward_phase_deg", 0.0)
            factor = cmath.exp(
                1j
                * (
                    math.tau * math.remainder(step + extra, wavelength) / wavelength
                    + math.radians(phase)
                )
            )
            ray = replace(
                ray,
                pos=end,
                transfer=ray.transfer * factor,
                group=ray.group + step + lens_opl + p.get("group_delay_mm", 0.0),
                carrier=ray.carrier + step + extra,
                history=(*ray.history, optic.id if optic else "escape"),
            )
            if not optic or optic.type == "APD":
                key = (optic.id if optic else None, mode)
                field = ray.transfer @ pol
                modes[key].append((field, ray.group, ray.lc, ray.train))
                record = dict(
                    optic_id=key[0],
                    point_mm=end.tolist(),
                    angle_deg=_angle(d),
                    group_opl_mm=ray.group,
                    carrier_opl_mm=ray.carrier,
                    path_history=ray.history,
                    intensity=power,
                    round_trip_mm=ray.train[1] if ray.train else None,
                )
                (arrivals if optic else dangling).append(record)
                continue
            if optic.type == "IF":
                length = (
                    2
                    * math.log(2)
                    / math.pi
                    * bench.wavelength_nm**2
                    / p.get("bandwidth_nm", 3.0)
                    * 1e-3
                )
                ray.lc = length if ray.lc is None else max(length, ray.lc)
            # Sum a verified scalar feedback loop exactly. Other exits of the
            # loop must terminate directly, so the series counts each walk once.
            key = (optic.id, mode, ray.lc)
            if ray.stop == key:
                continue
            seen = ray.seen
            if key in seen and ray.stop is None and ray.group > seen[key][1]:
                previous, group = seen[key]
                idx = np.unravel_index(np.abs(previous).argmax(), (2, 2))
                ratio = ray.transfer[idx] / previous[idx]
                if 0 < abs(ratio) < 1 - 1e-14 and np.allclose(
                    ray.transfer, previous * ratio, atol=1e-13, rtol=1e-12
                ):
                    ray = replace(ray, stop=key, train=(ratio, ray.group - group))
                    folded += 1
            ports = _scatter(optic, ray, normal)
            children = [
                replace(ray, pos=end + shift * _perp(d), direction=out, transfer=matrix)
                for out, matrix, shift in ports
                if np.any(matrix @ pol)
            ]
            if len(children) > 1 and all(
                leads_to_feedback(child) for child in children
            ):
                stack.extend(replace(child, seen={}) for child in children)
                continue
            seen = {**seen, key: (ray.transfer, ray.group)}
            stack.extend(replace(child, seen=seen) for child in children)

        escaped = 0.0
        for (detector, _), packets in modes.items():
            flux = _packet_power(packets)
            if detector is None:
                escaped += flux
            else:
                detectors[detector] += flux
        total = sum(detectors.values()) + escaped
        if not math.isfinite(total) or total > 1 + 1e-8:
            raise ValueError(
                f"Energy audit failed: {total:.12g}; check tracing limits and overlapping modes"
            )
        periods = {
            a["round_trip_mm"] for a in arrivals if a["round_trip_mm"] is not None
        }
        return dict(
            fsr_hz=299792458000 / periods.pop() if len(periods) == 1 else None,
            detectors=detectors,
            escaped_power=escaped,
            total_power=total,
            truncated_ray_power=truncated,
            folded_loops=folded,
            segments=segments,
            arrivals=arrivals,
            dangling_rays=dangling,
        )


def _optic(name, kind, point, normal=0.0, aperture=25.4, **params):
    return ContinuousOptic(
        id=name,
        type=kind,
        x_mm=point[0],
        y_mm=point[1],
        normal_deg=normal,
        aperture_mm=aperture,
        params=params,
    )


def _lock_phase(length, detune):
    # Two i*sqrt(R) reflections give pi. Tune the coating's common phase
    # at 810 nm so detune=0 is the nearest longitudinal resonance.
    return math.remainder(
        detune - 180 - 360 * math.remainder(length, 0.000810) / 0.000810, 360
    )


def fabry_perot_cavity(reflectivity=0.64, cavity_length_mm=50.0, phase_detune_deg=0.0):
    if cavity_length_mm <= EPS:
        raise ValueError("Cavity length must be positive")
    right = 75 + cavity_length_mm
    return ContinuousBench(
        width_mm=right + 55,
        height_mm=90,
        optics=[
            _optic("source", "PPKTP", (50, 45)),
            _optic("R", "APD", (25, 45)),
            _optic("M1", "BS", (75, 45), reflectivity=reflectivity),
            _optic(
                "M2",
                "BS",
                (right, 45),
                reflectivity=reflectivity,
                phase_deg=_lock_phase(2 * cavity_length_mm, phase_detune_deg),
            ),
            _optic("T", "APD", (right + 30, 45)),
        ],
    )


def triangular_sagnac_60deg(hwp_angle_deg=22.5, phase_shift_deg=0.0):
    """Two reciprocal HWPs give opposite Jones rotations in reverse order.

    forward_phase_deg represents a separately imposed nonreciprocal phase bias.
    """
    a = np.array([80.0, 85.0])
    b = a + [120, 0]
    c = a + 120 * _direction(60)
    return ContinuousBench(
        width_mm=235,
        height_mm=220,
        optics=[
            _optic("source", "PPKTP", a - [27, 0]),
            _optic("BS", "BS", a, -60),
            _optic("M1", "MIRROR", b, -30),
            _optic("M2", "MIRROR", c, 90),
            _optic("reference", "HWP", (a + b) / 2),
            _optic(
                "HWP",
                "HWP",
                (a + c) / 2,
                60,
                angle_deg=hwp_angle_deg,
                forward_phase_deg=phase_shift_deg,
            ),
            _optic("T", "APD", a - [55, 0]),
            _optic("R", "APD", a - 55 * _direction(60), 60),
        ],
    )


def bowtie_ring_cavity(reflectivity=0.70, perimeter_mm=240.0, phase_detune_deg=0.0):
    if perimeter_mm <= EPS:
        raise ValueError("Perimeter must be positive")
    shape = np.array([[0.0, 0.0], [2.0, 1.0], [0.0, 1.0], [2.0, 0.0]])
    scale = perimeter_mm / (4 + 2 * math.sqrt(5))
    points = (shape + [1.5, 1.0]) * scale
    edges = np.roll(points, -1, axis=0) - points
    directions = edges / np.linalg.norm(edges, axis=1)[:, None]
    a, b = points[:2]
    d = directions[0]
    optics = [
        _optic("source", "PPKTP", a - 0.6 * scale * d, emit_deg=_angle(d)),
        _optic("T", "APD", b + 0.7 * scale * d, _angle(d), scale * 0.4),
        _optic(
            "R", "APD", a + scale * directions[-1], _angle(directions[-1]), scale * 0.4
        ),
    ]
    for i, point in enumerate(points):
        coupling = dict(reflectivity=reflectivity) if i < 2 else {}
        phase = _lock_phase(perimeter_mm, phase_detune_deg) if i == 2 else 0.0
        optics.append(
            _optic(
                f"M{i + 1}",
                "BS" if i < 2 else "MIRROR",
                point,
                _angle(directions[i - 1] - directions[i]),
                scale * 0.5,
                phase_deg=phase,
                **coupling,
            )
        )
    return ContinuousBench(width_mm=scale * 4.8, height_mm=scale * 3, optics=optics)


PRESETS = {
    "fabry_perot": fabry_perot_cavity,
    "triangular_sagnac": triangular_sagnac_60deg,
    "bowtie_ring": bowtie_ring_cavity,
}


def render_continuous_ray_svg(bench, sim_result, theme="print"):
    if theme not in ("print", "dark"):
        raise ValueError("Unknown blueprint theme")
    w, h = (str(v).removesuffix(".0") for v in (bench.width_mm, bench.height_mm))
    bg, fg, grid = (
        ("white", "#182333", "#c6cdd4")
        if theme == "print"
        else ("#101722", "#edf2fc", "#435264")
    )
    svg = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        width=f"{w}mm",
        height=f"{h}mm",
        viewBox=f"0 0 {w} {h}",
    )
    pattern = ET.SubElement(
        ET.SubElement(svg, "defs"),
        "pattern",
        id="m6",
        width="25",
        height="25",
        patternUnits="userSpaceOnUse",
        x="-12.5",
        y="-12.5",
    )
    ET.SubElement(pattern, "rect", width="25", height="25", fill=bg)
    ET.SubElement(pattern, "circle", cx="12.5", cy="12.5", r="3", fill=grid)
    ET.SubElement(svg, "rect", width="100%", height="100%", fill="url(#m6)")

    def line(a, b, color, weight):
        ET.SubElement(
            svg,
            "line",
            x1=str(a[0]),
            y1=str(a[1]),
            x2=str(b[0]),
            y2=str(b[1]),
            stroke=color,
            **{"stroke-width": str(weight)},
        )

    for s in sim_result["segments"]:
        line(
            s["start_mm"],
            s["end_mm"],
            f"hsl({int(290 - 100 * s['h_fraction'])},75%,45%)",
            0.65,
        )
    for o in bench.optics:
        center = np.array([o.x_mm, o.y_mm])
        half = _perp(_direction(o.normal_deg)) * o.aperture_mm / 2
        line(center - half, center + half, fg, 1.4)
        label = ET.SubElement(
            svg,
            "text",
            x=str(o.x_mm + 2),
            y=str(o.y_mm - 4),
            fill=fg,
            **{"font-size": "3", "font-family": "sans-serif"},
        )
        label.text = o.id
        if o.type == "APD":
            label.text += f" {sim_result['detectors'][o.id]:.5f}"
    return ET.tostring(svg, encoding="unicode")


class RayRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    preset: Preset | None = None
    bench: ContinuousBench | None = None
    params: dict[str, float] = Field(default_factory=dict)
    theme: Literal["print", "dark"] = "print"

    @model_validator(mode="after")
    def select_input(self):
        if (self.preset is None) == (self.bench is None) or (
            self.bench and self.params
        ):
            raise ValueError("Supply a preset with parameters or a custom bench")
        return self


def run_continuous_ray(request: RayRequest):
    bench = request.bench
    scan = []
    if request.preset:
        factory = PRESETS[request.preset]
        try:
            bench = factory(**request.params)
        except TypeError as exc:
            raise ValueError(str(exc)) from exc
        phase_key = (
            "phase_shift_deg"
            if request.preset == "triangular_sagnac"
            else "phase_detune_deg"
        )
        # Include one-degree samples near the narrow cavity peaks.
        phases = sorted(set(range(0, 361, 5)) | set(range(12)) | set(range(349, 361)))
        for phase in phases:
            sample = factory(**{**request.params, phase_key: phase})
            scan.append(
                {
                    "phase_deg": phase,
                    "detectors": ContinuousRayEngine.simulate(sample)["detectors"],
                }
            )
    else:
        # Sweep the common scattering phase of the first optical element in
        # the supplied order. A bare source/detector pair has no phase knob.
        sample = bench.model_copy(deep=True)
        element = next(
            (o for o in sample.optics if o.type not in ("PPKTP", "APD")), None
        )
        if element is not None:
            original = element.params.get("phase_deg", 0.0)
            for phase in range(0, 361, 10):
                element.params["phase_deg"] = original + phase
                scan.append(
                    {
                        "phase_deg": phase,
                        "detectors": ContinuousRayEngine.simulate(sample)["detectors"],
                    }
                )
    result = ContinuousRayEngine.simulate(bench)
    return {
        **result,
        "phase_scan": scan,
        "svg": render_continuous_ray_svg(bench, result, request.theme),
    }
