"""Compile port constraints to an engine grid and a separate millimetre mount plan."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

import math
from collections import defaultdict
from graphlib import TopologicalSorter
from typing import Any
from xml.etree import ElementTree as ET

from pydantic import Field

from liangguang.core.protocol import validate_protocol
from liangguang.core.optical_graph import (
    STOCK,
    LayoutConflict,
    OpticalGraph,
    StrictModel,
    bench_to_optical_graph,
    open_inputs,
    output_rays,
    trace_connections,
    validate_optical_graph,
    resolved_physical_ids,
)
from liangguang.core.types import BenchState, ComponentSpec, ComponentType as T, Direction
from liangguang.physics._mount_layout import (
    ENVELOPE_TYPES, PLACEHOLDER, footprint, grid_mounts, rail_mounts, station_envelopes,
)
from liangguang.physics.engine import QuantumOpticsEngine, reflect_dir
from liangguang.physics.manufacturability import _CLEAR_APERTURE_RADIUS_MM, _MOUNT_FOOTPRINT_MM
from liangguang.physics.readiness import numerical_checks, update_readiness
from liangguang.physics.optical_path import (
    WAVELENGTH_UM,
    _N_AIR_810,
    material_paths_mm,
    mirror_delay_mm,
    parallel_walkoff_layout,
    set_delay_stage,
)


class PlacedPhysicalOptic(StrictModel):
    physical_id: str
    type: T
    label: str
    logical_node_ids: list[str]
    hole_xy: tuple[int, int]
    hole_mm: tuple[float, float]
    beam_axes_mm: list[tuple[float, float, float]]
    mount_footprint_mm: tuple[float, float]
    clear_aperture_mm: float
    vertical_clear_aperture_mm: float
    required_vertical_mm: float
    vertical_clearance_mm: float
    post_height_mm: float
    beam_envelopes: list[dict[str, Any]]
    hardware_class: str
    interface_status: str
    transverse_axis: int = 1
    walkoff_offset_mm: float | None = None
    hardware_role: str = "fixed"
    aperture_center_mm: tuple[float, float] = (0.0, 0.0)
    aperture_center_y_mm: float = 0.0
    transverse_clearance_mm: float | None = None
    narrow_strip_spec: dict[str, Any] | None = None
    mount_note: str = ""
    setting_summary: str
    fast_axis_ref: str
    station_index: int


class PhysicalLayoutResult(StrictModel):
    feasible: bool
    family: str
    breadboard_stock: str
    breadboard_mm: tuple[float, float]
    required_mm: tuple[float, float] | None = None
    available_boards_mm: list[tuple[float, float]] = Field(default_factory=list)
    bench: BenchState | None = None
    physical_optics: list[PlacedPhysicalOptic] = Field(default_factory=list)
    conflicts: list[LayoutConflict] = Field(default_factory=list)
    opl_summary: dict[str, Any] = Field(default_factory=dict)
    stage_checkpoints: list[dict[str, Any]] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)


def _conflict(result, code, nodes, message, suggestion):
    result.feasible = False
    result.conflicts.append(
        LayoutConflict(code=code, node_ids=list(nodes), message=message, suggestion=suggestion)
    )


class _SpatialConflict(ValueError):
    def __init__(self, dst, port, edges):
        edges = sorted(edges)
        self.nodes = list(dict.fromkeys([*(src for src, _ in edges), dst]))
        super().__init__(f"Conflicting sources {edges} on {dst}.{port}.")


def _coordinates(graph, beam_radius_mm):
    """Solve cardinal-ray difference constraints. Each axis uses integer lower bounds."""
    if graph.family == "reciprocal_loop":
        return {n.node_id: (n.stage_hint, n.rail) for n in graph.nodes}
    nodes = {n.node_id: n for n in graph.nodes}
    outgoing, order = defaultdict(list), TopologicalSorter()
    for nid in nodes:
        order.add(nid)
    for e in graph.edges:
        outgoing[e.src_node].append(e)
        order.add(e.dst_node, e.src_node)
    anchors = object()
    constraints = [[], []]
    incoming = {}
    first_source = {}
    for nid in order.static_order():
        n = nodes[nid]
        for axis, val in enumerate((n.stage_hint, n.rail)):
            if val is not None:
                constraints[axis].extend([(anchors, nid, val), (nid, anchors, -val)])
        d = incoming.get(nid, Direction.E)
        reverse = n.type in (T.BS, T.PBS, T.OAM_SORTER, T.WDM) and d in (Direction.N, Direction.S)
        rays = {p: (ray, step) for p, ray, step in output_rays(n, d, reverse)}
        for e in outgoing[nid]:
            ray, step = rays[e.src_port]
            dst = e.dst_node
            if dst in incoming and incoming[dst] != ray and nodes[dst].type not in (T.BS, T.PBS, T.OAM_SORTER, T.WDM):
                raise _SpatialConflict(dst, e.dst_port, [first_source[dst], (e.src_node, e.src_port)])
            incoming.setdefault(dst, ray)
            first_source.setdefault(dst, (e.src_node, e.src_port))
            for axis, (along, offset) in enumerate(zip(ray.delta(), step)):
                if along >= 0:
                    constraints[axis].append((nid, dst, offset))
                if along <= 0:
                    constraints[axis].append((dst, nid, -offset))
    axes = []
    for bounds in constraints:
        vals = dict.fromkeys([anchors, *nodes], 0)
        for _ in range(len(vals)):
            changed = False
            for a, b, delta in bounds:
                if vals[b] < vals[a] + delta:
                    vals[b] = vals[a] + delta
                    changed = True
            if not changed:
                break
        else:
            raise ValueError("Inconsistent directions, rail indices or station hints.")
        shift = min(vals[anchors], min((vals[n] for n in nodes), default=0))
        axes.append({n: vals[n] - shift for n in nodes})
    pos = {n: (axes[0][n], axes[1][n]) for n in nodes}
    # Independently movable subassemblies need distinct rows even when their
    # minimum difference-constraint solutions have the same origin.
    adjacent = {nid: set() for nid in nodes}
    for e in graph.edges:
        adjacent[e.dst_node].add(e.src_node)
        adjacent[e.src_node].add(e.dst_node)
    occupied = set()
    seen = set()
    for nid in sorted(nodes, key=lambda k: nodes[k].rail is None):
        if nid in seen:
            continue
        group, pending = set(), [nid]
        while pending:
            member = pending.pop()
            if member in group:
                continue
            group.add(member)
            pending.extend(adjacent[member] - group)
        seen.update(group)
        cells = {(*pos[k], nodes[k].z) for k in group}
        if cells & occupied and all(nodes[k].rail is None for k in group):
            shift = max(y for _, y, _ in occupied) + 1 - min(y for _, y, _ in cells)
            for k in group:
                x, y = pos[k]
                pos[k] = (x, y + shift)
        occupied.update((*pos[k], nodes[k].z) for k in group)
    if len({(*p, nodes[k].z) for k, p in pos.items()}) != len(pos):
        raise ValueError("Two devices require the same cell. Add rail or station hints.")
    if any(max(xy) > 63 for xy in pos.values()):
        raise ValueError("Grid coordinates exceed the engine extent.")

    incidences, directions = defaultdict(set), {}
    routed = trace_connections(
        graph.nodes, pos, open_inputs(graph), incidences=incidences, ray_directions=directions
    )

    def signature(e):
        port = e.dst_port
        direction = directions.get((e.src_node, e.src_port, e.dst_node, e.arm))
        if nodes[e.dst_node].type in (T.BS, T.PBS, T.OAM_SORTER, T.WDM) and port == "in" and direction is not None:
            port = "in_a" if direction.delta()[0] else "in_b"
        return (e.src_node, e.src_port, e.dst_node, port, e.arm,
                nodes[e.src_node].z if e.src_z is None else e.src_z, nodes[e.dst_node].z if e.dst_z is None else e.dst_z)

    actual = {signature(e) for e in routed}
    expected = {signature(e) for e in graph.edges}
    for nid, rays in incidences.items():
        if len(rays) < 2 or nodes[nid].type not in (T.BS, T.PBS, T.OAM_SORTER, T.WDM):
            continue
        d = next(iter(rays))
        if rays != {d, reflect_dir(d, nodes[nid].params.get("orientation", "/"))}:
            sources = sorted((e.src_node, e.src_port, e.dst_port) for e in graph.edges if e.dst_node == nid)
            raise ValueError(f"Conflicting splitter incidences {sources} on {nid}.")
    ids = resolved_physical_ids(graph, pos, incidences, beam_radius_mm)
    inputs, entry_directions = defaultdict(set), defaultdict(set)
    for src, port, dst, entry, arm, src_z, dst_z in expected:
        inputs[dst, entry,dst_z].add((src, port))
        entry_directions[dst, entry,dst_z].add(directions.get((src, port, dst, arm)))
    for (dst, entry,dst_z), exits in inputs.items():
        if len(exits) < 2:
            continue
        origins = {src for src, _ in exits}
        if (
            len(exits) != 2
            or (
                len(origins) == 1
                and not all(
                    (nodes[n].params.get("span_z") or nodes[n].params.get("span_z_levels"))
                    and nodes[n].params.get("walkoff_axis") == "V"
                    for n in origins
                )
            )
            or {port for _, port in exits} != {"o", "e"}
            or len({ids[n] for n in origins}) != 1
            or len(entry_directions[dst, entry, dst_z]) != 1
            or any(nodes[n].type != T.BD for n in origins)
        ):
            raise _SpatialConflict(dst, entry, exits)
    if actual != expected:
        raise ValueError(f"Port routing mismatch: {sorted(actual ^ expected)}. Adjust rail/station hints.")
    return pos


def _balance_mzi(graph, bench, result, travel):
    """Accumulate separate phase/group paths from the splitter to its recombiner."""
    edges = defaultdict(list)
    entrances = defaultdict(set)
    for e in graph.edges:
        edges[e.src_node].append(e)
        entrances[e.dst_node].add(e.dst_port)
    for split in bench.components:
        if split.type != T.BS or len(edges[split.id]) != 2:
            continue

        def arm_path(edge):
            path, visited = [], set()
            while edge.dst_node not in visited:
                c = bench.get_component(edge.dst_node)
                visited.add(c.id)
                path.append(c)
                if (c.type == T.BS and len(entrances[c.id]) > 1) or len(edges[c.id]) != 1:
                    break
                edge = edges[c.id][0]
            return path

        arms = {e.src_port: arm_path(e) for e in edges[split.id]}
        if set(arms) != {"r", "t"}:
            continue
        ref, evo = arms["r"], arms["t"]
        if ref[-1].id != evo[-1].id or ref[-1].type != T.BS:
            continue

        # Locate the translation stage independently of splitter incidence.
        # Without an explicit stage the undriven arm supplies the reference.
        def reference_rank(path):
            mirrors = [c for c in path if c.type == T.MIRROR]
            return (
                bool(mirrors),
                not any("control_grid" in c.params for c in path),
                any("stage_offset_mm" in c.params for c in mirrors),
            )

        if reference_rank(evo) > reference_rank(ref):
            ref, evo = evo, ref
        mirrors = [c for c in ref if c.type == T.MIRROR]
        mirror = next((c for c in mirrors if "stage_offset_mm" in c.params), next(iter(mirrors), None))
        if mirror is None:
            continue
        anchors = grid_mounts(bench, mirror.id)

        def delays(path):
            geom = (
                sum(math.dist(anchors[a.id], anchors[b.id]) for a, b in zip([split, *path], path))
                * 25
                * _N_AIR_810
            )
            phase = group = geom
            for c in path[:-1]:
                p, g = material_paths_mm(c)
                extra = mirror_delay_mm(c) if c.type == T.MIRROR and c != mirror else 0.0
                phase += p + extra
                group += g + extra
            return phase, group, geom

        pr, gr, ref_geom = delays(ref)
        pe, ge, evo_geom = delays(evo)
        phase, group = pe - pr, ge - gr
        needed = group / math.sqrt(2)
        if abs(needed) > travel:
            _conflict(
                result,
                "STAGE_TRAVEL_EXCEEDED",
                [mirror.id],
                f"Required {needed:.6f} mm exceeds ±{travel:g} mm.",
                "Match arm substrate thickness or choose a longer translation stage.",
            )
        node = next(n for n in graph.nodes if n.node_id == mirror.id)
        if not graph.protocol.get("retain_stage_setting") and "stage_offset_mm" not in node.tunable_params:
            set_delay_stage(mirror, phase, group)
        offset = float(mirror.params.get("stage_offset_mm", 0))
        if abs(offset) > travel and abs(needed) <= travel:
            _conflict(
                result,
                "STAGE_TRAVEL_EXCEEDED",
                [mirror.id],
                f"Setpoint {offset:g} mm exceeds travel.",
                "Reduce the setpoint.",
            )
        delay = mirror_delay_mm(mirror)
        exits, pending = set(), [ref[-1].id]
        while pending:
            cid = pending.pop()
            if cid not in exits:
                exits.add(cid)
                pending.extend(e.dst_node for e in edges[cid])
        reflected = []
        for arm in (ref, evo):
            for before, cube, after in zip([split, *arm], arm, arm[1:]):
                if cube.type in (T.PBS, T.BS, T.OAM_SORTER, T.WDM) and before.x != after.x and before.y != after.y:
                    reflected.append(cube.id)
        result.opl_summary.update(
            output_ids=sorted(c.id for c in bench.components if c.id in exits and c.type == T.APD),
            reflected_ids=reflected,
            recombiner_id=ref[-1].id,
            reference_id=mirror.id,
            evolution_ids=[c.id for c in evo[:-1]],
            reference_ids=[c.id for c in ref[:-1]],
            stage_offset_mm=offset,
            required_stage_mm=needed,
            reference_geometric_mm=ref_geom / _N_AIR_810,
            evolution_geometric_mm=evo_geom / _N_AIR_810,
            reference_group_path_mm=gr + delay,
            evolution_group_path_mm=ge,
            group_opl_difference_um=(group - delay) * 1000,
            stage_travel_convention="Signed shift from installation datum with 25 mm total stroke",
            stage_travel_mm=travel,
            delta_opl_um=abs(group - delay) * 1000,
            carrier_opl_difference_um=(phase - delay) * 1000,
            carrier_fringe_residual_um=math.remainder((phase - delay) * 1000, WAVELENGTH_UM),
        )
        if graph.protocol.get("match_absolute_carrier_opl") and abs(phase - delay) * 1000 >= 1.0:
            _conflict(
                result,
                "DISPERSION_COMPENSATION_REQUIRED",
                [mirror.id],
                "The group-delay match leaves more than 1 µm absolute carrier OPL difference.",
                "Match the substrate dispersion in the two arms.",
            )

        def logical_geom(arm):
            return sum(math.hypot(a.x - b.x, a.y - b.y) for a, b in zip([split, *arm], arm)) * 25 * _N_AIR_810

        if abs(evo_geom - ref_geom - logical_geom(evo) + logical_geom(ref)) > 1e-9:
            _conflict(
                result,
                "ASYMMETRIC_GRID_STRETCH",
                [split.id, ref[-1].id],
                "Mount clearance changes the arm length difference relative to the executable grid.",
                "Provide matched mirror folds or more space between adjacent mounts.",
            )
        return anchors
    _conflict(
        result,
        "MZI_TOPOLOGY",
        [],
        "Could not trace two arms from a splitter to a common recombiner.",
        "Specify both splitter outputs, the reference mirror and recombiner inputs.",
    )


def _place(graph, bench, result, beam_radius, anchors=None):
    pos = {c.id: (c.x, c.y) for c in bench.components}
    incidences, directions = defaultdict(set), {}
    effective = [
        n.model_copy(update={"params": dict(c.params)}) for n, c in zip(graph.nodes, bench.components)
    ]
    routes = trace_connections(effective, pos, open_inputs(graph), incidences=incidences, ray_directions=directions)
    envelopes = station_envelopes(bench, routes, beam_radius)
    pitch = bench.graph_metadata.get("walkoff_mm", 4.0)
    groups = defaultdict(list)
    for c in bench.components:
        groups[c.params.get("physical_id", c.id)].append(c)
    ref = result.opl_summary.get("reference_id")
    _, _, roles, _ = validate_protocol(graph)
    axes, sizes = {}, {}
    for pid, cs in groups.items():
        rays = {d for c in cs for d in incidences[c.id]}
        direction = next(iter(rays)) if len(rays) == 1 else Direction.E
        axis = int(bool(direction.delta()[0]))
        axes[pid] = axis
        sizes[pid] = footprint(cs[0], ref)[:: 1 if axis else -1]
        if len(cs) > 1 and (len(rays) > 1 or len({pos[c.id][1 - axis] for c in cs}) > 1):
            _conflict(
                result,
                "PHYSICAL_STATION_CONFLICT",
                [c.id for c in cs],
                "Incompatible stations or incidence directions.",
                "Use separate mounts.",
            )
    if directions and any(c.type == T.BD for c in bench.components):
        holes, beams = rail_mounts(groups, directions, axes, sizes)
    else:
        # A detached, unrouted collection describes already assigned M6 holes.
        rotated = {c.id:sizes[pid] for pid,cs in groups.items() for c in cs}
        anchor = pos if not graph.edges else anchors or grid_mounts(bench, ref, rotated)
        beams = {cid: tuple(25 * v for v in xy) for cid, xy in anchor.items()}
        holes = {
            pid: tuple(
                round((min(beams[c.id][k] for c in cs) + max(beams[c.id][k] for c in cs)) / 50)
                for k in (0, 1)
            )
            for pid, cs in groups.items()
        }
    for pid, cs in groups.items():
        c = cs[0]
        t = axes[pid]
        ys = [beams[q.id][t] for q in cs]
        if c.type == T.BD and c.params.get("walkoff_axis") != "V":
            ys.extend(y + 4 * c.params.get("displacement_dir", 1) for y in list(ys))
        aperture = float(
            c.params.get(
                "clear_aperture_mm", 16.0 if c.type == T.BD else 2 * _CLEAR_APERTURE_RADIUS_MM[c.type]
            )
        )
        # Preserve one point per logical ID first for the plan view. Further
        # points represent additional heights of the same physical optic.
        rails = [dict(node_id=q.id, **r) for q in cs for r in envelopes[q.id][:1]]
        rails.extend(dict(node_id=q.id, **r) for q in cs for r in envelopes[q.id][1:])
        points = [(*beams[r["node_id"]], r["height_mm"]) for r in rails]
        z_values = [p[2] for p in points]
        if c.type == T.BD and c.params.get("walkoff_axis") == "V":
            z_values += [z + pitch * c.params.get("displacement_dir", 1) for z in z_values]
        radius = max(r["radius_mm"] for r in rails)
        vertical = float(c.params.get("vertical_clear_aperture_mm", aperture))
        required = max(z_values) - min(z_values) + 2 * radius
        if required > vertical:
            _conflict(
                result,
                "VERTICAL_APERTURE_EXCEEDED",
                [q.id for q in cs],
                f"{pid} vertical clearance requires {required:g} mm, available {vertical:g} mm.",
                "Increase clear aperture or specify the strip vertical_clear_aperture_mm.",
            )
        span = max(ys) - min(ys) + 2 * radius
        if (
            span <= aperture
            and required <= vertical
            and "vertical_clear_aperture_mm" not in c.params
            and max(ys) > min(ys)
            and max(z_values) > min(z_values)
        ):
            # A circular window also has to clear the corners. The vertical
            # and horizontal checks alone suffice only for a rectangular strip.
            yc = (max(ys) + min(ys)) / 2
            zc = (max(z_values) + min(z_values)) / 2
            dy, dz = 0, 0
            if c.type == T.BD:
                if c.params.get("walkoff_axis") == "V":
                    dz = pitch * c.params.get("displacement_dir", 1)
                else:
                    dy = 4 * c.params.get("displacement_dir", 1)
            span = 2 * (
                radius
                + max(
                    math.hypot(p[t] + step * dy - yc, p[2] + step * dz - zc)
                    for p in points
                    for step in (0, 1)
                )
            )
        if span > aperture:
            _conflict(
                result,
                "APERTURE_EXCEEDED",
                [q.id for q in cs],
                f"{span:g} mm required inside {aperture:g} mm aperture.",
                "Split the group or select a wider aperture.",
            )
        hole = holes[pid]
        for previous in result.physical_optics:
            if all(
                50 * abs(hole[k] - previous.hole_xy[k]) < sizes[pid][k] + previous.mount_footprint_mm[k]
                for k in (0, 1)
            ):
                _conflict(
                    result,
                    "MOUNT_OVERLAP",
                    [pid, previous.physical_id],
                    "Mount footprints intersect.",
                    "Separate anchors.",
                )
        result.physical_optics.append(
            PlacedPhysicalOptic(
                physical_id=pid,
                type=c.type,
                label=c.label or c.id,
                logical_node_ids=[q.id for q in cs],
                hole_xy=hole,
                hole_mm=tuple(25 * v for v in hole),
                beam_axes_mm=points,
                beam_envelopes=rails,
                vertical_clear_aperture_mm=vertical,
                required_vertical_mm=required,
                vertical_clearance_mm=vertical - required,
                post_height_mm=(max(z_values) + min(z_values)) / 2,
                hardware_class="fiber_rf_envelope" if c.type in ENVELOPE_TYPES else "free_space_m6",
                interface_status="placeholder_envelope_review_required"
                if c.type in ENVELOPE_TYPES
                else "catalog_ready",
                transverse_axis=t,
                walkoff_offset_mm=4 * c.params.get("displacement_dir", 1)
                if c.type == T.BD and c.params.get("walkoff_axis") != "V"
                else None,
                mount_note=PLACEHOLDER
                if c.type in ENVELOPE_TYPES
                else (_MOUNT_FOOTPRINT_MM[c.type][2] if c.type in _SYMBOLS else ""),
                hardware_role=roles.get(pid, "fixed"),
                mount_footprint_mm=sizes[pid],
                clear_aperture_mm=aperture,
                aperture_center_mm=tuple(
                    (min(ys) + max(ys)) / 2 if k == t else beams[c.id][k] for k in (0, 1)
                ),
                aperture_center_y_mm=(min(ys) + max(ys)) / 2 if t == 1 else beams[c.id][1],
                setting_summary=", ".join(
                    f"{k}={v}" for k, v in c.params.items() if k not in ("_optical_node", "physical_id")
                ),
                fast_axis_ref="面向光束入射方向顺时针测量快轴角",
                station_index=hole[1 - t],
            )
        )
    for i in sorted({o.station_index for o in result.physical_optics}):
        opts = [o for o in result.physical_optics if o.station_index == i]
        result.stage_checkpoints.append(
            dict(
                station_index=i,
                physical_ids=[o.physical_id for o in opts],
                spot_y_mm=sorted({p[1] for o in opts for p in o.beam_axes_mm}),
                beam_height_mm=bench.beam_height_mm,
                z_levels_mm=sorted({p[2] for o in opts for p in o.beam_axes_mm}),
            )
        )


def _routed_points(layout):
    points = {
        (rail["node_id"], rail["layer"]): (*point, rail["radius_mm"], rail["gaussian_radius_mm"])
        for optic in layout.physical_optics
        for rail, point in zip(optic.beam_envelopes, optic.beam_axes_mm, strict=True)
    }
    for edge in layout.metrics.get("routes", []):
        a = points[edge["src_node"], edge["source_layer"]]
        b = points[edge["dst_node"], edge["destination_layer"]]
        yield edge, a, b


def _clear_parallel_rails(layout, bench):
    """Fit a transverse optic window between bypass beams at each BD-array station.

    Staggering clears the post bases. Edge mounts below the beam plane and the
    specified transverse window also keep a neighboring beam off the optic.
    """
    routes = list(_routed_points(layout))
    for optic in layout.physical_optics:
        radius = max(r["radius_mm"] for r in optic.beam_envelopes)
        across = optic.transverse_axis
        along = 1 - across
        x = optic.beam_axes_mm[0][along]
        ids = set(optic.logical_node_ids)
        bypass = set()
        for e, a, b in routes:
            if ids.intersection((e["src_node"], e["dst_node"])):
                continue
            if abs(b[2] - optic.post_height_mm) > optic.required_vertical_mm / 2 + b[3]:
                continue
            if min(a[along], b[along]) < x < max(a[along], b[along]):
                # Extraordinary exit has already walked off when it reaches a later station.
                bypass.add((b[across], max(a[3], b[3])))
        if not bypass:
            continue
        center = optic.aperture_center_mm[across]
        ys = [p[across] for p in optic.beam_axes_mm]
        if optic.type == T.BD and bench.get_component(optic.logical_node_ids[0]).params.get("walkoff_axis") != "V":
            direction = bench.get_component(optic.logical_node_ids[0]).params.get("displacement_dir", 1)
            ys += [y + direction * 4 for y in list(ys)]
        low, high = min(ys) - radius, max(ys) + radius
        left = max((y + r for y, r in bypass if y < low), default=-math.inf)
        right = min((y - r for y, r in bypass if y > high), default=math.inf)
        if any(low <= y <= high for y, _ in bypass) or left > low or right < high:
            _conflict(
                layout,
                "RAIL_OCCLUSION",
                ids,
                "An unaddressed beam crosses the required optical window.",
                "Separate the rails before this operation.",
            )
            continue
        diameter = optic.clear_aperture_mm
        if diameter > right - left:
            comp = bench.get_component(optic.logical_node_ids[0])
            if "clear_aperture_mm" in comp.params:
                _conflict(
                    layout,
                    "RAIL_OCCLUSION",
                    ids,
                    "Specified optic spans an adjacent bypass beam.",
                    "Use a narrower optic or separate the bypass beam.",
                )
                continue
            # Nominal design calls for a rail-selective strip, with a 0.25 mm edge allowance.
            diameter = min(diameter, high - low + 0.5, right - left)
            optic.clear_aperture_mm = diameter
            optic.mount_note = "窄条元件；支架从光轴下方承托"
        minimum = max(high - diameter / 2, left + diameter / 2)
        maximum = min(low + diameter / 2, right - diameter / 2)
        center = max(minimum, min(center, maximum))
        optic.aperture_center_mm = tuple(
            center if k == across else v for k, v in enumerate(optic.aperture_center_mm)
        )
        optic.aperture_center_y_mm = optic.aperture_center_mm[1]
        nearest = min(abs(y - center) - diameter / 2 - r for y, r in bypass)
        optic.transverse_clearance_mm = round(nearest, 6)
        offset = center - optic.hole_mm[across]
        comp = bench.get_component(optic.logical_node_ids[0])
        available = float(comp.params.get("transverse_travel_mm", 25.0))
        if optic.mount_note:
            optic.narrow_strip_spec = dict(
                clear_width_mm=diameter,
                clear_height_mm=optic.vertical_clear_aperture_mm,
                edge_support="below_beam",
                required_offset_mm=offset,
                travel_mm=available,
                adjustment_margin_mm=available - abs(offset),
            )
        if abs(offset) > available or minimum > maximum or nearest < -1e-9:
            _conflict(
                layout,
                "RAIL_OCCLUSION",
                ids,
                "Insufficient transverse adjustment or clearance.",
                "Use a rail-selective edge mount with sufficient travel.",
            )
        if not optic.mount_note:
            optic.mount_note = "横向偏置边缘夹持；支架避开旁路光束"


def _fit_board(graph, result, board_size_mm):
    optics = result.physical_optics
    if not optics:
        # Empty editable benches can be compiled. The export gate requires placed optics.
        return

    def extent(o, k, sign):
        edge = sign * o.hole_mm[k] + o.mount_footprint_mm[k] / 2
        if k == o.transverse_axis:
            edge = max(edge, sign * o.aperture_center_mm[k] + o.clear_aperture_mm / 2)
        return edge

    # Translate the pattern by whole holes, preserving beam axes and clearances.
    shift = [math.ceil((max(extent(o, k, -1) for o in optics) - 12.5) / 25) for k in (0, 1)]
    for o in optics:
        o.hole_xy = tuple(v + d for v, d in zip(o.hole_xy, shift))
        o.hole_mm = tuple(v * 25 for v in o.hole_xy)
        o.beam_axes_mm = [(x + 25 * shift[0], y + 25 * shift[1], z) for x, y, z in o.beam_axes_mm]
        o.aperture_center_mm = tuple(v + 25 * d for v, d in zip(o.aperture_center_mm, shift))
        o.aperture_center_y_mm = o.aperture_center_mm[1]
        o.station_index += shift[1 - o.transverse_axis]
    for checkpoint in result.stage_checkpoints:
        members = [o for o in optics if o.physical_id in checkpoint["physical_ids"]]
        checkpoint.update(
            station_index=members[0].station_index,
            spot_y_mm=sorted({p[1] for o in members for p in o.beam_axes_mm}),
        )
    required = tuple(max(extent(o, k, 1) + 12.5 for o in optics) for k in (0, 1))
    result.required_mm = required
    if board_size_mm is not None:
        if len(board_size_mm) != 2 or not all(math.isfinite(v) and v > 0 for v in board_size_mm):
            raise ValueError("Board dimensions must be two positive finite lengths in millimetres.")
        candidates = [("custom", tuple(board_size_mm))]
    else:
        auto = graph.protocol.get("auto_board", "breadboard_stock" not in graph.model_fields_set)
        candidates = [
            (s, tuple(int(v) * 25 for v in s.split("x")))
            for s in (STOCK if auto else (graph.breadboard_stock,))
        ]
    result.available_boards_mm = [size for _, size in candidates]
    for stock, size in candidates:
        if all(r <= v for r, v in zip(required, size)):
            result.breadboard_stock, result.breadboard_mm = stock, size
            return
    stock, size = candidates[-1]
    result.breadboard_stock, result.breadboard_mm = stock, size
    outside = [o.physical_id for o in optics if any(extent(o, k, 1) + 12.5 > size[k] for k in (0, 1))]
    _conflict(
        result,
        "BOARD_SIZE_EXCEEDED",
        outside,
        f"Required {required} mm. Available {result.available_boards_mm} mm.",
        "Use a larger board.",
    )


def compile_physical_layout(
    graph: OpticalGraph, stage_travel_mm=25.0, beam_radius_mm=0.75, *, board_size_mm=None
) -> PhysicalLayoutResult:
    graph = OpticalGraph.model_validate(graph)
    width, height = map(int, graph.breadboard_stock.split("x"))
    audit = validate_optical_graph(graph)
    result = PhysicalLayoutResult(
        feasible=audit.valid,
        family=graph.family,
        breadboard_stock=graph.breadboard_stock,
        breadboard_mm=(25 * width, 25 * height),
        conflicts=audit.conflicts,
        metrics=dict(
            logical_node_count=audit.logical_node_count, physical_optic_count=audit.physical_optic_count
        ),
    )
    if not audit.valid:
        return result
    try:
        if not (0 <= stage_travel_mm <= 25 and 0 < beam_radius_mm < math.inf):
            raise ValueError("Invalid travel or beam radius.")
        pos = _coordinates(graph, beam_radius_mm)
        comps = []
        node_annotations = {}
        resolved = resolved_physical_ids(graph, pos, beam_radius_mm=beam_radius_mm)
        for n in graph.nodes:
            x, y = pos[n.node_id]
            params = dict(n.params)
            if set(params) & {"physical_id", "_optical_node"}:
                raise ValueError("Use the typed graph fields for node and sharing metadata.")
            if n.physical_id or resolved[n.node_id] != n.node_id:
                params["physical_id"] = resolved[n.node_id]
            annotations = n.model_dump(
                include={"role", "slot_id", "tunable_params"}, exclude_none=True, exclude_defaults=True
            )
            if annotations or n.type in (T.PPKTP, T.APD):
                node_annotations[n.node_id] = {"role": n.role, **annotations}
            comps.append(ComponentSpec(id=n.node_id, type=n.type, label=n.label, x=x, y=y, z=n.z, params=params))
        environment = graph.protocol.get("bench_environment", {})
        if not isinstance(environment, dict) or set(environment) - {
            "width",
            "height",
            "grid_pitch_mm",
            "beam_height_mm",
            "ambient_temp_c",
            "integration_time_s",
            "coincidence_window_ns",
        }:
            raise ValueError("Invalid bench environment metadata.")
        dimensions = dict(width=width, height=height)
        dimensions.update(environment)
        for axis, attr in (("width", "x"), ("height", "y")):
            dimensions[axis] = max(dimensions[axis], 1 + max((getattr(c, attr) for c in comps), default=0))
            if not 0 < dimensions[axis] <= 64:
                raise ValueError("Invalid executable grid dimensions.")
        if dimensions.get("grid_pitch_mm", 25) != 25 or dimensions.get("beam_height_mm", 100) != 100:
            raise ValueError("The physical stock uses a 25 mm pitch and 100 mm beam axis.")
        if (
            any(not math.isfinite(float(value)) for value in dimensions.values())
            or dimensions.get("integration_time_s", 1) <= 0
        ):
            raise ValueError("Invalid time or environment settings.")
        bench = BenchState(
            **dimensions,
            components=comps,
            graph_metadata=dict(
                node_annotations=node_annotations,
                **{k:graph.protocol[k] for k in ("chromatic_waveplates","freq_bin_spacing_nm","oam_reflection_parity","walkoff_mm","time_bin_width_ps") if k in graph.protocol},
                open_inputs=open_inputs(graph),
                graph_id=graph.graph_id,
                family=graph.family,
                breadboard_stock=graph.breadboard_stock,
                protocol=graph.protocol,
                detector_arms=graph.protocol.get("detector_arms", {}),
            ),
        )
        if any(c.type == T.BD and c.params.get("walkoff_mm", 4.0) != 4.0 for c in comps):
            raise ValueError("This BD-array stock requires 4.0 mm walkoff crystals.")
        inverted = set()
        if graph.family == "bd_array" and not graph.protocol.get("retain_walkoff"):
            inverted = {c.x for c in comps if c.type == T.BD and c.params.get("displacement_dir") == -1}
            for x in inverted:
                if any(c.type != T.BD or c.params.get("displacement_dir") != -1 for c in comps if c.x == x):
                    raise ValueError("A reversed BD column must contain a uniform walkoff layer.")
            parallel_walkoff_layout(bench)
        for c in comps:
            if c.type == T.MIRROR and abs(float(c.params.get("stage_offset_mm", 0))) > stage_travel_mm:
                _conflict(
                    result,
                    "STAGE_TRAVEL_EXCEEDED",
                    [c.id],
                    "Mirror setpoint exceeds available travel.",
                    "Adjust the stage setpoint.",
                )
        anchors = _balance_mzi(graph, bench, result, stage_travel_mm) if graph.family == "mzi" else None
        _place(graph, bench, result, beam_radius_mm, anchors)
        result.metrics["physical_optic_count"] = len(result.physical_optics)
        # Walkoff normalization can swap ordinary and extraordinary channel labels.
        placed_nodes = [n.model_copy(update={"params": dict(c.params)}) for n, c in zip(graph.nodes, comps)]
        routed = trace_connections(
            placed_nodes,
            {c.id: (c.x, c.y) for c in comps},
            open_inputs(graph),
            TopologicalSorter() if graph.family == "reciprocal_loop" else None,
        )
        result.metrics["routes"] = [
            dict(
                e.model_dump(),
                source_layer=bench.get_component(e.src_node).z if e.src_z is None else e.src_z,
                destination_layer=bench.get_component(e.dst_node).z if e.dst_z is None else e.dst_z,
            )
            for e in routed
        ]
        if any(c.type == T.BD for c in comps):
            _clear_parallel_rails(result, bench)
        if graph.family == "bd_array":
            flipped_ids = {c.id for c in comps if c.x in inverted and c.type == T.BD}

            def beam_link(e, flip):
                port = e.src_port
                if flip and e.src_node in flipped_ids and port in ("e", "o"):
                    port = {"o": "e", "e": "o"}[port]
                return (e.src_node, port, e.dst_node, e.arm)

            if {beam_link(e, True) for e in graph.edges} != {beam_link(e, False) for e in routed}:
                _conflict(
                    result,
                    "UNBALANCED_WALKOFF",
                    list(flipped_ids),
                    "Walkoff normalization changes port connectivity.",
                    "Use common crystal layers across all participating rails.",
                )
            crystals = [c for c in comps if c.type == T.BD]
            result.opl_summary.update(
                walkoff_mm=4.0,
                normalized_stations=sorted(inverted),
                same_direction=len({c.params.get("displacement_dir", 1) for c in crystals}) <= 1,
                crystal_stations=sorted({c.x for c in crystals}),
            )
        if board_size_mm is None:
            board_size_mm = graph.protocol.get("board_size_mm")
        _fit_board(graph, result, board_size_mm)
        if result.feasible and board_size_mm is not None:
            bench.graph_metadata["protocol"] = {**graph.protocol, "board_size_mm": result.breadboard_mm}
        if result.feasible:
            result.bench = bench
    except _SpatialConflict as exc:
        _conflict(
            result,
            "PORT_FAN_IN",
            exc.nodes,
            str(exc),
            "Use a common BD exit axis or separate splitter inputs.",
        )
    except (ValueError, KeyError, TypeError, OverflowError) as exc:
        _conflict(
            result,
            "ROUTING_CONFLICT",
            [],
            str(exc),
            "Check geometry, optical parameters and stock selection.",
        )
    return result


def _element(parent, tag, **attrs):
    return ET.SubElement(parent, tag, {k.replace("_", "-"): str(v) for k, v in attrs.items()})


def _label(parent, x, y, value, size=4, **attrs):
    _element(parent, "text", x=x, y=y, font_size=size, **attrs).text = str(value)


def _line(parent, a, b, color, width=0.6, **attrs):
    return _element(
        parent, "line", x1=a[0], y1=a[1], x2=b[0], y2=b[1], stroke=color, stroke_width=width, **attrs
    )


def _svg(width, height, title, mm=False, dark=False):
    unit = "mm" if mm else ""
    svg = ET.Element(
        "svg",
        dict(
            xmlns="http://www.w3.org/2000/svg",
            width=f"{width}{unit}",
            height=f"{height}{unit}",
            viewBox=f"0 0 {width} {height}",
            fill="#e2e8f0" if dark else "#182739",
        ),
    )
    _element(svg, "title").text = title
    _element(svg, "rect", width=width, height=height, fill="#182739" if dark else "white")
    return svg


def _schematic_edges(graph, owners, roles):
    """Keep drawable channels through aligned fixed plates and polarizing exits.

    Mechanical checks still trace every entrance. A fixed zero-degree plate
    cannot populate a V walkoff channel from a purely H input, for example.
    Adjustable plates retain both output polarizations across the schedule.
    """
    if graph.family == "reciprocal_loop":
        return graph.edges
    order = TopologicalSorter()
    outgoing, incoming = defaultdict(list), defaultdict(set)
    for edge in graph.edges:
        outgoing[edge.src_node].append(edge)
        order.add(edge.dst_node, edge.src_node)
    nodes = {n.node_id: n for n in graph.nodes}
    entrances = set(open_inputs(graph))
    visible = []
    for key in order.static_order():
        n = nodes[key]
        pol = incoming[key]
        if n.type in (T.PPKTP, T.SQUEEZER) or key in entrances:
            pol = {"H", "V"}
        if not pol:
            continue
        if n.type in (T.QWP, T.HWP):
            angle = n.params.get("angle_deg", 0) + n.params.get("zero_offset_deg", 0)
            if (
                roles.get(owners[key].physical_id) == "adjustable"
                or angle % 45
                or n.params.get("retardance_err_deg")
                or n.params.get("tilt_deg")
            ):
                pol = {"H", "V"}
            elif angle % 90:
                pol = {"V" if p == "H" else "H" for p in pol} if n.type == T.HWP else {"H", "V"}
        for edge in outgoing[key]:
            output = pol
            if n.type == T.BD:
                e_pol = n.params.get("displaced_pol", "V")
                projected = e_pol if edge.src_port == "e" else ("H" if e_pol == "V" else "V")
                output = pol & {projected}
            if output:
                visible.append(edge)
                incoming[edge.dst_node].update(output)
    return visible


def _paper_schematic(graph, layout, sim):
    """Draw each physical optic once, retaining one auditable anchor per incidence."""
    protocol, _, roles, _ = validate_protocol(graph)
    comps = {c.id: c for c in layout.bench.components}
    cols = sorted({c.x for c in comps.values()})
    rails = sorted({c.y for c in comps.values()})
    xy = {c.id: (48 + cols.index(c.x) * 64, 105 + rails.index(c.y) * 60) for c in comps.values()}
    width, bottom = max(700, 145 + 64 * len(cols)), 140 + 60 * len(rails)
    checkpoints = [] if protocol.modules else layout.stage_checkpoints
    svg = _svg(width, bottom + 74 + 18 * len(checkpoints), "实验排布 · 非机械比例")
    _label(svg, 26, 29, "实验排布 · 非机械比例 · 物号对应 1:1 安装图", 17)
    palette = [
        ("#eff7f1", "#5d8768"),
        ("#fdf5e9", "#ac8954"),
        ("#edf4fa", "#6889a4"),
        ("#f8f0f7", "#9a7996"),
        ("#f3f3fc", "#8283a5"),
    ]
    for i, m in enumerate(sorted(protocol.modules, key=lambda m: m.order)):
        pts = [xy[n] for n in m.members]
        left, top = min(x for x, y in pts) - 27, min(y for x, y in pts) - 54
        right, base = max(x for x, y in pts) + 31, max(y for x, y in pts) + 36
        fill, stroke = palette[i % len(palette)]
        _element(
            svg,
            "rect",
            x=left,
            y=top,
            width=right - left,
            height=base - top,
            fill=fill,
            stroke=stroke,
            stroke_dasharray="5 4",
            data_module_id=m.id,
        )
        _label(svg, left + 7, top + 17, m.label, 16, fill="#314d52")
    owners = {n: o for o in layout.physical_optics for n in o.logical_node_ids}
    edges = _schematic_edges(graph, owners, roles)
    for edge in edges:
        src, dst = xy[edge.src_node], xy[edge.dst_node]
        is_bd = owners[edge.src_node].type == T.BD
        color = {"o": "#2176a2", "e": "#b94c49"}.get(edge.src_port, "#667b86")
        if is_bd:
            t = owners[edge.src_node].transverse_axis
            k = 1 - t
            # The extraordinary beam leaves the exit face parallel to the ordinary one.
            end = list(src)
            end[k] += math.copysign(21, dst[k] - src[k])
            end[t] = dst[t]
            _line(svg, src, end, color, 2)
            src = end
        _line(svg, src, dst, color, 2)
        if is_bd:
            # Label the first split of each physical crystal; parallel lanes share these exits.
            if edge.src_node == owners[edge.src_node].logical_node_ids[0]:
                _label(svg, src[0] + 4, src[1] - 4, edge.src_port, 9, fill=color)
    counts = {a.detector_id: a.counts for a in sim.apds} if sim else {}
    for o in layout.physical_optics:
        ns = o.logical_node_ids
        pts = [xy[n] for n in ns]
        x, y = pts[0]
        group = _element(svg, "g", data_group=o.physical_id)
        for nid in ns:
            _element(group, "g", data_logical_id=nid, data_physical_id=o.physical_id)
        if comps[ns[0]].z:
            _label(group,x+12,y-18,f"z={comps[ns[0]].z:+d}",10)
        if o.type in _SYMBOLS:
            _element(group,"path",d=_SYMBOLS[o.type],transform=f"translate({x} {y}) scale(1.5)",
                     fill="none",stroke="#27667b",stroke_width=1.5)
            _label(group,x,y+24,o.physical_id,12,text_anchor="middle")
        elif o.type == T.BD:
            exits = [xy[e.dst_node][o.transverse_axis] for e in edges if e.src_node in ns]
            across = [pt[o.transverse_axis] for pt in pts] + exits
            lo, hi = min(across) - 10, max(across) + 10
            horizontal = o.transverse_axis == 1
            _element(
                group,
                "rect",
                x=x - 7 if horizontal else lo,
                y=lo if horizontal else y - 7,
                width=29 if horizontal else hi - lo,
                height=hi - lo if horizontal else 29,
                fill="#7895aa",
                fill_opacity=".23",
                stroke="#718d9b",
            )
            _label(
                group,
                x + 9 if horizontal else lo,
                hi + 13 if horizontal else y + 32,
                o.physical_id,
                12,
                text_anchor="middle",
            )
        elif o.type in (T.HWP, T.QWP):
            adjustable = o.hardware_role == "adjustable"
            left, right = min(px for px, py in pts), max(px for px, py in pts)
            top, base = min(py for px, py in pts), max(py for px, py in pts)
            _element(
                group,
                "rect",
                x=left - 4,
                y=top - 15,
                width=right - left + 8,
                height=base - top + 30,
                fill="#a36021" if adjustable else "#fff7e9",
                stroke="#8b581f",
            )
            angle = comps[ns[0]].params.get("angle_deg", 0)
            _label(group, x, y - 19, o.physical_id, 13, text_anchor="middle")
            _label(group, x + 8, y + 13, f"{angle:.1f}°", 10)
        elif o.type == T.MIRROR:
            sign = -1 if comps[ns[0]].params.get("orientation", "/") == "/" else 1
            _line(group, (x - 7, y - 7 * sign), (x + 7, y + 7 * sign), "#354a54", 4)
            _label(group, x, y + 25, o.physical_id, 11, text_anchor="middle")
        else:
            _element(
                group,
                "rect",
                x=x - 11,
                y=y - 8,
                width=22,
                height=16,
                rx=2,
                fill="#284455" if o.type == T.APD else "#e4ebef",
                stroke="#536979",
            )
            _label(group, x, y + 24, o.physical_id, 12, text_anchor="middle")
            if ns[0] in counts:
                _label(group, x, y + 36, f"{counts[ns[0]]} counts", 10, text_anchor="middle")
    for node, label in protocol.readouts.port_labels.items():
        x, y = xy[node]
        _label(svg, x - 6, y + 22, label, 12, fill="#3d6056", text_anchor="end")
    pairs = protocol.readouts.coincidence_pairs
    if pairs and any(c.params.get("spdc_mode") == "entangled" for c in comps.values()):
        detectors = sorted({n for pair in pairs for n in pair})
        bus = width - 90
        for n in detectors:
            x, y = xy[n]
            _line(svg, (x + 12, y), (bus, y), "#89949b", 0.9, stroke_dasharray="3 3")
        ys = [xy[n][1] for n in detectors]
        _line(svg, (bus, min(ys)), (bus, max(ys)), "#89949b", 0.9)
        _label(svg, bus + 7, (min(ys) + max(ys)) / 2, "&", 24)
        for arm in ("signal", "idler"):
            ys_arm = [xy[n][1] for n in detectors if protocol.readouts.detector_arms.get(n) == arm]
            if ys_arm:
                _label(
                    svg,
                    bus - 4,
                    min(ys_arm) - 9,
                    protocol.readouts.arm_labels.get(arm, arm),
                    15,
                    text_anchor="end",
                )
    for i, (name, color) in enumerate(
        [
            ("可调波片", "#a36021"),
            ("固定波片", "#fff7e9"),
            ("宽口径 BD · o / e", "#b2c3cf"),
            ("探测器", "#284455"),
            ("& 符合逻辑", "#e4ebef"),
        ]
    ):
        left = 25 + i * 131
        _element(svg, "rect", x=left, y=bottom, width=8, height=16, fill=color, stroke="#536979")
        _label(svg, left + 14, bottom + 13, name, 12)
    for i, cp in enumerate(checkpoints):
        _label(svg, 25, bottom + 42 + 18 * i, f"S{cp['station_index']} · {', '.join(cp['physical_ids'])}", 12)
    return ET.tostring(svg, encoding="unicode")


_SYMBOLS = {
    T.QPLATE: "M-6 0a6 6 0 1 0 12 0a6 6 0 1 0 -12 0m2 -3l8 6m-8 0l8 -6",
    T.SLM: "M-6 -6h12v12h-12zM-2 -6v12m4 -12v12m-8 -8h12m-12 4h12",
    T.DOVE: "M-7 4l4 -8h6l4 8z",
    T.OAM_SORTER: "M-7 0h5q4 0 8 -6m-8 6h8m-8 0q4 0 8 6",
    T.DELAY_LINE: "M-7 0h3v-5h3v10h3v-10h3v5h3",
    T.EOM: "M-7 0q3 -10 7 0t7 0M-7 -7h14m-14 14h14",
    T.PULSE_SHAPER: "M-7 4h4v-6h4v-4h4v7h3",
    T.WDM: "M-6 -6l12 12m-10 -12l10 10m-14 -7l9 9",
    T.SQUEEZER: "M-6 6q-4 -6 8 -12q6 4 -8 12z",
    T.HOMODYNE: "M-7 -6l6 4l-6 3zm0 8l6 -4l-6 -2zM1 0h6",
}


def render_schematic_svg(graph, layout, sim=None):
    if layout.feasible and layout.bench and layout.physical_optics:
        return _paper_schematic(graph, layout, sim)
    nodes = {n.node_id: n for n in graph.nodes}
    stages = {n: (v.stage_hint or 0) for n, v in nodes.items()}
    rows = {n: (v.rail or 0) for n, v in nodes.items()}
    if layout.bench:
        stages.update({c.id: c.x for c in layout.bench.components})
        rows.update({c.id: c.y for c in layout.bench.components})
    sx, sy = sorted(set(stages.values())), sorted(set(rows.values()))
    xy = {n: (70 + sx.index(stages[n]) * 155, 70 + sy.index(rows[n]) * 76) for n in nodes}
    height = 150 + len(sy) * 76
    svg = _svg(max(450, len(sx) * 155), height + 18 * len(layout.stage_checkpoints), "非比例逻辑光路示意图")
    _label(svg, 15, 24, "非比例逻辑光路示意图 · H 蓝 / V 红 / 混合或未知 灰", 15)
    if not layout.feasible:
        _label(
            svg,
            15,
            43,
            "布局冲突 · " + ", ".join(sorted({c.code for c in layout.conflicts})),
            12,
            fill="#bb331f",
        )
    for e in graph.edges:
        n = nodes[e.src_node]
        pol = None
        if n.type == T.BD:
            pol = n.params.get("displaced_pol", "V")
            if e.src_port == "o":
                pol = "H" if pol == "V" else "V"
        _line(svg, xy[e.src_node], xy[e.dst_node], {"H": "#208ac7", "V": "#d65055"}.get(pol, "#74808f"), 2)
    for optic in layout.physical_optics:
        points = [xy[n] for n in optic.logical_node_ids]
        if len(points) > 1:
            x = min(p[0] for p in points) - 57
            top, bottom = min(p[1] for p in points), max(p[1] for p in points)
            _element(
                svg,
                "path",
                d=f"M{x + 5} {top} h-5 V{bottom} h5",
                stroke="#896bb1",
                fill="none",
                data_group=optic.physical_id,
            )
    readings = {a.detector_id: a.counts for a in sim.apds} if sim else {}
    owners = {n: o.physical_id for o in layout.physical_optics for n in o.logical_node_ids}
    for nid, (x, y) in xy.items():
        n = nodes[nid]
        _element(
            svg,
            "rect",
            data_logical_id=nid,
            data_physical_id=owners.get(nid, ""),
            x=x - 48,
            y=y - 14,
            width=96,
            height=29,
            rx=4,
            fill="#eaf2f6",
            stroke="#758492",
        )
        if n.z:
            _label(svg, x + 40, y - 18, f"z={n.z:+d}", 10, text_anchor="end")
        if n.type in _SYMBOLS:
            _element(svg, "path", d=_SYMBOLS[n.type], transform=f"translate({x-40} {y})",
                     fill="none", stroke="#27667b", stroke_width=1.5)
        setting = str(n.params.get("angle_deg", ""))
        _label(
            svg,
            x,
            y + 4,
            n.type.value + (" " + setting + "°" if setting else ""),
            13,
            text_anchor="middle",
            fill="#182739",
        )
        _label(
            svg,
            x,
            y + 31,
            nid + (f" · {readings[nid]} counts" if nid in readings else ""),
            10,
            text_anchor="middle",
        )
    for i, s in enumerate(layout.stage_checkpoints):
        checkpoint = (
            f"S{s['station_index']} · {', '.join(s['physical_ids'])} · spot Y {s['spot_y_mm']} mm · Z={','.join(format(v, 'g') for v in s['z_levels_mm'])} mm"
        )
        if layout.opl_summary.get("reference_id") in s["physical_ids"]:
            checkpoint += f" · stage {layout.opl_summary['stage_offset_mm']:.5f} mm · scan phase for fringe"
        _label(svg, 16, height + i * 18, checkpoint, 12)
    return ET.tostring(svg, encoding="unicode")


def render_physical_mm_blueprint_svg(layout, sim=None, theme="print"):
    if theme not in ("print", "dark"):
        raise ValueError("Choose print or dark.")
    w, h = layout.breadboard_mm
    opts = layout.physical_optics
    # Size the page for every BOM field, including user-supplied IDs and settings.
    lines = [
        f"{o.physical_id}   {o.type.value}   "
        + (f"M6 {o.hole_xy}   柱高 {o.post_height_mm:g} mm" if o.hardware_class == "free_space_m6" else f"占位中心 {o.hole_mm} mm")
        + f"   净宽×净高 {o.clear_aperture_mm:g}×{o.vertical_clear_aperture_mm:g} mm   竖直余量 {o.vertical_clearance_mm:.2f} mm   "
        + o.mount_note
        + " "
        + o.setting_summary
        + "   ["
        + ", ".join(o.logical_node_ids)
        + "]"
        for o in opts
    ]
    width = max(w + 20, max((4 * len(s) + 20 for s in lines), default=0))
    # The plan ends at h + 17.5. Leave room for the side-view legend
    # above the highest clear window, including unusually tall strips.
    top = max((o.post_height_mm + o.vertical_clear_aperture_mm / 2 for o in opts), default=100)
    base = h + 42 + top
    height = base + 52 + len(lines) * 7
    svg = _svg(width, height, "1:1 M6 光路工程图", True, theme == "dark")
    _label(svg, 6, 10, "真实毫米平面图 · M6 / 25 mm · " + layout.breadboard_stock, 5)
    if not layout.feasible:
        _label(
            svg,
            6,
            15,
            "布局冲突 · " + ", ".join(sorted({c.code for c in layout.conflicts})),
            3.5,
            fill="#bb331f",
        )
    board = _element(svg, "g", transform="translate(18 30)")
    _element(board, "rect", x=-12.5, y=-12.5, width=w, height=h, fill="none", stroke="#868e99")
    tile = _element(
        _element(svg, "defs"),
        "pattern",
        id="m6-grid",
        x=-12.5,
        y=-12.5,
        width=25,
        height=25,
        patternUnits="userSpaceOnUse",
        viewBox="0 0 25 25",
    )
    _element(tile, "circle", cx=12.5, cy=12.5, r=2.5, fill="none", stroke="#8d9aa4", stroke_width=0.4)
    _element(board, "rect", x=-12.5, y=-12.5, width=w, height=h, fill="url(#m6-grid)")
    points = {nid: pt for o in opts for nid, pt in zip(o.logical_node_ids, o.beam_axes_mm)}
    owners = {nid: o for o in opts for nid in o.logical_node_ids}
    for e in layout.metrics.get("routes", []):
        if e["src_node"] in points and e["dst_node"] in points:
            a, b = points[e["src_node"]], points[e["dst_node"]]
            if e["src_port"] == "e" and owners[e["src_node"]].type == T.BD:
                t = owners[e["src_node"]].transverse_axis
                k = 1 - t
                step = math.copysign(min(12, abs(b[k] - a[k]) / 2), b[k] - a[k])
                elbow = tuple(b[i] if i == t else a[i] + step for i in (0, 1))
                _line(board, a, elbow, "#b54c5a")
                a = elbow
            _line(board, a, b, "#18869c")
            angle = math.atan2(b[1] - a[1], b[0] - a[0])
            mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
            for sign in (-1, 1):
                _line(board, (mx,my), (mx-2*math.cos(angle+sign*.5),my-2*math.sin(angle+sign*.5)), "#18869c")
    for i, o in enumerate(opts, 1):
        x, y = o.hole_mm
        dx, dy = o.mount_footprint_mm
        _element(
            board,
            "rect",
            x=x - dx / 2,
            y=y - dy / 2,
            width=dx,
            height=dy,
            stroke="#856e55",
            fill="none",
            stroke_width=0.55,
            data_mount_id=o.physical_id,
        )
        anchor = f"M6 {o.hole_xy[0]},{o.hole_xy[1]}" if o.hardware_class == "free_space_m6" else "接口占位"
        _label(board, x, y - dy / 2 + 3.5, f"{i} · {anchor}", 2.5)
        if o.walkoff_offset_mm is not None:
            t = o.transverse_axis
            k = 1 - t
            origin = list(o.beam_axes_mm[0][:2])
            origin[k] += 4
            displaced = origin.copy()
            displaced[t] += o.walkoff_offset_mm
            _line(board,origin,displaced,"#4a5866",0.3,data_walkoff_mm=o.walkoff_offset_mm)
            for pt in (origin,displaced):
                start,end=pt.copy(),pt.copy()
                start[k]-=1
                end[k]+=1
                _line(board,start,end,"#4a5866",0.3)
            _label(board, x, y+dy/2, f"o/e · {abs(o.walkoff_offset_mm):g} mm", 2.7)
        if o.narrow_strip_spec:
            _label(board,x,y+dy/2,f"净宽 {o.clear_aperture_mm:g} mm",2.7)
        if o.type == T.BD or o.narrow_strip_spec:
            ends = [
                tuple(
                    v + sign * o.clear_aperture_mm / 2 if k == o.transverse_axis else v
                    for k, v in enumerate(o.aperture_center_mm)
                )
                for sign in (-1, 1)
            ]
            _line(board, *ends, "#775f9c", 1.2)
        for node, (a, b, z) in zip(o.logical_node_ids, o.beam_axes_mm):
            _element(
                board,
                "circle",
                cx=a,
                cy=b,
                r=0.8,
                fill="#d25255",
                data_logical_id=node,
                data_owner_id=o.physical_id,
            )
    _line(svg, (12, base), (12 + w - 4, base), "#856e55")
    levels = sorted({pt[2] for o in opts for pt in o.beam_axes_mm})
    _label(svg, 12, h + 26, "侧视 · " + " / ".join(f"Z={z:g} mm" for z in levels))
    _label(svg, 12, h + 32, "青色为光束包络，深色为高斯追迹，紫色为竖直通光窗口。柱高与余量见下表。", 3)
    posts = defaultdict(list)
    for i, o in enumerate(opts, 1):
        x = 18 + o.hole_mm[0]
        y = base - o.post_height_mm
        if o.hardware_class == "free_space_m6":
            posts[x].append((i, o))
            _line(svg, (x, base), (x, y), "#84939d", 0.4, data_post_height_mm=o.post_height_mm)
        half = o.vertical_clear_aperture_mm / 2
        _line(
            svg,
            (x, y - half),
            (x, y + half),
            "#775f9c",
            0.8,
            data_vertical_clearance_mm=o.vertical_clearance_mm,
        )
        for point, rail in zip(o.beam_axes_mm, o.beam_envelopes, strict=True):
            _element(
                svg,
                "circle",
                cx=18 + point[0],
                cy=base - point[2],
                r=rail["radius_mm"],
                fill="#18869c",
                data_station=rail["node_id"],
                data_height_mm=point[2],
            )
            if rail["gaussian_radius_mm"] is not None:
                _element(
                    svg,
                    "circle",
                    cx=18 + point[0],
                    cy=base - point[2],
                    r=rail["gaussian_radius_mm"],
                    fill="#124155",
                    data_gaussian_station=rail["node_id"],
                )
    for x, members in posts.items():
        # Multiple rows can project to the same X in this side elevation.
        if len(members) == 1:
            i, o = members[0]
            caption = f"{i} · 柱高 {o.post_height_mm:g} mm · 余量 {o.vertical_clearance_mm:.2f} mm"
        else:
            caption = f"{len(members)} 件共用侧视投影 · 见料表"
        _label(svg, 0, 0, caption, 2.8, transform=f"translate({x - 2} {base - 4}) rotate(-90)")
    for edge, a, b in _routed_points(layout):
        x1, x2 = 18 + a[0], 18 + b[0]
        y1, y2 = base - a[2], base - b[2]
        exit_x = x1 + math.copysign(min(12, abs(x2 - x1) / 2), x2 - x1)
        for index, color in ((3, "#18869c"), (4, "#124155")):
            if a[index] is None or b[index] is None:
                continue
            path = [(x1, y1, a[index]), (exit_x, y2, a[index]), (x2, y2, b[index])]
            outline = [(x, y - r) for x, y, r in path] + [(x, y + r) for x, y, r in reversed(path)]
            _element(
                svg,
                "polygon",
                points=" ".join(f"{x},{y}" for x, y in outline),
                fill=color,
                fill_opacity=".28",
                stroke=color,
                stroke_width=".15",
                data_envelope="design" if index == 3 else "gaussian",
                data_beam_from=edge["src_node"],
                data_beam_to=edge["dst_node"],
                data_z_in_mm=a[2],
                data_z_out_mm=b[2],
            )
    _line(svg, (12, base + 7), (112, base + 7), "#788895", 1)
    _label(svg, 115, base + 8, "100 mm")
    _label(svg, 12, base + 18, "面向光束入射方向顺时针测量快轴角")
    _label(
        svg,
        12,
        base + 26,
        "假设可横调支座；密排独立光路需窄条光学元件及避让支架。供电、光纤尾缆和温控管线另行布置。",
    )
    _label(svg, 12, base + 37, "BOM · 实物编号 / 类型 / 孔位 / 通光口径 / 设置 / 逻辑节点")
    for i, (o, line) in enumerate(zip(opts, lines), 1):
        _label(svg, 12, base + 38 + 7 * i, f"{i}.  {line}", 3.7, data_physical_id=o.physical_id)
    return ET.tostring(svg, encoding="unicode")


def render_tiled_physical_mm_pages(layout, sim=None, paper="A4"):
    """Landscape A4. Adjacent windows share 12 mm and identical registration crosses."""
    if paper != "A4" or not layout.feasible or not layout.physical_optics:
        raise ValueError("A4 tiling requires a feasible populated layout.")
    source = ET.fromstring(render_physical_mm_blueprint_svg(layout, sim))
    page_w, page_h = 297, 210
    w, h = 273, 170
    dx, dy = w - 12, h - 12
    bw, bh = layout.breadboard_mm
    cols = max(1, math.ceil((bw - 12) / dx))
    rows = max(1, math.ceil((bh - 12) / dy))
    # Select the actual board drawing, including its M6 grid definition.
    defs = next(e for e in source if e.tag.endswith("}defs"))
    board = next(e for e in source if e.get("transform") == "translate(18 30)")
    board.set("transform", "translate(12.5 12.5)")
    pages = []
    for row in range(rows):
        for col in range(cols):
            svg = _svg(page_w, page_h, "1:1 安装图 · A4", True)
            _element(svg, "style").text="@page{size:A4 landscape;margin:0}"
            svg.append(defs)
            x, y = dx * col, dy * row
            frame = _element(
                svg, "svg", x=12, y=19, width=w, height=h, viewBox=f"{x} {y} {w} {h}", overflow="hidden"
            )
            frame.append(board)
            for a in (x + 6, x + w - 6):
                for b in (y + 6, y + h - 6):
                    cross = _element(frame, "g", data_registration=f"{a},{b}")
                    _line(cross, (a - 3, b), (a + 3, b), "#141414", 0.35)
                    _line(cross, (a, b - 3), (a, b + 3), "#141414", 0.35)
            _label(svg, 12, 12, f"A4 · 行 {row + 1}/{rows} · 列 {col + 1}/{cols} · 原点 ({x}, {y}) mm", 4)
            _line(svg, (12, 198), (112, 198), "#171717", 0.5)
            for a in (12, 112):
                _line(svg, (a, 196), (a, 200), "#171717", 0.5)
            _label(svg, 117, 200, "100 mm · 按实际大小 100% 打印 · 重叠 12 mm", 3.5)
            pages.append(ET.tostring(svg, encoding="unicode"))
    return pages


def compiled_payload(graph, stage_travel_mm=25.0, *, board_size_mm=None):
    layout = compile_physical_layout(graph, stage_travel_mm, board_size_mm=board_size_mm)
    sim = QuantumOpticsEngine().simulate(layout.bench, deterministic_counts=True) if layout.bench else None
    return {"physical_layout": layout.model_dump(), "simulation": sim.model_dump() if sim else None}


def _verify_blueprint(rows, schematic, physical, logical_ids):
    owners = {}
    parts = set()
    if not rows:
        raise ValueError("Physical BOM is empty.")
    for row in rows:
        pid = row["physical_id"]
        if not pid or pid in parts or not row["logical_node_ids"]:
            raise ValueError(f"Invalid physical BOM entry {pid!r}.")
        parts.add(pid)
        for node in row["logical_node_ids"]:
            if node in owners:
                raise ValueError(f"Multiple physical owners for {node}.")
            owners[node] = pid
    schematic_rows = [
        (e.get("data-logical-id"), e.get("data-physical-id"))
        for e in ET.fromstring(schematic).iter()
        if "data-logical-id" in e.attrib
    ]
    drawing = ET.fromstring(physical)
    labels = [e.get("data-physical-id") for e in drawing.iter() if "data-physical-id" in e.attrib]
    mounts = [e.get("data-mount-id") for e in drawing.iter() if "data-mount-id" in e.attrib]
    axes = [
        (e.get("data-logical-id"), e.get("data-owner-id"))
        for e in drawing.iter()
        if "data-logical-id" in e.attrib
    ]
    if (
        sorted(mounts) != sorted(parts)
        or sorted(axes) != sorted(owners.items())
        or sorted(labels) != sorted(parts)
        or sorted(schematic_rows) != sorted(owners.items())
        or sorted(owners) != sorted(logical_ids)
    ):
        raise ValueError("Logical nodes, physical owners and SVG labels disagree.")


def compile_blueprint(bench, sim=None, theme="print", *, board_size_mm=None):
    logical_ids = [c.id for c in bench.components]
    try:
        graph = bench_to_optical_graph(bench)
        layout = compile_physical_layout(graph, board_size_mm=board_size_mm)
    except (ValueError, KeyError, TypeError, OverflowError) as exc:
        # Invalid imported positions/ports can fail before a graph exists.
        graph = OpticalGraph(graph_id="invalid-import")
        layout = PhysicalLayoutResult(
            feasible=False,
            family="general",
            breadboard_stock="unknown",
            breadboard_mm=(0, 0),
            metrics={"logical_node_count": len(logical_ids)},
        )
        _conflict(layout, "INVALID_IMPORT", logical_ids, str(exc), "Correct the bench parameters.")
    mechanical = layout.feasible and bool(layout.physical_optics)
    checks = dict(
        numerical_converged=False,
        numerical_truncation_prob=None,
        completeness_residual=None,
        topology_verified=False,
    )
    if layout.physical_optics and any(c.type in (T.PPKTP, T.SQUEEZER) for c in bench.components):
        trace = {}
        try:
            probe = QuantumOpticsEngine(intensity_cutoff=0).simulate(
                bench, deterministic_counts=True, full_precision=True, path_trace=trace
            )
            checks = numerical_checks(probe, trace)
            if not checks["numerical_converged"]:
                _conflict(
                    layout,
                    "NUMERICAL_TRUNCATION",
                    logical_ids,
                    f"Unconverged, truncated probability {checks['numerical_truncation_prob']:.6g}",
                    "Increase freq_cutoff or the propagation budget.",
                )
            elif not checks["topology_verified"]:
                _conflict(
                    layout,
                    "INCOMPLETE_PORTS",
                    logical_ids,
                    "Port completeness failed.",
                    "Check optical graph.",
                )
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            _conflict(layout, "SIMULATION_FAILED", logical_ids, str(exc), "Check optical settings.")
    placeholders = [o.physical_id for o in layout.physical_optics if o.hardware_class == "fiber_rf_envelope"]
    if not layout.physical_optics and layout.feasible:
        _conflict(layout, "EMPTY_LAYOUT", logical_ids, "No physical optics.", "Place optics before export.")
    schematic = render_schematic_svg(graph, layout, sim)
    data = dict(schematic_svg=schematic, logical_node_ids=logical_ids, required_board_mm=layout.required_mm)
    if layout.feasible:
        physical = render_physical_mm_blueprint_svg(layout, sim, theme)
        try:
            _verify_blueprint(
                [o.model_dump() for o in layout.physical_optics], schematic, physical, logical_ids
            )
            data["physical_mm_svg"] = physical
        except ValueError as exc:
            _conflict(layout, "EXPORT_MAPPING", logical_ids, str(exc), "Correct physical assignments.")
            data["schematic_svg"] = render_schematic_svg(graph, layout, sim)
    data.update(
        **checks,
        mechanical_clearance_verified=mechanical,
        interface_and_calibration_ready=bool(layout.physical_optics) and not placeholders,
        interface_status="placeholder_envelope_review_required"
        if placeholders
        else "catalog_ready"
        if layout.physical_optics
        else "unverified",
        placeholder_ids=placeholders,
        lab_bench_verified=False,
        physical_layout_summary=layout.model_dump(exclude={"bench"}),
        export_ok=layout.feasible,
        errors=[c.model_dump() for c in layout.conflicts],
    )
    update_readiness(data)
    return data, layout


def dual_blueprint(bench, sim=None, theme="print", *, board_size_mm=None):
    return compile_blueprint(bench, sim, theme, board_size_mm=board_size_mm)[0]


@contextmanager
def _publish_lock(path):
    import fcntl

    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def write_dual_blueprint(data: dict, root: Path, prefix: str, *, run_sheet=None, pages=None) -> dict:
    summary = data["physical_layout_summary"]
    failure = dict(
        export_ok=False, errors=list(data.get("errors", [])), required_board_mm=summary.get("required_mm")
    )
    if not summary["feasible"] or data.get("export_ok") is False or failure["errors"]:
        if not failure["errors"]:
            failure["errors"] = summary.get("conflicts") or [
                dict(code="INFEASIBLE", message="Layout failed validation.")
            ]
        return failure
    if not prefix or Path(prefix).name != prefix or prefix in (".", ".."):
        raise ValueError("Expected a blueprint name without path components.")
    root = Path(root)
    stage = None
    try:
        rows = summary["physical_optics"]
        logical_ids = data["logical_node_ids"]
        if len(logical_ids) != summary["metrics"]["logical_node_count"]:
            raise ValueError("Incomplete logical node inventory.")
        _verify_blueprint(rows, data["schematic_svg"], data["physical_mm_svg"], logical_ids)
        root.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=f".{prefix}-", dir=root))
        files = {
            key: stage / name
            for key, name in (
                ("schematic_svg", "schematic.svg"),
                ("physical_mm_svg", "physical_mm.svg"),
                ("bom_json", "bom.json"),
            )
        }
        for key, path in files.items():
            value = json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False) if key == "bom_json" else data[key]
            path.write_text(value, encoding="utf-8")
        _verify_blueprint(
            json.loads(files["bom_json"].read_text()),
            files["schematic_svg"].read_text(),
            files["physical_mm_svg"].read_text(),
            logical_ids,
        )
        if run_sheet is not None:
            from liangguang.physics.run_sheet import render_run_sheet

            for fmt in ("json", "md", "html"):
                path = stage / f"run_sheet.{fmt}"
                path.write_text(render_run_sheet(run_sheet, fmt), encoding="utf-8")
                files[f"run_sheet_{fmt}"] = path
            directory = stage / "tiled_pages"
            directory.mkdir()
            for index, page in enumerate(pages, 1):
                (directory / f"A4-{index:03}.svg").write_text(page, encoding="utf-8")
            files["tiled_pages"] = directory
        # Stable filenames all traverse the same atomic generation pointer. Callers
        # receive immutable paths so a later publish cannot split a multi-file read.
        published_paths = {key: str(path.resolve()) for key, path in files.items()}
        current = root / f".{prefix}.current"
        with _publish_lock(root / f".{prefix}.lock"):
            aliases = {
                root / (path.name if run_sheet is not None else f"{prefix}_{path.name}"): Path(current.name) / path.name
                for path in files.values()
            }
            legacy = [p for p in aliases if p.exists() and not p.is_symlink()]
            if legacy and run_sheet is not None:
                raise ValueError("Output directory contains files owned by another export.")
            if legacy and not current.exists():
                old = Path(tempfile.mkdtemp(prefix=f".{prefix}-legacy-", dir=root))
                for alias in legacy:
                    shutil.copyfile(alias, old / aliases[alias].name)
                current.symlink_to(old.name)
            added = []
            try:
                for alias, target in aliases.items():
                    if alias.is_symlink() and alias.readlink() == target:
                        continue
                    new_name = not os.path.lexists(alias)
                    tmp = stage / "alias"
                    tmp.symlink_to(target)
                    os.replace(tmp, alias)
                    if new_name:
                        added.append(alias)
                pointer = stage / "current"
                pointer.symlink_to(stage.name)
                os.replace(pointer, current)
            except OSError:
                for alias in added:
                    alias.unlink(missing_ok=True)
                raise
            stage = None  # The committed generation now belongs to the reader.
        return published_paths
    except (OSError, ValueError, KeyError, TypeError, ET.ParseError) as exc:
        if stage is not None:
            shutil.rmtree(stage)
        failure["errors"].append(dict(code="EXPORT_FAILED", message=str(exc)))
        return failure
