"""Compile port constraints to an engine grid and a separate millimetre mount plan."""

from __future__ import annotations

import json
from pathlib import Path

import math
from collections import defaultdict
from graphlib import TopologicalSorter
from typing import Any
from xml.etree import ElementTree as ET

from pydantic import Field

from liangguang.core.optical_graph import (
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
from liangguang.physics._mount_layout import bd_beam_heights, footprint, grid_mounts
from liangguang.physics.engine import QuantumOpticsEngine
from liangguang.physics.manufacturability import _CLEAR_APERTURE_RADIUS_MM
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
    aperture_center_y_mm: float = 0.0
    transverse_clearance_mm: float | None = None
    mount_note: str = ""
    setting_summary: str
    fast_axis_ref: str
    station_index: int


class PhysicalLayoutResult(StrictModel):
    feasible: bool
    family: str
    breadboard_stock: str
    breadboard_mm: tuple[float, float]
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


def _coordinates(graph):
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
    for nid in order.static_order():
        n = nodes[nid]
        for axis, val in enumerate((n.stage_hint, n.rail)):
            if val is not None:
                constraints[axis].extend([(anchors, nid, val), (nid, anchors, -val)])
        d = incoming.get(nid, Direction.E)
        reverse = n.type in (T.BS, T.PBS) and d in (Direction.N, Direction.S)
        rays = {p: (ray, step) for p, ray, step in output_rays(n, d, reverse)}
        for e in outgoing[nid]:
            ray, step = rays[e.src_port]
            dst = e.dst_node
            if dst in incoming and incoming[dst] != ray and nodes[dst].type not in (T.BS, T.PBS):
                raise ValueError(f"Distinct incidence directions require separate input ports on {dst}.")
            incoming.setdefault(dst, ray)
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
        cells = {pos[k] for k in group}
        if cells & occupied and all(nodes[k].rail is None for k in group):
            shift = max(y for _, y in occupied) + 1 - min(y for _, y in cells)
            for k in group:
                x, y = pos[k]
                pos[k] = (x, y + shift)
        occupied.update(pos[k] for k in group)
    if len(set(pos.values())) != len(pos):
        raise ValueError("Two devices require the same cell. Add rail or station hints.")
    if any(max(xy) > 63 for xy in pos.values()):
        raise ValueError("Grid coordinates exceed the engine extent.")

    def signature(e):
        port = e.dst_port
        if nodes[e.dst_node].type in (T.BS, T.PBS) and port == "in":
            port = "in_a" if incoming.get(e.dst_node, Direction.E).delta()[0] else "in_b"
        return (e.src_node, e.src_port, e.dst_node, port, e.arm)

    actual = {signature(e) for e in trace_connections(graph.nodes, pos, open_inputs(graph))}
    expected = {signature(e) for e in graph.edges}
    if actual != expected:
        raise ValueError(
            f"Port routing mismatch at {sorted(actual ^ expected)[0]}. Adjust rail/station hints."
        )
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
                if cube.type in (T.PBS, T.BS) and before.x != after.x and before.y != after.y:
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
    width, height = map(int, graph.breadboard_stock.split("x"))
    groups = defaultdict(list)
    for c in bench.components:
        groups[c.params.get("physical_id", c.id)].append(c)
    columns = defaultdict(list)
    for pid, cs in groups.items():
        columns[cs[0].x].append((pid, cs))
    bd = graph.family == "bd_array"
    ref = result.opl_summary.get("reference_id")
    heights = bd_beam_heights(graph, bench, height) if bd else {}
    anchor = {} if bd else (anchors or grid_mounts(bench, ref))
    vertical_station = {}
    extra = 0
    if bd and columns:
        first = min(columns)
        extra = max(
            0, max(math.ceil((footprint(cs[0], ref)[0] - 25) / 50) - first for _, cs in columns[first])
        )
    for x, items in sorted(columns.items()):
        last_col = x + extra
        for pid, cs in sorted(items, key=lambda item: (item[1][0].y, item[0])):
            c = cs[0]
            col = x + extra
            ys = [heights[q.id] if bd else anchor[q.id][1] * 25 for q in cs]
            # Include the extraordinary exit inside the crystal's aperture budget.
            aperture_ys = list(ys)
            if bd and c.type == T.BD:
                aperture_ys.extend(y + 4 * c.params.get("displacement_dir", 1) for y in ys)
            aperture = float(
                c.params.get(
                    "clear_aperture_mm", 16.0 if c.type == T.BD else 2 * _CLEAR_APERTURE_RADIUS_MM[c.type]
                )
            )
            span = max(aperture_ys) - min(aperture_ys) + 2 * beam_radius
            if span > aperture or aperture <= 0:
                _conflict(
                    result,
                    "APERTURE_EXCEEDED",
                    [q.id for q in cs],
                    f"{span:g} mm required inside {aperture:g} mm aperture.",
                    "Split the group or select a wider aperture.",
                )
            row = round((min(aperture_ys) + max(aperture_ys)) / 50)
            mount_size = footprint(c, ref)

            def overlaps(column):
                return any(
                    abs(column * 25 - o.hole_mm[0]) < (mount_size[0] + o.mount_footprint_mm[0]) / 2
                    and abs(row * 25 - o.hole_mm[1]) < (mount_size[1] + o.mount_footprint_mm[1]) / 2
                    for o in result.physical_optics
                )

            if bd:
                incoming_col = vertical_station.get(c.id)
                if incoming_col is None:
                    while overlaps(col):
                        col += 1
                else:
                    col = incoming_col
                    if overlaps(col):
                        _conflict(
                            result,
                            "MOUNT_OVERLAP",
                            [c.id],
                            "A reflected rail has overlapping mounts.",
                            "Increase longitudinal spacing on the reflected branch.",
                        )
                for e in graph.edges:
                    if e.src_node in {q.id for q in cs} and bench.get_component(e.dst_node).x == x:
                        vertical_station[e.dst_node] = col
            else:
                col = anchor[c.id][0]
            if not bd and overlaps(col):
                _conflict(
                    result,
                    "MOUNT_OVERLAP",
                    [q.id for q in cs],
                    "Mount footprints intersect.",
                    "Separate the mount anchors.",
                )
            if (
                col * 25 - mount_size[0] / 2 < -12.5
                or row * 25 - mount_size[1] / 2 < -12.5
                or col * 25 + mount_size[0] / 2 > width * 25 - 12.5
                or row * 25 + mount_size[1] / 2 > height * 25 - 12.5
            ):
                _conflict(
                    result,
                    "BOARD_SIZE_EXCEEDED",
                    [q.id for q in cs],
                    "Mount station exceeds stock board.",
                    "Use a larger stock board.",
                )
            if len({q.x for q in cs}) > 1:
                _conflict(
                    result,
                    "PHYSICAL_STATION_CONFLICT",
                    [q.id for q in cs],
                    "Shared optic spans multiple stations.",
                    "Use separate physical IDs.",
                )
            last_col = max(last_col, col)
            result.physical_optics.append(
                PlacedPhysicalOptic(
                    physical_id=pid,
                    type=c.type,
                    label=c.label or c.id,
                    logical_node_ids=[q.id for q in cs],
                    hole_xy=(col, row),
                    hole_mm=(col * 25, row * 25),
                    beam_axes_mm=[(col * 25, y, 100.0) for y in ys],
                    mount_footprint_mm=mount_size,
                    clear_aperture_mm=aperture,
                    aperture_center_y_mm=(min(aperture_ys) + max(aperture_ys)) / 2,
                    setting_summary=", ".join(
                        f"{k}={v}" for k, v in c.params.items() if k not in ("_optical_node", "physical_id")
                    ),
                    fast_axis_ref="面向光束入射方向顺时针测量快轴角",
                    station_index=col,
                )
            )
        extra = last_col - x
    for i in sorted({o.station_index for o in result.physical_optics}):
        opts = [o for o in result.physical_optics if o.station_index == i]
        result.stage_checkpoints.append(
            dict(
                station_index=i,
                physical_ids=[o.physical_id for o in opts],
                spot_y_mm=sorted({p[1] for o in opts for p in o.beam_axes_mm}),
                beam_height_mm=100.0,
            )
        )


def _clear_parallel_rails(layout, bench, routed, radius):
    """Fit a transverse optic window between bypass beams at each BD-array station.

    Staggering clears the post bases. Edge mounts below the beam plane and the
    specified transverse window also keep a neighboring beam off the optic.
    """
    points = {nid: pt for o in layout.physical_optics for nid, pt in zip(o.logical_node_ids, o.beam_axes_mm)}
    for optic in layout.physical_optics:
        x = optic.beam_axes_mm[0][0]
        ids = set(optic.logical_node_ids)
        bypass = set()
        for e in routed:
            if ids.intersection((e.src_node, e.dst_node)):
                continue
            a, b = points[e.src_node], points[e.dst_node]
            if min(a[0], b[0]) < x < max(a[0], b[0]):
                # Extraordinary exit has already walked off when it reaches a later station.
                bypass.add(b[1])
        if not bypass:
            continue
        center = optic.aperture_center_y_mm
        ys = [p[1] for p in optic.beam_axes_mm]
        if optic.type == T.BD:
            direction = bench.get_component(optic.logical_node_ids[0]).params.get("displacement_dir", 1)
            ys += [y + direction * 4 for y in list(ys)]
        low, high = min(ys) - radius, max(ys) + radius
        left = max((y + radius for y in bypass if y < low), default=-math.inf)
        right = min((y - radius for y in bypass if y > high), default=math.inf)
        if any(low <= y <= high for y in bypass) or left > low or right < high:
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
        optic.aperture_center_y_mm = max(minimum, min(center, maximum))
        nearest = min(abs(y - optic.aperture_center_y_mm) - diameter / 2 - radius for y in bypass)
        optic.transverse_clearance_mm = round(nearest, 6)
        if not optic.mount_note:
            optic.mount_note = "横向偏置边缘夹持；支架避开旁路光束"


def compile_physical_layout(
    graph: OpticalGraph, stage_travel_mm=25.0, beam_radius_mm=0.75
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
        pos = _coordinates(graph)
        comps = []
        node_annotations = {}
        resolved = resolved_physical_ids(graph)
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
            comps.append(ComponentSpec(id=n.node_id, type=n.type, label=n.label, x=x, y=y, params=params))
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
        if not (0 < dimensions["width"] <= width and 0 < dimensions["height"] <= height):
            raise ValueError("Executable grid exceeds the selected board.")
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
                open_inputs=open_inputs(graph),
                graph_id=graph.graph_id,
                family=graph.family,
                breadboard_stock=graph.breadboard_stock,
                protocol=graph.protocol,
            ),
        )
        if graph.family == "bd_array" and any(
            c.type == T.BD and c.params.get("walkoff_mm", 4.0) != 4.0 for c in comps
        ):
            raise ValueError("This BD-array stock requires 4.0 mm walkoff crystals.")
        inverted = set()
        if graph.family == "bd_array" and not graph.protocol.get("retain_walkoff"):
            inverted = {c.x for c in comps if c.type == T.BD and c.params.get("displacement_dir") == -1}
            for x in inverted:
                if any(c.type != T.BD or c.params.get("displacement_dir") != -1 for c in comps if c.x == x):
                    raise ValueError("A reversed BD column must contain a uniform walkoff layer.")
            parallel_walkoff_layout(bench)
        if bench.height > height or any(c.x >= bench.width or c.y >= bench.height for c in comps):
            _conflict(
                result,
                "BOARD_SIZE_EXCEEDED",
                [],
                "Logical grid exceeds stock dimensions.",
                "Select a larger board.",
            )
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
        # Walkoff normalization can swap ordinary and extraordinary channel labels.
        placed_nodes = [n.model_copy(update={"params": dict(c.params)}) for n, c in zip(graph.nodes, comps)]
        routed = trace_connections(placed_nodes, {c.id: (c.x, c.y) for c in comps}, open_inputs(graph),
                                   TopologicalSorter() if graph.family=="reciprocal_loop" else None)
        result.metrics["routes"] = [e.model_dump() for e in routed]
        if graph.family == "bd_array":
            _clear_parallel_rails(result, bench, routed, beam_radius_mm)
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
        if result.feasible:
            result.bench = bench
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


def render_schematic_svg(graph, layout, sim=None):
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
    for nid, (x, y) in xy.items():
        n = nodes[nid]
        _element(svg, "rect", x=x - 48, y=y - 14, width=96, height=29, rx=4, fill="#eaf2f6", stroke="#758492")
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
            f"S{s['station_index']} · {', '.join(s['physical_ids'])} · spot Y {s['spot_y_mm']} mm · Z=100 mm"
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
        f"{o.physical_id}   {o.type.value}   M6 {o.hole_xy}   Ø{o.clear_aperture_mm:g} mm   "
        + o.mount_note
        + " "
        + o.setting_summary
        + "   ["
        + ", ".join(o.logical_node_ids)
        + "]"
        for o in opts
    ]
    width = max(w + 20, max((4 * len(s) + 20 for s in lines), default=0))
    height = h + 190 + len(lines) * 7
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
    for x in range(0, int(w), 25):
        for y in range(0, int(h), 25):
            _element(board, "circle", cx=x, cy=y, r=2.5, fill="none", stroke="#8d9aa4", stroke_width=0.4)
    points = {nid: pt for o in opts for nid, pt in zip(o.logical_node_ids, o.beam_axes_mm)}
    types = {nid: o.type for o in opts for nid in o.logical_node_ids}
    for e in layout.metrics.get("routes", []):
        if e["src_node"] in points and e["dst_node"] in points:
            a, b = points[e["src_node"]], points[e["dst_node"]]
            if e["src_port"] == "e" and types[e["src_node"]] == T.BD:
                elbow = (a[0] + min(12, abs(b[0] - a[0]) / 2), b[1])
                _line(board, a, elbow, "#b54c5a")
                a = elbow
            _line(board, a, b, "#18869c")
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
        )
        _label(board, x, y - dy / 2 + 3.5, str(i), 3)
        if layout.family == "bd_array":
            mid = o.aperture_center_y_mm
            _line(
                board, (x, mid - o.clear_aperture_mm / 2), (x, mid + o.clear_aperture_mm / 2), "#775f9c", 1.2
            )
        for a, b, z in o.beam_axes_mm:
            _element(board, "circle", cx=a, cy=b, r=0.8, fill="#d25255")
    base = h + 138
    _line(svg, (12, base), (12 + w - 4, base), "#856e55")
    _line(svg, (12, base - 100), (12 + w - 4, base - 100), "#18869c")
    for x in sorted({o.hole_mm[0] for o in opts}):
        _line(svg, (18 + x, base), (18 + x, base - 100), "#84939d", 0.4)
    _label(svg, 12, base - 102, "侧视 · Z=100 mm")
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


def compiled_payload(graph, stage_travel_mm=25.0):
    layout = compile_physical_layout(graph, stage_travel_mm)
    sim = QuantumOpticsEngine().simulate(layout.bench, deterministic_counts=True) if layout.bench else None
    return {"physical_layout": layout.model_dump(), "simulation": sim.model_dump() if sim else None}


def dual_blueprint(bench, sim=None, theme="print"):
    graph = bench_to_optical_graph(bench)
    layout = compile_physical_layout(graph)
    return {
        "schematic_svg": render_schematic_svg(graph, layout, sim),
        "physical_mm_svg": render_physical_mm_blueprint_svg(layout, sim, theme),
        "physical_layout_summary": layout.model_dump(exclude={"bench"}),
    }


def write_dual_blueprint(data: dict, root: Path, prefix: str) -> dict[str, str]:
    from liangguang.trajectories.store import atomic_write

    paths = {}
    for key, suffix, content in [
        ("schematic_svg", "schematic.svg", data["schematic_svg"]),
        ("physical_mm_svg", "physical_mm.svg", data["physical_mm_svg"]),
        (
            "bom_json",
            "bom.json",
            json.dumps(data["physical_layout_summary"]["physical_optics"], ensure_ascii=False, indent=2),
        ),
    ]:
        path = root / f"{prefix}_{suffix}"
        atomic_write(path, content)
        paths[key] = str(path.resolve())
    return paths
