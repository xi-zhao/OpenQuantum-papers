"""Port-level optical netlist and composable spatial routing primitives."""

from __future__ import annotations

import math
from collections import defaultdict, deque
from graphlib import CycleError, TopologicalSorter
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_serializer

from liangguang.core.spatial import SpatialIndex
from liangguang.core.catalog import COMPONENT_CATALOG
from liangguang.core.types import BenchState, ComponentType as T, Direction
from liangguang.physics.engine import bd_displacement_delta, reflect_dir

STOCK = ("16x9", "24x9", "28x9", "32x12", "36x14")
Stock = Literal["16x9", "24x9", "28x9", "32x12", "36x14"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, validate_assignment=True)


class OpticalNode(StrictModel):
    node_id: str = Field(min_length=1)
    type: T
    label: str = ""
    params: dict[str, Any] = Field(default_factory=dict)
    physical_id: str | None = None
    tunable_params: list[str] = Field(default_factory=list)
    slot_id: str | None = None
    role: Literal["source", "optic", "detect", "reject", "dump"] = "optic"
    rail: int | None = Field(default=None, ge=-63, le=63)
    z: int = Field(default=0, ge=-8, le=8)
    stage_hint: int | None = Field(default=None, ge=-63, le=63)


class OpticalEdge(StrictModel):
    src_node: str
    src_port: Literal["out", "t", "r", "o", "e", "signal", "idler"]
    dst_node: str
    dst_port: Literal["in", "in_a", "in_b"] = "in"
    arm: str = "signal"
    src_z: int | None = None
    dst_z: int | None = None

    @model_serializer(mode="wrap")
    def port_record(self, handler):
        record = handler(self)
        for key in ("src_z","dst_z"):
            if record.get(key) is None:
                record.pop(key,None)
        return record


class OpticalGraph(StrictModel):
    graph_id: str = Field(min_length=1)
    family: Literal["bd_array", "mzi", "entangled_dual_arm", "general", "reciprocal_loop"] = "general"
    breadboard_stock: Stock = "16x9"
    nodes: list[OpticalNode] = Field(default_factory=list, max_length=36 * 14)
    edges: list[OpticalEdge] = Field(default_factory=list, max_length=4 * 36 * 14)
    protocol: dict[str, Any] = Field(default_factory=dict)


class LayoutConflict(StrictModel):
    code: str
    severity: Literal["error", "warning"] = "error"
    node_ids: list[str] = Field(default_factory=list)
    message: str
    suggestion: str


class GraphValidation(StrictModel):
    valid: bool
    logical_node_count: int
    physical_optic_count: int
    conflicts: list[LayoutConflict]


def paired_source(params):
    counts = params.get("fock_photons")
    kind = params.get("source_kind")
    if kind in ("wcs", "tmsv", "fock"):
        return kind == "tmsv"
    return params.get("spdc_mode") == "entangled" or isinstance(counts, list) and len(counts) == 2


def output_rays(node, incoming, reverse=False):
    """Yield port, propagation direction and first grid step (including walkoff).

    A splitter's t/r labels name fixed spatial exits relative to input A.
    """
    d = incoming
    if node.type in (T.PPKTP, T.SQUEEZER):
        d = Direction(node.params.get("emit_dir", "E"))
        yield "signal", d, d.delta()
        if paired_source(node.params) or (node.type == T.SQUEEZER and node.params.get("squeeze_mode", "two_mode") == "two_mode"):
            d = Direction(node.params.get("idler_dir", "S"))
            yield "idler", d, d.delta()
    elif node.type == T.BD:
        yield "o", d, d.delta()
        yield "e", d, d.delta() if node.params.get("walkoff_axis") == "V" else bd_displacement_delta(d, node.params.get("displacement_dir", 1))
    elif node.type in (T.BS, T.PBS, T.WDM, T.OAM_SORTER, T.MIRROR):
        r = reflect_dir(d, node.params.get("orientation", "/"))
        if node.type == T.MIRROR:
            yield "out", r, r.delta()
        else:
            yield "r" if reverse else "t", d, d.delta()
            if not node.params.get("beam_dump_reflected"):
                yield "t" if reverse else "r", r, r.delta()
    elif node.type not in (T.APD, T.HOMODYNE):
        yield "out", d, d.delta()


def exit_height(node, port, z):
    if node.type == T.MIRROR:
        return z + node.params.get("z_shift", 0)
    if node.type == T.BD and port == "e" and node.params.get("walkoff_axis") == "V":
        return z + node.params.get("displacement_dir", 1)
    return z


def open_inputs(graph):
    """Entrance nodes of passive subassemblies that have no attached PPKTP."""
    destinations = {e.dst_node for e in graph.edges}
    sources = {n.node_id for n in graph.nodes if n.type in (T.PPKTP, T.SQUEEZER)}
    return sorted({e.src_node for e in graph.edges} - destinations - sources)


def trace_connections(
    nodes,
    positions,
    open_entrances=(),
    direction_order=None,
    free_ends=None,
    incidences=None,
    ray_directions=None,
):
    """Trace nearest intersections independently of input polarization or intensity."""
    if not nodes:
        return []
    # Legacy layout optimizers supply xy and carry z on the node. Network
    # clients may instead supply a complete xyz placement.
    if any(len(pos) == 3 for pos in positions.values()):
        nodes = [
            n.model_copy(update={"z": positions[n.node_id][2]})
            if len(positions[n.node_id]) == 3 else n
            for n in nodes
        ]
        positions = {key: xyz[:2] for key, xyz in positions.items()}
    grid = SpatialIndex((*positions[n.node_id], n) for n in nodes)
    xs, ys = zip(*positions.values())
    xmin, xmax, ymin, ymax = min(xs), max(xs), min(ys), max(ys)
    gaussian = any(n.type == T.SQUEEZER or n.params.get("source_kind") in ("wcs", "tmsv") for n in nodes)
    queue = deque(
        (n, Direction.E, "signal", n.z) for n in nodes if n.type in (T.PPKTP, T.SQUEEZER) or n.node_id in open_entrances
    )
    visited, links = set(), {}
    while queue:
        n, d, arm, z = queue.popleft()
        key = n.node_id, d, arm, z
        if key in visited:
            continue
        visited.add(key)
        # Horizontal incidence defines the A input of a two-input cube.
        reverse = n.type in (T.BS, T.PBS, T.WDM, T.OAM_SORTER) and d in (Direction.N, Direction.S)
        for port, direction, (dx, dy) in output_rays(n, d, reverse):
            out_z = exit_height(n, port, z)
            x, y = positions[n.node_id]
            x, y = x + dx, y + dy
            first_step = (x, y, out_z, direction.value, ("gaussian" if gaussian else "discrete",))
            sx, sy = direction.delta()
            next_arm = port if n.type in (T.PPKTP, T.SQUEEZER) else arm
            while xmin <= x <= xmax and ymin <= y <= ymax:
                dest = grid.get(x, y, out_z)
                if dest:
                    if ray_directions is not None:
                        ray_directions[n.node_id, port, dest.node_id, next_arm] = direction
                    if incidences is not None:
                        incidences[dest.node_id].add(direction)
                    if direction_order is not None:
                        # The engine passes returning light through the source substrate.
                        if dest.type in (T.PPKTP, T.SQUEEZER):
                            x, y = x + sx, y + sy
                            continue
                        direction_order.add((dest.node_id, direction, next_arm), (n.node_id, d, arm))
                    if dest.type in (T.BS, T.PBS, T.WDM, T.OAM_SORTER):
                        dp = "in_a" if sx else "in_b"
                    else:
                        dp = "in"
                    links[n.node_id, port, dest.node_id, next_arm, z, out_z] = OpticalEdge(
                        src_node=n.node_id, src_port=port, dst_node=dest.node_id, dst_port=dp, arm=next_arm,
                        src_z=z if z != n.z else None, dst_z=out_z if out_z != dest.z else None,
                    )
                    queue.append((dest, direction, next_arm, out_z))
                    break
                x, y = x + sx, y + sy
            else:
                if free_ends is not None:
                    free_ends.setdefault((first_step, n.node_id, port), None)
    return list(links.values())


def resolved_physical_ids(graph, positions=None, incidences=None, beam_radius_mm=0.75):
    """Share compatible contiguous crystals on a common local propagation axis."""
    resolved = {n.node_id: n.physical_id or n.node_id for n in graph.nodes}
    if positions is None:
        positions = {n.node_id: (n.stage_hint, n.rail) for n in graph.nodes}
    if incidences is None:
        incidences = defaultdict(set)
        if any(None in xy for xy in positions.values()):
            return resolved
        trace_connections(graph.nodes, positions, open_inputs(graph), incidences=incidences)
    calibration = graph.protocol.get("mount_calibration_groups", {})
    layers = defaultdict(list)
    for n in graph.nodes:
        dirs = incidences.get(n.node_id, set())
        if n.physical_id or n.type != T.BD or n.tunable_params or len(dirs) != 1:
            continue
        (direction,) = dirs
        x, y = positions[n.node_id]
        station, rail = (x, y) if direction.delta()[0] else (y, x)
        layers[direction, station, n.z].append((rail, n))
    for layer in layers.values():
        start = 0
        first = prev = None
        for rail, n in sorted(layer, key=lambda item: item[0]):
            aperture = n.params.get("clear_aperture_mm", 16.0)
            if (
                prev is not None
                and rail == prev + 1
                and first.params == n.params
                and calibration.get(first.node_id) == calibration.get(n.node_id)
                and isinstance(aperture, (int, float))
                and (rail - start + 1) * 4 + 2 * beam_radius_mm <= aperture
            ):
                resolved[n.node_id] = first.node_id
            else:
                first, start = n, rail
            prev = rail
    return resolved


def validate_optical_graph(graph: OpticalGraph) -> GraphValidation:
    try:
        graph = OpticalGraph.model_validate(graph)
    except ValidationError as exc:
        return GraphValidation(
            valid=False,
            logical_node_count=0,
            physical_optic_count=0,
            conflicts=[
                LayoutConflict(
                    code="INVALID_SCHEMA",
                    message=str(exc),
                    suggestion="Correct the indicated optical graph fields.",
                )
            ],
        )
    nodes, physical, conflicts = {}, {}, []

    def issue(code, ids, message):
        conflicts.append(
            LayoutConflict(
                code=code,
                node_ids=ids,
                message=message,
                suggestion="Check the indicated nodes and port assignments.",
            )
        )

    from liangguang.core.protocol import validate_protocol

    try:
        validate_protocol(graph)
    except ValueError as exc:
        issue("INVALID_PROTOCOL", [], str(exc))
    calibration = graph.protocol.get("mount_calibration_groups", {})
    if not isinstance(calibration, dict):
        issue("INVALID_SETTING", [], "Mount calibration groups must map node IDs to group labels.")
        calibration = {}
    resolved = {n.node_id: n.physical_id or n.node_id for n in graph.nodes}
    for n in graph.nodes:
        # Routing and transfer settings must have the same types as engine inputs.
        for k, v in n.params.items():
            schema = next((s for s in COMPONENT_CATALOG[n.type].param_schemas if s.name == k), None)
            if (
                schema
                and schema.kind in ("float", "int")
                and (isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v))
            ):
                issue("INVALID_SETTING", [n.node_id], f"{k} must be a finite number.")
        if n.type in (T.PPKTP, T.SQUEEZER) and any(
            n.params.get(key, default) not in ("E", "S", "N", "W")
            for key, default in [("emit_dir", "E"), ("idler_dir", "S")]
        ):
            issue("INVALID_SETTING", [n.node_id], "Invalid source direction.")
        if n.type == T.BD and (
            n.params.get("displaced_pol", "V") not in ("H", "V")
            or n.params.get("displacement_dir", 1) not in (-1, 1)
        ):
            issue("INVALID_SETTING", [n.node_id], "Invalid crystal displacement.")
        for key in ("clear_aperture_mm", "vertical_clear_aperture_mm"):
            if key not in n.params:
                continue
            diameter = n.params[key]
            if not isinstance(diameter, (float, int)) or not math.isfinite(diameter) or diameter <= 0:
                issue("INVALID_SETTING", [n.node_id], "Aperture diameter must be positive and finite.")
        if n.node_id in nodes:
            issue("DUPLICATE_NODE", [n.node_id], "Logical node ID is repeated.")
        nodes[n.node_id] = n
        pid = resolved[n.node_id]
        if pid in physical:
            first = physical[pid]
            if ((first.type,first.params) != (n.type,n.params)
                    or calibration.get(first.node_id) != calibration.get(n.node_id)):
                issue(
                    "PHYSICAL_SETTING_CONFLICT",
                    [first.node_id, n.node_id],
                    f"Incompatible settings on {pid}.",
                )
        physical[pid] = n
    sources = [n.node_id for n in graph.nodes if n.type in (T.PPKTP, T.SQUEEZER)]
    gaussian = any(n.type in (T.SQUEEZER, T.HOMODYNE) for n in graph.nodes) and all(
        nodes[s].type == T.SQUEEZER or nodes[s].params.get("source_kind") in ("wcs", "tmsv")
        for s in sources
    )
    if len(sources) > 1 and not gaussian and not all("fock_photons" in nodes[sid].params for sid in sources):
        issue("MULTIPLE_SOURCES", sources, "Multiple sources require explicit Fock occupations for the multiphoton solver.")
    if graph.family == "reciprocal_loop":
        # A common-path loop visits the same physical optic from two directions.
        # Only the graph of (optic, incidence, arm) must be acyclic.
        pos = {n.node_id: (n.stage_hint, n.rail) for n in graph.nodes}
        if (
            any(None in xy or min(xy) < 0 for xy in pos.values())
            or len(set(pos.values())) != len(pos)
            or len(set(resolved.values())) != len(graph.nodes)
        ):
            issue("LOOP_PLACEMENT", [], "Assign distinct non-negative physical positions.")
        elif not conflicts:
            order = TopologicalSorter()
            actual = trace_connections(graph.nodes, pos, direction_order=order)
            if sorted(e.model_dump_json() for e in graph.edges) != sorted(
                e.model_dump_json() for e in actual
            ):
                issue("LOOP_ROUTING", [], "Edges disagree with the traced counterpropagating rays.")
            try:
                tuple(order.static_order())
            except CycleError:
                issue("CYCLIC_GRAPH", [], "An incidence mode is fed back into itself.")
            if any(n.type == T.BD for n in graph.nodes):
                issue("LOOP_WALKOFF", [], "Folded-loop stock does not support displaced rail packing.")
        return GraphValidation(
            valid=not conflicts,
            logical_node_count=len(graph.nodes),
            physical_optic_count=len(physical),
            conflicts=conflicts,
        )
    seen = {}
    order = TopologicalSorter()
    for e in graph.edges:
        if e.src_node not in nodes or e.dst_node not in nodes:
            issue("UNKNOWN_NODE", [e.src_node, e.dst_node], "Edge references a missing node.")
            continue
        src, dst = nodes[e.src_node], nodes[e.dst_node]
        plane = src.z if e.src_z is None else e.src_z
        key = src.node_id, e.src_port, e.arm, plane
        if key in seen or any(
            (a,p,z) == (src.node_id,e.src_port,plane) and dest != dst.node_id for (a, p, _,z), dest in seen.items()
        ):
            issue(
                "PORT_FAN_OUT",
                [
                    src.node_id,
                    dst.node_id,
                    *[v for (n, p, _, z), v in seen.items() if (n,p,z) == (src.node_id,e.src_port,plane)],
                ],
                f"Exit {src.node_id}.{e.src_port} has duplicate destinations.",
            )
        seen[key] = dst.node_id
        ports = {
            T.PPKTP: {"signal", "idler"} if paired_source(src.params) else {"signal"},
            T.SQUEEZER: {"signal", "idler"} if src.params.get("squeeze_mode", "two_mode") == "two_mode" else {"signal"},
            T.WDM: {"r", "t"}, T.OAM_SORTER: {"r", "t"}, T.HOMODYNE: set(),
            T.BD: {"o", "e"},
            T.PBS: {"r", "t"},
            T.BS: {"r", "t"},
            T.APD: set(),
        }.get(src.type, {"out"})
        if e.arm not in ("signal", "idler") or (src.type in (T.PPKTP, T.SQUEEZER) and e.arm != e.src_port):
            issue("INVALID_ARM", [src.node_id], "Edge arm disagrees with the source output.")
        if e.src_port not in ports or dst.type in (T.PPKTP, T.SQUEEZER):
            issue("INVALID_PORT", [src.node_id, dst.node_id], "Port unavailable on this device.")
        if dst.type not in (T.BS, T.PBS, T.WDM, T.OAM_SORTER) and e.dst_port != "in":
            issue("INVALID_INPUT", [dst.node_id], "Use the single spatial input.")
        order.add(dst.node_id, src.node_id)
    try:
        tuple(order.static_order())
    except CycleError:
        issue("CYCLIC_GRAPH", [], "A finite single-pass layout requires an acyclic port graph.")
    return GraphValidation(
        valid=not conflicts,
        logical_node_count=len(graph.nodes),
        physical_optic_count=len(physical) if conflicts else len(set(resolved_physical_ids(graph).values())),
        conflicts=conflicts,
    )


def bench_to_optical_graph(bench: BenchState, *, free_ends=None) -> OpticalGraph:
    """Import visible component settings and trace their actual spatial connectivity."""
    stock = next(
        (s for s in STOCK if all(a <= int(b) for a, b in zip((bench.width, bench.height), s.split("x")))),
        STOCK[-1],
    )
    nodes = []
    for c in bench.components:
        params = dict(c.params)
        role = {T.PPKTP: "source", T.SQUEEZER: "source", T.APD: "detect", T.HOMODYNE: "detect"}.get(c.type, "optic")
        annotations = bench.graph_metadata.get("node_annotations", {}).get(c.id, {"role": role})
        nodes.append(
            OpticalNode(
                node_id=c.id,
                type=c.type,
                label=c.label,
                physical_id=params.pop("physical_id", None),
                rail=c.y, z=c.z,
                stage_hint=c.x,
                params=params,
                **annotations,
            )
        )
    family = "bd_array" if any(n.type == T.BD for n in nodes) else "general"
    if any(n.slot_id or n.params.get("slot_id") for n in nodes):
        family = "reciprocal_loop"
    elif any(n.params.get("spdc_mode") == "entangled" for n in nodes):
        family = "entangled_dual_arm"
    elif sum(n.type == T.BS for n in nodes) >= 2 and sum(n.type in (T.PPKTP, T.SQUEEZER) for n in nodes) <= 1:
        family = "mzi"
    meta = bench.graph_metadata
    protocol = dict(meta.get("protocol", {}))
    # Preserve physical compatibility through a public graph round trip without
    # serializing private offsets or source-state settings.
    calibrated = [
        c for c in bench.components if c.hidden_params and (c.type == T.BD or c.params.get("physical_id"))
    ]
    if calibrated:
        classes = []
        labels = {}
        for c in calibrated:
            if c.hidden_params not in classes:
                classes.append(c.hidden_params)
            labels[c.id] = classes.index(c.hidden_params)
        protocol["mount_calibration_groups"] = labels
    if "breadboard_stock" not in meta:
        protocol["auto_board"] = True
    if "detector_arms" in meta:
        protocol["detector_arms"] = dict(meta["detector_arms"])
    for setting in ("chromatic_waveplates","freq_bin_spacing_nm","oam_reflection_parity","walkoff_mm","time_bin_width_ps"):
        if setting in meta:
            protocol[setting] = meta[setting]
    protocol["bench_environment"] = bench.model_dump(
        include={
            "width",
            "height",
            "grid_pitch_mm",
            "beam_height_mm",
            "ambient_temp_c",
            "integration_time_s",
            "coincidence_window_ns",
        }
    )
    graph = OpticalGraph(
        graph_id=meta.get("graph_id", "bench"),
        family=meta.get("family", family),
        breadboard_stock=meta.get("breadboard_stock", stock),
        nodes=nodes,
        protocol=protocol,
    )
    graph.protocol.update(retain_walkoff=True, retain_stage_setting=True)
    graph.edges = trace_connections(
        nodes,
        {n.node_id: (n.stage_hint, n.rail) for n in nodes},
        meta.get("open_inputs", ()),
        TopologicalSorter() if graph.family == "reciprocal_loop" else None,
        free_ends=free_ends,
    )
    if "family" not in meta and graph.family == "mzi":
        # Cascaded power taps form a tree. Only a cube with two illuminated
        # entrances can recombine paths and require interferometer balancing.
        entrances = defaultdict(set)
        for edge in graph.edges:
            entrances[edge.dst_node].add(edge.dst_port)
        if not any(n.type == T.BS and len(entrances[n.node_id]) == 2 for n in nodes):
            graph.family = "general"
    return graph


def _append(graph, nodes):
    combined = graph.nodes + nodes
    positions = {n.node_id: (n.stage_hint, n.rail) for n in combined}
    if len(set(positions.values())) != len(combined) or any(None in xy for xy in positions.values()):
        raise ValueError("Block attachment needs distinct, positioned rail/stage intersections.")
    edges = trace_connections(combined, positions, open_inputs(graph))
    if any(e not in edges for e in graph.edges):
        raise ValueError("New block would intercept an existing connection.")
    graph.nodes, graph.edges = combined, edges
    return graph


def _next(graph):
    return 1 + max((n.stage_hint for n in graph.nodes if n.stage_hint is not None), default=-1)


def add_source_chain(graph, rail=0, with_lens=False, source_params=None, prefix=""):
    types = [T.PPKTP, T.DM, T.IF] + ([T.LENS] if with_lens else [])
    return _append(
        graph,
        [
            OpticalNode(
                node_id=prefix + t.value.lower(),
                type=t,
                stage_hint=i,
                rail=rail,
                params=(source_params or {}) if i == 0 else {},
                role="optic" if i else "source",
            )
            for i, t in enumerate(types)
        ],
    )


def add_bd_rail_layer(
    graph,
    rails,
    coin_angles_by_rail,
    bd_displaced_pol,
    bd_dir,
    ppbs_loss_by_rail=None,
    share_uniform_optics=True,
):
    """Add optional local HWP coins, PPBS transmission and a conditional displacement."""
    col, nodes = _next(graph), []
    rails = list(rails)
    layers = [
        (T.HWP, {r: {"angle_deg": a} for r, a in coin_angles_by_rail.items()}),
        (
            T.PBS,
            {
                r: {"t_h": 1.0, "t_v": v, "beam_dump_reflected": True}
                for r, v in (ppbs_loss_by_rail or {}).items()
            },
        ),
        (T.BD, {r: {"displaced_pol": bd_displaced_pol, "displacement_dir": bd_dir} for r in rails}),
    ]
    for typ, settings in layers:
        groups = {}
        for r, params in sorted(settings.items()):
            nid = f"{typ.value.lower()}_{col}_{r}"
            pid = groups.setdefault(tuple(sorted(params.items())), nid) if share_uniform_optics else nid
            nodes.append(
                OpticalNode(node_id=nid, type=typ, rail=r, stage_hint=col, params=params, physical_id=pid)
            )
        col += bool(settings)
    return _append(graph, nodes)


def add_detector_bank(graph, rails, with_fc_smf=True, stage=None, prefix="", direction="E"):
    col = _next(graph) if stage is None else stage
    types = ([T.FC, T.SMF] if with_fc_smf else []) + [T.APD]
    dx, dy = Direction(direction).delta()
    return _append(
        graph,
        [
            OpticalNode(
                node_id=f"{prefix}{t.value.lower()}_{r}",
                type=t,
                rail=r + i * dy,
                stage_hint=col + i * dx,
                role="detect" if t == T.APD else "optic",
            )
            for r in rails
            for i, t in enumerate(types)
        ],
    )


def add_polarization_analyzer(
    graph,
    rail=0,
    qwp_angle_deg=None,
    hwp_angle_deg=0.0,
    prefix="an_",
    reflected_clearance=1,
    orientation="\\",
    with_fc_smf=True,
):
    col = _next(graph)
    nodes = []
    for t, a in [(T.QWP, qwp_angle_deg), (T.HWP, hwp_angle_deg)]:
        if a is not None:
            nodes.append(
                OpticalNode(
                    node_id=prefix + t.value, type=t, rail=rail, stage_hint=col, params={"angle_deg": a}
                )
            )
            col += 1
    nodes.append(
        OpticalNode(
            node_id=prefix + "PBS", type=T.PBS, rail=rail, stage_hint=col, params={"orientation": orientation}
        )
    )
    sign = 1 if orientation == "\\" else -1
    for i, t in enumerate((T.FC, T.SMF, T.APD) if with_fc_smf else (T.APD,), 1):
        for port, x, y in [("t", col + i, rail), ("r", col, rail + sign * (reflected_clearance + i - 1))]:
            nodes.append(
                OpticalNode(
                    node_id=f"{prefix}{port}_{t.value}",
                    type=t,
                    stage_hint=x,
                    rail=y,
                    role="detect" if t == T.APD else "optic",
                )
            )
    return _append(graph, nodes)


def add_mzi_core(
    graph, upper_optics, lower_optics, ref_mirror_stage_mm=0.0, rail=None, separation=3, prefix=""
):
    """Rectangular MZI with horizontal inserts. OpticalNode inserts retain their IDs."""
    x = _next(graph)
    y = graph.nodes[-1].rail if rail is None and graph.nodes else (rail or 0)
    end = x + max(1, len(upper_optics), len(lower_optics)) + 1
    upper = y - separation

    def fixed(name, t, col, row, **params):
        return OpticalNode(
            node_id=prefix + name, type=t, stage_hint=col, rail=row, params={"orientation": "/", **params}
        )

    nodes = [
        fixed("BS1", T.BS, x, y),
        fixed("M_ref", T.MIRROR, x, upper, stage_offset_mm=ref_mirror_stage_mm),
        fixed("M_evo", T.MIRROR, end, y),
        fixed("BS2", T.BS, end, upper),
    ]
    for row, optics in [(upper, upper_optics), (y, lower_optics)]:
        for i, optic in enumerate(optics, 1):
            n = OpticalNode.model_validate(optic).model_copy(deep=True)
            n.rail, n.stage_hint = row, x + i
            nodes.append(n)
    _append(graph, nodes)
    return graph
