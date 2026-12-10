"""Mechanical packing of grid mounts; all footprint dimensions are in millimetres."""

from collections import defaultdict
from graphlib import TopologicalSorter
import math

from liangguang.physics.manufacturability import _MOUNT_FOOTPRINT_MM


def footprint(comp, reference_id):
    if comp.id == reference_id:
        # Thorlabs drawing 2864-E0W: 177.1 x 76.2 mm with micrometer.
        # Enclose a 45-degree stage in a board-axis-aligned service rectangle.
        extent = (177.1 + 76.2) / math.sqrt(2)
        return (extent, extent)
    return _MOUNT_FOOTPRINT_MM[comp.type][:2]


def grid_mounts(bench, reference_id):
    """Stretch common rows/columns as units so straight rays and turns stay aligned."""
    sizes = {c.id: footprint(c, reference_id) for c in bench.components}
    constraints = [defaultdict(list), defaultdict(list)]
    for i, a in enumerate(bench.components):
        for b in bench.components[:i]:
            if a.params.get("physical_id", a.id) == b.params.get("physical_id", b.id):
                continue
            delta = (a.x - b.x, a.y - b.y)
            if delta == (0, 0):
                continue
            axis = 0 if abs(delta[0]) >= abs(delta[1]) else 1
            lo, hi = sorted((getattr(a, "xy"[axis]), getattr(b, "xy"[axis])))
            minimum = math.ceil((sizes[a.id][axis] + sizes[b.id][axis]) / 50)
            constraints[axis][hi].append((lo, minimum))
    maps = []
    for index, axis in enumerate("xy"):
        coords = sorted({getattr(c, axis) for c in bench.components})
        positions = {}
        for i, v in enumerate(coords):
            boundary = max(
                math.ceil((sizes[c.id][index] - 25) / 50) for c in bench.components if getattr(c, axis) == v
            )
            value = max(v, boundary)
            if i:
                prev = coords[i - 1]
                value = max(value, positions[prev] + v - prev)
            for lo, distance in constraints[index][v]:
                value = max(value, positions[lo] + distance)
            positions[v] = value
        # Translate the entire pattern back toward the first hole if spare margin exists.
        spare = min(
            (
                positions[getattr(c, axis)] - math.ceil((sizes[c.id][index] - 25) / 50)
                for c in bench.components
            ),
            default=0,
        )
        maps.append({v: p - spare for v, p in positions.items()})
    return {c.id: (maps[0][c.x], maps[1][c.y]) for c in bench.components}


def bd_beam_heights(graph, bench, board_height):
    """Propagate transverse coordinates: parallel calcite exits walk 4 mm,
    whereas reflected analyzer paths traverse actual 25 mm grid increments.
    """
    nodes = {c.id: c for c in bench.components}
    heights, edges, order = {}, defaultdict(list), TopologicalSorter()
    for n in nodes:
        order.add(n)
    for e in graph.edges:
        order.add(e.dst_node, e.src_node)
        edges[e.src_node].append(e.dst_node)
    for n in order.static_order():
        a = nodes[n]
        heights.setdefault(n, 4 * a.y)
        for dest in edges[n]:
            b = nodes[dest]
            pitch = 25.0 if a.x == b.x else 4.0
            y = heights[n] + pitch * (b.y - a.y)
            if dest in heights and abs(y - heights[dest]) > 1e-8:
                raise ValueError(f"Transverse beam axes do not coincide at {dest}.")
            heights[dest] = y
    mid = (min(heights.values()) + max(heights.values())) / 2 if heights else 0.0
    return {n: y - mid + 25 * (board_height - 1) / 2 for n, y in heights.items()}
