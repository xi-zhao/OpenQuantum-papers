"""Mechanical packing of grid mounts; all footprint dimensions are in millimetres."""

from collections import defaultdict
import math

from liangguang.core.types import ComponentType as T
from liangguang.physics.manufacturability import _MOUNT_FOOTPRINT_MM


def footprint(comp, reference_id):
    if comp.id == reference_id:
        # Thorlabs drawing 2864-E0W: 177.1 x 76.2 mm with micrometer.
        # Enclose a 45-degree stage in a board-axis-aligned service rectangle.
        extent = (177.1 + 76.2) / math.sqrt(2)
        return (extent, extent)
    return _MOUNT_FOOTPRINT_MM[comp.type][:2]


def grid_mounts(bench, reference_id, sizes=None):
    """Stretch common rows/columns as units so straight rays and turns stay aligned."""
    sizes = sizes or {c.id: footprint(c, reference_id) for c in bench.components}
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


def _axis_positions(initial, constraints):
    """Solve x[b] >= x[a] + delta. A positive cycle has no physical solution."""
    values = initial.copy()
    for _ in range(len(values)):
        changed = False
        for a, b, delta in constraints:
            if values[b] < values[a] + delta:
                changed = True
                values[b] = values[a] + delta
        if not changed:
            return values
    raise ValueError("Incompatible transverse beam coordinates or station ordering.")


def rail_mounts(groups, directions, transverse, footprints):
    """Constrain each ray in its own propagation frame and stagger colliding mounts."""
    nodes = {c.id: c for cs in groups.values() for c in cs}
    grid = {c.id: (c.x, c.y) for c in nodes.values()}
    initial = [{n: 25 * xy[k] for n, xy in grid.items()} for k in (0, 1)]
    bounds = [[], []]

    def equal(axis, a, b, delta):
        bounds[axis].extend([(a, b, delta), (b, a, -delta)])

    for (a, port, b, _), direction in directions.items():
        dx, dy = direction.delta()
        t = int(bool(dx))
        walk = (
            4 * nodes[a].params.get("displacement_dir", 1)
            if port == "e" and nodes[a].params.get("walkoff_axis") != "V"
            else 0
        )
        equal(t, a, b, walk)
        lo, hi = (a, b) if dx + dy > 0 else (b, a)
        bounds[1 - t].append((lo, hi, 25 * abs(grid[b][1 - t] - grid[a][1 - t])))
    for pid, cs in groups.items():
        t = transverse[pid]
        first = cs[0].id
        for c in cs[1:]:
            equal(1 - t, first, c.id, 0)
            if cs[0].type == T.BD:
                equal(t, first, c.id, 4 * (grid[c.id][t] - grid[first][t]))
            # Other shared optics receive the transverse axes already set by
            # their incident rays. No unrelated arm inherits a crystal pitch.
    values = [_axis_positions(initial[k], bounds[k]) for k in (0, 1)]

    def anchor(pid):
        cs = groups[pid]
        center = []
        for k in (0, 1):
            points = [values[k][c.id] for c in cs]
            if cs[0].type == T.BD and k == transverse[pid] and cs[0].params.get("walkoff_axis") != "V":
                points += [v + 4 * cs[0].params.get("displacement_dir", 1) for v in points]
            center.append(round((min(points) + max(points)) / 50))
        return tuple(center)

    # Impose one permanent ordering per colliding pair. Use the beam direction
    # first so that independent waveplates can clear each other's bypass rail.
    pids = sorted(groups, key=lambda p: (grid[groups[p][0].id], p))
    packed = set()
    while True:
        holes = {pid: anchor(pid) for pid in pids}
        conflict = next(
            (
                (a, b)
                for i, a in enumerate(pids)
                for b in pids[:i]
                if all(
                    50 * abs(holes[a][k] - holes[b][k]) < footprints[a][k] + footprints[b][k] for k in (0, 1)
                )
            ),
            None,
        )
        if conflict is None:
            break
        a, b = conflict
        if conflict in packed:
            raise ValueError(f"Mount footprints still overlap at {a} and {b}.")
        packed.add(conflict)
        resolved = False
        for axis in (1 - transverse[a], transverse[a]):
            ca, cb = groups[a][0].id, groups[b][0].id
            lo, hi = sorted((ca, cb), key=lambda n: (grid[n][axis], grid[n][1 - axis], n))
            gap = 25 * math.ceil((footprints[a][axis] + footprints[b][axis]) / 50)
            # Off-axis beam coordinates need a rounding allowance for M6 anchoring.
            for before, after in ((lo, hi), (hi, lo)):
                sep = gap + abs(
                    (values[axis][ca] - 25 * holes[a][axis]) - (values[axis][cb] - 25 * holes[b][axis])
                )
                constraint = (before, after, sep)
                try:
                    candidate = _axis_positions(initial[axis], [*bounds[axis], constraint])
                except ValueError:
                    continue
                bounds[axis].append(constraint)
                values[axis] = candidate
                resolved = True
                break
            if resolved:
                break
        if not resolved:
            raise ValueError(f"Cannot separate mounts {a} and {b} while preserving beam axes.")
    beams = {n: (values[0][n], values[1][n]) for n in nodes}
    return holes, beams


ENVELOPE_TYPES = {T.DELAY_LINE, T.EOM, T.PULSE_SHAPER, T.WDM, T.SQUEEZER, T.HOMODYNE}
PLACEHOLDER = "设计预留占位 / 需按实物料号与光纤/RF接口核对"


def station_envelopes(bench, routes, minimum_radius):
    """Trace all structural rails, including dark ports needed during alignment.

    Gaussian z_mm is propagation distance. Only layer identifies the physical
    height. Keep the largest branch on each rail and the design radius floor.
    """
    from liangguang.physics.gaussian_3d import trace_3d_gaussian_bench

    levels = defaultdict(set)
    for edge in routes:
        for node, layer in ((edge.src_node, edge.src_z), (edge.dst_node, edge.dst_z)):
            levels[node].add(bench.get_component(node).z if layer is None else layer)
    radii = defaultdict(float)
    if any(
        c.z
        or c.params.get("walkoff_axis") == "V"
        or c.params.get("z_shift")
        or c.params.get("span_z")
        or c.params.get("span_z_levels")
        for c in bench.components
    ):
        trace = trace_3d_gaussian_bench(bench)
        if trace.get("truncated_branch_power", 0) > 1e-6:
            raise ValueError("Incomplete 3D Gaussian trace. Check branch limits.")
        for pt in trace.get("branch_profile", []):
            if pt["type"] == "FREE_SPACE":
                continue
            key = pt["component_id"], pt["layer"]
            levels[key[0]].add(key[1])
            radii[key] = max(radii[key], pt["wx_mm"], pt["wy_mm"])
    pitch = bench.graph_metadata.get("walkoff_mm", 4.0)
    result = {}
    for c in bench.components:
        planes = levels[c.id] or {c.z}
        result[c.id] = [
            dict(
                layer=z,
                height_mm=bench.beam_height_mm + pitch * z,
                gaussian_radius_mm=radii.get((c.id, z)),
                radius_mm=max(minimum_radius, radii[c.id, z]),
            )
            for z in sorted(planes)
        ]
    return result
