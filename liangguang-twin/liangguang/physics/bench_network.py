"""Physical port connectivity shared by the Fock, OAM and reservoir solvers."""

from collections import defaultdict
from graphlib import TopologicalSorter
import math

from liangguang.core.optical_graph import OpticalNode, trace_connections
from liangguang.core.types import BenchState, ComponentType as T


class BenchNetwork:
    """Trace from physical source exits. Multiple arm labels can name one wire."""

    def __init__(self, bench: BenchState):
        self.nodes = {c.id: c for c in bench.components}
        self.positions = {c.id: (c.x, c.y, c.z) for c in bench.components}
        if len(self.nodes) != len(bench.components) or len(set(self.positions.values())) != len(
            self.nodes
        ):
            raise ValueError("Expected unique component IDs and mounting positions")
        if any(x >= bench.width or y >= bench.height for x, y, _ in self.positions.values()):
            raise ValueError("A component is outside the board")
        self.pitch = number(bench.grid_pitch_mm, 1e-6)
        optics = [OpticalNode(node_id=c.id, type=c.type, z=c.z, params=c.params) for c in bench.components]
        edges = trace_connections(optics, self.positions)
        self.inputs = defaultdict(dict)
        self.outputs = defaultdict(dict)
        order = TopologicalSorter()
        self.sources = sorted(c.id for c in bench.components if c.type == T.PPKTP)
        if not self.sources:
            raise ValueError("A connected PPKTP input is required")
        for source in self.sources:
            order.add(source)
        for e in edges:
            # A spanning optic has one wire per illuminated plane.
            src = e.src_node, e.src_port if e.src_z is None else (e.src_port, e.src_z)
            dst = e.dst_node, e.dst_port if e.dst_z is None else (e.dst_port, e.dst_z)
            if (
                self.inputs[dst[0]].setdefault(dst[1], src) != src
                or self.outputs[src[0]].setdefault(src[1], dst) != dst
            ):
                raise ValueError("Ambiguous physical port connection")
            order.add(dst[0], src[0])
        self.order = tuple(order.static_order())
        self.detectors = sorted(c.id for c in bench.components if c.type == T.APD)
        if not self.detectors or not set(self.detectors) <= set(self.order):
            raise ValueError("Every detector must be reached from a source")

    def distance(self, a, b):
        return self.pitch * math.dist(self.positions[a], self.positions[b])

    def path(self, source, port):
        """Follow an unbranched source arm to its detector."""
        nodes = []
        link = self.outputs[source].get(port)
        while link is not None:
            node, entrance = link
            nodes.append(self.nodes[node])
            if self.nodes[node].type == T.APD:
                return nodes
            exits = self.outputs[node]
            if isinstance(entrance, tuple):
                link = exits.get(("out", entrance[1]))
                continue
            if "out" in exits and all(isinstance(k, tuple) or k == "out" for k in exits):
                link = exits["out"]
                continue
            if len(exits) != 1 or len(self.inputs[node]) != 1:
                break
            link = next(iter(exits.values()))
        raise ValueError(f"Source {source}/{port} needs a single path to an APD")


def number(value, low=-math.inf, high=math.inf):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not low <= value <= high
    ):
        raise ValueError(f"Expected a finite number within [{low}, {high}]")
    return float(value)


def integer(value, low, high):
    result = number(value, low, high)
    if not result.is_integer():
        raise ValueError("Expected an integer")
    return int(result)


def power_transmission(node):
    if node.type == T.BS:
        return 1 - number(node.params.get("transmission_loss", 0), 0, 1)
    key = {
        T.MIRROR: "reflectivity",
        T.IF: "peak_transmission",
        T.DM: "transmission_810",
        T.FC: "max_coupling",
        T.APD: "quantum_efficiency",
    }.get(node.type, "transmission")
    return number(node.params.get(key, 1), 0, 1)
