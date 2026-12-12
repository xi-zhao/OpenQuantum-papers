"""Versioned operator declarations carried alongside the graph's layout hints."""

from __future__ import annotations

from collections import defaultdict
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, FiniteFloat, StrictInt


DetectorPair = Annotated[
    list[str],
    BeforeValidator(lambda value: list(value) if isinstance(value, tuple) else value),
    Field(min_length=2, max_length=2),
]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Module(Record):
    id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    members: list[str] = Field(min_length=1)
    order: StrictInt
    tone: str | None = None


class Setting(Record):
    id: str = Field(min_length=1)
    label: str
    overrides: dict[str, dict[Literal["angle_deg"], FiniteFloat]]
    # Programmable analyzer/source controls are independent of mechanical mount angles.
    device_params: dict[str, dict[str, FiniteFloat | StrictInt | str | None | dict[str, list[FiniteFloat]]]] = Field(default_factory=dict)
    notes: str = ""


class Checkpoint(Record):
    order: StrictInt
    module_id: str
    title: str
    injected_state: str
    action: str
    observable: str
    target: str | float
    tolerance: str | float
    tolerance_basis: str


class ProbabilityTerm(Record):
    setting_id: str
    pairs: list[DetectorPair]
    weight: FiniteFloat


class Readouts(Record):
    arm_labels: dict[Literal["signal", "idler"], str] = Field(default_factory=dict)
    port_labels: dict[str, str] = Field(default_factory=dict)
    dark_port_targets: dict[str, str] = Field(default_factory=dict)
    detector_arms: dict[str, Literal["signal", "idler"]] = Field(default_factory=dict)
    coincidence_pairs: list[DetectorPair] = Field(default_factory=list)
    groups: dict[str, list[str]] = Field(default_factory=dict)
    observables: dict[str, list[ProbabilityTerm]] = Field(default_factory=dict)
    targets: list[str] = Field(default_factory=list)


class Protocol(Record):
    schema_version: Literal[1]
    modules: list[Module] = Field(default_factory=list)
    hardware_roles: dict[str, Literal["fixed", "adjustable"]] = Field(default_factory=dict)
    settings: list[Setting] = Field(default_factory=list)
    checkpoints: list[Checkpoint] = Field(default_factory=list)
    readouts: Readouts = Field(default_factory=Readouts)


def _unique(values, label):
    values = list(values)
    if len(set(values)) != len(values):
        raise ValueError(f"Duplicate {label}.")


def validate_protocol(graph):
    """Resolve controls once by physical ID, logical ID or unambiguous slot."""
    raw = {k: v for k, v in graph.protocol.items() if k in Protocol.model_fields}
    if raw and type(raw.get("schema_version")) is not int:
        raise ValueError("Execution protocols require integer schema_version 1.")
    protocol = Protocol.model_validate(raw or {"schema_version": 1})
    nodes = {n.node_id: n for n in graph.nodes}
    owners, aliases = defaultdict(list), defaultdict(set)
    for n in nodes.values():
        pid = n.physical_id or n.node_id
        owners[pid].append(n)
        for name in (pid, n.node_id, n.slot_id):
            if name:
                aliases[name].add(pid)

    def owner(key):
        if len(aliases[key]) != 1:
            raise ValueError(f"Unknown or ambiguous physical control {key}.")
        return next(iter(aliases[key]))

    roles = {}
    for key, role in protocol.hardware_roles.items():
        pid = owner(key)
        if pid in roles and roles[pid] != role:
            raise ValueError(f"Conflicting hardware roles on {pid}.")
        roles[pid] = role
    for pid, group in owners.items():
        tunable = all(n.type.value in ("HWP", "QWP") and "angle_deg" in n.tunable_params for n in group)
        if roles.setdefault(pid, "adjustable" if tunable else "fixed") == "adjustable" and not tunable:
            raise ValueError(f"{pid} needs tunable_params for angle_deg.")
    _unique((m.id for m in protocol.modules), "module ID")
    module_ids = {m.id for m in protocol.modules}
    for m in protocol.modules:
        if set(m.members) - nodes.keys():
            raise ValueError(f"Unknown member of module {m.id}.")
    for cp in protocol.checkpoints:
        if cp.module_id not in module_ids:
            raise ValueError(f"Unknown checkpoint module {cp.module_id}.")
    _unique((s.id for s in protocol.settings), "setting ID")
    resolved = {}
    for s in protocol.settings:
        for nid, controls in s.device_params.items():
            allowed = {
                "HOMODYNE": {"lo_phase_deg", "quantum_efficiency"},
                "DELAY_LINE": {"phase_deg", "delay_ns"},
                "APD": {"time_gate_bin", "herald_photons", "detector_mode"},
                "SLM": {"superposition_weights"},
                "PPKTP": {"entangled_state", "teleport_input_state"},
                "EOM": {"electronic_latency_ns", "switching_efficiency", "trigger_error_prob"},
            }
            if nid not in nodes or set(controls) - allowed.get(nodes[nid].type.value, set()):
                raise ValueError(f"Unknown programmable control on {nid} in {s.id}.")
            for key, value in controls.items():
                if key in ("lo_phase_deg", "phase_deg", "delay_ns", "electronic_latency_ns") and type(value) not in (float, int):
                    raise ValueError(f"Expected a numeric phase/timing control on {nid}")
                if key in ("delay_ns", "electronic_latency_ns") and value < 0:
                    raise ValueError(f"Expected non-negative timing control on {nid}")
                if key in ("quantum_efficiency", "switching_efficiency", "trigger_error_prob") and (
                    type(value) not in (float, int) or not 0 <= value <= 1
                ):
                    raise ValueError(f"Expected a [0, 1] probability/efficiency control on {nid}")
                if key == "time_gate_bin" and value is not None and type(value) is not int:
                    raise ValueError(f"Expected an integer time gate on {nid}")
                if key == "herald_photons" and (type(value) is not int or value not in (1, 2)):
                    raise ValueError(f"Expected herald_photons in (1, 2) on {nid}")
                if key == "detector_mode" and value not in ("pnrd", "threshold"):
                    raise ValueError(f"Expected detector_mode in ('pnrd', 'threshold') on {nid}")
                if key == "teleport_input_state" and value not in ("H", "V", "D", "A", "R", "L"):
                    raise ValueError(f"Unknown teleport_input_state on {nid}")
                if key == "entangled_state" and value not in (
                    "psi_plus",
                    "psi_minus",
                    "phi_plus",
                    "phi_minus",
                    "separable",
                ):
                    raise ValueError(f"Unknown pair preparation on {nid}")
                if key == "superposition_weights" and (
                    not isinstance(value, dict) or not value or any(len(z) != 2 for z in value.values())
                ):
                    raise ValueError(f"Expected complex hologram coefficients on {nid}")
        angles = {}
        for key, override in s.overrides.items():
            pid = owner(key)
            angle = override.get("angle_deg")
            if angle is None or roles[pid] != "adjustable" or not 0 <= angle <= 180:
                raise ValueError(f"Invalid angle or fixed control {key} in {s.id}.")
            if pid in angles and angle != angles[pid]:
                raise ValueError(f"Conflicting absolute angles for {pid} in {s.id}.")
            angles[pid] = angle
        resolved[s.id] = angles
    det = {k for k, n in nodes.items() if n.type.value in ("APD","HOMODYNE")}
    read = protocol.readouts
    if set(read.port_labels) - nodes.keys():
        raise ValueError("Branch annotation references an unknown node.")
    if (set(read.detector_arms) | set(read.dark_port_targets)) - det or any(
        set(group) - det for group in read.groups.values()
    ):
        raise ValueError("Readout references an unknown detector.")
    _unique((frozenset(pair) for pair in read.coincidence_pairs), "coincidence pair")
    for pair in read.coincidence_pairs:
        if len(pair) != 2 or len(set(pair)) != 2 or set(pair) - det:
            raise ValueError(f"Unknown or invalid coincidence pair {pair}.")
        arms = [read.detector_arms.get(n, nodes[n].params.get("arm")) for n in pair]
        if arms[0] in ("signal", "idler") and arms[0] == arms[1]:
            raise ValueError(f"Coincidence pair {pair} requires opposite arms.")
    pairs = {frozenset(pair) for pair in read.coincidence_pairs}
    for terms in read.observables.values():
        for term in terms:
            if term.setting_id not in resolved or any(
                len(p) != 2 or frozenset(p) not in pairs for p in term.pairs
            ):
                raise ValueError("Observable references an unknown setting or pair.")
    return protocol, owners, roles, resolved
