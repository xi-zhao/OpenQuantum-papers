"""Offline physical inventory. Inventory IDs identify lots, physical IDs identify individual mounts."""

from collections import defaultdict
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictBool, StrictInt, model_validator
from scipy.optimize import linear_sum_assignment

from liangguang.core.catalog import COMPONENT_CATALOG
from liangguang.core.types import BenchState, ComponentType


class InventoryItem(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, validate_assignment=True)
    item_id: str = Field(min_length=1)
    component_type: ComponentType
    quantity: StrictInt = Field(ge=0)
    fixed_params: dict[str, str | float | bool]
    tunable_bounds: dict[str, tuple[StrictFloat, StrictFloat]]
    provenance: Literal["measured", "spec", "assumed"]
    source_note: str = Field(min_length=1)
    shared_element_allowed: StrictBool
    unknown_fields: list[str]

    @model_validator(mode="after")
    def consistent_specs(self):
        keys = set(self.fixed_params)
        if keys.intersection(self.tunable_bounds) or (keys | self.tunable_bounds.keys()).intersection(
            self.unknown_fields
        ):
            raise ValueError("Fixed, tunable and unknown fields must be disjoint")
        if any(low > high for low, high in self.tunable_bounds.values()):
            raise ValueError("Reversed tuning bounds")
        return self


class InventorySpec(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)
    items: list[InventoryItem]

    @model_validator(mode="after")
    def unique_ids(self):
        if len({i.item_id for i in self.items}) != len(self.items):
            raise ValueError("Duplicate inventory item ID")
        return self


# These describe routing or experimental inputs, independent of the physical stock.
_PLACEMENT = {
    "physical_id",
    "inventory_item_id",
    "_optical_node",
    "orientation",
    "arm",
    "emit_dir",
    "idler_dir",
    "beam_dump_reflected",
    "initial_pol",
    "displacement_dir",
    "displaced_pol",
}


def _match(group, item):
    if len(group) > 1 and not item.shared_element_allowed:
        return "sharing forbidden"
    settings = []
    for c in group:
        if c.type != item.component_type or c.params.get("inventory_item_id", item.item_id) != item.item_id:
            return "type or inventory_item_id mismatch"
        actual = COMPONENT_CATALOG[c.type].default_params | c.params
        for k, v in item.fixed_params.items():
            if actual.get(k) != v:
                return f"{k} must equal {v}"
        for k, (lo, hi) in item.tunable_bounds.items():
            val = actual.get(k)
            if not isinstance(val, (float, int)) or not lo <= val <= hi:
                return f"{k} outside [{lo}, {hi}]"
        extra = c.params.keys() - _PLACEMENT - item.fixed_params.keys() - item.tunable_bounds.keys()
        if extra:
            return f"unauthorized specifications {sorted(extra)}"
        shared_keys = (
            item.tunable_bounds.keys()
            | item.fixed_params.keys()
            | {"orientation", "displaced_pol", "displacement_dir"}
        )
        settings.append({k: actual[k] for k in shared_keys if k in actual})
    if any(s != settings[0] for s in settings):
        return "shared physical element has incompatible settings"
    return None


def audit_bench_against_inventory(bench: BenchState, inventory: InventorySpec):
    groups = defaultdict(list)
    by_id = {item.item_id: item for item in inventory.items}
    if len({c.id for c in bench.components}) != len(bench.components):
        raise ValueError("Duplicate bench component IDs")
    for c in bench.components:
        lot = by_id.get(c.params.get("inventory_item_id"))
        # An explicitly selected lot of one uniquely identifies the physical unit.
        unit = lot.item_id if lot and lot.quantity == 1 else c.id
        groups[c.params.get("physical_id", unit)].append(c)
    violations, usage, candidates = [], defaultdict(list), {}
    for pid, group in groups.items():
        matching = [
            i
            for i in inventory.items
            if i.component_type == group[0].type
            and i.item_id == group[0].params.get("inventory_item_id", i.item_id)
        ]
        reasons = {i.item_id: _match(group, i) for i in matching}
        candidates[pid] = {key for key, reason in reasons.items() if reason is None}
        if not candidates[pid]:
            violations.append(f"{pid}: {reasons or 'no authorized inventory item'}")
    # Global assignment avoids spending a constrained lot on a flexible request.
    slots = [i.item_id for i in inventory.items for _ in range(min(i.quantity, len(groups)))]
    ids = list(groups)
    assigned = set()
    if slots and ids:
        cost = np.array([[s not in candidates[p] for s in slots] for p in ids], dtype=int)
        rows, cols = linear_sum_assignment(cost)
        for row, col in zip(rows, cols):
            if not cost[row, col]:
                assigned.add(ids[row])
                usage[slots[col]].append(ids[row])
    violations.extend(
        f"{p}: quantity exceeded for {sorted(candidates[p])}"
        for p in ids
        if candidates[p] and p not in assigned
    )
    return {
        "passed": not violations,
        "violations": violations,
        "usage": dict(usage),
        "shared_paths": {p: [c.id for c in g] for p, g in groups.items() if len(g) > 1},
    }


def default_assumed_lab_inventory() -> InventorySpec:
    quantities = dict(
        PPKTP=1, DM=2, IF=2, BD=8, HWP=12, QWP=6, BS=4, PBS=4, MIRROR=8, LENS=4, FC=4, SMF=4, APD=4
    )
    knobs = {
        "angle_deg",
        "tilt_deg",
        "tip_tilt_mrad",
        "yaw_tilt_mrad",
        "phase_offset_deg",
        "phase_shift_deg",
        "pitch_tilt_mrad",
        "axial_offset_mm",
        "decenter_um",
        "aoi_deg",
        "stage_offset_mm",
        "piezo_nm",
        "align_x_um",
        "align_y_um",
        "align_tilt_mrad",
        "pc_comp_deg",
        "pc_phase_deg",
        "pump_power_mw",
        "crystal_temp_c",
    }
    items = []
    for typ, meta in COMPONENT_CATALOG.items():
        bounds = {
            s.name: (s.min_val, s.max_val)
            for s in meta.param_schemas
            if s.name in knobs and s.min_val is not None and s.max_val is not None
        }
        fixed = {k: v for k, v in meta.default_params.items() if k not in bounds and k not in _PLACEMENT}
        items.append(
            InventoryItem(
                item_id=typ.value,
                component_type=typ,
                quantity=quantities[typ.value],
                fixed_params=fixed,
                tunable_bounds=bounds,
                provenance="assumed",
                source_note="Offline scenario using the 13-device catalog and assumed quantities.",
                shared_element_allowed=typ in (ComponentType.BD, ComponentType.HWP, ComponentType.QWP),
                unknown_fields=["serial_number", "measured_aperture_mm"],
            )
        )
    return InventorySpec(items=items)


def small_exhaustive_inventory() -> InventorySpec:
    quantities = {"PPKTP": 1, "HWP": 1, "PBS": 1, "APD": 2}
    return InventorySpec(
        items=[
            i.model_copy(update={"quantity": quantities[i.item_id]})
            for i in default_assumed_lab_inventory().items
            if i.item_id in quantities
        ]
    )
