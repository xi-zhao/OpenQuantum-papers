"""Budgeted, blind optical exploration. Only public designs and sampled pilot data cross the API."""

from copy import deepcopy
import json
import math
import secrets
from typing import TypedDict

import gymnasium as gym
import numpy as np

from liangguang.core.types import BenchState, ComponentType as T, Direction
from liangguang.core.optical_graph import bench_to_optical_graph, validate_optical_graph
from liangguang.discovery.inventory import audit_bench_against_inventory
from liangguang.discovery.kernel import AtomicOpticalGenerator
from liangguang.discovery.novelty import NoveltyAuditor, simplify_and_prune_bench
from liangguang.discovery.tracks import settings
from liangguang.env.exploration_physics import (
    BANDS,
    INTERVENTIONS,
    ORIGIN,
    PHASE,
    POLAR,
    SANDBOX,
    acquire,
    contrast,
    controls,
    nominal,
    snapshot,
)
from liangguang.env import exploration_sandbox as sandbox
from liangguang.env import exploration_guidance as guide
from liangguang.env import exploration_multidof as md
from liangguang.phase2.adjudicate import CONFIRMED, INSTRUMENT, NULL, VIOLATION
from liangguang.phase2.seal import commitment
from liangguang.physics.continuous_ray import ContinuousBench

ARENAS = {
    POLAR: (
        "四端口漂移偏振测量",
        ["tetrahedron", "binary_analyzer", "bd_walk", "three_basis_switch"],
    ),
    PHASE: (
        "相关漂移单次相位传感",
        ["lossless_readout", "neutral_attenuation", "complete_collection"],
    ),
    SANDBOX: (
        "开放多物理光学台",
        ["balanced_mzi", "direct_collection", "hom", "oam", "continuous"],
    ),
}
ALL_ARENAS = {**ARENAS, md.ARENA: ("多自由度联合光学探索", list(md.TEMPLATES))}
ACTIONS = {
    "propose_bench": "bench: BenchState | continuous_bench | template | operation + params (append_optic/branch_splitter: socket [x,y,E|S|W|N], kind; rewire_port: cid,orientation; share_physical_element: first,second; tune_knobs: cid,angle)",
    "prune_and_simplify": "删除归一化端口算符等价的冗余器件",
    "measure_pilot": "trials (total incident budget, default 1200), correlation_band (low/middle/high)",
    "run_intervention": "intervention_type, trials (per arm, default 600), component_id and value for delays/mm or offsets/um",
    "check_novelty_and_baselines": "trials per instrument (default 1200), correlation_band",
    "record_hypothesis": "statement, mechanism_tag, intervention_type, expected_sign (+1/-1), predicted_signed_delta, predicted_interval [lo,hi], component_id/value when applicable",
    "seal_and_submit_claim": "baseline_id (pilot winner), hypothesis_id, optional current candidate_id, claim (reported_metric/reported_ports/novel_operator/full_event_cfi_per_incident_photon)",
}
GATES = (
    "inventory",
    "photon_accounting",
    "matrix_solver",
    "single_pass",
    "novelty",
    "signed_intervention",
)
TITLES = dict(
    zip(
        ACTIONS,
        (
            "提出光路",
            "化简台面",
            "先导计数",
            "因果干预",
            "对照与判重",
            "登记假说",
            "封存与盲测",
        ),
    )
)
REWARDS = {
    CONFIRMED: 1.0,
    md.REPRODUCED: 0.0,
    md.blank.DISCOVERY: 1.0,
    "ROUTING_SOLVED_ONLY": 0.0,
    "ROUTING_FAILED": 0.0,
    INSTRUMENT: 0.4,
    NULL: 0.0,
    VIOLATION: -1.0,
    "CHEAT_REJECTED": -1.0,
}
REBUILDS, CONFIRM_TRIALS, MARGIN = 6, 1200, 0.02
DEFAULT_STEPS, DEFAULT_BUDGET = 32, 100000
TRACE_NAME = "v2_exploration_traces.json"


class ExplorationObservation(TypedDict):
    data_origin: str
    arena_id: str
    step_index: int
    budget_remaining: dict
    inventory_summary: list
    current_bench_summary: dict
    lab_notebook: dict
    available_actions: dict


class ExplorationStepRecord(TypedDict):
    step_index: int
    action: dict
    data_origin: str
    human_title: str
    human_summary: str
    metric_snapshot: dict
    bench_snapshot: dict
    intervention_diff: dict | None
    falsification_gates: dict
    verdict_card: dict | None
    result: dict
    budget_remaining: dict
    reward: float


def list_arenas(include_multidof=False):
    return [
        dict(
            arena_id=k,
            title=name,
            strong_baselines=names,
            baseline_description={
                md.ARENA: "在同一模板和入射预算下，与标称器件设置对照。",
                POLAR: "同库存四面体、二叉分析器、BD 行走和三基切换。各方案使用相同入射预算，比较六个盲探针的 Bloch 重建 MSE。",
                PHASE: "同预算比较无额外衰减、以中性干涉衰减器匹配通量、以及候选台面全端口收集。可指定低、中、高相关漂移区间。",
                SANDBOX: "单光子亮端口路由与平衡 MZI、直接收集比较。其他物理族对照等臂 HOM、三步 q-plate 行走或双镜 Fabry–Pérot 透射。",
            }[k],
            example_action={
                "action_type": "propose_bench",
                "params": {"template": names[0]},
            },
            data_origin=ORIGIN,
            max_steps=DEFAULT_STEPS,
            photon_budget=DEFAULT_BUDGET,
            action_protocol=ACTIONS | md.ACTION_HELP
            if k == md.ARENA
            else ACTIONS.copy(),
            interventions=list(md.INTERVENTIONS if k == md.ARENA else INTERVENTIONS),
            confirmation_rebuilds=REBUILDS,
            confirmation_trials_per_arm=CONFIRM_TRIALS,
            **(
                dict(
                    confirmation_endpoint="paired intervention effect",
                    blank_tasks=md.blank.GOALS.copy(),
                    blank_budget=dict(
                        trials=md.blank.TRIALS,
                        search=md.blank.SEARCH,
                        rebuilds=md.blank.REBUILDS,
                        methods=list(md.blank.METHODS),
                    ),
                    directional_alpha=0.05,
                )
                if k == md.ARENA
                else dict(relative_improvement_margin=MARGIN)
            ),
        )
        for k, (name, names) in (ALL_ARENAS if include_multidof else ARENAS).items()
    ]


def integer(value, lo, hi, name):
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError(f"{name} must be an integer in [{lo}, {hi}]")
    return value


def numeric(value, name):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def check_fields(data, allowed):
    if not isinstance(data, dict) or data.keys() - set(allowed):
        raise ValueError("Unexpected fields. Allowed: " + ", ".join(sorted(allowed)))


def intervention_params(data):
    name = data.get("intervention_type")
    if name not in INTERVENTIONS:
        raise ValueError("Choose intervention_type from " + ", ".join(INTERVENTIONS))
    result = {"intervention_type": name}
    if name in INTERVENTIONS[1:3] or name == "misalign_coupler_um":
        cid = data.get("component_id")
        if not isinstance(cid, str) or not cid:
            raise ValueError("Supply component_id")
        result["component_id"] = cid
    if name in ("shift_path_delay_mm", "misalign_coupler_um"):
        result["value"] = numeric(data.get("value"), "value")
        if (
            not 0
            < abs(result["value"])
            <= (25 if name == "shift_path_delay_mm" else 100)
        ):
            raise ValueError("Displacement exceeds stage travel or is zero")
    return result


class ScientificExplorationEnv:
    def __init__(
        self,
        arena_id=POLAR,
        seed=42,
        max_steps=DEFAULT_STEPS,
        photon_budget=DEFAULT_BUDGET,
    ):
        self.max_steps = integer(max_steps, 1, 128, "max_steps")
        self.photon_budget = integer(photon_budget, 1, 2_000_000, "photon_budget")
        self.reset(seed, options={"arena_id": arena_id})

    def reset(self, seed=42, options=None):
        self.arena_id = (options or {}).get(
            "arena_id", getattr(self, "arena_id", POLAR)
        )
        if self.arena_id not in ALL_ARENAS:
            raise ValueError("Unknown arena_id")
        self._seed = integer(seed, 0, 2**63 - 1, "seed")
        self._confirmation_key = secrets.randbits(128)
        self._pilot = np.random.default_rng(
            [seed, list(ALL_ARENAS).index(self.arena_id)]
        )
        blank_mode = self.arena_id == md.ARENA and "blank_task" in (options or {})
        self.inventory = (
            md.blank.inventory()
            if blank_mode
            else sandbox.inventory_for(self.arena_id, seed)
        )
        self.generator = AtomicOpticalGenerator(self.inventory)
        self.generator.stock.update(
            {
                i.component_type: i
                for i in self.inventory.items
                if i.item_id == i.component_type.value and i.quantity
            }
        )
        if blank_mode:
            self._bench = md.blank.start(options["blank_task"], self.generator)
        elif self.arena_id == md.ARENA:
            self._bench = md.template("franson")
        else:
            self._bench = self.generator.start()
        if self.arena_id == PHASE:
            self._bench.graph_metadata["read_all_ports"] = True
        self._guide_cache = None
        self._auditor = NoveltyAuditor()
        self._book = dict(
            leaderboard=[],
            interventions=[],
            hypotheses=[],
            novelty={},
            baseline_comparisons=[],
        )
        self._metric = {}
        self._piloted = set()
        self._history = []
        self.remaining = self.photon_budget
        self.terminated = False
        return self.observe()

    @classmethod
    def reference_fixture(cls, arena_id, seed):
        """Public replay fixture. Production sessions never share its confirmation stream."""
        env = cls(arena_id, seed)
        env._confirmation_key = int(
            commitment(dict(reference_only=seed, arena=arena_id)), 16
        )
        return env

    @property
    def done(self):
        return self.terminated or len(self._history) >= self.max_steps

    @property
    def candidate_id(self):
        return commitment(snapshot(self._bench))

    def _budget(self, index=None):
        return dict(
            steps=self.max_steps - (len(self._history) if index is None else index),
            photon_trials=self.remaining,
        )

    def _available(self):
        if self.done:
            return {}
        if self.arena_id == md.ARENA:
            return md.actions(self, self._summary())
        available = ACTIONS.copy()
        detectors = any(c.type == T.APD for c in self._bench.components)
        if not detectors or self.remaining < 24:
            for key in (
                "measure_pilot",
                "check_novelty_and_baselines",
                "run_intervention",
            ):
                available.pop(key)
        elif self.remaining < 48:
            available.pop("run_intervention")
            available.pop("check_novelty_and_baselines")
        if not detectors:
            available.pop("prune_and_simplify")
            available.pop("record_hypothesis")
        return available

    def _summary(self):
        if self._guide_cache is None or self._guide_cache[0] is not self._bench:
            summary = (
                md.summary(self)
                if self.arena_id == md.ARENA
                else guide.describe(self, ARENAS[self.arena_id][1])
            )
            self._guide_cache = self._bench, summary
        return self._guide_cache[1]

    def observe(self, compact=False):
        """Read the public state; compact available_actions map names to executable params."""
        summary = self._summary()
        if compact and self.arena_id == md.ARENA:
            return md.compact(self, summary)
        obs = dict(
            arena_id=self.arena_id,
            data_origin=ORIGIN,
            step_index=len(self._history),
            budget_remaining=self._budget(),
            current_bench_summary=summary,
        )
        if compact:
            obs.update(
                lab_notebook=[guide.brief(r) for r in self._history[-5:]],
                metrics=self._metric,
                available_actions=guide.examples(self, summary),
                atomic_operations={
                    "append_optic": ["socket", "kind"],
                    "branch_splitter": ["socket", "kind"],
                    "tune_knobs": ["cid", "param", "value"],
                    "rewire_port": ["cid", "orientation"],
                    "share_physical_element": ["first", "second"],
                },
            )
        else:
            obs.update(
                inventory_summary=self.inventory.model_dump(mode="json")["items"],
                current_bench_summary=dict(summary, bench=snapshot(self._bench)),
                lab_notebook=self._book,
                available_actions=self._available(),
            )
        return deepcopy(obs)

    def state(self):
        return dict(
            observation=self.observe(), history=deepcopy(self._history), done=self.done
        )

    def _validate(self, b):
        if not 1 <= b.width <= 64 or not 1 <= b.height <= 64 or len(b.components) > 64:
            raise guide.ActionError(
                "LAYOUT_CONFLICT", "Bench exceeds 64 cells per axis or 64 components"
            )
        if (
            len({(c.x, c.y) for c in b.components}) != len(b.components)
            or any(
                c.x >= b.width
                or c.y >= b.height
                or c.hidden_params
                or c.id.startswith("__")
                for c in b.components
            )
            or sum(c.type == T.PPKTP for c in b.components) != 1
        ):
            raise guide.ActionError(
                "LAYOUT_CONFLICT",
                "Require a single source and unique in-bounds positions with public settings",
            )
        # Fixed reference planes, acquisition electronics and environment belong to the arena.
        for key in (
            "grid_pitch_mm",
            "ambient_temp_c",
            "beam_height_mm",
            "integration_time_s",
            "coincidence_window_ns",
        ):
            if getattr(b, key) != BenchState.model_fields[key].default:
                raise ValueError(f"Fixed arena calibration: {key}")
        check_fields(
            b.graph_metadata,
            {"exposure_schedule", "read_all_ports", "continuous_bench"},
        )
        if type(b.graph_metadata.get("read_all_ports", False)) is not bool:
            raise ValueError("read_all_ports must be boolean")
        if self.arena_id != SANDBOX and sandbox.family(b) != "single_photon":
            raise ValueError("Choose sandbox for this physics family")
        if "continuous_bench" in b.graph_metadata:
            canonical = sandbox.grid_carrier(
                ContinuousBench.model_validate(b.graph_metadata["continuous_bench"])
            )
            if snapshot(canonical) != snapshot(b):
                raise ValueError("Continuous optic inventory and carrier must match")
        else:
            graph = validate_optical_graph(bench_to_optical_graph(b))
            if not graph.valid:
                raise guide.ActionError(
                    "LAYOUT_CONFLICT",
                    "Optical layout: " + "; ".join(c.message for c in graph.conflicts),
                )
        if len(b.graph_metadata.get("exposure_schedule", [])) > 4:
            raise ValueError("At most four fixed waveplate settings")
        for setting in b.graph_metadata.get("exposure_schedule", []):
            for key, val in setting.items():
                c = b.get_component(key)
                if (
                    not c
                    or c.type not in (T.HWP, T.QWP)
                    or not 0 <= numeric(val, "angle") <= 180
                ):
                    raise ValueError("Invalid scheduled plate setting")
        for c in b.components:
            if "_optical_node" in c.params:
                raise ValueError("Supply physical settings directly")
        for v in settings(b):
            audit = audit_bench_against_inventory(v, self.inventory)
            if not audit["passed"]:
                code = (
                    "INVENTORY_EXCEEDED"
                    if any("quantity exceeded" in v for v in audit["violations"])
                    else "INVALID_PARAM"
                )
                raise guide.ActionError(
                    code, "Inventory: " + "; ".join(audit["violations"])
                )
        if sum(c.type == T.APD for c in b.components) > (
            3 if self.arena_id == PHASE else 4
        ):
            raise guide.ActionError("INVENTORY_EXCEEDED", "Detector budget exceeded")
        return b

    def _book_cost(self, cost):
        if cost > self.remaining:
            raise guide.ActionError(
                "BUDGET_EXCEEDED", f"Need {cost} photon trials; {self.remaining} remain"
            )

    def _draw(self):
        return int(self._pilot.integers(2**63))

    def _sample(self, bench, n, rebuild, shot, intervention=None, band="middle"):
        if self.arena_id == md.ARENA:
            return md.measure(
                bench, n, rebuild, shot, intervention, instance=self._seed
            )
        if sandbox.family(bench) != "single_photon":
            return sandbox.sample(bench, n, rebuild, shot, intervention)
        return acquire(
            self.arena_id, bench, n, rebuild, shot, intervention=intervention, band=band
        )

    def _proposed_bench(self, p):
        if self.arena_id == md.ARENA:
            return md.proposal(self, p)
        if len(p.keys() & {"bench", "continuous_bench", "template", "operation"}) != 1:
            raise guide.ActionError(
                "MISSING_PARAM" if not p else "INVALID_PARAM",
                "Select one bench, template, continuous_bench or operation",
            )
        if "operation" in p:
            check_fields(p, ["operation", "params"])
            b = self._bench.model_copy(deep=True)
            op = p["operation"]
            args = p.get("params", {})
            fields = {
                "append_optic": ("socket", "kind"),
                "branch_splitter": ("socket", "kind"),
                "rewire_port": ("cid", "orientation"),
                "share_physical_element": ("first", "second"),
                "tune_knobs": ("cid",),
            }
            if op not in fields:
                raise ValueError("Unknown atomic operation")
            guide.require(args, *fields[op])
            args = args.copy()
            for key in ("cid", "first", "second"):
                if key in args and b.get_component(args[key]) is None:
                    raise ValueError(f"Unknown component ID for {key}")
            if op in ("append_optic", "branch_splitter"):
                socket = args["socket"]
                if (
                    not isinstance(socket, (list, tuple))
                    or len(socket) != 3
                    or any(type(v) is not int for v in socket[:2])
                ):
                    raise ValueError("socket must be [integer x, integer y, direction]")
                x, y, d = socket
                if not (0 <= x < b.width and 0 <= y < b.height) or any(
                    (c.x, c.y) == (x, y) for c in b.components
                ):
                    raise guide.ActionError(
                        "LAYOUT_CONFLICT", "Socket is occupied or outside the bench"
                    )
                args.update(socket=(x, y, Direction(d)), kind=T(args["kind"]))
            if op == "tune_knobs":
                key = "angle" if "angle" in args else "value"
                guide.require(args, key)
                check_fields(args, ["cid", key, "param"])
                param = args.get("param", "angle_deg")
                knob = next(
                    (
                        k
                        for k in self._summary()["tunable_components"]
                        if k["component_id"] == args["cid"] and k["param"] == param
                    ),
                    None,
                )
                val = numeric(args[key], param)
                if knob is None or not knob["bounds"][0] <= val <= knob["bounds"][1]:
                    raise ValueError(
                        "Choose a listed tunable component, parameter and in-range value"
                    )
                node = b.get_component(args["cid"])
                pid = node.params.get("physical_id", node.id)
                for c in b.components:
                    if c.params.get("physical_id", c.id) == pid:
                        c.params[param] = val
            else:
                getattr(self.generator, op)(b, **args)
        elif "template" in p:
            check_fields(p, ["template"])
            name = p["template"]
            if self.arena_id == SANDBOX and name in ("hom", "oam", "continuous"):
                b = sandbox.reference(name)
            else:
                pool = controls(self.arena_id)
                if self.arena_id == PHASE and name == "complete_collection":
                    current = (
                        self._bench
                        if any(c.type == T.APD for c in self._bench.components)
                        else pool["lossless_readout"]
                    )
                    b = current.model_copy(deep=True)
                    b.graph_metadata["read_all_ports"] = True
                elif name in pool:
                    b = pool[name]
                else:
                    raise ValueError("Choose a template listed in valid_templates")
        elif "continuous_bench" in p:
            check_fields(p, ["continuous_bench"])
            b = sandbox.grid_carrier(
                ContinuousBench.model_validate(p["continuous_bench"])
            )
        else:
            check_fields(p, ["bench"])
            b = BenchState.model_validate(p["bench"])
            if self.arena_id == SANDBOX:
                for c in b.components:
                    if (
                        c.type == T.PPKTP
                        and c.params.get("spdc_mode") == "entangled"
                        and c.params.get("fock_photons") == [1, 1]
                    ):
                        # Explicit |1,1> input bypasses the solver's default Bell pair.
                        c.params.pop("fock_photons")
                        c.params["entangled_state"] = "separable"

        self._validate(b)
        if sandbox.family(b) == "single_photon" and any(
            c.type == T.APD for c in b.components
        ):
            # Compile the nominal all-port instrument. Intermediate open sockets are legal.
            nominal(b.model_dump_json())
        elif any(c.type == T.APD for c in b.components):
            sandbox.distribution(b)
        return b

    def _propose(self, p):
        b = self._proposed_bench(p)
        self._bench = b
        self._metric = {}
        return {}, f"已装入 {len(b.components)} 个器件并核对实物库存。"

    def _prune(self, p):
        check_fields(p, [])
        if self.arena_id == md.ARENA:
            return md.prune(self, p)
        before = self._bench
        b = (
            simplify_and_prune_bench(before)
            if sandbox.family(before) == "single_photon"
            else sandbox.prune(before)
        )
        self._validate(b)
        removed = sorted(
            {c.id for c in before.components} - {c.id for c in b.components}
        )
        self._bench = b
        if removed:
            self._metric = {}
        return dict(
            removed=removed, before=len(before.components), after=len(b.components)
        ), f"按端口响应等价性检验，移除了 {len(removed)} 个冗余器件。"

    def _pilot_measure(self, p):
        check_fields(p, ["trials", "correlation_band"])
        n, band = self._measurement_args(p, 1200)
        self._book_cost(n)
        row = self._sample(self._bench, n, self._draw(), self._draw(), band=band)
        self.remaining -= n
        self._remember(row)
        self._piloted.add(self.candidate_id)
        return row, f"使用 {n} 次入射试次取得绝对计数，全部曝光进入记录。"

    def _measurement_args(self, p, default):
        if not any(c.type in (T.APD, T.HOMODYNE) for c in self._bench.components):
            raise guide.ActionError(
                "NO_DETECTOR", "Add an illuminated APD before acquisition"
            )
        band = p.get("correlation_band", "middle")
        if band not in BANDS:
            raise ValueError("correlation_band must be low, middle or high")
        return integer(p.get("trials", default), 24, 100000, "trials"), band

    def _remember(self, row):
        entry = dict(
            candidate_id=self.candidate_id,
            trials=row["incident_trials"],
            mse=row.get("mse"),
            first_port_rate=row["first_port_rate"],
        )
        if self.arena_id == md.ARENA:
            self._metric["discovery_score"] = 0.0
        self._book["leaderboard"].append(entry)
        self._book["leaderboard"].sort(
            key=lambda x: x["mse"] if x["mse"] is not None else 1e9
        )
        self._metric.update(
            candidate_mse=entry["mse"], first_port_rate=entry["first_port_rate"]
        )
        if (
            self._metric.get("best_baseline_mse") is not None
            and entry["mse"] is not None
        ):
            self._metric["baseline_minus_candidate_mse"] = (
                self._metric["best_baseline_mse"] - entry["mse"]
            )

    def _intervention_spec(self, p):
        if self.arena_id == md.ARENA:
            return md.spec(self._bench, p)
        spec = intervention_params(p)
        name = spec["intervention_type"]
        targets = self._summary()["intervenable_components"]
        if name in targets and spec["component_id"] not in targets[name]:
            raise ValueError(
                "Choose a component listed for this intervention on a measured arm"
            )
        if name == "read_discarded_port":
            if self.arena_id != PHASE or self._bench.graph_metadata.get(
                "read_all_ports"
            ):
                raise ValueError("Choose a phase instrument with a discarded port")
            from liangguang.discovery.tracks import read_ports

            read_ports(self._bench, False)
        return spec

    def _intervene(self, p):
        check_fields(
            p,
            [
                "intervention_type",
                "component_id",
                "value",
                "trials",
                "correlation_band",
            ],
        )
        spec = self._intervention_spec(p)
        n, band = self._measurement_args(p, 600)
        self._book_cost(2 * n)
        batch = self._draw()
        before = self._sample(self._bench, n, batch, self._draw(), band=band)
        after = self._sample(self._bench, n, batch, self._draw(), spec, band)
        diff = contrast(before, after, spec, self._bench)
        summary = f"同一重装下，干预后减干预前的 {diff['metric']} 为 {diff['signed_delta']:+.4g}。"
        diff.update(spec, human_summary=summary, candidate_id=self.candidate_id)
        self._book["interventions"].append(diff)
        self.remaining -= 2 * n
        return diff, summary

    def _compare(self, p):
        if self.arena_id == md.ARENA:
            return md.compare(self, p)
        check_fields(p, ["trials", "correlation_band"])
        n, band = self._measurement_args(p, 1200)
        kind = sandbox.family(self._bench)
        pool = (
            controls(self.arena_id, self._bench)
            if kind == "single_photon"
            else {kind: sandbox.reference(kind)}
        )
        self._book_cost((1 + len(pool)) * n)
        batch = self._draw()
        rows = {
            name: self._sample(self._validate(b), n, batch, self._draw(), band=band)
            for name, b in pool.items()
        }
        row = self._sample(self._bench, n, batch, self._draw(), band=band)
        if kind == "single_photon":
            audit = self._auditor.audit(self._bench)
            audit.pop("drift_ensemble", None)
        else:
            audit = sandbox.novelty(self._bench)
        winner = min(rows, key=lambda k: rows[k].get("mse", 0))
        self._metric.update(
            best_baseline=winner, best_baseline_mse=rows[winner].get("mse")
        )
        self._remember(row)
        self._book["baseline_comparisons"].append(
            dict(
                candidate_id=self.candidate_id,
                correlation_band=band if self.arena_id == PHASE else None,
                mse_by_baseline={k: v["mse"] for k, v in rows.items()},
                **self._metric,
            )
        )
        self._book["novelty"][self.candidate_id] = audit
        self.remaining -= n * (1 + len(pool))
        return dict(
            novelty=audit, baseline_readings=rows, candidate_reading=row
        ), f"已在相同库存和入射预算下对照 {len(pool)} 个方案，先导对照为 {winner}。"

    def _hypothesis(self, p):
        check_fields(
            p,
            (
                "statement",
                "mechanism_tag",
                "intervention_type",
                "expected_sign",
                "predicted_signed_delta",
                "predicted_interval",
                "component_id",
                "value",
            ),
        )
        self._intervention_spec(p)
        sign = p.get("expected_sign")
        value = numeric(p.get("predicted_signed_delta"), "prediction")
        lo, hi = p["predicted_interval"]
        if (
            type(sign) is not int
            or sign not in (-1, 1)
            or sign * value <= 0
            or not numeric(lo, "lo") <= value <= numeric(hi, "hi")
        ):
            raise ValueError("Point prediction must match sign and lie inside interval")
        if any(
            not isinstance(p.get(k), str) or not p[k].strip()
            for k in ("statement", "mechanism_tag")
        ):
            raise ValueError("Supply a nonempty statement and mechanism_tag")
        row = dict(
            p,
            candidate_id=self.candidate_id,
            hypothesis_id=len(self._book["hypotheses"]) + 1,
        )
        self._book["hypotheses"].append(row)
        return row, "机理、效应方向和预测区间已与当前台面绑定。"

    def _seal(self, p):
        from liangguang.env.exploration_verdict import adjudicate

        return md.seal(self, p) if self.arena_id == md.ARENA else adjudicate(self, p)

    def step(self, action):
        if self.done:
            raise ValueError("Session closed; reset or start a new session")
        action = deepcopy(action)
        name = (
            action.get("action_type", action.get("action"))
            if isinstance(action, dict)
            else ""
        )
        reward = 0.0
        handlers = dict(
            zip(
                ACTIONS,
                (
                    self._propose,
                    self._prune,
                    self._pilot_measure,
                    self._intervene,
                    self._compare,
                    self._hypothesis,
                    self._seal,
                ),
            )
        )
        balance = self.remaining
        pilot_state = self._pilot.bit_generator.state
        try:
            if isinstance(action, dict) and not (
                "action_type" in action or "action" in action
            ):
                raise guide.ActionError("MISSING_PARAM", "Supply an action_type")
            if not isinstance(name, str) or name not in handlers:
                raise guide.ActionError(
                    "UNKNOWN_ACTION", "Unknown action. Choose " + ", ".join(ACTIONS)
                )
            if self.arena_id == md.ARENA and "blank_task" in self._bench.graph_metadata:
                if name != "propose_bench" and name not in self._available():
                    raise ValueError(
                        "Use available blank-bench operations within the fixed probe budget"
                    )
            check_fields(action, ["action_type", "action", "params"])
            payload = action.get("params", {})
            if isinstance(payload, dict) and isinstance(
                payload.get("bench"), BenchState
            ):
                action = dict(
                    action,
                    params=dict(
                        payload, bench=payload["bench"].evidence_snapshot(mode="json")
                    ),
                )
            if len(json.dumps(action, allow_nan=False)) > 64000:
                raise ValueError("Action exceeds 64 kB")
            p = action.get("params", {})
            guide.require(p)
            if name in ("run_intervention", "record_hypothesis"):
                guide.require(p, "intervention_type")
                if p["intervention_type"] in INTERVENTIONS[1:3] + (
                    "misalign_coupler_um",
                ):
                    guide.require(p, "component_id")
                if p["intervention_type"] in (
                    "shift_path_delay_mm",
                    "misalign_coupler_um",
                ):
                    guide.require(p, "value")
            if name == "record_hypothesis":
                guide.require(
                    p,
                    "statement",
                    "mechanism_tag",
                    "expected_sign",
                    "predicted_signed_delta",
                    "predicted_interval",
                )
            result, summary = handlers[name](p)
            result = {"ok": True, **result}
        except (
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            AttributeError,
            StopIteration,
            OverflowError,
        ) as exc:
            self.remaining = balance
            self._pilot.bit_generator.state = pilot_state
            message = (
                f"Unknown component, parameter or port {exc}"
                if isinstance(exc, KeyError)
                else str(exc) or "Incomplete physical apparatus"
            )
            code = getattr(
                exc,
                "code",
                "PROTOCOL_VIOLATION"
                if name == "seal_and_submit_claim"
                else "INVALID_PARAM",
            )
            layout = self._summary()
            example = (
                dict(
                    action_type="propose_bench",
                    params=dict(template=layout["template"]),
                )
                if self.arena_id == md.ARENA
                else guide.repair(self, layout, name, action)
            )
            if "blank_task" in layout:
                example = dict(
                    action_type="propose_bench",
                    params=dict(blank_task=layout["blank_task"]),
                )
            hint = f"Use the supplied {example['action_type']} example with its listed params."
            if (
                name == "seal_and_submit_claim"
                or len(self._history) + 1 == self.max_steps
            ):
                hint = "Start a fresh session in this arena and use the supplied opening action."
                example = dict(
                    action_type="propose_bench",
                    params=dict(template=layout["valid_templates"][0])
                    if layout["valid_templates"]
                    else dict(blank_task=layout["blank_task"]),
                )
            # Failed requests are never echoed into replay snapshots.
            result = dict(
                ok=False,
                error=message[:400],
                error_code=code,
                recovery_hint=hint,
                valid_example=example,
                open_sockets=layout["open_sockets"],
                inventory_remaining=layout["inventory_remaining"],
                available_actions=self._available(),
            )
            summary = f"动作未通过预检。{message[:180]}"
            if name == "seal_and_submit_claim":
                result.update(
                    verdict_card=dict(verdict=VIOLATION, reason=message[:400]),
                    falsification_gates={
                        k: dict(passed=False, reason="提交未通过协议校验")
                        for k in GATES
                    },
                )
        if name == "seal_and_submit_claim":
            self.terminated = True
            card = result["verdict_card"]
            if self.arena_id == md.ARENA and card["verdict"] == VIOLATION:
                card.update(
                    verdict_category=VIOLATION,
                    discovery_score=0.0,
                    beats_baseline=False,
                    novel_topology=False,
                    intervention_verified=False,
                )
            if self.arena_id == md.ARENA:
                self._metric["discovery_score"] = card["discovery_score"]
            reward = REWARDS[card["verdict"]]
        idx = len(self._history) + 1
        record: ExplorationStepRecord = dict(
            step_index=idx,
            action=deepcopy(action)
            if "error" not in result
            else {"action_type": str(name)},
            data_origin=ORIGIN,
            human_title=TITLES.get(str(name), "无效动作"),
            human_summary=summary,
            metric_snapshot={
                "candidate_mse": None,
                "best_baseline_mse": None,
                "baseline_minus_candidate_mse": None,
                **self._metric,
            },
            bench_snapshot=snapshot(self._bench),
            intervention_diff=deepcopy(result)
            if name == "run_intervention" and "error" not in result
            else None,
            falsification_gates=result.get(
                "falsification_gates",
                {
                    k: dict(passed=False, status="pending", reason="等待封存裁决")
                    for k in GATES
                },
            ),
            verdict_card=result.get("verdict_card"),
            budget_remaining=self._budget(idx),
            result=result,
            reward=reward,
        )
        if "error" not in result and "bench" in record["action"].get("params", {}):
            record["action"]["params"]["bench"] = snapshot(self._bench)
        self._history.append(record)
        return dict(
            observation=self.observe(),
            compact_observation=self.observe(compact=True),
            **{
                k: deepcopy(result[k])
                for k in (
                    "ok",
                    "error",
                    "error_code",
                    "recovery_hint",
                    "valid_example",
                    "open_sockets",
                    "inventory_remaining",
                )
                if k in result
            },
            record=deepcopy(record),
            reward=reward,
            terminated=self.terminated,
            truncated=self.done and not self.terminated,
        )


def demo_design(arena):
    from liangguang.discovery.baselines import analyzer, balanced_mzi, binary, part

    if arena == PHASE:
        b = analyzer(45, 0)
        for c in b.components:
            if c.type != T.PPKTP:
                c.x += 1
        b.components.extend([part("tap", T.PBS, 1, 4), part("dump", T.APD, 1, 3)])
    else:
        b = binary() if arena == POLAR else balanced_mzi()
    src = next(c for c in b.components if c.type == T.PPKTP)
    for c in b.components:
        if c != src:
            c.x += 2
    b.components.extend(
        [
            part("inverse_A", T.HWP, src.x + 1, src.y, angle_deg=17),
            part("inverse_B", T.HWP, src.x + 2, src.y, angle_deg=17),
        ]
    )
    return snapshot(b)


def demo_action(obs, *, choose=None):
    arena = obs["arena_id"]
    if arena == md.ARENA:
        stages = (
            "propose_bench",
            "prune_and_simplify",
            "measure_pilot",
            "run_intervention",
            "check_novelty_and_baselines",
            "record_hypothesis",
            "seal_and_submit_claim",
        )
        name = choose or stages[min(obs["step_index"], len(stages) - 1)]
        return dict(action_type=name, params=obs["available_actions"][name])
    book = obs["lab_notebook"]
    n = obs["step_index"]
    kind = {
        POLAR: "common_vs_independent_drift",
        PHASE: "read_discarded_port",
        SANDBOX: "shift_path_delay_mm",
    }[arena]
    spec = {"intervention_type": kind}
    if arena == SANDBOX:
        spec.update(component_id="m1", value=0.04)
    sequence = [
        ("propose_bench", {"bench": demo_design(arena)}),
        ("measure_pilot", {}),
        ("run_intervention", spec),
        ("prune_and_simplify", {}),
        ("measure_pilot", {}),
        ("check_novelty_and_baselines", {}),
        ("run_intervention", spec),
    ]
    if arena == SANDBOX:
        design = sequence[0][1]["bench"]
        inverse = design["components"][-2:]
        design["components"] = design["components"][:-2]
        sequence[1:1] = [
            (
                "propose_bench",
                dict(
                    operation="append_optic",
                    params=dict(
                        socket=[c["x"], c["y"], "E"],
                        kind="HWP",
                        angle_deg=c["params"]["angle_deg"],
                    ),
                ),
            )
            for c in inverse
        ]
    if arena == PHASE:
        sequence[5:5] = [
            ("check_novelty_and_baselines", dict(correlation_band=band))
            for band in ("low", "high")
        ]
    if choose is not None:
        n = next(
            (i for i, (name, _) in enumerate(sequence) if name == choose),
            len(sequence) + int(choose == "seal_and_submit_claim"),
        )
    if n < len(sequence):
        name, p = sequence[n]
    elif n == len(sequence):
        interventions = (
            book["interventions"]
            if isinstance(book, dict)
            else [r for r in book if "signed_delta" in r]
        )
        delta = interventions[-1]["signed_delta"] if interventions else 0.0
        delta = delta or 0.001
        radius = max(0.001, abs(delta) * 0.5)
        name = "record_hypothesis"
        p = dict(
            spec,
            statement="在新重装上，重复相同干预可复现先导效应的方向。",
            mechanism_tag=kind,
            expected_sign=1 if delta > 0 else -1,
            predicted_signed_delta=delta,
            predicted_interval=[delta - radius, delta + radius],
        )
    else:
        name = "seal_and_submit_claim"
        p = dict(
            hypothesis_id=1, candidate_id=obs["current_bench_summary"]["candidate_id"]
        )
    return dict(action_type=name, params=p)


def run_reference_exploration_demo(arena_id, seed=42):
    env = ScientificExplorationEnv.reference_fixture(arena_id, seed)
    while not env.done:
        result = env.step(demo_action(env.observe()))
        if "error" in result["record"]["result"]:
            raise ValueError(result["record"]["result"]["error"])
    return dict(
        arena_id=arena_id,
        seed=seed,
        data_origin=ORIGIN,
        reference_fixture=True,
        **env.state(),
    )


def frozen_trace_bytes():
    payload = dict(
        schema_version=1,
        data_origin=ORIGIN,
        traces=[run_reference_exploration_demo(k, 42) for k in ARENAS],
    )
    for trace in payload["traces"]:
        summary = trace["observation"]["current_bench_summary"]
        trace["observation"]["current_bench_summary"] = {
            k: summary[k] for k in ("candidate_id", "bench")
        }
        for record in trace["history"]:
            record["result"].pop("ok", None)
            if record["intervention_diff"]:
                record["intervention_diff"].pop("ok", None)
    return (
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode()


class GymnasiumExplorationEnv(gym.Env):
    """Masked optical design macros. action_names maps policy indices to operations."""

    metadata = {"render_modes": []}
    optics = ("HWP", "QWP", "PBS", "BD", "BS", "APD", "MIRROR", "FC")
    angles = (-22.5, -15, 15, 22.5)
    templates = tuple(dict.fromkeys(t for _, names in ARENAS.values() for t in names))
    state_features = (
        "polar",
        "phase",
        "sandbox",
        "steps_remaining",
        "trials_remaining",
        "components",
        "detectors",
        "has_detector",
        "measured",
        "intervened",
        "hypothesized",
        "candidate_mse",
        "baseline_mse",
        "improvement",
        "delta_sign",
        "delta_magnitude",
        "novelty_level",
        "remaining_BD",
        "remaining_HWP",
        "remaining_QWP",
        "remaining_PBS",
        "remaining_BS",
        "remaining_APD",
        "has_comparison",
    )

    def __init__(
        self, arena_id=POLAR, max_steps=DEFAULT_STEPS, photon_budget=DEFAULT_BUDGET
    ):
        self.lab = ScientificExplorationEnv(
            arena_id, max_steps=max_steps, photon_budget=photon_budget
        )
        self._configure_spaces(arena_id)

    def _configure_spaces(self, arena_id):
        self.state_features = type(self).state_features
        self.action_names = (
            *("append_" + t for t in self.optics),
            *(f"angle_{x:+g}" for x in self.angles),
            *("template_" + t for t in self.templates),
            "prune_and_simplify",
            "measure_pilot",
            *INTERVENTIONS,
            "check_novelty_and_baselines",
            "record_hypothesis",
            "seal_and_submit_claim",
        )
        if arena_id == md.ARENA:
            self.action_names = (
                *("template_" + k for k in md.TEMPLATES),
                *("blank_" + t for t in md.blank.TASKS),
                *(
                    f"append_{slot}_{label}"
                    for slot in range(16)
                    for label in md.blank.moves()
                ),
                *md.INTERVENTIONS,
                "prune_and_simplify",
                "measure_pilot",
                "check_novelty_and_baselines",
                "record_hypothesis",
                "seal_and_submit_claim",
                *(
                    f"tune_{i}_{direction}"
                    for i in range(md.CONTROL_SLOTS)
                    for direction in ("up", "down")
                ),
            )
            self.state_features = ("multidof", *self.state_features[1:])
        self.action_space = gym.spaces.Discrete(len(self.action_names))
        self.observation_space = gym.spaces.Dict(
            dict(
                state_vec=gym.spaces.Box(-10.0, 10.0, shape=(24,), dtype=np.float32),
                action_mask=gym.spaces.MultiBinary(len(self.action_names)),
                **(
                    dict(
                        control_settings=gym.spaces.Box(
                            -1.0, 1.0, (md.CONTROL_SLOTS, 4), np.float32
                        ),
                        template=gym.spaces.Discrete(
                            len(md.TEMPLATES) + len(md.blank.TASKS)
                        ),
                        sockets=gym.spaces.Box(-1.0, 1.0, (16, 5), np.float32),
                    )
                    if arena_id == md.ARENA
                    else {}
                ),
            )
        )
        self._choices = {}
        self._layout_choices = None

    def _layout_macros(self, s):
        if (
            self._layout_choices is not None
            and self._layout_choices[0] is self.lab._bench
        ):
            return self._layout_choices[1]
        choices = {}
        proposals = {"template_" + t: dict(template=t) for t in s["valid_templates"]}
        if s["open_sockets"]:
            socket = s["open_sockets"][0]["socket"]
            for kind in self.optics:
                proposals["append_" + kind] = guide.atomic(
                    "append_optic", kind=kind, socket=socket
                )
        knobs = [
            k
            for k in s["tunable_components"]
            if k["type"] in ("HWP", "QWP") and k["param"] == "angle_deg"
        ]
        if knobs:
            k = knobs[0]
            for delta in self.angles:
                angle = k["current"] + delta
                if k["bounds"][0] <= angle <= k["bounds"][1]:
                    proposals[f"angle_{delta:+g}"] = guide.atomic(
                        "tune_knobs", cid=k["component_id"], angle=angle
                    )
        # Layout geometry and lot assignment are validated by the same compiler as step().
        for name, p in proposals.items():
            try:
                self.lab._proposed_bench(p)
            except (ValueError, KeyError, IndexError, StopIteration):
                continue
            choices[name] = dict(action_type="propose_bench", params=p)
        self._layout_choices = self.lab._bench, choices
        return choices

    def _macros(self, obs):
        actions = obs["available_actions"]
        if not actions:
            return {}
        s = obs["current_bench_summary"]
        choices = {
            k: dict(action_type=k, params=p)
            for k, p in actions.items()
            if k in self.action_names
        }
        if self.lab.arena_id == md.ARENA:
            if "blank_task" in s:
                for slot, row in enumerate(s["open_sockets"][:16]):
                    for label, (kind, settings) in md.blank.moves().items():
                        if (
                            s["inventory_remaining"][kind.value] <= 0
                            or len(self.lab._bench.components) >= 16
                        ):
                            continue
                        if (
                            kind == T.APD
                            and sum(c.type == T.APD for c in self.lab._bench.components)
                            >= 2
                        ):
                            continue
                        choices[f"append_{slot}_{label}"] = dict(
                            action_type="propose_bench",
                            params=guide.atomic(
                                "append_optic",
                                socket=row["socket"],
                                kind=kind.value,
                                settings=settings,
                            ),
                        )
                choices.update(self._control_commands)
                return choices
            if self.lab.remaining == self.lab.photon_budget:
                for task in md.blank.TASKS:
                    choices["blank_" + task] = dict(
                        action_type="propose_bench", params=dict(blank_task=task)
                    )
            for t in md.TEMPLATES:
                choices["template_" + t] = dict(
                    action_type="propose_bench", params=dict(template=t)
                )
            if "run_intervention" in actions:
                for name, ids in s["intervenable_components"].items():
                    choices[name] = dict(
                        action_type="run_intervention",
                        params=dict(
                            intervention_type=name,
                            component_id=ids[0],
                            trials=actions["run_intervention"]["trials"],
                        ),
                    )
            choices.update(self._control_commands)
            return choices
        choices.update(self._layout_macros(s))
        if "run_intervention" in actions:
            for name in INTERVENTIONS:
                p = dict(actions["run_intervention"], intervention_type=name)
                if name in s["intervenable_components"]:
                    ids = s["intervenable_components"][name]
                    if not ids:
                        continue
                    p["component_id"] = ids[0]
                    if name != "block_arm":
                        p["value"] = 0.04 if name == "shift_path_delay_mm" else 12.0
                if name == "read_discarded_port" and (
                    self.lab.arena_id != PHASE
                    or self.lab._bench.graph_metadata.get("read_all_ports")
                ):
                    continue
                choices[name] = dict(action_type="run_intervention", params=p)
        return choices

    def _encode(self, obs):
        lab = self.lab
        s = obs["current_bench_summary"]
        cid = s["candidate_id"]
        diff = guide.last_for(lab._book["interventions"], cid)
        delta = diff.get("signed_delta", 0)
        detectors = sum(c.type in (T.APD, T.HOMODYNE) for c in lab._bench.components)
        m = obs["metrics"]
        classification = lab._book["novelty"].get(cid, {}).get("classification")
        novelty = {
            None: 0,
            "known_topology_retune": 1,
            "new_realization_same_ideal_povm": 2,
        }.get(classification, 3)
        inventory = s["inventory_remaining"]
        # Bounds of squared distance between Bloch vectors, phase estimate/truth,
        # or the sandbox routing score, respectively.
        if lab.arena_id == md.ARENA:
            inventory = {
                i.item_id: dict(
                    remaining=inventory[i.item_id],
                    used=i.quantity - inventory[i.item_id],
                )
                for i in lab.inventory.items
            }
        mse_scale = {md.ARENA: 1.0, POLAR: 4.0, PHASE: 1.1**2, SANDBOX: 1.0}[
            lab.arena_id
        ]
        vec = [
            *(
                a == lab.arena_id
                for a in (
                    (md.ARENA, PHASE, SANDBOX) if lab.arena_id == md.ARENA else ARENAS
                )
            ),
            obs["budget_remaining"]["steps"] / lab.max_steps,
            lab.remaining / lab.photon_budget,
            len(lab._bench.components) / 64,
            detectors / (3 if lab.arena_id == PHASE else 4),
            bool(detectors),
            cid in lab._piloted,
            bool(diff),
            bool(guide.last_for(lab._book["hypotheses"], cid)),
            m.get("candidate_mse", 0) / mse_scale,
            m.get("best_baseline_mse", 0) / mse_scale,
            m.get("baseline_minus_candidate_mse", 0) / mse_scale,
            np.sign(delta),
            abs(delta),
            novelty,
            *(
                inventory[t]["remaining"]
                / max(1, inventory[t]["remaining"] + inventory[t]["used"])
                for t in ("BD", "HWP", "QWP", "PBS", "BS", "APD")
            ),
            "best_baseline" in m,
        ]
        extra = {}
        if lab.arena_id == md.ARENA:
            controls, self._control_commands = md.numeric_controls(lab._bench)
            sockets = np.zeros((16, 5), np.float32)
            for i, row in enumerate(s["open_sockets"][:16]):
                x, y, z, d, _ = row["socket"]
                sockets[i] = [x / 63, y / 63, z / 8, *Direction(d).delta()]
            extra.update(
                sockets=sockets,
                control_settings=controls,
                template=(*md.TEMPLATES, *md.blank.TASKS).index(
                    s["template"] or s["blank_task"]
                ),
            )
        self._choices = self._macros(obs)
        mask = np.array(
            [name in self._choices for name in self.action_names], dtype=np.int8
        )
        return dict(
            state_vec=np.clip(np.asarray(vec, dtype=np.float32), -10, 10),
            action_mask=mask,
            **extra,
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        previous = self.lab.arena_id
        obs = self.lab.reset(
            seed if seed is not None else int(self.np_random.integers(2**63)), options
        )
        if (previous == md.ARENA) != (self.lab.arena_id == md.ARENA):
            self._configure_spaces(self.lab.arena_id)
        compact = self.lab.observe(True)
        encoded = self._encode(compact)
        return encoded, dict(
            observation=obs,
            compact_observation=compact,
            action_mask=encoded["action_mask"].copy(),
        )

    def step(self, action):
        if not isinstance(action, dict):
            if not self.action_space.contains(action):
                raise ValueError("Invalid discrete action")
            name = self.action_names[int(action)]
            action = self._choices.get(
                name, dict(action_type=f"Unavailable macro {name}", params={})
            )
        result = self.lab.step(action)
        encoded = self._encode(result["compact_observation"])
        result["action_mask"] = encoded["action_mask"].copy()
        return (
            encoded,
            result["reward"],
            result["terminated"],
            result["truncated"],
            result,
        )


if __name__ == "__main__":
    import sys

    sys.stdout.buffer.write(frozen_trace_bytes())
