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
    modified,
    nominal,
    snapshot,
)
from liangguang.env import exploration_sandbox as sandbox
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
    SANDBOX: ("开放多物理光学台", ["balanced_mzi", "direct_collection", "hom", "oam", "continuous"]),
}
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


def list_arenas():
    return [
        dict(
            arena_id=k,
            title=name,
            strong_baselines=names,
            baseline_description={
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
            action_protocol=ACTIONS.copy(),
            interventions=list(INTERVENTIONS),
            confirmation_rebuilds=REBUILDS,
            confirmation_trials_per_arm=CONFIRM_TRIALS,
            relative_improvement_margin=MARGIN,
        )
        for k, (name, names) in ARENAS.items()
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
        if self.arena_id not in ARENAS:
            raise ValueError("Unknown arena_id")
        self._seed = integer(seed, 0, 2**63 - 1, "seed")
        self._confirmation_key = secrets.randbits(128)
        self._pilot = np.random.default_rng([seed, list(ARENAS).index(self.arena_id)])
        self.inventory = sandbox.inventory_for(self.arena_id, seed)
        self.generator = AtomicOpticalGenerator(self.inventory)
        self.generator.stock.update(
            {
                i.component_type: i
                for i in self.inventory.items
                if i.item_id == i.component_type.value and i.quantity
            }
        )
        self._bench = self.generator.start()
        self._auditor = NoveltyAuditor()
        self._book = dict(
            leaderboard=[],
            interventions=[],
            hypotheses=[],
            novelty={},
            baseline_comparisons=[],
        )
        self._metric = {}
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

    def observe(self) -> ExplorationObservation:
        return deepcopy(
            dict(
                arena_id=self.arena_id,
                data_origin=ORIGIN,
                step_index=len(self._history),
                budget_remaining=self._budget(),
                inventory_summary=self.inventory.model_dump(mode="json")["items"],
                current_bench_summary=dict(
                    candidate_id=self.candidate_id, bench=snapshot(self._bench)
                ),
                lab_notebook=self._book,
                available_actions=self._available(),
            )
        )

    def state(self):
        return dict(
            observation=self.observe(), history=deepcopy(self._history), done=self.done
        )

    def _validate(self, b):
        if not 1 <= b.width <= 64 or not 1 <= b.height <= 64 or len(b.components) > 64:
            raise ValueError("Bench exceeds 64 cells per axis or 64 components")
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
            raise ValueError(
                "Require a single source and unique in-bounds positions with public settings"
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
                raise ValueError(
                    "Optical layout: " + "; ".join(c.message for c in graph.conflicts)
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
                raise ValueError("Inventory: " + "; ".join(audit["violations"]))
        if sum(c.type == T.APD for c in b.components) > (
            3 if self.arena_id == PHASE else 4
        ):
            raise ValueError("Detector budget exceeded")
        return b

    def _book_cost(self, cost):
        if cost > self.remaining:
            raise ValueError(f"Need {cost} photon trials; {self.remaining} remain")

    def _draw(self):
        return int(self._pilot.integers(2**63))

    def _sample(self, bench, n, rebuild, shot, intervention=None, band="middle"):
        if sandbox.family(bench) != "single_photon":
            return sandbox.sample(bench, n, rebuild, shot, intervention)
        return acquire(
            self.arena_id, bench, n, rebuild, shot, intervention=intervention, band=band
        )

    def _propose(self, p):
        if len(p.keys() & {"bench", "continuous_bench", "template", "operation"}) != 1:
            raise ValueError(
                "Select one bench, template, continuous_bench or operation"
            )
        if "operation" in p:
            check_fields(p, ["operation", "params"])
            b = self._bench.model_copy(deep=True)
            op = p["operation"]
            args = dict(p.get("params", {}))
            if op not in (
                "append_optic",
                "branch_splitter",
                "rewire_port",
                "share_physical_element",
                "tune_knobs",
            ):
                raise ValueError("Unknown atomic operation")
            if op in ("append_optic", "branch_splitter"):
                x, y, d = args["socket"]
                args.update(socket=(x, y, Direction(d)), kind=T(args["kind"]))
            getattr(self.generator, op)(b, **args)
        elif "template" in p:
            check_fields(p, ["template"])
            name = p["template"]
            if self.arena_id == SANDBOX and name in ("hom", "oam", "continuous"):
                b = sandbox.reference(name)
            else:
                b = controls(self.arena_id)[name]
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
        self._bench = b
        self._metric = {}
        return {}, f"已装入 {len(b.components)} 个器件并核对实物库存。"

    def _prune(self, p):
        check_fields(p, [])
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
        return row, f"使用 {n} 次入射试次取得绝对计数，全部曝光进入记录。"

    def _measurement_args(self, p, default):
        if not any(c.type == T.APD for c in self._bench.components):
            raise ValueError("Add an illuminated APD before acquisition")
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
        spec = intervention_params(p)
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
        spec = intervention_params(p)
        if sandbox.family(self._bench) == "single_photon":
            modified(self._bench, spec)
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

        return adjudicate(self, p)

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
        try:
            if not isinstance(name, str) or name not in handlers:
                raise ValueError("Unknown action. Choose " + ", ".join(ACTIONS))
            check_fields(action, ["action_type", "action", "params"])
            payload = action.get("params", {})
            if isinstance(payload, dict) and isinstance(
                payload.get("bench"), BenchState
            ):
                action = dict(
                    action,
                    params=dict(
                        payload, bench=payload["bench"].model_dump(mode="json")
                    ),
                )
            if len(json.dumps(action, allow_nan=False)) > 64000:
                raise ValueError("Action exceeds 64 kB")
            p = action.get("params", {})
            result, summary = handlers[name](p)
        except (
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            AttributeError,
            StopIteration,
            OverflowError,
        ) as exc:
            message = str(exc) or "Incomplete physical apparatus"
            # Failed requests are never echoed into replay snapshots.
            result = dict(error=message[:400], available_actions=self._available())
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
            reward = REWARDS[result["verdict_card"]["verdict"]]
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
        delta = (
            book["interventions"][-1]["signed_delta"] if book["interventions"] else 0.0
        )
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
    """Discrete action templates with a compact budget observation; full JSON in info."""

    metadata = {"render_modes": []}

    def __init__(
        self, arena_id=POLAR, max_steps=DEFAULT_STEPS, photon_budget=DEFAULT_BUDGET
    ):
        self.lab = ScientificExplorationEnv(
            arena_id, max_steps=max_steps, photon_budget=photon_budget
        )
        self.action_space = gym.spaces.Discrete(len(ACTIONS))
        self.observation_space = gym.spaces.MultiDiscrete(
            [len(ARENAS), max_steps + 1, photon_budget + 1, 65]
        )

    def _compact(self, obs):
        return np.array(
            [
                list(ARENAS).index(obs["arena_id"]),
                obs["budget_remaining"]["steps"],
                obs["budget_remaining"]["photon_trials"],
                len(obs["current_bench_summary"]["bench"]["components"]),
            ],
            dtype=np.int64,
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        obs = self.lab.reset(
            seed if seed is not None else int(self.np_random.integers(2**63)), options
        )
        return self._compact(obs), {"observation": obs}

    def step(self, action):
        if not isinstance(action, dict):
            if not self.action_space.contains(action):
                raise ValueError("Invalid discrete action")
            name = list(ACTIONS)[int(action)]
            obs = self.lab.observe()
            action = demo_action(obs, choose=name)
        result = self.lab.step(action)
        return (
            self._compact(result["observation"]),
            result["reward"],
            result["terminated"],
            result["truncated"],
            result,
        )


if __name__ == "__main__":
    import sys

    sys.stdout.buffer.write(frozen_trace_bytes())
