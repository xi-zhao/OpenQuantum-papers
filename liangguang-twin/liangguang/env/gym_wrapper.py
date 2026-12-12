"""Standard Farama Gymnasium wrapper and high-concurrency parallel rollout pool."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import sys
from typing import Any, Callable, Literal

import numpy as np

import gymnasium as gym
from gymnasium import spaces

from liangguang.core.catalog import COMPONENT_CATALOG
from liangguang.core.types import TaskTier, Action, ActionType, ComponentType, EpisodeTrajectory
from liangguang.core.optical_graph import bench_to_optical_graph
from liangguang.env.exploration import (
    GymnasiumExplorationEnv as GymnasiumExplorationEnv,
)
from liangguang.env.environment import LiangGuangEnv, compact_observation


class JSONTextSpace(gym.Space[str]):
    """Bounded Unicode JSON documents with seeded samples and lossless batching."""

    def __init__(self, max_length: int, seed=None):
        if max_length < 1:
            raise ValueError("max_length must be positive")
        super().__init__(shape=(), dtype=str, seed=seed)
        self.max_length = max_length

    def contains(self, x):
        if not isinstance(x, str) or len(x) > self.max_length:
            return False
        try:
            json.loads(x, parse_constant=self._invalid_constant)
        except (ValueError, RecursionError):
            return False
        return True

    @staticmethod
    def _invalid_constant(value):
        raise ValueError(value)

    def sample(self, mask=None, probability=None):
        if mask is not None or probability is not None:
            raise ValueError("JSONTextSpace does not support masked sampling")
        choices = ['{"action_type":"measure_counts"}', '{"action_type":"submit_solution"}']
        choices = [s for s in choices if len(s) <= self.max_length] or ["0"]
        return choices[int(self.np_random.integers(len(choices)))]

    def to_jsonable(self, sample_n):
        return list(sample_n)

    def from_jsonable(self, sample_n):
        return list(sample_n)

    def __eq__(self, other):
        return type(self) is type(other) and self.max_length == other.max_length


class JSONActionSpace(JSONTextSpace):
    def __init__(self, max_length=sys.maxsize, seed=None):
        if max_length < len('{"action_type":"submit_solution"}'):
            raise ValueError("Space must fit an executable action")
        super().__init__(max_length, seed)

    def contains(self, x):
        if not isinstance(x, str) or len(x) > self.max_length:
            return False
        try:
            payload = json.loads(x, parse_constant=self._invalid_constant)
            Action.model_validate(payload)
            return True
        except (ValueError, TypeError, RecursionError):
            return False


KINDS = list(ComponentType)
NODE_WIDTH = len(KINDS) + 18
BINS = np.array([13, len(KINDS), 64, 64, 64, 181])
VERBS = (
    "place_component",
    "remove_component",
    "move_component",
    "set_param",
    "rotate_component",
    "measure_counts",
    "submit_solution",
    "measure_coincidence",
    "scan_waveplate",
    "measure_chsh",
    "submit_tomography",
    "submit_estimate",
    "submit_chsh",
)
WAVEPLATES = {ComponentType.HWP, ComponentType.QWP}
PREFERRED_KNOBS = {
    ComponentType.PBS: ["t_h", "t_v"],
    ComponentType.MIRROR: ["stage_offset_mm", "phase_shift_deg"],
    ComponentType.BS: ["reflectivity"],
}


def _knobs(c, tier):
    schemas = {s.name: s for s in COMPONENT_CATALOG[c.type].param_schemas}
    schemas = {k:s for k,s in schemas.items() if s.options or (s.min_val is not None and s.max_val is not None)}
    keys = dict.fromkeys([*PREFERRED_KNOBS.get(c.type, []), *schemas])
    if tier == TaskTier.L5 and c.type in (ComponentType.PPKTP, ComponentType.APD):
        keys = [k for k in keys if k in ("emit_dir", "idler_dir")]
    return {k: schemas.get(k) for k in keys if k not in c.locked_params}


def _knob_value(key, schema, setting):
    fraction = setting / 180
    if key in ("t_h", "t_v", "reflectivity"):
        return fraction
    if key == "stage_offset_mm":
        return (setting - 90) / 3.6
    if key == "phase_shift_deg":
        return setting * 2.0
    if key == "angle_deg":
        return setting
    if schema.options:
        return schema.options[round(fraction * (len(schema.options) - 1))]
    return schema.min_val + fraction * (schema.max_val - schema.min_val)


def _submission(obs):
    required = obs.target_metadata.get("required_submission_type", "")
    if required:
        return required.removeprefix("submit_")
    return {
        "l3_single_qubit_qst": "tomography",
        "l4_faulty_bench_to_qst": "tomography",
        "l3_adaptive_phase_estimation": "estimate",
        "l3_two_qubit_bell_certification": "chsh",
    }.get(obs.task_id, "solution")


def _goal(obs):
    # Common targets keep physical coordinates. The last slots identify the task
    # family and distinguish public protocols with variable-size control tables.
    m = obs.target_metadata
    goal = np.zeros(48, np.float32)
    goal[list(TaskTier).index(obs.tier)] = 1
    if "custom_spec" in m:
        spec = m["custom_spec"]
        family = spec["family"]
        if family in CUSTOM_FAMILIES:
            goal[6 + CUSTOM_FAMILIES.index(family)] = 1
        else:
            goal[34 if family == "multiphoton_hom" else 35] = 1
        goal[10] = spec["interferometric"]
        values = list(spec.get("bloch", []))
        for matrix in spec.get("effects", []) + ([spec["matrix"]] if "matrix" in spec else []):
            for key in ("real", "imag"):
                values.extend(np.ravel(matrix[key]))
        for _, distribution in sorted(spec.get("distributions", {}).items()):
            values.extend(distribution)
        goal[11 : 11 + min(25, len(values))] = values[:25]
        digest = hashlib.blake2s(json.dumps(spec, sort_keys=True).encode(), digest_size=12).digest()
        goal[36:] = np.frombuffer(digest, dtype=np.uint8) / 255
        return goal.clip(-1, 1)
    goal[6:9] = m.get("target_stokes", [0] * 3)
    axes = np.asarray(m.get("stokes_axes", [])).ravel()[:12]
    goal[9 : 9 + len(axes)] = axes
    dist = m.get("target_distribution", {})
    values = [dist[k] for k in sorted(dist)][:6] if isinstance(dist, dict) else list(dist[:6])
    goal[21 : 21 + len(values)] = values
    domain = np.asarray(m.get("domain", [])).ravel()[:4]
    goal[27 : 27 + len(domain)] = np.tanh(domain)
    goal[31:36] = [
        m.get("outputs", 0) / 16,
        max(m.get("depths", [0])) / 16,
        len(m.get("slots", [])) / 4,
        m.get("target_port1_ratio", 0),
        m.get("spdc_mode", m.get("source_calibration", {}).get("spdc_mode")) == "entangled",
    ]
    for i, k in enumerate(("tomography", "estimate", "chsh")):
        goal[36 + i] = _submission(obs) == k
    if "thresholds" in m:
        limits = m["thresholds"]
        names = ("max_prob_err", "min_similarity", "completeness_residual", "throughput", "geometry_error")
        if "abs_err" in limits:
            names = ("abs_err", "max_fringe_error", "blocked_fringe", "shifted_fringe")
    else:
        limits = m
        names = ("min_fidelity", "min_visibility", "min_throughput", "tvd_max", "tolerance")
    for i, name in enumerate(names):
        goal[39 + i] = limits.get(name, 0)
    goal[44] = hashlib.blake2s(obs.task_id.encode(), digest_size=1).digest()[0] / 255
    public = json.dumps([obs.task_prompt, m], sort_keys=True, ensure_ascii=False)
    goal[45:] = np.frombuffer(hashlib.blake2s(public.encode(), digest_size=3).digest(), np.uint8) / 255
    return goal.clip(-1, 1)


CUSTOM_FAMILIES = (
    "target_state",
    "target_povm",
    "target_distribution",
    "target_transfer",
)
CUSTOM_INPUTS = ("H", "V", "D", "A", "R", "L")
CUSTOM_LIMITS = (
    ("min_fidelity",),
    ("max_prob_err", "completeness_residual"),
    ("tvd_max", "max_prob_err"),
    ("transfer_error", "max_fringe_error", "blocked_fringe", "shifted_fringe"),
)


def _custom_goal(metadata):
    """Slices: family, phase, ports/8, Stokes, Pauli IXYZ, Born rows, Re/Im J, limits, reserved."""
    tensor, mask = np.zeros(96, np.float32), np.zeros(16, np.int8)
    spec = metadata.get("custom_spec")
    if spec and spec["family"] in ("multiphoton_hom", "oam_walk"):
        limits = metadata["thresholds"]
        if spec["family"] == "multiphoton_hom":
            tensor[94] = 1
            tensor[89:91] = [limits["min_visibility"], limits["classical_tolerance"]]
        else:
            tensor[95] = 1
            probs = {int(k): v for k, v in spec["oam_distribution"].items()}
            low, high = min(probs), max(probs)
            width = (high - low) // 88 + 1
            for charge, prob in probs.items():
                tensor[(charge - low) // width] += prob
            tensor[88:92] = [low / 128, width / 3, limits["tvd_max"], limits["min_throughput"]]
        return {"custom_goal_tensor": tensor, "custom_goal_mask": mask}
    if spec:
        family = CUSTOM_FAMILIES.index(spec["family"])
        tensor[family] = 1
        tensor[4] = spec["interferometric"]
        tensor[6:9] = spec.get("bloch", [0] * 3)
        ports = (1 + int(spec["interferometric"])) if "matrix" in spec else len(spec.get("effects", []))
        for i, effect in enumerate(spec.get("effects", [])):
            a, b = effect["real"]
            tensor[9 + 4 * i : 13 + 4 * i] = [
                (a[0] + b[1]) / 2,
                a[1],
                -effect["imag"][0][1],
                (a[0] - b[1]) / 2,
            ]
        for i, label in enumerate(CUSTOM_INPUTS):
            row = spec.get("distributions", {}).get(label)
            if row:
                ports = len(row)
                mask[i] = 1
                tensor[33 + 8 * i : 33 + 8 * i + ports] = row
        tensor[5] = ports / 8
        mask[6 : 6 + ports] = 1
        mask[14:] = [family & 1, family >> 1]
        if "matrix" in spec:
            tensor[81:89] = np.ravel([spec["matrix"]["real"], spec["matrix"]["imag"]])
        for i, key in enumerate((*CUSTOM_LIMITS[family], "min_throughput")):
            tensor[89 + i] = metadata["thresholds"][key]
    return {"custom_goal_tensor": tensor, "custom_goal_mask": mask}


def _potential(obs):
    """Fraction of public detectors reachable from an installed source."""
    graph = bench_to_optical_graph(obs.bench)
    connected = {c.id for c in obs.bench.components if c.type == ComponentType.PPKTP}
    successors = defaultdict(list)
    for edge in graph.edges:
        successors[edge.src_node].append(edge.dst_node)
    pending = list(connected)
    while pending:
        for child in successors[pending.pop()]:
            if child not in connected:
                connected.add(child)
                pending.append(child)
    detectors = [c.id for c in obs.bench.components if c.type == ComponentType.APD]
    return 0.25 * sum(d in connected for d in detectors) / max(1, len(detectors))


class GymnasiumOpticalEnv(gym.Env):
    """Gymnasium-compatible RLVR wrapper over LiangGuangEnv.

    Supports structured dictionary/JSON actions for LLM tool-use RL (GRPO/PPO/RLOO)
    and programmatic agent harnesses. Numeric actions are [verb, type/knob, node,
    x, y, setting]. VERBS lists the stable discrete indices.
    """

    metadata = {"render_modes": ["ansi", "dict"]}

    def __init__(
        self,
        task_id: str | None = "l1_qw_coin_calibration",
        preset_id: str | None = None,
        render_mode: str | None = "ansi",
        actor_type: str = "agent",
        model_name: str = "gym-agent",
        compact_obs: bool = False,
        include_manufacturability_penalty: bool = False,
        obs_mode: Literal["json", "compact_json", "numeric_graph"] = "json",
        action_mode: Literal["multidiscrete", "box"] = "multidiscrete",
        reward_shaping: bool = False,
        shaping_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.default_task_id = task_id
        self.default_preset_id = preset_id
        self.render_mode = render_mode
        self.actor_type = actor_type
        self.model_name = model_name
        if obs_mode not in ("json", "compact_json", "numeric_graph"):
            raise ValueError(f"Unknown observation mode {obs_mode}")
        self.obs_mode = "compact_json" if compact_obs and obs_mode == "json" else obs_mode
        self.compact_obs = self.obs_mode == "compact_json"
        self.include_manufacturability_penalty = include_manufacturability_penalty
        if action_mode not in ("multidiscrete", "box"):
            raise ValueError(f"Unknown action mode {action_mode}")
        self.action_mode = action_mode
        self.reward_shaping = reward_shaping
        if not np.isfinite(shaping_weight) or shaping_weight < 0:
            raise ValueError("shaping_weight must be finite and nonnegative")
        self.shaping_weight = shaping_weight
        self._env = LiangGuangEnv()
        self.action_space = JSONActionSpace()
        self.observation_space = JSONTextSpace(max_length=sys.maxsize)

        if self.obs_mode == "numeric_graph":
            self.action_space = (
                spaces.Box(-1.0, 1.0, (6,), np.float32) if action_mode == "box" else spaces.MultiDiscrete(BINS)
            )
            self.observation_space = spaces.Dict(
                {
                    "node_features": spaces.Box(-1.0, 1.0, (64, NODE_WIDTH), np.float32),
                    "adjacency": spaces.Box(0.0, 1.0, (64, 64), np.float32),
                    "detector_readouts": spaces.Box(-1.0, 1.0, (16, 9), np.float32),
                    "edge_ports": spaces.Box(0.0, 1.0, (64, 64, 4), np.float32),
                    "coincidence_readouts": spaces.Box(0.0, 1.0, (16, 4), np.float32),
                    "measurement_summary": spaces.Box(-1.0, 1.0, (8,), np.float32),
                    "remaining_inventory": spaces.Box(0.0, 1.0, (len(KINDS),), np.float32),
                    "custom_goal_tensor": spaces.Box(-1.0, 1.0, (96,), np.float32),
                    "custom_goal_mask": spaces.MultiBinary(16),
                    "goal_features": spaces.Box(-1.0, 1.0, (48,), np.float32),
                    "node_action_mask": spaces.MultiBinary((6, 64)),
                    "inventory_mask": spaces.MultiBinary(len(KINDS)),
                    "budget_vec": spaces.Box(0.0, 1.0, (3,), np.float32),
                    "action_mask": spaces.MultiBinary(13),
                }
            )

    def _numeric(self, obs):
        nodes = np.zeros((64, NODE_WIDTH), np.float32)
        adjacency = np.zeros((64, 64), np.float32)
        ports = np.zeros((64, 64, 4), np.float32)
        readouts = np.zeros((16, 9), np.float32)
        coincidences = np.zeros((16, 4), np.float32)
        node_mask = np.zeros((6, 64), np.int8)
        remaining_time = obs.max_integration_s - obs.integration_used_s if obs.max_integration_s else np.inf
        index = {}
        for i, c in enumerate(obs.bench.components[:64]):
            index[c.id] = i
            if c.type in KINDS:
                nodes[i, KINDS.index(c.type)] = 1
            angle = np.deg2rad(float(c.params.get("angle_deg", 0)))
            knobs = _knobs(c, obs.tier)
            if obs.tier == TaskTier.MULTIDOF:
                key = obs.target_metadata["controls"].get(c.id)
                knobs = {key: None} if key else {}
            angle_ok = "angle_deg" in knobs
            orient_ok = bool(knobs.keys() & {"orientation", "displacement_dir", "emit_dir"})
            node_mask[:, i] = [
                not c.locked,
                not c.locked,
                bool(knobs),
                angle_ok or orient_ok,
                c.type in WAVEPLATES and angle_ok and remaining_time >= 0.0005 - 1e-6,
                True,
            ]
            nodes[i, len(KINDS):] = [
                c.x / 63,
                c.y / 63,
                c.z / 8,
                np.sin(angle),
                np.cos(angle),
                c.locked,
                1,
                c.params.get("t_h", 1),
                c.params.get("t_v", 0),
                c.params.get("reflectivity", 0.5),
                c.params.get("orientation", "/") == "/",
                float(c.params.get("stage_offset_mm", 0)) / 25,
                np.sin(np.deg2rad(float(c.params.get("phase_shift_deg", 0)))),
                angle_ok,
                orient_ok,
                bool(knobs.keys() & {"t_h", "t_v", "reflectivity"}),
                "stage_offset_mm" in knobs,
                c.type in (ComponentType.PPKTP, ComponentType.APD),
            ]
        graph = bench_to_optical_graph(obs.bench)
        for edge in graph.edges:
            if edge.src_node in index and edge.dst_node in index:
                i, j = index[edge.src_node], index[edge.dst_node]
                adjacency[i, j] = 1
                port = 2 if edge.src_port == "idler" else int(edge.src_port in ("r", "e"))
                ports[i, j, port] = 1
                if edge.dst_port == "in_b" or graph.family == "reciprocal_loop":
                    ports[i, j, 3] = 1
        for i, a in enumerate(obs.apds[:16]):
            readouts[i] = [
                1,
                a.exact_prob,
                np.log1p(a.counts) / 16,
                a.x / 63,
                a.y / 63,
                a.stokes.s1,
                a.stokes.s2,
                a.stokes.s3,
                a.integration_time_s / 10,
            ]
        if obs.hide_exact_probs:
            readouts[:, 1] = 0
            readouts[:, 5:8] = 0
        for i, c in enumerate(obs.coincidences[:16]):
            rate = c.true_rate_hz + c.accidental_rate_hz
            coincidences[i] = [1, c.exact_prob, np.log1p(c.counts) / 16, np.log1p(rate) / 16]
        scan, chsh = obs.last_scan, obs.last_chsh
        summary = [
            bool(scan),
            max(scan.visibility_by_detector.values(), default=0) if scan else 0,
            bool(chsh),
            chsh.s_measured / 4 if chsh else 0,
            chsh.s_stderr if chsh else 0,
            obs.global_visibility,
            obs.snr_db / 100,
            obs.pump_suppression_ok,
        ]
        budgets = [
            obs.remaining_steps / max(1, obs.max_steps),
            1 - obs.photons_used / obs.max_photon_budget if obs.max_photon_budget else 1,
            remaining_time / obs.max_integration_s if obs.max_integration_s else 1,
        ]
        spec = self._env.task.spec
        inventory = np.array(
            [
                obs.remaining_components.get(k.value, 0) / max(1, spec.component_budget.get(k.value, 0))
                for k in KINDS
            ],
            np.float32,
        )
        space_left = len(obs.bench.components) < min(
            spec.max_total_components, obs.bench.width * obs.bench.height, 64
        )
        inventory_mask = (inventory > 0).astype(np.int8) * int(space_left and not obs.done)
        count_ok = remaining_time >= 0.01 - 1e-6
        chsh_ok = len(self._chsh_plates(obs.bench)) >= 2 and remaining_time >= 0.0004 - 1e-6
        submission = _submission(obs)
        mask = [
            inventory_mask.any(),
            *node_mask[:4].any(axis=1),
            count_ok,
            True,
            count_ok,
            node_mask[4].any(),
            chsh_ok,
            submission == "tomography",
            submission == "estimate",
            submission == "chsh",
        ]
        if obs.tier == TaskTier.MULTIDOF:
            for verb in (0, 1, 2, 4, 8, 9, 10, 11, 12):
                mask[verb] = False
            node_mask[[0, 1, 3, 4]] = 0
        return dict(
            node_features=nodes.clip(-1, 1),
            adjacency=adjacency,
            edge_ports=ports,
            detector_readouts=readouts.clip(-1, 1),
            coincidence_readouts=coincidences.clip(0, 1),
            measurement_summary=np.clip(summary, -1, 1).astype(np.float32),
            remaining_inventory=inventory,
            goal_features=_goal(obs),
            **_custom_goal(obs.target_metadata),
            budget_vec=np.clip(budgets, 0, 1).astype(np.float32),
            action_mask=np.asarray(mask, np.int8) * int(not obs.done),
            node_action_mask=node_mask * int(not obs.done),
            inventory_mask=inventory_mask,
        )

    @staticmethod
    def _chsh_plates(bench):
        return [
            c.id
            for c in bench.components[:64]
            if c.type == ComponentType.HWP and "angle_deg" not in c.locked_params
        ]

    def _digits(self, action):
        if not self.action_space.contains(action):
            raise ValueError("Numeric action outside action_space")
        if self.action_mode == "box":
            action = np.minimum(((np.asarray(action, dtype=float) + 1) * BINS / 2).astype(int), BINS - 1)
        return tuple(map(int, action))

    def _decode_numeric(self, digits):
        verb, kind, idx, x, y, setting = digits
        bench = self._env.bench
        selected = bench.components[idx] if idx < len(bench.components) else None
        params = {"component_id": selected.id if selected else ""}
        if verb in (0, 2):
            params.update(x=x % bench.width, y=y % bench.height)
            if verb == 0:
                params.update(id=f"numeric_{self._env.step_count + 1}", type=KINDS[kind].value)
        elif verb == 3 and self._env.task.spec.tier == TaskTier.MULTIDOF:
            key = self._env.task.spec.target_metadata["controls"].get(
                params["component_id"]
            )
            if key:
                if key in ("spectral_phases_deg", "bin_angles_deg", "bin_phases_deg"):
                    value = dict(selected.params[key])
                    bins = sorted(value, key=int)
                    value[bins[x % len(bins)]] = setting * 2.0
                elif key == "rf_mod_depth_rad":
                    value = 2 * setting / 180
                elif key == "displacement_dir":
                    value = 1 if setting >= 90 else -1
                elif key == "reflectivity":
                    value = setting / 180
                else:
                    value = 2.0 * setting
                params.update(param=key, value=value)
        elif verb == 3:
            knobs = _knobs(selected, self._env.task.spec.tier) if selected else {}
            if knobs:
                key = list(knobs)[kind % len(knobs)]
                params.update(param=key, value=_knob_value(key, knobs[key], setting))
        elif verb == 4:
            params["delta_deg"] = setting or 15
        elif verb in (5, 7):
            params["integration_time_s"] = (setting + 1) / 181
        elif verb in (8, 9):
            params["integration_time_s"] = 0.0001 + setting / 180
            if verb == 8:
                params["num_points"] = 5 + x
            else:
                plates = self._chsh_plates(bench)
                if len(plates) >= 2:
                    a = plates[idx % len(plates)]
                    others = [p for p in plates if p != a]
                    params.update(hwp_a_id=a, hwp_b_id=others[kind % len(others)])
        elif verb == 10:
            bloch = np.array([x / 31.5 - 1, y / 31.5 - 1, setting / 90 - 1])
            rx, ry, rz = bloch / max(1, np.linalg.norm(bloch))
            params = {
                "rho_re": [[(1 + rz) / 2, rx / 2], [rx / 2, (1 - rz) / 2]],
                "rho_im": [[0, -ry / 2], [ry / 2, 0]],
            }
        elif verb == 11:
            params = {"phase_deg": 360 * setting / 181}
        elif verb == 12:
            params = {"s_estimate": 3.5 * setting / 180, "is_entangled": bool(x >= 32)}
        return Action(action_type=VERBS[verb], params=params)

    def _format_obs(self, obs):
        if self.obs_mode == "numeric_graph":
            graph = self._numeric(obs)
            self._verb_mask, self._node_mask, self._stock_mask = (
                graph[k].copy() for k in ("action_mask", "node_action_mask", "inventory_mask")
            )
            return graph
        obs = obs.model_copy(update={"episode_id": f"ep_s{obs.seed}"})
        if self.compact_obs:
            return json.dumps(compact_observation(obs), ensure_ascii=False)
        return obs.model_dump_json()

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        super().reset(seed=seed)
        opts = options or {}
        preset_opt = opts.get("paper_id") or opts.get("preset_id") or self.default_preset_id
        tid = opts.get("task_id", None if preset_opt else self.default_task_id)
        if opts.get("custom_spec") is not None:
            tid = opts.get("task_id")
            preset_opt = opts.get("paper_id") or opts.get("preset_id")
        ep_seed = seed if seed is not None else opts.get("seed")
        ep_seed = int(self.np_random.integers(2**31) if ep_seed is None else ep_seed)
        obs = self._env.reset(
            task_id=str(tid) if tid else None,
            preset_id=str(preset_opt) if preset_opt else None,
            seed=ep_seed,
            bench_size=opts.get("bench_size"),
            custom_spec=opts.get("custom_spec"),
            actor_type=str(opts.get("actor_type", self.actor_type)),
            model_name=str(opts.get("model_name", self.model_name)),
        )
        if self.reward_shaping:
            self._initial_potential = self._last_potential = _potential(obs)
        return self._format_obs(obs), {
            "task_id": obs.task_id,
            "preset_id": preset_opt,
            **({"custom_spec": obs.target_metadata["custom_spec"]} if opts.get("custom_spec") else {}),
            "seed": ep_seed,
            "episode_id": obs.episode_id,
        }

    def step(self, action) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        rejection = None
        if isinstance(action, str):
            payload = json.loads(action)
            act = Action(
                action_type=ActionType(payload["action_type"]),
                params=payload.get("params", {}),
                thought=payload.get("thought", ""),
            )
        elif isinstance(action, dict):
            act = Action(
                action_type=ActionType(action["action_type"]),
                params=action.get("params", {}),
                thought=action.get("thought", ""),
            )
        elif self.obs_mode == "numeric_graph" and not isinstance(action, Action):
            digits = self._digits(action)
            verb, kind, idx, *_ = digits
            act = self._decode_numeric(digits)
            row = {1: 0, 2: 1, 3: 2, 4: 3, 8: 4}.get(verb)
            if not self._verb_mask[verb]:
                rejection = f"{VERBS[verb]} unavailable for this task or budget."
            elif row is not None and not self._node_mask[row, idx]:
                rejection = f"{VERBS[verb]} unavailable on node {idx}."
            elif verb == 0 and not self._stock_mask[kind]:
                rejection = f"No remaining {KINDS[kind].value} stock."
        else:
            act = action

        previous_return = self._env.cumulative_reward
        obs, reward, terminated, truncated, info = self._env.step(act, rejection=rejection)
        if "error" in info:
            return self._format_obs(obs), reward, terminated, truncated, info
        if self.reward_shaping and (info["action_ok"] or terminated or truncated):
            # Returning to the reset baseline at either ending refunds all shaping.
            phi = self._initial_potential if terminated or truncated else _potential(obs)
            info["shaping_reward"] = self.shaping_weight * (phi - self._last_potential)
            reward += info["shaping_reward"]
            self._last_potential = phi
        if self.include_manufacturability_penalty and (terminated or truncated):
            from liangguang.physics.manufacturability import diagnose_bench_manufacturability

            mfg = diagnose_bench_manufacturability(self._env.bench, self._env.engine, compact=True)
            mfg_score = float(mfg["summary"]["manufacturability_score"])
            mfg_pen = round(0.15 * (1.0 - mfg_score), 5)
            reward -= mfg_pen
            info["manufacturability"] = mfg["summary"]
            info["manufacturability_penalty"] = mfg_pen
        last = self._env.trajectory_steps[-1]
        self._env.cumulative_reward = previous_return + reward
        last.reward = last.observation_summary["step_reward"] = reward
        last.cumulative_reward = self._env.cumulative_reward
        return self._format_obs(obs), float(reward), bool(terminated), bool(truncated), info

    def render(self) -> str | dict[str, Any]:
        obs = self._env.observe()
        if self.render_mode == "dict":
            return obs.model_dump()
        lines = [
            f"Episode {obs.episode_id} | Task {obs.task_id} (seed={obs.seed}) | Step {obs.step}/{obs.max_steps}",
            f"Components: {len(obs.bench.components)} | Visibility: {obs.global_visibility:.3f} | SNR: {obs.snr_db:.1f} dB",
        ]
        for a in obs.apds:
            lines.append(f"  {a.label} ({a.detector_id}): counts={a.counts}, P={a.exact_prob:.4f}")
        return "\n".join(lines)

    def get_trajectory(self) -> EpisodeTrajectory:
        return self._env.get_trajectory()


def _run_worker_rollout(args: tuple[str, int, str, dict[str, Any]]) -> dict[str, Any]:
    """Top-level picklable worker function for ProcessPoolExecutor parallel rollouts."""
    task_id, seed, agent_name, agent_kwargs = args
    from liangguang.agents.baselines import create_agent

    env = LiangGuangEnv()
    agent = create_agent(agent_name, **agent_kwargs)
    obs = env.reset(task_id=task_id, seed=seed, actor_type=agent.actor_type, model_name=agent.name)
    agent.reset(obs)
    while not obs.done:
        action = agent.act(obs)
        obs, _r, term, trunc, _info = env.step(action)
        if term or trunc:
            break
    if env.last_verification is None:
        env.verify()
    traj = env.get_trajectory()
    if diagnostics := getattr(agent, "diagnostics", []):
        traj.metadata["agent_diagnostics"] = diagnostics
    return traj.model_dump()


class ParallelRolloutRunner:
    """High-concurrency multi-process / thread RLVR rollout engine."""

    def __init__(self, max_workers: int = 4, use_processes: bool | None = None) -> None:
        self.errors: list[dict[str, Any]] = []
        self.max_workers = max(1, max_workers)
        if use_processes is None:
            main_mod = sys.modules.get("__main__")
            main_file = getattr(main_mod, "__file__", "") or ""
            # Avoid macOS spawn failure when invoked from stdin/uvicorn interactive reloader
            self.use_processes = (
                bool(main_file) and ("<stdin>" not in main_file) and ("uvicorn" not in main_file)
            )
        else:
            self.use_processes = use_processes

    def run_batch(
        self,
        jobs: list[tuple[str, int, str, dict[str, Any]]],
        on_complete: Callable[[EpisodeTrajectory], None] | None = None,
    ) -> list[EpisodeTrajectory]:
        results: list[EpisodeTrajectory] = []
        self.errors.clear()

        def record_failure(job, error):
            task, seed, agent, _ = job
            self.errors.append({"task_id": task, "seed": seed, "agent": agent, "error": str(error)})

        if self.max_workers == 1 or len(jobs) <= 1:
            for job in jobs:
                try:
                    traj = EpisodeTrajectory(**_run_worker_rollout(job))
                except Exception as exc:
                    record_failure(job, exc)
                    continue
                results.append(traj)
                if on_complete:
                    on_complete(traj)
            return results

        pool_cls = ProcessPoolExecutor if self.use_processes else ThreadPoolExecutor
        with pool_cls(max_workers=self.max_workers) as pool:
            futs = {pool.submit(_run_worker_rollout, job): job for job in jobs}
            for fut in as_completed(futs):
                try:
                    traj = EpisodeTrajectory(**fut.result())
                except Exception as exc:
                    record_failure(futs[fut], exc)
                    continue
                results.append(traj)
                if on_complete:
                    on_complete(traj)
        return results
