"""Strict Pydantic data models shared across Physics, Tasks, Verifier, API, and Trajectories."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class Direction(str, Enum):
    """Cardinal beam propagation directions on the M6 breadboard."""

    E = "E"  # +x
    S = "S"  # +y
    W = "W"  # -x
    N = "N"  # -y

    def delta(self) -> tuple[int, int]:
        return {
            Direction.E: (1, 0),
            Direction.S: (0, 1),
            Direction.W: (-1, 0),
            Direction.N: (0, -1),
        }[self]

    def opposite(self) -> Direction:
        return {
            Direction.E: Direction.W,
            Direction.W: Direction.E,
            Direction.N: Direction.S,
            Direction.S: Direction.N,
        }[self]


class ComponentType(str, Enum):
    """Laboratory optics, with the historical equipment codes first."""

    PPKTP = "PPKTP"
    DM = "DM"
    IF = "IF"
    BD = "BD"
    HWP = "HWP"
    QWP = "QWP"
    PBS = "PBS"
    BS = "BS"
    MIRROR = "MIRROR"
    LENS = "LENS"
    FC = "FC"
    SMF = "SMF"
    APD = "APD"
    QPLATE = "QPLATE"
    SLM = "SLM"
    DOVE = "DOVE"
    OAM_SORTER = "OAM_SORTER"
    DELAY_LINE = "DELAY_LINE"
    EOM = "EOM"
    PULSE_SHAPER = "PULSE_SHAPER"
    WDM = "WDM"
    SQUEEZER = "SQUEEZER"
    HOMODYNE = "HOMODYNE"


class ComponentSpec(BaseModel):
    """A single placed optical component on the breadboard."""

    id: str
    type: ComponentType
    label: str = ""
    x: int = Field(ge=0, le=63)
    y: int = Field(ge=0, le=63)
    z: int = Field(default=0, ge=-8, le=8)
    # Visible controllable parameters (e.g., angle_deg, orientation, displacement_dir, reflectivity, ...)
    params: dict[str, Any] = Field(default_factory=dict)
    # Hidden realistic lab fault/imperfection parameters (stripped from agent observations!)
    hidden_params: dict[str, Any] = Field(default_factory=dict)
    # Lock flags enforced by RLVR Verifier anti-cheat checks
    locked: bool = False
    locked_params: list[str] = Field(default_factory=list)

    def sanitized(self) -> ComponentSpec:
        """Return a copy with hidden_params stripped for agent/UI observation."""
        return ComponentSpec(
            id=self.id,
            type=self.type,
            label=self.label,
            x=self.x,
            y=self.y,
            z=self.z,
            params=dict(self.params),
            hidden_params={},
            locked=self.locked,
            locked_params=list(self.locked_params),
        )


class BenchState(BaseModel):
    """Complete physical state of the optical breadboard."""

    width: int = 16
    height: int = 9
    graph_metadata: dict[str, Any] = Field(default_factory=dict)
    grid_pitch_mm: float = 25.0  # Standard M6 optical breadboard pitch (25 mm)
    beam_height_mm: float = 100.0  # Standard optical axis height above M6 breadboard (100 mm)
    components: list[ComponentSpec] = Field(default_factory=list)
    # Global environmental state (visible vs hidden)
    ambient_temp_c: float = 22.0
    integration_time_s: float = 1.0
    coincidence_window_ns: float = 3.0

    def sanitized(self) -> BenchState:
        return BenchState(
            width=self.width,
            height=self.height,
            graph_metadata=dict(self.graph_metadata),
            grid_pitch_mm=self.grid_pitch_mm,
            beam_height_mm=self.beam_height_mm,
            components=[c.sanitized() for c in self.components],
            ambient_temp_c=self.ambient_temp_c,
            integration_time_s=self.integration_time_s,
            coincidence_window_ns=self.coincidence_window_ns,
        )

    def evidence_snapshot(self, **kwargs):
        """Canonical bench record, preserving the published planar evidence encoding."""
        data = self.model_dump(**kwargs)
        for component in data["components"]:
            if component.get("z") == 0:
                del component["z"]
        return data

    def get_component(self, component_id: str) -> ComponentSpec | None:
        for comp in self.components:
            if comp.id == component_id:
                return comp
        return None


class StokesVector(BaseModel):
    """Local polarization state Stokes parameters."""

    s0: float = 0.0
    s1: float = 0.0
    s2: float = 0.0
    s3: float = 0.0
    dop: float = 0.0  # Degree of polarization


class BeamSegment(BaseModel):
    """A single traced beam segment for visualization and path auditing."""

    x1: float
    z1: int = 0
    z2: int = 0
    y1: float
    x2: float
    y2: float
    arm: str = "signal"  # "signal" | "idler" | "pump"
    wavelength_nm: float = 810.0
    intensity: float = 0.0
    pol_label: str = "H"  # "PUMP" | "H" | "V" | "SUPER"
    h_fraction: float = 1.0
    v_fraction: float = 0.0
    phase_rad: float = 0.0
    coherence: float = 1.0
    mode_waist_mm: float = 1.0


class DanglingBeam(BaseModel):
    x: int
    y: int
    direction: Direction
    arm: str
    pol_label: str
    intensity: float
    reason: Literal["escaped_edge", "beam_dump", "truncated"]


class APDReadout(BaseModel):
    """Single-photon detector measurement output."""

    detector_id: str
    label: str
    x: int
    y: int
    arm: str = "signal"
    z: int = 0
    time_bin_probs: dict[int, float] = Field(default_factory=dict)
    time_bin_counts: dict[int, int] = Field(default_factory=dict)
    oam_probs: dict[int, float] = Field(default_factory=dict)
    radial_p_probs: dict[int, float] = Field(default_factory=dict)
    freq_bin_probs: dict[int, float] = Field(default_factory=dict)
    photon_number_probs: dict[int, float] = Field(default_factory=dict)
    # Exact physics probabilities (hidden from noisy-only tasks if configured, always kept for verifier)
    exact_prob: float = 0.0
    h_prob: float = 0.0
    v_prob: float = 0.0
    # Realistic rates & sampled Poisson counts
    signal_rate_hz: float = 0.0
    pump_leakage_hz: float = 0.0
    dark_count_hz: float = 150.0
    total_rate_hz: float = 0.0
    counts: int = 0
    integration_time_s: float = 1.0
    visibility_local: float = 1.0
    stokes: StokesVector = Field(default_factory=StokesVector)
    # Exact complex Jones amplitude [Re(H), Im(H), Re(V), Im(V)] for verifier/analysis
    jones_re_im: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])


class CoincidenceEntry(BaseModel):
    """Two-photon coincidence count between a signal APD and idler APD."""

    apd_a: str
    apd_b: str
    delta_t_probs: dict[int, float] = Field(default_factory=dict)
    delta_t_counts: dict[int, int] = Field(default_factory=dict)
    oam_corr: dict[str, float] = Field(default_factory=dict)
    freq_corr: dict[str, float] = Field(default_factory=dict)
    exact_prob: float = 0.0
    true_rate_hz: float = 0.0
    accidental_rate_hz: float = 0.0
    counts: int = 0


class CHSHMeasurement(BaseModel):
    """Four-setting Bell-CHSH measurement summary."""

    a_deg: float = 0.0
    a_prime_deg: float = 22.5
    b_deg: float = 11.25
    b_prime_deg: float = 33.75
    e_ab: float = 0.0
    e_ab_prime: float = 0.0
    e_a_prime_b: float = 0.0
    e_a_prime_b_prime: float = 0.0
    s_exact: float = 0.0
    sampled_singles: int = 0
    s_measured: float = 0.0
    s_stderr: float = 0.0


class WaveplateScanPoint(BaseModel):
    """One angle point in a 0-180 deg waveplate angle scan."""

    angle_deg: float
    detector_probs: dict[str, float] = Field(default_factory=dict)
    detector_counts: dict[str, int] = Field(default_factory=dict)
    coincidence_rate_hz: float = 0.0


class WaveplateScanResult(BaseModel):
    """Full 0-180 deg waveplate sweep curve."""

    component_id: str
    component_label: str
    points: list[WaveplateScanPoint] = Field(default_factory=list)
    visibility_by_detector: dict[str, float] = Field(default_factory=dict)


class SimulationResult(BaseModel):
    """Complete deterministic + Poisson-sampled physical output of a breadboard state."""

    spdc_mode: str = "heralded"
    active_dofs: list[str] = Field(default_factory=lambda: ["pol", "path_2d"])
    multidof: dict[str, Any] = Field(default_factory=dict)
    dangling_beams: list[DanglingBeam] = Field(default_factory=list)
    # Optical instrument ends at APD entrances. QE and dead time enter count rates.
    # Entangled pairs contribute one incident photon to each of two independent arm audits.
    port_accounting: dict[str, float] = Field(default_factory=lambda: dict(
        detected_prob=0.0, rejected_dump_prob=0.0, escaped_edge_prob=0.0,
        absorption_loss_prob=0.0, truncated_prob=0.0, completeness_residual=0.0,
    ))
    beams: list[BeamSegment] = Field(default_factory=list)
    apds: list[APDReadout] = Field(default_factory=list)
    coincidences: list[CoincidenceEntry] = Field(default_factory=list)
    # Global summary metrics
    total_detected_prob: float = 0.0
    energy_conserved: bool = True
    max_transfer_norm: float = 1.0
    global_visibility: float = 1.0
    pump_suppression_ok: bool = True
    pump_leakage_total_hz: float = 0.0
    snr_db: float = 40.0
    # Quantum state diagnostics (for verifier & inspector)
    single_qubit_rho_re: list[list[float]] = Field(default_factory=list)
    single_qubit_rho_im: list[list[float]] = Field(default_factory=list)
    two_qubit_rho_re: list[list[float]] = Field(default_factory=list)
    two_qubit_rho_im: list[list[float]] = Field(default_factory=list)
    purity: float = 1.0
    concurrence: float = 0.0
    bell_fidelity_psi_minus: float = 0.0
    bell_fidelity_phi_plus: float = 0.0
    chsh_exact: float = 0.0
    # Diagnostic warnings
    warnings: list[str] = Field(default_factory=list)


class TaskTier(str, Enum):
    L1 = "L1"
    L2 = "L2"
    L3 = "L3"
    L4 = "L4"
    L5 = "L5"
    SANDBOX = "SANDBOX"
    MULTIDOF = "MULTIDOF"


class TaskSpec(BaseModel):
    """Public metadata and contract for a curriculum task."""

    task_id: str
    title: str
    title_en: str
    tier: TaskTier
    category: str
    description: str
    goal_summary: str
    max_steps: int = 30
    max_photon_budget: int = 0  # 0 means unlimited (L1/L2); >0 enforces finite photon/shot budget (L3/L4)
    max_integration_s: float = 0.0
    component_budget: dict[str, int] = Field(default_factory=dict)
    max_total_components: int = 40
    blind_mode: bool = False
    hide_exact_probs: bool = False  # True for L3 noisy active-measurement tasks
    allowed_actions: list[str] = Field(default_factory=list)
    target_metadata: dict[str, Any] = Field(default_factory=dict)
    difficulty: int = Field(default=1, ge=1, le=5)
    tags: list[str] = Field(default_factory=list)


class ActionType(str, Enum):
    """Structured tool / environment action verbs."""

    APPLY_OPTICAL_GRAPH = "apply_optical_graph"
    PLACE_COMPONENT = "place_component"
    REMOVE_COMPONENT = "remove_component"
    MOVE_COMPONENT = "move_component"
    SET_PARAM = "set_param"
    ROTATE_COMPONENT = "rotate_component"
    BATCH_EDIT = "batch_edit"
    DIAGNOSE_BENCH = "diagnose_bench"
    MEASURE_COUNTS = "measure_counts"
    MEASURE_COINCIDENCE = "measure_coincidence"
    SCAN_WAVEPLATE = "scan_waveplate"
    MEASURE_CHSH = "measure_chsh"
    SUBMIT_TOMOGRAPHY = "submit_tomography"
    SUBMIT_ESTIMATE = "submit_estimate"
    SUBMIT_CHSH = "submit_chsh"
    SUBMIT_SOLUTION = "submit_solution"


class Action(BaseModel):
    """A single environment action taken by a human physicist or RL/tool-use agent."""

    action_type: ActionType
    params: dict[str, Any] = Field(default_factory=dict)
    thought: str = ""


class ConstraintViolation(BaseModel):
    """A single hard-constraint failure reported by the anti-reward-hacking verifier."""

    code: str
    severity: str = "hard"  # "hard" | "soft"
    message: str
    component_id: str | None = None


class VerificationReport(BaseModel):
    """Deterministic, zero-hallucination RLVR verification scorecard."""

    task_id: str
    seed: int
    passed: bool
    hard_constraints_passed: bool
    total_reward: float
    physics_score: float
    efficiency_score: float
    constraint_penalty: float = 0.0
    violations: list[ConstraintViolation] = Field(default_factory=list)
    metrics: dict[str, float] = Field(default_factory=dict)
    thresholds: dict[str, float] = Field(default_factory=dict)
    summary: str = ""
    verification_hash: str = ""


class Observation(BaseModel):
    """Sanitized environment observation returned to agents and Web UI."""

    episode_id: str
    task_id: str
    tier: TaskTier
    seed: int
    step: int
    max_steps: int
    done: bool = False
    bench: BenchState
    hide_exact_probs: bool = False
    # Simulation output (in hide_exact_probs mode, exact_prob/hidden rho are masked)
    active_dofs: list[str] = Field(default_factory=lambda: ["pol", "path_2d"])
    multidof: dict[str, Any] = Field(default_factory=dict)
    dangling_beams: list[DanglingBeam] = Field(default_factory=list)
    port_accounting: dict[str, float] = Field(default_factory=dict)
    beams: list[BeamSegment] = Field(default_factory=list)
    apds: list[APDReadout] = Field(default_factory=list)
    coincidences: list[CoincidenceEntry] = Field(default_factory=list)
    global_visibility: float = 1.0
    pump_suppression_ok: bool = True
    snr_db: float = 40.0
    warnings: list[str] = Field(default_factory=list)
    # Budget & progress telemetry
    remaining_steps: int = 30
    photons_used: int = 0
    max_photon_budget: int = 0
    integration_used_s: float = 0.0
    max_integration_s: float = 0.0
    remaining_components: dict[str, int] = Field(default_factory=dict)
    last_action_result: dict[str, Any] = Field(default_factory=dict)
    last_scan: WaveplateScanResult | None = None
    last_chsh: CHSHMeasurement | None = None
    task_prompt: str = ""
    target_metadata: dict[str, Any] = Field(default_factory=dict)
    state_hash: str = ""


class TrajectoryStep(BaseModel):
    """Single recorded step in an RLVR episode trajectory."""

    step_idx: int
    timestamp: str
    state_hash: str
    thought: str = ""
    action: Action
    observation_summary: dict[str, Any] = Field(default_factory=dict)
    bench_snapshot: BenchState
    reward: float = 0.0
    cumulative_reward: float = 0.0
    verifier: VerificationReport | None = None
    done: bool = False


class EpisodeTrajectory(BaseModel):
    """Complete episode trajectory suitable for replay, SFT, DPO, and GRPO export."""

    episode_id: str
    task_id: str
    tier: TaskTier
    seed: int
    actor_type: str = "human"  # "human" | "agent" | "expert" | "random" | "heuristic"
    model_name: str = "human-physicist"
    created_at: str
    updated_at: str
    task_prompt: str = ""
    target_metadata: dict[str, Any] = Field(default_factory=dict)
    terminal_reward: float | None = None
    passed: bool = False
    final_reward: float = 0.0
    total_steps: int = 0
    photons_used: int = 0
    final_verification: VerificationReport | None = None
    steps: list[TrajectoryStep] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def recover_legacy_rewards(self):
        # Older raw trajectories stored the verifier score in final_reward.
        if "terminal_reward" not in self.model_fields_set and self.final_verification:
            self.terminal_reward = self.final_verification.total_reward
            if self.steps:
                self.final_reward = sum(step.reward for step in self.steps)
        return self
