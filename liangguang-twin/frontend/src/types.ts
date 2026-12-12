export type ComponentType =
  | 'PPKTP'
  | 'DM'
  | 'IF'
  | 'BD'
  | 'HWP'
  | 'QWP'
  | 'PBS'
  | 'BS'
  | 'MIRROR'
  | 'LENS'
  | 'FC'
  | 'SMF'
  | 'APD'
  | 'QPLATE'
  | 'SLM'
  | 'DOVE'
  | 'OAM_SORTER'
  | 'DELAY_LINE'
  | 'EOM'
  | 'PULSE_SHAPER'
  | 'WDM'
  | 'SQUEEZER'
  | 'HOMODYNE';

export interface ParamSchema {
  name: string;
  label: string;
  label_en: string;
  kind: 'float' | 'int' | 'enum' | 'bool' | 'optional_int' | 'dict' | 'str';
  default: unknown;
  min_val?: number | null;
  max_val?: number | null;
  step?: number | null;
  unit: string;
  options: string[];
  description: string;
}

export interface ComponentMeta {
  type: ComponentType;
  name_zh: string;
  name_en: string;
  category: 'source_filter' | 'polarization_interferometry' | 'beam_coupling' | 'detection' | 'multi_dof';
  category_zh: string;
  short_desc: string;
  physics_note: string;
  default_params: Record<string, unknown>;
  param_schemas: ParamSchema[];
  insertion_loss_db: number;
}

export interface ComponentSpec {
  id: string;
  type: ComponentType;
  label: string;
  x: number;
  y: number;
  params: Record<string, unknown>;
  z?: number;
  locked: boolean;
  locked_params: string[];
}

export interface ExecutionProtocol {
  active_setting?: string;
  modules?: { id: string; label: string; members: string[]; order: number }[];
  settings?: { id: string; label: string }[];
  hardware_roles?: Record<string, 'adjustable' | 'fixed'>;
}

export interface BenchState {
  graph_metadata?: Record<string, unknown> & {protocol?: ExecutionProtocol};
  width: number;
  height: number;
  grid_pitch_mm: number;
  beam_height_mm?: number;
  components: ComponentSpec[];
  ambient_temp_c: number;
  integration_time_s: number;
  coincidence_window_ns: number;
}

export interface StokesVector {
  s0: number;
  s1: number;
  s2: number;
  s3: number;
  dop: number;
}

export interface BeamSegment {
  z1?: number;
  z2?: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  arm: string;
  wavelength_nm: number;
  intensity: number;
  pol_label: 'PUMP' | 'H' | 'V' | 'SUPER';
  h_fraction: number;
  v_fraction: number;
  phase_rad: number;
  coherence: number;
  mode_waist_mm: number;
}

export interface APDReadout {
  photon_number_probs?: Spectrum;
  time_bin_probs?: Spectrum;
  oam_probs?: Spectrum;
  radial_p_probs?: Spectrum;
  freq_bin_probs?: Spectrum;
  detector_id: string;
  label: string;
  x: number;
  y: number;
  arm: string;
  exact_prob: number;
  h_prob: number;
  v_prob: number;
  signal_rate_hz: number;
  pump_leakage_hz: number;
  dark_count_hz: number;
  total_rate_hz: number;
  counts: number;
  integration_time_s: number;
  visibility_local: number;
  stokes: StokesVector;
  jones_re_im: number[];
}

export interface CoincidenceEntry {
  apd_a: string;
  apd_b: string;
  exact_prob: number;
  true_rate_hz: number;
  accidental_rate_hz: number;
  counts: number;
}

export interface CHSHMeasurement {
  a_deg: number;
  a_prime_deg: number;
  b_deg: number;
  b_prime_deg: number;
  e_ab: number;
  e_ab_prime: number;
  e_a_prime_b: number;
  e_a_prime_b_prime: number;
  s_exact: number;
  s_measured: number;
  s_stderr: number;
}

export interface WaveplateScanPoint {
  angle_deg: number;
  detector_probs: Record<string, number>;
  detector_counts: Record<string, number>;
  coincidence_rate_hz: number;
}

export interface WaveplateScanResult {
  component_id: string;
  component_label: string;
  points: WaveplateScanPoint[];
  visibility_by_detector: Record<string, number>;
}

export interface ConstraintViolation {
  code: string;
  severity: 'hard' | 'soft';
  message: string;
  component_id?: string | null;
}

export interface VerificationReport {
  task_id: string;
  seed: number;
  passed: boolean;
  hard_constraints_passed: boolean;
  total_reward: number;
  physics_score: number;
  efficiency_score: number;
  constraint_penalty: number;
  violations: ConstraintViolation[];
  metrics: Record<string, number>;
  thresholds: Record<string, number>;
  summary: string;
  verification_hash: string;
}

export interface Observation {
  multidof?: MultiReadout;
  active_dofs?: string[];
  episode_id: string;
  task_id: string;
  tier: 'L1' | 'L2' | 'L3' | 'L4' | 'L5' | 'MULTIDOF' | 'SANDBOX';
  seed: number;
  step: number;
  max_steps: number;
  done: boolean;
  bench: BenchState;
  beams: BeamSegment[];
  apds: APDReadout[];
  coincidences: CoincidenceEntry[];
  global_visibility: number;
  pump_suppression_ok: boolean;
  snr_db: number;
  warnings: string[];
  remaining_steps: number;
  photons_used: number;
  max_photon_budget: number;
  integration_used_s: number;
  max_integration_s: number;
  remaining_components: Record<string, number>;
  last_action_result: { ok?: boolean; action_type?: string; message?: string };
  last_scan: WaveplateScanResult | null;
  last_chsh: CHSHMeasurement | null;
  task_prompt: string;
  target_metadata: Record<string, unknown>;
  state_hash: string;
}

export type Spectrum = Record<string, number>;
export interface NumberCounts {
  photon_number_probs: Spectrum;
  threshold_click: number;
  tail_probability: number;
}
export interface PhotonStats {
  g2_zero: number | null;
  g2_heralded: number | null;
  multipair_chsh_factor: number | null;
  polarization_spdc?: {threshold_chsh: number | null} | null;
}
export interface Ellipse {
  center_x: number; center_p: number; semi_a: number; semi_b: number; angle_deg: number;
}
export interface Epr {
  duan_simon_normalized: number; reid_product: number; log_negativity: number;
}
export interface Qfi { qfi: number; sql: number }
export interface GaussianReadout {
  detectors: Record<string, {mean: number; variance: number; variance_db: number; wigner_ellipse: Ellipse}>;
  epr?: Epr;
  epr_at_lo?: Epr;
  differential_phase_qfi: Record<string, Qfi>;
}
export interface AnalyzerCV extends GaussianReadout {
  ideal_mzi_reference: Qfi;
  lo_phase_sweep: {lo_phase_deg: number; variance: number; difference_variance?: number}[];
}
export interface NumberAnalysis extends PhotonStats {
  pnrd_vs_threshold: NumberCounts;
  decoy?: {Q_mu: number; Q_nu: number; Y1_lower: number};
}
export interface FeedForwardBranch {
  outcome_id: string;
  click_signature: string;
  probability: number;
  correction_label: string;
  applied_actions: Record<string, Record<string, unknown>>;
  branch_fidelity: number;
  branch_concurrence?: number | null;
  branch_purity: number;
}
export interface FeedForwardSummary {
  protocol: string;
  rule_id: string;
  enabled: boolean;
  causal_on_time: boolean;
  evaluation_scope?: 'ideal_protocol' | 'bench_gated_protocol';
  bench_ready?: boolean;
  bench_diagnostics?: string[];
  resolved_buffer_id?: string | null;
  stage_causal_margins_ns?: number[] | null;
  electronic_latency_ns: number;
  fiber_buffer_delay_ns: number;
  timing_margin_ns: number;
  buffer_length_m: number;
  buffer_loss_db: number;
  buffer_transmission: number;
  switching_efficiency: number;
  trigger_error_prob: number;
  unconditional_fidelity: number;
  no_feedforward_fidelity: number;
  postselected_single_branch_prob: number;
  unconditional_success_prob: number;
  unconditional_concurrence?: number | null;
  no_feedforward_concurrence?: number | null;
  unconditional_purity: number;
  target_bloch?: number[] | null;
  output_bloch?: number[] | null;
  cardinal_avg_fidelity?: number | null;
  beats_classical_limit?: boolean | null;
  branches: FeedForwardBranch[];
}
export interface NonGaussianModeCompare {
  p_herald: number;
  wigner_origin: number | null;
  best_cat_fidelity: number;
  best_cat_alpha: number;
}
export interface NonGaussianCVReadout {
  operation: 'photon_subtraction' | 'photon_addition';
  detector_mode: 'pnrd' | 'threshold';
  squeezing_db: number;
  squeeze_angle_deg: number;
  tap_reflectivity?: number;
  herald_photons: number;
  eta_out: number;
  eta_herald: number;
  p_dark: number;
  p_herald: number;
  mean_photon_number: number;
  purity: number;
  fock_probs: Spectrum;
  cat_parity: 'odd' | 'even';
  best_cat_fidelity: number;
  best_cat_alpha: number;
  herald_event_defined?: boolean;
  diagnostics?: string[];
  wigner_origin: number | null;
  wigner_min: number | null;
  wigner_max: number | null;
  wigner_negativity_volume: number;
  wigner_is_nonclassical: boolean;
  wigner_grid?: {
    axis: number[];
    values: number[][];
    convention: string;
  };
  pnrd_vs_threshold: Record<'pnrd' | 'threshold', NonGaussianModeCompare>;
  fock_cutoff_used: number;
  tail_probability: number;
  numerical_converged: boolean;
}
export interface MultiReadout {
  hyperentangled_dofs?: string[];
  cv?: GaussianReadout & {ideal_mzi_reference: Record<string, Qfi>};
  photon_number?: PhotonStats & {pnrd_vs_threshold: Record<string, NumberCounts>};
  feedforward?: FeedForwardSummary;
  nongaussian?: NonGaussianCVReadout;
  delta_t_probs?: Spectrum;
  time_tagger?: { jittered_delta_t_probs: Spectrum }[];
  qfp?: {gate_fidelity: number; success_probability: number};
}
export interface Capabilities {
  dofs: {id: string; devices: string[]; engine_tags: string[]; observables: string[]; example_request: object}[];
  presets: string[];
}
export interface SimulationMeta {
  active_dofs?: string[];
  multidof?: MultiReadout;
  spdc_mode: string;
  total_detected_prob: number;
  energy_conserved: boolean;
  concurrence: number;
  chsh_exact: number;
  bell_fidelity_psi_minus: number;
  purity: number;
}

export interface SessionResponse {
  session_id: string;
  observation: Observation;
  verification: VerificationReport | null;
  simulation_meta?: SimulationMeta;
  reward?: number;
  terminated?: boolean;
  truncated?: boolean;
  trajectory_saved?: boolean;
  steps_recorded?: number;
}

export interface PresetInfo {
  id: string;
  name: string;
  name_en: string;
  description: string;
  group?: string;
}

export interface PaperTemplateInfo {
  id: string;
  paper_id: string;
  year: number;
  journal: string;
  title: string;
  name: string;
  short_name: string;
  category: string;
  devices_used: string[];
  build_highlights: string;
  key_observables: string;
  recommended_profile: string;
}

export interface SharedWorkspaceSummary {
  design_id: string;
  name: string;
  description: string;
  created_by: string;
  model_name: string;
  source_paper_id?: string | null;
  tags: string[];
  created_at: string;
  updated_at: string;
  num_components: number;
  grid_size: [number, number];
  manufacturability_summary: {
    manufacturability_score?: number;
    verdict?: string;
    verdict_zh?: string;
    max_opl_mismatch_um?: number;
    mount_collision_count?: number;
  };
  simulation_summary: {
    global_visibility?: number;
    total_detected_prob?: number;
    chsh_exact?: number;
    num_apds?: number;
  };
  notes: string;
}

export interface CanvasOverlays {
  buildOrder: boolean;
  opl: boolean;
  tolerance: boolean;
  footprint: boolean;
}

export interface ManufacturabilitySummary {
  manufacturability_score: number;
  verdict: 'READY_TO_BUILD' | 'NEEDS_COMPENSATION' | 'REDESIGN_REQUIRED';
  verdict_zh: string;
  energy_conserved: boolean;
  pump_suppression_ok: boolean;
  global_visibility: number;
  total_detected_prob: number;
  opl_all_matched: boolean;
  opl_geom_matched: boolean;
  max_opl_mismatch_um: number;
  coherence_length_um: number;
  mount_collision_count: number;
  mount_tight_count: number;
  clipping_warning_count: number;
  critical_tolerance_count: number;
  best_smf_coupling_efficiency?: number | null;
  lens_recommendation?: string | null;
  actionable_fixes: string[];
}

export interface SweepableParameter {
  component_id: string;
  label: string;
  param: string;
  current: number;
  min: number;
  max: number;
  unit: string;
}

export interface ManufacturabilityReport {
  summary: ManufacturabilitySummary;
  opl: {
    coherence_length_um: number;
    filter_fwhm_nm: number;
    all_matched: boolean;
    geom_all_matched: boolean;
    max_geom_mismatch_um: number;
    max_total_mismatch_um: number;
    detector_reports: Array<{
      detector_id: string;
      label: string;
      num_interfering_paths: number;
      min_opl_mm: number;
      max_opl_mm: number;
      delta_geom_um: number;
      delta_substrate_um: number;
      delta_total_um: number;
      coherence_length_um: number;
      geom_matched: boolean;
      total_matched: boolean;
      status: 'ok' | 'warn_substrate' | 'error_geom';
      estimated_visibility_factor: number;
      target_mirror_id?: string | null;
      recommended_mirror_shift_um?: number | null;
      compensation_instruction: string;
    }>;
    mismatched_segments: Array<{
      x1: number;
      y1: number;
      x2: number;
      y2: number;
      apd_id: string;
      delta_opl_um: number;
      kind: string;
    }>;
    recommendations: string[];
  };
  mounts: {
    collision_count: number;
    tight_count: number;
    shared_rail_count: number;
    ok: boolean;
    issues: Array<{
      comp_a: string;
      comp_b: string;
      type_a: string;
      type_b: string;
      center_distance_mm: number;
      required_mm: number;
      clearance_mm: number;
      axis_mode: string;
      severity: 'collision' | 'tight' | 'shared_optic_note';
      advice: string;
    }>;
    component_flags: Record<string, 'collision' | 'tight'>;
  };
  tolerance_hotspots: Record<
    string,
    {
      component_id: string;
      param: string;
      recommended_max_tolerance: number;
      tolerance_label: string;
      unit: string;
      level: 'critical' | 'moderate' | 'relaxed';
      severity: string;
      impact_score: number;
    }
  >;
  beam_envelopes: Record<
    string,
    {
      wx_mm: number;
      wy_mm: number;
      z_mm: number;
      aperture_radius_mm: number;
      fill_ratio: number;
      clipping_risk: boolean;
    }
  >;
  clipping_warnings: Array<{
    component_id: string;
    type: string;
    beam_radius_mm: number;
    aperture_radius_mm: number;
    fill_ratio: number;
    advice: string;
  }>;
  build_order_map: Record<string, number>;
  assembly_stages: Array<{
    stage_id: number;
    title: string;
    summary: string;
    checkpoint: string;
    component_ids: string[];
    items: Array<{
      build_order: number;
      component_id: string;
      type: string;
      label: string;
      grid: [number, number];
      position_mm: { x: number; y: number; z: number };
      hardware: string;
      setting: string;
      tip: string;
    }>;
  }>;
  sweepable_parameters?: SweepableParameter[];
}

export interface Sweep2DResult {
  comp_x_id: string;
  comp_x_label: string;
  param_x: string;
  unit_x: string;
  comp_y_id: string;
  comp_y_label: string;
  param_y: string;
  unit_y: string;
  metric: string;
  grid_size: number;
  x_values: number[];
  y_values: number[];
  z_matrix: number[][];
  z_min: number;
  z_max: number;
  optimal: { x: number; y: number; value: number };
  current: { x: number; y: number };
  plateau_robustness: {
    area_fraction_95pct: number;
    width_x_95pct: number;
    width_y_95pct: number;
  };
}

export interface InverseDesignResult {
  goal_type: string;
  metric_name: string;
  synthesized_minimal_bench: boolean;
  robust_sigma_deg: number;
  before: {
    score: number;
    apd_probs: Record<string, number>;
    visibility: number;
    chsh_exact: number;
  };
  after: {
    score: number;
    apd_probs: Record<string, number>;
    visibility: number;
    chsh_exact: number;
    max_drift_at_sigma: number;
  };
  optimized_params: Array<{
    component_id: string;
    label: string;
    param: string;
    before: number;
    after: number;
    delta: number;
  }>;
  lens_recommendation?: {
    component_id: string;
    distance_from_source_mm: number;
    recommended_thorlabs_part: string;
    recommended_focal_mm: number;
  } | null;
  manufacturability_summary: ManufacturabilitySummary;
  applied?: boolean;
  observation?: Observation | null;
  verification?: VerificationReport | null;
}

export interface TaskSpec {
  task_id: string;
  title: string;
  title_en: string;
  tier: 'L1' | 'L2' | 'L3' | 'L4' | 'L5' | 'MULTIDOF' | 'SANDBOX';
  category: string;
  description: string;
  goal_summary: string;
  max_steps: number;
  max_photon_budget: number;
  max_integration_s: number;
  component_budget: Record<string, number>;
  max_total_components: number;
  hide_exact_probs: boolean;
  target_metadata: Record<string, unknown>;
  difficulty: number;
  tags: string[];
}

export interface TrajectorySummary {
  episode_id: string;
  task_id: string;
  tier: string;
  seed: number;
  actor_type: string;
  model_name: string;
  created_at: string;
  passed: boolean;
  final_reward: number;
  total_steps: number;
  photons_used: number;
  summary: string;
  violations: string[];
}

export interface TrajectoryStep {
  step_idx: number;
  timestamp: string;
  state_hash: string;
  thought: string;
  action: {
    action_type: string;
    params: Record<string, unknown>;
    thought: string;
  };
  observation_summary: Record<string, unknown>;
  bench_snapshot: BenchState;
  reward: number;
  cumulative_reward: number;
  verifier: VerificationReport | null;
  done: boolean;
}

export interface EpisodeTrajectory {
  episode_id: string;
  task_id: string;
  tier: string;
  seed: number;
  actor_type: string;
  model_name: string;
  created_at: string;
  updated_at: string;
  task_prompt: string;
  passed: boolean;
  final_reward: number;
  total_steps: number;
  photons_used: number;
  final_verification: VerificationReport | null;
  steps: TrajectoryStep[];
  metadata: Record<string, unknown>;
}

export interface BenchmarkAgentRow {
  model_name: string;
  episodes: number;
  passed: number;
  pass_at_1: number;
  mean_reward: number;
  mean_steps: number;
  hard_violation_rate: number;
  by_tier: Record<
    string,
    { episodes: number; passed: number; pass_rate: number; mean_reward: number; mean_steps: number }
  >;
  by_task: Array<{
    task_id: string;
    tier: string;
    episodes: number;
    passed: number;
    pass_rate: number;
    mean_reward: number;
    mean_steps: number;
  }>;
}

export interface BenchmarkReport {
  elapsed_s: number;
  total_episodes: number;
  throughput_eps_per_s: number;
  tasks_count: number;
  seeds: number[];
  leaderboard: BenchmarkAgentRow[];
  episode_ids: string[];
}

export interface ValidationLevel1Check {
  id: string;
  name: string;
  reference: string;
  passed: boolean;
  metrics: Record<string, number>;
  threshold: string;
}

export interface ValidationPaperCheck {
  id: string;
  year?: number;
  era?: string;
  group?: string;
  doi?: string;
  arxiv?: string;
  citation: string;
  title: string;
  devices_used: string[];
  passed: boolean;
  metrics: Record<string, number>;
  threshold: string;
  chart_type?: 'broome' | 'topo_compare' | 'xue_revival' | 'fedrizzi_fringe' | 'james_scaling' | 'bar_pair' | 'dual_line';
  x_label?: string;
  reference_bound?: number;
  method_note?: string;
  curve_a_label?: string;
  curve_b_label?: string;
  series?: Array<Record<string, number>>;
  trace?: Array<Record<string, number>>;
  fringes?: Array<Record<string, number>>;
  scaling?: Array<Record<string, number>>;
  bars?: Array<{ outcome: string; engine: number; qutip: number }>;
  points?: Array<{ x: number; a_eng: number; a_qt?: number; b_eng: number }>;
  decoherence_crossover?: Array<Record<string, number>>;
}

export interface ValidationLevel3Check {
  evidence_type: 'published_experiment' | 'literature_envelope' | 'synthetic_self_benchmark' | 'published_source_data';
  evidence_label_zh: string;
  reference_label?: string;
  source_reference_detail: string;
  unit: string;
  id: string;
  paper_id: string;
  citation: string;
  observable: string;
  hardware_profile: string;
  published_exp: number | null;
  published_err: number | null;
  envelope_center?: number;
  envelope_half_width?: number;
  ideal_twin: number;
  calibrated_twin_mean: number;
  calibrated_twin_std: number;
  ideal_gap_pct: number;
  calibrated_gap_pct: number;
  passed: boolean;
  note: string;
}

export interface AlignmentGuide {
  summary: {
    total_components: number;
    spdc_mode: string;
    detected_prob: number;
    global_visibility: number;
    snr_db: number;
    critical_count: number;
  };
  path_budget: {
    breadboard_mm: string;
    active_footprint_mm: string;
    beam_height_mm: number;
    wavelength_nm: number;
    if_bandwidth_fwhm_nm: number;
    coherence_length_um: number;
    path_matching_advice: string;
  };
  placement_bom: Array<{
    id: string;
    label: string;
    type: string;
    type_zh: string;
    grid: [number, number];
    pos_mm: { x_mm: number; y_mm: number; z_mm: number };
    m6_hole: string;
    recommended_hardware: string;
    setting_summary: string;
    alignment_tip: string;
  }>;
  sensitivities: Array<{
    component_id: string;
    label: string;
    type: string;
    pos_mm: string;
    parameter: string;
    probe_step: string;
    tvd_shift: number;
    power_loss_pct: number;
    visibility_shift: number;
    impact_score: number;
    recommended_max_tolerance: string;
    severity: 'CRITICAL' | 'HIGH' | 'MODERATE' | 'LOW';
  }>;
  alignment_sop: string[];
  hardware_profiles: Array<{
    id: string;
    name_zh: string;
    source_reference: string;
    waveplate_angle_sigma_deg: number;
    waveplate_retardance_sigma_deg: number;
    bd_mode_visibility: number;
  }>;
}

export interface ValidationReport {
  generated_at: string;
  elapsed_s: number;
  all_passed: boolean;
  summary: {
    level1_passed: number;
    level1_total: number;
    level2_passed: number;
    level2_total: number;
    level2_recent_passed?: number;
    level2_recent_total?: number;
    level3_passed?: number;
    level3_total?: number;
    total_passed: number;
    total_checks: number;
  };
  level1: {
    level: string;
    title: string;
    qutip_version: string;
    elapsed_s: number;
    passed_count: number;
    total_count: number;
    all_passed: boolean;
    checks: ValidationLevel1Check[];
  };
  level2: {
    level: string;
    title: string;
    elapsed_s: number;
    passed_count: number;
    total_count: number;
    recent_count?: number;
    recent_passed?: number;
    all_passed: boolean;
    by_group?: Record<string, { passed: number; total: number }>;
    papers: ValidationPaperCheck[];
  };
  level3?: {
    level: string;
    title: string;
    elapsed_s: number;
    passed_count: number;
    total_count: number;
    all_passed: boolean;
    published_exp_mean_gap_pct: number;
    synthetic_system_id_holdout_tvd_pct: number;
    mean_sim2real_gap_pct: number;
    checks: ValidationLevel3Check[];
  };
}

export interface Gaussian3DProfilePoint {
  component_id: string;
  type: string;
  z_mm: number;
  wx_mm: number;
  wy_mm: number;
  aperture_mm: number;
  x_axis_um: number;
  y_axis_um: number;
  clipping_transmission: number;
  strehl_sa: number;
  thermal_phase_deg: number;
}

export interface Gaussian3DCoupling {
  component_id: string;
  z_mm: number;
  coupler_f_mm: number;
  eta_total: number;
  eta_mode_overlap: number;
  eta_mode_x: number;
  eta_mode_y: number;
  eta_clipping: number;
  eta_spherical_aberration: number;
  focused_wx_um: number;
  focused_wy_um: number;
  target_fiber_w0_um: number;
  spot_offset_um: number;
}

export interface Gaussian3DResult {
  backend?: string;
  wavelength_nm: number;
  initial_waist_um: number;
  ambient_delta_temp_c: number;
  total_length_mm: number;
  final_wx_mm: number;
  final_wy_mm: number;
  astigmatism_ratio: number;
  cumulative_clipping: number;
  cumulative_strehl_sa: number;
  cumulative_thermal_phase_deg: number;
  recommended_coupler_f_mm: number;
  mode_matching_advice: string;
  thorlabs_lenses_used?: Array<{
    component_id: string;
    part_id: string;
    label: string;
    focal_mm: number;
    thickness_mm: number;
    aperture_mm: number;
  }>;
  thorlabs_catalog?: Array<{
    part_id: string;
    label: string;
    focal_mm: number;
    thickness_mm: number;
    diameter_mm: number;
  }>;
  couplings: Gaussian3DCoupling[];
  profile: Gaussian3DProfilePoint[];
  error?: string;
}

export interface HomResult {
  params: Record<string, number | boolean>;
  metrics: {
    hom_visibility: number;
    p_coinc_zero_delay: number;
    p_coinc_infinite_delay: number;
    dip_fwhm_fs: number;
    dip_fwhm_um: number;
    spectral_purity: number;
    schmidt_number_K: number;
    exchange_symmetry_overlap: number;
  };
  curve: Array<{ delay_fs: number; delay_um: number; coincidence_prob: number }>;
  jsa_heatmap: number[][];
  wl_axis_nm: number[];
}

export interface BosonSamplingOutcome {
  output_modes: number[];
  occupation: string;
  is_bunched: boolean;
  p_quantum: number;
  p_distinguishable: number;
  quantum_enhancement: number;
}

export interface BosonSamplingResult {
  backend?: string;
  network: string;
  network_label: string;
  n_photons: number;
  m_modes: number;
  input_modes: number[];
  indistinguishability: number;
  g2?: number;
  sum_p_quantum: number;
  sum_p_distinguishable: number;
  tvd_quantum_vs_distinguishable: number;
  bunched_prob_quantum: number;
  bunched_prob_distinguishable: number;
  strictly_suppressed_outcomes: number;
  total_outcomes: number;
  outcomes: BosonSamplingOutcome[];
}

export interface LgBeamMap {
  backend?: string;
  grid_size: number;
  prop_z_mm?: number;
  intensity: number[][];
  phase_rad: number[][];
}

export interface OamWalkResult {
  backend?: string;
  steps: number;
  q_charge: number;
  delta_deg: number;
  init_pol: string;
  metrics: {
    mean_l: number;
    std_l_quantum: number;
    std_l_classical: number;
    ballistic_ratio: number;
    total_prob: number;
  };
  distribution: Array<{ l: number; prob: number; s3_circular: number }>;
  lg_beam_map: LgBeamMap;
}

export interface OamCglmpResult {
  backend?: string;
  dim: number;
  oam_modes: number[];
  visibility: number;
  metrics: {
    cglmp_I_d: number;
    classical_local_bound: number;
    bell_violated: boolean;
    schmidt_number_K: number;
    oam_conservation_purity: number;
  };
  spiral_spectrum: Array<{ l: number; prob: number }>;
  correlation_matrix: number[][];
  lg_petal_preview: LgBeamMap;
}

export interface SystemIdSplitStats {
  uncalibrated_tvd_pct: number;
  calibrated_tvd_pct: number;
  poisson_floor_tvd_pct: number;
  dof: number;
  reduced_chi2: number | null;
  per_setting: Array<{
    setting_id: string;
    tvd: number;
    total_counts: number;
    p_exp: Record<string, number>;
    p_sim: Record<string, number>;
  }>;
}

export interface SystemIdResult {
  backend?: string;
  elapsed_s: number;
  converged: boolean;
  nfev: number;
  num_fitted_params: number;
  aic?: number | null;
  bic?: number | null;
  lmfit_report?: string;
  covariance_estimated: boolean;
  unidentifiable_params: string[];
  num_calibration_settings: number;
  num_holdout_settings: number;
  train: SystemIdSplitStats;
  holdout: SystemIdSplitStats | null;
  error_reduction_factor: number;
  fitted_params: Array<{
    component_id: string;
    component_type: string;
    parameter: string;
    unit: string;
    fitted_value: number;
    stderr: number | null;
    identifiable: boolean;
    uncertainty_1sigma: number | null;
  }>;
  true_faults_summary?: Record<string, number>;
  sample_csv?: string;
}

export interface QuantumSwitchBatteryResult {
  devices_used: string[];
  params: { depol_p: number; switch_visibility: number };
  metrics: {
    E_ICO_minus_engine: number;
    E_ICO_minus_qutip: number;
    E_ICO_plus_engine: number;
    E_DCO_engine: number;
    E_DCO_qutip: number;
    ergotropy_ICO_minus: number;
    ergotropy_DCO: number;
    ico_energy_boost_pct: number;
    p_postselect_minus: number;
    max_err_vs_qutip: number;
  };
  sweep: Array<{ p: number; e_ico_minus: number; e_dco: number; ergotropy_ico: number }>;
}

export interface CausalBellResult {
  target_error: number;
  joint_probability_axes: string[];
  joint_probabilities: number[][][][][][][][];
  devices_used: string[];
  visibility: number;
  metrics: {
    I_VBC_ICO: number;
    I_VBC_DCO_dephased: number;
    vbc_term1_a1_to_a2: number;
    vbc_term2_a2_to_a1: number;
    vbc_term3_chsh_win: number;
    max_norm_err: number;
    vbc_definite_causal_bound: number;
    S_causal_ICO: number;
    S_causal_DCO_dephased: number;
    definite_causal_bound: number;
    causal_inequality_violated: boolean;
    tsirelson_quantum_max: number;
  };
  sweep: Array<{ visibility: number; I_VBC_ICO: number; I_VBC_DCO_dephased: number; s_ico: number; s_dco: number; causal_bound: number }>;
}

export interface ContextualityTradeoffResult {
  devices_used: string[];
  params: { theta_deg: number; visibility: number };
  metrics: {
    chi_KCBS: number;
    S_CHSH: number;
    monogamy_sum: number;
    monogamy_bound: number;
    monogamy_obeyed: boolean;
    max_observed_sum: number;
    kcbs_at_0deg: number;
    chsh_at_90deg: number;
  };
  sweep: Array<{ theta_deg: number; chi_kcbs: number; s_chsh: number; monogamy_sum: number }>;
}

export interface PlacedOptic {
  hardware_role: 'fixed' | 'adjustable';
  walkoff_offset_mm?: number;
  physical_id: string;
  type: ComponentType;
  logical_node_ids: string[];
  hole_mm: number[];
  hole_xy: number[];
  beam_axes_mm: number[][];
  hardware_class: 'free_space_m6' | 'fiber_rf_envelope';
  vertical_clearance_mm: number;
  narrow_strip_spec?: {clear_width_mm: number; adjustment_margin_mm: number};
}

export interface DualBlueprint {
  installable: boolean;
  readiness: {
    topology_verified: boolean;
    mechanical_clearance_verified: boolean;
    interface_and_calibration_ready: boolean;
    lab_bench_verified: boolean;
  };
  placeholder_ids: string[];
  export_ok: boolean;
  schematic_svg: string;
  physical_mm_svg: string;
  physical_layout_summary: {
    breadboard_mm: number[];
    physical_optics: PlacedOptic[];
    metrics: {logical_node_count: number; physical_optic_count: number};
    conflicts: {code: string; message: string}[];
  };
}

export interface DesignKey {
  task_id: string;
  solver_name: string;
  seed: number;
  verification_hash: string;
}

export interface LearningMetrics {
  across_initializations?: Record<string, {mean: number; std: number; ci95: number[]}>;
  n: number;
  pass_rate: number;
  mean_return: number;
  mean_fidelity: number;
  mean_physics_score: number;
  invalid_action_rate: number;
}

export interface LearningProof {
  init_seeds?: number[];
  experiments: Record<string, Record<string, Record<string, LearningMetrics>>>;
}

export interface FrontierReport {
  design_keys: DesignKey[];
  rows: {task_id: string; solver_name: string; n: number; physics_pass_rate: number;
    manufacturable_pass_rate: number; build_ready_rate: number; mean_sim_calls: number;
    failure_taxonomy: Record<string, number>}[];
}


export type DesignFamily = 'target_state' | 'target_povm' | 'target_distribution' | 'target_transfer';
export type CustomDesignSpec = { family: DesignFamily } & Record<string, unknown>;

export interface PublishedCurve {
  panel: string;
  step: number;
  points: { position: number; experiment: number; errorbar: number | null; prediction: number; calibrated: number }[];
}
interface PublishedSplit {
  uncalibrated_tvd: number;
  calibrated_tvd: number;
  uncalibrated_chi2_per_dof: number | null;
  calibrated_chi2_per_dof: number | null;
  curves: PublishedCurve[];
}
export interface PublishedCalibration {
  doi: string;
  sha256: string;
  url: string;
  train: PublishedSplit;
  holdout: PublishedSplit;
}

export type RayPreset = 'fabry_perot' | 'triangular_sagnac' | 'bowtie_ring';

export interface ContinuousRayResult {
  detectors: { T: number; R: number };
  total_power: number;
  fsr_hz: number | null;
  phase_scan: { phase_deg: number; detectors: { T: number; R: number } }[];
  svg: string;
}

export interface PaperResult {
  task_id: string;
  citation: string;
  doi: string;
  system: string;
  contract: string;
  error_metric: string;
  scores: Record<string, { physics_pass_rate: number; build_ready_rate: number; mean_error: number | null }>;
}

export interface PaperReport {
  seeds: number[];
  solvers: string[];
  tasks: PaperResult[];
  supplement: PaperResult;
}

export interface DiscoveryCampaign {
  task_id: string;
  seed: number;
  stop_reason: string;
  candidate_mse: number | null;
  baseline_mse: number;
  eval_count: number;
  pruned_count: number;
  intervention_passed: boolean;
  curve: {rho: number; delta: number; neutral_mse: number; complete_mse: number}[];
  crossover: string | null;
}

export interface DiscoverySummary {
  source: 'latest_run' | 'frozen';
  evidence_status: string;
  scope: string;
  campaigns: DiscoveryCampaign[];
}

export interface ExplorationArena {
  arena_id: string;
  title: string;
  photon_budget: number;
}
export interface ExplorationSessionSummary {
  session_id: string;
  arena_id: string;
  step_index: number;
  done: boolean;
  budget_remaining: { photon_trials: number; steps: number };
  photon_budget: number;
  verdict: string | null;
  created_at: string;
}
export interface ExplorationStep {
  step_index: number;
  human_title: string;
  human_summary: string;
  action: { action_type: string };
  budget_remaining: ExplorationSessionSummary['budget_remaining'];
  reward: number;
  bench_snapshot: BenchState;
  metric_snapshot: { candidate_mse: number | null; best_baseline_mse: number | null; best_baseline?: string };
  intervention_diff: null | {
    intervention_type: string; metric: string; signed_delta: number;
    baseline_reading: Record<string, unknown>; intervened_reading: Record<string, unknown>;
  };
  result: { error_code?: string; hypothesis_id?: number; statement?: string; predicted_interval?: number[]; expected_sign?: number };
  falsification_gates: Record<string, { passed: boolean; status?: string; reason?: string }>;
  verdict_card: null | { verdict: string; reason?: string; seal_sha256?: string;
    completed_rebuilds?: number; mean_signed_delta?: number; directional_lcb?: number;
    discovery_score?: number; beats_baseline?: boolean; novel_topology?: boolean;
    paired_stats?: Record<string, { relative_improvement_mean: number; lcb_95: number }> };
}
export interface ExplorationTrace {
  observation: { arena_id: string; budget_remaining: ExplorationStep['budget_remaining']; current_bench_summary: { bench: BenchState } };
  history: ExplorationStep[];
  done: boolean;
}
