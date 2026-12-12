import type {
  ExplorationArena, ExplorationSessionSummary, ExplorationTrace,
  ContinuousRayResult, RayPreset,
  AlignmentGuide, DualBlueprint, FrontierReport, DesignKey, LearningProof, PaperReport, DiscoverySummary,
  BenchState,
  BenchmarkReport,
  BosonSamplingResult,
  CausalBellResult,
  CustomDesignSpec,
  DesignFamily,
  ComponentMeta,
  ContextualityTradeoffResult,
  EpisodeTrajectory,
  Gaussian3DResult,
  HomResult,
  InverseDesignResult,
  ManufacturabilityReport,
  OamCglmpResult,
  OamWalkResult,
  PaperTemplateInfo,
  PresetInfo,
  QuantumSwitchBatteryResult,
  SessionResponse,
  SharedWorkspaceSummary,
  Sweep2DResult,
  SystemIdResult, PublishedCalibration,
  TaskSpec,
  TrajectorySummary,
  ValidationReport,
  VerificationReport,
} from './types';

export async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { 'Content-Type': 'application/json', ...(init?.headers || {}) },
    ...init,
  });
  if (!res.ok) {
    const text = await res.text();
    let msg = `HTTP ${res.status}`;
    try {
      const parsed = JSON.parse(text);
      msg = Array.isArray(parsed.detail)
        ? parsed.detail.map((issue: { loc: (string | number)[]; msg: string }) =>
            issue.loc.join('.') + ': ' + issue.msg).join(' · ')
        : parsed.detail?.message || parsed.detail || parsed.message || msg;
    } catch {
      if (text) msg = text.slice(0, 200);
    }
    throw new Error(msg);
  }
  return (await res.json()) as T;
}

export const api = {
  explorationArenas: () => request<ExplorationArena[]>('/api/exploration/arenas?include_multidof=true'),
  explorationTraces: () => request<{ traces: ExplorationTrace[] }>('/api/exploration/traces/latest'),
  explorationSessions: (signal: AbortSignal) =>
    request<ExplorationSessionSummary[]>('/api/exploration/sessions', { signal }),
  explorationSession: (id: string, signal: AbortSignal) =>
    request<ExplorationTrace>(`/api/exploration/sessions/${id}?compact=false`, { signal }),
  startExploration: (arena_id: string) =>
    request<{ session_id: string }>('/api/exploration/sessions', { method: 'POST', body: JSON.stringify({ arena_id }) }),
  runExploration: (id: string) =>
    request<ExplorationTrace>(`/api/exploration/sessions/${id}/run-demo`, { method: 'POST' }),
  explorationTopology: (bench: BenchState, signal: AbortSignal) =>
    request<{ source: string; target: string }[]>('/api/exploration/topology', { method: 'POST', body: JSON.stringify({ bench }), signal }),
  fromBench: (bench: BenchState, seed = 42) =>
    request<SessionResponse>(`/api/sessions/from-bench?seed=${seed}`, { method: 'POST', body: JSON.stringify({ bench }) }),
  continuousRay: (preset: RayPreset, params: Record<string, number>, signal: AbortSignal) =>
    request<ContinuousRayResult>('/api/physics/continuous-ray', {
      method: 'POST', body: JSON.stringify({ preset, params }), signal,
    }),
  getDiscoveryTracks: () => request<{phase2_gates: string[]}>('/api/discovery/tracks'),
  getDiscoverySummary: () => request<DiscoverySummary>('/api/discovery/rehearsal?summary=true'),
  getPaperBenchmark: () => request<PaperReport>('/api/benchmarks/paper-generalization'),
  getFrontierTasks: () => request<TaskSpec[]>('/api/frontier/tasks'),
  selectSetting: (id: string, setting_id: string) => request<SessionResponse>(`/api/sessions/${id}/select-setting`, {
    method: 'POST', body: JSON.stringify({setting_id}),
  }),
  getDualBlueprint: (id: string) => request<DualBlueprint>(`/api/sessions/${id}/dual-blueprint`),
  getFrontierBenchmark: () => request<FrontierReport>('/api/frontier/benchmark/latest'),
  runFrontierBenchmark: (tasks: string[]) => request<FrontierReport>('/api/frontier/benchmark', {
    method: 'POST', body: JSON.stringify({ tasks }),
  }),
  getFrontierDesign: (key: DesignKey) => {
    const query = new URLSearchParams({ ...key, seed: String(key.seed) });
    return request<{ bench: BenchState }>(`/api/frontier/benchmark/design?${query}`);
  },
  getLearningProof: () => request<LearningProof>('/api/rl/learning-proof'),
  getCatalog: () => request<ComponentMeta[]>('/api/catalog'),
  getPresets: () => request<PresetInfo[]>('/api/presets'),
  getPaperTemplates: () => request<PaperTemplateInfo[]>('/api/paper-templates'),
  getTasks: (seed = 42, tier?: string) =>
    request<TaskSpec[]>(`/api/tasks?include_frontier=true&include_multidof=true&seed=${seed}${tier ? `&tier=${tier}` : ''}`),

  sampleCustomTask: (family: DesignFamily, seed: number, holdout_topology: boolean) =>
    request<CustomDesignSpec>('/api/custom-tasks/sample', {
      method: 'POST', body: JSON.stringify({ family, seed, holdout_topology }),
    }),
  createSession: (payload: {
    custom_spec?: CustomDesignSpec;
    task_id?: string | null;
    preset_id?: string | null;
    seed?: number;
    actor_type?: string;
    model_name?: string;
  }) =>
    request<SessionResponse>('/api/sessions', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  stepSession: (
    sessionId: string,
    payload: { action_type: string; params: Record<string, unknown>; thought?: string }
  ) =>
    request<SessionResponse>(`/api/sessions/${sessionId}/step`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  verifySession: (sessionId: string) =>
    request<VerificationReport>(`/api/sessions/${sessionId}/verify`, { method: 'POST' }),

  saveTrajectory: (sessionId: string) =>
    request<{ saved: boolean; episode_id: string; steps: number }>(
      `/api/sessions/${sessionId}/save-trajectory`,
      { method: 'POST' }
    ),

  importBench: (sessionId: string, bench: BenchState) =>
    request<SessionResponse>(`/api/sessions/${sessionId}/import-bench`, {
      method: 'POST',
      body: JSON.stringify({ bench }),
    }),

  getAlignmentGuide: (sessionId: string) =>
    request<AlignmentGuide>(`/api/sessions/${sessionId}/alignment-guide`),

  getManufacturability: (sessionId: string) =>
    request<ManufacturabilityReport>(`/api/sessions/${sessionId}/manufacturability`),

  runSweep2D: (
    sessionId: string,
    payload: {
      comp_x_id: string;
      param_x: string;
      comp_y_id: string;
      param_y: string;
      grid_size?: number;
      metric?: string;
    }
  ) =>
    request<Sweep2DResult>(`/api/sessions/${sessionId}/sweep-2d`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  runInverseDesign: (
    sessionId: string,
    payload: {
      goal_type: string;
      target_distribution?: number[];
      target_state?: string;
      target_bloch?: number[];
      robust_sigma_deg?: number;
      apply?: boolean;
    }
  ) =>
    request<InverseDesignResult>(`/api/sessions/${sessionId}/inverse-design`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  listWorkspaces: () => request<SharedWorkspaceSummary[]>('/api/workspaces'),

  saveWorkspace: (payload: {
    session_id: string;
    name: string;
    description?: string;
    created_by?: string;
    model_name?: string;
    source_paper_id?: string | null;
    notes?: string;
  }) =>
    request<{ design_id: string; name: string }>('/api/workspaces', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  loadWorkspace: (sessionId: string, designId: string) =>
    request<SessionResponse & { design: { design_id: string; name: string } }>(
      `/api/sessions/${sessionId}/load-workspace/${designId}`,
      { method: 'POST' }
    ),

  deleteWorkspace: (designId: string) =>
    request<{ deleted: boolean }>(`/api/workspaces/${designId}`, { method: 'DELETE' }),

  createSessionFromTrajectory: (episodeId: string, stepIdx?: number) =>
    request<SessionResponse & { source_episode_id: string; source_task_id: string; source_model_name: string }>(
      `/api/sessions/from-trajectory/${episodeId}${stepIdx !== undefined ? `?step_idx=${stepIdx}` : ''}`,
      { method: 'POST' }
    ),

  applyHardwareProfile: (sessionId: string, profileId: string, seed = 42) =>
    request<SessionResponse & { profile_id: string }>(
      `/api/sessions/${sessionId}/apply-hardware-profile`,
      {
        method: 'POST',
        body: JSON.stringify({ profile_id: profileId, seed }),
      }
    ),

  autoSolve: (sessionId: string, agentName = 'expert') =>
    request<SessionResponse & { trajectory: EpisodeTrajectory }>(
      `/api/sessions/${sessionId}/auto-solve`,
      {
        method: 'POST',
        body: JSON.stringify({ agent_name: agentName }),
      }
    ),

  listTrajectories: (filters?: { tier?: string; actor_type?: string; passed?: string }) => {
    const qs = new URLSearchParams();
    if (filters?.tier) qs.set('tier', filters.tier);
    if (filters?.actor_type) qs.set('actor_type', filters.actor_type);
    if (filters?.passed === 'true' || filters?.passed === 'false') qs.set('passed', filters.passed);
    const q = qs.toString();
    return request<{
      stats: {
        total_trajectories: number;
        total_passed: number;
        total_steps: number;
        by_tier: Record<string, { total: number; passed: number }>;
        by_actor: Record<string, number>;
      };
      items: TrajectorySummary[];
    }>(`/api/trajectories${q ? `?${q}` : ''}`);
  },

  getTrajectory: (episodeId: string) =>
    request<EpisodeTrajectory>(`/api/trajectories/${episodeId}`),

  simulateTrajectoryStep: (episodeId: string, stepIdx: number) =>
    request<{
      step: EpisodeTrajectory['steps'][number];
      simulation: {
        beams: SessionResponse['observation']['beams'];
        apds: SessionResponse['observation']['apds'];
        global_visibility: number;
        snr_db: number;
        pump_suppression_ok: boolean;
      };
    }>(`/api/trajectories/${episodeId}/simulate-step/${stepIdx}`, { method: 'POST' }),

  deleteTrajectory: (episodeId: string) =>
    request<{ deleted: boolean }>(`/api/trajectories/${episodeId}`, { method: 'DELETE' }),

  previewDatasetExport: (fmt: 'raw' | 'sft' | 'dpo' | 'grpo') =>
    request<{ meta: { format: string; records: number }; preview_lines: string[]; byte_size: number }>(
      `/api/datasets/export?fmt=${fmt}`
    ),

  runBenchmark: (payload: {
    task_ids?: string[] | null;
    seeds: number[];
    agent_names: string[];
    max_workers: number;
    save_trajectories: boolean;
  }) =>
    request<BenchmarkReport>('/api/benchmarks/run', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getBenchmarkHistory: () => request<BenchmarkReport[]>('/api/benchmarks/history'),

  getValidationLatest: () => request<ValidationReport | { available: false; message: string }>('/api/validation/latest'),
  runValidation: () => request<ValidationReport>('/api/validation/run', { method: 'POST' }),

  getSessionGaussian3D: (
    sessionId: string,
    opts?: {
      initial_waist_um?: number;
      ambient_delta_temp_c?: number;
      lens_tilt_deg?: number;
      fc_offset_um?: number;
      coupler_f_mm?: number | null;
      thorlabs_lens_part?: string | null;
    }
  ) => {
    const qs = new URLSearchParams();
    if (opts?.initial_waist_um !== undefined) qs.set('initial_waist_um', String(opts.initial_waist_um));
    if (opts?.ambient_delta_temp_c !== undefined) qs.set('ambient_delta_temp_c', String(opts.ambient_delta_temp_c));
    if (opts?.lens_tilt_deg !== undefined) qs.set('lens_tilt_deg', String(opts.lens_tilt_deg));
    if (opts?.fc_offset_um !== undefined) qs.set('fc_offset_um', String(opts.fc_offset_um));
    if (opts?.coupler_f_mm !== undefined && opts.coupler_f_mm !== null) qs.set('coupler_f_mm', String(opts.coupler_f_mm));
    if (opts?.thorlabs_lens_part) qs.set('thorlabs_lens_part', opts.thorlabs_lens_part);
    const q = qs.toString();
    return request<Gaussian3DResult>(`/api/sessions/${sessionId}/gaussian-3d${q ? `?${q}` : ''}`);
  },

  runGaussian3D: (payload: {
    preset_id?: string;
    initial_waist_um?: number;
    ambient_delta_temp_c?: number;
    lens_tilt_deg?: number;
    fc_offset_um?: number;
    coupler_f_mm?: number | null;
    thorlabs_lens_part?: string | null;
  }) =>
    request<Gaussian3DResult>('/api/physics/gaussian-3d', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  runHom: (payload: {
    crystal_length_mm?: number;
    pump_fwhm_nm?: number;
    filter_s_fwhm_nm?: number;
    filter_i_fwhm_nm?: number;
    filter_detune_nm?: number;
    bs_reflectivity?: number;
    pol_angle_diff_deg?: number;
    temporal_compensation?: boolean;
  }) =>
    request<HomResult>('/api/physics/hom', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  runBosonSampling: (payload: {
    network: string;
    indistinguishability: number;
    g2?: number;
    seed?: number;
    only_collision_free?: boolean;
  }) =>
    request<BosonSamplingResult>('/api/physics/boson-sampling', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  runOamWalk: (payload: {
    steps: number;
    q?: number;
    delta_deg: number;
    coin_qwp_deg: number;
    coin_hwp_deg?: number;
    init_pol: string;
    prop_z_mm?: number;
  }) =>
    request<OamWalkResult>('/api/physics/oam-walk', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  runOamCglmp: (payload: {
    dim: number;
    spiral_bandwidth_sigma: number;
    visibility: number;
    optimize_procrustean: boolean;
    prop_z_mm?: number;
  }) =>
    request<OamCglmpResult>('/api/physics/oam-cglmp', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  runBlindCalibration: (seed: number = 2026) =>
    request<SystemIdResult>('/api/calibration/blind-demo', {
      method: 'POST',
      body: JSON.stringify({ seed }),
    }),

  runPublishedCalibration: () =>
    request<PublishedCalibration>('/api/calibration/published-source-data/run', { method: 'POST' }),

  runMultiDofPublishedCalibration: () =>
    request<{ count: number; datasets: Record<string, any> }>('/api/calibration/multidof', { method: 'POST' }),

  getInventorTargets: () =>
    request<Array<{ id: string; title: string; dof: string; works_with_xue_13: boolean; goal_summary: string; threshold: number }>>(
      '/api/inventor/targets',
    ),

  runExperimentInventor: (spec: {
    target_family: string;
    inventory_profile: 'full_dof' | 'xue_13';
    seed: number;
    max_evals: number;
    angle_sigma_deg: number;
    phase_sigma_deg: number;
  }) =>
    request<any>('/api/inventor/run', {
      method: 'POST',
      body: JSON.stringify(spec),
    }),

  runSystemIdCsv: (payload: { preset_id: string; csv_text: string; reg_weight?: number }) =>
    request<SystemIdResult>('/api/calibration/system-id', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  runQuantumSwitchBattery: (payload: { depol_p: number; switch_visibility: number }) =>
    request<QuantumSwitchBatteryResult>('/api/physics/quantum-switch-battery', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  runCausalBell: (payload: { visibility: number }) =>
    request<CausalBellResult>('/api/physics/causal-bell', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  runContextualityTradeoff: (payload: { theta_deg: number; visibility: number }) =>
    request<ContextualityTradeoffResult>('/api/physics/contextuality-tradeoff', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
};
