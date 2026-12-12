import { DofPills } from './components/MultiDofPanels';
import React, { useEffect, useMemo, useState } from 'react';
import { api } from './api';
import { AdvancedOpticsView, type AdvancedSubTab } from './components/AdvancedOpticsView';
import type { DesignKey, CustomDesignSpec } from './types';
import { ExplorationView } from './components/ExplorationView';
import { InventorView } from './components/InventorView';
import { BenchmarksView } from './components/BenchmarksView';
import { CurriculumView } from './components/CurriculumView';
import { InspectorPanel, type InspectorTabId } from './components/InspectorPanel';
import {
  ComponentGlyph,
  IconBench,
  IconBenchmark,
  IconExplore,
  IconCurriculum,
  IconOptics,
  IconTrajectory,
  IconValidate,
  IconWave,
} from './components/OpticIcons';
import { OpticalBenchCanvas } from './components/OpticalBenchCanvas';
import { TrajectoriesView } from './components/TrajectoriesView';
import { ValidationView } from './components/ValidationView';
import type {
  BenchState,
  DualBlueprint,
  CanvasOverlays,
  ComponentMeta,
  ComponentType,
  InverseDesignResult,
  ManufacturabilityReport,
  Observation,
  PaperTemplateInfo,
  PresetInfo,
  SharedWorkspaceSummary,
  SimulationMeta,
  TaskSpec,
  VerificationReport,
} from './types';

type PageId = 'bench' | 'exploration' | 'inventor' | 'advanced' | 'curriculum' | 'trajectories' | 'benchmarks' | 'validation';

const CATEGORY_ORDER = [
  { key: 'source_filter', title: '光源与滤波' },
  { key: 'polarization_interferometry', title: '偏振与干涉操控' },
  { key: 'beam_coupling', title: '光束传输与耦合' },
  { key: 'detection', title: '单光子探测' },
] as const;

const EXTENSION_GROUPS = [
  { key: 'spatial_modes', title: 'OAM 空间模式', types: ['QPLATE', 'SLM', 'DOVE', 'OAM_SORTER'] },
  { key: 'time_bins', title: '时间箱与电光调制', types: ['DELAY_LINE', 'EOM'] },
  { key: 'frequency_bins', title: '频率箱与光栅', types: ['PULSE_SHAPER', 'WDM'] },
  { key: 'quadratures', title: '连续变量压缩与零差', types: ['SQUEEZER', 'HOMODYNE'] },
];

export default function App() {
  const [page, setPage] = useState<PageId>('bench');
  const [advancedSubTab, setAdvancedSubTab] = useState<AdvancedSubTab>('gaussian');
  const [catalog, setCatalog] = useState<ComponentMeta[]>([]);
  const [presets, setPresets] = useState<PresetInfo[]>([]);
  const [paperTemplates, setPaperTemplates] = useState<PaperTemplateInfo[]>([]);
  const [sharedDesigns, setSharedDesigns] = useState<SharedWorkspaceSummary[]>([]);
  const [tasks, setTasks] = useState<TaskSpec[]>([]);

  const [mode, setMode] = useState<'sandbox' | 'challenge'>('sandbox');
  const [presetId, setPresetId] = useState<string>('quantum_walk_3step');
  const [customSpec, setCustomSpec] = useState<CustomDesignSpec>();
  const [taskId, setTaskId] = useState<string>('l1_qw_coin_calibration');
  const [seed, setSeed] = useState<number>(42);

  const [sessionId, setSessionId] = useState<string>('');
  const [obs, setObs] = useState<Observation | null>(null);
  const [blueprint, setBlueprint] = useState<DualBlueprint | null>(null);
  const [blueprintError, setBlueprintError] = useState('');
  useEffect(() => {
    let active = true;
    setBlueprint(null);
    setBlueprintError('');
    if (sessionId && obs) api.getDualBlueprint(sessionId)
      .then(data => { if (active) setBlueprint(data); })
      .catch(error => { if (active) setBlueprintError(String(error)); });
    return () => { active = false; };
  }, [sessionId, obs?.bench]);
  const [verification, setVerification] = useState<VerificationReport | null>(null);
  const [simMeta, setSimMeta] = useState<SimulationMeta | undefined>(undefined);
  const [manufacturability, setManufacturability] = useState<ManufacturabilityReport | null>(null);
  const [overlays, setOverlays] = useState<CanvasOverlays>({
    buildOrder: true,
    opl: true,
    tolerance: false,
    footprint: false,
  });
  const [activeStageId, setActiveStageId] = useState<number | null>(null);

  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [armedType, setArmedType] = useState<ComponentType | null>(null);
  const [hoverCell, setHoverCell] = useState<{ x: number; y: number } | null>(null);
  const [inspectorTab, setInspectorTab] = useState<InspectorTabId>('detect');
  const [activeHardwareProfile, setActiveHardwareProfile] = useState<string>('ideal');
  const [photonFlow, setPhotonFlow] = useState<boolean>(true);
  const [thoughtDraft, setThoughtDraft] = useState<string>('');

  const [busy, setBusy] = useState<boolean>(false);
  const [toast, setToast] = useState<{ kind: 'info' | 'err'; text: string } | null>(null);

  const catalogMap = useMemo(() => new Map(catalog.map((c) => [c.type, c])), [catalog]);

  const showToast = (text: string, kind: 'info' | 'err' = 'info') => {
    setToast({ text, kind });
    setTimeout(() => setToast((cur) => (cur?.text === text ? null : cur)), 3400);
  };

  useEffect(() => {
    if (!sessionId) return;
    const close = () => {
      void fetch(`/api/sessions/${sessionId}`, { method: 'DELETE', keepalive: true }).catch(() => {});
    };
    const onPageHide = (event: PageTransitionEvent) => {
      if (!event.persisted) close();
    };
    window.addEventListener('pagehide', onPageHide);
    return () => {
      window.removeEventListener('pagehide', onPageHide);
      close();
    };
  }, [sessionId]);

  const startSession = async (opts: {
    nextMode: 'sandbox' | 'challenge';
    nextPreset?: string;
    nextTask?: string;
    nextSeed?: number;
    customSpec?: CustomDesignSpec;
  }) => {
    setBusy(true);
    try {
      const m = opts.nextMode;
      const p = opts.nextPreset ?? presetId;
      const t = opts.nextTask ?? taskId;
      const s = opts.nextSeed ?? seed;
      const design = opts.customSpec ?? (m === 'challenge' && t === taskId ? customSpec : undefined);
      const res = await api.createSession({
        custom_spec: design,
        task_id: m === 'challenge' && !design ? t : null,
        preset_id: m === 'sandbox' ? p : null,
        seed: s,
        actor_type: 'human',
        model_name: 'human-physicist',
      });
      setMode(m);
      setPresetId(p);
      setCustomSpec(design);
      setTaskId(design ? 'custom_' + design.family : t.startsWith('custom_') ? 'l1_qw_coin_calibration' : t);
      setSeed(s);
      setSessionId(res.session_id);
      setObs(res.observation);
      setVerification(res.verification);
      setSimMeta(res.simulation_meta);
      setSelectedId(null);
      setArmedType(null);
      setActiveStageId(null);
      setThoughtDraft('');
      setActiveHardwareProfile('ideal');
      if (m === 'challenge' || p.startsWith('dof_')) {
        setInspectorTab('detect');
      }
    } catch (err) {
      if (opts.customSpec) throw err;
      showToast(err instanceof Error ? err.message : '初始化实验台失败', 'err');
    } finally {
      setBusy(false);
    }
  };

  const refreshWorkspaces = async () => {
    try {
      const ws = await api.listWorkspaces();
      setSharedDesigns(ws);
    } catch {
      // Ignore transient workspace fetch errors
    }
  };

  useEffect(() => {
    const boot = async () => {
      try {
        const [cat, pre, papers, ws, tks] = await Promise.all([
          api.getCatalog(),
          api.getPresets(),
          api.getPaperTemplates().catch(() => []),
          api.listWorkspaces().catch(() => [] as SharedWorkspaceSummary[]),
          api.getTasks(42),
        ]);
        setCatalog(cat);
        setPresets(pre);
        setPaperTemplates(papers);
        setSharedDesigns(ws);
        setTasks(tks);
        await startSession({ nextMode: 'sandbox', nextPreset: 'quantum_walk_3step', nextSeed: 42 });
      } catch (err) {
        showToast(err instanceof Error ? err.message : '无法连接物理仿真后端', 'err');
      }
    };
    void boot();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Keep live physical manufacturability diagnostics synchronized with bench state
  useEffect(() => {
    setManufacturability(null);
    if (!sessionId || !obs) return;
    let cancelled = false;
    void api
      .getManufacturability(sessionId)
      .then((diag) => {
        if (!cancelled) setManufacturability(diag);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [sessionId, obs?.bench]);

  const executeStep = async (actionType: string, params: Record<string, unknown>, explicitThought?: string) => {
    if (!sessionId) return;
    setBusy(true);
    try {
      const usedThought = explicitThought !== undefined ? explicitThought : thoughtDraft.trim();
      const res = await api.stepSession(sessionId, {
        action_type: actionType,
        params,
        thought: usedThought,
      });
      setObs(res.observation);
      setVerification(res.verification);
      if (res.simulation_meta) setSimMeta(res.simulation_meta);
      if (usedThought) setThoughtDraft('');
      if (res.observation.last_action_result?.ok === false) {
        showToast(res.observation.last_action_result.message || '操作被物理约束拒绝', 'err');
      } else if (res.terminated || res.truncated) {
        setInspectorTab('rlvr');
        showToast(
          res.verification?.passed
            ? `RLVR 验证通过 (PASS · R=${res.verification.total_reward.toFixed(3)})，轨迹已自动保存`
            : `已提交验证 (${res.verification?.summary || 'FAIL'})，轨迹已保存`,
          res.verification?.passed ? 'info' : 'err'
        );
      }
    } catch (err) {
      showToast(err instanceof Error ? err.message : '执行动作失败', 'err');
    } finally {
      setBusy(false);
    }
  };

  // Keyboard shortcuts on Optical Bench: R rotate, Delete/Backspace remove, Esc cancel arming
  useEffect(() => {
    if (page !== 'bench') return;
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      if (e.key === 'Escape') {
        setArmedType(null);
        setSelectedId(null);
      } else if ((e.key === 'r' || e.key === 'R') && selectedId && !busy && obs && !obs.done) {
        void executeStep('rotate_component', { component_id: selectedId });
      } else if ((e.key === 'Delete' || e.key === 'Backspace') && selectedId && !busy && obs && !obs.done) {
        const comp = obs.bench.components.find((c) => c.id === selectedId);
        if (comp && (!comp.locked || obs.tier === 'SANDBOX')) {
          void executeStep('remove_component', { component_id: selectedId });
          setSelectedId(null);
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [page, selectedId, busy, obs, sessionId]);

  const handleAutoSolve = async () => {
    if (!sessionId || mode !== 'challenge') return;
    setBusy(true);
    try {
      const res = await api.autoSolve(sessionId, 'expert');
      setSessionId(res.session_id);
      setObs(res.observation);
      setVerification(res.verification);
      if (res.simulation_meta) setSimMeta(res.simulation_meta);
      setInspectorTab('rlvr');
      showToast(
        `物理专家求解完成：${res.verification?.passed ? 'PASS' : 'FAIL'} (R=${res.verification?.total_reward.toFixed(3)}，${res.trajectory.total_steps} 步)，已写入轨迹库`,
        res.verification?.passed ? 'info' : 'err'
      );
    } catch (err) {
      showToast(err instanceof Error ? err.message : '自动求解失败', 'err');
    } finally {
      setBusy(false);
    }
  };

  const handleImportBench = async (bench: BenchState) => {
    if (!sessionId) return;
    setBusy(true);
    try {
      const res = await api.importBench(sessionId, bench);
      setObs(res.observation);
      setVerification(res.verification);
      showToast('已载入自定义光路 JSON 配置');
    } catch (err) {
      showToast(err instanceof Error ? err.message : '导入失败', 'err');
    } finally {
      setBusy(false);
    }
  };

  const handleApplyHardwareProfile = async (profileId: string) => {
    if (!sessionId) return;
    setBusy(true);
    try {
      const res = await api.applyHardwareProfile(sessionId, profileId, seed);
      setObs(res.observation);
      setSimMeta(res.simulation_meta);
      setActiveHardwareProfile(profileId);
      showToast(`已切换硬件误差包络：${profileId}`);
    } catch (err) {
      showToast(err instanceof Error ? err.message : '切换硬件包络失败', 'err');
    } finally {
      setBusy(false);
    }
  };

  const handleSaveTrajectory = async () => {
    if (!sessionId) return;
    setBusy(true);
    try {
      const res = await api.saveTrajectory(sessionId);
      showToast(`轨迹 ${res.episode_id} 已保存 (${res.steps} 步)`);
    } catch (err) {
      showToast(err instanceof Error ? err.message : '保存轨迹失败', 'err');
    } finally {
      setBusy(false);
    }
  };

  const handleSaveToSharedWorkspace = async () => {
    if (!sessionId) return;
    const defaultTitle = paperTemplates.find((p) => p.paper_id === presetId)?.short_name || presetId;
    const name = window.prompt('请输入共享方案名称（Agent 通过 MCP 也可直接读取与优化）：', `实验台方案 · ${defaultTitle}`);
    if (!name || !name.trim()) return;
    setBusy(true);
    try {
      const saved = await api.saveWorkspace({
        session_id: sessionId,
        name: name.trim(),
        created_by: 'human',
        model_name: 'human-physicist',
        source_paper_id: paperTemplates.some((p) => p.paper_id === presetId) ? presetId : null,
      });
      await refreshWorkspaces();
      showToast(`已发布至人机共享方案库：${saved.name} (${saved.design_id})`);
    } catch (err) {
      showToast(err instanceof Error ? err.message : '保存共享方案失败', 'err');
    } finally {
      setBusy(false);
    }
  };

  const handleSelectPresetOrWorkspace = async (value: string) => {
    if (value.startsWith('ws:')) {
      const designId = value.slice(3);
      if (!sessionId) return;
      setBusy(true);
      try {
        const res = await api.loadWorkspace(sessionId, designId);
        setPresetId(value);
        setObs(res.observation);
        setVerification(res.verification);
        if (res.simulation_meta) setSimMeta(res.simulation_meta);
        setSelectedId(null);
        setActiveStageId(null);
        showToast(`已载入人机共享方案：${res.design.name}`);
      } catch (err) {
        showToast(err instanceof Error ? err.message : '载入共享方案失败', 'err');
      } finally {
        setBusy(false);
      }
      return;
    }
    await startSession({ nextMode: 'sandbox', nextPreset: value });
  };

  const handleOpenPaperOnBench = async (paperId: string) => {
    setPage('bench');
    await startSession({ nextMode: 'sandbox', nextPreset: paperId });
    setInspectorTab('lab');
    showToast(`已将论文光路 ${paperId} 载入 2D M6 实验台并开启分步搭建引导`);
  };

  const handleLoadDesign = async (key: DesignKey) => {
    const { bench } = await api.getFrontierDesign(key);
    await openBench(bench, key.seed);
  };

  const openBench = async (bench: BenchState, sourceSeed = 42) => {
    const res = await api.fromBench(bench, sourceSeed);
    setSessionId(res.session_id);
    setMode('sandbox');
    setSeed(sourceSeed);
    setPresetId('blank');
    setObs(res.observation);
    setVerification(res.verification);
    setSimMeta(res.simulation_meta);
    setManufacturability(null);
    setActiveStageId(null);
    setSelectedId(null);
    setArmedType(null);
    setActiveHardwareProfile('ideal');
    setThoughtDraft('');
    setInspectorTab('lab');
    setPage('bench');
  };

  const handleOpenTrajectoryOnBench = async (episodeId: string, stepIdx: number) => {
    setBusy(true);
    try {
      const res = await api.createSessionFromTrajectory(episodeId, stepIdx);
      setPage('bench');
      setMode('sandbox');
      setSessionId(res.session_id);
      setObs(res.observation);
      setVerification(res.verification);
      if (res.simulation_meta) setSimMeta(res.simulation_meta);
      setSelectedId(null);
      setActiveStageId(null);
      setInspectorTab('lab');
      showToast(`已载入轨迹 ${episodeId} 第 ${stepIdx + 1} 步方案，可直接查看搭建向导或导出 1:1 蓝图`);
    } catch (err) {
      showToast(err instanceof Error ? err.message : '载入轨迹方案失败', 'err');
    } finally {
      setBusy(false);
    }
  };

  const handleAppliedInverseBench = (res: InverseDesignResult) => {
    if (res.observation) setObs(res.observation);
    if (res.verification) setVerification(res.verification);
    showToast(`SciPy 稳健逆向编译已应用至实验台 (${res.metric_name}: ${res.before.score.toFixed(4)} → ${res.after.score.toFixed(4)})`);
  };

  const loadablePaperIdSet = useMemo(() => new Set(paperTemplates.map((p) => p.paper_id)), [paperTemplates]);
  const paperOnly = paperTemplates.filter(p => !presets.some(preset => preset.id === p.paper_id));

  const activeStageHighlightIds = useMemo(() => {
    if (activeStageId === null || !manufacturability) return null;
    const st = manufacturability.assembly_stages.find((s) => s.stage_id === activeStageId);
    return st ? new Set(st.component_ids) : null;
  }, [activeStageId, manufacturability]);

  const openWorkbench = () => {
    setAdvancedSubTab('multidof');
    setPage('advanced');
  };

  const groupedCatalog = useMemo(() => {
    return [...CATEGORY_ORDER.map((cat) => ({
      ...cat,
      items: catalog.filter((c) => c.category === cat.key),
    })), ...EXTENSION_GROUPS.map(group => ({
      ...group, items: catalog.filter(item => group.types.includes(item.type)),
    }))];
  }, [catalog]);

  const firstWaveplate = obs?.bench.components.find((c) => c.type === 'HWP' || c.type === 'QWP');

  return (
    <div className="app-shell">
      {/* Primary Workstation Navigation Bar */}
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">
            <IconWave size={18} />
          </div>
          <div>
            <h1 className="brand-title">量光孪生 · LiangGuang Twin</h1>
            <div className="brand-sub">自由空间量子光学数字孪生 &amp; RLVR 环境平台</div>
          </div>
        </div>

        <nav className="nav-tabs" aria-label="主工作区切换">
          <button className={`nav-tab ${page === 'bench' ? 'active' : ''}`} onClick={() => setPage('bench')}>
            <IconBench /> 实验台
          </button>
          <button className={`nav-tab ${page === 'exploration' ? 'active' : ''}`} onClick={() => setPage('exploration')}>
            <IconExplore /> Agent 探索
          </button>
          <button className={`nav-tab ${page === 'inventor' ? 'active' : ''}`} onClick={() => setPage('inventor')}>
            <IconWave /> AI 发明
          </button>
          <button className={`nav-tab ${page === 'advanced' ? 'active' : ''}`} onClick={() => setPage('advanced')}>
            <IconOptics /> 前沿光学与标定
          </button>
          <button className={`nav-tab ${page === 'curriculum' ? 'active' : ''}`} onClick={() => setPage('curriculum')}>
            <IconCurriculum /> 任务题库 ({tasks.length})
          </button>
          <button className={`nav-tab ${page === 'trajectories' ? 'active' : ''}`} onClick={() => setPage('trajectories')}>
            <IconTrajectory /> 轨迹与数据
          </button>
          <button className={`nav-tab ${page === 'benchmarks' ? 'active' : ''}`} onClick={() => setPage('benchmarks')}>
            <IconBenchmark /> 评测中心
          </button>
          <button className={`nav-tab ${page === 'validation' ? 'active' : ''}`} onClick={() => setPage('validation')}>
            <IconValidate /> 物理验证
          </button>
        </nav>

        <div className="topbar-meta">
          <span className="pill">
            <span className="status-dot live" />
            权威 Python 物理内核
          </span>
          {obs && (
            <span className="pill mono">
              <span className="status-dot rec" />
              REC · {obs.step} 步
            </span>
          )}
        </div>
      </header>

      {toast && (
        <div
          className="error-strip"
          style={
            toast.kind === 'info'
              ? { background: 'var(--status-pass-bg)', borderColor: 'rgba(52,211,153,0.35)', color: '#a7f3d0' }
              : undefined
          }
        >
          <span>{toast.text}</span>
          <button className="btn btn-ghost btn-sm" onClick={() => setToast(null)}>
            关闭
          </button>
        </div>
      )}

      {/* VIEW 1: INTERACTIVE OPTICAL BENCH & RLVR CHALLENGE */}
      {page === 'bench' && obs && (
        <>
          <div className="bench-toolbar">
            <div className="toolbar-group">
              <div className="segmented" role="group" aria-label="实验模式">
                <button
                  className={mode === 'sandbox' ? 'active' : ''}
                  onClick={() => void startSession({ nextMode: 'sandbox' })}
                >
                  自由实验台
                </button>
                <button
                  className={mode === 'challenge' ? 'active' : ''}
                  onClick={() => void startSession({ nextMode: 'challenge' })}
                >
                  RLVR 挑战模式
                </button>
              </div>

              {mode === 'sandbox' ? (
                <select
                  className="select"
                  disabled={busy}
                  aria-label="实验模板与论文光路"
                  style={{ maxWidth: 320 }}
                  value={presetId}
                  onChange={(e) => e.target.value === 'open-multidof' ? openWorkbench() : void handleSelectPresetOrWorkspace(e.target.value)}
                >
                  {['core', 'multi_dof'].map(group => (
                    <optgroup key={group} label={group === 'core' ? '核心实验预设' : '多自由度前沿实验 (v3.1)'}>
                      {presets.filter(p => (p.group ?? 'core') === group).map(p => (
                        <option key={p.id} value={p.id}>{p.name}</option>
                      ))}
                    </optgroup>
                  ))}
                  <option value="open-multidof">打开全自由度实验台 (8-DOF)</option>
                  {paperOnly.length > 0 && (
                    <optgroup label={`2015–2026 论文光路 (${paperOnly.length})`}>
                      {paperOnly.map((pt) => (
                        <option key={pt.paper_id} value={pt.paper_id}>
                          {pt.name}
                        </option>
                      ))}
                    </optgroup>
                  )}
                  {sharedDesigns.length > 0 && (
                    <optgroup label={`人机共享方案库 (${sharedDesigns.length})`}>
                      {sharedDesigns.map((sd) => (
                        <option key={sd.design_id} value={`ws:${sd.design_id}`}>
                          [{sd.created_by === 'agent' ? 'Agent' : '人工'}] {sd.name}
                        </option>
                      ))}
                    </optgroup>
                  )}
                </select>
              ) : (
                <>
                  <select
                    className="select"
                    aria-label="RLVR 挑战任务"
                    value={taskId}
                    style={{ maxWidth: 310 }}
                    onChange={(e) => void startSession({ nextMode: 'challenge', nextTask: e.target.value })}
                  >
                    {customSpec && <option value={taskId}>自定义目标 · {customSpec.family}</option>}
                    {['L1', 'L2', 'L3', 'L4', 'L5', 'MULTIDOF'].map(tier => (
                      <optgroup key={tier} label={tier === 'L5' ? 'L5 · 薛鹏组前沿从零搭建 (6)' : tier}>
                        {tasks.filter(task => task.tier === tier).map(task =>
                          <option key={task.task_id} value={task.task_id}>{task.title}</option>
                        )}
                      </optgroup>
                    ))}
                  </select>
                  <label style={{ display: 'inline-flex', alignItems: 'center', gap: 4, fontSize: 11.5, color: 'var(--text-secondary)' }}>
                    Seed
                    <input
                      type="number"
                      className="input input-num"
                      style={{ width: 62 }}
                      value={seed}
                      onChange={(e) => setSeed(Number.isFinite(e.target.valueAsNumber) ? e.target.valueAsNumber : 42)}
                    />
                  </label>
                  <button
                    className="btn btn-sm"
                    disabled={busy}
                    onClick={() => void startSession({ nextMode: 'challenge', nextTask: taskId, nextSeed: seed })}
                  >
                    重置环境
                  </button>
                </>
              )}
            </div>

            <div className="toolbar-group">
              <button
                className={`btn ${photonFlow ? 'btn-pass' : ''}`}
                onClick={() => setPhotonFlow((v) => !v)}
              >
                <span className={`status-dot ${photonFlow ? 'live' : ''}`} />
                {photonFlow ? '光子流运行中' : '光子流已暂停'}
              </button>
              <button
                className="btn"
                disabled={busy || obs.done || !firstWaveplate}
                onClick={() => {
                  const sel = obs.bench.components.find(
                    (c) => c.id === selectedId && (c.type === 'HWP' || c.type === 'QWP')
                  );
                  const target = sel || firstWaveplate;
                  if (target) {
                    setInspectorTab('detect');
                    void executeStep('scan_waveplate', { component_id: target.id, num_points: 37 });
                  }
                }}
              >
                波片扫描
              </button>
              {mode === 'sandbox' && (
                <>
                  <button className="btn" disabled={busy} onClick={() => void handleSaveToSharedWorkspace()}>
                    存至共享库
                  </button>
                  <a
                    className="btn btn-primary"
                    href={blueprint?.export_ok ? 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(blueprint.physical_mm_svg) : undefined}
                    aria-disabled={!blueprint?.export_ok}
                    download="physical_mm.svg"
                    style={{ textDecoration: 'none' }}
                  >
                    1:1 搭建蓝图 SVG
                  </a>
                </>
              )}
              {mode === 'challenge' && (
                <>
                  {obs.tier !== 'L5' && <button className="btn" disabled={busy} onClick={() => void handleAutoSolve()}>
                    物理专家演示
                  </button>}
                  <button
                    className="btn btn-primary"
                    disabled={busy || obs.done}
                    onClick={() => void executeStep('submit_solution', {})}
                  >
                    提交 RLVR 验收
                  </button>
                </>
              )}
            </div>
          </div>

          <div className="bench-workspace">
            {/* Left Rail: Laboratory equipment */}
            <aside className="equipment-rail">
              <div className="rail-header">
                <h2 className="rail-title">实验器材库 ({catalog.length})</h2>
                {armedType && (
                  <button className="btn btn-ghost btn-sm" onClick={() => setArmedType(null)}>
                    取消放置
                  </button>
                )}
              </div>
              <div className="rail-scroll">
                {groupedCatalog.map((group) => (
                  <div key={group.key}>
                    {group.key === 'source_filter' && <h3 className="inventory-title">核心台面器件 · 13</h3>}
                    {group.key === 'spatial_modes' && <h3 className="inventory-title">多自由度扩展器件 · 10</h3>}
                    <div className="cat-label">{group.title}</div>
                    {group.items.map((item) => {
                      const inChallenge = mode === 'challenge';
                      const hasBudget = !inChallenge || (obs.remaining_components[item.type] ?? 0) > 0;
                      const rem = obs.remaining_components[item.type] ?? 0;
                      const isArmed = armedType === item.type;
                      return (
                        <button
                          key={item.type}
                          type="button"
                          className={`equip-item ${isArmed ? 'armed' : ''}`}
                          disabled={!hasBudget || obs.done}
                          draggable={hasBudget && !obs.done}
                          onDragStart={(e) => {
                            e.dataTransfer.setData('application/x-optic-type', item.type);
                            e.dataTransfer.effectAllowed = 'copy';
                          }}
                          onClick={() => setArmedType(isArmed ? null : item.type)}
                        >
                          <div className="equip-icon-box">
                            <ComponentGlyph type={item.type} size={20} />
                          </div>
                          <div className="equip-info">
                            <div className="equip-head">
                              <span className="equip-name">{item.name_zh}</span>
                              {inChallenge && (
                                <span className={`pill mono ${rem > 0 ? '' : 'pill-fail'}`} style={{ fontSize: 10, padding: '0 5px' }}>
                                  余 {rem}
                                </span>
                              )}
                            </div>
                            <div className="equip-desc">{item.category === 'multi_dof' ? item.name_en : item.short_desc}</div>
                          </div>
                        </button>
                      );
                    })}
                  </div>
                ))}
              </div>
            </aside>

            {/* Center Stage: Task Brief + Thought Bar + 16×9 M6 Optical Breadboard */}
            <main className="bench-center">
              {mode === 'challenge' && (
                <div className="task-brief-strip">
                  <div className="task-brief-text">
                    <span className={`pill pill-tier-${obs.tier}`} style={{ marginRight: 8 }}>{obs.tier}</span>
                    <strong>{tasks.find((t) => t.task_id === obs.task_id)?.title || obs.task_id}：</strong>
                    {tasks.find((t) => t.task_id === obs.task_id)?.goal_summary}
                  </div>
                  <div className="toolbar-group" style={{ flexShrink: 0 }}>
                    <span className="pill mono">
                      剩余步数 {obs.remaining_steps}/{obs.max_steps}
                    </span>
                    {obs.max_integration_s > 0 && (
                      <span className="pill pill-warn mono">
                        预算 {obs.integration_used_s.toFixed(2)}s / {obs.max_integration_s}s
                      </span>
                    )}
                    {verification && (
                      <span className={`pill ${verification.passed ? 'pill-pass' : 'pill-fail'} mono`}>
                        R={verification.total_reward.toFixed(3)}
                      </span>
                    )}
                  </div>
                </div>
              )}

              {/* Silent Recorder Thought / Reasoning Annotation Bar */}
              <div className="thought-bar">
                <span style={{ fontSize: 11.5, color: 'var(--text-muted)', whiteSpace: 'nowrap' }}>
                  轨迹推理笔记
                </span>
                <input
                  className="input"
                  placeholder="可选：在执行下一步调参或扫描前记录物理假设（自动写入 SFT/DPO 轨迹 Thought 字段）"
                  value={thoughtDraft}
                  onChange={(e) => setThoughtDraft(e.target.value)}
                />
                {armedType && (
                  <span className="pill" style={{ borderColor: 'var(--accent-primary)', color: '#93c5fd' }}>
                    点击空白网格放置 {armedType}
                  </span>
                )}
              </div>

              <div className="canvas-legend">
                <div className="overlay-bar" role="group" aria-label="搭建辅助叠加层">
                  <span style={{ fontSize: 11, color: 'var(--text-muted)', marginRight: 2 }}>搭建图层</span>
                  {(
                    [
                      ['buildOrder', '搭建顺序 ①②③'],
                      ['opl', '光程差 OPL'],
                      ['tolerance', '公差热区'],
                      ['footprint', '占空与光斑'],
                    ] as const
                  ).map(([key, lbl]) => (
                    <button
                      key={key}
                      type="button"
                      className={`overlay-toggle ${overlays[key] ? 'active' : ''}`}
                      onClick={() => setOverlays((prev) => ({ ...prev, [key]: !prev[key] }))}
                    >
                      {lbl}
                    </button>
                  ))}
                  {manufacturability && (
                    <button
                      type="button"
                      className={`pill mono ${
                        manufacturability.summary.verdict === 'READY_TO_BUILD'
                          ? 'pill-pass'
                          : manufacturability.summary.verdict === 'NEEDS_COMPENSATION'
                          ? 'pill-warn'
                          : 'pill-fail'
                      }`}
                      style={{ cursor: 'pointer', fontSize: 10.5 }}
                      onClick={() => setInspectorTab('lab')}
                    >
                      {manufacturability.summary.verdict_zh} · ΔOPL {manufacturability.summary.max_opl_mismatch_um.toFixed(0)}μm
                    </button>
                  )}
                </div>
                <div className="legend-items">
                  <span className="legend-swatch">
                    <span className="swatch-line" style={{ background: 'var(--optic-pump)' }} />
                    405nm 泵浦
                  </span>
                  <span className="legend-swatch">
                    <span className="swatch-line" style={{ background: 'var(--optic-h)' }} />
                    |H⟩
                  </span>
                  <span className="legend-swatch">
                    <span className="swatch-line" style={{ background: 'var(--optic-v)' }} />
                    |V⟩
                  </span>
                  <span className="legend-swatch">
                    <span className="swatch-line" style={{ background: 'var(--optic-super)' }} />
                    叠加态
                  </span>
                </div>
              </div>

              <div className="canvas-stage">
                <OpticalBenchCanvas key={sessionId}
                  bench={obs.bench}
                  physicalOptics={blueprint?.physical_layout_summary?.physical_optics}
                  schematicSvg={blueprint?.schematic_svg}
                  settingsDisabled={busy || obs.tier !== 'SANDBOX'}
                  onSetting={async (id) => {
                    setBusy(true);
                    try {
                      const result = await api.selectSetting(sessionId, id);
                      setObs(result.observation);
                      setVerification(result.verification);
                    } catch (error) { showToast(String(error), 'err'); }
                    finally { setBusy(false); }
                  }}
                  beams={obs.beams}
                  apds={obs.apds}
                  selectedId={selectedId}
                  armedType={armedType}
                  photonFlow={photonFlow}
                  readOnly={obs.done}
                  manufacturability={manufacturability}
                  overlays={overlays}
                  highlightIds={activeStageHighlightIds}
                  onSelect={(id) => {
                    setSelectedId(id);
                    if (id) setInspectorTab('params');
                  }}
                  onPlaceAt={(type, x, y, z) => {
                    setArmedType(null);
                    void executeStep('place_component', { type, x, y, z });
                  }}
                  onMoveComponent={(id, x, y) => {
                    void executeStep('move_component', { component_id: id, x, y });
                  }}
                  onHoverCell={setHoverCell}
                />
              </div>

              <footer className="status-strip">
                <DofPills tags={obs.active_dofs ?? ['pol', 'path_2d']} entangled={obs.multidof?.hyperentangled_dofs} />
                <div className="toolbar-group">
                  <span className="status-kv">
                    台幅 <strong className="mono">{blueprint?.export_ok ? blueprint.physical_layout_summary.breadboard_mm.join(' × ') + ' mm' : '待编译'}</strong>
                  </span>
                  <span className="status-kv">
                    实物数 <strong className="mono">{blueprint?.export_ok ? blueprint.physical_layout_summary.physical_optics.length : '—'}</strong>
                  </span>
                  <span className="status-kv">
                    逻辑格{' '}
                    <strong className="mono">
                      {hoverCell
                        ? `(${hoverCell.x}, ${hoverCell.y})`
                        : '(--, --)'}
                    </strong>
                  </span>
                </div>
                {obs.multidof?.cv ? <div className="toolbar-group">
                  <span className="status-kv">真空方差 <strong className="mono">1 SNU</strong></span>
                  <span className="status-kv">零拍探测 <strong className="mono">{Object.keys(obs.multidof.cv.detectors).length} 路</strong></span>
                </div> : <div className="toolbar-group">
                  <span className="status-kv">
                    可见度 V <strong className="mono">{obs.global_visibility > 0 ? `${(obs.global_visibility * 100).toFixed(1)}%` : '隐藏'}</strong>
                  </span>
                  <span className="status-kv">
                    总概率 ΣP <strong className="mono">{simMeta?.total_detected_prob != null ? `${(simMeta.total_detected_prob * 100).toFixed(1)}%` : '--'}</strong>
                  </span>
                  <span className="status-kv">
                    SNR <strong className="mono">{obs.snr_db.toFixed(1)} dB</strong>
                  </span>
                  <span className="status-kv">
                    泵浦滤除{' '}
                    <strong style={{ color: obs.pump_suppression_ok ? 'var(--status-pass)' : 'var(--status-fail)' }}>
                      {obs.pump_suppression_ok ? '正常 (DM+IF)' : '泵浦泄漏'}
                    </strong>
                  </span>
                </div>}
              </footer>
            </main>

            {/* Right Rail: Analytics / Parameters / Manufacturability & Blueprint / Inverse Design / RLVR */}
            <InspectorPanel
              blueprint={blueprint}
              blueprintError={blueprintError}
              sessionId={sessionId}
              obs={obs}
              verification={verification}
              simMeta={simMeta}
              manufacturability={manufacturability}
              activeStageId={activeStageId}
              onSelectStage={setActiveStageId}
              catalogMap={catalogMap}
              selectedId={selectedId}
              activeTab={inspectorTab}
              onTabChange={setInspectorTab}
              onSelectComponent={setSelectedId}
              onElevation={(component, z) => void executeStep('move_component', {component_id: component.id, x: component.x, y: component.y, z})}
              onUpdateParam={(componentId, params) => void executeStep('set_param', { component_id: componentId, params })}
              onApplyBatchOps={(operations, thought) => void executeStep('batch_edit', { operations }, thought)}
              onAppliedInverseBench={handleAppliedInverseBench}
              onRotate={(componentId) => void executeStep('rotate_component', { component_id: componentId })}
              onRemove={(componentId) => {
                void executeStep('remove_component', { component_id: componentId });
                setSelectedId(null);
              }}
              onScanWaveplate={(componentId) =>
                void executeStep('scan_waveplate', { component_id: componentId, num_points: 37 })
              }
              onMeasureCounts={(integrationTimeS) =>
                void executeStep('measure_counts', { integration_time_s: integrationTimeS })
              }
              onMeasureChsh={() =>
                void executeStep('measure_chsh', { hwp_a_id: 'hwp_a', hwp_b_id: 'hwp_b', integration_time_s: 0.28 })
              }
              onSubmitTomography={(rhoRe, rhoIm) =>
                void executeStep('submit_tomography', { rho_re: rhoRe, rho_im: rhoIm })
              }
              onSubmitEstimate={(phaseDeg) => void executeStep('submit_estimate', { phase_deg: phaseDeg })}
              onSubmitChsh={(sEstimate, isEntangled) =>
                void executeStep('submit_chsh', { s_estimate: sEstimate, is_entangled: isEntangled })
              }
              onSaveTrajectory={() => void handleSaveTrajectory()}
              onImportBench={(b) => void handleImportBench(b)}
              onApplyHardwareProfile={(pid) => void handleApplyHardwareProfile(pid)}
              onOpenAdvancedGaussian={() => {
                setAdvancedSubTab('gaussian');
                setPage('advanced');
              }}
              activeHardwareProfile={activeHardwareProfile}
              busy={busy}
            />
          </div>
        </>
      )}

      {page === 'advanced' && <AdvancedOpticsView presets={presets} onLoadPreset={id => {
        setPage('bench');
        void startSession({nextMode: 'sandbox', nextPreset: id});
      }} sessionId={sessionId} initialSubTab={advancedSubTab} />}

      {page === 'curriculum' && (
        <CurriculumView onOpenWorkbench={openWorkbench}
          tasks={tasks}
          seed={seed}
          onSeedChange={setSeed}
          onLaunchCustom={async (spec) => {
            await startSession({ nextMode: 'challenge', customSpec: spec, nextSeed: seed });
            setPage('bench');
          }}
          onLaunchTask={(tid, s) => {
            setPage('bench');
            void startSession({ nextMode: 'challenge', nextTask: tid, nextSeed: s });
          }}
        />
      )}

      {page === 'exploration' && <ExplorationView onOpen={openBench} />}

      {page === 'inventor' && <InventorView onOpenBench={openBench} />}

      {page === 'trajectories' && (
        <TrajectoriesView onOpenTrajectoryOnBench={(epId, stepIdx) => void handleOpenTrajectoryOnBench(epId, stepIdx)} />
      )}

      {page === 'benchmarks' && <BenchmarksView tasks={tasks} onLoad={handleLoadDesign} />}

      {page === 'validation' && (
        <ValidationView
          loadablePaperIds={loadablePaperIdSet}
          onOpenPaperOnBench={(pid) => void handleOpenPaperOnBench(pid)}
        />
      )}
    </div>
  );
}
