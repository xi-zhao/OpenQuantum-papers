import { MultiDofPanels } from './MultiDofPanels';
import { parameterLabel, SchemaField } from './SchemaField';
import { DualBlueprintPanel } from './FrontierPanels';
import React, { useEffect, useState } from 'react';
import { api } from '../api';
import type {
  AlignmentGuide,
  BenchState,
  DualBlueprint,
  ComponentMeta,
  Gaussian3DResult,
  InverseDesignResult,
  ManufacturabilityReport,
  Observation,
  SimulationMeta,
  VerificationReport,
} from '../types';
import { CoincidenceMatrix, StokesEllipsePlot, WaveplateScanChart } from './AnalyticsPlots';
import { DesignSweepPanel } from './DesignSweepPanel';
import { IconLock } from './OpticIcons';

export type InspectorTabId = 'detect' | 'params' | 'lab' | 'design' | 'rlvr';

interface InspectorPanelProps {
  blueprint: DualBlueprint | null;
  blueprintError: string;
  sessionId: string;
  obs: Observation;
  verification: VerificationReport | null;
  simMeta?: SimulationMeta;
  manufacturability: ManufacturabilityReport | null;
  activeStageId: number | null;
  onSelectStage: (stageId: number | null) => void;
  catalogMap: Map<string, ComponentMeta>;
  selectedId: string | null;
  activeTab: InspectorTabId;
  onTabChange: (t: InspectorTabId) => void;
  onSelectComponent: (id: string) => void;
  onElevation: (component: BenchState["components"][number], z: number) => void;
  onUpdateParam: (componentId: string, params: Record<string, unknown>) => void;
  onApplyBatchOps: (operations: Array<Record<string, unknown>>, thought?: string) => void;
  onAppliedInverseBench: (res: InverseDesignResult) => void;
  onRotate: (componentId: string) => void;
  onRemove: (componentId: string) => void;
  onScanWaveplate: (componentId: string) => void;
  onMeasureCounts: (integrationTimeS: number) => void;
  onMeasureChsh: () => void;
  onSubmitTomography: (rhoRe: number[][], rhoIm: number[][]) => void;
  onSubmitEstimate: (phaseDeg: number) => void;
  onSubmitChsh: (sEstimate: number, isEntangled: boolean) => void;
  onSaveTrajectory: () => void;
  onImportBench: (bench: BenchState) => void;
  onApplyHardwareProfile: (profileId: string) => void;
  onOpenAdvancedGaussian?: () => void;
  activeHardwareProfile: string;
  busy: boolean;
}

export function InspectorPanel({
  blueprint, blueprintError,
  sessionId,
  obs,
  verification,
  simMeta,
  manufacturability,
  activeStageId,
  onSelectStage,
  catalogMap,
  selectedId,
  activeTab,
  onTabChange,
  onSelectComponent,
  onElevation,
  onUpdateParam,
  onApplyBatchOps,
  onAppliedInverseBench,
  onRotate,
  onRemove,
  onScanWaveplate,
  onMeasureCounts,
  onMeasureChsh,
  onSubmitTomography,
  onSubmitEstimate,
  onSubmitChsh,
  onSaveTrajectory,
  onImportBench,
  onApplyHardwareProfile,
  onOpenAdvancedGaussian,
  activeHardwareProfile,
  busy,
}: InspectorPanelProps) {
  const [selectedApdId, setSelectedApdId] = useState<string | null>(null);
  const [scanTargetId, setScanTargetId] = useState<string>('');
  const [intTime, setIntTime] = useState<number>(0.25);

  // Lab Alignment Guide + 3D Gaussian ABCD summary state
  const [alignGuide, setAlignGuide] = useState<AlignmentGuide | null>(null);
  const [gauss3d, setGauss3d] = useState<Gaussian3DResult | null>(null);
  const [loadingGuide, setLoadingGuide] = useState(false);

  useEffect(() => {
    if (activeTab !== 'lab' || !sessionId) return;
    setLoadingGuide(true);
    void Promise.all([
      api.getAlignmentGuide(sessionId).then((g) => setAlignGuide(g)),
      api.getSessionGaussian3D(sessionId).then((g3) => setGauss3d(g3)),
    ])
      .catch(() => {})
      .finally(() => setLoadingGuide(false));
  }, [activeTab, sessionId, obs.step, obs.state_hash]);

  // L3 submission inputs
  const [s1In, setS1In] = useState('0.00');
  const [s2In, setS2In] = useState('0.00');
  const [s3In, setS3In] = useState('0.00');
  const [phaseEst, setPhaseEst] = useState('0.0');
  const [chshEst, setChshEst] = useState('2.65');
  const [chshEnt, setChshEnt] = useState(true);

  // Sandbox JSON import/export
  const [showJsonDrawer, setShowJsonDrawer] = useState(false);
  const [jsonText, setJsonText] = useState('');
  const [jsonErr, setJsonErr] = useState('');

  const selectedComp = obs.bench.components.find((c) => c.id === selectedId) || null;
  const selectedMeta = selectedComp ? catalogMap.get(selectedComp.type) : undefined;
  const sourceKind = selectedComp?.type === 'PPKTP' ? selectedComp.params.source_kind : undefined;
  const schemas = selectedMeta?.param_schemas.slice() ?? [];
  if (sourceKind === 'fock' || sourceKind === 'tmsv') {
    const fock = sourceKind === 'fock';
    schemas.push({
      name: fock ? 'fock_photons' : 'p', label: fock ? 'Fock 态光子数 n' : '每脉冲至少一对的概率 p',
      label_en: '', kind: fock ? 'int' : 'float', default: fock ? 1 : Math.tanh(Number(selectedComp?.params.r ?? 0.3)) ** 2,
      unit: '', options: [], description: '',
    });
  }
  const waveplates = obs.bench.components.filter((c) => c.type === 'HWP' || c.type === 'QWP');
  const effectiveScanId = scanTargetId && waveplates.some((w) => w.id === scanTargetId) ? scanTargetId : waveplates[0]?.id || '';

  const totalApdCounts = Math.max(1, obs.apds.reduce((s, a) => s + a.counts, 0));
  const totalApdProb = obs.apds.reduce((s, a) => s + a.exact_prob, 0);
  const activeApd =
    obs.apds.find((a) => a.detector_id === (selectedApdId || selectedId)) ||
    [...obs.apds].sort((a, b) => b.counts - a.counts)[0] ||
    null;

  const multi = obs.multidof;
  const cv = multi?.cv;
  const isNoisyL3 = obs.tier === 'L3' || obs.task_id === 'l4_faulty_bench_to_qst';
  const isQstTask = obs.task_id === 'l3_single_qubit_qst' || obs.task_id === 'l4_faulty_bench_to_qst';
  const isPhaseTask = obs.task_id === 'l3_adaptive_phase_estimation';
  const isBellCertTask = obs.task_id === 'l3_two_qubit_bell_certification';
  const optic = blueprint?.export_ok ? blueprint.physical_layout_summary.physical_optics.find(o => selectedId && o.logical_node_ids.includes(selectedId)) : undefined;
  const isEntangled = simMeta?.spdc_mode === 'entangled' || obs.coincidences.length > 0;

  const handleSubmitStokesQst = () => {
    const s1 = Number(s1In) || 0;
    const s2 = Number(s2In) || 0;
    const s3 = Number(s3In) || 0;
    const norm = Math.sqrt(s1 * s1 + s2 * s2 + s3 * s3);
    const scale = norm > 1 ? 1 / norm : 1;
    const a1 = s1 * scale;
    const a2 = s2 * scale;
    const a3 = s3 * scale;
    // rho = 0.5 * (I + s1*Z + s2*X + s3*Y)
    const rhoRe = [
      [0.5 * (1 + a1), 0.5 * a2],
      [0.5 * a2, 0.5 * (1 - a1)],
    ];
    const rhoIm = [
      [0, -0.5 * a3],
      [0.5 * a3, 0],
    ];
    onSubmitTomography(rhoRe, rhoIm);
  };

  return (
    <aside className="inspector-rail">
      <div className="inspector-tabs" role="tablist">
        <button
          role="tab"
          aria-selected={activeTab === 'detect'}
          className={`inspector-tab ${activeTab === 'detect' ? 'active' : ''}`}
          onClick={() => onTabChange('detect')}
        >
          探测
        </button>
        <button
          role="tab"
          aria-selected={activeTab === 'params'}
          className={`inspector-tab ${activeTab === 'params' ? 'active' : ''}`}
          onClick={() => onTabChange('params')}
        >
          器件参数
        </button>
        <button
          role="tab"
          aria-selected={activeTab === 'lab'}
          className={`inspector-tab ${activeTab === 'lab' ? 'active' : ''}`}
          onClick={() => onTabChange('lab')}
        >
          搭建自检
        </button>
        <button
          role="tab"
          aria-selected={activeTab === 'design'}
          className={`inspector-tab ${activeTab === 'design' ? 'active' : ''}`}
          onClick={() => onTabChange('design')}
        >
          逆向相图
        </button>
        <button
          role="tab"
          aria-selected={activeTab === 'rlvr'}
          className={`inspector-tab ${activeTab === 'rlvr' ? 'active' : ''}`}
          onClick={() => onTabChange('rlvr')}
        >
          RLVR
        </button>
      </div>

      <div className="inspector-body">
        {obs.warnings.map((w, i) => (
          <div key={i} className="warning-strip">
            <span>{w}</span>
          </div>
        ))}

        {/* TAB 1: DETECTION, STOKES, COINCIDENCE, WAVEPLATE SCAN, L3 ACTIVE MEASUREMENT */}
        {activeTab === 'detect' && (
          <>
            {multi && Object.keys(multi).length > 0 && <MultiDofPanels data={multi} tags={obs.active_dofs ?? []} apd={activeApd} pnrd={obs.bench.components.find(c=>c.id===activeApd?.detector_id)?.params.detector_mode==='pnrd'}/>}
            {!cv && <div className="section-block">
              <div className="section-title">
                <span>APD 单光子计数 ({obs.apds.length})</span>
                <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
                  <input
                    type="number"
                    className="input input-num"
                    style={{ width: 56, height: 24, fontSize: 11 }}
                    value={intTime}
                    min={0.05}
                    max={2}
                    step={0.05}
                    onChange={(e) => setIntTime(Number(e.target.value) || 0.2)}
                    aria-label="积分时间(秒)"
                  />
                  <button
                    className="btn btn-sm"
                    disabled={busy || obs.done}
                    onClick={() => onMeasureCounts(intTime)}
                  >
                    积分采样
                  </button>
                </div>
              </div>

              {obs.apds.length === 0 ? (
                <div style={{ color: 'var(--text-muted)', fontSize: 12 }}>
                  当前实验台未放置 APD 探测器，请从左侧器材库拖拽添加。
                </div>
              ) : (
                obs.apds.map((a) => {
                  const pct = totalApdProb > 1e-5 ? (a.exact_prob / totalApdProb) * 100 : (a.counts / totalApdCounts) * 100;
                  const isSel = activeApd?.detector_id === a.detector_id;
                  return (
                    <div
                      key={a.detector_id}
                      className={`apd-row ${isSel ? 'selected' : ''}`}
                      onClick={() => {
                        setSelectedApdId(a.detector_id);
                        onSelectComponent(a.detector_id);
                      }}
                    >
                      <div className="apd-row-head">
                        <span>
                          <strong>{a.label}</strong>{' '}
                          <span className="mono" style={{ color: 'var(--text-muted)', fontSize: 10.5 }}>
                            ({a.x},{a.y})
                          </span>
                        </span>
                        <span className="mono" style={{ fontSize: 11.5 }}>
                          {a.counts.toLocaleString()} <span style={{ color: 'var(--text-muted)' }}>({pct.toFixed(1)}%)</span>
                        </span>
                      </div>
                      <div className="bar-track">
                        <div className="bar-fill" style={{ width: `${Math.min(100, pct)}%` }} />
                      </div>
                    </div>
                  );
                })
              )}
            </div>}
            {/* Two-Photon Coincidence & Bell CHSH Block */}
            {isEntangled && (
              <div className="section-block">
                <div className="section-title">
                  <span>双光子符合计数 &amp; Bell (CHSH)</span>
                  <button className="btn btn-sm" disabled={busy || obs.done} onClick={onMeasureChsh}>
                    测 CHSH
                  </button>
                </div>
                <CoincidenceMatrix coincidences={obs.coincidences} />
                {(obs.last_chsh || (simMeta && simMeta.chsh_exact > 0 && !isNoisyL3)) && (
                  <div
                    style={{
                      marginTop: 8,
                      padding: '7px 9px',
                      borderRadius: 6,
                      background: 'var(--bg-app)',
                      border: '1px solid var(--border-subtle)',
                      display: 'grid',
                      gridTemplateColumns: '1fr 1fr',
                      gap: '4px 10px',
                      fontSize: 11.5,
                    }}
                  >
                    <span className="param-label">实测 CHSH S</span>
                    <span
                      className="mono"
                      style={{
                        textAlign: 'right',
                        fontWeight: 600,
                        color: (obs.last_chsh?.s_measured ?? simMeta?.chsh_exact ?? 0) > 2 ? 'var(--status-pass)' : 'var(--status-warn)',
                      }}
                    >
                      {obs.last_chsh
                        ? `${obs.last_chsh.s_measured.toFixed(3)} ± ${obs.last_chsh.s_stderr.toFixed(3)}`
                        : (simMeta?.chsh_exact ?? 0).toFixed(3)}
                    </span>
                    {!isNoisyL3 && simMeta?.concurrence != null && (
                      <>
                        <span className="param-label">纠缠度 Concurrence</span>
                        <span className="mono" style={{ textAlign: 'right' }}>{simMeta.concurrence.toFixed(3)}</span>
                        <span className="param-label">Bell 保真度 F(Ψ⁻)</span>
                        <span className="mono" style={{ textAlign: 'right' }}>{(simMeta.bell_fidelity_psi_minus * 100).toFixed(1)}%</span>
                      </>
                    )}
                  </div>
                )}
              </div>
            )}

            {/* L3 Active Measurement Submission Panel */}
            {(isQstTask || isPhaseTask || isBellCertTask) && !obs.done && (
              <div className="section-block">
                <div className="section-title">
                  <span>主动测量参数提交</span>
                  <span className="pill pill-warn mono">
                    {obs.integration_used_s.toFixed(2)}s / {obs.max_integration_s.toFixed(1)}s
                  </span>
                </div>
                {isQstTask && (
                  <div>
                    <div style={{ fontSize: 11.5, color: 'var(--text-secondary)', marginBottom: 6 }}>
                      输入由投影计数重构的 Bloch/Stokes 矢量 (S₁, S₂, S₃)，自动构建物理合法密度矩阵 ρ̂ 提交：
                    </div>
                    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 6, marginBottom: 8 }}>
                      <label style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                        S₁ (H/V)
                        <input className="input mono" style={{ width: '100%', marginTop: 2 }} value={s1In} onChange={(e) => setS1In(e.target.value)} />
                      </label>
                      <label style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                        S₂ (D/A)
                        <input className="input mono" style={{ width: '100%', marginTop: 2 }} value={s2In} onChange={(e) => setS2In(e.target.value)} />
                      </label>
                      <label style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                        S₃ (R/L)
                        <input className="input mono" style={{ width: '100%', marginTop: 2 }} value={s3In} onChange={(e) => setS3In(e.target.value)} />
                      </label>
                    </div>
                    <button className="btn btn-primary" style={{ width: '100%' }} disabled={busy} onClick={handleSubmitStokesQst}>
                      提交 QST 密度矩阵 ρ̂
                    </button>
                  </div>
                )}
                {isPhaseTask && (
                  <div style={{ display: 'flex', gap: 8 }}>
                    <input
                      className="input mono"
                      style={{ flex: 1 }}
                      value={phaseEst}
                      onChange={(e) => setPhaseEst(e.target.value)}
                      placeholder="相位估计 (0°–360°)"
                    />
                    <button className="btn btn-primary" disabled={busy} onClick={() => onSubmitEstimate(Number(phaseEst) || 0)}>
                      提交相位 φ̂
                    </button>
                  </div>
                )}
                {isBellCertTask && (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                    <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
                      <input
                        className="input mono"
                        style={{ flex: 1 }}
                        value={chshEst}
                        onChange={(e) => setChshEst(e.target.value)}
                        placeholder="CHSH 估值 S"
                      />
                      <label style={{ display: 'flex', alignItems: 'center', gap: 5, fontSize: 12 }}>
                        <input type="checkbox" checked={chshEnt} onChange={(e) => setChshEnt(e.target.checked)} />
                        判定为纠缠态
                      </label>
                    </div>
                    <button
                      className="btn btn-primary"
                      disabled={busy}
                      onClick={() => onSubmitChsh(Number(chshEst) || 0, chshEnt)}
                    >
                      提交 Bell 认证结论
                    </button>
                  </div>
                )}
              </div>
            )}

            {/* Local Polarization Stokes Ellipse */}
            {activeApd && !isNoisyL3 && (
              <div className="section-block">
                <div className="section-title">
                  <span>局域偏振态 / Stokes 矢量</span>
                  <span className="pill mono">{activeApd.label}</span>
                </div>
                <StokesEllipsePlot stokes={activeApd.stokes} label={activeApd.label} />
              </div>
            )}

            {/* 0°–180° Waveplate Scan Curve */}
            {!cv && <div className="section-block">
              <div className="section-title">
                <span>波片角度扫描 (0°–180°)</span>
                <div style={{ display: 'flex', gap: 4 }}>
                  <select
                    className="select"
                    style={{ height: 24, fontSize: 11, maxWidth: 110 }}
                    value={effectiveScanId}
                    onChange={(e) => setScanTargetId(e.target.value)}
                    disabled={waveplates.length === 0}
                  >
                    {waveplates.map((w) => (
                      <option key={w.id} value={w.id}>
                        {w.label || w.id}
                      </option>
                    ))}
                  </select>
                  <button
                    className="btn btn-sm"
                    disabled={busy || obs.done || !effectiveScanId}
                    onClick={() => effectiveScanId && onScanWaveplate(effectiveScanId)}
                  >
                    扫描
                  </button>
                </div>
              </div>
              {obs.last_scan ? (
                <WaveplateScanChart scan={obs.last_scan} />
              ) : (
                <div style={{ fontSize: 12, color: 'var(--text-muted)', padding: '10px 0' }}>
                  选择任意 HWP / QWP 点击“扫描”，获取 0°–180° 多通道干涉条纹曲线与可见度。
                </div>
              )}
            </div>}
          </>
        )}

        {/* TAB 2: SELECTED COMPONENT PARAMETERS */}
        {activeTab === 'params' && (
          <>
            {!selectedComp || !selectedMeta ? (
              <div className="section-block">
                <div style={{ color: 'var(--text-muted)', fontSize: 12.5, padding: '12px 0' }}>
                  点击实验台上的任意光学器件查看并调节参数（快捷键：<span className="mono">R</span> 旋转 / <span className="mono">Del</span> 删除）。
                </div>
              </div>
            ) : (
              <div className="section-block">
                <div className="section-title">
                  <span>{selectedComp.label || selectedMeta.name_zh}</span>
                  <span className="pill mono">{selectedComp.type}</span>
                </div>
                <div style={{ fontSize: 11.5, color: 'var(--text-secondary)', marginBottom: 10 }}>
                  {selectedMeta.physics_note}
                </div>
                <div
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    marginBottom: 12,
                    padding: '6px 8px',
                    borderRadius: 6,
                    background: 'var(--bg-app)',
                    border: '1px solid var(--border-subtle)',
                    fontSize: 11.5,
                  }}
                >
                  <span className="mono">
                    ID: {selectedComp.id} · ({selectedComp.x}, {selectedComp.y})
                  </span>
                  {selectedComp.locked && (
                    <span className="pill">
                      <IconLock /> 位置锁定
                    </span>
                  )}
                </div>
                <div style={{ fontSize: 11, color: '#7dd3fc', marginBottom: 8 }} className="mono">
                  {optic ? <>
                    {optic.physical_id} · {optic.hardware_class === 'fiber_rf_envelope' ? '接口占位' : 'M6 孔 (' + optic.hole_xy.join(', ') + ')'} · {optic.hole_mm.join(' × ')} mm<br />
                    竖直净空余量 {optic.vertical_clearance_mm.toFixed(2)} mm<br />
                    束轴 XYZ {optic.beam_axes_mm.map(axis => '(' + axis.join(', ') + ')').join(' / ')} mm
                    {optic.walkoff_offset_mm != null && <><br />e 光横向走离 {optic.walkoff_offset_mm} mm</>}
                    {optic.narrow_strip_spec && <><br />窄条净宽 {optic.narrow_strip_spec.clear_width_mm} mm · 横调余量 {optic.narrow_strip_spec.adjustment_margin_mm.toFixed(2)} mm</>}
                  </> : '尚无已验证的物理孔位'}
                </div>

                <label className="dof-field">Z 平面
                  <input type="number" className="input input-num" min="-8" max="8" step="1"
                    key={selectedComp.id+':'+selectedComp.z} defaultValue={selectedComp.z ?? 0}
                    disabled={busy || obs.done || (obs.tier !== 'SANDBOX' && selectedComp.locked)}
                    onKeyDown={e=>{if(e.key==='Enter') e.currentTarget.blur();}}
                    onBlur={e=>{const z=e.currentTarget.valueAsNumber;
                      const valid = e.currentTarget.validity.valid;
                      e.currentTarget.value=String(selectedComp.z ?? 0);
                      if(valid && Number.isInteger(z) && z !== (selectedComp.z ?? 0)) onElevation(selectedComp,z);
                    }}/>
                </label>
                {schemas.filter(ps => !(sourceKind === 'tmsv' && ps.name === 'r')).map((ps) => {
                  const val = selectedComp.params[ps.name] ?? ps.default;
                  const isParamLocked = obs.tier === 'MULTIDOF'
                    ? (obs.target_metadata.controls as Record<string,string> | undefined)?.[selectedComp.id] !== ps.name
                    : obs.tier !== 'SANDBOX' && selectedComp.locked_params.includes(ps.name);

                  if (ps.kind === 'enum') {
                    return (
                      <div key={ps.name} className="param-row">
                        <div className="param-head">
                          <span className="param-label">
                            {parameterLabel(ps)} {isParamLocked && <IconLock />}
                          </span>
                        </div>
                        <select
                          className="select"
                          style={{ width: '100%' }}
                          aria-label={ps.name}
                          value={String(val)}
                          disabled={busy || obs.done || isParamLocked}
                          onChange={(e) => {
                            const raw = e.target.value;
                            const nextVal = ps.name === 'displacement_dir' ? Number(raw) : raw;
                            onUpdateParam(selectedComp.id, { [ps.name]: nextVal });
                          }}
                        >
                          {ps.options.map((opt) => (
                            <option key={opt} value={opt}>
                              {opt}
                            </option>
                          ))}
                        </select>
                      </div>
                    );
                  }

                  if (ps.min_val == null || ps.max_val == null) {
                    return <SchemaField key={selectedComp.id+ps.name+JSON.stringify(val)} schema={ps} value={val}
                      disabled={busy || obs.done || isParamLocked} commit={v=>onUpdateParam(selectedComp.id,{[ps.name]:v})}/>;
                  }
                  const numVal = Number(val);
                  return (
                    <div key={ps.name} className="param-row">
                      <div className="param-head">
                        <span className="param-label">
                          {parameterLabel(ps)} {isParamLocked && <IconLock />}
                        </span>
                        <span className="param-val mono">
                          {numVal.toFixed(ps.step && ps.step < 1 ? 2 : 1)}
                          {ps.unit}
                        </span>
                      </div>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                        <input
                          type="range"
                          className="range-input"
                          min={ps.min_val ?? 0}
                          max={ps.max_val ?? 180}
                          step={ps.step ?? 0.5}
                          aria-label={ps.name}
                          value={numVal}
                          disabled={busy || obs.done || isParamLocked}
                          onChange={(e) => onUpdateParam(selectedComp.id, { [ps.name]: Number(e.target.value) })}
                        />
                        <input
                          type="number"
                          className="input input-num"
                          style={{ width: 64, height: 24, fontSize: 11 }}
                          min={ps.min_val ?? undefined}
                          max={ps.max_val ?? undefined}
                          step={ps.step ?? 0.5}
                          aria-label={ps.name}
                          value={numVal}
                          disabled={busy || obs.done || isParamLocked}
                          onChange={(e) => {
                            const parsed = Number(e.target.value);
                            if (Number.isFinite(parsed)) {
                              onUpdateParam(selectedComp.id, { [ps.name]: parsed });
                            }
                          }}
                        />
                      </div>
                      {ps.description && (
                        <div style={{ fontSize: 10.5, color: 'var(--text-muted)', marginTop: 2 }}>{ps.description}</div>
                      )}
                    </div>
                  );
                })}

                <div style={{ display: 'flex', gap: 8, marginTop: 12 }}>
                  <button
                    className="btn"
                    style={{ flex: 1 }}
                    disabled={busy || obs.done}
                    onClick={() => onRotate(selectedComp.id)}
                  >
                    旋转 / 翻转 (R)
                  </button>
                  <button
                    className="btn btn-danger"
                    disabled={busy || obs.done || (selectedComp.locked && obs.tier !== 'SANDBOX')}
                    onClick={() => onRemove(selectedComp.id)}
                  >
                    删除 (Del)
                  </button>
                </div>
              </div>
            )}

            {/* Inline JSON Import / Export for Sandbox */}
            <div className="section-block">
              <div className="section-title">
                <span>实验台配置 JSON</span>
                <button
                  className="btn btn-sm"
                  onClick={() => {
                    setShowJsonDrawer((v) => !v);
                    setJsonText(JSON.stringify(obs.bench, null, 2));
                    setJsonErr('');
                  }}
                >
                  {showJsonDrawer ? '收起' : '导入 / 导出'}
                </button>
              </div>
              {showJsonDrawer && (
                <div>
                  <textarea
                    className="code-block"
                    style={{ width: '100%', height: 180, resize: 'vertical' }}
                    value={jsonText}
                    onChange={(e) => setJsonText(e.target.value)}
                  />
                  {jsonErr && <div style={{ color: 'var(--status-fail)', fontSize: 11.5, marginTop: 4 }}>{jsonErr}</div>}
                  <div style={{ display: 'flex', gap: 8, marginTop: 8 }}>
                    <button
                      className="btn btn-sm"
                      onClick={() => navigator.clipboard.writeText(JSON.stringify(obs.bench, null, 2))}
                    >
                      复制 JSON
                    </button>
                    {obs.tier === 'SANDBOX' && (
                      <button
                        className="btn btn-sm btn-primary"
                        onClick={() => {
                          try {
                            const parsed = JSON.parse(jsonText) as BenchState;
                            setJsonErr('');
                            onImportBench(parsed);
                          } catch (err) {
                            setJsonErr(err instanceof Error ? err.message : 'JSON 解析失败');
                          }
                        }}
                      >
                        载入配置
                      </button>
                    )}
                  </div>
                </div>
              )}
            </div>
          </>
        )}

        {/* TAB 3: ANTI-REWARD-HACKING RLVR VERIFIER */}
        {activeTab === 'rlvr' && (
          <>
            <div className="section-block">
              <div className="section-title">
                <span>确定性物理打分器 (RLVR Verifier)</span>
                {verification && (
                  <span className={`pill ${verification.passed ? 'pill-pass' : 'pill-fail'}`}>
                    {verification.passed ? 'PASS' : 'FAIL'}
                  </span>
                )}
              </div>

              {!verification ? (
                <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                  当前任务屏蔽真值，提交最终答案后将在此呈现零幻觉物理打分与防作弊审计报告。
                </div>
              ) : (
                <>
                  <div style={{ fontSize: 12, color: 'var(--text-secondary)', marginBottom: 10 }}>
                    {verification.summary}
                  </div>

                  {/* Score decomposition bars */}
                  {[
                    { label: '综合 Verifiable Reward', val: verification.total_reward, color: verification.passed ? '#34d399' : '#38bdf8' },
                    { label: '物理真值分 (Physics)', val: verification.physics_score, color: '#38bdf8' },
                    { label: '实验效率分 (Efficiency)', val: verification.efficiency_score, color: '#fbbf24' },
                  ].map((row) => (
                    <div key={row.label} style={{ marginBottom: 8 }}>
                      <div className="apd-row-head" style={{ fontSize: 11.5 }}>
                        <span style={{ color: 'var(--text-secondary)' }}>{row.label}</span>
                        <span className="mono">{row.val.toFixed(4)}</span>
                      </div>
                      <div className="bar-track">
                        <div
                          className="bar-fill"
                          style={{
                            width: `${Math.max(0, Math.min(100, row.val * 100))}%`,
                            background: row.color,
                          }}
                        />
                      </div>
                    </div>
                  ))}

                  {/* Anti-reward-hacking hard constraints */}
                  <div
                    style={{
                      marginTop: 12,
                      padding: '8px 10px',
                      borderRadius: 6,
                      background: 'var(--bg-app)',
                      border: '1px solid var(--border-subtle)',
                    }}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11.5, marginBottom: 6 }}>
                      <strong>防 Reward Hacking 硬约束</strong>
                      <span className={verification.hard_constraints_passed ? 'pill pill-pass' : 'pill pill-fail'}>
                        {verification.hard_constraints_passed ? '全部合规' : `${verification.violations.length} 项违规`}
                      </span>
                    </div>
                    {verification.violations.length === 0 ? (
                      <div style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>
                        锁定器件防篡改、器件预算、能量守恒与反捷径校验均已通过。
                      </div>
                    ) : (
                      verification.violations.map((v, i) => (
                        <div key={i} style={{ fontSize: 11.5, color: v.severity === 'hard' ? 'var(--status-fail)' : 'var(--status-warn)', marginTop: 4 }}>
                          <span className="mono">[{v.code}]</span> {v.message}
                        </div>
                      ))
                    )}
                  </div>

                  {/* Exact physics ground-truth metrics */}
                  <div style={{ marginTop: 12 }}>
                    <div style={{ fontSize: 11.5, fontWeight: 600, marginBottom: 6 }}>物理核验指标</div>
                    <table className="data-table" style={{ fontSize: 11.5 }}>
                      <tbody>
                        {Object.entries(verification.metrics).map(([k, v]) => (
                          <tr key={k}>
                            <td className="mono" style={{ padding: '4px 6px', color: 'var(--text-secondary)' }}>{k}</td>
                            <td className="num-col" style={{ padding: '4px 6px' }}>{Number(v).toFixed(4)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>

                  <div style={{ marginTop: 10, fontSize: 11, color: 'var(--text-muted)' }}>
                    SHA-256 Digest: <span className="mono">{verification.verification_hash}</span>
                  </div>
                </>
              )}
            </div>

            <div className="section-block">
              <div className="section-title">
                <span>轨迹静默录制</span>
                <span className="pill mono">{obs.step} 步</span>
              </div>
              <div style={{ fontSize: 12, color: 'var(--text-secondary)', marginBottom: 8 }}>
                每一步器件操作、参数调节、扫描和上方输入的“推理笔记”均自动记录为标准 RLVR 轨迹，可在“轨迹与数据”页回放并导出为 SFT / DPO / GRPO JSONL。
              </div>
              <button className="btn" style={{ width: '100%' }} disabled={busy || obs.step === 0} onClick={onSaveTrajectory}>
                保存当前轨迹到数据集
              </button>
            </div>
          </>
        )}

        {/* TAB 4: PHYSICAL MANUFACTURABILITY, STEP-BY-STEP BUILD GUIDE & 1:1 BLUEPRINT */}
        {activeTab === 'lab' && (
          <>
            {blueprint && (
              <section className="section-block" aria-label="实验准备状态">
                <div className="dof-pills">
                  {([
                    ['拓扑', blueprint.readiness.topology_verified],
                    ['净空', blueprint.readiness.mechanical_clearance_verified],
                    ['接口标定', blueprint.readiness.interface_and_calibration_ready],
                    ['实台', blueprint.readiness.lab_bench_verified],
                  ] as const).map(([label, passed]) => (
                    <span key={label} className={passed ? 'pill pill-pass' : 'pill pill-warn'}>
                      {label} · {passed ? '通过' : '待核'}
                    </span>
                  ))}
                </div>
                {blueprint.placeholder_ids.length > 0 && (
                  <p>{blueprint.placeholder_ids.length} 件为设计预留占位，需按实物料号与光纤/RF接口核对。</p>
                )}
              </section>
            )}
            <DualBlueprintPanel sessionId={sessionId} drawings={blueprint} error={blueprintError} sandbox={obs.tier === 'SANDBOX'} />
            {manufacturability && (
              <div className="section-block">
                <div className="section-title">
                  <span>可搭建性物理自检</span>
                  <span
                    className={`pill mono ${
                      manufacturability.summary.verdict === 'READY_TO_BUILD'
                        ? 'pill-pass'
                        : manufacturability.summary.verdict === 'NEEDS_COMPENSATION'
                        ? 'pill-warn'
                        : 'pill-fail'
                    }`}
                  >
                    {manufacturability.summary.verdict_zh} · {(manufacturability.summary.manufacturability_score * 100).toFixed(0)}分
                  </span>
                </div>

                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6, marginBottom: 8, fontSize: 11 }}>
                  <div className="metric-box">
                    <span className="metric-k">最大光程差 ΔOPL / Lc</span>
                    <span
                      className="metric-v mono"
                      style={{ color: manufacturability.summary.opl_all_matched ? '#6ee7b7' : '#fca5a5' }}
                    >
                      {manufacturability.summary.max_opl_mismatch_um.toFixed(1)} / {manufacturability.summary.coherence_length_um.toFixed(0)} μm
                    </span>
                  </div>
                  <div className="metric-box">
                    <span className="metric-k">25mm 占空 / 口径截断</span>
                    <span
                      className="metric-v mono"
                      style={{
                        color:
                          manufacturability.summary.mount_collision_count === 0 &&
                          manufacturability.summary.clipping_warning_count === 0
                            ? '#6ee7b7'
                            : '#fde68a',
                      }}
                    >
                      撞 {manufacturability.summary.mount_collision_count} · 紧 {manufacturability.summary.mount_tight_count} · 截 {manufacturability.summary.clipping_warning_count}
                    </span>
                  </div>
                </div>

                {/* One-click OPL mirror compensation helper if any interferometer arm is mismatched */}
                {manufacturability.opl.detector_reports
                  .filter((r) => !r.total_matched && r.target_mirror_id && r.recommended_mirror_shift_um)
                  .slice(0, 1)
                  .map((r) => (
                    <div
                      key={r.detector_id}
                      style={{
                        background: 'rgba(245,158,11,0.1)',
                        border: '1px solid rgba(245,158,11,0.35)',
                        borderRadius: 6,
                        padding: '7px 9px',
                        marginBottom: 8,
                        fontSize: 11,
                      }}
                    >
                      <div style={{ color: '#fde68a', lineHeight: 1.45, marginBottom: 6 }}>
                        {r.compensation_instruction}
                      </div>
                      {obs.tier === 'SANDBOX' && (
                        <button
                          className="btn btn-primary btn-sm"
                          disabled={busy}
                          onClick={() => {
                            const mComp = obs.bench.components.find((c) => c.id === r.target_mirror_id);
                            const curStage = Number(mComp?.params?.stage_offset_mm ?? 0);
                            const deltaMm = (r.recommended_mirror_shift_um || 0) / 1000;
                            const isPull = r.compensation_instruction.includes('回缩');
                            const nextStage = Number((curStage + (isPull ? -deltaMm : deltaMm)).toFixed(4));
                            onUpdateParam(r.target_mirror_id!, { stage_offset_mm: nextStage });
                          }}
                        >
                          一键推镜补偿 ({r.target_mirror_id})
                        </button>
                      )}
                    </div>
                  ))}

                <details><summary>装调 SOP 与旧版图纸</summary>
                <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                  <a
                    className="btn btn-primary btn-sm"
                    href={`/api/sessions/${sessionId}/blueprint.svg?theme=print`}
                    download="LiangGuang_M6_Blueprint_Print.svg"
                    style={{ flex: 1, textAlign: 'center', textDecoration: 'none' }}
                  >
                    下载 1:1 蓝图 SVG (白底打印)
                  </a>
                  <a
                    className="btn btn-sm"
                    href={`/api/sessions/${sessionId}/blueprint.svg?theme=dark`}
                    download="LiangGuang_M6_Blueprint_Dark.svg"
                    style={{ textDecoration: 'none' }}
                  >
                    暗色 CAD
                  </a>
                  <a
                    className="btn btn-sm"
                    href={`/api/sessions/${sessionId}/alignment-guide.md`}
                    download="LiangGuang_Lab_Alignment_Guide.md"
                    style={{ textDecoration: 'none' }}
                  >
                    装调 SOP (.md)
                  </a>
                </div>
                </details>
              </div>
            )}

            {/* Interactive 5-Stage Step-by-Step Build Sequence (click stage -> spotlight on breadboard) */}
            {manufacturability && manufacturability.assembly_stages.length > 0 && (
              <div className="section-block">
                <div className="section-title">
                  <span>分步物理搭建向导（点击高亮画布）</span>
                  {activeStageId !== null && (
                    <button className="btn btn-ghost btn-sm" onClick={() => onSelectStage(null)}>
                      显示全部
                    </button>
                  )}
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                  {manufacturability.assembly_stages.map((st) => {
                    const isAct = activeStageId === st.stage_id;
                    return (
                      <button
                        key={st.stage_id}
                        type="button"
                        onClick={() => onSelectStage(isAct ? null : st.stage_id)}
                        style={{
                          textAlign: 'left',
                          background: isAct ? 'rgba(52,211,153,0.12)' : '#0b1019',
                          border: `1px solid ${isAct ? 'rgba(52,211,153,0.55)' : 'var(--border-subtle)'}`,
                          borderRadius: 6,
                          padding: '7px 9px',
                          cursor: 'pointer',
                          color: 'inherit',
                        }}
                      >
                        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 6 }}>
                          <span style={{ fontWeight: 600, fontSize: 11.8, color: isAct ? '#a7f3d0' : 'var(--text-primary)' }}>
                            {st.title}
                          </span>
                          <span className="pill mono" style={{ fontSize: 10 }}>
                            {st.items.length} 件
                          </span>
                        </div>
                        <div style={{ fontSize: 11, color: 'var(--text-secondary)', marginTop: 3, lineHeight: 1.4 }}>
                          {st.summary}
                        </div>
                        <div style={{ fontSize: 10.5, color: '#7dd3fc', marginTop: 3 }}>{st.checkpoint}</div>
                      </button>
                    );
                  })}
                </div>
              </div>
            )}

            {obs.tier === 'SANDBOX' && (
              <div className="section-block">
                <div className="section-title">
                  <span>实验台硬件误差包络预览</span>
                  <span className="pill mono">{activeHardwareProfile}</span>
                </div>
                <div style={{ fontSize: 11.5, color: 'var(--text-secondary)', marginBottom: 8 }}>
                  一键注入真实实验台波片角度/延迟偏差与 BD 模式失配，实时观察对计数与干涉可见度的影响：
                </div>
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6 }}>
                  {[
                    { id: 'ideal', label: '理想理论基准' },
                    { id: 'xue_csrc_bd', label: '薛鹏组 BD 台' },
                    { id: 'ustc_collective', label: '中科大精密台' },
                    { id: 'typical_teaching_lab', label: '常规手动波片台' },
                  ].map((prof) => (
                    <button
                      key={prof.id}
                      type="button"
                      className={`btn ${activeHardwareProfile === prof.id ? 'btn-primary' : ''}`}
                      disabled={busy}
                      style={{ fontSize: 11.5, padding: '5px 8px' }}
                      onClick={() => onApplyHardwareProfile(prof.id)}
                    >
                      {prof.label}
                    </button>
                  ))}
                </div>
              </div>
            )}

            <div className="section-block">
              <div className="section-title">
                <span>光学平台尺寸与相干光程预算</span>
              </div>
              {loadingGuide && !alignGuide ? (
                <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>正在计算微扰灵敏度与光程预算…</div>
              ) : alignGuide ? (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 6, fontSize: 11.5 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                    <span style={{ color: 'var(--text-muted)' }}>面包板 / 光轴高</span>
                    <span className="mono">{alignGuide.path_budget.breadboard_mm.split('(')[0].trim()} · Z={alignGuide.path_budget.beam_height_mm}mm</span>
                  </div>
                  <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                    <span style={{ color: 'var(--text-muted)' }}>810nm 相干长度 L_c</span>
                    <span className="mono" style={{ color: '#38bdf8' }}>
                      {alignGuide.path_budget.coherence_length_um} μm (IF {alignGuide.path_budget.if_bandwidth_fwhm_nm} nm)
                    </span>
                  </div>
                  <div style={{ color: 'var(--text-secondary)', fontSize: 11, lineHeight: 1.5, padding: '6px 8px', background: '#0b1019', borderRadius: 5, border: '1px solid var(--border-subtle)' }}>
                    {alignGuide.path_budget.path_matching_advice}
                  </div>
                </div>
              ) : null}
            </div>

            {gauss3d && !gauss3d.error && (
              <div className="section-block">
                <div className="section-title">
                  <span>3D 高斯光束与 5 μm SMF 耦合速览</span>
                  {onOpenAdvancedGaussian && (
                    <button className="btn btn-sm" onClick={onOpenAdvancedGaussian}>
                      展开 3D 分析
                    </button>
                  )}
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 5, fontSize: 11.5 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                    <span style={{ color: 'var(--text-muted)' }}>末端光斑 (w_x × w_y)</span>
                    <span className="mono">
                      {gauss3d.final_wx_mm.toFixed(2)} × {gauss3d.final_wy_mm.toFixed(2)} mm (像散 {gauss3d.astigmatism_ratio.toFixed(3)})
                    </span>
                  </div>
                  <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                    <span style={{ color: 'var(--text-muted)' }}>推荐 780HP 耦合焦距</span>
                    <span className="mono" style={{ color: '#34d399' }}>
                      f_opt ≈ {gauss3d.recommended_coupler_f_mm.toFixed(1)} mm
                    </span>
                  </div>
                  <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                    <span style={{ color: 'var(--text-muted)' }}>口径透过 / 球差 Strehl</span>
                    <span className="mono">
                      {(gauss3d.cumulative_clipping * 100).toFixed(1)}% / {(gauss3d.cumulative_strehl_sa * 100).toFixed(1)}%
                    </span>
                  </div>
                </div>
              </div>
            )}

            {alignGuide && (
              <>
                <div className="section-block">
                  <div className="section-title">
                    <span>装调灵敏度与最大公差排行</span>
                    <span className="pill mono">{alignGuide.sensitivities.length} 项</span>
                  </div>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                    {alignGuide.sensitivities.slice(0, 8).map((s) => (
                      <button
                        key={s.component_id}
                        type="button"
                        onClick={() => {
                          onSelectComponent(s.component_id);
                          onTabChange('params');
                        }}
                        style={{
                          textAlign: 'left',
                          background: '#0b1019',
                          border: '1px solid var(--border-subtle)',
                          borderRadius: 6,
                          padding: '7px 9px',
                          cursor: 'pointer',
                          color: 'inherit',
                        }}
                      >
                        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 6 }}>
                          <span style={{ fontWeight: 600, fontSize: 12 }}>
                            {s.label} <span className="mono" style={{ color: 'var(--text-muted)', fontWeight: 400 }}>{s.pos_mm}</span>
                          </span>
                          <span
                            className={`pill mono ${
                              s.severity === 'CRITICAL' || s.severity === 'HIGH' ? 'pill-fail' : s.severity === 'MODERATE' ? 'pill-warn' : ''
                            }`}
                            style={{ fontSize: 10 }}
                          >
                            {s.recommended_max_tolerance}
                          </span>
                        </div>
                        <div style={{ fontSize: 11, color: 'var(--text-secondary)', marginTop: 3 }}>
                          {s.parameter} ({s.probe_step}) → TVD {s.tvd_shift.toFixed(4)} · 损耗 {s.power_loss_pct}%
                        </div>
                      </button>
                    ))}
                  </div>
                </div>

                <div className="section-block">
                  <div className="section-title">
                    <span>M6 物理摆放与准直要点 ({alignGuide.placement_bom.length})</span>
                  </div>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 6, maxHeight: 260, overflowY: 'auto' }}>
                    {alignGuide.placement_bom.map((item) => (
                      <div
                        key={item.id}
                        style={{
                          padding: '6px 8px',
                          background: '#0b1019',
                          border: '1px solid var(--border-subtle)',
                          borderRadius: 5,
                          fontSize: 11,
                        }}
                      >
                        <div style={{ display: 'flex', justifyContent: 'space-between', gap: 6 }}>
                          <strong style={{ color: 'var(--text-primary)' }}>{item.label}</strong>
                          <span className="mono" style={{ color: '#7dd3fc' }}>
                            ({item.pos_mm.x_mm}, {item.pos_mm.y_mm}) mm
                          </span>
                        </div>
                        <div style={{ color: 'var(--text-secondary)', marginTop: 2 }}>{item.recommended_hardware}</div>
                        <div className="mono" style={{ color: '#34d399', marginTop: 2, fontSize: 10.5 }}>{item.setting_summary}</div>
                      </div>
                    ))}
                  </div>
                </div>
              </>
            )}
          </>
        )}

        {/* TAB 5: 2D TOLERANCE PHASE MAP & 13-DEVICE ROBUST INVERSE DESIGNER */}
        {activeTab === 'design' && (
          <DesignSweepPanel
            sessionId={sessionId}
            obs={obs}
            sweepableParams={manufacturability?.sweepable_parameters || []}
            onApplyParamPair={(xc, xp, xv, yc, yp, yv) =>
              onApplyBatchOps(
                [
                  { op: 'set_param', component_id: xc, params: { [xp]: xv } },
                  { op: 'set_param', component_id: yc, params: { [yp]: yv } },
                ],
                `应用 2D 相图最优点: ${xc}.${xp}=${xv}, ${yc}.${yp}=${yv}`
              )
            }
            onAppliedBench={onAppliedInverseBench}
            isSandbox={obs.tier === 'SANDBOX'}
            busy={busy}
          />
        )}
      </div>
    </aside>
  );
}
