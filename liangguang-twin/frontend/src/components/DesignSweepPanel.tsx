import React, { useMemo, useState } from 'react';
import { api } from '../api';
import type {
  InverseDesignResult,
  Observation,
  Sweep2DResult,
  SweepableParameter,
} from '../types';

interface DesignSweepPanelProps {
  sessionId: string;
  obs: Observation;
  sweepableParams: SweepableParameter[];
  onApplyParamPair: (xComp: string, xParam: string, xVal: number, yComp: string, yParam: string, yVal: number) => void;
  onAppliedBench: (res: InverseDesignResult) => void;
  isSandbox: boolean;
  busy: boolean;
}

function heatColor(t: number): string {
  // High-contrast dark-lab inferno/cyan perceptual scale
  const u = Math.max(0, Math.min(1, t));
  if (u < 0.35) {
    const k = u / 0.35;
    const r = Math.round(12 + k * 24);
    const g = Math.round(18 + k * 66);
    const b = Math.round(38 + k * 102);
    return `rgb(${r},${g},${b})`;
  }
  if (u < 0.72) {
    const k = (u - 0.35) / 0.37;
    const r = Math.round(36 + k * 16);
    const g = Math.round(84 + k * 116);
    const b = Math.round(140 + k * 90);
    return `rgb(${r},${g},${b})`;
  }
  const k = (u - 0.72) / 0.28;
  const r = Math.round(52 + k * 200);
  const g = Math.round(200 + k * 30);
  const b = Math.round(230 - k * 150);
  return `rgb(${r},${g},${b})`;
}

export function DesignSweepPanel({
  sessionId,
  obs,
  sweepableParams,
  onApplyParamPair,
  onAppliedBench,
  isSandbox,
  busy,
}: DesignSweepPanelProps) {
  const [idxX, setIdxX] = useState(0);
  const [idxY, setIdxY] = useState(1);
  const [metric, setMetric] = useState('contrast_top2');
  const [sweepRes, setSweepRes] = useState<Sweep2DResult | null>(null);
  const [sweeping, setSweeping] = useState(false);
  const [sweepErr, setSweepErr] = useState('');

  // Inverse design state
  const [goalType, setGoalType] = useState<'apd_distribution' | 'single_qubit_state' | 'max_contrast'>('apd_distribution');
  const [targetState, setTargetState] = useState('R');
  const [distText, setDistText] = useState('0.25, 0.25, 0.25, 0.25');
  const [robustSigma, setRobustSigma] = useState(0.35);
  const [invRes, setInvRes] = useState<InverseDesignResult | null>(null);
  const [solvingInv, setSolvingInv] = useState(false);
  const [invErr, setInvErr] = useState('');

  const pX = sweepableParams[Math.min(idxX, Math.max(0, sweepableParams.length - 1))];
  const pY = sweepableParams[Math.min(idxY, Math.max(0, sweepableParams.length - 1))];

  const metricOptions = useMemo(() => {
    const base = [
      { value: 'contrast_top2', label: '主次端口干涉对比度' },
      { value: 'global_visibility', label: '全局干涉可见度 V' },
      { value: 'total_detected_prob', label: '总探测光子透过率 ΣP' },
      { value: 'chsh_exact', label: 'Bell-CHSH 理论值 S' },
    ];
    for (const a of obs.apds.slice(0, 8)) {
      base.push({ value: `apd_prob:${a.detector_id}`, label: `通道 ${a.label || a.detector_id} 归一化概率` });
    }
    return base;
  }, [obs.apds]);

  const handleRunSweep = async () => {
    if (!pX || !pY) return;
    setSweeping(true);
    setSweepErr('');
    try {
      const res = await api.runSweep2D(sessionId, {
        comp_x_id: pX.component_id,
        param_x: pX.param,
        comp_y_id: pY.component_id,
        param_y: pY.param,
        grid_size: 11,
        metric,
      });
      setSweepRes(res);
    } catch (e) {
      setSweepErr(e instanceof Error ? e.message : '2D 相图扫描失败');
    } finally {
      setSweeping(false);
    }
  };

  const handleRunInverse = async (apply: boolean) => {
    setSolvingInv(true);
    setInvErr('');
    try {
      let targetDist: number[] | undefined;
      if (goalType === 'apd_distribution') {
        const nums = distText
          .split(/[,，\s]+/)
          .map((s) => Number(s.trim()))
          .filter((n) => !Number.isNaN(n) && n >= 0);
        if (nums.length === obs.apds.length) {
          targetDist = nums;
        }
      }
      const res = await api.runInverseDesign(sessionId, {
        goal_type: goalType,
        target_distribution: targetDist,
        target_state: goalType === 'single_qubit_state' ? targetState : undefined,
        robust_sigma_deg: robustSigma,
        apply,
      });
      setInvRes(res);
      if (apply && res.applied) {
        onAppliedBench(res);
      }
    } catch (e) {
      setInvErr(e instanceof Error ? e.message : '逆向实验编译失败');
    } finally {
      setSolvingInv(false);
    }
  };

  // Render SVG 2D Heatmap
  const renderHeatmap = (sr: Sweep2DResult) => {
    const n = sr.grid_size;
    const padL = 38;
    const padT = 14;
    const padR = 14;
    const padB = 34;
    const plot = 198;
    const w = padL + plot + padR;
    const h = padT + plot + padB;
    const cell = plot / n;
    const span = Math.max(sr.z_max - sr.z_min, 1e-6);

    const xToPx = (val: number) => {
      const lo = sr.x_values[0];
      const hi = sr.x_values[sr.x_values.length - 1];
      return padL + ((val - lo) / Math.max(hi - lo, 1e-6)) * plot;
    };
    const yToPx = (val: number) => {
      const lo = sr.y_values[0];
      const hi = sr.y_values[sr.y_values.length - 1];
      return padT + plot - ((val - lo) / Math.max(hi - lo, 1e-6)) * plot;
    };

    const optPx = xToPx(sr.optimal.x);
    const optPy = yToPx(sr.optimal.y);
    const curPx = xToPx(sr.current.x);
    const curPy = yToPx(sr.current.y);

    return (
      <svg viewBox={`0 0 ${w} ${h}`} style={{ width: '100%', height: 'auto', display: 'block' }} role="img" aria-label="2D 参数容差相图">
        <rect x={0} y={0} width={w} height={h} rx={6} fill="#0a0e16" />
        {sr.z_matrix.map((row, iy) =>
          row.map((val, ix) => {
            const norm = (val - sr.z_min) / span;
            // Flip iy so higher y is at top
            const py = padT + (n - 1 - iy) * cell;
            const px = padL + ix * cell;
            return (
              <rect
                key={`${iy}-${ix}`}
                x={px}
                y={py}
                width={cell + 0.5}
                height={cell + 0.5}
                fill={heatColor(norm)}
              />
            );
          })
        )}
        <rect x={padL} y={padT} width={plot} height={plot} fill="none" stroke="#334155" strokeWidth={1} />
        {/* Current operating point marker (white diamond) */}
        <polygon
          points={`${curPx},${curPy - 4.5} ${curPx + 4.5},${curPy} ${curPx},${curPy + 4.5} ${curPx - 4.5},${curPy}`}
          fill="none"
          stroke="#f8fafc"
          strokeWidth={1.4}
        />
        {/* Optimal plateau crosshair (emerald circle) */}
        <circle cx={optPx} cy={optPy} r={5.5} fill="none" stroke="#34d399" strokeWidth={1.8} />
        <line x1={optPx - 8} y1={optPy} x2={optPx + 8} y2={optPy} stroke="#34d399" strokeWidth={1} />
        <line x1={optPx} y1={optPy - 8} x2={optPx} y2={optPy + 8} stroke="#34d399" strokeWidth={1} />

        {/* Axis labels */}
        <text x={padL} y={padT + plot + 13} fill="#94a3b8" fontSize={8.5} fontFamily="var(--font-mono)">
          {sr.x_values[0].toFixed(0)}
        </text>
        <text x={padL + plot} y={padT + plot + 13} textAnchor="end" fill="#94a3b8" fontSize={8.5} fontFamily="var(--font-mono)">
          {sr.x_values[sr.x_values.length - 1].toFixed(0)}{sr.unit_x}
        </text>
        <text x={padL + plot / 2} y={padT + plot + 26} textAnchor="middle" fill="#cbd5e1" fontSize={9.5}>
          X: {sr.comp_x_label}
        </text>

        <text x={padL - 5} y={padT + plot} textAnchor="end" fill="#94a3b8" fontSize={8.5} fontFamily="var(--font-mono)">
          {sr.y_values[0].toFixed(0)}
        </text>
        <text x={padL - 5} y={padT + 8} textAnchor="end" fill="#94a3b8" fontSize={8.5} fontFamily="var(--font-mono)">
          {sr.y_values[sr.y_values.length - 1].toFixed(0)}
        </text>
        <text
          x={11}
          y={padT + plot / 2}
          textAnchor="middle"
          fill="#cbd5e1"
          fontSize={9}
          transform={`rotate(-90 11 ${padT + plot / 2})`}
        >
          Y: {sr.comp_y_label}
        </text>
      </svg>
    );
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      {/* SECTION 1: 2D Dual-Parameter Tolerance Phase Map */}
      <div className="panel-card">
        <div className="panel-card-head">
          <h4>双参数 2D 容差相图扫描</h4>
          <span className="pill mono">11×11 网格</span>
        </div>
        <div style={{ fontSize: 11.5, color: 'var(--text-secondary)', marginBottom: 8 }}>
          同时扫描两个器件参数，找出高保真度的宽阔「容差平台区」，避免把真实实验工作点选在误差悬崖边。
        </div>
        {sweepableParams.length < 2 ? (
          <div style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>当前实验台可调参数不足 2 个，请先载入含波片/反射镜的光路。</div>
        ) : (
          <>
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6, marginBottom: 6 }}>
              <label style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                横轴 X
                <select className="select" style={{ width: '100%', marginTop: 2 }} value={idxX} onChange={(e) => setIdxX(Number(e.target.value))}>
                  {sweepableParams.map((sp, i) => (
                    <option key={`${sp.component_id}-${sp.param}`} value={i}>
                      {sp.label}
                    </option>
                  ))}
                </select>
              </label>
              <label style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                纵轴 Y
                <select className="select" style={{ width: '100%', marginTop: 2 }} value={idxY} onChange={(e) => setIdxY(Number(e.target.value))}>
                  {sweepableParams.map((sp, i) => (
                    <option key={`${sp.component_id}-${sp.param}`} value={i}>
                      {sp.label}
                    </option>
                  ))}
                </select>
              </label>
            </div>
            <div style={{ display: 'flex', gap: 6, marginBottom: 8 }}>
              <select className="select" style={{ flex: 1 }} value={metric} onChange={(e) => setMetric(e.target.value)}>
                {metricOptions.map((m) => (
                  <option key={m.value} value={m.value}>
                    {m.label}
                  </option>
                ))}
              </select>
              <button className="btn btn-primary btn-sm" disabled={sweeping || busy} onClick={() => void handleRunSweep()}>
                {sweeping ? '扫描中…' : '扫描 2D 相图'}
              </button>
            </div>
            {sweepErr && <div style={{ fontSize: 11, color: '#fca5a5', marginBottom: 6 }}>{sweepErr}</div>}
            {sweepRes && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                {renderHeatmap(sweepRes)}
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6, fontSize: 11 }}>
                  <div className="metric-box">
                    <span className="metric-k">最优点 (绿圈)</span>
                    <span className="metric-v mono">
                      ({sweepRes.optimal.x}{sweepRes.unit_x}, {sweepRes.optimal.y}{sweepRes.unit_y}) · {sweepRes.optimal.value.toFixed(3)}
                    </span>
                  </div>
                  <div className="metric-box">
                    <span className="metric-k">95% 安全平台宽</span>
                    <span className="metric-v mono">
                      ±{(sweepRes.plateau_robustness.width_x_95pct / 2).toFixed(1)}{sweepRes.unit_x} × ±{(sweepRes.plateau_robustness.width_y_95pct / 2).toFixed(1)}{sweepRes.unit_y}
                    </span>
                  </div>
                </div>
                <button
                  className="btn btn-pass btn-sm"
                  disabled={busy || obs.done}
                  onClick={() =>
                    onApplyParamPair(
                      sweepRes.comp_x_id,
                      sweepRes.param_x,
                      sweepRes.optimal.x,
                      sweepRes.comp_y_id,
                      sweepRes.param_y,
                      sweepRes.optimal.y
                    )
                  }
                >
                  应用最优工作点 ({sweepRes.optimal.x}{sweepRes.unit_x}, {sweepRes.optimal.y}{sweepRes.unit_y})
                </button>
              </div>
            )}
          </>
        )}
      </div>

      {/* SECTION 2: 13-Device Robust Inverse Experiment Designer */}
      <div className="panel-card">
        <div className="panel-card-head">
          <h4>13 器件稳健逆向设计器 (SciPy)</h4>
          <span className="pill mono">抗误差编译</span>
        </div>
        <div style={{ fontSize: 11.5, color: 'var(--text-secondary)', marginBottom: 8 }}>
          给定目标量子态或目标探测器分布，严格限定 13 种台面器材，自动编译波片角度与 Thorlabs 透镜焦距（并惩罚 ±σ 角度抖动）。
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 7 }}>
          <select
            className="select"
            value={goalType}
            onChange={(e) => setGoalType(e.target.value as 'apd_distribution' | 'single_qubit_state' | 'max_contrast')}
          >
            <option value="apd_distribution">目标 APD 概率分布匹配 (最小化 TVD)</option>
            <option value="single_qubit_state">目标单光子偏振态制备 (最大保真度)</option>
            <option value="max_contrast">最大干涉对比度 / Bell-CHSH 违背</option>
          </select>

          {goalType === 'single_qubit_state' && (
            <div style={{ display: 'flex', gap: 4, flexWrap: 'wrap' }}>
              {['H', 'V', 'D', 'A', 'R', 'L'].map((st) => (
                <button
                  key={st}
                  type="button"
                  className={`btn btn-sm ${targetState === st ? 'btn-primary' : ''}`}
                  onClick={() => setTargetState(st)}
                >
                  |{st}⟩
                </button>
              ))}
            </div>
          )}

          {goalType === 'apd_distribution' && (
            <label style={{ fontSize: 11, color: 'var(--text-muted)' }}>
              目标概率向量（共 {obs.apds.length} 个 APD，逗号分隔；留空自动均匀分布）
              <input
                className="input mono"
                style={{ width: '100%', marginTop: 3 }}
                value={distText}
                onChange={(e) => setDistText(e.target.value)}
                placeholder="例如: 0, 0.5, 0.5, 0"
              />
            </label>
          )}

          <label style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: 11, color: 'var(--text-secondary)' }}>
            <span>波片安装抖动稳健半径 ±σ</span>
            <span className="mono">{robustSigma.toFixed(2)}°</span>
          </label>
          <input
            type="range"
            min={0}
            max={1.0}
            step={0.05}
            value={robustSigma}
            onChange={(e) => setRobustSigma(Number(e.target.value))}
          />

          <div style={{ display: 'flex', gap: 6 }}>
            <button className="btn btn-primary btn-sm" style={{ flex: 1 }} disabled={solvingInv || busy} onClick={() => void handleRunInverse(false)}>
              {solvingInv ? '逆向优化中…' : '编译最优参数'}
            </button>
            {isSandbox && (
              <button className="btn btn-pass btn-sm" style={{ flex: 1 }} disabled={solvingInv || busy} onClick={() => void handleRunInverse(true)}>
                编译并直接上台
              </button>
            )}
          </div>
          {invErr && <div style={{ fontSize: 11, color: '#fca5a5' }}>{invErr}</div>}

          {invRes && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8, marginTop: 4 }}>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6, fontSize: 11 }}>
                <div className="metric-box">
                  <span className="metric-k">优化前 → 优化后 ({invRes.metric_name})</span>
                  <span className="metric-v mono" style={{ color: '#6ee7b7' }}>
                    {invRes.before.score.toFixed(4)} → {invRes.after.score.toFixed(4)}
                  </span>
                </div>
                <div className="metric-box">
                  <span className="metric-k">±{invRes.robust_sigma_deg}° 抖动漂移</span>
                  <span className="metric-v mono">{invRes.after.max_drift_at_sigma.toFixed(5)}</span>
                </div>
              </div>

              {invRes.lens_recommendation && (
                <div style={{ fontSize: 11, color: '#7dd3fc', background: 'rgba(14,165,233,0.08)', border: '1px solid rgba(56,189,248,0.25)', borderRadius: 6, padding: '6px 8px' }}>
                  透镜匹配建议：{invRes.lens_recommendation.component_id} 距光源 {invRes.lens_recommendation.distance_from_source_mm} mm，推荐{' '}
                  <strong className="mono">{invRes.lens_recommendation.recommended_thorlabs_part}</strong>
                </div>
              )}

              <div style={{ maxHeight: 145, overflowY: 'auto', border: '1px solid var(--border-subtle)', borderRadius: 6 }}>
                <table className="data-table" style={{ width: '100%', fontSize: 10.5 }}>
                  <thead>
                    <tr>
                      <th>器件</th>
                      <th style={{ textAlign: 'right' }}>原值</th>
                      <th style={{ textAlign: 'right' }}>优化值</th>
                    </tr>
                  </thead>
                  <tbody>
                    {invRes.optimized_params.map((p) => (
                      <tr key={`${p.component_id}-${p.param}`}>
                        <td className="mono">{p.component_id}</td>
                        <td className="mono" style={{ textAlign: 'right', color: 'var(--text-muted)' }}>
                          {p.before.toFixed(1)}°
                        </td>
                        <td className="mono" style={{ textAlign: 'right', color: '#fde68a', fontWeight: 600 }}>
                          {p.after.toFixed(2)}°
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
