import { MultiDofWorkbench } from './MultiDofWorkbench';
import type { PresetInfo } from '../types';
import React, { useEffect, useState } from 'react';
import { ContinuousRayPanel } from './ContinuousRayPanel';
import { api } from '../api';
import type {
  BosonSamplingResult,
  CausalBellResult,
  ContextualityTradeoffResult,
  Gaussian3DResult,
  HomResult,
  LgBeamMap,
  OamCglmpResult,
  OamWalkResult,
  QuantumSwitchBatteryResult,
  SystemIdResult, PublishedCalibration,
} from '../types';

export type AdvancedSubTab = 'gaussian' | 'hom_boson' | 'oam' | 'ico_switch' | 'system_id' | 'continuous_ray' | 'multidof';

interface Props {
  sessionId: string;
  presets: PresetInfo[];
  onLoadPreset: (id: string) => void;
  initialSubTab?: AdvancedSubTab;
}

const HEAT_STOPS = [
  [10, 15, 28],
  [21, 74, 138],
  [56, 189, 248],
  [167, 243, 208],
  [253, 224, 71],
];

function heatColor(v: number): string {
  const t = Math.max(0, Math.min(1, v));
  const scaled = t * (HEAT_STOPS.length - 1);
  const idx = Math.min(HEAT_STOPS.length - 2, Math.floor(scaled));
  const frac = scaled - idx;
  const a = HEAT_STOPS[idx];
  const b = HEAT_STOPS[idx + 1];
  const r = Math.round(a[0] + (b[0] - a[0]) * frac);
  const g = Math.round(a[1] + (b[1] - a[1]) * frac);
  const bl = Math.round(a[2] + (b[2] - a[2]) * frac);
  return `rgb(${r},${g},${bl})`;
}

function phaseColor(rad: number): string {
  const deg = (((rad * 180) / Math.PI) % 360 + 360) % 360;
  return `hsl(${deg.toFixed(0)}, 76%, 54%)`;
}

function CausticChart({ data }: { data: Gaussian3DResult }) {
  const pts = data.profile;
  if (!pts.length) return null;
  const W = 740;
  const H = 236;
  const padL = 50;
  const padR = 20;
  const padT = 22;
  const padB = 34;
  const pw = W - padL - padR;
  const ph = H - padT - padB;
  const maxZ = Math.max(10, pts[pts.length - 1].z_mm);
  const maxW = Math.max(1.2, ...pts.map((p) => Math.max(p.wx_mm, p.wy_mm))) * 1.25;
  const toX = (z: number) => padL + (z / maxZ) * pw;
  const midY = padT + ph / 2;
  const toY = (w: number) => midY - (w / maxW) * (ph / 2);

  const upperX = pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${toX(p.z_mm).toFixed(1)},${toY(p.wx_mm).toFixed(1)}`).join(' ');
  const lowerX = pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${toX(p.z_mm).toFixed(1)},${toY(-p.wx_mm).toFixed(1)}`).join(' ');
  const areaX =
    upperX +
    ' ' +
    [...pts]
      .reverse()
      .map((p) => `L${toX(p.z_mm).toFixed(1)},${toY(-p.wx_mm).toFixed(1)}`)
      .join(' ') +
    ' Z';

  const upperY = pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${toX(p.z_mm).toFixed(1)},${toY(p.wy_mm).toFixed(1)}`).join(' ');
  const lowerY = pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${toX(p.z_mm).toFixed(1)},${toY(-p.wy_mm).toFixed(1)}`).join(' ');

  const optics = pts.filter((p) => p.type !== 'FREE_SPACE');
  const yTicks = [maxW, maxW * 0.5, 0, -maxW * 0.5, -maxW];

  return (
    <svg width="100%" viewBox={`0 0 ${W} ${H}`} style={{ display: 'block', background: '#0a0d13', borderRadius: 6, border: '1px solid #20293a' }}>
      {yTicks.map((v, idx) => (
        <g key={idx}>
          <line
            x1={padL}
            y1={toY(v)}
            x2={W - padR}
            y2={toY(v)}
            stroke={v === 0 ? '#273449' : '#161e2e'}
            strokeWidth={1}
            strokeDasharray={v === 0 ? '4 3' : undefined}
          />
          <text x={padL - 6} y={toY(v) + 3} textAnchor="end" fill="#64748b" fontSize={9.5} fontFamily="var(--font-mono)">
            {v >= 0 ? `+${v.toFixed(1)}` : v.toFixed(1)}
          </text>
        </g>
      ))}
      <path d={areaX} fill="rgba(56,189,248,0.14)" />
      <path d={upperX} fill="none" stroke="#38bdf8" strokeWidth={2} />
      <path d={lowerX} fill="none" stroke="#38bdf8" strokeWidth={2} />
      <path d={upperY} fill="none" stroke="#fbbf24" strokeWidth={1.6} strokeDasharray="4 3" />
      <path d={lowerY} fill="none" stroke="#fbbf24" strokeWidth={1.6} strokeDasharray="4 3" />

      {optics.map((op, i) => {
        const cx = toX(op.z_mm);
        const isLensOrCrystal = op.type === 'LENS' || op.type === 'BD' || op.type === 'PPKTP' || op.type === 'FC';
        return (
          <g key={`${op.component_id}-${i}`}>
            <line
              x1={cx}
              y1={padT}
              x2={cx}
              y2={padT + ph}
              stroke={isLensOrCrystal ? 'rgba(148,163,184,0.42)' : 'rgba(100,116,139,0.2)'}
              strokeWidth={1}
              strokeDasharray="2 3"
            />
            {isLensOrCrystal && (
              <text x={cx} y={padT - 6} textAnchor="middle" fill="#cbd5e1" fontSize={8.8} fontFamily="var(--font-mono)">
                {op.type}
              </text>
            )}
            {(i === 0 || i === optics.length - 1 || i % 3 === 0) && (
              <text x={cx} y={H - 10} textAnchor="middle" fill="#94a3b8" fontSize={8.8} fontFamily="var(--font-mono)">
                {op.z_mm.toFixed(0)}mm
              </text>
            )}
          </g>
        );
      })}
      <text x={14} y={padT + ph / 2} textAnchor="middle" fill="#64748b" fontSize={9.5} transform={`rotate(-90 14 ${padT + ph / 2})`}>
        束腰半径 w (mm)
      </text>
    </svg>
  );
}

function HomDipChart({ data }: { data: HomResult }) {
  const pts = data.curve;
  if (!pts.length) return null;
  const W = 460;
  const H = 220;
  const padL = 44;
  const padR = 16;
  const padT = 18;
  const padB = 32;
  const pw = W - padL - padR;
  const ph = H - padT - padB;
  const minX = pts[0].delay_um;
  const maxX = pts[pts.length - 1].delay_um;
  const toX = (x: number) => padL + ((x - minX) / Math.max(1e-6, maxX - minX)) * pw;
  const toY = (v: number) => padT + ph - (Math.max(0, Math.min(0.6, v)) / 0.6) * ph;
  const line = pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${toX(p.delay_um).toFixed(1)},${toY(p.coincidence_prob).toFixed(1)}`).join(' ');
  const pInf = data.metrics.p_coinc_infinite_delay;
  const pMin = data.metrics.p_coinc_zero_delay;

  return (
    <svg width="100%" viewBox={`0 0 ${W} ${H}`} style={{ display: 'block', background: '#0a0d13', borderRadius: 6, border: '1px solid #20293a' }}>
      {[0, 0.25, 0.5].map((v) => (
        <g key={v}>
          <line x1={padL} y1={toY(v)} x2={W - padR} y2={toY(v)} stroke="#182132" strokeWidth={1} />
          <text x={padL - 6} y={toY(v) + 3} textAnchor="end" fill="#64748b" fontSize={9} fontFamily="var(--font-mono)">
            {(v * 100).toFixed(0)}%
          </text>
        </g>
      ))}
      <line x1={padL} y1={toY(pInf)} x2={W - padR} y2={toY(pInf)} stroke="rgba(148,163,184,0.45)" strokeWidth={1.2} strokeDasharray="4 3" />
      <line x1={toX(0)} y1={padT} x2={toX(0)} y2={padT + ph} stroke="rgba(56,189,248,0.28)" strokeWidth={1} strokeDasharray="2 3" />
      <path d={line} fill="none" stroke="#38bdf8" strokeWidth={2.2} />
      <circle cx={toX(0)} cy={toY(pMin)} r={4} fill="#0a0d13" stroke="#34d399" strokeWidth={2} />
      <text x={W - padR - 4} y={padT + 10} textAnchor="end" fill="#34d399" fontSize={10} fontWeight={600} fontFamily="var(--font-mono)">
        V_HOM = {(data.metrics.hom_visibility * 100).toFixed(2)}%
      </text>
      {[-300, -150, 0, 150, 300].map((um) =>
        um >= minX && um <= maxX ? (
          <text key={um} x={toX(um)} y={H - 10} textAnchor="middle" fill="#94a3b8" fontSize={9} fontFamily="var(--font-mono)">
            {um}μm
          </text>
        ) : null
      )}
    </svg>
  );
}

function JsaHeatmapSvg({ heatmap, wlAxis }: { heatmap: number[][]; wlAxis: number[] }) {
  const n = heatmap.length;
  if (!n) return null;
  const size = 220;
  const pad = 26;
  const inner = size - pad - 10;
  const cell = inner / n;
  const wMin = wlAxis[wlAxis.length - 1] ?? 805;
  const wMax = wlAxis[0] ?? 815;
  return (
    <svg width="100%" viewBox={`0 0 ${size} ${size}`} style={{ display: 'block', maxWidth: 240, margin: '0 auto', background: '#0a0d13', borderRadius: 6, border: '1px solid #20293a' }}>
      {heatmap.map((row, r) =>
        row.map((val, c) => (
          <rect
            key={`${r}-${c}`}
            x={pad + c * cell}
            y={10 + (n - 1 - r) * cell}
            width={cell + 0.3}
            height={cell + 0.3}
            fill={heatColor(val)}
          />
        ))
      )}
      <text x={pad} y={size - 8} fill="#94a3b8" fontSize={8.5} fontFamily="var(--font-mono)">
        {wMin.toFixed(1)}nm
      </text>
      <text x={pad + inner} y={size - 8} textAnchor="end" fill="#94a3b8" fontSize={8.5} fontFamily="var(--font-mono)">
        {wMax.toFixed(1)}nm
      </text>
      <text x={pad + inner / 2} y={size - 8} textAnchor="middle" fill="#cbd5e1" fontSize={8.5}>
        λ_i
      </text>
      <text x={11} y={10 + inner / 2} textAnchor="middle" fill="#cbd5e1" fontSize={8.5} transform={`rotate(-90 11 ${10 + inner / 2})`}>
        λ_s (nm)
      </text>
    </svg>
  );
}

function BosonSamplingChart({ data }: { data: BosonSamplingResult }) {
  const top = data.outcomes.slice(0, 14);
  if (!top.length) return null;
  const W = 740;
  const H = 220;
  const padL = 44;
  const padR = 16;
  const padT = 18;
  const padB = 44;
  const pw = W - padL - padR;
  const ph = H - padT - padB;
  const yMax = Math.max(0.08, ...top.map((o) => Math.max(o.p_quantum, o.p_distinguishable))) * 1.18;
  const slot = pw / top.length;
  const toY = (v: number) => padT + ph - (Math.min(yMax, v) / yMax) * ph;

  return (
    <svg width="100%" viewBox={`0 0 ${W} ${H}`} style={{ display: 'block', background: '#0a0d13', borderRadius: 6, border: '1px solid #20293a' }}>
      {[0, yMax * 0.5, yMax].map((v, i) => (
        <g key={i}>
          <line x1={padL} y1={toY(v)} x2={W - padR} y2={toY(v)} stroke="#182132" strokeWidth={1} />
          <text x={padL - 5} y={toY(v) + 3} textAnchor="end" fill="#64748b" fontSize={9} fontFamily="var(--font-mono)">
            {(v * 100).toFixed(1)}%
          </text>
        </g>
      ))}
      {top.map((o, i) => {
        const cx = padL + (i + 0.5) * slot;
        const bw = Math.min(28, slot * 0.54);
        const yQ = toY(o.p_quantum);
        const yD = toY(o.p_distinguishable);
        return (
          <g key={o.occupation}>
            <rect
              x={cx - bw / 2}
              y={yQ}
              width={bw}
              height={Math.max(1, padT + ph - yQ)}
              rx={2}
              fill={o.is_bunched ? 'rgba(192,132,252,0.38)' : 'rgba(56,189,248,0.38)'}
              stroke={o.is_bunched ? '#c084fc' : '#38bdf8'}
              strokeWidth={1.2}
            />
            <polygon
              points={`${cx},${yD - 4} ${cx + 4},${yD} ${cx},${yD + 4} ${cx - 4},${yD}`}
              fill="#0a0d13"
              stroke="#fbbf24"
              strokeWidth={1.6}
            />
            <text
              x={cx}
              y={H - 12}
              textAnchor="middle"
              fill="#94a3b8"
              fontSize={8.2}
              fontFamily="var(--font-mono)"
            >
              {o.occupation.replace(/\|/g, '').replace(/⟩/g, '').replace(/,/g, '')}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

function LgFieldSvg({ map, mode, label }: { map: LgBeamMap; mode: 'intensity' | 'phase'; label: string }) {
  const n = map.grid_size;
  const size = 148;
  const cell = (size - 16) / n;
  return (
    <div style={{ textAlign: 'center' }}>
      <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} style={{ display: 'block', margin: '0 auto', background: '#0a0d13', borderRadius: 6, border: '1px solid #20293a' }}>
        {Array.from({ length: n }).map((_, r) =>
          Array.from({ length: n }).map((__, c) => {
            const val = mode === 'intensity' ? map.intensity[r][c] : map.phase_rad[r][c];
            const fill =
              mode === 'intensity'
                ? heatColor(val)
                : map.intensity[r][c] < 0.04
                ? '#0a0d13'
                : phaseColor(val);
            return <rect key={`${r}-${c}`} x={8 + c * cell} y={8 + r * cell} width={cell + 0.3} height={cell + 0.3} fill={fill} />;
          })
        )}
      </svg>
      <div style={{ fontSize: 11, color: 'var(--text-secondary)', marginTop: 4 }}>{label}</div>
    </div>
  );
}

function OamDistChart({ data }: { data: OamWalkResult }) {
  const dist = data.distribution;
  const W = 440;
  const H = 188;
  const padL = 38;
  const padR = 12;
  const padT = 14;
  const padB = 28;
  const pw = W - padL - padR;
  const ph = H - padT - padB;
  const yMax = Math.max(0.35, ...dist.map((d) => d.prob)) * 1.15;
  const slot = pw / Math.max(1, dist.length);
  const toY = (v: number) => padT + ph - (Math.min(yMax, v) / yMax) * ph;

  return (
    <svg width="100%" viewBox={`0 0 ${W} ${H}`} style={{ display: 'block', background: '#0a0d13', borderRadius: 6, border: '1px solid #20293a' }}>
      {[0, yMax * 0.5, yMax].map((v, i) => (
        <g key={i}>
          <line x1={padL} y1={toY(v)} x2={W - padR} y2={toY(v)} stroke="#182132" strokeWidth={1} />
          <text x={padL - 5} y={toY(v) + 3} textAnchor="end" fill="#64748b" fontSize={9} fontFamily="var(--font-mono)">
            {(v * 100).toFixed(0)}%
          </text>
        </g>
      ))}
      {dist.map((d, i) => {
        const cx = padL + (i + 0.5) * slot;
        const bw = Math.min(22, slot * 0.62);
        const y = toY(d.prob);
        const fill = d.s3_circular >= 0 ? 'rgba(56,189,248,0.42)' : 'rgba(192,132,252,0.42)';
        const stroke = d.s3_circular >= 0 ? '#38bdf8' : '#c084fc';
        return (
          <g key={d.l}>
            <rect x={cx - bw / 2} y={y} width={bw} height={Math.max(1, padT + ph - y)} rx={2} fill={fill} stroke={stroke} strokeWidth={1.1} />
            <text x={cx} y={H - 8} textAnchor="middle" fill="#94a3b8" fontSize={8.5} fontFamily="var(--font-mono)">
              {d.l}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

function OamCorrMatrixSvg({ data }: { data: OamCglmpResult }) {
  const mat = data.correlation_matrix;
  const d = mat.length;
  const size = 180;
  const pad = 28;
  const inner = size - pad - 10;
  const cell = inner / Math.max(1, d);
  const maxVal = Math.max(0.05, ...mat.flat());

  return (
    <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} style={{ display: 'block', margin: '0 auto', background: '#0a0d13', borderRadius: 6, border: '1px solid #20293a' }}>
      {mat.map((row, r) =>
        row.map((val, c) => (
          <g key={`${r}-${c}`}>
            <rect x={pad + c * cell} y={10 + r * cell} width={cell - 1.5} height={cell - 1.5} rx={2} fill={heatColor(val / maxVal)} />
            {d <= 5 && (
              <text
                x={pad + (c + 0.5) * cell}
                y={10 + (r + 0.55) * cell}
                textAnchor="middle"
                fill={val / maxVal > 0.55 ? '#0a0d13' : '#cbd5e1'}
                fontSize={8.5}
                fontWeight={600}
                fontFamily="var(--font-mono)"
              >
                {(val * 100).toFixed(0)}
              </text>
            )}
          </g>
        ))
      )}
      {data.oam_modes.map((ell, idx) => (
        <g key={ell}>
          <text x={pad + (idx + 0.5) * cell} y={size - 6} textAnchor="middle" fill="#94a3b8" fontSize={8.5} fontFamily="var(--font-mono)">
            {ell}
          </text>
          <text x={pad - 6} y={10 + (idx + 0.58) * cell} textAnchor="end" fill="#94a3b8" fontSize={8.5} fontFamily="var(--font-mono)">
            {ell}
          </text>
        </g>
      ))}
    </svg>
  );
}

function PublishedSourceCard() {
  const [result, setResult] = useState<PublishedCalibration | null>(null);
  const [selected, setSelected] = useState('fig3b-7');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const curves = result ? [...result.train.curves, ...result.holdout.curves] : [];
  const curve = curves.find(c => selected === c.panel + '-' + c.step);
  const peak = curve ? Math.max(...curve.points.flatMap(p => [p.experiment + (p.errorbar ?? 0), p.prediction, p.calibrated])) : 1;
  const scale = 100 / peak;
  const colors = ['var(--text-primary)', 'var(--accent-primary)', 'var(--status-pass)'];
  async function run() {
    setLoading(true);
    setError('');
    try {
      setResult(await api.runPublishedCalibration());
    } catch (e) {
      setError(e instanceof Error ? e.message : '读取实测数据失败，请重试');
    } finally {
      setLoading(false);
    }
  }
  return (
    <section className="panel-surface" style={{ padding: 14, display: 'grid', gap: 12 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
        <strong>真实公开论文 Source Data 对标 · 薛鹏组 Nature Physics 2020</strong>
        <button className="btn btn-primary" disabled={loading} onClick={run}>{loading ? '标定中…' : '运行实测标定'}</button>
      </div>
      {error && <p role="alert">{error}</p>}
      {result && <>
        <div style={{ overflowWrap: 'anywhere' }}>
          <a style={{ color: 'var(--optic-h)' }} href={'https://doi.org/' + result.doi}>DOI {result.doi}</a> · <a style={{ color: 'var(--optic-h)' }} href={result.url}>原始 Excel</a>
          <div className="mono">SHA-256 {result.sha256}</div>
        </div>
        <div style={{ overflowX: 'auto' }}>
          <table className="data-table">
            <thead><tr>{['步数', '标定前 TVD', '标定后 TVD', '标定前 χ²/dof', '标定后 χ²/dof'].map(s => <th key={s}>{s}</th>)}</tr></thead>
            <tbody>{(['train', 'holdout'] as const).map(key => {
              const s = result[key];
              return <tr key={key}><th>{key === 'train' ? '训练 · 1–5' : '留出 · 6–7'}</th>
                <td>{s.uncalibrated_tvd.toFixed(5)}</td><td>{s.calibrated_tvd.toFixed(5)}</td>
                <td>{s.uncalibrated_chi2_per_dof?.toFixed(2) ?? '—'}</td>
                <td>{s.calibrated_chi2_per_dof?.toFixed(2) ?? '—'}</td></tr>;
            })}</tbody>
          </table>
        </div>
        <small>TVD 按实测格点归一化。χ² 使用原始强度及第 7 步非零误差棒。</small>
        <label>逐格点强度 <select className="select" value={selected} onChange={e => setSelected(e.target.value)}>
          {curves.map(c => <option key={c.panel + '-' + c.step} value={c.panel + '-' + c.step}>
            {c.panel} · 第 {c.step} 步
          </option>)}
        </select></label>
        {curve && <figure style={{ margin: 0 }}>
          <figcaption>{['实测', '标定前', '标定后'].map((label, i) => <span key={label} style={{ color: colors[i], marginRight: 12 }}>{label}</span>)}</figcaption>
          <svg viewBox="0 0 600 135" width="100%" role="img" aria-label={curve.panel + ' 逐格点强度，三列依次为实测、标定前和标定后'}>
            {[0, .5, 1].map(f => <g key={f}>
              <text x={32} y={110-f*100} textAnchor="end" fill="currentColor" fontSize="10">{(f*peak).toFixed(2)}</text>
              <line x1={38} x2={590} y1={107-f*100} y2={107-f*100} stroke="var(--border-strong)" />
            </g>)}
            {curve.points.map((p, i) => {
              const w = 545 / curve.points.length;
              return <g key={p.position} transform={`translate(${42 + i*w},0)`}>
                {[p.experiment, p.prediction, p.calibrated].map((v, j) =>
                  <rect key={j} x={w*j/4} y={107-v*scale} width={w/4} height={v*scale} fill={colors[j]}><title>{v.toPrecision(5)}</title></rect>)}
                {p.errorbar != null && <line x1={w/8} x2={w/8} y1={107-(p.experiment+p.errorbar)*scale}
                  y2={107-(p.experiment-p.errorbar)*scale} stroke="var(--text-secondary)" />}
                <text x={w*.375} y={125} textAnchor="middle" fill="currentColor" fontSize="11">{p.position}</text>
              </g>;
            })}
          </svg>
        </figure>}
      </>}
    </section>
  );
}

function MultiDofPublishedCalibrationCard() {
  const [bundle, setBundle] = useState<{ count: number; datasets: Record<string, any> } | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  async function run() {
    setLoading(true);
    setError('');
    try {
      setBundle(await api.runMultiDofPublishedCalibration());
    } catch (e) {
      setError(e instanceof Error ? e.message : '多自由度公开实测标定失败');
    } finally {
      setLoading(false);
    }
  }

  const dada = bundle?.datasets?.dada2011_oam_cglmp;
  const lu = bundle?.datasets?.lu2018_qfp_freqbin;
  const eberle = bundle?.datasets?.eberle2013_cv_epr;
  const nn = bundle?.datasets?.neergaard2006_cat_state;
  const pts: { d: number; split: string; experiment: number; errorbar: number; ideal: number; calibrated: number }[] =
    dada?.points ?? [];

  const px = (d: number) => 42 + ((d - 2) / 12) * 536;
  const py = (val: number) => 126 - ((Math.max(1.0, Math.min(3.1, val)) - 1.0) / 2.1) * 112;

  return (
    <section className="panel-surface" style={{ padding: 14, display: 'grid', gap: 12 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
        <div>
          <strong>多自由度公开 arXiv 实测留出标定（OAM · 频率箱 · CV EPR · 非高斯猫态）</strong>
          <div style={{ fontSize: 11.5, color: 'var(--text-secondary)', marginTop: 2 }}>
            实验观测取自 arXiv 一手原文表，派生效率链与单模假设单独标注：Dada 2011 (1104.5087)、Lu 2018 (1712.03992)、Eberle 2013 (1305.3383)、Neergaard-Nielsen 2006 (quant-ph/0602198)
          </div>
        </div>
        <button className="btn btn-primary" disabled={loading} onClick={run}>
          {loading ? '标定中…' : '运行四自由度实测留出标定'}
        </button>
      </div>
      {error && <p role="alert">{error}</p>}
      {bundle && dada && lu && eberle && nn && (
        <>
          <div style={{ overflowX: 'auto' }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>自由度 / 论文</th>
                  <th>训练 / 留出协议与假设</th>
                  <th>未标定理想孪生</th>
                  <th>标定后留出预测</th>
                  <th>公开实测基准</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>
                    <strong>OAM · Dada 2011</strong>
                    <div className="mono" style={{ fontSize: 11 }}>arXiv:1104.5087</div>
                  </td>
                  <td>Table 5 · d=2–7 训练 (dof={dada.train.dof ?? 3}, χ²/dof={dada.train.calibrated_chi2_per_dof.toFixed(2)}) → d=8–14 留出（等效高斯模型）</td>
                  <td className="mono">MAE {dada.holdout.uncalibrated_mae.toFixed(4)} · χ²/N {dada.holdout.uncalibrated_chi2_per_dof.toFixed(1)}</td>
                  <td className="mono" style={{ color: dada.passed ? 'var(--status-pass)' : 'var(--status-fail)' }}>
                    MAE {dada.holdout.calibrated_mae.toFixed(4)} · χ²/N {dada.holdout.calibrated_chi2_per_dof.toFixed(2)}
                  </td>
                  <td className="mono">d=2..14 共 13 维实测</td>
                </tr>
                <tr>
                  <td>
                    <strong>频率箱 QFP · Lu 2018</strong>
                    <div className="mono" style={{ fontSize: 11 }}>arXiv:1712.03992</div>
                  </td>
                  <td>仅验 Hadamard（不含 Tritter）· 标定 RF 深度 + 12.5 dB 插损链</td>
                  <td className="mono">P_H={lu.observables.hadamard_success_ideal.toFixed(4)} · F={lu.observables.hadamard_fidelity_ideal.toFixed(5)}</td>
                  <td className="mono" style={{ color: lu.passed ? 'var(--status-pass)' : 'var(--status-fail)' }}>
                    P_H={lu.observables.hadamard_success_calibrated.toFixed(4)} · F={lu.observables.hadamard_fidelity_calibrated.toFixed(6)}
                  </td>
                  <td className="mono">P_H=0.9739(3) · F=0.99998(3)</td>
                </tr>
                <tr>
                  <td>
                    <strong>CV EPR · Eberle 2013</strong>
                    <div className="mono" style={{ fontSize: 11 }}>arXiv:1305.3383</div>
                  </td>
                  <td>合成效率 η={eberle.fitted_params.published_total_efficiency}，反推内部压缩 {eberle.fitted_params.inferred_opo_squeezing_db} dB（对称模型）</td>
                  <td className="mono">Reid={eberle.holdout_observable.ideal_lossless.toFixed(5)}</td>
                  <td
                    className="mono"
                    style={{
                      color: eberle.holdout_observable.within_paper_errorbar
                        ? 'var(--status-pass)'
                        : eberle.passed
                          ? 'var(--status-warn)'
                          : 'var(--status-fail)',
                    }}
                  >
                    Reid={eberle.holdout_observable.predicted.toFixed(5)}（相对 {eberle.holdout_observable.rel_gap_pct.toFixed(2)}% · {eberle.holdout_observable.residual_sigma >= 0 ? '+' : ''}{eberle.holdout_observable.residual_sigma.toFixed(1)}σ）
                  </td>
                  <td className="mono">Reid(B|A, 式(3))=0.0309(2)</td>
                </tr>
                <tr>
                  <td>
                    <strong>非高斯猫态 · Neergaard 2006</strong>
                    <div className="mono" style={{ fontSize: 11 }}>quant-ph/0602198</div>
                  </td>
                  <td>
                    单模假设 {nn.model_assumptions?.state_a_squeezing_db ?? 2.4}/{nn.model_assumptions?.state_b_squeezing_db ?? 3.0} dB（原文增益 1.8/2.3）· Fig. 3a 标定本底 → Fig. 3b 留出（仅判 W(0,0)）
                  </td>
                  <td className="mono">W(0,0)={nn.holdout_state_b.wigner_origin_hbar1_ideal.toFixed(4)}</td>
                  <td className="mono">
                    <span style={{ color: nn.holdout_state_b.within_1sigma ? 'var(--status-pass)' : 'var(--status-fail)' }}>
                      W(0,0)={nn.holdout_state_b.wigner_origin_hbar1_cal.toFixed(4)}
                    </span>
                    {' · '}
                    <span
                      style={{
                        color:
                          nn.holdout_state_b.cat_fidelity_within_tol
                            ? 'var(--status-pass)'
                            : 'var(--status-warn)',
                      }}
                    >
                      F(α={Number(nn.holdout_state_b.paper_cat_alpha ?? 1.3).toFixed(2)})={nn.holdout_state_b.cat_fidelity_at_paper_alpha.toFixed(3)}
                      {nn.holdout_state_b.cat_fidelity_within_tol ? '' : '（未过 F 容差）'}
                    </span>
                    （扫描最优 {nn.holdout_state_b.cat_fidelity_scan_opt.toFixed(3)}）
                  </td>
                  <td className="mono">
                    W(0,0)={Number(nn.holdout_state_b.wigner_origin_hbar1_exp ?? -0.04).toFixed(3)}±{Number(nn.holdout_state_b.wigner_origin_hbar1_err ?? 0.014).toFixed(3)} · F(α={Number(nn.holdout_state_b.paper_cat_alpha ?? 1.3).toFixed(2)})={Number(nn.holdout_state_b.cat_fidelity_exp ?? 0.53).toFixed(2)}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
          {pts.length > 0 && (
            <figure className="dof-figure" style={{ margin: 0 }}>
              <figcaption>
                Dada et al. (Nature Physics 2011, Table 5) · 高维 OAM CGLMP S_d 严格留出曲线（d=2–7 训练 / d=8–14 留出）
              </figcaption>
              <svg viewBox="0 0 600 150" role="img" aria-label="Dada 2011 高维 OAM CGLMP 实测与标定留出曲线">
                {/* Holdout shaded region */}
                <rect x={px(7.5)} y={12} width={px(14) - px(7.5) + 8} height={114} fill="rgba(56,189,248,0.06)" />
                <line x1={px(7.5)} y1={12} x2={px(7.5)} y2={126} stroke="#38bdf8" strokeDasharray="3 3" strokeWidth="0.9" />
                <text x={px(4.5)} y={22} textAnchor="middle">训练集 d=2..7</text>
                <text x={px(11)} y={22} textAnchor="middle">严格留出 d=8..14</text>
                {/* Classical bound S_d = 2.0 */}
                <line x1={38} y1={py(2.0)} x2={586} y2={py(2.0)} stroke="#fb7185" strokeDasharray="4 3" strokeWidth="0.9" />
                <text x={35} y={py(2.0) + 3} textAnchor="end">2.0</text>
                <text x={35} y={py(3.0) + 3} textAnchor="end">3.0</text>
                <text x={35} y={py(1.0) + 3} textAnchor="end">1.0</text>
                <path className="dof-axis" d="M38 12v114h548" />
                {/* Ideal theory curve */}
                <polyline
                  fill="none"
                  stroke="#64748b"
                  strokeDasharray="3 2"
                  strokeWidth="1.2"
                  points={pts.map((p) => `${px(p.d)},${py(p.ideal)}`).join(' ')}
                />
                {/* Calibrated curve */}
                <polyline
                  fill="none"
                  stroke="#34d399"
                  strokeWidth="1.8"
                  points={pts.map((p) => `${px(p.d)},${py(p.calibrated)}`).join(' ')}
                />
                {/* Measured points + error bars */}
                {pts.map((p) => (
                  <g key={p.d}>
                    <line
                      x1={px(p.d)}
                      y1={py(p.experiment + p.errorbar)}
                      x2={px(p.d)}
                      y2={py(p.experiment - p.errorbar)}
                      stroke="#f8fafc"
                      strokeWidth="1.1"
                    />
                    <circle cx={px(p.d)} cy={py(p.experiment)} r="2.8" fill="#f8fafc">
                      <title>d={p.d} ({p.split}): exp={p.experiment}±{p.errorbar}, cal={p.calibrated}</title>
                    </circle>
                    <text x={px(p.d)} y={142} textAnchor="middle">{p.d}</text>
                  </g>
                ))}
              </svg>
              <small>白点及误差棒为 Dada 2011 实测，灰虚线为理想最大纠缠预测，绿实线为仅用 d=2..7 标定后的物理模型预测，红虚线为局域经典界 S_d = 2.0。</small>
            </figure>
          )}
        </>
      )}
    </section>
  );
}

function SystemIdTvdChart({ data }: { data: SystemIdResult }) {
  const bars = [
    { label: '未标定训练集', val: data.train.uncalibrated_tvd_pct, color: '#fb7185' },
    { label: '标定后训练集', val: data.train.calibrated_tvd_pct, color: '#38bdf8' },
  ];
  if (data.holdout) {
    bars.push({ label: '未标定未见留出', val: data.holdout.uncalibrated_tvd_pct, color: '#f97316' });
    bars.push({ label: '标定后未见留出', val: data.holdout.calibrated_tvd_pct, color: '#34d399' });
  }
  const W = 540;
  const H = 212;
  const padL = 48;
  const padR = 20;
  const padT = 32;
  const padB = 34;
  const pw = W - padL - padR;
  const ph = H - padT - padB;
  const yMax = Math.max(1.0, ...bars.map((b) => b.val)) * 1.18;
  const toY = (v: number) => padT + ph - (Math.min(yMax, v) / yMax) * ph;
  const slot = pw / bars.length;
  const floor = data.holdout?.poisson_floor_tvd_pct ?? data.train.poisson_floor_tvd_pct;

  return (
    <svg width="100%" viewBox={`0 0 ${W} ${H}`} style={{ display: 'block', background: '#0a0d13', borderRadius: 6, border: '1px solid #20293a' }}>
      <text x={padL} y={16} fill="#34d399" fontSize={9} fontFamily="var(--font-mono)">
        ── 合成自测阈值 0.30%
      </text>
      <text x={padL + 118} y={16} fill="#fbbf24" fontSize={9} fontFamily="var(--font-mono)">
        ┄┄ 泊松散粒噪声底 {floor.toFixed(3)}%
      </text>
      {[0, yMax * 0.5, yMax].map((v, idx) => (
        <g key={idx}>
          <line x1={padL} y1={toY(v)} x2={W - padR} y2={toY(v)} stroke="#182132" strokeWidth={1} />
          <text x={padL - 6} y={toY(v) + 3} textAnchor="end" fill="#64748b" fontSize={9} fontFamily="var(--font-mono)">
            {v.toFixed(1)}%
          </text>
        </g>
      ))}
      <line x1={padL} y1={toY(0.3)} x2={W - padR} y2={toY(0.3)} stroke="#34d399" strokeWidth={1.1} strokeDasharray="4 3" />
      <line x1={padL} y1={toY(floor)} x2={W - padR} y2={toY(floor)} stroke="#fbbf24" strokeWidth={1.1} strokeDasharray="2 3" />
      {bars.map((b, i) => {
        const cx = padL + (i + 0.5) * slot;
        const bw = Math.min(48, slot * 0.44);
        const y = toY(b.val);
        return (
          <g key={b.label}>
            <rect x={cx - bw / 2} y={y} width={bw} height={Math.max(2, padT + ph - y)} rx={3} fill={b.color} fillOpacity={0.34} stroke={b.color} strokeWidth={1.5} />
            <text x={cx} y={Math.max(padT + 8, y - 6)} textAnchor="middle" fill="#e2e8f0" fontSize={10} fontWeight={600} fontFamily="var(--font-mono)">
              {b.val.toFixed(3)}%
            </text>
            <text x={cx} y={H - 10} textAnchor="middle" fill="#94a3b8" fontSize={9.5}>
              {b.label}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

export const AdvancedOpticsView: React.FC<Props> = ({ presets, onLoadPreset, sessionId, initialSubTab = 'gaussian' }) => {
  const [subTab, setSubTab] = useState<AdvancedSubTab>(initialSubTab);

  // Sub-tab 1: 3D Gaussian ABCD & SMF Coupling (raytracing Thorlabs lenses)
  const [gSource, setGSource] = useState<string>('quantum_walk_3step');
  const [thorlabsPart, setThorlabsPart] = useState<string>('');
  const [waistUm, setWaistUm] = useState<number>(28);
  const [deltaTempC, setDeltaTempC] = useState<number>(0.5);
  const [lensTiltDeg, setLensTiltDeg] = useState<number>(4.0);
  const [fcOffsetUm, setFcOffsetUm] = useState<number>(0.6);
  const [couplerFmm, setCouplerFmm] = useState<number>(11.0);
  const [gResult, setGResult] = useState<Gaussian3DResult | null>(null);
  const [gError, setGError] = useState('');
  const [bsError, setBsError] = useState('');
  const [gLoading, setGLoading] = useState<boolean>(false);

  // Sub-tab 2: HOM & Boson Sampling (Perceval SLOS C++)
  const [crystalL, setCrystalL] = useState<number>(15.0);
  const [filterNm, setFilterNm] = useState<number>(3.0);
  const [polDiffDeg, setPolDiffDeg] = useState<number>(0.0);
  const [tempComp, setTempComp] = useState<boolean>(true);
  const [homResult, setHomResult] = useState<HomResult | null>(null);

  const [bsNetwork, setBsNetwork] = useState<string>('haar_5_3ph');
  const [bsIndist, setBsIndist] = useState<number>(1.0);
  const [bsG2, setBsG2] = useState<number>(0.0);
  const [bsCollisionFree, setBsCollisionFree] = useState<boolean>(false);
  const [bsResult, setBsResult] = useState<BosonSamplingResult | null>(null);

  // Sub-tab 3: High-Dim OAM (LightPipes 2D FFT)
  const [oamSteps, setOamSteps] = useState<number>(6);
  const [oamDeltaDeg, setOamDeltaDeg] = useState<number>(180);
  const [oamQwpDeg, setOamQwpDeg] = useState<number>(0);
  const [oamInitPol, setOamInitPol] = useState<string>('H');
  const [oamPropZ, setOamPropZ] = useState<number>(0);
  const [oamWalk, setOamWalk] = useState<OamWalkResult | null>(null);

  const [cglmpDim, setCglmpDim] = useState<number>(3);
  const [spiralBw, setSpiralBw] = useState<number>(2.6);
  const [oamVis, setOamVis] = useState<number>(0.985);
  const [procrustean, setProcrustean] = useState<boolean>(false);
  const [oamCglmp, setOamCglmp] = useState<OamCglmpResult | null>(null);

  // Sub-tab 4: 13-Device Photonic Quantum Switch (ICO) & Contextuality Monogamy
  const [icoP, setIcoP] = useState<number>(0.75);
  const [icoVis, setIcoVis] = useState<number>(0.99);
  const [icoBattery, setIcoBattery] = useState<QuantumSwitchBatteryResult | null>(null);
  const [causalBell, setCausalBell] = useState<CausalBellResult | null>(null);
  const [ctxTheta, setCtxTheta] = useState<number>(30);
  const [ctxTradeoff, setCtxTradeoff] = useState<ContextualityTradeoffResult | null>(null);

  // Sub-tab 5: Lab System-ID Calibration (lmfit)
  const [calSeed, setCalSeed] = useState<number>(2026);
  const [calResult, setCalResult] = useState<SystemIdResult | null>(null);
  const [calLoading, setCalLoading] = useState<boolean>(false);
  const [calErr, setCalErr] = useState<string>('');
  const [csvText, setCsvText] = useState<string>('');
  const [showLmfitReport, setShowLmfitReport] = useState<boolean>(false);

  useEffect(() => {
    setSubTab(initialSubTab);
  }, [initialSubTab]);

  // Fetch 3D Gaussian
  useEffect(() => {
    if (subTab !== 'gaussian') return;
    let alive = true;
    setGError('');
    setGLoading(true);
    const call =
      gSource === '__session__' && sessionId
        ? api.getSessionGaussian3D(sessionId, {
            initial_waist_um: waistUm,
            ambient_delta_temp_c: deltaTempC,
            lens_tilt_deg: lensTiltDeg,
            fc_offset_um: fcOffsetUm,
            coupler_f_mm: couplerFmm,
            thorlabs_lens_part: thorlabsPart || null,
          })
        : api.runGaussian3D({
            preset_id: gSource === '__session__' ? 'quantum_walk_3step' : gSource,
            initial_waist_um: waistUm,
            ambient_delta_temp_c: deltaTempC,
            lens_tilt_deg: lensTiltDeg,
            fc_offset_um: fcOffsetUm,
            coupler_f_mm: couplerFmm,
            thorlabs_lens_part: thorlabsPart || null,
          });
    call
      .then((res) => {
        if (alive) setGResult(res);
      })
      .catch(e => { if (alive) { setGResult(null); setGError(String(e)); } })
      .finally(() => {
        if (alive) setGLoading(false);
      });
    return () => {
      alive = false;
    };
  }, [subTab, gSource, sessionId, waistUm, deltaTempC, lensTiltDeg, fcOffsetUm, couplerFmm, thorlabsPart]);

  // Fetch HOM
  useEffect(() => {
    if (subTab !== 'hom_boson') return;
    let alive = true;
    api
      .runHom({
        crystal_length_mm: crystalL,
        filter_s_fwhm_nm: filterNm,
        filter_i_fwhm_nm: filterNm,
        pol_angle_diff_deg: polDiffDeg,
        temporal_compensation: tempComp,
      })
      .then((res) => {
        if (alive) setHomResult(res);
      });
    return () => {
      alive = false;
    };
  }, [subTab, crystalL, filterNm, polDiffDeg, tempComp]);

  // Fetch Boson Sampling (Perceval SLOS C++)
  useEffect(() => {
    if (subTab !== 'hom_boson') return;
    let alive = true;
    setBsError('');
    api
      .runBosonSampling({
        network: bsNetwork,
        indistinguishability: bsIndist,
        g2: bsG2,
        only_collision_free: bsCollisionFree,
      })
      .then((res) => {
        if (alive) setBsResult(res);
      }).catch(e => { if (alive) { setBsResult(null); setBsError(String(e)); } });
    return () => {
      alive = false;
    };
  }, [subTab, bsNetwork, bsIndist, bsG2, bsCollisionFree]);

  // Fetch OAM Walk (LightPipes 2D FFT)
  useEffect(() => {
    if (subTab !== 'oam') return;
    let alive = true;
    api
      .runOamWalk({
        steps: oamSteps,
        q: 0.5,
        delta_deg: oamDeltaDeg,
        coin_qwp_deg: oamQwpDeg,
        coin_hwp_deg: 0,
        init_pol: oamInitPol,
        prop_z_mm: oamPropZ,
      })
      .then((res) => {
        if (alive) setOamWalk(res);
      });
    return () => {
      alive = false;
    };
  }, [subTab, oamSteps, oamDeltaDeg, oamQwpDeg, oamInitPol, oamPropZ]);

  // Fetch OAM CGLMP
  useEffect(() => {
    if (subTab !== 'oam') return;
    let alive = true;
    api
      .runOamCglmp({
        dim: cglmpDim,
        spiral_bandwidth_sigma: spiralBw,
        visibility: oamVis,
        optimize_procrustean: procrustean,
        prop_z_mm: oamPropZ,
      })
      .then((res) => {
        if (alive) setOamCglmp(res);
      });
    return () => {
      alive = false;
    };
  }, [subTab, cglmpDim, spiralBw, oamVis, procrustean, oamPropZ]);

  // Fetch 13-Device Photonic Quantum Switch (ICO Battery + Causal Bell + KCBS-CHSH)
  useEffect(() => {
    if (subTab !== 'ico_switch') return;
    let alive = true;
    void Promise.all([
      api.runQuantumSwitchBattery({ depol_p: icoP, switch_visibility: icoVis }).then((r) => alive && setIcoBattery(r)),
      api.runCausalBell({ visibility: icoVis }).then((r) => alive && setCausalBell(r)),
      api.runContextualityTradeoff({ theta_deg: ctxTheta, visibility: icoVis }).then((r) => alive && setCtxTradeoff(r)),
    ]);
    return () => {
      alive = false;
    };
  }, [subTab, icoP, icoVis, ctxTheta]);

  const handleRunBlindDemo = async () => {
    setCalLoading(true);
    setCalErr('');
    try {
      const res = await api.runBlindCalibration(calSeed);
      setCalResult(res);
      if (res.sample_csv) setCsvText(res.sample_csv);
    } catch (e) {
      setCalErr(e instanceof Error ? e.message : '标定反演失败');
    } finally {
      setCalLoading(false);
    }
  };

  const handleRunCsvCalibration = async () => {
    if (!csvText.trim()) {
      setCalErr('请先点击“运行合成噪声演示样例”载入示例 CSV，或粘贴您的实验台计数 CSV。');
      return;
    }
    setCalLoading(true);
    setCalErr('');
    try {
      const res = await api.runSystemIdCsv({
        preset_id: 'quantum_walk_3step',
        csv_text: csvText,
        reg_weight: 0.35,
      });
      setCalResult(res);
    } catch (e) {
      setCalErr(e instanceof Error ? e.message : 'CSV 反演标定失败');
    } finally {
      setCalLoading(false);
    }
  };

  return (
    <div className="page-scroll">
      <div className="page-container">
        <div className="page-header">
          <div>
            <h1 className="page-title">前沿光学仿真与实验台标定</h1>
            <p className="page-desc">
              选择实验模块，调整光源、光路与探测参数，对照仿真读数。
            </p>
          </div>
          <div className="segmented" role="tablist" aria-label="前沿物理子模块">
            <button className={subTab === 'multidof' ? 'active' : ''} onClick={() => setSubTab('multidof')}>全自由度实验台 (8-DOF)</button>
            <button className={subTab === 'gaussian' ? 'active' : ''} onClick={() => setSubTab('gaussian')}>
              3D 高斯与光纤耦合
            </button>
            <button className={subTab === 'hom_boson' ? 'active' : ''} onClick={() => setSubTab('hom_boson')}>
              HOM 与玻色采样
            </button>
            <button className={subTab === 'oam' ? 'active' : ''} onClick={() => setSubTab('oam')}>
              高维 OAM 空间模式
            </button>
            <button className={subTab === 'ico_switch' ? 'active' : ''} onClick={() => setSubTab('ico_switch')}>
              光子量子开关 (ICO)
            </button>
            <button className={subTab === 'system_id' ? 'active' : ''} onClick={() => setSubTab('system_id')}>
              System-ID 标定
            </button>
            <button className={subTab === 'continuous_ray' ? 'active' : ''} onClick={() => setSubTab('continuous_ray')}>
              任意角度 2D / 光学腔
            </button>
          </div>
        </div>

      {subTab === 'multidof' && <MultiDofWorkbench presets={presets} onLoad={onLoadPreset} />}
      {subTab === 'continuous_ray' && <ContinuousRayPanel />}
      {/* SUB-TAB 1: 3D ASTIGMATIC GAUSSIAN ABCD & 5 um SMF COUPLING */}
      {subTab === 'gaussian' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          <div className="panel-surface" style={{ padding: 14 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
              <strong style={{ fontSize: 13 }}>3D 像散高斯光束与 Thorlabs 真实商用厚透镜库</strong>
              {gResult?.backend && <span className="pill mono">{gResult.backend}</span>}
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(165px, 1fr))', gap: 12, alignItems: 'end' }}>
              <div>
                <div style={{ fontSize: 11.5, color: 'var(--text-secondary)', marginBottom: 4 }}>光路基准</div>
                <select className="select" style={{ width: '100%' }} value={gSource} onChange={(e) => setGSource(e.target.value)}>
                  {sessionId && <option value="__session__">当前工作台光路</option>}
                  <option value="quantum_walk_3step">3 步 BD 量子行走模板</option>
                  <option value="bell_chsh">双光子 Bell-CHSH 模板</option>
                  <option value="mzi">马赫-曾德尔干涉仪模板</option>
                </select>
              </div>
              <div>
                <div style={{ fontSize: 11.5, color: 'var(--text-secondary)', marginBottom: 4 }}>Thorlabs 准直消色差透镜</div>
                <select className="select" style={{ width: '100%' }} value={thorlabsPart} onChange={(e) => setThorlabsPart(e.target.value)}>
                  <option value="">自动匹配 (按焦距)</option>
                  {(gResult?.thorlabs_catalog || []).map((tl) => (
                    <option key={tl.part_id} value={tl.part_id}>
                      {tl.label} (f={tl.focal_mm}mm, L={tl.thickness_mm}mm)
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11.5, marginBottom: 4 }}>
                  <span style={{ color: 'var(--text-secondary)' }}>PPKTP 初始束腰 w₀</span>
                  <span className="mono">{waistUm} μm</span>
                </div>
                <input type="range" className="range-input" min={15} max={120} step={1} value={waistUm} onChange={(e) => setWaistUm(Number(e.target.value))} />
              </div>
              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11.5, marginBottom: 4 }}>
                  <span style={{ color: 'var(--text-secondary)' }}>环境温漂 ΔT</span>
                  <span className="mono">{deltaTempC >= 0 ? `+${deltaTempC.toFixed(1)}` : deltaTempC.toFixed(1)} °C</span>
                </div>
                <input type="range" className="range-input" min={-3} max={3} step={0.1} value={deltaTempC} onChange={(e) => setDeltaTempC(Number(e.target.value))} />
              </div>
              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11.5, marginBottom: 4 }}>
                  <span style={{ color: 'var(--text-secondary)' }}>准直透镜倾斜 α (像散)</span>
                  <span className="mono">{lensTiltDeg.toFixed(1)}°</span>
                </div>
                <input type="range" className="range-input" min={0} max={15} step={0.5} value={lensTiltDeg} onChange={(e) => setLensTiltDeg(Number(e.target.value))} />
              </div>
              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11.5, marginBottom: 4 }}>
                  <span style={{ color: 'var(--text-secondary)' }}>光纤耦合偏心 Δx</span>
                  <span className="mono">{fcOffsetUm.toFixed(1)} μm</span>
                </div>
                <input type="range" className="range-input" min={0} max={5} step={0.1} value={fcOffsetUm} onChange={(e) => setFcOffsetUm(Number(e.target.value))} />
              </div>
              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11.5, marginBottom: 4 }}>
                  <span style={{ color: 'var(--text-secondary)' }}>耦合非球面镜焦距 f_col</span>
                  <span className="mono">{couplerFmm.toFixed(1)} mm</span>
                </div>
                <input type="range" className="range-input" min={4.5} max={25} step={0.5} value={couplerFmm} onChange={(e) => setCouplerFmm(Number(e.target.value))} />
              </div>
            </div>
          </div>

          {(gError || gResult?.error) && <p role="alert" className="warning-strip">高斯光束计算失败 · {gError || gResult?.error}</p>}
          {gResult && !gResult.error && (
            <>
              <div className="kpi-strip" style={{ gridTemplateColumns: 'repeat(5, minmax(0, 1fr))', marginBottom: 0 }}>
                <div className="kpi-cell">
                  <div className="kpi-label">末端光斑半径 (w_x × w_y)</div>
                  <div className="kpi-value mono" style={{ fontSize: 18 }}>
                    {gResult.final_wx_mm.toFixed(2)} × {gResult.final_wy_mm.toFixed(2)} mm
                  </div>
                </div>
                <div className="kpi-cell">
                  <div className="kpi-label">像散比 w_x / w_y</div>
                  <div className="kpi-value mono" style={{ fontSize: 18, color: Math.abs(gResult.astigmatism_ratio - 1) > 0.03 ? '#fbbf24' : '#34d399' }}>
                    {gResult.astigmatism_ratio.toFixed(4)}
                  </div>
                </div>
                <div className="kpi-cell">
                  <div className="kpi-label">有限口径透过 / 球差 Strehl</div>
                  <div className="kpi-value mono" style={{ fontSize: 18 }}>
                    {(gResult.cumulative_clipping * 100).toFixed(2)}% / {(gResult.cumulative_strehl_sa * 100).toFixed(2)}%
                  </div>
                </div>
                <div className="kpi-cell">
                  <div className="kpi-label">厚晶体热双折射相移 Δφ_T</div>
                  <div className="kpi-value mono" style={{ fontSize: 18, color: Math.abs(gResult.cumulative_thermal_phase_deg) > 15 ? '#fb7185' : '#38bdf8' }}>
                    {gResult.cumulative_thermal_phase_deg >= 0 ? '+' : ''}
                    {gResult.cumulative_thermal_phase_deg.toFixed(1)}°
                  </div>
                </div>
                <div className="kpi-cell">
                  <div className="kpi-label">推荐 780HP 耦合焦距 f_opt</div>
                  <div className="kpi-value mono" style={{ fontSize: 18, color: '#34d399' }}>
                    {gResult.recommended_coupler_f_mm.toFixed(1)} mm
                  </div>
                </div>
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: '1.65fr 1fr', gap: 14 }}>
                <div className="panel-surface" style={{ padding: 14 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                    <strong>3D 像散高斯光束包络演化 (810 nm ABCD)</strong>
                    <span style={{ fontSize: 11, color: 'var(--text-secondary)' }}>
                      <span style={{ color: '#38bdf8', marginRight: 10 }}>实线：子午面 w_x(z)</span>
                      <span style={{ color: '#fbbf24' }}>虚线：弧矢面 w_y(z)</span>
                    </span>
                  </div>
                  <CausticChart data={gResult} />
                  <div
                    style={{
                      marginTop: 10,
                      padding: '8px 10px',
                      background: '#0b1019',
                      border: '1px solid var(--border-subtle)',
                      borderRadius: 6,
                      fontSize: 12,
                      color: 'var(--text-secondary)',
                      lineHeight: 1.5,
                    }}
                  >
                    {gLoading ? '正在重新追踪 3D ABCD 矩阵…' : gResult.mode_matching_advice}
                  </div>
                </div>

                <div className="panel-surface" style={{ padding: 14 }}>
                  <strong style={{ display: 'block', marginBottom: 10 }}>5.0 μm 单模光纤 (780HP) 模场重叠分解</strong>
                  {gResult.couplings.length === 0 ? (
                    <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>当前光路未包含光纤耦合器 (FC)。</div>
                  ) : (
                    gResult.couplings.map((cp) => (
                      <div
                        key={cp.component_id}
                        style={{
                          padding: 10,
                          background: '#0b1019',
                          border: '1px solid var(--border-subtle)',
                          borderRadius: 6,
                          marginBottom: 8,
                          fontSize: 12,
                        }}
                      >
                        <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 6 }}>
                          <span className="mono" style={{ fontWeight: 600 }}>
                            {cp.component_id} @ z={cp.z_mm}mm
                          </span>
                          <span className={`pill mono ${cp.eta_total >= 0.7 ? 'pill-pass' : 'pill-warn'}`}>
                            总耦合 η = {(cp.eta_total * 100).toFixed(2)}%
                          </span>
                        </div>
                        <table className="data-table" style={{ fontSize: 11.5 }}>
                          <tbody>
                            <tr>
                              <td style={{ color: 'var(--text-secondary)' }}>2D 复高斯模场重叠 (η_x · η_y)</td>
                              <td className="num-col">{(cp.eta_mode_overlap * 100).toFixed(2)}%</td>
                            </tr>
                            <tr>
                              <td style={{ color: 'var(--text-secondary)' }}>聚焦端面光斑 (w_fx × w_fy)</td>
                              <td className="num-col">
                                {cp.focused_wx_um.toFixed(2)} × {cp.focused_wy_um.toFixed(2)} μm
                              </td>
                            </tr>
                            <tr>
                              <td style={{ color: 'var(--text-secondary)' }}>780HP 光纤模场半径 w_fiber</td>
                              <td className="num-col">{cp.target_fiber_w0_um.toFixed(2)} μm (MFD 5.0 μm)</td>
                            </tr>
                            <tr>
                              <td style={{ color: 'var(--text-secondary)' }}>孔径截断 / 球差 Strehl</td>
                              <td className="num-col">
                                {(cp.eta_clipping * 100).toFixed(2)}% / {(cp.eta_spherical_aberration * 100).toFixed(2)}%
                              </td>
                            </tr>
                          </tbody>
                        </table>
                        <button
                          className="btn btn-sm"
                          style={{ marginTop: 8, width: '100%' }}
                          onClick={() => setCouplerFmm(Number(gResult.recommended_coupler_f_mm.toFixed(1)))}
                        >
                          一键切换为最优推荐焦距 f = {gResult.recommended_coupler_f_mm.toFixed(1)} mm
                        </button>
                      </div>
                    ))
                  )}
                </div>
              </div>
            </>
          )}
        </div>
      )}

      {/* SUB-TAB 2: TIME-DOMAIN HOM INTERFERENCE & 3-4 PHOTON BOSON SAMPLING */}
      {subTab === 'hom_boson' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          <div style={{ display: 'grid', gridTemplateColumns: '1.35fr 1fr', gap: 14 }}>
            <div className="panel-surface" style={{ padding: 14 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
                <strong>时间域两光子 HOM 干涉凹陷 (Type-II PPKTP JSA)</strong>
                <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: 12, cursor: 'pointer' }}>
                  <input type="checkbox" checked={tempComp} onChange={(e) => setTempComp(e.target.checked)} />
                  开启 Sagnac / L/2 晶体走离补偿
                </label>
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 10, marginBottom: 10 }}>
                <div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11.5 }}>
                    <span style={{ color: 'var(--text-secondary)' }}>PPKTP 长度 L</span>
                    <span className="mono">{crystalL} mm</span>
                  </div>
                  <input type="range" className="range-input" min={5} max={25} step={1} value={crystalL} onChange={(e) => setCrystalL(Number(e.target.value))} />
                </div>
                <div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11.5 }}>
                    <span style={{ color: 'var(--text-secondary)' }}>带通滤光片 FWHM</span>
                    <span className="mono">{filterNm.toFixed(1)} nm</span>
                  </div>
                  <input type="range" className="range-input" min={0.8} max={8.0} step={0.2} value={filterNm} onChange={(e) => setFilterNm(Number(e.target.value))} />
                </div>
                <div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11.5 }}>
                    <span style={{ color: 'var(--text-secondary)' }}>偏振失配角 Δθ</span>
                    <span className="mono">{polDiffDeg}°</span>
                  </div>
                  <input type="range" className="range-input" min={0} max={90} step={5} value={polDiffDeg} onChange={(e) => setPolDiffDeg(Number(e.target.value))} />
                </div>
              </div>
              {homResult && <HomDipChart data={homResult} />}
            </div>

            <div className="panel-surface" style={{ padding: 14 }}>
              <strong style={{ display: 'block', marginBottom: 8 }}>联合谱强度 |f(λ_s, λ_i)|² 与 Schmidt 纯度</strong>
              {homResult && (
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10, alignItems: 'center' }}>
                  <JsaHeatmapSvg heatmap={homResult.jsa_heatmap} wlAxis={homResult.wl_axis_nm} />
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 8, fontSize: 12 }}>
                    <div>
                      <div style={{ color: 'var(--text-muted)', fontSize: 11 }}>HOM 可见度 V_HOM</div>
                      <div className="mono" style={{ fontSize: 20, fontWeight: 700, color: homResult.metrics.hom_visibility > 0.9 ? '#34d399' : '#fbbf24' }}>
                        {(homResult.metrics.hom_visibility * 100).toFixed(2)}%
                      </div>
                    </div>
                    <div>
                      <div style={{ color: 'var(--text-muted)', fontSize: 11 }}>零延迟符合概率 P(0)</div>
                      <div className="mono" style={{ fontSize: 15 }}>{(homResult.metrics.p_coinc_zero_delay * 100).toFixed(2)}%</div>
                    </div>
                    <div>
                      <div style={{ color: 'var(--text-muted)', fontSize: 11 }}>凹陷半高宽 FWHM</div>
                      <div className="mono" style={{ fontSize: 13 }}>
                        {homResult.metrics.dip_fwhm_fs} fs ({homResult.metrics.dip_fwhm_um} μm)
                      </div>
                    </div>
                    <div>
                      <div style={{ color: 'var(--text-muted)', fontSize: 11 }}>光谱纯度 P / Schmidt K</div>
                      <div className="mono" style={{ fontSize: 13 }}>
                        {homResult.metrics.spectral_purity.toFixed(4)} / K={homResult.metrics.schmidt_number_K.toFixed(3)}
                      </div>
                    </div>
                  </div>
                </div>
              )}
            </div>
          </div>

          <div className="panel-surface" style={{ padding: 14 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10, marginBottom: 10 }}>
              <div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                  <strong>3–6 光子线性光学玻色采样 (Quandela Perceval SLOS C++ 加速内核)</strong>
                  {bsResult?.backend && <span className="pill mono">{bsResult.backend}</span>}
                </div>
                <div style={{ fontSize: 11.5, color: 'var(--text-secondary)', marginTop: 2 }}>
                  青/紫柱：量子玻色永久式分布（紫色为多光子聚束态）；黄菱形：经典可分辨粒子分布
                </div>
              </div>
              <div style={{ display: 'flex', gap: 12, alignItems: 'center', flexWrap: 'wrap' }}>
                <select className="select" value={bsNetwork} onChange={(e) => setBsNetwork(e.target.value)}>
                  <option value="haar_5_3ph">3 光子 Haar U(5) · Broome 2013</option>
                  <option value="fourier_4">4 光子 Fourier F₄ (25 禁戒态)</option>
                  <option value="haar_7_5ph">5 光子 Haar U(7) (Perceval SLOS)</option>
                  <option value="haar_8_6ph">6 光子 Haar U(8) · 1,716 态 (C++)</option>
                  <option value="fourier_3">3 光子 Fourier F₃ (6 禁戒态)</option>
                  <option value="haar_4_3ph">3 光子 Haar U(4)</option>
                  <option value="haar_6_3ph">3 光子 Haar U(6)</option>
                </select>
                <div style={{ width: 145 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11.5 }}>
                    <span style={{ color: 'var(--text-secondary)' }}>不可分辨度 M</span>
                    <span className="mono">{bsIndist.toFixed(2)}</span>
                  </div>
                  <input type="range" className="range-input" min={0} max={1} step={0.05} value={bsIndist} onChange={(e) => setBsIndist(Number(e.target.value))} />
                </div>
                <div style={{ width: 135 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11.5 }}>
                    <span style={{ color: 'var(--text-secondary)' }}>多光子噪声 g⁽²⁾(0)</span>
                    <span className="mono">{bsG2.toFixed(3)}</span>
                  </div>
                  <input type="range" className="range-input" min={0} max={0.1} step={0.005} value={bsG2} onChange={(e) => setBsG2(Number(e.target.value))} />
                </div>
                <label style={{ display: 'inline-flex', alignItems: 'center', gap: 5, fontSize: 11.5, cursor: 'pointer' }}>
                  <input type="checkbox" checked={bsCollisionFree} onChange={(e) => setBsCollisionFree(e.target.checked)} />
                  仅无碰撞态
                </label>
              </div>
            </div>
            {bsError && <p role="alert" className="warning-strip">玻色采样失败 · {bsError}</p>}
            {bsResult && (
              <>
                <BosonSamplingChart data={bsResult} />
                <div className="kpi-strip" style={{ gridTemplateColumns: 'repeat(4, minmax(0, 1fr))', marginTop: 10, marginBottom: 0 }}>
                  <div className="kpi-cell">
                    <div className="kpi-label">量子 vs 经典分布总变差 (TVD)</div>
                    <div className="kpi-value mono" style={{ fontSize: 17, color: '#38bdf8' }}>
                      {(bsResult.tvd_quantum_vs_distinguishable * 100).toFixed(2)}%
                    </div>
                  </div>
                  <div className="kpi-cell">
                    <div className="kpi-label">多光子聚束总概率 (量子 / 经典)</div>
                    <div className="kpi-value mono" style={{ fontSize: 17, color: '#c084fc' }}>
                      {(bsResult.bunched_prob_quantum * 100).toFixed(1)}% / {(bsResult.bunched_prob_distinguishable * 100).toFixed(1)}%
                    </div>
                  </div>
                  <div className="kpi-cell">
                    <div className="kpi-label">相消干涉严格禁戒输出态</div>
                    <div className="kpi-value mono" style={{ fontSize: 17, color: '#34d399' }}>
                      {bsResult.strictly_suppressed_outcomes} / {bsResult.total_outcomes}
                    </div>
                  </div>
                  <div className="kpi-cell">
                    <div className="kpi-label">概率归一化守恒检验 ΣP</div>
                    <div className="kpi-value mono" style={{ fontSize: 17 }}>
                      {bsResult.sum_p_quantum.toFixed(6)}
                    </div>
                  </div>
                </div>
              </>
            )}
          </div>
        </div>
      )}

      {/* SUB-TAB 3: HIGH-DIMENSIONAL SPATIAL MODES (OAM) */}
      {subTab === 'oam' && (
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 14 }}>
          <div className="panel-surface" style={{ padding: 14 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8, gap: 8 }}>
              <strong>液晶 q-plate 驱动 OAM 量子行走 (Cardano 2015)</strong>
              {oamWalk?.lg_beam_map?.backend && <span className="pill mono">{oamWalk.lg_beam_map.backend}</span>}
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10, marginBottom: 10 }}>
              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11.5 }}>
                  <span style={{ color: 'var(--text-secondary)' }}>行走步数 N</span>
                  <span className="mono">{oamSteps} 步</span>
                </div>
                <input type="range" className="range-input" min={1} max={8} step={1} value={oamSteps} onChange={(e) => setOamSteps(Number(e.target.value))} />
              </div>
              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11.5 }}>
                  <span style={{ color: 'var(--text-secondary)' }}>q-plate 延迟 δ</span>
                  <span className="mono">{oamDeltaDeg}°</span>
                </div>
                <input type="range" className="range-input" min={0} max={180} step={10} value={oamDeltaDeg} onChange={(e) => setOamDeltaDeg(Number(e.target.value))} />
              </div>
              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11.5 }}>
                  <span style={{ color: 'var(--text-secondary)' }}>QWP 硬币转角</span>
                  <span className="mono">{oamQwpDeg}°</span>
                </div>
                <input type="range" className="range-input" min={0} max={90} step={5} value={oamQwpDeg} onChange={(e) => setOamQwpDeg(Number(e.target.value))} />
              </div>
              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11.5 }}>
                  <span style={{ color: 'var(--text-secondary)' }}>2D 衍射传播距离 z (LightPipes)</span>
                  <span className="mono">{oamPropZ} mm</span>
                </div>
                <input type="range" className="range-input" min={0} max={600} step={25} value={oamPropZ} onChange={(e) => setOamPropZ(Number(e.target.value))} />
              </div>
              <div style={{ gridColumn: '1 / -1' }}>
                <div style={{ fontSize: 11.5, color: 'var(--text-secondary)', marginBottom: 3 }}>初始自旋偏振</div>
                <select className="select" style={{ width: '100%' }} value={oamInitPol} onChange={(e) => setOamInitPol(e.target.value)}>
                  {['H', 'V', 'D', 'A', 'R', 'L'].map((p) => (
                    <option key={p} value={p}>
                      |{p}⟩
                    </option>
                  ))}
                </select>
              </div>
            </div>

            {oamWalk && (
              <>
                <OamDistChart data={oamWalk} />
                <div style={{ display: 'flex', justifyContent: 'space-between', margin: '10px 0', fontSize: 12 }}>
                  <span>
                    量子扩散 σ_ℓ = <strong className="mono" style={{ color: '#38bdf8' }}>{oamWalk.metrics.std_l_quantum.toFixed(3)}</strong>
                  </span>
                  <span>
                    经典随机行走 √N = <strong className="mono">{oamWalk.metrics.std_l_classical.toFixed(3)}</strong>
                  </span>
                  <span>
                    弹道比 = <strong className="mono" style={{ color: '#34d399' }}>{oamWalk.metrics.ballistic_ratio.toFixed(3)}×</strong>
                  </span>
                </div>
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
                  <LgFieldSvg map={oamWalk.lg_beam_map} mode="intensity" label="Laguerre-Gaussian 横截面光强 |E(x,y)|²" />
                  <LgFieldSvg map={oamWalk.lg_beam_map} mode="phase" label="螺旋波前相位 arg E(x,y) ∈ [-π, π]" />
                </div>
              </>
            )}
          </div>

          <div className="panel-surface" style={{ padding: 14 }}>
            <strong style={{ display: 'block', marginBottom: 8 }}>高维 OAM 纠缠与 CGLMP 贝尔违背 (Mair 2001 / Dada 2011)</strong>
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10, marginBottom: 10 }}>
              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11.5 }}>
                  <span style={{ color: 'var(--text-secondary)' }}>高维 qudit 维数 d</span>
                  <span className="mono">d = {cglmpDim}</span>
                </div>
                <input type="range" className="range-input" min={2} max={6} step={1} value={cglmpDim} onChange={(e) => setCglmpDim(Number(e.target.value))} />
              </div>
              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11.5 }}>
                  <span style={{ color: 'var(--text-secondary)' }}>螺旋谱宽 σ_ℓ</span>
                  <span className="mono">{spiralBw.toFixed(1)}</span>
                </div>
                <input type="range" className="range-input" min={0.8} max={10.0} step={0.2} value={spiralBw} onChange={(e) => setSpiralBw(Number(e.target.value))} />
              </div>
              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11.5 }}>
                  <span style={{ color: 'var(--text-secondary)' }}>双光子态可见度 V</span>
                  <span className="mono">{(oamVis * 100).toFixed(1)}%</span>
                </div>
                <input type="range" className="range-input" min={0.5} max={1.0} step={0.005} value={oamVis} onChange={(e) => setOamVis(Number(e.target.value))} />
              </div>
              <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: 12, cursor: 'pointer', alignSelf: 'center' }}>
                <input type="checkbox" checked={procrustean} onChange={(e) => setProcrustean(e.target.checked)} />
                Procrustean 滤波优化 (d=3 达 2.9149)
              </label>
            </div>

            {oamCglmp && (
              <>
                <div
                  style={{
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'center',
                    padding: '10px 12px',
                    background: '#0b1019',
                    borderRadius: 6,
                    border: '1px solid var(--border-subtle)',
                    marginBottom: 12,
                  }}
                >
                  <div>
                    <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>CGLMP 贝尔观测量 I_{oamCglmp.dim}（经典上界 2.000）</div>
                    <div className="mono" style={{ fontSize: 24, fontWeight: 700, color: oamCglmp.metrics.bell_violated ? '#34d399' : '#fb7185' }}>
                      {oamCglmp.metrics.cglmp_I_d.toFixed(5)}
                    </div>
                  </div>
                  <div style={{ textAlign: 'right', fontSize: 11.5 }}>
                    <span className={`pill ${oamCglmp.metrics.bell_violated ? 'pill-pass' : 'pill-fail'}`}>
                      {oamCglmp.metrics.bell_violated ? '违背局域隐变量界' : '未违背贝尔界'}
                    </span>
                    <div className="mono" style={{ color: 'var(--text-secondary)', marginTop: 6 }}>
                      Schmidt K = {oamCglmp.metrics.schmidt_number_K.toFixed(3)} · 反关联纯度 {(oamCglmp.metrics.oam_conservation_purity * 100).toFixed(1)}%
                    </div>
                  </div>
                </div>

                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10, alignItems: 'center' }}>
                  <div style={{ textAlign: 'center' }}>
                    <OamCorrMatrixSvg data={oamCglmp} />
                    <div style={{ fontSize: 11, color: 'var(--text-secondary)', marginTop: 4 }}>OAM 守恒反关联矩阵 P(ℓ_s, ℓ_i) (%)</div>
                  </div>
                  <LgFieldSvg
                    map={oamCglmp.lg_petal_preview}
                    mode="intensity"
                    label={`OAM 叠加态 |${oamCglmp.oam_modes[0]}⟩+|${oamCglmp.oam_modes[oamCglmp.oam_modes.length - 1]}⟩ 花瓣干涉图`}
                  />
                </div>
              </>
            )}
          </div>
        </div>
      )}

      {/* SUB-TAB 4: 13-DEVICE PHOTONIC QUANTUM SWITCH (ICO) & CONTEXTUALITY MONOGAMY */}
      {subTab === 'ico_switch' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          <div className="panel-surface" style={{ padding: 14 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10, flexWrap: 'wrap', gap: 8 }}>
              <strong>薛鹏组 13 器件自由空间光子量子开关 (ICO 电池 / 因果 Bell / KCBS-CHSH 单配)</strong>
              <span className="pill mono">严格基于 13 器件：PPKTP · BD · HWP · QWP · BS · PBS · Mirror · APD</span>
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 14 }}>
              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11.5, marginBottom: 4 }}>
                  <span style={{ color: 'var(--text-secondary)' }}>充电退极化通道强度 p</span>
                  <span className="mono">{icoP.toFixed(2)}</span>
                </div>
                <input type="range" className="range-input" min={0.1} max={1.0} step={0.05} value={icoP} onChange={(e) => setIcoP(Number(e.target.value))} />
              </div>
              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11.5, marginBottom: 4 }}>
                  <span style={{ color: 'var(--text-secondary)' }}>开关干涉 / 纠缠源可见度 V</span>
                  <span className="mono">{(icoVis * 100).toFixed(1)}%</span>
                </div>
                <input type="range" className="range-input" min={0.5} max={1.0} step={0.005} value={icoVis} onChange={(e) => setIcoVis(Number(e.target.value))} />
              </div>
              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11.5, marginBottom: 4 }}>
                  <span style={{ color: 'var(--text-secondary)' }}>混合比特-三能级纠缠角 θ (KCBS 与 CHSH)</span>
                  <span className="mono">{ctxTheta}°</span>
                </div>
                <input type="range" className="range-input" min={0} max={90} step={5} value={ctxTheta} onChange={(e) => setCtxTheta(Number(e.target.value))} />
              </div>
            </div>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 14 }}>
            <div className="panel-surface" style={{ padding: 14 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                <strong>不确定因果序量子电池充电 (Zhu &amp; Xue, PRL 2023)</strong>
                {icoBattery && (
                  <span className="pill pill-pass mono">
                    增益 +{icoBattery.metrics.ico_energy_boost_pct.toFixed(1)}%
                  </span>
                )}
              </div>
              {icoBattery && (
                <>
                  <div className="kpi-strip" style={{ gridTemplateColumns: 'repeat(3, minmax(0, 1fr))', marginBottom: 10 }}>
                    <div className="kpi-cell">
                      <div className="kpi-label">ICO 储能 E(|-⟩)</div>
                      <div className="kpi-value mono" style={{ fontSize: 18, color: '#34d399' }}>
                        {icoBattery.metrics.E_ICO_minus_engine.toFixed(4)}
                      </div>
                    </div>
                    <div className="kpi-cell">
                      <div className="kpi-label">确定因果序 E_DCO</div>
                      <div className="kpi-value mono" style={{ fontSize: 18, color: '#94a3b8' }}>
                        {icoBattery.metrics.E_DCO_engine.toFixed(4)}
                      </div>
                    </div>
                    <div className="kpi-cell">
                      <div className="kpi-label">可提取功 Ergotropy</div>
                      <div className="kpi-value mono" style={{ fontSize: 18, color: '#38bdf8' }}>
                        {icoBattery.metrics.ergotropy_ICO_minus.toFixed(4)}
                      </div>
                    </div>
                  </div>
                  <svg width="100%" viewBox="0 0 460 190" style={{ display: 'block', background: '#0a0d13', borderRadius: 6, border: '1px solid #20293a' }}>
                    <text x={46} y={15} fill="#34d399" fontSize={9} fontFamily="var(--font-mono)">── ICO 储能 E(|-⟩)</text>
                    <text x={175} y={15} fill="#94a3b8" fontSize={9} fontFamily="var(--font-mono)">┄┄ 确定因果序 E_DCO (≤0.50)</text>
                    {[0, 0.25, 0.5, 0.75].map((v) => {
                      const y = 160 - (v / 0.8) * 132;
                      return (
                        <g key={v}>
                          <line x1={42} y1={y} x2={444} y2={y} stroke="#182132" strokeWidth={1} />
                          <text x={36} y={y + 3} textAnchor="end" fill="#64748b" fontSize={9} fontFamily="var(--font-mono)">
                            {v.toFixed(2)}
                          </text>
                        </g>
                      );
                    })}
                    <path
                      d={icoBattery.sweep
                        .map((pt, i) => `${i === 0 ? 'M' : 'L'}${(42 + ((pt.p - 0.15) / 0.85) * 402).toFixed(1)},${(160 - (pt.e_dco / 0.8) * 132).toFixed(1)}`)
                        .join(' ')}
                      fill="none"
                      stroke="#94a3b8"
                      strokeWidth={1.6}
                      strokeDasharray="4 3"
                    />
                    <path
                      d={icoBattery.sweep
                        .map((pt, i) => `${i === 0 ? 'M' : 'L'}${(42 + ((pt.p - 0.15) / 0.85) * 402).toFixed(1)},${(160 - (pt.e_ico_minus / 0.8) * 132).toFixed(1)}`)
                        .join(' ')}
                      fill="none"
                      stroke="#34d399"
                      strokeWidth={2.2}
                    />
                    {icoBattery.sweep.map((pt) => (
                      <text key={pt.p} x={42 + ((pt.p - 0.15) / 0.85) * 402} y={178} textAnchor="middle" fill="#94a3b8" fontSize={8.5} fontFamily="var(--font-mono)">
                        {pt.p.toFixed(2)}
                      </text>
                    ))}
                  </svg>
                </>
              )}
            </div>

            <div className="panel-surface" style={{ padding: 14 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                <strong>VBC 因果不等式 (Sci. Adv. 2026) &amp; KCBS-CHSH 单配 (PRL 2016)</strong>
                {causalBell && (
                  <span className={`pill mono ${causalBell.metrics.causal_inequality_violated ? 'pill-pass' : 'pill-fail'}`}>
                    I_VBC = {causalBell.metrics.I_VBC_ICO.toFixed(4)}（确定序上界 1.75，{causalBell.metrics.causal_inequality_violated ? '违背' : '界内'}）
                  </span>
                )}
              </div>
              {causalBell && <p className="mono">
                A1 → A2 {causalBell.metrics.vbc_term1_a1_to_a2.toFixed(4)} ·
                A2 → A1 {causalBell.metrics.vbc_term2_a2_to_a1.toFixed(4)} ·
                CHSH 胜率 {causalBell.metrics.vbc_term3_chsh_win.toFixed(4)} ·
                退相干对照 {causalBell.metrics.I_VBC_DCO_dephased.toFixed(4)} · 目标制备误差 {(100 * causalBell.target_error).toFixed(1)}%
              </p>}
              {ctxTradeoff && causalBell && (
                <>
                  <div className="kpi-strip" style={{ gridTemplateColumns: 'repeat(3, minmax(0, 1fr))', marginBottom: 10 }}>
                    <div className="kpi-cell">
                      <div className="kpi-label">KCBS 上下文性 (界 3.0)</div>
                      <div className="kpi-value mono" style={{ fontSize: 18, color: ctxTradeoff.metrics.chi_KCBS > 3 ? '#38bdf8' : '#cbd5e1' }}>
                        {ctxTradeoff.metrics.chi_KCBS.toFixed(3)}
                      </div>
                    </div>
                    <div className="kpi-cell">
                      <div className="kpi-label">CHSH 非局域性 (界 2.0)</div>
                      <div className="kpi-value mono" style={{ fontSize: 18, color: ctxTradeoff.metrics.S_CHSH > 2 ? '#c084fc' : '#cbd5e1' }}>
                        {ctxTradeoff.metrics.S_CHSH.toFixed(3)}
                      </div>
                    </div>
                    <div className="kpi-cell">
                      <div className="kpi-label">单配和 χ+S (≤ 5.0)</div>
                      <div className="kpi-value mono" style={{ fontSize: 18, color: '#34d399' }}>
                        {ctxTradeoff.metrics.monogamy_sum.toFixed(3)}
                      </div>
                    </div>
                  </div>
                  <svg width="100%" viewBox="0 0 460 190" style={{ display: 'block', background: '#0a0d13', borderRadius: 6, border: '1px solid #20293a' }}>
                    <text x={46} y={15} fill="#38bdf8" fontSize={9} fontFamily="var(--font-mono)">── χ_KCBS(θ)</text>
                    <text x={145} y={15} fill="#c084fc" fontSize={9} fontFamily="var(--font-mono)">── S_CHSH(θ)</text>
                    <text x={245} y={15} fill="#fbbf24" fontSize={9} fontFamily="var(--font-mono)">┄┄ 单配和 χ+S ≤ 5.0</text>
                    {[0, 2, 3, 5].map((v) => {
                      const y = 160 - (v / 5.4) * 132;
                      return (
                        <g key={v}>
                          <line x1={42} y1={y} x2={444} y2={y} stroke="#182132" strokeWidth={1} />
                          <text x={36} y={y + 3} textAnchor="end" fill="#64748b" fontSize={9} fontFamily="var(--font-mono)">
                            {v.toFixed(1)}
                          </text>
                        </g>
                      );
                    })}
                    <path
                      d={ctxTradeoff.sweep
                        .map((pt, i) => `${i === 0 ? 'M' : 'L'}${(42 + (pt.theta_deg / 90) * 402).toFixed(1)},${(160 - (pt.monogamy_sum / 5.4) * 132).toFixed(1)}`)
                        .join(' ')}
                      fill="none"
                      stroke="#fbbf24"
                      strokeWidth={1.5}
                      strokeDasharray="4 3"
                    />
                    <path
                      d={ctxTradeoff.sweep
                        .map((pt, i) => `${i === 0 ? 'M' : 'L'}${(42 + (pt.theta_deg / 90) * 402).toFixed(1)},${(160 - (pt.chi_kcbs / 5.4) * 132).toFixed(1)}`)
                        .join(' ')}
                      fill="none"
                      stroke="#38bdf8"
                      strokeWidth={2.2}
                    />
                    <path
                      d={ctxTradeoff.sweep
                        .map((pt, i) => `${i === 0 ? 'M' : 'L'}${(42 + (pt.theta_deg / 90) * 402).toFixed(1)},${(160 - (Math.max(0, pt.s_chsh) / 5.4) * 132).toFixed(1)}`)
                        .join(' ')}
                      fill="none"
                      stroke="#c084fc"
                      strokeWidth={2.2}
                    />
                    {ctxTradeoff.sweep.map((pt) => (
                      <text key={pt.theta_deg} x={42 + (pt.theta_deg / 90) * 402} y={178} textAnchor="middle" fill="#94a3b8" fontSize={8.5} fontFamily="var(--font-mono)">
                        {pt.theta_deg}°
                      </text>
                    ))}
                  </svg>
                </>
              )}
            </div>
          </div>
        </div>
      )}

      {/* SUB-TAB 5: SUB-0.3% PER-COMPONENT LAB SYSTEM-ID CALIBRATION */}
      {subTab === 'system_id' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          <PublishedSourceCard />
          <MultiDofPublishedCalibrationCard />
          <div className="panel-surface" style={{ padding: 14 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
              <div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                  <strong>合作实验室逐器件 System-ID 逆向标定引擎 (lmfit 泊松加权 TRF)</strong>
                  {calResult && <span>{calResult.true_faults_summary ? '合成噪声演示样例' : '导入 CSV'} · {calResult.converged ? '拟合已收敛' : '拟合未收敛'}</span>}
                  {calResult?.backend && <span className="pill mono">{calResult.backend}</span>}
                </div>
                <div style={{ fontSize: 12, color: 'var(--text-secondary)', marginTop: 2 }}>
                  基于 lmfit.Parameters / Minimizer 联合反演每块 HWP/QWP 零点偏移与延迟误差、每块 BD 热光相位偏移与镀膜透过率、每台 APD 相对量子效率（支持参数锁定、代数约束与 AIC/BIC 统计检验）。
                </div>
              </div>
              <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
                <label style={{ display: 'inline-flex', alignItems: 'center', gap: 5, fontSize: 12, color: 'var(--text-secondary)' }}>
                  盲测 Seed
                  <input
                    type="number"
                    className="input input-num"
                    style={{ width: 72 }}
                    value={calSeed}
                    onChange={(e) => setCalSeed(Number(e.target.value) || 2026)}
                  />
                </label>
                <button className="btn btn-primary" disabled={calLoading} onClick={() => void handleRunBlindDemo()}>
                  {calLoading ? '正在反演 27 项硬件参数…' : '运行合成噪声演示样例'}
                </button>
              </div>
            </div>
            {calErr && <div role="alert" style={{ color: 'var(--status-fail)', fontSize: 12, marginTop: 8 }}>{calErr}</div>}
          </div>

          {calResult && (
            <>
              <div className="kpi-strip" style={{ gridTemplateColumns: 'repeat(4, minmax(0, 1fr))', marginBottom: 0 }}>
                <div className="kpi-cell">
                  <div className="kpi-label">未标定{calResult.holdout ? '留出' : '训练'} TVD</div>
                  <div className="kpi-value mono" style={{ fontSize: 19, color: '#fb7185' }}>
                    {(calResult.holdout?.uncalibrated_tvd_pct ?? calResult.train.uncalibrated_tvd_pct).toFixed(3)}%
                  </div>
                </div>
                <div className="kpi-cell">
                  <div className="kpi-label">标定后{calResult.holdout ? '留出' : '训练'} TVD</div>
                  <div className="kpi-value mono" style={{ fontSize: 19, color: '#34d399' }}>
                    {(calResult.holdout?.calibrated_tvd_pct ?? calResult.train.calibrated_tvd_pct).toFixed(3)}%
                  </div>
                </div>
                <div className="kpi-cell">
                  <div className="kpi-label">泊松散粒噪声理论底</div>
                  <div className="kpi-value mono" style={{ fontSize: 19, color: '#fbbf24' }}>
                    {(calResult.holdout?.poisson_floor_tvd_pct ?? calResult.train.poisson_floor_tvd_pct).toFixed(3)}%
                  </div>
                </div>
                <div className="kpi-cell">
                  <div className="kpi-label">训练集降噪倍数 / 耗时</div>
                  <div className="kpi-value mono" style={{ fontSize: 19, color: '#38bdf8' }}>
                    {calResult.error_reduction_factor}× · {calResult.elapsed_s}s
                  </div>
                </div>
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: '1.15fr 1fr', gap: 14 }}>
                <div className="panel-surface" style={{ padding: 14 }}>
                  <strong style={{ display: 'block', marginBottom: 8 }}>标定前后误差对比（训练集 + 未见波片组态留出集）</strong>
                  <SystemIdTvdChart data={calResult} />
                  {calResult.holdout && (
                    <div style={{ marginTop: 10 }}>
                      <div style={{ fontSize: 11.5, fontWeight: 600, marginBottom: 6 }}>未见留出集逐组态验证</div>
                      <table className="data-table" style={{ fontSize: 11.5 }}>
                        <thead>
                          <tr>
                            <th>留出组态</th>
                            <th className="num-col" style={{ textAlign: 'right' }}>总计数</th>
                            <th className="num-col" style={{ textAlign: 'right' }}>标定后 TVD</th>
                          </tr>
                        </thead>
                        <tbody>
                          {calResult.holdout.per_setting.map((st) => (
                            <tr key={st.setting_id}>
                              <td className="mono">{st.setting_id}</td>
                              <td className="num-col">{st.total_counts.toLocaleString()}</td>
                              <td className="num-col" style={{ color: st.tvd < 0.004 ? '#34d399' : '#fbbf24' }}>
                                {(st.tvd * 100).toFixed(3)}%
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>

                <div className="panel-surface" style={{ padding: 14 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                    <strong>反演拟合的逐器件硬件参数 ({calResult.num_fitted_params})</strong>
                    <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
                      {calResult.aic !== undefined && calResult.aic !== null && (
                        <span className="pill mono">AIC {calResult.aic.toFixed(1)} · BIC {calResult.bic?.toFixed(1)}</span>
                      )}
                      {calResult.lmfit_report && (
                        <button className="btn btn-sm" onClick={() => setShowLmfitReport((v) => !v)}>
                          {showLmfitReport ? '收起 lmfit 报告' : 'lmfit 报告'}
                        </button>
                      )}
                      <span className="pill pill-pass mono">{calResult.converged ? 'TRF 已收敛' : '迭代终止'}</span>
                    </div>
                  </div>
                  {showLmfitReport && calResult.lmfit_report && (
                    <pre className="code-block" style={{ marginBottom: 10, maxHeight: 160 }}>
                      {calResult.lmfit_report}
                    </pre>
                  )}
                  <div style={{ maxHeight: 300, overflowY: 'auto' }}>
                    <table className="data-table" style={{ fontSize: 11.5 }}>
                      <thead>
                        <tr>
                          <th>器件</th>
                          <th>参数</th>
                          <th className="num-col" style={{ textAlign: 'right' }}>拟合值 ± 1σ</th>
                          {calResult.true_faults_summary && <th className="num-col" style={{ textAlign: 'right' }}>盲测真值</th>}
                        </tr>
                      </thead>
                      <tbody>
                        {calResult.fitted_params.map((fp) => {
                          const k = `${fp.component_id}.${fp.parameter}`;
                          const truth = calResult.true_faults_summary?.[k];
                          return (
                            <tr key={k}>
                              <td className="mono">{fp.component_id}</td>
                              <td className="mono" style={{ color: 'var(--text-secondary)' }}>
                                {fp.parameter}
                              </td>
                              <td className="num-col">
                                {fp.fitted_value.toFixed(3)}{fp.unit} {fp.stderr === null ? '（不可辨识）' : `± ${fp.stderr.toPrecision(3)}`}
                              </td>
                              {calResult.true_faults_summary && (
                                <td className="num-col" style={{ color: truth !== undefined ? '#fbbf24' : 'var(--text-muted)' }}>
                                  {truth !== undefined ? `${truth}${fp.unit}` : '名义值'}
                                </td>
                              )}
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
            </>
          )}

          <div className="panel-surface" style={{ padding: 14 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
              <div>
                <strong>合作实验室自定义 CSV 计数导入与标定</strong>
                <span style={{ fontSize: 11.5, color: 'var(--text-muted)', marginLeft: 10 }}>
                  列格式：setting_id, comp_id.param_name..., apd_0, apd_1, apd_2, apd_3, integration_time_s, split
                </span>
              </div>
              <button className="btn btn-primary btn-sm" disabled={calLoading} onClick={() => void handleRunCsvCalibration()}>
                运行 CSV 逆向标定
              </button>
            </div>
            <label>上传合作台 CSV <input type="file" accept=".csv,text/csv" disabled={calLoading}
              onChange={async e => {
                const file = e.target.files?.[0];
                if (!file) return;
                try { setCsvText(await file.text()); setCalErr(''); }
                catch (err) { setCalErr(String(err)); }
              }} /></label>
            <textarea aria-label="实验台计数 CSV"
              className="code-block"
              style={{ width: '100%', height: 150, resize: 'vertical' }}
              placeholder="点击上方“运行合成噪声演示样例”将自动填入带 train/holdout 标签的合成泊松计数示例 CSV，您也可直接粘贴合作光学台的实测计数表…"
              value={csvText}
              onChange={(e) => setCsvText(e.target.value)}
            />
          </div>
        </div>
      )}
      </div>
    </div>
  );
};
