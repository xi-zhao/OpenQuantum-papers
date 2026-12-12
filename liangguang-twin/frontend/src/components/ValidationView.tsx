import React, { useEffect, useMemo, useState } from 'react';
import { api } from '../api';
import type { ValidationPaperCheck, ValidationReport } from '../types';

const GROUP_ORDER = ['薛鹏组', '中科大', '多光子与高维OAM', '国际里程碑'] as const;

const GROUP_ACCENT: Record<string, { fg: string; bg: string; border: string }> = {
  薛鹏组: { fg: '#38bdf8', bg: 'rgba(56,189,248,0.12)', border: 'rgba(56,189,248,0.35)' },
  中科大: { fg: '#34d399', bg: 'rgba(52,211,153,0.12)', border: 'rgba(52,211,153,0.35)' },
  多光子与高维OAM: { fg: '#c084fc', bg: 'rgba(192,132,252,0.12)', border: 'rgba(192,132,252,0.35)' },
  国际里程碑: { fg: '#fbbf24', bg: 'rgba(251,191,36,0.12)', border: 'rgba(251,191,36,0.35)' },
};

function BroomeChart({ paper }: { paper: ValidationPaperCheck }) {
  const data = paper.series || [];
  const W = 460;
  const H = 166;
  const padL = 36;
  const padR = 14;
  const padT = 14;
  const padB = 26;
  const pw = W - padL - padR;
  const ph = H - padT - padB;
  const maxVal = Math.max(
    0.45,
    ...data.map((d) => Math.max(d.engine_quantum || 0, d.qutip_quantum || 0, d.engine_decohered || 0, d.ideal_binomial || 0))
  );
  const yMax = Math.ceil(maxVal * 10) / 10;
  const n = Math.max(1, data.length);
  const slotW = pw / n;
  const toY = (v: number) => padT + ph - (Math.min(yMax, v) / yMax) * ph;

  const binPath = data
    .map((d, i) => `${i === 0 ? 'M' : 'L'}${(padL + (i + 0.5) * slotW).toFixed(1)},${toY(d.ideal_binomial).toFixed(1)}`)
    .join(' ');
  const decPath = data
    .map((d, i) => `${i === 0 ? 'M' : 'L'}${(padL + (i + 0.5) * slotW).toFixed(1)},${toY(d.engine_decohered).toFixed(1)}`)
    .join(' ');

  return (
    <svg width="100%" viewBox={`0 0 ${W} ${H}`} style={{ display: 'block', background: '#0a0d13', borderRadius: 6, border: '1px solid #20293a' }}>
      {[0, yMax * 0.5, yMax].map((v) => (
        <g key={v}>
          <line x1={padL} y1={toY(v)} x2={W - padR} y2={toY(v)} stroke="#182132" strokeWidth={1} />
          <text x={padL - 5} y={toY(v) + 3} textAnchor="end" fill="#64748b" fontSize={9} fontFamily="var(--font-mono)">
            {(v * 100).toFixed(0)}%
          </text>
        </g>
      ))}
      {data.map((d, i) => {
        const cx = padL + (i + 0.5) * slotW;
        const barW = Math.min(26, slotW * 0.48);
        const yBar = toY(d.engine_quantum);
        const yQt = toY(d.qutip_quantum);
        return (
          <g key={d.x}>
            <rect x={cx - barW / 2} y={yBar} width={barW} height={padT + ph - yBar} rx={2} fill="rgba(56,189,248,0.34)" stroke="#38bdf8" strokeWidth={1.2} />
            <circle cx={cx} cy={yQt} r={3.5} fill="#0a0d13" stroke="#fbbf24" strokeWidth={1.8} />
            <text x={cx} y={H - 8} textAnchor="middle" fill="#94a3b8" fontSize={9} fontFamily="var(--font-mono)">
              {d.x}
            </text>
          </g>
        );
      })}
      <path d={binPath} fill="none" stroke="#64748b" strokeWidth={1.4} strokeDasharray="3 3" />
      <path d={decPath} fill="none" stroke="#fb7185" strokeWidth={1.8} />
    </svg>
  );
}

function TopoCompareChart({ paper }: { paper: ValidationPaperCheck }) {
  const data = paper.series || [];
  const W = 460;
  const H = 166;
  const padL = 36;
  const padR = 14;
  const padT = 14;
  const padB = 26;
  const pw = W - padL - padR;
  const ph = H - padT - padB;
  const maxVal = Math.max(0.45, ...data.map((d) => Math.max(d.topo_engine || 0, d.topo_qutip || 0, d.trivial_engine || 0)));
  const yMax = Math.ceil(maxVal * 10) / 10;
  const n = Math.max(1, data.length);
  const slotW = pw / n;
  const toY = (v: number) => padT + ph - (Math.min(yMax, v) / yMax) * ph;

  return (
    <svg width="100%" viewBox={`0 0 ${W} ${H}`} style={{ display: 'block', background: '#0a0d13', borderRadius: 6, border: '1px solid #20293a' }}>
      {[0, yMax * 0.5, yMax].map((v) => (
        <g key={v}>
          <line x1={padL} y1={toY(v)} x2={W - padR} y2={toY(v)} stroke="#182132" strokeWidth={1} />
          <text x={padL - 5} y={toY(v) + 3} textAnchor="end" fill="#64748b" fontSize={9} fontFamily="var(--font-mono)">
            {(v * 100).toFixed(0)}%
          </text>
        </g>
      ))}
      {data.map((d, i) => {
        const cx = padL + (i + 0.5) * slotW;
        const bw = Math.min(16, slotW * 0.34);
        const yT = toY(d.topo_engine);
        const yC = toY(d.trivial_engine);
        return (
          <g key={d.x}>
            <rect x={cx - bw - 1} y={yT} width={bw} height={padT + ph - yT} rx={1.5} fill="rgba(52,211,153,0.42)" stroke="#34d399" strokeWidth={1.1} />
            <circle cx={cx - bw / 2 - 1} cy={toY(d.topo_qutip)} r={2.8} fill="#0a0d13" stroke="#fbbf24" strokeWidth={1.5} />
            <rect x={cx + 1} y={yC} width={bw} height={padT + ph - yC} rx={1.5} fill="rgba(148,163,184,0.22)" stroke="#64748b" strokeWidth={1} />
            <text x={cx} y={H - 8} textAnchor="middle" fill={d.x === 0 ? '#34d399' : '#94a3b8'} fontSize={8.8} fontWeight={d.x === 0 ? 700 : 400} fontFamily="var(--font-mono)">
              {d.x}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

function XueRevivalChart({ paper }: { paper: ValidationPaperCheck }) {
  const data = paper.trace || [];
  const W = 460;
  const H = 166;
  const padL = 36;
  const padR = 16;
  const padT = 14;
  const padB = 26;
  const pw = W - padL - padR;
  const ph = H - padT - padB;
  const toX = (step: number) => padL + ((step - 1) / Math.max(1, data.length - 1)) * pw;
  const toY = (v: number) => padT + ph - v * ph;

  const revLine = data.map((d, i) => `${i === 0 ? 'M' : 'L'}${toX(d.step).toFixed(1)},${toY(d.revival_P_x0_engine).toFixed(1)}`).join(' ');
  const staLine = data.map((d, i) => `${i === 0 ? 'M' : 'L'}${toX(d.step).toFixed(1)},${toY(d.static_P_x0_engine).toFixed(1)}`).join(' ');

  return (
    <svg width="100%" viewBox={`0 0 ${W} ${H}`} style={{ display: 'block', background: '#0a0d13', borderRadius: 6, border: '1px solid #20293a' }}>
      {[0, 0.5, 1].map((v) => (
        <g key={v}>
          <line x1={padL} y1={toY(v)} x2={W - padR} y2={toY(v)} stroke="#182132" strokeWidth={1} />
          <text x={padL - 5} y={toY(v) + 3} textAnchor="end" fill="#64748b" fontSize={9} fontFamily="var(--font-mono)">
            {(v * 100).toFixed(0)}%
          </text>
        </g>
      ))}
      <path d={staLine} fill="none" stroke="#64748b" strokeWidth={1.6} strokeDasharray="4 3" />
      <path d={revLine} fill="none" stroke="#38bdf8" strokeWidth={2} />
      {data.map((d) => (
        <g key={d.step}>
          <circle cx={toX(d.step)} cy={toY(d.revival_P_x0_qutip)} r={3.8} fill="#0a0d13" stroke="#fbbf24" strokeWidth={1.7} />
          <text x={toX(d.step)} y={H - 8} textAnchor="middle" fill="#94a3b8" fontSize={9} fontFamily="var(--font-mono)">
            t={d.step}
          </text>
        </g>
      ))}
    </svg>
  );
}

function FedrizziFringeChart({ paper }: { paper: ValidationPaperCheck }) {
  const data = paper.fringes || [];
  const W = 460;
  const H = 166;
  const padL = 36;
  const padR = 14;
  const padT = 14;
  const padB = 26;
  const pw = W - padL - padR;
  const ph = H - padT - padB;
  const yMax = 0.55;
  const toX = (ang: number) => padL + (ang / 90) * pw;
  const toY = (v: number) => padT + ph - (Math.min(yMax, v) / yMax) * ph;

  const hvPath = data.map((d, i) => `${i === 0 ? 'M' : 'L'}${toX(d.bob_hwp_deg).toFixed(1)},${toY(d.hv_engine).toFixed(1)}`).join(' ');
  const daPath = data.map((d, i) => `${i === 0 ? 'M' : 'L'}${toX(d.bob_hwp_deg).toFixed(1)},${toY(d.da_engine).toFixed(1)}`).join(' ');
  const hvTh = data.map((d, i) => `${i === 0 ? 'M' : 'L'}${toX(d.bob_hwp_deg).toFixed(1)},${toY(d.hv_theory).toFixed(1)}`).join(' ');

  return (
    <svg width="100%" viewBox={`0 0 ${W} ${H}`} style={{ display: 'block', background: '#0a0d13', borderRadius: 6, border: '1px solid #20293a' }}>
      {[0, 0.25, 0.5].map((v) => (
        <g key={v}>
          <line x1={padL} y1={toY(v)} x2={W - padR} y2={toY(v)} stroke="#182132" strokeWidth={1} />
          <text x={padL - 5} y={toY(v) + 3} textAnchor="end" fill="#64748b" fontSize={9} fontFamily="var(--font-mono)">
            {(v * 100).toFixed(0)}%
          </text>
        </g>
      ))}
      {[0, 22.5, 45, 67.5, 90].map((a) => (
        <text key={a} x={toX(a)} y={H - 8} textAnchor="middle" fill="#94a3b8" fontSize={9} fontFamily="var(--font-mono)">
          {a}°
        </text>
      ))}
      <path d={hvTh} fill="none" stroke="#fbbf24" strokeWidth={1.2} strokeDasharray="3 3" />
      <path d={hvPath} fill="none" stroke="#38bdf8" strokeWidth={2} />
      <path d={daPath} fill="none" stroke="#c084fc" strokeWidth={2} />
    </svg>
  );
}

function JamesScalingChart({ paper }: { paper: ValidationPaperCheck }) {
  const data = paper.scaling || [];
  const W = 460;
  const H = 166;
  const padL = 44;
  const padR = 16;
  const padT = 14;
  const padB = 26;
  const pw = W - padL - padR;
  const ph = H - padT - padB;

  if (!data.length) return null;
  const logNs = data.map((d) => Math.log10(Math.max(10, d.mean_photons_N)));
  const logInfs = data.map((d) => Math.log10(Math.max(1e-6, d.mean_infidelity)));
  const minX = Math.min(...logNs) - 0.15;
  const maxX = Math.max(...logNs) + 0.15;
  const minY = Math.min(...logInfs) - 0.25;
  const maxY = Math.max(...logInfs) + 0.25;

  const toX = (lx: number) => padL + ((lx - minX) / Math.max(0.1, maxX - minX)) * pw;
  const toY = (ly: number) => padT + ph - ((ly - minY) / Math.max(0.1, maxY - minY)) * ph;

  const pathD = data.map((_, i) => `${i === 0 ? 'M' : 'L'}${toX(logNs[i]).toFixed(1)},${toY(logInfs[i]).toFixed(1)}`).join(' ');

  return (
    <svg width="100%" viewBox={`0 0 ${W} ${H}`} style={{ display: 'block', background: '#0a0d13', borderRadius: 6, border: '1px solid #20293a' }}>
      {[-4, -3, -2].map((ly) =>
        ly >= minY && ly <= maxY ? (
          <g key={ly}>
            <line x1={padL} y1={toY(ly)} x2={W - padR} y2={toY(ly)} stroke="#182132" strokeWidth={1} />
            <text x={padL - 5} y={toY(ly) + 3} textAnchor="end" fill="#64748b" fontSize={9} fontFamily="var(--font-mono)">
              1e{ly}
            </text>
          </g>
        ) : null
      )}
      <path d={pathD} fill="none" stroke="#34d399" strokeWidth={2} />
      {data.map((d, i) => (
        <g key={d.integration_s}>
          <circle cx={toX(logNs[i])} cy={toY(logInfs[i])} r={4} fill="#0a0d13" stroke="#34d399" strokeWidth={1.8} />
          <text x={toX(logNs[i])} y={H - 8} textAnchor="middle" fill="#94a3b8" fontSize={8.5} fontFamily="var(--font-mono)">
            N≈{Math.round(d.mean_photons_N).toLocaleString()}
          </text>
        </g>
      ))}
    </svg>
  );
}

function BarPairChart({ paper }: { paper: ValidationPaperCheck }) {
  const data = paper.bars || [];
  const W = 460;
  const H = 166;
  const padL = 40;
  const padR = 16;
  const padT = 22;
  const padB = 28;
  const pw = W - padL - padR;
  const ph = H - padT - padB;
  const rawMax = Math.max(0.12, ...data.map((d) => Math.max(d.engine, d.qutip)));
  const rawMin = Math.min(...data.map((d) => Math.min(d.engine, d.qutip)));
  const isZoomedFidelity = rawMin > 0.72 && rawMax <= 0.85;
  const isDecimal = rawMax > 1.05;
  const isSmallProb = !isZoomedFidelity && !isDecimal && rawMax <= 0.5;
  const yMin = isZoomedFidelity ? 0.77 : 0.0;
  const yMax = isZoomedFidelity
    ? 0.808
    : isDecimal
    ? Math.ceil(rawMax * 4) / 4 + 0.12
    : isSmallProb
    ? Math.ceil(rawMax * 20) / 20 + 0.04
    : Math.max(1.08, Math.ceil(rawMax * 10) / 10 + 0.08);
  const n = Math.max(1, data.length);
  const slotW = pw / n;
  const toY = (v: number) => padT + ph - ((Math.max(yMin, Math.min(yMax, v)) - yMin) / Math.max(1e-6, yMax - yMin)) * ph;
  const ticks = isZoomedFidelity
    ? [0.78, 0.79, 0.80]
    : isDecimal
    ? [0, 0.5, 1.0, 1.5].filter((v) => v <= yMax + 0.01)
    : isSmallProb
    ? [0, yMax * 0.5, yMax]
    : [0, 0.5, 1.0].filter((v) => v <= yMax + 0.01);

  return (
    <svg width="100%" viewBox={`0 0 ${W} ${H}`} style={{ display: 'block', background: '#0a0d13', borderRadius: 6, border: '1px solid #20293a' }}>
      {ticks.map((v) => (
        <g key={v}>
          <line x1={padL} y1={toY(v)} x2={W - padR} y2={toY(v)} stroke="#182132" strokeWidth={1} />
          <text x={padL - 5} y={toY(v) + 3} textAnchor="end" fill="#64748b" fontSize={9} fontFamily="var(--font-mono)">
            {isZoomedFidelity ? v.toFixed(2) : isDecimal ? v.toFixed(1) : `${(v * 100).toFixed(0)}%`}
          </text>
        </g>
      ))}
      {data.map((d, i) => {
        const cx = padL + (i + 0.5) * slotW;
        const barW = Math.min(34, slotW * 0.42);
        const yBar = toY(d.engine);
        const yQt = toY(d.qutip);
        const yLabel = Math.min(yBar, yQt) - 8;
        return (
          <g key={d.outcome}>
            <rect x={cx - barW / 2} y={yBar} width={barW} height={Math.max(1, padT + ph - yBar)} rx={2} fill="rgba(56,189,248,0.34)" stroke="#38bdf8" strokeWidth={1.2} />
            <circle cx={cx} cy={yQt} r={4} fill="#0a0d13" stroke="#fbbf24" strokeWidth={1.8} />
            <text x={cx} y={Math.max(11, yLabel)} textAnchor="middle" fill="#cbd5e1" fontSize={8.5} fontFamily="var(--font-mono)">
              {isZoomedFidelity ? d.engine.toFixed(4) : d.engine.toFixed(3)}
            </text>
            <text x={cx} y={H - 8} textAnchor="middle" fill="#94a3b8" fontSize={9} fontFamily="var(--font-mono)">
              {d.outcome}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

function DualLineChart({ paper }: { paper: ValidationPaperCheck }) {
  const data = paper.points || [];
  const W = 460;
  const H = 166;
  const padL = 42;
  const padR = 16;
  const padT = 14;
  const padB = 26;
  const pw = W - padL - padR;
  const ph = H - padT - padB;
  if (!data.length) return null;

  const allVals = data.flatMap(d => [d.a_eng, d.b_eng, d.a_qt ?? d.a_eng]);
  if (paper.reference_bound !== undefined) allVals.push(paper.reference_bound);
  const rawMin = Math.min(...allVals);
  const rawMax = Math.max(...allVals);
  const yMin = rawMin < 0 ? Math.floor(rawMin * 2) / 2 - 0.1 : 0;
  const yMax = rawMax > 10 ? Math.ceil(rawMax / 5) * 5 + 2 : Math.max(1.05, Math.ceil(rawMax * 5) / 5);
  const xs = data.map((d) => d.x);
  const xMin = Math.min(...xs);
  const xMax = Math.max(...xs);
  const toX = (x: number) => padL + ((x - xMin) / Math.max(1e-6, xMax - xMin)) * pw;
  const toY = (v: number) => padT + ph - ((v - yMin) / Math.max(1e-6, yMax - yMin)) * ph;

  const lineA = data.map((d, i) => `${i === 0 ? 'M' : 'L'}${toX(d.x).toFixed(1)},${toY(d.a_eng).toFixed(1)}`).join(' ');
  const lineB = data.map((d, i) => `${i === 0 ? 'M' : 'L'}${toX(d.x).toFixed(1)},${toY(d.b_eng).toFixed(1)}`).join(' ');
  const ticks = [yMin, (yMin + yMax) * 0.5, yMax];

  return (
    <svg width="100%" viewBox={`0 0 ${W} ${H}`} style={{ display: 'block', background: '#0a0d13', borderRadius: 6, border: '1px solid #20293a' }}>
      {ticks.map((v) => (
        <g key={v}>
          <line x1={padL} y1={toY(v)} x2={W - padR} y2={toY(v)} stroke="#182132" strokeWidth={1} />
          <text x={padL - 5} y={toY(v) + 3} textAnchor="end" fill="#64748b" fontSize={9} fontFamily="var(--font-mono)">
            {Math.abs(yMax) >= 10 ? v.toFixed(0) : v.toFixed(2)}
          </text>
        </g>
      ))}
      {yMin < 0 && yMax > 0 && (
        <line x1={padL} y1={toY(0)} x2={W - padR} y2={toY(0)} stroke="rgba(251,113,133,0.55)" strokeWidth={1.1} strokeDasharray="3 3" />
      )}
      {paper.reference_bound !== undefined && <line x1={padL} x2={W-padR} y1={toY(paper.reference_bound)} y2={toY(paper.reference_bound)} stroke="#fbbf24" />}
      <path d={lineB} fill="none" stroke="#94a3b8" strokeWidth={1.6} strokeDasharray="4 3" />
      <path d={lineA} fill="none" stroke="#38bdf8" strokeWidth={2.1} />
      {data.map((d) => (
        <g key={d.x}>
          {d.a_qt !== undefined && <circle cx={toX(d.x)} cy={toY(d.a_qt)} r={3.6} fill="#0a0d13" stroke="#fbbf24" strokeWidth={1.6} />}
          <text x={toX(d.x)} y={H - 8} textAnchor="middle" fill="#94a3b8" fontSize={8.8} fontFamily="var(--font-mono)">
            {d.x}
          </text>
        </g>
      ))}
    </svg>
  );
}

function PaperChartAndLegend({ paper }: { paper: ValidationPaperCheck }) {
  const ct = paper.chart_type;
  if (ct === 'xue_revival') {
    return (
      <>
        <XueRevivalChart paper={paper} />
        <div style={{ display: 'flex', gap: 12, fontSize: 11, color: 'var(--text-secondary)', flexWrap: 'wrap' }}>
          <span style={{ color: '#38bdf8' }}>蓝线：时变硬币 P(x=0) → t=6 完全复苏 100%</span>
          <span style={{ color: '#fbbf24' }}>黄圈：QuTiP 精确解 (TVD=0.0)</span>
          <span style={{ color: '#94a3b8' }}>虚线：静态 Hadamard 对照 (12.5%)</span>
        </div>
      </>
    );
  }
  if (ct === 'broome') {
    const isAnderson = paper.id.includes('Anderson');
    const isOamQw = paper.id.includes('Cardano');
    return (
      <>
        <BroomeChart paper={paper} />
        <div style={{ display: 'flex', gap: 12, fontSize: 11, color: 'var(--text-secondary)', flexWrap: 'wrap' }}>
          <span>
            {isAnderson ? '青柱：静态无序 Anderson 局域化' : isOamQw ? '青柱：q-plate OAM 量子行走 P(ℓ)' : '青柱：Engine 弹道量子行走'}
          </span>
          <span style={{ color: '#fbbf24' }}>黄圈：QuTiP 精确解 (TVD≈0)</span>
          <span style={{ color: '#fb7185' }}>{isAnderson ? '红线：有序弹道量子对照' : isOamQw ? '红线：经典随机行走对照' : '红线：退相干经典极限'}</span>
          <span style={{ color: '#94a3b8' }}>虚线：经典二项分布 B(6,0.5)</span>
        </div>
      </>
    );
  }
  if (ct === 'topo_compare') {
    const isNhse = paper.id.includes('NHSE');
    const isDecohNhse = paper.id.includes('DecohNHSE');
    const isPt = paper.id.includes('PTEdge');
    const isBurst = paper.id.includes('EdgeBurst');
    const isTai = paper.id.includes('NH-TAI');
    const isNonBloch = paper.id.includes('NonBlochPT');
    const isQc = paper.id.includes('Quasicrystal');
    const isChern0 = paper.id.includes('Chern0');
    return (
      <>
        <TopoCompareChart paper={paper} />
        <div style={{ display: 'flex', gap: 12, fontSize: 11, color: 'var(--text-secondary)', flexWrap: 'wrap' }}>
          <span style={{ color: '#34d399' }}>
            {isBurst
              ? `绿柱：边界爆发相 (x=0 逃逸峰 ${(paper.metrics.edge_burst_P_x0 * 100).toFixed(1)}%, ${paper.metrics.edge_to_bulk_burst_ratio}×)`
              : isDecohNhse
              ? `绿柱：全随机退相干下非厄米趋肤存活 (<x>=${paper.metrics.dephased_nhse_mean_x})`
              : isNonBloch
              ? `绿柱：非布洛赫 EP 破缺相 (<x>=${paper.metrics.broken_nonbloch_mean_x})`
              : isQc
              ? `绿柱：准晶迁移率边局域相 (σ_x=${paper.metrics.localized_std_x})`
              : isChern0
              ? `绿柱：零陈数反常 π-模界面束缚 (${(paper.metrics.bound_interface_prob * 100).toFixed(1)}%)`
              : isTai
              ? `绿柱：无序诱导非厄米局域相 (原点束缚 ${paper.metrics.pinning_enhancement_x}×)`
              : isNhse
              ? `绿柱：非厄米趋肤态 (右侧堆积 ${(paper.metrics.nhse_right_accumulation * 100).toFixed(1)}%)`
              : isPt
              ? `绿柱：PT 对称拓扑边界态 (P(0)=${(paper.metrics.pt_edge_P_x0_engine * 100).toFixed(1)}%)`
              : `绿柱：拓扑域壁边界态 (P(0)=${(paper.metrics.topo_P_x0_engine * 100).toFixed(1)}%)`}
          </span>
          <span style={{ color: '#fbbf24' }}>黄圈：QuTiP 精确解</span>
          <span style={{ color: '#94a3b8' }}>
            {isBurst
              ? '灰柱：开虚隙对照 (无边界爆发)'
              : isDecohNhse
              ? '灰柱：退相干厄米对照 (<x>≈0)'
              : isNonBloch
              ? '灰柱：PT 未破缺相对照'
              : isQc
              ? '灰柱：弱调制扩展相对照'
              : isTai
              ? '灰柱：洁净趋肤对照'
              : isNhse
              ? '灰柱：厄米对称对照'
              : '灰柱：平庸体态对照'}
          </span>
        </div>
      </>
    );
  }
  if (ct === 'fedrizzi_fringe') {
    return (
      <>
        <FedrizziFringeChart paper={paper} />
        <div style={{ display: 'flex', gap: 12, fontSize: 11, color: 'var(--text-secondary)', flexWrap: 'wrap' }}>
          <span style={{ color: '#38bdf8' }}>蓝线：H/V 基条纹 (V={(paper.metrics.visibility_HV * 100).toFixed(1)}%)</span>
          <span style={{ color: '#c084fc' }}>紫线：D/A 基条纹 (V={(paper.metrics.visibility_DA * 100).toFixed(1)}%)</span>
          <span style={{ color: '#fbbf24' }}>
            虚线：解析 sin² 条纹 · CHSH S={paper.metrics.chsh_S_measured} ({paper.metrics.violation_sigma}σ)
          </span>
        </div>
      </>
    );
  }
  if (ct === 'james_scaling') {
    return (
      <>
        <JamesScalingChart paper={paper} />
        <div style={{ display: 'flex', gap: 12, fontSize: 11, color: 'var(--text-secondary)', flexWrap: 'wrap' }}>
          <span style={{ color: '#34d399' }}>绿线：MLE 不保真度 1-F ∝ N^({paper.metrics.infidelity_loglog_slope})</span>
          <span>
            低光子线性反演负本征值率 {(paper.metrics.linear_inversion_unphysical_rate * 100).toFixed(1)}% vs MLE 0.0%
          </span>
        </div>
      </>
    );
  }
  if (ct === 'bar_pair') {
    return (
      <>
        <BarPairChart paper={paper} />
        <div style={{ display: 'flex', gap: 12, fontSize: 11, color: 'var(--text-secondary)', flexWrap: 'wrap' }}>
          <span style={{ color: '#38bdf8' }}>青柱：Engine 实装仿真 / 基准值</span>
          <span style={{ color: '#fbbf24' }}>黄圈：QuTiP 5.3 独立基准值</span>
        </div>
      </>
    );
  }
  if (ct === 'dual_line') {
    return (
      <>
        <DualLineChart paper={paper} />
        <div style={{ display: 'flex', gap: 12, fontSize: 11, color: 'var(--text-secondary)', flexWrap: 'wrap' }}>
          <span style={{ color: '#38bdf8' }}>蓝线：{paper.curve_a_label || '主相 (Engine)'}</span>
          <span style={{ color: '#fbbf24' }}>{paper.reference_bound !== undefined ? `黄线：确定因果序上界 ${paper.reference_bound}` : '黄圈：QuTiP 独立精确解'}</span>
          <span style={{ color: '#94a3b8' }}>虚线：{paper.curve_b_label || '对照相'}</span>
        </div>
      </>
    );
  }
  return null;
}

interface ValidationViewProps {
  loadablePaperIds?: Set<string>;
  onOpenPaperOnBench?: (paperId: string) => void;
}

export function ValidationView({ loadablePaperIds, onOpenPaperOnBench }: ValidationViewProps) {
  const [emptyMessage, setEmptyMessage] = useState('');
  const [report, setReport] = useState<ValidationReport | null>(null);
  const [running, setRunning] = useState(false);
  const [err, setErr] = useState('');
  const [activeFilter, setActiveFilter] = useState<string>('ALL');

  useEffect(() => {
    setRunning(true);
    void api
      .getValidationLatest()
       .then(rep => {
        if ('available' in rep) { setEmptyMessage(rep.message); setReport(null); }
        else setReport(rep);
      })
      .catch((e) => setErr(e instanceof Error ? e.message : '加载验证报告失败'))
      .finally(() => setRunning(false));
  }, []);

  const handleRerun = async () => {
    setRunning(true);
    setErr('');
    try {
      const rep = await api.runValidation();
      setReport(rep);
    } catch (e) {
      setErr(e instanceof Error ? e.message : '执行物理验证失败');
    } finally {
      setRunning(false);
    }
  };

  const filteredPapers = useMemo(() => {
    if (!report) return [];
    if (activeFilter === 'ALL') return report.level2.papers;
    if (activeFilter === 'RECENT') return report.level2.papers.filter((p) => (p.year || 0) >= 2022);
    return report.level2.papers.filter((p) => (p.group || '其他') === activeFilter);
  }, [report, activeFilter]);

  return (
    <div className="page-scroll">
      <div className="page-container">
        <div className="page-header">
          <div>
            <h1 className="page-title">物理正确性交叉验证</h1>
            <p className="page-desc">
              独立求解器对拍、论文物理量复现及按来源区分的实验对照。
            </p>
          </div>
          <div className="toolbar-group">
            {report && <a
              className="btn"
              href="/api/validation/report.md"
              download="LiangGuang_Physics_Validation_Report.md"
              style={{ textDecoration: 'none' }}
            >
              下载验证报告 (.md)
            </a>}
            <button className="btn btn-primary" disabled={running} onClick={() => void handleRerun()}>
              {running ? '处理中…' : report ? '重新运行全量物理验证' : '运行全量物理验证'}
            </button>
          </div>
        </div>

        {!report && !running && !err && <p role="status">{emptyMessage || '尚无物理验证缓存报告，请点击运行验证。'}</p>}
        {err && <div className="warning-strip">{err}</div>}

        {report && (
          <>
            {/* Top Summary Strip */}
            <div className="kpi-strip">
              <div className="kpi-cell">
                <div className="kpi-label">总体验证结论</div>
                <div className="kpi-value mono" style={{ color: report.all_passed ? 'var(--status-pass)' : 'var(--status-fail)' }}>
                  {report.summary.total_passed} / {report.summary.total_checks} PASS
                </div>
                <div className="kpi-sub">总耗时 {report.elapsed_s.toFixed(2)}s</div>
              </div>
              <div className="kpi-cell">
                <div className="kpi-label">Level 1 · 独立求解器对拍</div>
                <div className="kpi-value mono" style={{ color: report.level1.all_passed ? 'var(--status-pass)' : 'var(--status-fail)' }}>
                  {report.summary.level1_passed} / {report.summary.level1_total}
                </div>
                <div className="kpi-sub">QuTiP {report.level1.qutip_version} + CPTP 守恒</div>
              </div>
              <div className="kpi-cell">
                <div className="kpi-label">Level 2 · 顶刊论文实装复现</div>
                <div className="kpi-value mono" style={{ color: report.level2.all_passed ? 'var(--status-pass)' : 'var(--status-fail)' }}>
                  {report.summary.level2_passed} / {report.summary.level2_total}
                </div>
                <div className="kpi-sub">
                  近五年 2022–2026: {report.level2.recent_passed ?? 0}/{report.level2.recent_count ?? 0}
                </div>
              </div>
              <div className="kpi-cell">
                <div className="kpi-label">Level 3 · 公开实测均值残差</div>
                <div className="kpi-value mono" style={{ color: report.level3?.all_passed ? 'var(--status-pass)' : 'var(--text-primary)' }}>
                  {report.level3 ? `${report.level3.published_exp_mean_gap_pct.toFixed(2)}%` : '—'}
                </div>
                <div className="kpi-sub">
                  {report.level3 ? `${report.level3.passed_count}/${report.level3.total_count} 项通过` : '暂无结果'}
                </div>
              </div>
            </div>

            {/* Level 1 Table */}
            <div className="panel-surface" style={{ marginBottom: 16, padding: 0, overflow: 'hidden' }}>
              <div style={{ padding: '12px 16px', borderBottom: '1px solid var(--border-subtle)', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <strong style={{ fontSize: 13.5 }}>{report.level1.title}</strong>
                <span className="pill pill-pass mono">QuTiP {report.level1.qutip_version}</span>
              </div>
              <table className="data-table">
                <thead>
                  <tr>
                    <th style={{ width: 68 }}>编号</th>
                    <th style={{ width: 240 }}>验证基准</th>
                    <th>独立参考求解器 / 理论</th>
                    <th>实测量化误差与指标</th>
                    <th style={{ width: 72 }}>结论</th>
                  </tr>
                </thead>
                <tbody>
                  {report.level1.checks.map((c) => (
                    <tr key={c.id}>
                      <td className="mono" style={{ color: '#7dd3fc' }}>{c.id}</td>
                      <td style={{ fontWeight: 600 }}>{c.name}</td>
                      <td style={{ color: 'var(--text-secondary)', fontSize: 12 }}>
                        <div>{c.reference}</div>
                        <div style={{ color: 'var(--text-muted)', marginTop: 2 }}>验收线：{c.threshold}</div>
                      </td>
                      <td>
                        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 5 }}>
                          {Object.entries(c.metrics).map(([k, v]) => (
                            <span key={k} className="pill mono" style={{ fontSize: 10.5 }}>
                              {k}={typeof v === 'number' ? Number(v.toPrecision(6)) : String(v)}
                            </span>
                          ))}
                        </div>
                      </td>
                      <td>
                        <span className={`pill ${c.passed ? 'pill-pass' : 'pill-fail'}`}>
                          {c.passed ? 'PASS' : 'FAIL'}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {/* Level 3 Public Sim-to-Real Calibration Table */}
            {report.level3 && (
              <div className="panel-surface" style={{ marginBottom: 18, padding: 0, overflow: 'hidden' }}>
                <div style={{ padding: '12px 16px', borderBottom: '1px solid var(--border-subtle)', display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
                  <div>
                    <strong style={{ fontSize: 13.5 }}>{report.level3.title}</strong>
                    <div style={{ fontSize: 11.5, color: 'var(--text-muted)', marginTop: 2 }}>
                      平均残差以三个公开实测观测量的绝对差计算，单位为百分点。
                    </div>
                  </div>
                  <span className="pill pill-pass mono">
                    公开实测均值残差 {report.level3.published_exp_mean_gap_pct.toFixed(3)} 个百分点
                  </span>
                  <span className="pill mono">
                    合成 27 参自测留出 TVD {report.level3.synthetic_system_id_holdout_tvd_pct.toFixed(3)}%
                  </span>
                </div>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th style={{ width: 120 }}>编号</th>
                      <th>证据来源与观测量</th>
                      <th className="num-col" style={{ width: 128 }}>参考值</th>
                      <th className="num-col" style={{ width: 92 }}>理想孪生</th>
                      <th className="num-col" style={{ width: 140 }}>硬件容差孪生</th>
                      <th className="num-col" style={{ width: 90 }}>差值 / TVD</th>
                      <th style={{ width: 68 }}>结论</th>
                    </tr>
                  </thead>
                  <tbody>
                    {report.level3.checks.map((s) => (
                      <tr key={s.id}>
                        <td className="mono" style={{ color: '#7dd3fc' }}>{s.id}</td>
                        <td>
                          <div style={{ fontWeight: 600, fontSize: 12.5 }}>{s.evidence_label_zh} · {s.observable} ({s.unit})</div>
                          <div style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>{s.citation} · {s.source_reference_detail}</div>
                          <div style={{ fontSize: 11, color: 'var(--text-muted)', marginTop: 2 }}>{s.note}</div>
                        </td>
                        <td className="mono num-col">{s.evidence_type === 'literature_envelope' ? `${s.envelope_center} ± ${s.envelope_half_width}` : s.published_exp != null ? `${s.published_exp} ± ${s.published_err}` : s.evidence_type === 'published_source_data' ? (s.reference_label || 'Fig. 3 逐格点实测') : '—'}</td>
                        <td className="mono num-col" style={{ color: 'var(--text-secondary)' }}>{s.ideal_twin}</td>
                        <td className="mono num-col" style={{ color: '#38bdf8' }}>
                          {s.calibrated_twin_mean.toFixed(4)} ± {s.calibrated_twin_std.toFixed(4)}
                        </td>
                        <td className="mono num-col" style={{ color: '#34d399', fontWeight: 600 }}>
                          {s.calibrated_gap_pct.toFixed(2)}%
                        </td>
                        <td>
                          <span className={`pill ${s.passed ? 'pill-pass' : 'pill-fail'}`}>
                            {s.passed ? 'PASS' : 'FAIL'}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            {/* Level 2 Header & Group/Era Filter Bar */}
            <div style={{ marginBottom: 12, display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
              <div>
                <strong style={{ fontSize: 14 }}>{report.level2.title}</strong>
                <div style={{ fontSize: 12, color: 'var(--text-muted)', marginTop: 2 }}>
                  共 {report.level2.total_count} 篇，其中 2022–2026 年 {report.level2.recent_count} 篇。
                </div>
              </div>
              <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                <button
                  type="button"
                  className={`btn ${activeFilter === 'ALL' ? 'btn-primary' : ''}`}
                  onClick={() => setActiveFilter('ALL')}
                >
                  全部 ({report.level2.total_count})
                </button>
                <button
                  type="button"
                  className={`btn ${activeFilter === 'RECENT' ? 'btn-primary' : ''}`}
                  onClick={() => setActiveFilter('RECENT')}
                >
                  近五年 2022–2026 ({report.level2.recent_passed ?? 0}/{report.level2.recent_count ?? 0})
                </button>
                {GROUP_ORDER.map((g) => {
                  const stat = report.level2.by_group?.[g];
                  if (!stat) return null;
                  return (
                    <button
                      key={g}
                      type="button"
                      className={`btn ${activeFilter === g ? 'btn-primary' : ''}`}
                      onClick={() => setActiveFilter(g)}
                    >
                      {g} ({stat.passed}/{stat.total})
                    </button>
                  );
                })}
              </div>
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(460px, 1fr))', gap: 14 }}>
              {filteredPapers.map((paper) => {
                const grp = paper.group || '国际里程碑';
                const acc = GROUP_ACCENT[grp] || GROUP_ACCENT['国际里程碑'];
                const isRecent = (paper.year || 0) >= 2022;
                return (
                  <div key={paper.id} className="panel-surface" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 10 }}>
                      <div style={{ minWidth: 0 }}>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap', marginBottom: 4 }}>
                          {paper.year && (
                            <span
                              className="pill mono"
                              style={{
                                fontSize: 10.5,
                                fontWeight: 700,
                                color: isRecent ? '#f8fafc' : '#94a3b8',
                                background: isRecent ? 'rgba(59,130,246,0.28)' : 'rgba(148,163,184,0.1)',
                                borderColor: isRecent ? 'rgba(96,165,250,0.55)' : 'var(--border-subtle)',
                              }}
                            >
                              {paper.year}
                            </span>
                          )}
                          <span className="pill mono" style={{ fontSize: 10.5, color: '#94a3b8' }}>
                            {paper.id}
                          </span>
                          <span
                            className="pill"
                            style={{
                              fontSize: 10.5,
                              color: acc.fg,
                              background: acc.bg,
                              borderColor: acc.border,
                            }}
                          >
                            {grp}
                          </span>
                          {paper.doi && (
                            <span className="mono" style={{ fontSize: 10.5, color: 'var(--text-muted)' }}>
                              DOI {paper.doi}
                            </span>
                          )}
                        </div>
                        <div style={{ fontWeight: 600, fontSize: 13.5, color: 'var(--text-primary)' }}>{paper.title}</div>
                        <div style={{ fontSize: 11.5, color: '#7dd3fc', marginTop: 2 }}>{paper.citation}</div>
                      </div>
                      <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-end', gap: 6, flexShrink: 0 }}>
                        <span className={`pill ${paper.passed ? 'pill-pass' : 'pill-fail'}`}>
                          {paper.passed ? 'PASS' : 'FAIL'}
                        </span>
                        {onOpenPaperOnBench && (!loadablePaperIds || loadablePaperIds.has(paper.id)) && (
                          <button
                            type="button"
                            className="btn btn-primary btn-sm"
                            onClick={() => onOpenPaperOnBench(paper.id)}
                          >
                            在实验台打开
                          </button>
                        )}
                      </div>
                    </div>

                    <PaperChartAndLegend paper={paper} />
                    {paper.method_note && <p>{paper.method_note}</p>}

                    <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                      模板器件：<span className="mono">{paper.devices_used.join(' · ')}</span>
                    </div>

                    <div style={{ display: 'flex', flexWrap: 'wrap', gap: 5 }}>
                      {Object.entries(paper.metrics).map(([k, v]) => (
                        <span key={k} className="pill mono" style={{ fontSize: 10.5 }}>
                          {k}={typeof v === 'number' ? Number(v.toPrecision(6)) : String(v)}
                        </span>
                      ))}
                    </div>
                  </div>
                );
              })}
            </div>
          </>
        )}
      </div>
    </div>
  );
}
