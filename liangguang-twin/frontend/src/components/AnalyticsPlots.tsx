import React from 'react';
import type { CoincidenceEntry, StokesVector, WaveplateScanResult } from '../types';

/** Real-time polarization ellipse SVG driven by Stokes (S1, S2, S3). */
export function StokesEllipsePlot({ stokes, label }: { stokes: StokesVector; label: string }) {
  const { s1, s2, s3, dop } = stokes;
  const psi = 0.5 * Math.atan2(s2, s1); // orientation angle (rad)
  const chi = 0.5 * Math.asin(Math.max(-1, Math.min(1, s3 / Math.max(dop, 1e-6)))); // ellipticity angle
  const r = 34 * Math.max(0.18, dop);
  const rx = Math.max(1.5, Math.abs(r * Math.cos(chi)));
  const ry = Math.max(1.5, Math.abs(r * Math.sin(chi)));
  const deg = (psi * 180) / Math.PI;

  return (
    <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
      <svg width={92} height={92} viewBox="-46 -46 92 92" aria-label={`Stokes ellipse for ${label}`}>
        <circle r={40} fill="#0a0d13" stroke="#253145" strokeWidth={1} />
        <line x1={-40} y1={0} x2={40} y2={0} stroke="#1d2738" strokeWidth={1} />
        <line x1={0} y1={-40} x2={0} y2={40} stroke="#1d2738" strokeWidth={1} />
        <text x={33} y={-4} fill="#64748b" fontSize={8} fontFamily="var(--font-mono)">H</text>
        <text x={4} y={-32} fill="#64748b" fontSize={8} fontFamily="var(--font-mono)">V</text>
        {dop > 0.02 ? (
          <g transform={`rotate(${-deg})`}>
            <ellipse
              cx={0}
              cy={0}
              rx={rx}
              ry={ry}
              fill="rgba(56,189,248,0.12)"
              stroke={Math.abs(s3) > 0.5 ? '#fbbf24' : '#38bdf8'}
              strokeWidth={1.8}
            />
            <line x1={-rx} y1={0} x2={rx} y2={0} stroke="#7dd3fc" strokeWidth={0.9} strokeDasharray="2 2" />
          </g>
        ) : (
          <circle r={4} fill="#475569" />
        )}
      </svg>
      <div style={{ flex: 1, display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '4px 10px', fontSize: 11.5 }}>
        <div className="param-label">S₁ (H/V)</div>
        <div className="mono" style={{ textAlign: 'right' }}>{s1 >= 0 ? '+' : ''}{s1.toFixed(3)}</div>
        <div className="param-label">S₂ (D/A)</div>
        <div className="mono" style={{ textAlign: 'right' }}>{s2 >= 0 ? '+' : ''}{s2.toFixed(3)}</div>
        <div className="param-label">S₃ (R/L)</div>
        <div className="mono" style={{ textAlign: 'right' }}>{s3 >= 0 ? '+' : ''}{s3.toFixed(3)}</div>
        <div className="param-label">偏振度 DoP</div>
        <div className="mono" style={{ textAlign: 'right', color: '#38bdf8' }}>{(dop * 100).toFixed(1)}%</div>
      </div>
    </div>
  );
}

const TRACE_COLORS = ['#38bdf8', '#fbbf24', '#fb7185', '#34d399'];

/** 0°–180° Waveplate angle scan multi-channel SVG curve plot. */
export function WaveplateScanChart({ scan }: { scan: WaveplateScanResult }) {
  const W = 316;
  const H = 136;
  const padL = 30;
  const padR = 10;
  const padT = 10;
  const padB = 24;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  if (!scan.points.length) return null;

  const useProbs = Object.keys(scan.points[0].detector_probs || {}).length > 0;
  const detIds = Object.keys(
    useProbs ? scan.points[0].detector_probs : scan.points[0].detector_counts
  ).slice(0, 4);

  let maxVal = useProbs ? 0.1 : 10;
  for (const pt of scan.points) {
    for (const id of detIds) {
      const v = useProbs ? pt.detector_probs[id] ?? 0 : pt.detector_counts[id] ?? 0;
      if (v > maxVal) maxVal = v;
    }
  }
  const yMax = useProbs ? Math.min(1, Math.max(0.2, Math.ceil(maxVal * 10) / 10)) : maxVal * 1.1;

  const toX = (ang: number) => padL + (ang / 180) * plotW;
  const toY = (val: number) => padT + plotH - (val / Math.max(yMax, 1e-6)) * plotH;

  return (
    <div>
      <svg width="100%" viewBox={`0 0 ${W} ${H}`} style={{ display: 'block', background: '#0a0d13', borderRadius: 6, border: '1px solid #20293a' }}>
        {/* Horizontal gridlines */}
        {[0, 0.5, 1].map((f) => {
          const y = padT + plotH * (1 - f);
          const lbl = useProbs ? `${Math.round(f * yMax * 100)}%` : `${Math.round(f * yMax)}`;
          return (
            <g key={f}>
              <line x1={padL} y1={y} x2={W - padR} y2={y} stroke="#1a2232" strokeWidth={1} />
              <text x={padL - 4} y={y + 3} textAnchor="end" fill="#64748b" fontSize={8.5} fontFamily="var(--font-mono)">
                {lbl}
              </text>
            </g>
          );
        })}

        {/* Angle ticks */}
        {[0, 45, 90, 135, 180].map((ang) => (
          <g key={ang}>
            <line x1={toX(ang)} y1={padT} x2={toX(ang)} y2={padT + plotH} stroke="#141b28" strokeWidth={1} />
            <text x={toX(ang)} y={H - 7} textAnchor="middle" fill="#64748b" fontSize={8.5} fontFamily="var(--font-mono)">
              {ang}°
            </text>
          </g>
        ))}

        {/* Detector traces */}
        {detIds.map((did, idx) => {
          const d = scan.points
            .map((pt, i) => {
              const v = useProbs ? pt.detector_probs[did] ?? 0 : pt.detector_counts[did] ?? 0;
              return `${i === 0 ? 'M' : 'L'}${toX(pt.angle_deg).toFixed(1)},${toY(v).toFixed(1)}`;
            })
            .join(' ');
          return (
            <path
              key={did}
              d={d}
              fill="none"
              stroke={TRACE_COLORS[idx % TRACE_COLORS.length]}
              strokeWidth={1.7}
              strokeLinejoin="round"
            />
          );
        })}
      </svg>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10, marginTop: 6, fontSize: 11 }}>
        {detIds.map((did, idx) => (
          <span key={did} style={{ display: 'inline-flex', alignItems: 'center', gap: 4, color: 'var(--text-secondary)' }}>
            <span style={{ width: 8, height: 2.5, background: TRACE_COLORS[idx % TRACE_COLORS.length], borderRadius: 2 }} />
            <span className="mono">{did}</span>
            {scan.visibility_by_detector[did] !== undefined && (
              <span className="mono" style={{ color: 'var(--text-muted)' }}>
                V={(scan.visibility_by_detector[did] * 100).toFixed(0)}%
              </span>
            )}
          </span>
        ))}
      </div>
    </div>
  );
}

/** Two-Photon Coincidence Matrix for Bell / CHSH experiments. */
export function CoincidenceMatrix({ coincidences }: { coincidences: CoincidenceEntry[] }) {
  if (!coincidences.length) return null;
  const maxC = Math.max(1, ...coincidences.map((c) => c.counts));
  return (
    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, 1fr)', gap: 6 }}>
      {coincidences.map((c) => {
        const frac = c.counts / maxC;
        return (
          <div
            key={`${c.apd_a}-${c.apd_b}`}
            style={{
              padding: '6px 8px',
              borderRadius: 6,
              background: `rgba(56, 189, 248, ${(0.06 + frac * 0.24).toFixed(2)})`,
              border: '1px solid var(--border-subtle)',
            }}
          >
            <div className="mono" style={{ fontSize: 10.5, color: 'var(--text-secondary)' }}>
              {c.apd_a} × {c.apd_b}
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', marginTop: 2 }}>
              <strong className="mono" style={{ fontSize: 13 }}>{c.counts.toLocaleString()}</strong>
              {c.exact_prob > 0 && (
                <span className="mono" style={{ fontSize: 10.5, color: 'var(--text-muted)' }}>
                  {(c.exact_prob * 100).toFixed(1)}%
                </span>
              )}
            </div>
          </div>
        );
      })}
    </div>
  );
}
