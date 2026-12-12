import React, { useMemo, useRef, useState } from 'react';
import type { BeamSegment, BenchState, ComponentSpec, PlacedOptic } from '../types';

interface Bench3DViewProps {
  bench: BenchState;
  beams: BeamSegment[];
  physicalOptics?: PlacedOptic[];
  selectedId: string | null;
  onSelect: (id: string | null) => void;
}

type Vec3 = [number, number, number];

function project3D(
  x: number,
  y: number,
  z: number,
  cx: number,
  cy: number,
  cz: number,
  yawRad: number,
  pitchRad: number,
  scale: number,
  viewW: number,
  viewH: number,
): { sx: number; sy: number; depth: number } {
  const dx = x - cx;
  const dy = y - cy;
  const dz = z - cz;
  const cosY = Math.cos(yawRad);
  const sinY = Math.sin(yawRad);
  const cosP = Math.cos(pitchRad);
  const sinP = Math.sin(pitchRad);

  // Rotate around Z (azimuth/yaw), then tilt by pitch
  const rx = dx * cosY - dy * sinY;
  const ry = dx * sinY + dy * cosY;
  const rz = dz;

  const py = ry * cosP - rz * sinP;
  const pz = ry * sinP + rz * cosP;

  // Mild perspective foreshortening for crisp CAD depth feel
  const camDist = 2400;
  const persp = camDist / Math.max(400, camDist - py);
  return {
    sx: viewW * 0.5 + rx * scale * persp,
    sy: viewH * 0.54 - pz * scale * persp,
    depth: py,
  };
}

function beamStrokeColor(pol: BeamSegment['pol_label']): string {
  switch (pol) {
    case 'PUMP':
      return '#c084fc';
    case 'H':
      return '#38bdf8';
    case 'V':
      return '#fb7185';
    default:
      return '#fbbf24';
  }
}

function componentAccent(type: ComponentSpec['type']): string {
  switch (type) {
    case 'PPKTP':
    case 'SQUEEZER':
      return '#a855f7';
    case 'APD':
    case 'HOMODYNE':
      return '#34d399';
    case 'BD':
      return '#38bdf8';
    case 'HWP':
    case 'QWP':
      return '#fbbf24';
    case 'PBS':
    case 'BS':
      return '#60a5fa';
    case 'EOM':
    case 'DELAY_LINE':
    case 'PULSE_SHAPER':
    case 'WDM':
      return '#f472b6';
    case 'QPLATE':
    case 'SLM':
    case 'DOVE':
    case 'OAM_SORTER':
      return '#2dd4bf';
    default:
      return '#94a3b8';
  }
}

export const Bench3DView: React.FC<Bench3DViewProps> = ({
  bench,
  beams,
  physicalOptics,
  selectedId,
  onSelect,
}) => {
  const [yawDeg, setYawDeg] = useState(-38);
  const [pitchDeg, setPitchDeg] = useState(26);
  const [zoomScale, setZoomScale] = useState(1.0);
  const [zExaggeration, setZExaggeration] = useState(4.5);
  const dragRef = useRef<{ x: number; y: number; yaw: number; pitch: number } | null>(null);

  const viewW = 920;
  const viewH = 540;
  const pitchMm = Number(bench.grid_pitch_mm) > 0 ? Number(bench.grid_pitch_mm) : 25;
  const boardW = Math.max(4, bench.width) * pitchMm;
  const boardH = Math.max(4, bench.height) * pitchMm;
  const baseBeamZ = Number(bench.beam_height_mm) > 0 ? Number(bench.beam_height_mm) : 100;

  // Build map from component id -> physical heights (mm) for multi-layer spanning optics
  const zListByComp = useMemo(() => {
    const out = new Map<string, number[]>();
    if (physicalOptics) {
      for (const opt of physicalOptics) {
        const zs = Array.from(new Set(opt.beam_axes_mm.map((ax) => ax[2]))).sort((a, b) => a - b);
        for (const nid of opt.logical_node_ids) {
          if (zs.length) out.set(nid, zs);
        }
      }
    }
    return out;
  }, [physicalOptics]);

  const zPlanes = useMemo(() => {
    const set = new Set<number>();
    for (const c of bench.components) set.add(c.z ?? 0);
    for (const b of beams) {
      set.add(b.z1 ?? 0);
      set.add(b.z2 ?? 0);
    }
    return Array.from(set).sort((a, b) => a - b);
  }, [bench.components, beams]);

  const cx = boardW * 0.5;
  const cy = boardH * 0.5;
  const cz = 52;
  const yawRad = (yawDeg * Math.PI) / 180;
  const pitchRad = (pitchDeg * Math.PI) / 180;
  const baseScale = (Math.min(viewW, viewH) * 0.92) / Math.max(boardW, boardH, 320);
  const scale = baseScale * zoomScale;

  const proj = (x: number, y: number, z: number) =>
    project3D(x, y, z, cx, cy, cz, yawRad, pitchRad, scale, viewW, viewH);

  // Visual Z height (mm): lift breadboard plate at Z=0, base beam at 56 + 4*z*zExaggeration for vivid 3D layer separation
  const toVisZ = (gridZ: number) => 56 + gridZ * 4 * zExaggeration;

  // Breadboard 4 corners (top plate at Z=0, bottom thickness at Z=-14)
  const pad = 16;
  const plateCornersTop: Vec3[] = [
    [-pad, -pad, 0],
    [boardW + pad, -pad, 0],
    [boardW + pad, boardH + pad, 0],
    [-pad, boardH + pad, 0],
  ];
  const plateCornersBot: Vec3[] = plateCornersTop.map(([x, y]) => [x, y, -14]);
  const topPts = plateCornersTop.map(([x, y, z]) => proj(x, y, z));
  const botPts = plateCornersBot.map(([x, y, z]) => proj(x, y, z));
  const polyStr = (pts: { sx: number; sy: number }[]) =>
    pts.map((p) => `${p.sx.toFixed(1)},${p.sy.toFixed(1)}`).join(' ');

  // M6 mounting holes (stride 2 on large benches to keep DOM super light)
  const stride = bench.width * bench.height > 200 ? 2 : 1;
  const holes = useMemo(() => {
    const arr: { key: string; x: number; y: number }[] = [];
    for (let y = 0; y < bench.height; y += stride) {
      for (let x = 0; x < bench.width; x += stride) {
        arr.push({ key: `${x}-${y}`, x: (x + 0.5) * pitchMm, y: (y + 0.5) * pitchMm });
      }
    }
    return arr;
  }, [bench.width, bench.height, stride, pitchMm]);

  // Painter's-algorithm depth-sorted components
  const sortedComps = useMemo(() => {
    return bench.components
      .map((comp) => {
        const xMm = (comp.x + 0.5) * pitchMm;
        const yMm = (comp.y + 0.5) * pitchMm;
        const rawZs = zListByComp.get(comp.id);
        const minZGrid = rawZs ? Math.min(...rawZs.map((h) => (h - baseBeamZ) / 4)) : (comp.z ?? 0);
        const maxZGrid = rawZs ? Math.max(...rawZs.map((h) => (h - baseBeamZ) / 4)) : (comp.z ?? 0);
        const pBase = proj(xMm, yMm, 0);
        const pLow = proj(xMm, yMm, toVisZ(minZGrid));
        const pHigh = proj(xMm, yMm, toVisZ(maxZGrid));
        return { comp, xMm, yMm, minZGrid, maxZGrid, pBase, pLow, pHigh, depth: pLow.depth };
      })
      .sort((a, b) => a.depth - b.depth);
  }, [bench.components, zListByComp, yawRad, pitchRad, scale, zExaggeration, pitchMm, baseBeamZ]);

  const projectedBeams = useMemo(() => {
    return beams
      .map((b, idx) => {
        const p1 = proj((b.x1 + 0.5) * pitchMm, (b.y1 + 0.5) * pitchMm, toVisZ(b.z1 ?? 0));
        const p2 = proj((b.x2 + 0.5) * pitchMm, (b.y2 + 0.5) * pitchMm, toVisZ(b.z2 ?? 0));
        return { b, idx, p1, p2, depth: (p1.depth + p2.depth) * 0.5 };
      })
      .sort((a, b) => a.depth - b.depth);
  }, [beams, yawRad, pitchRad, scale, zExaggeration, pitchMm]);

  return (
    <div className="bench-3d-shell">
      <div className="bench-3d-toolbar">
        <div className="bench-3d-presets">
          <button className="btn btn-sm" onClick={() => { setYawDeg(-38); setPitchDeg(26); setZoomScale(1.0); }}>
            等轴测 3D
          </button>
          <button className="btn btn-sm" onClick={() => { setYawDeg(0); setPitchDeg(6); setZoomScale(1.05); }}>
            侧视 Z 高度
          </button>
          <button className="btn btn-sm" onClick={() => { setYawDeg(0); setPitchDeg(82); setZoomScale(1.0); }}>
            俯视 XY
          </button>
          <button className="btn btn-sm" aria-label="3D 放大" onClick={() => setZoomScale((z) => Math.min(2.4, +(z * 1.18).toFixed(2)))}>
            +
          </button>
          <button className="btn btn-sm" aria-label="3D 缩小" onClick={() => setZoomScale((z) => Math.max(0.55, +(z * 0.85).toFixed(2)))}>
            −
          </button>
        </div>
        <div className="bench-3d-meta">
          <span>
            孔距 {pitchMm} mm · {boardW.toFixed(0)}×{boardH.toFixed(0)} mm（Z 轴放大示意，不可直接量取净空）· 方位 {yawDeg.toFixed(0)}° · 俯仰 {pitchDeg.toFixed(0)}°
          </span>
          <label className="bench-3d-zscale">
            Z 轴层距放大
            <input
              type="range"
              aria-label="Z 轴层距放大"
              min={1}
              max={8}
              step={0.5}
              value={zExaggeration}
              onChange={(e) => setZExaggeration(e.target.valueAsNumber)}
            />
            <span className="mono">{zExaggeration.toFixed(1)}×</span>
          </label>
          <div className="dof-pills">
            {zPlanes.map((zp) => (
              <span key={zp} className="pill">
                Z={baseBeamZ + zp * 4} mm
              </span>
            ))}
          </div>
        </div>
      </div>

      <svg
        className="bench-3d-svg"
        viewBox={`0 0 ${viewW} ${viewH}`}
        role="img"
        aria-label="3D 多层光学实验台视图"
        onPointerDown={(e) => {
          if (e.button !== 0) return;
          e.currentTarget.setPointerCapture(e.pointerId);
          dragRef.current = { x: e.clientX, y: e.clientY, yaw: yawDeg, pitch: pitchDeg };
        }}
        onPointerMove={(e) => {
          const d = dragRef.current;
          if (!d) return;
          setYawDeg(d.yaw + (e.clientX - d.x) * 0.42);
          setPitchDeg(Math.max(-8, Math.min(86, d.pitch + (e.clientY - d.y) * 0.35)));
        }}
        onPointerUp={(e) => {
          if (dragRef.current) {
            dragRef.current = null;
            e.currentTarget.releasePointerCapture(e.pointerId);
          }
        }}
        onPointerCancel={() => {
          dragRef.current = null;
        }}
      >
        <defs>
          <filter id="beam3dGlow" x="-25%" y="-25%" width="150%" height="150%">
            <feGaussianBlur stdDeviation="2.0" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
        </defs>

        <rect x={0} y={0} width={viewW} height={viewH} fill="#080b10" />

        {/* Breadboard 3D thickness sides */}
        {[
          [0, 1],
          [1, 2],
          [2, 3],
          [3, 0],
        ].map(([i, j]) => (
          <polygon
            key={`side-${i}-${j}`}
            points={polyStr([topPts[i], topPts[j], botPts[j], botPts[i]])}
            fill="#111827"
            stroke="#1e293b"
            strokeWidth={0.9}
          />
        ))}

        {/* Breadboard anodized top surface */}
        <polygon points={polyStr(topPts)} fill="#0d1320" stroke="#334155" strokeWidth={1.3} />

        {/* M6 tapped hole dots */}
        {holes.map((h) => {
          const p = proj(h.x, h.y, 0);
          return <circle key={h.key} cx={p.sx} cy={p.sy} r={1.35} fill="#253349" />;
        })}

        {/* Reference Z-height axis indicator on front-left corner */}
        {(() => {
          const zOrigin = proj(-pad, -pad, 0);
          const zMaxGrid = Math.max(0, ...zPlanes);
          const zTop = proj(-pad, -pad, toVisZ(zMaxGrid) + 22);
          return (
            <g pointerEvents="none">
              <line x1={zOrigin.sx} y1={zOrigin.sy} x2={zTop.sx} y2={zTop.sy} stroke="#64748b" strokeDasharray="3 3" strokeWidth={1} />
              {zPlanes.map((zp) => {
                const tick = proj(-pad, -pad, toVisZ(zp));
                return (
                  <g key={`zaxis-${zp}`}>
                    <circle cx={tick.sx} cy={tick.sy} r={2.2} fill="#38bdf8" />
                    <text x={tick.sx - 6} y={tick.sy + 3} textAnchor="end" fill="#94a3b8" fontSize={9.5} fontFamily="var(--font-mono)">
                      {baseBeamZ + zp * 4} mm
                    </text>
                  </g>
                );
              })}
            </g>
          );
        })()}

        {/* 3D laser beam trajectories */}
        <g filter="url(#beam3dGlow)" pointerEvents="none">
          {projectedBeams.map(({ b, idx, p1, p2 }) => {
            const color = beamStrokeColor(b.pol_label);
            const width = Math.max(1.4, Math.min(3.4, 1.3 + b.intensity * 2.1));
            const isVerticalShift = (b.z1 ?? 0) !== (b.z2 ?? 0);
            return (
              <line
                key={`b3d-${idx}`}
                x1={p1.sx}
                y1={p1.sy}
                x2={p2.sx}
                y2={p2.sy}
                stroke={color}
                strokeWidth={width}
                strokeOpacity={Math.max(0.35, Math.min(1, 0.35 + b.intensity * 0.65))}
                strokeDasharray={isVerticalShift ? '5 2.5' : undefined}
                strokeLinecap="round"
              />
            );
          })}
        </g>

        {/* Stainless-steel posts + optical mount heads (depth-sorted) */}
        {sortedComps.map(({ comp, minZGrid, maxZGrid, pBase, pLow, pHigh }) => {
          const isSelected = comp.id === selectedId;
          const accent = componentAccent(comp.type);
          const spanPx = Math.abs(pHigh.sy - pLow.sy);
          const headH = Math.max(15, spanPx + 12);
          const headMidY = (pLow.sy + pHigh.sy) * 0.5;
          const headMidX = (pLow.sx + pHigh.sx) * 0.5;
          return (
            <g
              key={comp.id}
              style={{ cursor: 'pointer' }}
              onClick={(e) => {
                e.stopPropagation();
                onSelect(comp.id);
              }}
            >
              {/* M6 pedestal base foot */}
              <ellipse cx={pBase.sx} cy={pBase.sy} rx={5.2} ry={2.8} fill="#334155" stroke="#475569" strokeWidth={0.8} />
              {/* Vertical stainless steel optical post (Z = 0 -> optical head) */}
              <line
                x1={pBase.sx}
                y1={pBase.sy}
                x2={pLow.sx}
                y2={pLow.sy}
                stroke={isSelected ? '#f8fafc' : '#94a3b8'}
                strokeWidth={isSelected ? 2.6 : 1.9}
              />
              {/* Optical head prism/mount spanning all crossed Z heights */}
              <rect
                x={headMidX - 11}
                y={headMidY - headH * 0.5}
                width={22}
                height={headH}
                rx={3.5}
                fill="#0f172a"
                fillOpacity={0.92}
                stroke={isSelected ? '#f8fafc' : accent}
                strokeWidth={isSelected ? 2.1 : 1.4}
              />
              <text
                x={headMidX}
                y={headMidY + 3}
                textAnchor="middle"
                fill="#e2e8f0"
                fontSize={7.8}
                fontWeight={600}
                fontFamily="var(--font-mono)"
              >
                {comp.type}
              </text>
              <text
                x={headMidX}
                y={headMidY - headH * 0.5 - 4}
                textAnchor="middle"
                fill={isSelected ? '#f8fafc' : '#94a3b8'}
                fontSize={8}
                fontFamily="var(--font-mono)"
              >
                {comp.id}
                {minZGrid !== maxZGrid ? ` (Z${minZGrid}..${maxZGrid})` : comp.z ? ` (Z${comp.z})` : ''}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
};
