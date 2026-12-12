import { Bench3DView } from './Bench3DView';
import { ComponentGlyph } from './OpticIcons';
import React, { useRef, useState } from 'react';
import type {
  APDReadout,
  BeamSegment,
  BenchState,
  CanvasOverlays,
  ComponentSpec,
  ComponentType,
  ManufacturabilityReport,
  PlacedOptic,
} from '../types';

const CELL = 56;
const PAD_X = 34;
const PAD_Y = 28;

interface OpticalBenchCanvasProps {
  bench: BenchState;
  physicalOptics?: PlacedOptic[];
  schematicSvg?: string;
  onSetting?: (id: string) => void;
  settingsDisabled?: boolean;
  beams: BeamSegment[];
  apds: APDReadout[];
  selectedId: string | null;
  armedType: ComponentType | null;
  photonFlow: boolean;
  readOnly?: boolean;
  manufacturability?: ManufacturabilityReport | null;
  overlays?: CanvasOverlays;
  highlightIds?: Set<string> | null;
  onSelect: (id: string | null) => void;
  onPlaceAt: (type: ComponentType, x: number, y: number, z: number) => void;
  onMoveComponent: (id: string, x: number, y: number) => void;
  onHoverCell?: (cell: { x: number; y: number } | null) => void;
}

function beamColor(pol: BeamSegment['pol_label']): string {
  switch (pol) {
    case 'PUMP':
      return '#a855f7';
    case 'H':
      return '#38bdf8';
    case 'V':
      return '#fb7185';
    default:
      return '#fbbf24';
  }
}

function renderBenchSymbol(comp: ComponentSpec, apdReadout?: APDReadout, hardwareRole?: 'fixed' | 'adjustable') {
  const p = comp.params || {};
  switch (comp.type) {
    case 'PPKTP':
      return (
        <g>
          <rect x={-20} y={-13} width={40} height={26} rx={4} fill="#1f1232" stroke="#a855f7" strokeWidth={1.6} />
          <line x1={-10} y1={-12} x2={-10} y2={12} stroke="#c084fc" strokeWidth={1} opacity={0.65} />
          <line x1={0} y1={-12} x2={0} y2={12} stroke="#c084fc" strokeWidth={1} opacity={0.65} />
          <line x1={10} y1={-12} x2={10} y2={12} stroke="#c084fc" strokeWidth={1} opacity={0.65} />
          <text y={4} textAnchor="middle" fill="#e9d5ff" fontSize={8.5} fontWeight={700} fontFamily="var(--font-mono)">
            PPKTP
          </text>
        </g>
      );
    case 'DM': {
      const slash = String(p.orientation ?? '/') === '/';
      return (
        <g>
          <line
            x1={slash ? -14 : -14}
            y1={slash ? 14 : -14}
            x2={slash ? 14 : 14}
            y2={slash ? -14 : 14}
            stroke="#a855f7"
            strokeWidth={3}
            strokeLinecap="round"
          />
          <line
            x1={slash ? -11 : -11}
            y1={slash ? 14 : -11}
            x2={slash ? 14 : 11}
            y2={slash ? -11 : 14}
            stroke="#38bdf8"
            strokeWidth={1.2}
            strokeDasharray="2.5 2.5"
          />
          <text y={-17} textAnchor="middle" fill="#c084fc" fontSize={8} fontFamily="var(--font-mono)">
            DM
          </text>
        </g>
      );
    }
    case 'IF':
      return (
        <g>
          <rect x={-5} y={-17} width={10} height={34} rx={2} fill="rgba(52,211,153,0.18)" stroke="#34d399" strokeWidth={1.5} />
          <line x1={0} y1={-16} x2={0} y2={16} stroke="#6ee7b7" strokeWidth={0.9} opacity={0.7} />
          <text y={-20} textAnchor="middle" fill="#6ee7b7" fontSize={8} fontFamily="var(--font-mono)">
            IF
          </text>
        </g>
      );
    case 'BD': {
      const dir = Number(p.displacement_dir ?? 1);
      const pts = dir >= 0 ? '-14,-15 8,-15 14,15 -8,15' : '-8,-15 14,-15 8,15 -14,15';
      return (
        <g>
          <polygon points={pts} fill="rgba(56,189,248,0.12)" stroke="#38bdf8" strokeWidth={1.5} />
          <text y={3} textAnchor="middle" fill="#bae6fd" fontSize={8.5} fontWeight={600} fontFamily="var(--font-mono)">
            {p.walkoff_axis === 'V' ? 'V-BD' : 'BD' + (dir >= 0 ? '↓' : '↑')}
          </text>
        </g>
      );
    }
    case 'HWP': {
      const ang = Number(p.angle_deg ?? 0);
      return (
        <g>
          <rect x={-5} y={-18} width={10} height={36} rx={2} fill={hardwareRole === 'adjustable' ? '#c99235' : 'rgba(251,191,36,0.16)'} stroke="#fbbf24" strokeWidth={1.5} />
          <line x1={-8} y1={0} x2={8} y2={0} stroke="#fde68a" strokeWidth={1.3} transform={`rotate(${ang})`} />
          <text y={-21} textAnchor="middle" fill="#fde68a" fontSize={8} fontFamily="var(--font-mono)">
            {ang.toFixed(1)}°
          </text>
        </g>
      );
    }
    case 'QWP': {
      const ang = Number(p.angle_deg ?? 0);
      return (
        <g>
          <rect x={-4.5} y={-17} width={9} height={34} rx={2} fill={hardwareRole === 'adjustable' ? '#c99235' : 'rgba(251,146,60,0.16)'} stroke="#fb923c" strokeWidth={1.5} />
          <circle r={3.5} fill="none" stroke="#fed7aa" strokeWidth={1.1} />
          <text y={-20} textAnchor="middle" fill="#fdba74" fontSize={8} fontFamily="var(--font-mono)">
            Q {ang.toFixed(0)}°
          </text>
        </g>
      );
    }
    case 'PBS': {
      const slash = String(p.orientation ?? '/') === '/';
      return (
        <g>
          <rect x={-14} y={-14} width={28} height={28} rx={2.5} fill="rgba(96,165,250,0.13)" stroke="#60a5fa" strokeWidth={1.5} />
          <line
            x1={-13}
            y1={slash ? 13 : -13}
            x2={13}
            y2={slash ? -13 : 13}
            stroke="#93c5fd"
            strokeWidth={1.6}
          />
          <text y={-17} textAnchor="middle" fill="#93c5fd" fontSize={8} fontFamily="var(--font-mono)">
            PBS
          </text>
        </g>
      );
    }
    case 'BS': {
      const slash = String(p.orientation ?? '/') === '/';
      return (
        <g>
          <rect x={-14} y={-14} width={28} height={28} rx={2.5} fill="rgba(148,163,184,0.12)" stroke="#94a3b8" strokeWidth={1.5} />
          <line
            x1={-13}
            y1={slash ? 13 : -13}
            x2={13}
            y2={slash ? -13 : 13}
            stroke="#e2e8f0"
            strokeWidth={1.5}
            strokeDasharray="3 2.5"
          />
          <text y={-17} textAnchor="middle" fill="#cbd5e1" fontSize={8} fontFamily="var(--font-mono)">
            BS
          </text>
        </g>
      );
    }
    case 'MIRROR': {
      const slash = String(p.orientation ?? '/') === '/';
      return (
        <g>
          <line
            x1={-15}
            y1={slash ? 15 : -15}
            x2={15}
            y2={slash ? -15 : 15}
            stroke="#e2e8f0"
            strokeWidth={3.2}
            strokeLinecap="round"
          />
          <line
            x1={slash ? -11 : -15}
            y1={slash ? 16 : -11}
            x2={slash ? 16 : 11}
            y2={slash ? -11 : 15}
            stroke="#64748b"
            strokeWidth={1.4}
            strokeDasharray="2 2.5"
          />
          <text y={-18} textAnchor="middle" fill="#cbd5e1" fontSize={7.8} fontFamily="var(--font-mono)">
            M
          </text>
        </g>
      );
    }
    case 'LENS':
      return (
        <g>
          <path d="M0,-18 C6.5,-10 6.5,10 0,18 C-6.5,10 -6.5,-10 0,-18 Z" fill="rgba(56,189,248,0.14)" stroke="#38bdf8" strokeWidth={1.4} />
          <text y={-21} textAnchor="middle" fill="#7dd3fc" fontSize={7.8} fontFamily="var(--font-mono)">
            L
          </text>
        </g>
      );
    case 'FC':
      return (
        <g>
          <polygon points="-14,-10 5,-10 14,-5 14,5 5,10 -14,10" fill="rgba(148,163,184,0.16)" stroke="#94a3b8" strokeWidth={1.4} />
          <line x1={-5} y1={-10} x2={-5} y2={10} stroke="#64748b" strokeWidth={1.2} />
          <text y={-14} textAnchor="middle" fill="#94a3b8" fontSize={7.8} fontFamily="var(--font-mono)">
            FC
          </text>
        </g>
      );
    case 'SMF':
      return (
        <g>
          <rect x={-14} y={-11} width={28} height={22} rx={4} fill="rgba(250,204,21,0.08)" stroke="#eab308" strokeWidth={1.3} />
          <circle r={6.5} fill="none" stroke="#facc15" strokeWidth={1.4} />
          <text y={-15} textAnchor="middle" fill="#fde047" fontSize={7.8} fontFamily="var(--font-mono)">
            SMF
          </text>
        </g>
      );
    case 'APD': {
      const cts = apdReadout?.counts ?? 0;
      return (
        <g>
          <path d="M-14,-14 H2 A14,14 0 0,1 2,14 H-14 Z" fill="rgba(52,211,153,0.16)" stroke="#34d399" strokeWidth={1.6} />
          <line x1={-5} y1={-7} x2={-5} y2={7} stroke="#6ee7b7" strokeWidth={1.5} />
          <text
            y={-17}
            textAnchor="middle"
            fill="#6ee7b7"
            fontSize={8}
            fontWeight={600}
            fontFamily="var(--font-mono)"
            paintOrder="stroke"
            stroke="#080b10"
            strokeWidth={3}
          >
            {comp.label || comp.id}
          </text>
          <text
            y={23}
            textAnchor="middle"
            fill="#cbd5e1"
            fontSize={7.8}
            fontFamily="var(--font-mono)"
            paintOrder="stroke"
            stroke="#080b10"
            strokeWidth={3}
          >
            {cts.toLocaleString()}
          </text>
        </g>
      );
    }
    default:
      return <g><g transform="translate(-15 -15)"><ComponentGlyph type={comp.type} size={30}/></g>
        <text className="optic-caption" y={22}>{comp.type}</text></g>;
  }
}

export function OpticalBenchCanvas({
  bench, physicalOptics, schematicSvg, onSetting, settingsDisabled,
  beams,
  apds,
  selectedId,
  armedType,
  photonFlow,
  readOnly = false,
  manufacturability = null,
  overlays,
  highlightIds = null,
  onSelect,
  onPlaceAt,
  onMoveComponent,
  onHoverCell,
}: OpticalBenchCanvasProps) {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const [hoverCell, setHoverCell] = useState<{ x: number; y: number } | null>(null);
  const [draggingId, setDraggingId] = useState<string | null>(null);

  const [plane, setPlane] = useState<number | null>(null);
  const [paperMode, setPaperMode] = useState(false);
  const [view3D, setView3D] = useState(false);
  const paper = React.useMemo(() => {
    if (!schematicSvg || !paperMode) return null;
    const doc = new DOMParser().parseFromString(schematicSvg,'image/svg+xml');
    const root=doc.documentElement;
    return {
      width:Number(root.getAttribute('width')), height:Number(root.getAttribute('height')),
      url:'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(schematicSvg),
      modules:Array.from(doc.querySelectorAll('rect[data-module-id]')).map(el => ({
        id:el.getAttribute('data-module-id'), x:Number(el.getAttribute('x')),y:Number(el.getAttribute('y')),
        w:Number(el.getAttribute('width')), h:Number(el.getAttribute('height')),
      })),
    };
  }, [schematicSvg, paperMode]);
  const svgW = paper?.width || PAD_X * 2 + bench.width * CELL;
  const svgH = paper?.height || PAD_Y * 2 + bench.height * CELL;
  type View = {x: number; y: number; w: number; h: number};
  const [viewport, setViewport] = useState<View | null>(null);
  const pan = useRef<{x:number; y:number; view:View; scale:number} | null>(null);
  const view = viewport ?? {x:0, y:0, w:svgW, h:svgH};
  const protocol = bench.graph_metadata?.protocol;
  const zoom = (factor: number, px=view.x+view.w/2, py=view.y+view.h/2) => {
    const ratio = Math.max(0.08*svgW/view.w, Math.min(svgW/view.w, factor));
    setViewport({x:px+(view.x-px)*ratio,y:py+(view.y-py)*ratio,w:view.w*ratio,h:view.h*ratio});
  };
  React.useEffect(() => {
    const svg=svgRef.current;
    if (!svg) return;
    const wheel=(event: WheelEvent) => {
      const matrix=svg.getScreenCTM();
      if (!matrix) return;
      event.preventDefault();
      const p=new DOMPoint(event.clientX,event.clientY).matrixTransform(matrix.inverse());
      zoom(Math.exp(Math.sign(event.deltaY)*0.16),p.x,p.y);
    };
    svg.addEventListener('wheel',wheel,{passive:false});
    return () => svg.removeEventListener('wheel',wheel);
  }, [view.x,view.y,view.w,view.h,svgW]);
  React.useEffect(() => { setViewport(null); }, [svgW,svgH]);

  const cx = (gx: number) => PAD_X + gx * CELL + CELL / 2;
  const cy = (gy: number) => PAD_Y + gy * CELL + CELL / 2;

  const roles = new Map(physicalOptics?.flatMap(o => o.logical_node_ids.map(id => [id,o.hardware_role] as const)));
  const apdMap = new Map(apds.map((a) => [a.detector_id, a]));
  const exactCells = new Set(bench.components.filter(c => (c.z ?? 0) === plane).map(c => `${c.x},${c.y}`));
  const visibleComponents = bench.components.filter(c => {
    if (plane === null || (c.z ?? 0) === plane) return true;
    if (exactCells.has(`${c.x},${c.y}`)) return false;
    const levels = c.params.span_z_levels;
    return c.params.span_z === true || (Array.isArray(levels) && levels.includes(plane));
  });
  const compByCell = new Map(visibleComponents.map((c) => [`${c.x},${c.y}`, c]));
  const showBuildOrder = Boolean(overlays?.buildOrder && manufacturability);
  const showOpl = Boolean(overlays?.opl && manufacturability);
  const showTolerance = Boolean(overlays?.tolerance && manufacturability);
  const showFootprint = Boolean(overlays?.footprint && manufacturability);
  const hasStageFilter = Boolean(highlightIds && highlightIds.size > 0);

  const eventToGrid = (clientX: number, clientY: number): { x: number; y: number } | null => {
    const svg = svgRef.current;
    if (!svg || paper) return null;
    const matrix=svg.getScreenCTM();
    if (!matrix) return null;
    const {x:sx,y:sy}=new DOMPoint(clientX,clientY).matrixTransform(matrix.inverse());
    const gx = Math.floor((sx - PAD_X) / CELL);
    const gy = Math.floor((sy - PAD_Y) / CELL);
    if (gx < 0 || gx >= bench.width || gy < 0 || gy >= bench.height) return null;
    return { x: gx, y: gy };
  };

  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const cell = eventToGrid(e.clientX, e.clientY);
    setHoverCell(cell);
    onHoverCell?.(cell);
  };

  const handleMouseLeave = () => {
    setHoverCell(null);
    onHoverCell?.(null);
  };

  const handleMouseUp = (e: React.MouseEvent<SVGSVGElement>) => {
    if (!draggingId) return;
    const cell = eventToGrid(e.clientX, e.clientY);
    const comp = bench.components.find((c) => c.id === draggingId);
    setDraggingId(null);
    if (cell && comp && !comp.locked && (cell.x !== comp.x || cell.y !== comp.y)) {
      if (!bench.components.some(other => other.x === cell.x && other.y === cell.y && (other.z ?? 0) === (comp.z ?? 0))) {
        onMoveComponent(comp.id, cell.x, cell.y);
      }
    }
  };

  const handleDragOver = (e: React.DragEvent<SVGSVGElement>) => {
    if (readOnly) return;
    e.preventDefault();
    const cell = eventToGrid(e.clientX, e.clientY);
    setHoverCell(cell);
    onHoverCell?.(cell);
  };

  const handleDrop = (e: React.DragEvent<SVGSVGElement>) => {
    if (readOnly) return;
    e.preventDefault();
    const type = e.dataTransfer.getData('application/x-optic-type') as ComponentType;
    const cell = eventToGrid(e.clientX, e.clientY);
    if (type && cell && !compByCell.has(`${cell.x},${cell.y}`)) {
      onPlaceAt(type, cell.x, cell.y, plane ?? 0);
    }
  };

  const handleCellClick = (x: number, y: number) => {
    const existing = compByCell.get(`${x},${y}`);
    if (existing) {
      onSelect(existing.id);
      return;
    }
    if (!readOnly && armedType) {
      onPlaceAt(armedType, x, y, plane ?? 0);
    } else {
      onSelect(null);
    }
  };

  return (
    <div className="breadboard-frame">
      <div className="bench-view-controls">
        {!paper && <select className="select" aria-label="光路 Z 图层" value={plane ?? 'all'}
          onChange={e=>setPlane(e.target.value==='all'?null:Number(e.target.value))}>
          <option value="all">全部 Z 平面</option>
          {Array.from({length:17},(_,i)=>i-8).map(z=><option key={z} value={z}>{'Z'+(z>0?'+':'')+z}</option>)}
        </select>}
        <button className="btn btn-sm" onClick={() => setViewport(null)}>一屏全览</button>
        <button className="btn btn-sm" onClick={() => {
          const w=svgRef.current?.clientWidth || svgW;
          const h=svgRef.current?.clientHeight || svgH;
          setViewport({x:view.x+view.w/2-w/2,y:view.y+view.h/2-h/2,w,h});
        }}>100% 细节</button>
        {protocol?.modules?.length && schematicSvg ? <button className="btn btn-sm" aria-pressed={paperMode}
          onClick={() => {setView3D(false); setPaperMode(!paperMode); setViewport(null);}}>{paperMode ? '返回编辑' : '论文排布'}</button> : null}
        <button className="btn btn-sm" aria-pressed={view3D}
          onClick={() => {setPaperMode(false); setView3D(!view3D);}}>
          {view3D ? '返回 2D 编辑' : '3D 立体视图'}
        </button>
        <button className="btn btn-sm" aria-label="放大" onClick={() => zoom(.8)}>+</button>
        <button className="btn btn-sm" aria-label="缩小" onClick={() => zoom(1.25)}>−</button>
        {onSetting && Array.isArray(protocol?.settings) && protocol.settings.length > 0 &&
          <select className="select" aria-label="实验组态" disabled={settingsDisabled}
            value={protocol.active_setting ?? ''}
            onChange={event => onSetting(event.target.value)}>
            <option value="" disabled>基准设置</option>
            {protocol.settings.map(s => <option key={s.id} value={s.id}>{s.label}</option>)}
          </select>}
      </div>
      {view3D ? (
        <Bench3DView
          bench={bench}
          beams={beams}
          physicalOptics={physicalOptics}
          selectedId={selectedId}
          onSelect={onSelect}
        />
      ) : (
      <svg
        ref={svgRef}
        className="breadboard-svg"
        style={{aspectRatio: svgW / svgH, maxHeight: '68vh'}}
        viewBox={`${view.x} ${view.y} ${view.w} ${view.h}`}
        aria-description="滚轮缩放，中键或 Alt 加拖动平移"
        onPointerDownCapture={event => {
          if (event.button !== 1 && !event.altKey) return;
          event.preventDefault(); event.stopPropagation();
          const svg=event.currentTarget;
          pan.current={x:event.clientX,y:event.clientY,view,scale:svg.getScreenCTM()?.a || 1};
          svg.setPointerCapture(event.pointerId);
        }}
        onPointerMove={event => {
          const p=pan.current;
          if (p) setViewport({...p.view,x:p.view.x-(event.clientX-p.x)/p.scale,y:p.view.y-(event.clientY-p.y)/p.scale});
        }}
        onLostPointerCapture={() => { pan.current=null; }}
        onPointerUp={event => {
          if (pan.current) { pan.current=null; event.currentTarget.releasePointerCapture(event.pointerId); }
        }}
        onMouseMove={handleMouseMove}
        onMouseLeave={handleMouseLeave}
        onMouseUp={handleMouseUp}
        onDragOver={handleDragOver}
        onDrop={handleDrop}
        role="img"
        aria-label={paper ? '实验排布原理图' : `实验编辑网格 ${bench.width} × ${bench.height}`}
      >
        <defs>
          <filter id="beamGlow" x="-20%" y="-20%" width="140%" height="140%">
            <feGaussianBlur stdDeviation="2.2" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
        </defs>

        <g display={paper ? 'none' : undefined}>
        {/* Anodized breadboard plate */}
        <rect x={0} y={0} width={svgW} height={svgH} fill="#080b10" />
        <rect
          x={PAD_X - 4}
          y={PAD_Y - 4}
          width={bench.width * CELL + 8}
          height={bench.height * CELL + 8}
          rx={6}
          fill="#0c1018"
          stroke="#1f293b"
          strokeWidth={1.2}
        />

        {/* Coordinate axis ticks */}
        {Array.from({ length: bench.width }, (_, x) => (
          <text
            key={`col-${x}`}
            x={cx(x)}
            y={17}
            textAnchor="middle"
            fill="#4b5a73"
            fontSize={10}
            fontFamily="var(--font-mono)"
          >
            {x}
          </text>
        ))}
        {Array.from({ length: bench.height }, (_, y) => (
          <text
            key={`row-${y}`}
            x={16}
            y={cy(y) + 3.5}
            textAnchor="middle"
            fill="#4b5a73"
            fontSize={10}
            fontFamily="var(--font-mono)"
          >
            {y}
          </text>
        ))}

        {/* M6 tapped mounting hole matrix & interactive cell hit targets */}
        {Array.from({ length: bench.height }, (_, y) =>
          Array.from({ length: bench.width }, (_, x) => {
            const isHover = hoverCell?.x === x && hoverCell?.y === y;
            const occupied = compByCell.has(`${x},${y}`);
            return (
              <g key={`cell-${x}-${y}`} onClick={() => handleCellClick(x, y)} style={{ cursor: !readOnly && armedType && !occupied ? 'crosshair' : 'default' }}>
                <rect
                  x={PAD_X + x * CELL}
                  y={PAD_Y + y * CELL}
                  width={CELL}
                  height={CELL}
                  fill={isHover && !readOnly ? (armedType && !occupied ? 'rgba(59,130,246,0.14)' : 'rgba(255,255,255,0.03)') : 'transparent'}
                  stroke="#131a26"
                  strokeWidth={0.7}
                />
                {/* M6 tapped hole */}
                <circle cx={cx(x)} cy={cy(y)} r={2.1} fill="#1b2434" stroke="#06080c" strokeWidth={0.8} />
              </g>
            );
          })
        )}

        {Array.isArray(protocol?.modules) && protocol.modules.map(module => {
          const nodes=bench.components.filter(c => module.members?.includes(c.id));
          if (!nodes.length) return null;
          const x=Math.min(...nodes.map(c=>cx(c.x)))-26, y=Math.min(...nodes.map(c=>cy(c.y)))-35;
          const w=Math.max(...nodes.map(c=>cx(c.x)))-x+26,h=Math.max(...nodes.map(c=>cy(c.y)))-y+30;
          const focus=() => setViewport({x:x-30,y:y-30,w:w+60,h:h+60});
          return <g key={module.id} role="button" tabIndex={0} aria-label={`聚焦 ${module.label}`}
            onClick={focus} onKeyDown={e => { if (e.key==='Enter') focus(); }}>
            <rect x={x} y={y} width={w} height={h} fill="#8db6ae" fillOpacity=".05" pointerEvents="stroke"
              stroke="#80aaa2" strokeDasharray="6 4" />
            <text x={x+5} y={y+14} fill="#bfe3db" fontSize="13" style={{cursor:'zoom-in'}}>{module.label}</text>
          </g>;
        })}
        {physicalOptics?.filter(o=>o.type === 'BD' && o.logical_node_ids.length>1).map(o => {
          const parts=bench.components.filter(c=>o.logical_node_ids.includes(c.id));
          if (!parts.length) return null;
          const x=cx(parts[0].x)-23, y=Math.min(...parts.map(c=>cy(c.y))), end=Math.max(...parts.map(c=>cy(c.y)));
          return <g key={o.physical_id} pointerEvents="none"><path d={`M${x+4},${y} h-4 V${end} h4`} fill="none" stroke="#86bddd"/>
            <text x={x-2} y={(y+end)/2} textAnchor="end" fill="#bee3fb" fontSize={11}>{o.physical_id}</text></g>;
        })}
        {/* Coherent optical beams */}
        <g filter="url(#beamGlow)" pointerEvents="none">
          {beams.filter(b => plane === null || (b.z1 ?? 0) === plane || (b.z2 ?? 0) === plane).map((b, idx) => {
            const color = beamColor(b.pol_label);
            const width = Math.max(1.2, Math.min(4.8, 1.2 + Math.sqrt(Math.max(0, b.intensity)) * 3.4));
            const opacity = Math.max(0.24, Math.min(0.96, 0.25 + Math.sqrt(Math.max(0, b.intensity)) * 0.72));
            return (
              <g key={`beam-${idx}`}>
                {showFootprint && b.intensity > 0.01 && (
                  <line
                    x1={cx(b.x1)}
                    y1={cy(b.y1)}
                    x2={cx(b.x2)}
                    y2={cy(b.y2)}
                    stroke={color}
                    strokeWidth={Math.max(6, Math.min(18, (b.mode_waist_mm || 1.0) * 9))}
                    strokeOpacity={0.14}
                    strokeLinecap="round"
                  />
                )}
                <line
                  x1={cx(b.x1)}
                  y1={cy(b.y1)}
                  x2={cx(b.x2)}
                  y2={cy(b.y2)}
                  stroke={color}
                  strokeWidth={width}
                  strokeOpacity={opacity}
                  strokeLinecap="round"
                />
                {photonFlow && b.intensity > 0.015 && (
                  <line
                    x1={cx(b.x1)}
                    y1={cy(b.y1)}
                    x2={cx(b.x2)}
                    y2={cy(b.y2)}
                    stroke="#ffffff"
                    strokeWidth={Math.max(1.1, width * 0.45)}
                    strokeOpacity={0.75}
                    strokeLinecap="round"
                    className="beam-pulse"
                  />
                )}
              </g>
            );
          })}
        </g>

        {/* Overlay: OPL coherence mismatch arms & exact mirror shift callouts */}
        {showOpl && manufacturability && (
          <g pointerEvents="none">
            {manufacturability.opl.mismatched_segments.map((seg, idx) => (
              <line
                key={`opl-seg-${idx}`}
                x1={cx(seg.x1)}
                y1={cy(seg.y1)}
                x2={cx(seg.x2)}
                y2={cy(seg.y2)}
                stroke={seg.kind === 'geometry' ? '#ef4444' : '#f59e0b'}
                strokeWidth={5.2}
                strokeDasharray="6 4"
                strokeOpacity={0.85}
                strokeLinecap="round"
              />
            ))}
            {manufacturability.opl.detector_reports
              .filter((r) => !r.total_matched && r.target_mirror_id)
              .slice(0, 1)
              .map((r) => {
                const mirrorComp = bench.components.find((c) => c.id === r.target_mirror_id);
                if (!mirrorComp) return null;
                const mx = cx(mirrorComp.x);
                const my = cy(mirrorComp.y) - 30;
                const shiftMm = ((r.recommended_mirror_shift_um || 0) / 1000).toFixed(2);
                return (
                  <g key={`opl-tip-${r.detector_id}`} transform={`translate(${mx}, ${Math.max(24, my)})`}>
                    <rect
                      x={-68}
                      y={-12}
                      width={136}
                      height={20}
                      rx={4}
                      fill="rgba(127,29,29,0.92)"
                      stroke="#f87171"
                      strokeWidth={1.1}
                    />
                    <text
                      y={2}
                      textAnchor="middle"
                      fill="#fee2e2"
                      fontSize={9}
                      fontWeight={700}
                      fontFamily="var(--font-mono)"
                    >
                      推镜 +{shiftMm}mm (ΔOPL)
                    </text>
                  </g>
                );
              })}
          </g>
        )}

        {/* Placed optical components */}
        {visibleComponents.map((comp) => {
          const elevation = comp.z ?? 0;
          const vertical = comp.type === 'BD' && comp.params.walkoff_axis === 'V';
          const layer = (z: number) => 'Z' + (z > 0 ? '+' : '') + z;
          const badge = vertical ? layer(elevation) + '→' + layer(elevation + Number(comp.params.displacement_dir ?? 1)) : layer(elevation);
          const selected = comp.id === selectedId;
          const isDragging = comp.id === draggingId;
          const apdData = comp.type === 'APD' ? apdMap.get(comp.id) : undefined;
          const tolInfo = showTolerance ? manufacturability?.tolerance_hotspots[comp.id] : undefined;
          const mountFlag = showFootprint ? manufacturability?.mounts.component_flags[comp.id] : undefined;
          const envInfo = showFootprint ? manufacturability?.beam_envelopes[comp.id] : undefined;
          const buildOrd = showBuildOrder ? manufacturability?.build_order_map[comp.id] : undefined;
          const stageDimmed = hasStageFilter && !highlightIds?.has(comp.id);
          const stageActive = hasStageFilter && highlightIds?.has(comp.id);

          return (
            <g
              key={comp.id}
              role="button"
              tabIndex={0}
              aria-label={comp.type + ' · ' + comp.id + ' · ' + layer(elevation)}
              onKeyDown={e => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault();
                  onSelect(comp.id);
                }
              }}
              transform={`translate(${cx(comp.x)}, ${cy(comp.y)})`}
              style={{ cursor: readOnly ? 'pointer' : comp.locked ? 'pointer' : 'grab' }}
              opacity={isDragging ? 0.5 : stageDimmed ? 0.24 : 1}
              onMouseDown={(e) => {
                e.stopPropagation();
                onSelect(comp.id);
                if (!readOnly && !comp.locked) {
                  setDraggingId(comp.id);
                }
              }}
              onClick={(e) => {
                e.stopPropagation();
                onSelect(comp.id);
              }}
            >
              {/* Physical 25 mm mount footprint & collision / aperture clipping overlay */}
              {showFootprint && (
                <g pointerEvents="none">
                  <rect
                    x={-24}
                    y={-24}
                    width={48}
                    height={48}
                    rx={5}
                    fill={
                      mountFlag === 'collision'
                        ? 'rgba(239,68,68,0.16)'
                        : mountFlag === 'tight'
                        ? 'rgba(245,158,11,0.10)'
                        : 'rgba(148,163,184,0.04)'
                    }
                    stroke={
                      mountFlag === 'collision'
                        ? '#ef4444'
                        : mountFlag === 'tight'
                        ? '#f59e0b'
                        : '#334155'
                    }
                    strokeWidth={mountFlag === 'collision' ? 1.7 : 0.9}
                    strokeDasharray={mountFlag ? '3 2' : undefined}
                  />
                  {envInfo?.clipping_risk && (
                    <text
                      y={27}
                      textAnchor="middle"
                      fill="#f87171"
                      fontSize={7.5}
                      fontWeight={700}
                      fontFamily="var(--font-mono)"
                    >
                      口径截断 w={envInfo.wx_mm.toFixed(1)}mm
                    </text>
                  )}
                </g>
              )}

              {/* Tolerance hotspot halo */}
              {tolInfo && tolInfo.level !== 'relaxed' && (
                <g pointerEvents="none">
                  <circle
                    r={23}
                    fill={tolInfo.level === 'critical' ? 'rgba(239,68,68,0.12)' : 'rgba(245,158,11,0.08)'}
                    stroke={tolInfo.level === 'critical' ? '#f87171' : '#fbbf24'}
                    strokeWidth={tolInfo.level === 'critical' ? 1.6 : 1.2}
                    strokeDasharray="3 2"
                  />
                  <text
                    y={26}
                    textAnchor="middle"
                    fill={tolInfo.level === 'critical' ? '#fca5a5' : '#fde68a'}
                    fontSize={7.6}
                    fontWeight={700}
                    fontFamily="var(--font-mono)"
                    paintOrder="stroke"
                    stroke="#080b10"
                    strokeWidth={2.5}
                  >
                    {tolInfo.tolerance_label}
                  </text>
                </g>
              )}

              {/* Active Assembly Stage highlight ring */}
              {stageActive && (
                <rect
                  x={-25}
                  y={-25}
                  width={50}
                  height={50}
                  rx={6}
                  fill="rgba(52,211,153,0.10)"
                  stroke="#34d399"
                  strokeWidth={1.6}
                />
              )}

              {selected && (
                <rect
                  x={-24}
                  y={-24}
                  width={48}
                  height={48}
                  rx={6}
                  fill="rgba(56,189,248,0.08)"
                  stroke="#38bdf8"
                  strokeWidth={1.4}
                  strokeDasharray="3 2"
                />
              )}
              {renderBenchSymbol(comp, apdData, roles.get(comp.id) ?? protocol?.hardware_roles?.[String(comp.params.physical_id ?? comp.id)])}

              {(elevation !== 0 || vertical) && <g transform="translate(12 -22)" className="plane-badge">
                <rect x={-3} y={-9} width={badge.length * 5.8 + 7} height={13} rx={2}/>
                <text>{badge}</text>
              </g>}

              {/* Step-by-step build order number badge */}
              {buildOrd !== undefined && (
                <g transform="translate(18, 17)" pointerEvents="none">
                  <circle r={7.6} fill="#38bdf8" stroke="#080b10" strokeWidth={1.2} />
                  <text
                    y={2.8}
                    textAnchor="middle"
                    fill="#080b10"
                    fontSize={8.2}
                    fontWeight={800}
                    fontFamily="var(--font-mono)"
                  >
                    {buildOrd}
                  </text>
                </g>
              )}

              {comp.locked && buildOrd === undefined && (
                <g transform="translate(16, 15)">
                  <circle r={6.2} fill="#111620" stroke="#475569" strokeWidth={1} />
                  <rect x={-2.8} y={-0.8} width={5.6} height={4} rx={0.8} fill="#94a3b8" />
                  <path d="M-1.7,-0.8 V-2.3 A1.7,1.7 0 0,1 1.7,-2.3 V-0.8" fill="none" stroke="#94a3b8" strokeWidth={1} />
                </g>
              )}
            </g>
          );
        })}

        {/* Drag preview ghost */}
        {draggingId && hoverCell && (
          <rect
            x={PAD_X + hoverCell.x * CELL + 4}
            y={PAD_Y + hoverCell.y * CELL + 4}
            width={CELL - 8}
            height={CELL - 8}
            rx={6}
            fill="rgba(56,189,248,0.16)"
            stroke="#38bdf8"
            strokeWidth={1.5}
            pointerEvents="none"
          />
        )}
        </g>
        {paper && <>
          <image width={paper.width} height={paper.height} href={paper.url} />
          {paper.modules.map(m => {
            const focus = () => setViewport({x:m.x-10,y:m.y-10,w:m.w+20,h:m.h+20});
            return <rect key={m.id} role="button" tabIndex={0} aria-label={`聚焦 ${protocol?.modules?.find(mod => mod.id===m.id)?.label}`}
              x={m.x} y={m.y} width={m.w} height={m.h} fill="transparent" style={{cursor:'zoom-in'}}
              onClick={focus} onKeyDown={e => { if (e.key==='Enter') focus(); }} />;
          })}
        </>}
      </svg>
      )}
    </div>
  );
}
