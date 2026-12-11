import { useEffect, useState } from 'react';
import { api } from '../api';
import type { ContinuousRayResult, RayPreset } from '../types';

const names: Record<RayPreset, string> = {
  fabry_perot: 'Fabry–Pérot 谐振腔',
  triangular_sagnac: '60° 三角 Sagnac 干涉仪',
  bowtie_ring: '蝴蝶结环形腔',
};

function Slider({ label, value, unit, min, max, step, change }: {
  label: string; value: number; unit: string; min: number; max: number; step: number;
  change: (v: number) => void;
}) {
  return <label>{label} <output>{value}{unit}</output>
    <input type="range" min={min} max={max} step={step} value={value}
      onChange={event => change(Number(event.target.value))} />
  </label>;
}

export function ContinuousRayPanel() {
  const [preset, setPreset] = useState<RayPreset>('fabry_perot');
  const [reflectivity, setReflectivity] = useState(.64);
  const [length, setLength] = useState(50);
  const [perimeter, setPerimeter] = useState(240);
  const [angle, setAngle] = useState(22.5);
  const [phase, setPhase] = useState(0);
  const [result, setResult] = useState<ContinuousRayResult | null>(null);
  const [error, setError] = useState('');
  const sagnac = preset === 'triangular_sagnac';
  useEffect(() => {
    const controller = new AbortController();
    setResult(null);
    setError('');
    const timer = window.setTimeout(async () => {
      const params: Record<string, number> = sagnac
        ? { hwp_angle_deg: angle, phase_shift_deg: phase }
        : { reflectivity, phase_detune_deg: phase, ...(preset === 'fabry_perot'
          ? { cavity_length_mm: length } : { perimeter_mm: perimeter }) };
      try {
        const response = await api.continuousRay(preset, params, controller.signal);
        if (!controller.signal.aborted) setResult(response);
      } catch (e) {
        if (!controller.signal.aborted) setError(String(e));
      }
    }, 100);
    return () => { clearTimeout(timer); controller.abort(); };
  }, [preset, reflectivity, length, perimeter, angle, phase, sagnac]);

  const image = result ? 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(result.svg) : undefined;
  return <section className="panel-surface" style={{ padding: 16 }}>
    <label>光路 <select value={preset} onChange={e => {
      const next = e.target.value as RayPreset;
      setPreset(next); setPhase(0); setReflectivity(next === 'bowtie_ring' ? .70 : .64);
    }}>{Object.entries(names).map(([key, name]) => <option key={key} value={key}>{name}</option>)}</select></label>
    <div style={{ display: 'flex', gap: 16, flexWrap: 'wrap', marginBlock: 16 }}>
      {sagnac ? <Slider label="半波片快轴" unit="°" min={0} max={90} step={.5} value={angle} change={setAngle} />
        : <><Slider label="镜面反射率" unit="" min={.05} max={.95} step={.01} value={reflectivity} change={setReflectivity} />
          {preset === 'fabry_perot'
            ? <Slider label="腔长" unit=" mm" min={10} max={250} step={1} value={length} change={setLength} />
            : <Slider label="环周长" unit=" mm" min={100} max={500} step={1} value={perimeter} change={setPerimeter} />}</>}
      <Slider label={sagnac ? '顺逆向相位差' : '往返失谐相位'} unit="°" min={0} max={360} step={1} value={phase} change={setPhase} />
    </div>
    {error && <p role="alert">{error}</p>}
    {!result && !error && <p role="status">正在计算光路…</p>}
    {result && <div style={{ display: 'grid', gap: 12 }}>
      <img src={image} alt={names[preset] + '毫米蓝图与探测器读数'} style={{ width: '100%', maxHeight: 360, objectFit: 'contain' }} />
      <div><a className="btn btn-sm" download={preset + '.svg'} href={image}>下载 1:1 SVG</a></div>
      <strong>{sagnac ? 'Sagnac 端口干涉' : 'Airy 共振透射'} · T {result.detectors.T.toFixed(5)} · R {result.detectors.R.toFixed(5)}
        {result.fsr_hz !== null && <> · FSR {(result.fsr_hz / 1e9).toFixed(3)} GHz</>}</strong>
      <svg viewBox="0 0 420 126" style={{ width: '100%', maxWidth: 740 }} role="img"
        aria-label="透射率随相位从 0° 到 360° 的变化">
        <path d="M 34 8 V 96 H 394" stroke="currentColor" fill="none" />
        <polyline fill="none" stroke="var(--accent, currentColor)" strokeWidth="2"
          points={result.phase_scan.map(p => (34+p.phase_deg) + ',' + (96-88*p.detectors.T)).join(' ')} />
        <circle cx={34+phase} cy={96-88*result.detectors.T} r="3" fill="currentColor" />
        <g fill="currentColor" fontSize="9">
          <text x="4" y="14">T = 1</text><text x="16" y="96">0</text><text x="34" y="112">0°</text>
          <text x="196" y="112">相位 180°</text><text x="376" y="112">360°</text>
        </g>
      </svg>
    </div>}
  </section>;
}
