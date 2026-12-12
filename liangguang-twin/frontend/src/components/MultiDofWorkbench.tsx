import { useEffect, useState } from 'react';
import { request } from '../api';
import type {
  AnalyzerCV,
  APDReadout,
  Capabilities,
  FeedForwardSummary,
  MultiReadout,
  NonGaussianCVReadout,
  NumberAnalysis,
  PresetInfo,
} from '../types';
import {
  FeedForwardPanel,
  GaussianPanel,
  Metric,
  MultiDofPanels,
  NonGaussianPanel,
  PhotonPanel,
} from './MultiDofPanels';

const engines: Record<string, [string, string]> = {
  pol: ['偏振', 'QuTiP 自旋张量'],
  spatial: ['空间路径（含 Z）', 'QuTiP 双轴条件位移'],
  oam: ['轨道角动量', 'LightPipes LG 模与 QuTiP 投影'],
  radial: ['径向模式', 'LightPipes LG 模反射'],
  time: ['时间箱', 'QuTiP 条件位移与 Bell 关联'],
  freq: ['频率箱', 'QuTiP 调制矩阵指数'],
  photon_number: ['光子数', 'Fock 求和与 Perceval SLOS'],
  cv_quadrature: ['连续变量', 'QuTiP Fock 正交分量'],
};

type Reply<T> = { data?: T; error?: string };
function usePhysics<T>(url: string, payload?: object | null): Reply<T> {
  const body = JSON.stringify(payload);
  const [reply, setReply] = useState<Reply<T>>({});
  useEffect(() => {
    setReply({});
    if (body === 'null') return;
    const controller = new AbortController();
    const timer = window.setTimeout(async () => {
      try {
        const data = await request<T>(url, {
          method: body ? 'POST' : 'GET',
          body,
          signal: controller.signal,
        });
        if (!controller.signal.aborted) setReply({ data });
      } catch (e) {
        if (!controller.signal.aborted) setReply({ error: String(e) });
      }
    }, 90);
    return () => {
      controller.abort();
      window.clearTimeout(timer);
    };
  }, [url, body]);
  return reply;
}

function Slider({
  label,
  unit = '',
  value,
  set,
  min,
  max,
  step,
}: {
  label: string;
  unit?: string;
  value: number;
  set: (v: number) => void;
  min: number;
  max: number;
  step: number;
}) {
  return (
    <label className="dof-slider">
      <span>{label}</span>
      <output>
        {value}
        {unit}
      </output>
      <input
        type="range"
        aria-label={label}
        value={value}
        min={min}
        max={max}
        step={step}
        onChange={(e) => set(e.target.valueAsNumber)}
      />
    </label>
  );
}

function Curve({ title, points, axis }: { title: string; points: [number, number][]; axis: string }) {
  if (!points.length) return null;
  const start = points[0][0],
    end = points[points.length - 1][0],
    top = Math.max(...points.map((p) => p[1]), 1);
  const x = (v: number) => 38 + (222 * (v - start)) / (end - start),
    y = (v: number) => 83 - (70 * v) / top;
  return (
    <figure className="dof-figure">
      <figcaption>{title}</figcaption>
      <svg viewBox="0 0 280 111" role="img" aria-label={title}>
        <path className="dof-axis" d="M38 10v73h224" />
        <text x="33" y="16" textAnchor="end">
          {Number(top.toPrecision(3))}
        </text>
        <text x="33" y="83" textAnchor="end">
          0
        </text>
        <text x="38" y="99">
          {start}
        </text>
        <text x="260" y="99" textAnchor="end">
          {end}
        </text>
        <text x="148" y="105" textAnchor="middle">
          {axis}
        </text>
        <polyline
          fill="none"
          stroke="var(--plot-ink)"
          strokeWidth="1.6"
          points={points.map(([a, b]) => x(a) + ',' + y(b)).join(' ')}
        />
        {points.map(([a, b]) => (
          <circle key={a} cx={x(a)} cy={y(b)} r="2.1" fill="var(--plot-ink)">
            <title>
              {a} · {b.toPrecision(5)}
            </title>
          </circle>
        ))}
      </svg>
    </figure>
  );
}

function CVExperiment() {
  const [squeeze, setSqueeze] = useState(6),
    [loss, setLoss] = useState(0),
    [phase, setPhase] = useState(0);
  const [mode, setMode] = useState('two_mode');
  const { data, error } = usePhysics<AnalyzerCV>('/api/physics/cv-gaussian', {
    squeezing_db: squeeze,
    loss_db: loss,
    lo_phase_deg: phase,
    squeeze_mode: mode,
    coherent_n: 1,
  });
  return (
    <article className="panel-surface dof-experiment">
      <h3>压缩与本振相位扫描</h3>
      <label className="dof-field">
        压缩模式
        <select
          className="select"
          aria-label="压缩模式"
          value={mode}
          onChange={(e) => setMode(e.target.value)}
        >
          <option value="two_mode">双模 EPR</option>
          <option value="single">单模压缩</option>
        </select>
      </label>
      <Slider label="压缩量" unit=" dB" min={0} max={15} step={0.1} value={squeeze} set={setSqueeze} />
      <Slider label="探测损耗" unit=" dB" min={0} max={15} step={0.1} value={loss} set={setLoss} />
      <Slider label="本振相位" unit="°" min={0} max={180} step={1} value={phase} set={setPhase} />
      {error && <p role="alert">{error}</p>}
      {data && (
        <>
          <Curve
            title={mode === 'single' ? '零拍方差（SNU）' : '双臂差分方差（SNU）'}
            axis="本振相位 (°)"
            points={data.lo_phase_sweep.map((v) => [v.lo_phase_deg, v.difference_variance ?? v.variance])}
          />
          {mode === 'two_mode' && <p>两臂 LO 同步旋转。完整重构交叉协方差还需独立扫描两臂相位。</p>}
          <GaussianPanel cv={data} references={{ '相干输入 n = 1': data.ideal_mzi_reference }} />
        </>
      )}
    </article>
  );
}

const pumps = [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];
function PumpCurve({ eff }: { eff: number }) {
  const [reply, setReply] = useState<Reply<[number, number][]>>({});
  useEffect(() => {
    const ctrl = new AbortController();
    setReply({});
    const timer = window.setTimeout(async () => {
      try {
        const points = await Promise.all(
          pumps.map(async (p) => {
            const r = await request<NumberAnalysis>('/api/physics/photon-number', {
              method: 'POST',
              signal: ctrl.signal,
              body: JSON.stringify({ source_kind: 'tmsv', param_value: p, detector_eff: eff }),
            });
            return [p, r.multipair_chsh_factor] as const;
          }),
        );
        if (!ctrl.signal.aborted) setReply({ data: points.flatMap(([p, v]) => (v == null ? [] : [[p, v]])) });
      } catch (e) {
        if (!ctrl.signal.aborted) setReply({ error: String(e) });
      }
    }, 150);
    return () => {
      ctrl.abort();
      clearTimeout(timer);
    };
  }, [eff]);
  return (
    <>
      {reply.error && <p role="alert">{reply.error}</p>}
      {reply.data && <Curve title="多对发射下的 CHSH 条纹可见度" axis="发射参数 p" points={reply.data} />}
    </>
  );
}

function NumberExperiment() {
  const [kind, setKind] = useState('tmsv'),
    [p, setP] = useState(0.05),
    [mu, setMu] = useState(0.5),
    [eff, setEff] = useState(0.65);
  const { data, error } = usePhysics<NumberAnalysis>('/api/physics/photon-number', {
    source_kind: kind,
    param_value: kind === 'tmsv' ? p : mu,
    detector_eff: eff,
    n_photons: 10,
  });
  return (
    <article className="panel-surface dof-experiment">
      <h3>光子数与高泵浦分析</h3>
      <label className="dof-field">
        光源
        <select className="select" aria-label="光源" value={kind} onChange={(e) => setKind(e.target.value)}>
          <option value="tmsv">SPDC 双模压缩真空</option>
          <option value="wcs">弱相干诱骗态</option>
        </select>
      </label>
      {kind === 'tmsv' ? (
        <Slider label="发射参数 p" min={0.01} max={0.95} step={0.01} value={p} set={setP} />
      ) : (
        <Slider label="平均光子数 μ" min={0.01} max={3} step={0.01} value={mu} set={setMu} />
      )}
      <Slider label="探测效率 η" min={0} max={1} step={0.01} value={eff} set={setEff} />
      {error && <p role="alert">{error}</p>}
      {kind === 'tmsv' && <PumpCurve eff={eff} />}
      {data && (
        <>
          <PhotonPanel stats={data} counts={data.pnrd_vs_threshold} label={kind.toUpperCase()} />
          {data.decoy && (
            <div className="section-block">
              <div className="section-title">真空 + 弱诱骗态（ν = μ/2）</div>
              <Metric label="信号增益 Qμ" value={data.decoy.Q_mu} />
              <Metric label="诱骗增益 Qν" value={data.decoy.Q_nu} />
              <Metric label="单光子产额下界" value={data.decoy.Y1_lower} />
            </div>
          )}
        </>
      )}
    </article>
  );
}

function NonGaussianCatExperiment() {
  const [operation, setOperation] = useState<'photon_subtraction' | 'photon_addition'>('photon_subtraction');
  const [squeezeDb, setSqueezeDb] = useState(4.78);
  const [tapR, setTapR] = useState(0.05);
  const [etaOut, setEtaOut] = useState(1.0);
  const [heraldK, setHeraldK] = useState(1);
  const [detMode, setDetMode] = useState<'pnrd' | 'threshold'>('pnrd');
  const { data, error } = usePhysics<NonGaussianCVReadout>('/api/physics/nongaussian-cv', {
    operation,
    input_kind: operation === 'photon_addition' ? 'coherent' : 'squeezed',
    squeezing_db: squeezeDb,
    tap_reflectivity: tapR,
    herald_photons: heraldK,
    detector_mode: detMode,
    eta_out: etaOut,
    coherent_alpha: 0.6,
    gain_g: 0.15,
  });
  return (
    <article className="panel-surface dof-experiment">
      <h3>非高斯光子减法 / 加法薛定谔猫态</h3>
      <label className="dof-field">
        非高斯操作
        <select
          className="select"
          aria-label="非高斯操作"
          value={operation}
          onChange={(e) => setOperation(e.target.value as 'photon_subtraction' | 'photon_addition')}
        >
          <option value="photon_subtraction">光子减法（弱分束 + 预报）</option>
          <option value="photon_addition">光子加法（弱参量增益）</option>
        </select>
      </label>
      <label className="dof-field">
        预报探测器与光子数
        <select
          className="select"
          aria-label="预报探测器"
          value={`${detMode}-${heraldK}`}
          onChange={(e) => {
            const [m, k] = e.target.value.split('-');
            setDetMode(m as 'pnrd' | 'threshold');
            setHeraldK(Number(k));
          }}
        >
          <option value="pnrd-1">PNRD k = 1（奇猫态）</option>
          <option value="pnrd-2">PNRD k = 2（偶猫态）</option>
          <option value="threshold-1">阈值 APD（含多光子混入）</option>
        </select>
      </label>
      {operation === 'photon_subtraction' && (
        <>
          <Slider label="OPO 压缩量" unit=" dB" min={1.0} max={9.0} step={0.1} value={squeezeDb} set={setSqueezeDb} />
          <Slider label="分束比 R" min={0.01} max={0.25} step={0.01} value={tapR} set={setTapR} />
        </>
      )}
      <Slider label="输出总传输效率 η_out（0.50 阈值）" min={0.2} max={1.0} step={0.02} value={etaOut} set={setEtaOut} />
      {error && <p role="alert">{error}</p>}
      {data && <NonGaussianPanel ng={data} />}
    </article>
  );
}

function FeedForwardExperiment() {
  const [protocol, setProtocol] = useState<'teleportation' | 'entanglement_swapping' | 'mbqc_cluster'>('teleportation');
  const [bufferNs, setBufferNs] = useState(75);
  const [latencyNs, setLatencyNs] = useState(50);
  const [switchEff, setSwitchEff] = useState(1.0);
  const [errProb, setErrProb] = useState(0.0);
  const { data, error } = usePhysics<FeedForwardSummary>('/api/physics/feedforward', {
    protocol,
    input_state: 'D',
    bell_state: 'phi_plus',
    mbqc_angles_deg: [30, 45, 60],
    electronic_latency_ns: latencyNs,
    fiber_buffer_delay_ns: bufferNs,
    switching_efficiency: switchEff,
    trigger_error_prob: errProb,
    enabled: true,
  });
  return (
    <article className="panel-surface dof-experiment">
      <h3>主动经典前馈与因果缓冲实验室</h3>
      <label className="dof-field">
        前馈协议
        <select
          className="select"
          aria-label="前馈协议"
          value={protocol}
          onChange={(e) => setProtocol(e.target.value as 'teleportation' | 'entanglement_swapping' | 'mbqc_cluster')}
        >
          <option value="teleportation">量子隐形传态（2-bit Pauli）</option>
          <option value="entanglement_swapping">四光子纠缠交换（无条件 Bell）</option>
          <option value="mbqc_cluster">4 比特线性簇态 MBQC（8 分支自适应）</option>
        </select>
      </label>
      <Slider label="光纤延迟缓冲" unit=" ns" min={0} max={150} step={5} value={bufferNs} set={setBufferNs} />
      <Slider label="电学响应延迟" unit=" ns" min={10} max={120} step={5} value={latencyNs} set={setLatencyNs} />
      <Slider label="普克尔盒切换效率" min={0} max={1} step={0.05} value={switchEff} set={setSwitchEff} />
      <Slider label="经典误触发概率" min={0} max={0.5} step={0.02} value={errProb} set={setErrProb} />
      {error && <p role="alert">{error}</p>}
      {data && <FeedForwardPanel ff={data} />}
    </article>
  );
}

interface Preview {
  active_dofs: string[];
  multidof: MultiReadout;
  apds: APDReadout[];
  total_detected_prob: number;
}
export function MultiDofWorkbench({
  presets,
  onLoad,
}: {
  presets: PresetInfo[];
  onLoad: (id: string) => void;
}) {
  const caps = usePhysics<Capabilities>('/api/dof/capabilities');
  const [selected, setSelected] = useState('');
  const row = caps.data?.dofs.find((d) => d.id === selected);
  const preview = usePhysics<Preview>('/api/physics/multidof', row?.example_request ?? null);
  return (
    <div className="dof-workbench">
      <section className="panel-surface dof-experiment">
        <h3>自由度、器件与交叉验证</h3>
        {caps.error && <p role="alert">{caps.error}</p>}
        <div className="dof-matrix-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th>自由度</th>
                <th>关键器件</th>
                <th>交叉对照</th>
                <th>示例</th>
              </tr>
            </thead>
            <tbody>
              {caps.data?.dofs.map((d) => (
                <tr key={d.id}>
                  <th>{engines[d.id]?.[0] ?? d.id}</th>
                  <td>{d.devices.join(' · ')}</td>
                  <td>{engines[d.id]?.[1]}</td>
                  <td>
                    <button
                      className="btn btn-sm"
                      aria-pressed={d.id === selected}
                      onClick={() => setSelected(d.id)}
                    >
                      查看读数
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {row && (
          <details key={row.id} open>
            <summary>{engines[row.id]?.[0]} · 示例仿真</summary>
            {preview.error && <p role="alert">{preview.error}</p>}
            {preview.data && (
              <>
                <Metric label="探测概率合计" value={preview.data.total_detected_prob} />
                <MultiDofPanels
                  tags={preview.data.active_dofs}
                  data={preview.data.multidof}
                  apd={preview.data.apds.reduce<APDReadout | undefined>(
                    (a, b) => (!a || b.exact_prob > a.exact_prob ? b : a),
                    undefined,
                  )}
                />
              </>
            )}
          </details>
        )}
        <h3>里程碑实验预设</h3>
        <div className="dof-presets">
          {caps.data?.presets.map((id) => (
            <div key={id}>
              <span>{presets.find((p) => p.id === id)?.name ?? id}</span>
              <button className="btn btn-sm" onClick={() => onLoad(id)}>
                载入主实验台
              </button>
            </div>
          ))}
        </div>
      </section>
      <div className="dof-analyzers">
        <NonGaussianCatExperiment />
        <FeedForwardExperiment />
        <CVExperiment />
        <NumberExperiment />
      </div>
    </div>
  );
}
