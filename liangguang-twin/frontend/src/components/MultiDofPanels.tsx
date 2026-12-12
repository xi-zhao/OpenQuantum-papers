import { useState } from 'react';
import type {
  APDReadout,
  Ellipse,
  GaussianReadout,
  MultiReadout,
  NumberCounts,
  PhotonStats,
  Qfi,
  Spectrum,
} from '../types';

const labels: Record<string, string> = {
  pol: '偏振',
  path_3d: '3D路径',
  oam: 'OAM',
  radial: '径向',
  time: '时间箱',
  freq: '频率箱',
  photon_number: '光子数',
  cv_quadrature: '连续变量',
};

export function DofPills({ tags, entangled = [] }: { tags: string[]; entangled?: string[] }) {
  const active = tags.map((t) => labels[t]).filter(Boolean);
  if (entangled.length > 1) active.push('超纠缠');
  return (
    <div aria-label="活跃自由度" className="dof-pills">
      {active.map((t) => (
        <span className="pill" key={t}>
          {t}
        </span>
      ))}
    </div>
  );
}

export function Metric({ label, value, unit = '' }: { label: string; value?: number | null; unit?: string }) {
  return (
    <div className="dof-metric">
      <span>{label}</span>
      <output>
        {value == null ? '—' : value.toLocaleString('zh-CN', { maximumSignificantDigits: 5 })}
        {unit}
      </output>
    </div>
  );
}

/** Integer mode indices, including empty bins within the displayed interval. */
export function SpectrumPlot({
  title,
  data,
  axis,
  symmetric,
}: {
  title: string;
  data: Spectrum;
  axis: string;
  symmetric?: boolean;
}) {
  const keys = Object.keys(data)
    .map(Number)
    .sort((a, b) => a - b);
  if (!keys.length) return null;
  const radius = Math.max(Math.abs(keys[0]), Math.abs(keys[keys.length - 1]));
  const lo = symmetric ? -radius : keys[0];
  const hi = symmetric ? radius : keys[keys.length - 1];
  const bins = hi - lo < 100 ? Array.from({ length: hi - lo + 1 }, (_, i) => lo + i) : keys;
  const peak = Math.max(...Object.values(data), 1e-9);
  const width = 230 / bins.length;
  return (
    <figure className="dof-figure">
      <figcaption>{title}</figcaption>
      <svg role="img" aria-label={title} viewBox="0 0 285 100">
        <text x="39" y="13" textAnchor="end">
          {Number(peak.toPrecision(3))}
        </text>
        <text x="39" y="70" textAnchor="end">
          0
        </text>
        <path className="dof-axis" d="M43 10V70h232" />
        {bins.map((bin, i) => {
          const value = data[bin] ?? 0,
            h = (value / peak) * 57,
            x = 45 + i * width;
          return (
            <g key={bin}>
              <title>
                {axis} = {bin} · {value.toPrecision(5)}
              </title>
              <rect x={x + width * 0.14} y={70 - h} width={width * 0.72} height={h} fill="var(--plot-ink)" />
              {(i % Math.ceil(bins.length / 10) === 0 || i === bins.length - 1) && (
                <text x={x + width / 2} y="84" textAnchor="middle">
                  {bin}
                </text>
              )}
            </g>
          );
        })}
        <text x="275" y="97" textAnchor="end">
          {axis}
        </text>
      </svg>
    </figure>
  );
}

function PhaseSpace({ ellipse: e, label }: { ellipse: Ellipse; label: string }) {
  const extent = Math.max(1, Math.abs(e.center_x) + e.semi_a, Math.abs(e.center_p) + e.semi_a) * 1.13;
  const scale = 54 / extent;
  return (
    <figure className="dof-figure">
      <figcaption>{label} · Wigner 相空间</figcaption>
      <svg role="img" aria-label={label + ' 单模 Wigner 一倍标准差等高线'} viewBox="0 0 230 132">
        <path className="dof-axis" d="M50 64h130M115 5v120" />
        <text x="181" y="62">
          x
        </text>
        <text x="121" y="13">
          p
        </text>
        <g transform={'translate(115 64) scale(' + scale + ' ' + -scale + ')'}>
          <circle
            r="1"
            fill="none"
            stroke="#94a3b8"
            strokeDasharray="3 3"
            vectorEffect="non-scaling-stroke"
          />
          <ellipse
            cx="0"
            cy="0"
            rx={e.semi_a}
            ry={e.semi_b}
            transform={'translate(' + e.center_x + ' ' + e.center_p + ') rotate(' + e.angle_deg + ')'}
            fill="var(--plot-wash)"
            stroke="var(--plot-ink)"
            strokeWidth="1.6"
            vectorEffect="non-scaling-stroke"
          />
        </g>
      </svg>
      <small>实线为单模边缘态，虚线为真空噪声（1 SNU）。</small>
    </figure>
  );
}

export function GaussianPanel({
  cv,
  references = {},
}: {
  cv: GaussianReadout;
  references?: Record<string, Qfi>;
}) {
  const epr = cv.epr;
  return (
    <section className="section-block">
      <div className="section-title">平衡零拍与协方差</div>
      {Object.entries(cv.detectors).map(([id, d]) => (
        <div key={id}>
          <PhaseSpace ellipse={d.wigner_ellipse} label={id} />
          <Metric label={id + ' · 零拍方差'} value={d.variance_db} unit=" dB" />
          <Metric label="正交分量均值" value={d.mean} />
        </div>
      ))}
      {epr && (
        <>
          <p>模型预测 · 真空 1 SNU，判据阈值 2 · 实测待录入</p>
          <Metric label="实验室固定系 Duan–Simon" value={epr.duan_simon_normalized} />
          <Metric label="当前 LO 旋转系见证 (epr_at_lo)" value={cv.epr_at_lo?.duan_simon_normalized} />
          <Metric label="Reid 条件方差积（阈值 1）" value={epr.reid_product} />
          <Metric label="对数负性 Eₙ" value={epr.log_negativity} />
        </>
      )}
      {Object.entries(cv.differential_phase_qfi).map(([k, v]) => (
        <Metric key={k} label={k + ' · 差分相位 QFI / SQL'} value={v.sql ? v.qfi / v.sql : null} />
      ))}
      {Object.entries(references).map(([k, v]) => (
        <Metric key={k} label={k + ' · 理想 MZI 参考 QFI / SQL'} value={v.sql ? v.qfi / v.sql : null} />
      ))}
    </section>
  );
}

export function PhotonPanel({
  stats,
  counts,
  label,
}: {
  stats: PhotonStats;
  counts?: NumberCounts;
  label: string;
}) {
  return (
    <section className="section-block">
      <div className="section-title">{label} · 光子数统计</div>
      {counts && (
        <>
          <SpectrumPlot title="数分辨探测 P(n)" axis="n" data={counts.photon_number_probs} />
          <Metric label="阈值点击概率 / 脉冲" value={counts.threshold_click} />
          <Metric label="截断尾概率" value={counts.tail_probability} />
        </>
      )}
      <Metric label="单臂 g⁽²⁾(0)" value={stats.g2_zero} />
      {stats.g2_heralded != null && <Metric label="预报 g⁽²⁾(0)" value={stats.g2_heralded} />}
      {stats.polarization_spdc && (
        <>
          <Metric label="多对发射可见度" value={stats.multipair_chsh_factor} />
          <Metric label="阈值符合 CHSH S" value={stats.polarization_spdc.threshold_chsh} />
        </>
      )}
    </section>
  );
}

function TimeDifference({ data }: { data: MultiReadout }) {
  const [jitter, setJitter] = useState(false);
  const spread: Spectrum = {};
  for (const pair of data.time_tagger ?? []) {
    for (const [bin, mass] of Object.entries(pair.jittered_delta_t_probs)) {
      spread[bin] = (spread[bin] ?? 0) + mass;
    }
  }
  const available = Object.keys(spread).length > 0;
  const ideal = '理想时间箱 (Δt)';
  const jittered = '含探测器抖动 (Jittered Δt)';
  const showSpread = available && jitter;
  return (
    <section className="section-block">
      <label className="dof-field">时差模型
        <select className="select" value={showSpread ? 'jitter' : 'ideal'}
          onChange={event => setJitter(event.target.value === 'jitter')}>
          <option value="ideal">{ideal}</option>
          <option value="jitter" disabled={!available}>{jittered}</option>
        </select>
      </label>
      <SpectrumPlot title={showSpread ? jittered : ideal} axis="Δt" data={showSpread ? spread : data.delta_t_probs ?? {}} />
      <p>每发射对的模型概率 · Franson 零时差可含同早和同晚，双端中央门按组态选择。实测待录入。</p>
    </section>
  );
}

export function MultiDofPanels({
  data,
  tags,
  apd,
  pnrd = false,
}: {
  data: MultiReadout;
  tags: string[];
  apd?: APDReadout | null;
  pnrd?: boolean;
}) {
  const hist = data.delta_t_probs;
  const counts = pnrd && !data.photon_number ? apd?.photon_number_probs : undefined;
  const bins = Object.entries(counts ?? {});
  const mean = bins.reduce((s, [n, p]) => s + Number(n) * p, 0);
  const factorial = bins.reduce((s, [n, p]) => s + Number(n) * (Number(n) - 1) * p, 0);
  return (
    <div className="multi-readouts">
      {data.cv && <GaussianPanel cv={data.cv} references={data.cv.ideal_mzi_reference} />}
      {apd && (
        <section aria-label={apd.detector_id + ' 模态读数'}>
          {(
            [
              ['time', 'time_bin_probs', '到达时间分布', 'tₖ'],
              ['oam', 'oam_probs', 'OAM 模态谱', 'ℓ'],
              ['radial', 'radial_p_probs', '径向模态谱', 'p'],
              ['freq', 'freq_bin_probs', '频率箱谱', 'ωₖ'],
            ] as const
          ).map(
            ([tag, key, title, axis]) =>
              tags.includes(tag) &&
              apd[key] && (
                <SpectrumPlot
                  key={key}
                  title={apd.detector_id + ' · ' + title}
                  data={apd[key]}
                  axis={axis}
                  symmetric={tag === 'oam'}
                />
              ),
          )}
        </section>
      )}
      {hist && <TimeDifference data={data} />}
      {data.qfp && (
        <div className="dof-pills">
          <span className="pill">QFP 保真度 {data.qfp.gate_fidelity.toFixed(4)}</span>
          <span className="pill">子空间成功率 {(100 * data.qfp.success_probability).toFixed(2)}%</span>
        </div>
      )}
      {counts && bins.length > 0 && (
        <section className="section-block">
          <SpectrumPlot title={apd?.detector_id + ' · 数分辨探测 P(n)'} axis="n" data={counts} />
          <Metric label="阈值点击概率 / 脉冲" value={1 - (counts[0] ?? 0)} />
          <Metric label="探测端 g⁽²⁾(0)" value={mean > 0 ? factorial / (mean * mean) : null} />
        </section>
      )}
      {data.photon_number && (
        <PhotonPanel
          stats={data.photon_number}
          counts={(apd && data.photon_number.pnrd_vs_threshold[apd.detector_id]) || undefined}
          label={apd?.detector_id ?? '光源'}
        />
      )}
    </div>
  );
}
