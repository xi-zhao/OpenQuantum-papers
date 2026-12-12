import { useState } from 'react';
import type {
  APDReadout,
  Ellipse,
  FeedForwardSummary,
  GaussianReadout,
  MultiReadout,
  NonGaussianCVReadout,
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
  feedforward: '主动前馈',
  nongaussian: '非高斯猫态',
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

function wignerColor(value: number, scale: number): string {
  const norm = Math.max(-1, Math.min(1, value / Math.max(scale, 1e-6)));
  if (norm < 0) {
    const t = Math.pow(-norm, 0.72);
    const r = Math.round(15 + t * 218);
    const g = Math.round(23 + t * 28);
    const b = Math.round(42 + t * 52);
    return `rgb(${r},${g},${b})`;
  }
  const t = Math.pow(norm, 0.72);
  const r = Math.round(15 + t * 40);
  const g = Math.round(23 + t * 176);
  const b = Math.round(42 + t * 190);
  return `rgb(${r},${g},${b})`;
}

export function WignerHeatmapSvg({ ng }: { ng: NonGaussianCVReadout }) {
  const grid = ng.wigner_grid;
  if (!grid || !grid.axis.length || !grid.values.length || ng.herald_event_defined === false) return null;
  const n = grid.axis.length;
  const plotSize = 176;
  const x0 = 36;
  const y0 = 10;
  const cell = plotSize / n;
  const limit = Math.max(Math.abs(ng.wigner_min ?? 0), Math.abs(ng.wigner_max ?? 0), 1 / (2 * Math.PI));
  const loAxis = grid.axis[0];
  const hiAxis = grid.axis[n - 1];
  const midX = x0 + plotSize / 2;
  const midY = y0 + plotSize / 2;
  const captionStatus = !ng.numerical_converged
    ? 'Fock 截断未收敛'
    : ng.wigner_is_nonclassical
      ? '检出非经典负核'
      : '当前分辨率未检出负值';
  return (
    <figure className="dof-figure wigner-figure">
      <figcaption>
        二维 Wigner 准概率分布 W(x, p) · {captionStatus}
      </figcaption>
      <svg viewBox="0 0 282 212" role="img" aria-label="二维 Wigner 分布热图">
        {grid.values.map((row, iy) => {
          const py = y0 + (n - 1 - iy) * cell;
          return row.map((val, ix) => (
            <rect
              key={`${ix}-${iy}`}
              x={x0 + ix * cell}
              y={py}
              width={cell + 0.35}
              height={cell + 0.35}
              fill={wignerColor(val, limit)}
            />
          ));
        })}
        <rect x={x0} y={y0} width={plotSize} height={plotSize} fill="none" stroke="var(--border-strong)" strokeWidth="0.9" />
        <line x1={x0} y1={midY} x2={x0 + plotSize} y2={midY} stroke="rgba(226,232,240,0.4)" strokeDasharray="2.5 2.5" strokeWidth="0.8" />
        <line x1={midX} y1={y0} x2={midX} y2={y0 + plotSize} stroke="rgba(226,232,240,0.4)" strokeDasharray="2.5 2.5" strokeWidth="0.8" />
        <circle cx={midX} cy={midY} r="2.6" fill="none" stroke="#f8fafc" strokeWidth="1.1">
          <title>W(0, 0) = {ng.wigner_origin != null ? ng.wigner_origin.toFixed(6) : '未定义'}</title>
        </circle>
        <text x={x0 - 4} y={y0 + 7} textAnchor="end">{hiAxis}</text>
        <text x={x0 - 4} y={midY + 3} textAnchor="end">0</text>
        <text x={x0 - 4} y={y0 + plotSize} textAnchor="end">{loAxis}</text>
        <text x={x0} y={y0 + plotSize + 13}>{loAxis}</text>
        <text x={midX} y={y0 + plotSize + 13} textAnchor="middle">x (SNU)</text>
        <text x={x0 + plotSize} y={y0 + plotSize + 13} textAnchor="end">{hiAxis}</text>
        <text x={11} y={midY} textAnchor="middle" transform={`rotate(-90 11 ${midY})`}>p (SNU)</text>
        <defs>
          <linearGradient id="wigner-scale-grad" x1="0" y1="1" x2="0" y2="0">
            <stop offset="0%" stopColor="rgb(233,51,94)" />
            <stop offset="50%" stopColor="rgb(15,23,42)" />
            <stop offset="100%" stopColor="rgb(55,199,232)" />
          </linearGradient>
        </defs>
        <rect x={222} y={y0} width={10} height={plotSize} fill="url(#wigner-scale-grad)" stroke="var(--border-subtle)" strokeWidth="0.7" />
        <text x={236} y={y0 + 7}>+{limit.toFixed(2)}</text>
        <text x={236} y={midY + 3}>0</text>
        <text x={236} y={y0 + plotSize}>−{limit.toFixed(2)}</text>
      </svg>
      <small>红核表示 W(x, p) &lt; 0 量子干涉负性，ħ = 2 约定下真空 W(0, 0) = +0.1592；非负分布不能推出经典性。</small>
    </figure>
  );
}

export function NonGaussianPanel({ ng }: { ng: NonGaussianCVReadout }) {
  const defined = ng.herald_event_defined !== false;
  const pillClass = !defined || !ng.numerical_converged ? 'pill warn' : ng.wigner_is_nonclassical ? 'pill ok' : 'pill warn';
  const pillLabel = !defined
    ? '无预报事件（P_herald = 0）'
    : !ng.numerical_converged
      ? `Fock 截断未收敛（N=${ng.fock_cutoff_used}）`
      : ng.wigner_is_nonclassical
        ? 'Wigner 负性确认'
        : '当前分辨率未检出负值';
  return (
    <section className="section-block">
      <div className="section-title">
        <span>非高斯猫态与 Wigner 负性</span>
        <span className={pillClass}>{pillLabel}</span>
      </div>
      {!ng.numerical_converged && (
        <p className="warn-note">
          截断警告：N = {ng.fock_cutoff_used} 尾概率 {ng.tail_probability.toExponential(2)} ≥ 1e-6，Wigner 负体积与保真度未收敛。
        </p>
      )}
      {ng.diagnostics && ng.diagnostics.length > 0 && (
        <ul className="note-list">
          {ng.diagnostics.map((d) => (
            <li key={d}>{d}</li>
          ))}
        </ul>
      )}
      <WignerHeatmapSvg ng={ng} />
      <Metric label="原点 W(0, 0)" value={ng.wigner_origin} />
      <Metric label="全局最小值 W_min" value={ng.wigner_min} />
      <Metric label="Wigner 负体积 δ_W" value={ng.wigner_negativity_volume} />
      <Metric label={`最优${ng.cat_parity === 'odd' ? '奇' : '偶'}猫态保真度`} value={ng.best_cat_fidelity} />
      <Metric label="最优猫态振幅 |α|" value={ng.best_cat_alpha} />
      <Metric label="预报概率 P_herald" value={ng.p_herald} />
      <Metric label={`Fock 截断 N=${ng.fock_cutoff_used} 尾概率`} value={ng.tail_probability} />
      <div className="ff-compare-grid">
        {(['pnrd', 'threshold'] as const).map((mode) => {
          const item = ng.pnrd_vs_threshold[mode];
          if (!item) return null;
          return (
            <div key={mode} className="metric-box">
              <span className="metric-k">{mode === 'pnrd' ? 'PNRD 数分辨' : '阈值 APD'}</span>
              <span className="metric-v">
                W(0,0) = {item.wigner_origin != null ? item.wigner_origin.toFixed(4) : '—'} · F = {item.best_cat_fidelity.toFixed(4)}
              </span>
            </div>
          );
        })}
      </div>
      <SpectrumPlot title="输出光子数分布 P(n)" axis="n" data={ng.fock_probs} />
    </section>
  );
}

export function FeedForwardPanel({ ff }: { ff: FeedForwardSummary }) {
  const ready = ff.bench_ready !== false;
  return (
    <section className="section-block">
      <div className="section-title">
        <span>主动经典前馈与因果时序</span>
        <span className={ready && ff.causal_on_time && ff.enabled ? 'pill ok' : 'pill warn'}>
          {!ready
            ? '光路不完整（协议门控未通过）'
            : !ff.enabled
              ? '前馈已关闭'
              : ff.causal_on_time
                ? '准时前馈（协议参照）'
                : '超延迟因果失效'}
        </span>
      </div>
      {ff.evaluation_scope === 'bench_gated_protocol' && (
        <small>理想协议量子仪器参照（受台面连通性与触发信号门控，非多光子干涉直算）。</small>
      )}
      {!ready && ff.bench_diagnostics && ff.bench_diagnostics.length > 0 && (
        <ul className="note-list">
          {ff.bench_diagnostics.map((d) => (
            <li key={d}>{d}</li>
          ))}
        </ul>
      )}
      <Metric label="光纤延迟缓冲" value={ff.fiber_buffer_delay_ns} unit=" ns" />
      <Metric label="电学响应总延迟" value={ff.electronic_latency_ns} unit=" ns" />
      <Metric label="因果时间余量" value={ff.timing_margin_ns} unit=" ns" />
      <Metric label="对应 SMF 光纤长度" value={ff.buffer_length_m} unit=" m" />
      <Metric label="前馈无条件保真度" value={ff.unconditional_fidelity} />
      <Metric label="无前馈基线保真度" value={ff.no_feedforward_fidelity} />
      {ff.cardinal_avg_fidelity != null && (
        <Metric label="六基态平均保真度（经典界 0.6667）" value={ff.cardinal_avg_fidelity} />
      )}
      {ff.unconditional_concurrence != null && (
        <Metric label="无条件 Concurrence（无前馈为 0）" value={ff.unconditional_concurrence} />
      )}
      <div className="dof-matrix-scroll">
        <table className="data-table ff-branch-table">
          <thead>
            <tr>
              <th>分支</th>
              <th>触发签名</th>
              <th>修正</th>
              <th className="num-col">概率</th>
              <th className="num-col">分支 F</th>
            </tr>
          </thead>
          <tbody>
            {ff.branches.map((b) => (
              <tr key={b.outcome_id}>
                <td>{b.outcome_id}</td>
                <td>{b.click_signature}</td>
                <td>{b.correction_label}</td>
                <td className="num-col">{b.probability.toFixed(3)}</td>
                <td className="num-col">{b.branch_fidelity.toFixed(4)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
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
      {data.nongaussian && <NonGaussianPanel ng={data.nongaussian} />}
      {data.feedforward && <FeedForwardPanel ff={data.feedforward} />}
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
