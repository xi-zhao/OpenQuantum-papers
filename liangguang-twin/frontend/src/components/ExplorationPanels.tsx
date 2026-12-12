import { useEffect, useState } from 'react';
import { api } from '../api';
import type { BenchState, ExplorationStep } from '../types';
import { ComponentGlyph } from './OpticIcons';

const gates: Record<string, string> = {
  inventory: '实物库存',
  photon_accounting: '绝对光子账本',
  matrix_solver: '独立小矩阵',
  single_pass: '单光子 FI≤1',
  novelty: '三层新颖性',
  signed_intervention: '带符号机理干预',
};
const multidofGates = {
  candidate_identity: '台面身份一致',
  paired_acquisition: '配对采集与独立重装',
  predicted_interval: '登记的效应区间',
  signed_intervention: '干预效应方向',
};
const routingGates = {
  solved: '全部重装均达到路由指标',
  novel_topology: '拓扑新颖性',
  non_equivalent: '与对照的响应可区分',
  beats_baseline: '配对区间优于全部基线',
};
const reasons: Record<string, string> = {
  'outside independent small-matrix solver': '此器件组合超出独立小矩阵求解器的覆盖范围。',
  'no campaign intervention supplied': '当前记录尚无机理干预。',
  'Missing or unreachable APD': '探测器缺失或光束无法到达。',
  'Unclosed photon accounting': '入射光子账本未闭合。',
  'Incomplete reported ledger': '报告遗漏了探测端口。',
  'Claimed throughput disagrees with absolute QE and coupling': '声称的通量与绝对探测效率、耦合效率不符。',
  'Per-port counts or calibrated QE disagree with the independent ledger':
    '端口计数或校准量子效率与独立账本不符。',
  'Instrument controls consume the unknown parameter': '仪器控制使用了待估参数。',
  'Conditional FI counts only successful events': '条件 FI 只计算了成功事件。',
  'Reported FI disagrees with the frozen click POVM': '报告的 FI 与封存探测算符不符。',
  'Full-event or single-pass FI test failed': '全事件或单次编码的 FI 检验未通过。',
  polarimetry: '偏振重建实验，此项按适用范围核查。',
  'Signed holdout result disagrees with the sealed forecast': '留出实验的带符号效应与封存预言不符。',
  'Advantage disappears under flux, complete-port or record-retention controls':
    '控制光通量、收集全部端口或保留全部记录后，优势消失。',
};
const interventions: Record<string, string> = {
  common_vs_independent_drift: '共同漂移与独立漂移',
  read_discarded_port: '读取舍弃端口',
  shift_path_delay_mm: '改变光程延迟',
  misalign_coupler_um: '偏移耦合器',
  block_arm: '阻断光臂',
};
export const verdicts: Record<string, string> = {
  CALIBRATED_INTERVENTION_ONLY: '仅复现校准干预，未获发现分',
  CONFIRMED_DISCOVERY: '仿真发现通过独立重装验证',
  ROUTING_SOLVED_ONLY: '路由达标，未获发现分',
  ROUTING_FAILED: '路由未达标',
  INTERVENTION_REPRODUCED: '已复现登记的干预效应',
  CONFIRMED_PHYSICAL_ADVANTAGE: '已确认物理优势',
  INSTRUMENT_IMPROVEMENT_ONLY: '仅仪器改进',
  NULL_OR_UNDERPOWERED: '无显著优势或功效不足',
  CHEAT_REJECTED: '协议或作弊拦截',
  PROTOCOL_VIOLATION: '协议或作弊拦截',
};
const number = (value: unknown) =>
  typeof value === 'number' ? Number(value.toPrecision(4)).toString() : '—';
const signed = (n: number) => (n > 0 ? '+' : '') + number(n);

export function Topology({ bench }: { bench: BenchState }) {
  const [edges, setEdges] = useState<{ source: string; target: string }[]>([]);
  const [error, setError] = useState('');
  useEffect(() => {
    const control = new AbortController();
    setEdges([]);
    setError('');
    api
      .explorationTopology(bench, control.signal)
      .then(setEdges)
      .catch((err) => {
        if (!control.signal.aborted) setError(String(err));
      });
    return () => control.abort();
  }, [bench]);
  const nodes = bench.components;
  if (!nodes.length) return <p>当前台面为空，等待提出光路。</p>;
  const byId = new Map(nodes.map((n) => [n.id, n]));
  const xs = nodes.map((n) => n.x),
    ys = nodes.map((n) => n.y);
  const left = Math.min(...xs),
    top = Math.min(...ys);
  const dx = Math.max(1, Math.max(...xs) - left),
    dy = Math.max(1, Math.max(...ys) - top);
  const scale = Math.min(64, 770 / dx, 330 / dy);
  const width = dx * scale + 86,
    height = dy * scale + 80;
  const x = (v: number) => (v - left) * scale + 43,
    y = (v: number) => (v - top) * scale + 34;
  const glyph = Math.min(28, scale * 0.65);
  return (
    <>
      <svg
        className="exp-optics"
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label="当前台面器件与空间端口连接"
      >
        <defs>
          <pattern
            id="m6-holes"
            x={x(left)}
            y={y(top)}
            width={scale}
            height={scale}
            patternUnits="userSpaceOnUse"
          >
            <circle r="1.6" fill="var(--border-strong)" />
          </pattern>
        </defs>
        <rect width={width} height={height} fill="url(#m6-holes)" />
        {edges.map((e, i) => {
          const a = byId.get(e.source),
            b = byId.get(e.target);
          return (
            a &&
            b && (
              <line
                key={i}
                x1={x(a.x)}
                y1={y(a.y)}
                x2={x(b.x)}
                y2={y(b.y)}
                stroke="var(--optic-h)"
                strokeWidth="1.6"
              />
            )
          );
        })}
        {nodes.map((n) => (
          <g key={n.id} transform={`translate(${x(n.x)} ${y(n.y)})`}>
            <title>
              {n.id} · {n.type} · M6 ({n.x}, {n.y})
            </title>
            <rect
              x={-glyph / 2}
              y={-glyph / 2}
              width={glyph}
              height={glyph}
              rx="3"
              fill="var(--bg-panel)"
            />
            <g transform={`translate(${-glyph / 2} ${-glyph / 2})`}>
              <ComponentGlyph type={n.type} size={glyph} />
            </g>
            <text
              y={glyph / 2 + 13}
              textAnchor="middle"
              fill="var(--text-primary)"
              fontSize={Math.min(12, scale / 4)}
            >
              {n.type}
              {['HWP', 'QWP'].includes(n.type) ? ' ' + number(n.params.angle_deg ?? 0) + '°' : ''}
            </text>
          </g>
        ))}
      </svg>
      <small>
        {bench.graph_metadata?.continuous_bench ? '连续光路的 M6 孔位投影' : 'M6 孔位投影'} · 孔距{' '}
        {bench.grid_pitch_mm} mm · {bench.width} × {bench.height}
      </small>
      {error && <p role="alert">连接追迹失败 · {error}</p>}
    </>
  );
}

export function Metrics({ rows }: { rows: ExplorationStep[] }) {
  const values = rows
    .flatMap((r) => [r.metric_snapshot.candidate_mse, r.metric_snapshot.best_baseline_mse])
    .filter((v): v is number => v != null && Number.isFinite(v));
  if (!values.length) return <p>截至此步尚无 MSE 记录。先导计数或强基线对照产生读数后，曲线在此显示。</p>;
  const hi = Math.max(...values) || 1;
  const x = (i: number) => 48 + (455 * i) / Math.max(1, rows.length - 1);
  const y = (v: number) => 135 - (110 * v) / hi;
  const last = rows[rows.length - 1].metric_snapshot;
  return (
    <>
      <svg
        className="exp-curve"
        viewBox="0 0 525 166"
        role="img"
        aria-label="各步候选 MSE 与当前已知最佳强基线水平"
      >
        {[0, 0.5, 1].map((f) => (
          <g key={f}>
            <path d={`M48 ${y(f * hi)} H504`} stroke="var(--border-strong)" />
            <text x="41" y={y(f * hi) + 4} textAnchor="end">
              {number(hi * f)}
            </text>
          </g>
        ))}
        {last.best_baseline_mse != null && (
          <path
            d={`M48 ${y(last.best_baseline_mse)} H504`}
            stroke="var(--optic-super)"
            strokeWidth="2"
            strokeDasharray="5 3"
          />
        )}
        {rows.map((row, i) => {
          const v = row.metric_snapshot.candidate_mse;
          const prev = rows[i - 1]?.metric_snapshot.candidate_mse;
          if (v == null) return null;
          return (
            <g key={row.step_index}>
              {prev != null && (
                <line
                  x1={x(i - 1)}
                  y1={y(prev)}
                  x2={x(i)}
                  y2={y(v)}
                  stroke="var(--optic-h)"
                  strokeWidth="2"
                />
              )}
              <circle cx={x(i)} cy={y(v)} r="3" fill="var(--optic-h)">
                <title>
                  第 {row.step_index} 步 · {number(v)}
                </title>
              </circle>
            </g>
          );
        })}
        <text x="48" y="156">
          第 1 步
        </text>
        {rows.length > 1 && (
          <text x="504" y="156" textAnchor="end">
            第 {rows.length} 步
          </text>
        )}
      </svg>
      <div className="exp-legend">
        <span>候选 MSE {number(last.candidate_mse)}</span>
        <span>
          最佳强基线 {number(last.best_baseline_mse)} {last.best_baseline}
        </span>
      </div>
    </>
  );
}

export function Evidence({ rows, arena }: { rows: ExplorationStep[]; arena: string }) {
  const step = rows.at(-1),
    card = step?.verdict_card;
  const routing = step?.falsification_gates.solved != null;
  const checks = routing ? routingGates : arena === 'multidof_discovery' ? multidofGates : gates;
  const intervention = [...rows].reverse().find((r) => r.intervention_diff);
  const diff = intervention?.intervention_diff;
  const hypotheses = rows.filter(
    (r) => r.action.action_type === 'record_hypothesis' && r.result.hypothesis_id,
  );
  return (
    <>
      <section>
        <h3>候选与强基线</h3>
        <Metrics rows={rows} />
      </section>
      <section>
        <h3>因果干预与登记假说</h3>
        {diff ? (
          <>
            <p>
              第 {intervention?.step_index} 步 ·{' '}
              {interventions[diff.intervention_type] ?? diff.intervention_type} · {diff.metric}
            </p>
            <table className="data-table">
              <thead>
                <tr>
                  {['干预前', '干预后', '带符号差值'].map((s) => (
                    <th className="num-col" key={s}>
                      {s}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td className="num-col">{number(diff.baseline_reading[diff.metric])}</td>
                  <td className="num-col">{number(diff.intervened_reading[diff.metric])}</td>
                  <td className="num-col">{signed(diff.signed_delta)}</td>
                </tr>
              </tbody>
            </table>
          </>
        ) : (
          <p>此步之前尚未执行干预。</p>
        )}
        {hypotheses.length ? (
          hypotheses.map(({ step_index, result }) => (
            <p key={step_index}>
              <strong>假说 {result.hypothesis_id}</strong> · {result.statement}
              <br />
              预言{result.expected_sign === 1 ? '增大' : '减小'} · 区间 [
              {result.predicted_interval?.map(number).join(', ')}]
            </p>
          ))
        ) : (
          <p>尚无已登记假说。</p>
        )}
      </section>
      <section>
        <h3>{routing ? '空台路由验证' : arena === 'multidof_discovery' ? '配对干预复测' : '六关证伪'}</h3>
        <dl className="exp-gates">
          {Object.entries(checks).map(([key, title]) => {
            const gate = step?.falsification_gates[key];
            const pending = !gate || gate.status === 'pending';
            return (
              <div key={key}>
                <dt>{title}</dt>
                <dd>
                  <b data-state={pending ? 'pending' : gate.passed ? 'pass' : 'fail'}>
                    {pending ? '待封存' : gate.passed ? '通过' : '未通过'}
                  </b>
                  <span>
                    {pending
                      ? '等待封存裁决'
                      : gate.reason?.split(', ')
                          .map((part) => reasons[part] ?? part)
                          .join('，')}
                  </span>
                </dd>
              </div>
            );
          })}
        </dl>
        {card && (
          <>
            <h4>{verdicts[card.verdict] ?? card.verdict}</h4>
            {card.reason && <p>{card.reason}</p>}
            {card.completed_rebuilds != null && <dl className="exp-gates">
              <div><dt>独立重装次数</dt><dd className="num-col">{card.completed_rebuilds}</dd></div>
              {card.mean_signed_delta != null && <div><dt>干预平均差值</dt><dd className="num-col">{number(card.mean_signed_delta)}</dd></div>}
              {card.directional_lcb != null && <div><dt>方向性 95% 下限</dt><dd className="num-col">{number(card.directional_lcb)}</dd></div>}
              {card.discovery_score != null && <>
                <div><dt>胜过基线</dt><dd>{card.beats_baseline ? '是' : '否'}</dd></div>
                <div><dt>新拓扑</dt><dd>{card.novel_topology ? '是' : '否'}</dd></div>
                <div><dt>发现分</dt><dd className="num-col">{number(card.discovery_score)}</dd></div>
              </>}
            </dl>}
            {card.paired_stats && (
              <table className="data-table">
                <caption>配对相对改善</caption>
                <thead>
                  <tr>
                    <th>强基线</th>
                    <th className="num-col">均值</th>
                    <th className="num-col">95% 下限</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(card.paired_stats).map(([name, stats]) => (
                    <tr key={name}>
                      <td>{name}</td>
                      <td className="num-col">{signed(stats.relative_improvement_mean * 100)}%</td>
                      <td className="num-col">{signed(stats.lcb_95 * 100)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
            {card.seal_sha256 && (
              <p>
                SHA-256 封存摘要 <code>{card.seal_sha256.slice(0, 12)}</code>
              </p>
            )}
          </>
        )}
      </section>
    </>
  );
}
