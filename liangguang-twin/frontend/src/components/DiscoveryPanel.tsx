import { useEffect, useState } from 'react';
import { api } from '../api';
import type { DiscoverySummary } from '../types';

const phaseTrack = 'track2a_correlated_drift_phase_sensing';
const names: Record<string, string> = {
  track1_drift_4port_polarimetry: 'Track 1 · 四端口抗漂移偏振重建',
  [phaseTrack]: 'Track 2A · 相关漂移相位估计',
};
const mse = (value: number | null) => value?.toPrecision(5) ?? '—';

export function DiscoveryPanel() {
  const [summary, setSummary] = useState<DiscoverySummary | null>(null);
  const [gates, setGates] = useState<string[]>([]);
  const [seed, setSeed] = useState<number>();
  const [error, setError] = useState('');
  useEffect(() => {
    let active = true;
    api.getDiscoverySummary().then(result => { if (active) setSummary(result); })
      .catch(err => { if (active) setError(String(err)); });
    api.getDiscoveryTracks().then(result => { if (active) setGates(result.phase2_gates); })
      .catch(err => { if (active) setError(String(err)); });
    return () => { active = false; };
  }, []);

  const phaseRuns = summary?.campaigns.filter(run => run.task_id === phaseTrack) ?? [];
  const selected = phaseRuns.find(run => run.seed === seed) ?? phaseRuns[0];
  return <section className="panel-surface discovery-panel" aria-labelledby="discovery-title">
    <h2 id="discovery-title">自主发现{summary && (summary.source === 'frozen' ? ' · 发行版冻结演练' : ' · 最近一次演练')}</h2>
    <p><strong>离线盲演练（假设库存 + 合成漂移）· 台面适配、真实优势与新物理均待合作台实测</strong></p>
    {error && <p role="alert">{error}</p>}
    {!summary && !error && <p role="status">正在读取演练结果…</p>}
    {summary && <div className="discovery-scroll"><table className="data-table" aria-label="赛道留出结果">
      <thead><tr><th>赛道</th><th className="num-col">种子</th><th className="num-col">候选留出 MSE</th>
        <th className="num-col">最佳强基线 MSE</th><th className="num-col">评估 / 其中裁剪</th>
        <th>带符号预言</th><th>停止原因</th></tr></thead>
      <tbody>{summary.campaigns.map(run => <tr key={run.task_id + run.seed}>
        <th scope="row">{names[run.task_id] ?? run.task_id}</th><td className="num-col">{run.seed}</td>
        <td className="num-col">{mse(run.candidate_mse)}</td><td className="num-col">{mse(run.baseline_mse)}</td>
        <td className="num-col">{run.eval_count} / {run.pruned_count}</td>
        <td>{run.intervention_passed ? '通过' : '未通过'}</td><td>{run.stop_reason}</td>
      </tr>)}</tbody>
    </table></div>}
    {selected && <>
      <div className="discovery-scan"><h3>Track 2A · 相关漂移扫描</h3>
        <label>种子 <select className="select" value={selected.seed} onChange={e => setSeed(Number(e.target.value))}>
          {phaseRuns.map(run => <option key={run.seed}>{run.seed}</option>)}
        </select></label>
      </div>
      {selected.curve.length > 0 ? <>
        <p>Δ(ρ) 为强基线 MSE 减去候选 MSE，正值表示候选误差较小。</p>
        <div className="discovery-scroll"><table className="data-table" aria-label="相关漂移扫描">
          <thead><tr>{['相关系数 ρ', 'Δ(ρ)', '中性衰减 MSE', '完整收集 MSE'].map(text =>
            <th className="num-col" key={text}>{text}</th>)}</tr></thead>
          <tbody>{selected.curve.map(row => <tr key={row.rho}>
            <th className="num-col" scope="row">{row.rho.toFixed(2)}</th><td className="num-col">{mse(row.delta)}</td>
            <td className="num-col">{mse(row.neutral_mse)}</td><td className="num-col">{mse(row.complete_mse)}</td>
          </tr>)}</tbody>
        </table></div>
        <p>交叉判定 · <code>{selected.crossover}</code></p>
      </> : <p>该种子未产生可判定的扫描曲线。</p>}
    </>}
    {gates.length > 0 && <><h3>Phase 2 · 实台盲测前需补齐</h3>
      <ol>{gates.map(gate => <li key={gate}>{gate}</li>)}</ol></>}
  </section>;
}
