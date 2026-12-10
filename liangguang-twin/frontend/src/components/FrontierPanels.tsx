import { useEffect, useState } from 'react';
import { api } from '../api';
import type { DualBlueprint, FrontierReport } from '../types';

export function DualBlueprintPanel({ sessionId, step }: { sessionId: string; step: number }) {
  const [drawings, setDrawings] = useState<DualBlueprint | null>(null);
  const [error, setError] = useState('');
  const [physical, setPhysical] = useState(true);
  useEffect(() => {
    let active = true;
    setDrawings(null);
    setError('');
    api.getDualBlueprint(sessionId).then(d => { if (active) setDrawings(d); })
      .catch(e => { if (active) setError(String(e)); });
    return () => { active = false; };
  }, [sessionId, step]);
  if (!drawings) return <p role="status">{error || '正在生成光路蓝图…'}</p>;
  const layout = drawings.physical_layout_summary;
  const src = (value: string) => 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(value);
  const schematic = src(drawings.schematic_svg);
  const physicalUrl = src(drawings.physical_mm_svg);
  return <section className="section-block">
    <h3>装调蓝图</h3>
    <p>{layout.metrics.logical_node_count} 逻辑节点 → {layout.metrics.physical_optic_count} 实物器件</p>
    {layout.conflicts.map((item,i) => <p key={i} className="pill pill-warn">{item.code} · {item.message}</p>)}
    <label>预览 <select className="input" value={physical ? 'physical' : 'schematic'} onChange={e => setPhysical(e.target.value === 'physical')}>
      <option value="physical">孔位与支架</option><option value="schematic">光路连接</option>
    </select></label>
    <img width="100%" alt={physical ? '毫米孔位蓝图' : '逻辑光路示意'} src={physical ? physicalUrl : schematic}/>
    <div className="toolbar-group">
      <a className="btn btn-sm" href={schematic} download="schematic.svg">下载逻辑示意图 SVG</a>
      <a className="btn btn-sm" href={physicalUrl} download="physical_mm.svg">下载真 mm 1:1 孔位蓝图 SVG</a>
    </div>
  </section>;
}

const names: Record<string,string> = {
  raw_grid_blind: '裸网格+逃逸反馈', graph_layout_blind: '端口图+布局', graph_bilevel_blind: '端口图+SciPy内优化'
};
const tasks: Record<string,string> = {l5_bian_sic_povm: '四面体 SIC-POVM', l5_gao_yang_lee_mzi: '杨–李 MZI'};
const causes: Record<string,string> = {
  topology_mismatch: '光路拓扑', opl_mismatch: '光程失配', layout_infeasible: '布局冲突',
  shortcut_violation: '对照失败', budget_exceeded: '预算耗尽', physics_mismatch: '物理误差'
};
export function FrontierScorecard() {
  const [report,setReport] = useState<FrontierReport | null>(null);
  const [busy,setBusy] = useState(false);
  const [error,setError] = useState('');
  useEffect(() => {
    let active = true;
    api.getFrontierBenchmark().then(r => { if (active) setReport(r); })
      .catch(e => { if (active) setError(String(e)); });
    return () => { active = false; };
  }, []);
  async function run() {
    setBusy(true); setError('');
    try { setReport(await api.runFrontierBenchmark()); }
    catch (err) { setError(String(err)); }
    finally { setBusy(false); }
  }
  return <section className="section-block">
    <div className="section-title"><h2>L5 等预算盲测</h2>
      <button className="btn" disabled={busy} onClick={run}>{busy ? '正在测评…' : '运行 SIC 与杨–李盲测'}</button></div>
    {error && <p role="alert">{error}</p>}
    {!report?.rows.length ? <p>{report ? '运行测评后显示三个通过率。' : '正在读取最近结果…'}</p> :
      <div style={{overflowX:'auto'}}><table className="data-table">
        <thead><tr>{['任务','策略','种子数','物理通过','可制造','双蓝图可搭','平均仿真次数','失败原因'].map(t => <th key={t}>{t}</th>)}</tr></thead>
        <tbody>{report.rows.map(r => <tr key={r.task_id+r.solver_name}>
          <td>{tasks[r.task_id] || r.task_id}</td><td>{names[r.solver_name]}</td><td>{r.n}</td>
          {[r.physics_pass_rate,r.manufacturable_pass_rate,r.build_ready_rate].map((v,i) => <td key={i}>{Math.round(v*100)}%</td>)}
          <td>{r.mean_sim_calls.toFixed(1)}</td><td>{Object.entries(r.failure_taxonomy).filter(([,n]) => n>0).map(([key,n]) => (causes[key] || key)+' × '+n).join('，') || '—'}</td>
        </tr>)}</tbody></table></div>}
  </section>;
}
