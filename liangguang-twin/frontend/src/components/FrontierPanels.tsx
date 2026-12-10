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
  const conflictGroups = Object.values(
    layout.conflicts.reduce<Record<string, { code: string; message: string; count: number }>>((acc, item) => {
      const key = `${item.code}::${item.message}`;
      if (!acc[key]) acc[key] = { code: item.code, message: item.message, count: 0 };
      acc[key].count += 1;
      return acc;
    }, {}),
  );
  const src = (value: string) => 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(value);
  const schematic = src(drawings.schematic_svg);
  const physicalUrl = src(drawings.physical_mm_svg);
  return <section className="section-block">
    <div className="section-title">
      <span>装调蓝图</span>
      <span className="pill mono">{layout.metrics.logical_node_count} 逻辑 → {layout.metrics.physical_optic_count} 实物</span>
    </div>
    {conflictGroups.length > 0 && (
      <div
        style={{
          background: 'rgba(245,158,11,0.1)',
          border: '1px solid rgba(245,158,11,0.35)',
          borderRadius: 6,
          padding: '6px 8px',
          marginBottom: 8,
          fontSize: 11,
          lineHeight: 1.45,
          color: '#fde68a',
          display: 'grid',
          gap: 4,
        }}
      >
        {conflictGroups.map((g) => (
          <div key={`${g.code}:${g.message}`} style={{ overflowWrap: 'anywhere' }}>
            <strong className="mono">{g.code}</strong>
            {g.count > 1 ? <span className="mono"> ×{g.count}</span> : null} · {g.message}
          </div>
        ))}
      </div>
    )}
    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8, marginBottom: 8 }}>
      <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: 11.5, color: 'var(--text-secondary)' }}>
        视图
        <select className="select" value={physical ? 'physical' : 'schematic'} onChange={e => setPhysical(e.target.value === 'physical')}>
          <option value="physical">孔位与支架 (真 mm)</option>
          <option value="schematic">逻辑光路连接</option>
        </select>
      </label>
    </div>
    <img
      width="100%"
      style={{ display: 'block', borderRadius: 6, border: '1px solid var(--border-subtle)', background: '#0b0e14' }}
      alt={physical ? '毫米孔位蓝图' : '逻辑光路示意'}
      src={physical ? physicalUrl : schematic}
    />
    <div className="toolbar-group" style={{ marginTop: 8, flexWrap: 'wrap' }}>
      <a className="btn btn-sm" href={schematic} download="schematic.svg">下载逻辑图 SVG</a>
      <a className="btn btn-sm" href={physicalUrl} download="physical_mm.svg">下载 1:1 真 mm 蓝图 SVG</a>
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
  return <div className="panel-surface" style={{ marginBottom: 16 }}>
    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12, flexWrap: 'wrap', gap: 8 }}>
      <strong style={{ fontSize: 13.5 }}>L5 空台从零设计等预算盲测 (三重分母通过率)</strong>
      <button className="btn btn-primary btn-sm" disabled={busy} onClick={run}>{busy ? '正在测评…' : '重跑 SIC 与杨–李盲测'}</button>
    </div>
    {error && <p role="alert" style={{ color: 'var(--status-fail)', fontSize: 12 }}>{error}</p>}
    {!report?.rows.length ? <p style={{ fontSize: 12.5, color: 'var(--text-secondary)' }}>{report ? '运行测评后显示三个通过率。' : '正在读取最近结果…'}</p> :
      <div style={{ overflowX: 'auto' }}><table className="data-table">
        <thead>
          <tr>
            <th>任务</th>
            <th>策略</th>
            <th className="num-col">种子数</th>
            <th className="num-col">物理通过</th>
            <th className="num-col">可制造</th>
            <th className="num-col">双蓝图可搭</th>
            <th className="num-col">平均仿真次数</th>
            <th>失败原因</th>
          </tr>
        </thead>
        <tbody>{report.rows.map(r => <tr key={r.task_id + r.solver_name}>
          <td style={{ fontWeight: 600 }}>{tasks[r.task_id] || r.task_id}</td>
          <td>{names[r.solver_name] || r.solver_name}</td>
          <td className="num-col">{r.n}</td>
          {[r.physics_pass_rate, r.manufacturable_pass_rate, r.build_ready_rate].map((v, i) => (
            <td
              key={i}
              className="num-col"
              style={{
                color: v >= 0.99 ? 'var(--status-pass)' : v > 0 ? 'var(--status-warn)' : 'var(--text-muted)',
                fontWeight: v >= 0.99 ? 600 : 400,
              }}
            >
              {Math.round(v * 100)}%
            </td>
          ))}
          <td className="num-col">{r.mean_sim_calls.toFixed(1)}</td>
          <td style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
            {Object.entries(r.failure_taxonomy).filter(([, n]) => n > 0).map(([key, n]) => (causes[key] || key) + ' × ' + n).join('，') || '—'}
          </td>
        </tr>)}</tbody>
      </table></div>}
  </div>;
}
