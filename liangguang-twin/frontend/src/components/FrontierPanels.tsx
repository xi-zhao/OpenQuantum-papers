import { useEffect, useState } from 'react';
import { api } from '../api';
import type { DesignKey, DualBlueprint, FrontierReport, LearningMetrics, LearningProof, PaperReport } from '../types';

export function DualBlueprintPanel({ sessionId, drawings, error, sandbox }: {
  sessionId: string; drawings: DualBlueprint | null; error: string; sandbox: boolean;
}) {
  const [physical, setPhysical] = useState(true);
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
  const physicalUrl = drawings.export_ok ? src(drawings.physical_mm_svg) : schematic;
  return <section className="section-block">
    <div className="section-title">
      <span>装调蓝图</span>
      <span className="pill mono">{layout.metrics.logical_node_count} 逻辑 → {layout.metrics.physical_optic_count} 实物</span>
    </div>
    <p>{layout.breadboard_mm.join(' × ')} mm · {drawings.installable ? '设计可安装' : drawings.export_ok ? '仅供设计参考' : '布局待解决'} · BOM {layout.physical_optics.length} 件</p>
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
      alt={physical && drawings.export_ok ? '毫米孔位蓝图' : '逻辑光路示意'}
      src={physical ? physicalUrl : schematic}
    />
    <div className="toolbar-group" style={{ marginTop: 8, flexWrap: 'wrap' }}>
      <a className="btn btn-sm" href={schematic} download="schematic.svg">下载逻辑图 SVG</a>
      {drawings.export_ok && <>
        <a className="btn btn-sm" href={physicalUrl} download="physical_mm.svg">下载 1:1 毫米图</a>
        <a className="btn btn-sm" href={`/api/sessions/${sessionId}/dual-blueprint?tiled=zip`} download>100% A4 分页蓝图</a>
      </>}
      {sandbox && ['html','md'].map(format => <a key={format} className="btn btn-sm"
        href={`/api/sessions/${sessionId}/run-sheet?format=${format}`} download={`run_sheet.${format}`}>执行单 {format.toUpperCase()}</a>)}
    </div>
  </section>;
}

const names: Record<string,string> = {
  raw_grid_blind: '裸网格+逃逸反馈', graph_layout_blind: '端口图+布局', graph_bilevel_blind: '端口图+SciPy内优化'
};
const primaryTasks = ['l5_bian_sic_povm', 'l5_gao_yang_lee_mzi'];
const tasks: Record<string, string> = {
  l5_bian_sic_povm: '四面体 SIC-POVM', l5_gao_yang_lee_mzi: '杨–李 MZI',
  l5_xue_revival_qw: '量子行走复现', l5_xiao_nhse_walk: '非厄米趋肤行走',
  l5_zhu_quantum_switch: '单次黑箱量子开关', l5_gao_chiral_dissipation: '手性耗散光学循环',
};
const causes: Record<string,string> = {
  topology_mismatch: '光路拓扑', opl_mismatch: '光程失配', layout_infeasible: '布局冲突',
  shortcut_violation: '对照失败', budget_exceeded: '预算耗尽', physics_mismatch: '物理误差'
};
export function FrontierScorecard({ onLoad }: { onLoad: (key: DesignKey) => Promise<void> }) {
  const [report,setReport] = useState<FrontierReport | null>(null);
  const [pending, setPending] = useState('');
  const [error,setError] = useState('');
  useEffect(() => {
    let active = true;
    api.getFrontierBenchmark().then(r => { if (active) setReport(r); })
      .catch(e => { if (active) setError(String(e)); });
    return () => { active = false; };
  }, []);
  async function run(full: boolean) {
    setPending(full ? 'full' : 'quick');
    setError('');
    try {
      const update = await api.runFrontierBenchmark(full ? Object.keys(tasks) : primaryTasks);
      setReport(previous => {
        if (full || !previous) return update;
        return {
          rows: [...update.rows, ...previous.rows.filter(row => !primaryTasks.includes(row.task_id))],
          design_keys: [...update.design_keys, ...previous.design_keys.filter(key => !primaryTasks.includes(key.task_id))],
        };
      });
    } catch (err) { setError(String(err)); }
    finally { setPending(''); }
  }
  async function loadDesign(key: DesignKey) {
    setError('');
    setPending(key.verification_hash);
    try { await onLoad(key); }
    catch (err) { setError(String(err)); }
    finally { setPending(''); }
  }
  return <div className="panel-surface" style={{ marginBottom: 16 }}>
    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12, flexWrap: 'wrap', gap: 8 }}>
      <strong style={{ fontSize: 13.5 }}>L5 空台从零设计等预算盲测 (三重分母通过率)</strong>
      <div className="toolbar-group">
        <button className="btn btn-sm" disabled={!!pending} onClick={() => run(false)}>
          {pending === 'quick' ? '正在重跑主任务…' : '快速重跑 2 项主任务'}
        </button>
        <button className="btn btn-primary btn-sm" disabled={!!pending} onClick={() => run(true)}>
          {pending === 'full' ? '正在重跑全部任务…' : '重跑全部 6 题'}
        </button>
      </div>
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
            <th>通过样本</th>
          </tr>
        </thead>
        <tbody>{report.rows.map(r => {
          const design = report.design_keys.find(key => key.task_id === r.task_id && key.solver_name === r.solver_name);
          return <tr key={r.task_id + r.solver_name}>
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
          <td>{r.build_ready_rate > 0 && design &&
            <button className="btn btn-sm" disabled={!!pending} onClick={() => loadDesign(design)}>
              {pending === design.verification_hash ? '正在载入…' : '载入实验台'}
            </button>}</td>
        </tr>})}</tbody>
      </table></div>}
  </div>;
}

const policies: Record<string, string> = {
  policy_ppo_mixed_topology: 'PPO · 混合拓扑塑形',
  random_masked: '掩码随机', policy_untrained: '训练前', policy_ppo_sparse: 'PPO · 稀疏 RLVR',
  policy_ppo_shaped: 'PPO · 势能塑形', policy_ppo_trained: 'PPO · 训练后',
};

const domains: Record<string, string> = {
  same_angle_single_plate: '单波片 · 3–20°', shifted_angle_single_plate: '单波片 · 25–40°',
  same_angle_double_plate: '双波片 · 3–20°', shifted_angle_double_plate: '双波片 · 25–40°',
  unseen: '同域新种子', topology: '双波片拓扑',
};

const taskLabels: Record<string, string> = {
  design: '目标态 · 角度与拓扑', distribution: '双端口条件分布', povm: '双端口 POVM',
  transfer: '单臂转移矩阵', tomography: 'L3 有限光子主动层析',
};

const learningMetrics = {
  pass_rate: '通过率', mean_fidelity: '平均保真度', mean_physics_score: '物理得分', mean_return: '平均净回报', invalid_action_rate: '无效动作率',
};
type LearningMetric = keyof typeof learningMetrics;

function metricCell(row: LearningMetrics | undefined, metric: LearningMetric) {
  if (!row) return '—';
  const percent = metric === 'pass_rate' || metric === 'invalid_action_rate';
  const format = (value: number) => percent ? (100 * value).toFixed(1) : value.toFixed(4);
  const stats = row.across_initializations?.[metric];
  return format(row[metric]) + (stats ? ` ± ${format(stats.std)}` : '') + (percent ? '%' : '');
}

export function RLLearningProofCard() {
  const [proof, setProof] = useState<LearningProof | null>(null);
  const [metric, setMetric] = useState<LearningMetric>('pass_rate');
  const [error, setError] = useState('');
  useEffect(() => {
    let active = true;
    api.getLearningProof().then(data => { if (active) setProof(data); })
      .catch(err => { if (active) setError(String(err)); });
    return () => { active = false; };
  }, []);
  return <section className="panel-surface" style={{ marginBottom: 16 }}>
    <strong>数值策略训练 · 留出集对照</strong>
    {proof?.init_seeds && <p>{proof.init_seeds.length} 次独立初始化，各域报告均值 ± 样本标准差。评测关闭奖励塑形。</p>}
    {error && <p role="alert">{error}</p>}
    {!error && !proof && <p role="status">正在读取训练结果…</p>}
    {proof && !Object.keys(proof.experiments).length && <p>暂无训练记录。</p>}
    {proof && Object.keys(proof.experiments).length > 0 && <label>比较指标{' '}
      <select className="select" value={metric} onChange={event => setMetric(event.target.value as LearningMetric)}>
        {Object.entries(learningMetrics).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
      </select>
    </label>}
    {proof && Object.entries(proof.experiments).map(([task, splits]) => {
      const names = Array.from(new Set(Object.values(splits).flatMap(rows => Object.keys(rows))));
      const heading = taskLabels[task] || task;
      return <div key={task}>
        <h3>{heading}</h3>
        <div style={{ overflowX: 'auto' }}>
          <table className="data-table" aria-label={heading} style={{ whiteSpace: 'nowrap' }}>
            <thead><tr><th>策略</th>{Object.entries(splits).map(([split, rows]) =>
              <th key={split} className="num-col" scope="col">{domains[split] || split}<br/>
                {Object.values(rows)[0]?.n ?? 0} 个目标
              </th>)}</tr></thead>
            <tbody>{names.map(name => <tr key={name}>
              <th scope="row">{policies[name] || name}</th>
              {Object.entries(splits).map(([split, rows]) =>
                <td key={split} className="num-col">{metric === 'mean_fidelity' && ['distribution', 'povm', 'transfer'].includes(task) ? '—' : metricCell(rows[name], metric)}</td>)}
            </tr>)}</tbody>
          </table>
        </div>
      </div>;
    })}
  </section>;
}

const errorLabels: Record<string, string> = {
  max_prob_err: '最大概率误差', intermediate_distribution_error: '最大逐步分布误差',
  control_drift: '对照质心漂移（格）', coincidence_probability: '等光程符合概率',
  tvd: '总变差距离', max_steady_trace_distance: '最大稳态迹距离', max_power_error: '最大功率误差',
};

const solverLabels: Record<string, string> = {
  random_blind: '空板基线', structured_blind: '结构盲解', llm: '外部模型',
};

export function PaperGeneralizationCard() {
  const [report, setReport] = useState<PaperReport | null>(null);
  const [error, setError] = useState('');
  useEffect(() => {
    let active = true;
    api.getPaperBenchmark().then(value => { if (active) setReport(value); })
      .catch(err => { if (active) setError(String(err)); });
    return () => { active = false; };
  }, []);
  return <section className="panel-surface" style={{ marginBottom: 16 }}>
    <strong>公开论文目标 · 空板留出评测</strong>
    {error && <p role="alert">{error}</p>}
    {!error && !report && <p role="status">正在读取论文评测…</p>}
    {report && <>
      <p>六道主考题，连续腔单列附题。每种策略使用 {report.seeds.length} 个种子。</p>
      <div style={{ overflowX: 'auto' }}><table className="data-table" aria-label="论文留出成绩">
        <thead><tr><th>论文与目标</th><th>体系</th><th>策略</th><th className="num-col">物理通过</th>
          <th className="num-col">双蓝图</th><th>误差指标</th><th className="num-col">平均误差</th></tr></thead>
        <tbody>{[...report.tasks, report.supplement].flatMap(task => report.solvers.map((solver, i) => {
          const score = task.scores[solver];
          return <tr key={task.task_id + solver}>
            {i === 0 && <><th className="paper-goal" scope="rowgroup" rowSpan={report.solvers.length}>
              {task.contract}<br/><a href={`https://doi.org/${task.doi}`}>{task.citation} · {task.doi}</a>
            </th><td rowSpan={report.solvers.length}>{task.system}</td></>}
            <td>{solverLabels[solver] || solver}</td>
            <td className="num-col">{(100 * score.physics_pass_rate).toFixed(0)}%</td>
            <td className="num-col">{(100 * score.build_ready_rate).toFixed(0)}%</td>
            <td title={task.error_metric}>{errorLabels[task.error_metric] || task.error_metric}</td><td className="num-col">{score.mean_error?.toPrecision(3) ?? '—'}</td>
          </tr>;
        }))}</tbody>
      </table></div>
    </>}
  </section>;
}
