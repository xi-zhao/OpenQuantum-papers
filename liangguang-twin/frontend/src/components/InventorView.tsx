import React, { useEffect, useState } from 'react';
import { api } from '../api';
import type { BenchState } from '../types';

interface TargetItem {
  id: string;
  title: string;
  dof: string;
  works_with_xue_13: boolean;
  goal_summary: string;
  threshold: number;
}

const READINESS_LABELS: Record<string, string> = {
  topology_verified: '拓扑',
  mechanical_clearance_verified: '机械净空',
  interface_and_calibration_ready: '接口标定',
  lab_bench_verified: '实台',
};

export const InventorView: React.FC<{
  onOpenBench: (bench: BenchState, seed?: number) => Promise<void>;
}> = ({ onOpenBench }) => {
  const [targets, setTargets] = useState<TargetItem[]>([]);
  const [targetId, setTargetId] = useState('dual_plane_3d_router');
  const [inventory, setInventory] = useState<'full_dof' | 'xue_13'>('full_dof');
  const [seed, setSeed] = useState(42);
  const [angleSigma, setAngleSigma] = useState(0.2);
  const [phaseSigma, setPhaseSigma] = useState(0.5);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState<any | null>(null);

  useEffect(() => {
    void api
      .getInventorTargets()
      .then((list) => {
        setTargets(list);
      })
      .catch((e) => setError(String(e)));
  }, []);

  const currentTarget = targets.find((t) => t.id === targetId);

  const handleRun = async () => {
    setRunning(true);
    setError('');
    try {
      const res = await api.runExperimentInventor({
        target_family: targetId,
        inventory_profile: inventory,
        seed,
        max_evals: 200,
        angle_sigma_deg: angleSigma,
        phase_sigma_deg: phaseSigma,
      });
      setResult(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : '实验发明引擎执行失败');
    } finally {
      setRunning(false);
    }
  };

  const schematicUrl = result?.schematic_svg
    ? 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(result.schematic_svg)
    : null;

  return (
    <div className="page-scroll">
      <div className="page-container">
        <div className="page-header">
          <div>
            <h2 className="page-title">多自由度候选拓扑筛选与连续参数优化工作台</h2>
            <p className="page-desc">
              在每族预设候选拓扑集合上执行库存剪枝、等预算随机基线对比、连续参数优化、指定负对照检验、蒙特卡洛公差测试与四阶段可制造性审查，并导出蓝图与执行单（全部结果限于数值仿真，待实台验证）。
            </p>
          </div>
          <button className="btn btn-primary" disabled={running} onClick={() => void handleRun()}>
            {running ? '正在优化候选方案…' : '运行候选筛选与连续优化'}
          </button>
        </div>

        <div className="panel-surface" style={{ marginBottom: 16 }}>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 12 }}>
            <label className="dof-field" style={{ flexDirection: 'column', alignItems: 'stretch' }}>
              <span>目标量子物理任务（6 大多自由度家族）</span>
              <select
                className="select"
                aria-label="目标量子物理任务"
                style={{ maxWidth: '100%', textAlign: 'left' }}
                value={targetId}
                onChange={(e) => setTargetId(e.target.value)}
              >
                {targets.map((t) => (
                  <option key={t.id} value={t.id}>
                    {t.title} ({t.dof})
                  </option>
                ))}
              </select>
            </label>

            <label className="dof-field" style={{ flexDirection: 'column', alignItems: 'stretch' }}>
              <span>硬件库存约束</span>
              <select
                className="select"
                aria-label="硬件库存约束"
                style={{ maxWidth: '100%', textAlign: 'left' }}
                value={inventory}
                onChange={(e) => setInventory(e.target.value as 'full_dof' | 'xue_13')}
              >
                <option value="full_dof">全自由度 23 类器件库存</option>
                <option value="xue_13">薛鹏组经典 13 类器件库存</option>
              </select>
            </label>

            <label className="dof-field" style={{ flexDirection: 'column', alignItems: 'stretch' }}>
              <span>随机种子 (可复现哈希)</span>
              <input
                type="number"
                className="select"
                style={{ maxWidth: '100%' }}
                value={seed}
                min={0}
                onChange={(e) => setSeed(Math.max(0, Number(e.target.value) || 0))}
              />
            </label>

            <label className="dof-field" style={{ flexDirection: 'column', alignItems: 'stretch' }}>
              <span>波片 / 相位公差 σ (°)</span>
              <div style={{ display: 'flex', gap: 8 }}>
                <input
                  type="number"
                  step={0.05}
                  min={0}
                  max={2}
                  aria-label="波片公差"
                  className="select"
                  value={angleSigma}
                  onChange={(e) => setAngleSigma(Number(e.target.value) || 0)}
                />
                <input
                  type="number"
                  step={0.1}
                  min={0}
                  max={5}
                  aria-label="相位公差"
                  className="select"
                  value={phaseSigma}
                  onChange={(e) => setPhaseSigma(Number(e.target.value) || 0)}
                />
              </div>
            </label>
          </div>
          {currentTarget && (
            <p style={{ margin: '10px 0 0', fontSize: 12.5, color: 'var(--text-secondary)' }}>
              任务契约：{currentTarget.goal_summary}（通过门槛 ≥ {currentTarget.threshold} · 薛鹏组 13 件兼容：
              {currentTarget.works_with_xue_13 ? '支持' : '需多自由度扩展器件'}）
            </p>
          )}
        </div>

        {error && (
          <div className="error-strip" role="alert" style={{ marginBottom: 14 }}>
            <span>{error}</span>
          </div>
        )}

        {result && (
          <div style={{ display: 'grid', gap: 16 }}>
            <div className="kpi-strip">
              <div className="kpi-cell">
                <div className="kpi-label">发明状态与最终得分</div>
                <div className="kpi-value mono" style={{ color: result.passed ? 'var(--status-pass)' : '#fbbf24' }}>
                  {result.winning_score.toFixed(4)}
                </div>
                <div className="kpi-sub">
                  {result.status} · 门槛 {result.threshold}
                </div>
              </div>
              <div className="kpi-cell">
                <div className="kpi-label">相对基线净增益</div>
                <div className="kpi-value mono">
                  +{(result.winning_score - result.bare_baseline_score).toFixed(3)}
                </div>
                <div className="kpi-sub">
                  直通对照 {result.bare_baseline_score.toFixed(3)} · 等预算随机 ({result.random_baseline_evaluations ?? '—'} 次) {result.random_baseline_score.toFixed(3)}
                </div>
              </div>
              <div className="kpi-cell">
                <div className="kpi-label">指定负对照降幅</div>
                <div className="kpi-value mono">
                  {result.falsification ? `−${result.falsification.drop.toFixed(3)}` : '—'}
                </div>
                <div className="kpi-sub">
                  {result.falsification
                    ? result.falsification.passed
                      ? '指定负对照通过（限于模拟）'
                      : '未通过负对照'
                    : result.message || '库存受限'}
                </div>
              </div>
              <div className="kpi-cell">
                <div className="kpi-label">公差压力测试 (MC)</div>
                <div className="kpi-value mono">
                  {result.tolerance_robustness ? result.tolerance_robustness.mean.toFixed(4) : '—'}
                </div>
                <div className="kpi-sub">
                  {result.tolerance_robustness
                    ? `最差 ${result.tolerance_robustness.min.toFixed(4)} (${result.tolerance_robustness.trials} 次扰动) · 优化 ${result.optimization_evaluations ?? result.total_evaluations} 次 · ${result.installable ? '可安装' : '仅设计参考'}`
                    : `${result.total_evaluations} 次评估`}
                </div>
              </div>
            </div>

            {result.bench && (
              <section className="panel-surface" style={{ display: 'grid', gap: 12 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
                  <div>
                    <strong style={{ fontSize: 14 }}>
                      获胜拓扑：{result.winning_topology} · 哈希 <span className="mono">{result.invention_hash}</span>
                    </strong>
                    <div className="dof-pills" style={{ marginTop: 6 }}>
                      {result.readiness &&
                        Object.entries(result.readiness).map(([k, ok]) => (
                          <span key={k} className={ok ? 'pill ok' : 'pill warn'}>
                            {READINESS_LABELS[k] ?? k}: {ok ? '通过' : '待核'}
                          </span>
                        ))}
                      {result.board_mm && (
                        <span className="pill mono">台幅 {result.board_mm.join(' × ')} mm</span>
                      )}
                      {result.wiring_summary && (
                        <span className="pill mono">
                          器件 {result.wiring_summary.total_stations} · 光纤 {result.wiring_summary.fiber_cords} · RF/TTL {result.wiring_summary.rf_clock_cables}
                        </span>
                      )}
                    </div>
                  </div>
                  <button
                    className="btn btn-primary"
                    onClick={() => void onOpenBench(result.bench as BenchState, result.seed)}
                  >
                    载入主实验台（支持 3D 视图与执行单）
                  </button>
                </div>

                {result.falsification && (
                  <div style={{ fontSize: 12.5, color: 'var(--text-secondary)' }}>
                    <strong>因果负对照：</strong>
                    {result.falsification.control_name} — 正常 {result.falsification.nominal_score} → 破坏后{' '}
                    {result.falsification.falsified_score}（下降 {result.falsification.drop}）
                  </div>
                )}

                {schematicUrl && (
                  <div style={{ background: '#ffffff', borderRadius: 6, padding: 10, overflowX: 'auto' }}>
                    <img
                      src={schematicUrl}
                      alt={`${result.target_title} 候选优化光路原理图`}
                      style={{ display: 'block', maxWidth: '100%', maxHeight: 320, margin: '0 auto' }}
                    />
                  </div>
                )}
              </section>
            )}

            <section className="panel-surface">
              <div className="section-title">候选拓扑筛选与连续参数优化轨迹</div>
              <div style={{ overflowX: 'auto' }}>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>候选拓扑</th>
                      <th>状态</th>
                      <th className="num-col">器件数</th>
                      <th className="num-col">优化前得分</th>
                      <th className="num-col">优化后得分</th>
                      <th className="num-col">评估次数</th>
                      <th>说明 / 发现参数</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(result.search_trace || []).map((row: any) => (
                      <tr key={row.candidate}>
                        <td className="mono">{row.candidate}</td>
                        <td>{row.status === 'evaluated' ? '已优化' : '库存剪枝'}</td>
                        <td className="num-col">{row.num_components ?? '—'}</td>
                        <td className="num-col">{row.score_before != null ? row.score_before.toFixed(4) : '—'}</td>
                        <td className="num-col">{row.score_after != null ? row.score_after.toFixed(4) : '—'}</td>
                        <td className="num-col">{row.evaluations}</td>
                        <td className="mono" style={{ fontSize: 11 }}>
                          {row.reasons
                            ? row.reasons.join('；')
                            : Object.entries(row.best_params || {})
                                .map(([k, v]) => `${k}=${v}`)
                                .join(', ') || '—'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          </div>
        )}
      </div>
    </div>
  );
};
