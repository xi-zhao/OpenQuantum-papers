import React, { useState } from 'react';
import type { TaskSpec } from '../types';

interface CurriculumViewProps {
  tasks: TaskSpec[];
  seed: number;
  onSeedChange: (seed: number) => void;
  onLaunchTask: (taskId: string, seed: number) => void;
}

const TIER_INFO: Record<string, { name: string; desc: string }> = {
  ALL: { name: '全部题库', desc: '覆盖故障诊断、逆向光路设计、有限光子主动测量与端到端科研综合任务。' },
  L1: { name: 'L1 · 故障诊断与校准', desc: '在标准实验台注入真实物理故障（波片零点偏置、BD 装反、泵浦漏光、温漂、光纤双折射）。' },
  L2: { name: 'L2 · 逆向光路设计', desc: '给定锁定光源与目标量子态/空间分布，在器件预算下从零搭建光路并满足防作弊约束。' },
  L3: { name: 'L3 · 有限预算主动测量', desc: '隐藏解析真值，仅暴露真实泊松计数与暗计数，在严格积分与光子预算下完成 QST / 相位 / Bell 认证。' },
  L5: { name: 'L5 · 薛鹏组前沿从零搭建 (6)', desc: '从空光学板开始，在有限器件和测量预算内完成实验。' },
  L4: { name: 'L4 · 端到端科研流程', desc: '组合硬件排障、光路工程搭建、波片扫描表征与主动层析的多阶段长程任务。' },
};

export function CurriculumView({ tasks, seed, onSeedChange, onLaunchTask }: CurriculumViewProps) {
  const [tier, setTier] = useState<'ALL' | 'L1' | 'L2' | 'L3' | 'L4' | 'L5'>('ALL');
  const filtered = tier === 'ALL' ? tasks : tasks.filter((t) => t.tier === tier);

  return (
    <div className="page-scroll">
      <div className="page-container">
        <div className="page-header">
          <div>
            <h1 className="page-title">参数化 RLVR 任务题库</h1>
            <p className="page-desc">{TIER_INFO[tier].desc}</p>
          </div>
          <div className="toolbar-group">
            <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: 12, color: 'var(--text-secondary)' }}>
              随机种子 Seed
              <input
                type="number"
                className="input input-num"
                value={seed}
                onChange={(e) => onSeedChange(Number(e.target.value) || 42)}
              />
            </label>
          </div>
        </div>

        <div className="toolbar-group" style={{ marginBottom: 14 }}>
          {(['ALL', 'L1', 'L2', 'L3', 'L4', 'L5'] as const).map((t) => (
            <button
              key={t}
              className={`btn ${tier === t ? 'btn-primary' : ''}`}
              onClick={() => setTier(t)}
            >
              {TIER_INFO[t].name}
            </button>
          ))}
        </div>

        <div className="panel-surface" style={{ padding: 0, overflow: 'hidden' }}>
          <table className="data-table">
            <thead>
              <tr>
                <th style={{ width: 64 }}>层级</th>
                <th style={{ width: 250 }}>任务名称 / ID</th>
                <th>物理场景与验收目标</th>
                <th style={{ width: 150 }}>预算 / 噪声模式</th>
                <th style={{ width: 72 }} className="num-col">步数上限</th>
                <th style={{ width: 112 }}>操作</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((task) => {
                const budgetEntries = Object.entries(task.component_budget);
                return (
                  <tr key={task.task_id}>
                    <td>
                      <span className={`pill pill-tier-${task.tier}`}>{task.tier}</span>
                    </td>
                    <td>
                      <div style={{ fontWeight: 600, color: 'var(--text-primary)' }}>{task.title}</div>
                      <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)', marginTop: 2 }}>
                        {task.task_id}
                      </div>
                      <div style={{ display: 'flex', gap: 4, flexWrap: 'wrap', marginTop: 5 }}>
                        {task.tags.map((tg) => (
                          <span key={tg} className="pill" style={{ fontSize: 10, padding: '1px 6px' }}>
                            {tg}
                          </span>
                        ))}
                      </div>
                    </td>
                    <td>
                      <div style={{ color: 'var(--text-secondary)', fontSize: 12 }}>{task.description}</div>
                      <div style={{ color: 'var(--text-primary)', fontSize: 12, marginTop: 4 }}>
                        <strong>验收：</strong>
                        {task.goal_summary}
                      </div>
                    </td>
                    <td>
                      {task.hide_exact_probs ? (
                        <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                          <span className="pill pill-warn">真实泊松噪声 · 隐真值</span>
                          <span className="mono" style={{ fontSize: 11, color: 'var(--text-secondary)' }}>
                            ≤ {task.max_integration_s}s / {task.max_photon_budget.toLocaleString()} cts
                          </span>
                        </div>
                      ) : budgetEntries.length > 0 ? (
                        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4 }}>
                          {budgetEntries.map(([k, v]) => (
                            <span key={k} className="pill mono" style={{ fontSize: 10.5 }}>
                              {k}≤{v}
                            </span>
                          ))}
                        </div>
                      ) : (
                        <span className="pill">零增删原位校准</span>
                      )}
                    </td>
                    <td className="num-col">{task.max_steps}</td>
                    <td>
                      <button
                        className="btn btn-primary btn-sm"
                        onClick={() => onLaunchTask(task.task_id, seed)}
                      >
                        启动挑战
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
