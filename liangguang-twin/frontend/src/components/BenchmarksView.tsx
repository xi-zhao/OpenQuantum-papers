import { FrontierScorecard, RLLearningProofCard } from './FrontierPanels';
import React, { useEffect, useState } from 'react';
import { api } from '../api';
import type { BenchmarkReport, DesignKey, TaskSpec } from '../types';

const SDK_SNIPPETS: Record<string, string> = {
  gym: `from liangguang.env import GymnasiumOpticalEnv

env = GymnasiumOpticalEnv(task_id="l3_single_qubit_qst")
obs_json, info = env.reset(seed=42)

# Structured tool-use action (compatible with GRPO / PPO / RLOO trainers)
obs_json, reward, terminated, truncated, info = env.step({
    "action_type": "measure_counts",
    "params": {"integration_time_s": 0.4},
    "thought": "Measure H/V projection counts under finite photon budget."
})
traj = env.get_trajectory()`,

  mcp: `{
  "mcpServers": {
    "liangguang-quantum-optics": {
      "command": "liangguang-mcp",
      "args": []
    }
  }
}

# Exposed MCP Tools:
# list_tasks, list_equipment, reset_episode, get_observation,
# place_component, set_component_param, move_component, remove_component,
# measure_apd, scan_waveplate, measure_chsh, submit_solution`,

  docker: `# Build deterministic container (Headless RLVR Engine + Web GUI + MCP)
docker compose up --build -d

# High-concurrency headless RLVR rollout benchmark inside container
docker compose run --rm liangguang \\
  liangguang eval --agents random,heuristic,expert --seeds 42,101,202 --workers 8

# Export SFT + DPO + GRPO JSONL datasets
docker compose run --rm liangguang \\
  liangguang export --fmt dpo --out data/exports/dpo_pairs.jsonl`,
};

export function BenchmarksView({ tasks, onLoad }: { tasks: TaskSpec[]; onLoad: (key: DesignKey) => Promise<void> }) {
  const [selectedAgents, setSelectedAgents] = useState<string[]>(['random', 'heuristic', 'expert']);
  const [seedsStr, setSeedsStr] = useState('42, 101');
  const [tierScope, setTierScope] = useState<'ALL' | 'L1' | 'L2' | 'L3' | 'L4'>('ALL');
  const [running, setRunning] = useState(false);
  const [report, setReport] = useState<BenchmarkReport | null>(null);
  const [sdkTab, setSdkTab] = useState<'gym' | 'mcp' | 'docker'>('gym');
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    void api.getBenchmarkHistory().then((hist) => {
      if (hist.length > 0) setReport(hist[0]);
    });
  }, []);

  const toggleAgent = (ag: string) => {
    setSelectedAgents((prev) =>
      prev.includes(ag) ? prev.filter((x) => x !== ag) : [...prev, ag]
    );
  };

  const handleRun = async () => {
    if (!selectedAgents.length) return;
    setRunning(true);
    try {
      const seeds = seedsStr
        .split(',')
        .map((s) => Number(s.trim()))
        .filter((n) => Number.isFinite(n));
      const taskIds =
        tierScope === 'ALL'
          ? null
          : tasks.filter((t) => t.tier === tierScope).map((t) => t.task_id);
      const res = await api.runBenchmark({
        task_ids: taskIds,
        seeds: seeds.length ? seeds : [42],
        agent_names: selectedAgents,
        max_workers: 4,
        save_trajectories: true,
      });
      setReport(res);
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="page-scroll">
      <div className="page-container">
        <div className="page-header">
          <div>
            <h1 className="page-title">RLVR 并发评测中心与集成接口</h1>
            <p className="page-desc">
              L5 比较从零搭建的实验通过率，L1–L4 记录各层级的任务完成率与运行成本。
            </p>
          </div>
        </div>

        <FrontierScorecard onLoad={onLoad} />
        <RLLearningProofCard />

        {/* Benchmark Runner Bar */}
        <div className="panel-surface" style={{ marginBottom: 16 }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 12 }}>
            <div className="toolbar-group">
              <span style={{ fontSize: 12, color: 'var(--text-secondary)' }}>评测策略：</span>
              {[
                ['random', 'Random 基线'],
                ['heuristic', 'Naive Heuristic'],
                ['expert', 'Physics Expert'],
              ].map(([id, label]) => (
                <label key={id} style={{ display: 'inline-flex', alignItems: 'center', gap: 5, fontSize: 12, cursor: 'pointer' }}>
                  <input
                    type="checkbox"
                    checked={selectedAgents.includes(id)}
                    onChange={() => toggleAgent(id)}
                  />
                  {label}
                </label>
              ))}
              <select
                className="select"
                value={tierScope}
                onChange={(e) => setTierScope(e.target.value as 'ALL' | 'L1' | 'L2' | 'L3' | 'L4')}
              >
                <option value="ALL">全部 15 任务 (L1–L4)</option>
                <option value="L1">仅 L1 故障诊断</option>
                <option value="L2">仅 L2 逆向设计</option>
                <option value="L3">仅 L3 主动测量</option>
                <option value="L4">仅 L4 端到端</option>
              </select>
              <label style={{ display: 'inline-flex', alignItems: 'center', gap: 5, fontSize: 12, color: 'var(--text-secondary)' }}>
                Seeds
                <input
                  className="input mono"
                  style={{ width: 110 }}
                  value={seedsStr}
                  onChange={(e) => setSeedsStr(e.target.value)}
                />
              </label>
            </div>
            <button
              className="btn btn-primary"
              disabled={running || selectedAgents.length === 0}
              onClick={handleRun}
            >
              {running ? '并发 Rollout 运行中…' : '运行并发评测并落盘轨迹'}
            </button>
          </div>
        </div>

        {/* Live Leaderboard */}
        {report && (
          <div className="panel-surface" style={{ marginBottom: 16 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12, flexWrap: 'wrap', gap: 8 }}>
              <strong style={{ fontSize: 13.5 }}>RLVR 评测排行榜 (Pass@1)</strong>
              <div className="toolbar-group">
                <span className="pill mono">{report.total_episodes} Episodes</span>
                <span className="pill mono">{report.elapsed_s.toFixed(2)}s</span>
                <span className="pill pill-pass mono">{report.throughput_eps_per_s.toFixed(1)} eps/s</span>
              </div>
            </div>

            <table className="data-table">
              <thead>
                <tr>
                  <th>Agent / Model</th>
                  <th className="num-col">Pass@1</th>
                  <th className="num-col">Mean Reward</th>
                  <th className="num-col">Mean Steps</th>
                  <th className="num-col">Hard Violation %</th>
                  <th className="num-col">L1</th>
                  <th className="num-col">L2</th>
                  <th className="num-col">L3</th>
                  <th className="num-col">L4</th>
                </tr>
              </thead>
              <tbody>
                {report.leaderboard.map((row) => (
                  <tr key={row.model_name}>
                    <td className="mono" style={{ fontWeight: 600 }}>{row.model_name}</td>
                    <td className="num-col" style={{ color: row.pass_at_1 >= 0.9 ? 'var(--status-pass)' : 'var(--text-primary)', fontWeight: 600 }}>
                      {(row.pass_at_1 * 100).toFixed(1)}% ({row.passed}/{row.episodes})
                    </td>
                    <td className="num-col">{row.mean_reward.toFixed(3)}</td>
                    <td className="num-col">{row.mean_steps.toFixed(1)}</td>
                    <td className="num-col" style={{ color: row.hard_violation_rate > 0 ? 'var(--status-fail)' : 'var(--status-pass)' }}>
                      {(row.hard_violation_rate * 100).toFixed(1)}%
                    </td>
                    {(['L1', 'L2', 'L3', 'L4'] as const).map((tier) => (
                      <td key={tier} className="num-col">
                        {row.by_tier[tier] ? `${(row.by_tier[tier].pass_rate * 100).toFixed(0)}%` : '--'}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {/* Developer SDK & Deployment Integration Panel */}
        <div className="panel-surface">
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 10, marginBottom: 10 }}>
            <div className="toolbar-group">
              <strong style={{ fontSize: 13.5 }}>RLVR 环境接入方式</strong>
              <div className="segmented">
                <button className={sdkTab === 'gym' ? 'active' : ''} onClick={() => setSdkTab('gym')}>
                  Python / Gymnasium
                </button>
                <button className={sdkTab === 'mcp' ? 'active' : ''} onClick={() => setSdkTab('mcp')}>
                  MCP Server
                </button>
                <button className={sdkTab === 'docker' ? 'active' : ''} onClick={() => setSdkTab('docker')}>
                  Docker 并发部署
                </button>
              </div>
            </div>
            <button
              className="btn btn-sm"
              onClick={() => {
                void navigator.clipboard.writeText(SDK_SNIPPETS[sdkTab]);
                setCopied(true);
                setTimeout(() => setCopied(false), 1600);
              }}
            >
              {copied ? '已复制' : '复制代码'}
            </button>
          </div>
          <pre className="code-block" style={{ margin: 0 }}>{SDK_SNIPPETS[sdkTab]}</pre>
        </div>
      </div>
    </div>
  );
}
