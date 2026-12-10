import React, { useEffect, useRef, useState } from 'react';
import { api } from '../api';
import type { APDReadout, BeamSegment, EpisodeTrajectory, TrajectorySummary } from '../types';
import { OpticalBenchCanvas } from './OpticalBenchCanvas';

interface TrajectoriesViewProps {
  onOpenTrajectoryOnBench?: (episodeId: string, stepIdx: number) => void;
}

export function TrajectoriesView({ onOpenTrajectoryOnBench }: TrajectoriesViewProps) {
  const [items, setItems] = useState<TrajectorySummary[]>([]);
  const [stats, setStats] = useState<{
    total_trajectories: number;
    total_passed: number;
    total_steps: number;
    by_actor: Record<string, number>;
  } | null>(null);

  const [tierFilter, setTierFilter] = useState('');
  const [actorFilter, setActorFilter] = useState('');
  const [passFilter, setPassFilter] = useState('');

  const [selectedEp, setSelectedEp] = useState<EpisodeTrajectory | null>(null);
  const [replayIdx, setReplayIdx] = useState(0);
  const [replayBeams, setReplayBeams] = useState<BeamSegment[]>([]);
  const [replayApds, setReplayApds] = useState<APDReadout[]>([]);

  const [exportFmt, setExportFmt] = useState<'sft' | 'dpo' | 'grpo' | 'raw'>('sft');
  const [exportPreview, setExportPreview] = useState<{
    records: number;
    byte_size: number;
    preview_lines: string[];
  } | null>(null);
  const [loading, setLoading] = useState(false);

  type RequestFailure = { message: string; retry: () => void };
  const [failure, setFailure] = useState<RequestFailure | null>(null);
  const [exportFailure, setExportFailure] = useState<RequestFailure | null>(null);
  const listSeq = useRef(0), detailSeq = useRef(0), frameSeq = useRef(0), exportSeq = useRef(0);
  const selectedId = useRef('');
  function failed(e: unknown, retry: () => void) {
    setFailure({ message: e instanceof Error ? e.message : '读取轨迹失败', retry });
  }

  async function loadList() {
    const seq = ++listSeq.current;
    setLoading(true);
    setFailure(null);
    try {
      const res = await api.listTrajectories({
        tier: tierFilter || undefined, actor_type: actorFilter || undefined, passed: passFilter || undefined,
      });
      if (seq !== listSeq.current) return;
      setItems(res.items);
      setStats(res.stats);
      if (!res.items.some(item => item.episode_id === selectedId.current)) {
        void loadDetail(res.items[0]?.episode_id || '');
      }
    } catch (e) {
      if (seq === listSeq.current) failed(e, loadList);
    } finally {
      if (seq === listSeq.current) setLoading(false);
    }
  }

  async function loadFrame(epId: string, idx: number) {
    const seq = ++frameSeq.current;
    setReplayIdx(idx);
    setReplayBeams([]);
    setReplayApds([]);
    setFailure(null);
    try {
      const sim = await api.simulateTrajectoryStep(epId, idx);
      if (seq !== frameSeq.current) return;
      setReplayBeams(sim.simulation.beams);
      setReplayApds(sim.simulation.apds);
    } catch (e) {
      if (seq === frameSeq.current) failed(e, () => void loadFrame(epId, idx));
    }
  }

  async function loadDetail(epId: string) {
    const seq = ++detailSeq.current;
    ++frameSeq.current;
    selectedId.current = epId;
    setSelectedEp(null);
    setReplayBeams([]);
    setReplayApds([]);
    setFailure(null);
    if (!epId) return;
    try {
      const detail = await api.getTrajectory(epId);
      if (seq !== detailSeq.current) return;
      setSelectedEp(detail);
      if (detail.steps.length) void loadFrame(epId, detail.steps.length - 1);
    } catch (e) {
      if (seq === detailSeq.current) failed(e, () => void loadDetail(epId));
    }
  }

  function handleScrub(idx: number) {
    if (selectedEp?.steps.length) {
      void loadFrame(selectedEp.episode_id, Math.max(0, Math.min(selectedEp.steps.length - 1, idx)));
    }
  }

  async function deleteEpisode(epId: string) {
    try {
      await api.deleteTrajectory(epId);
      if (selectedId.current === epId) void loadDetail('');
      await loadList();
    } catch (e) {
      failed(e, () => void deleteEpisode(epId));
    }
  }

  async function loadExportPreview(fmt: typeof exportFmt) {
    const seq = ++exportSeq.current;
    setExportFailure(null);
    setExportFmt(fmt);
    setExportPreview(null);
    try {
      const res = await api.previewDatasetExport(fmt);
      if (seq === exportSeq.current) setExportPreview({
        records: res.meta.records, byte_size: res.byte_size, preview_lines: res.preview_lines,
      });
    } catch (e) {
      if (seq === exportSeq.current) setExportFailure({
        message: e instanceof Error ? e.message : '读取导出预览失败',
        retry: () => void loadExportPreview(fmt),
      });
    }
  }

  useEffect(() => {
    void loadList();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tierFilter, actorFilter, passFilter]);

  useEffect(() => {
    void loadExportPreview('sft');
  }, []);

  const currentStep = selectedEp?.steps[replayIdx] || null;

  return (
    <div className="page-scroll">
      <div className="page-container">
        <div className="page-header">
          <div>
            <h1 className="page-title">轨迹数据管线与回放实验室</h1>
            <p className="page-desc">
              自动汇总实验室人工操作、物理专家求解与基线模型轨迹，支持光学台逐帧复现，并一键导出 SFT、DPO 偏好对与 GRPO 组内奖励 JSONL 数据集。
            </p>
          </div>
          <button className="btn" onClick={loadList} disabled={loading}>
            刷新轨迹库
          </button>
        </div>

        {failure && <div role="alert" className="warning-strip">
          {failure.message} <button className="btn btn-sm" onClick={() => { setFailure(null); failure.retry(); }}>重试</button>
        </div>}
        {/* Summary KPI Strip */}
        <div className="kpi-strip">
          <div className="kpi-cell">
            <div className="kpi-label">已录制轨迹总数</div>
            <div className="kpi-value mono">{stats?.total_trajectories ?? 0}</div>
            <div className="kpi-sub">JSONL 持久化存储</div>
          </div>
          <div className="kpi-cell">
            <div className="kpi-label">RLVR 验证通过轨迹</div>
            <div className="kpi-value mono" style={{ color: 'var(--status-pass)' }}>
              {stats?.total_passed ?? 0}
            </div>
            <div className="kpi-sub">可直接用于 SFT / DPO Chosen</div>
          </div>
          <div className="kpi-cell">
            <div className="kpi-label">累计交互决策步数</div>
            <div className="kpi-value mono">{stats?.total_steps ?? 0}</div>
            <div className="kpi-sub">含 Thought / Action / Observation</div>
          </div>
          <div className="kpi-cell">
            <div className="kpi-label">来源构成</div>
            <div className="kpi-value mono" style={{ fontSize: 13, marginTop: 8 }}>
              {stats
                ? Object.entries(stats.by_actor)
                    .map(([k, v]) => `${k}:${v}`)
                    .join(' · ') || '暂无'
                : '--'}
            </div>
            <div className="kpi-sub">human / expert / heuristic / random</div>
          </div>
        </div>

        {/* Dataset Export Workbench */}
        <div className="panel-surface" style={{ marginBottom: 16 }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 10, marginBottom: 10 }}>
            <div className="toolbar-group">
              <strong style={{ fontSize: 13 }}>数据集导出管线</strong>
              <div className="segmented">
                {(
                  [
                    ['sft', 'SFT Tool-Use'],
                    ['dpo', 'DPO 偏好对'],
                    ['grpo', 'GRPO 组内奖励'],
                    ['raw', 'Raw 原始轨迹'],
                  ] as const
                ).map(([k, lbl]) => (
                  <button
                    key={k}
                    className={exportFmt === k ? 'active' : ''}
                    onClick={() => void loadExportPreview(k)}
                  >
                    {lbl}
                  </button>
                ))}
              </div>
            </div>
            <div className="toolbar-group">
              {exportPreview && (
                <span className="pill mono">
                  {exportPreview.records} 条记录 · {(exportPreview.byte_size / 1024).toFixed(1)} KB
                </span>
              )}
              <a
                className="btn btn-primary"
                href={`/api/datasets/export?fmt=${exportFmt}&download=true`}
                download={`liangguang_${exportFmt}.jsonl`}
                style={{ textDecoration: 'none' }}
              >
                下载 {exportFmt.toUpperCase()} JSONL
              </a>
            </div>
          </div>
          {exportFailure && <div role="alert" className="warning-strip">
            {exportFailure.message} <button className="btn btn-sm" onClick={exportFailure.retry}>重试导出预览</button>
          </div>}
          <div className="code-block" style={{ maxHeight: 130 }}>
            {exportPreview?.preview_lines.length
              ? exportPreview.preview_lines.map((l) => (l.length > 260 ? `${l.slice(0, 260)}…` : l)).join('\n')
              : '暂无符合导出条件的轨迹记录。请先在实验台完成一次挑战或前往“评测中心”运行一批并发轨迹。'}
          </div>
        </div>

        {/* Split Trajectory List & Interactive Step-by-Step Replayer */}
        <div className="traj-split">
          <div className="panel-surface" style={{ padding: 0, overflow: 'hidden' }}>
            <div style={{ padding: 10, borderBottom: '1px solid var(--border-subtle)', display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              <select className="select" style={{ flex: 1 }} value={tierFilter} onChange={(e) => setTierFilter(e.target.value)}>
                <option value="">全部层级</option>
                <option value="L1">L1 故障诊断</option>
                <option value="L2">L2 逆向设计</option>
                <option value="L3">L3 主动测量</option>
                <option value="L4">L4 端到端</option>
                <option value="L5">L5 前沿从零搭建</option>
                <option value="SANDBOX">自由实验台</option>
              </select>
              <select className="select" style={{ flex: 1 }} value={actorFilter} onChange={(e) => setActorFilter(e.target.value)}>
                <option value="">全部来源</option>
                <option value="human">human</option>
                <option value="expert">expert</option>
                <option value="heuristic">heuristic</option>
                <option value="random">random</option>
                <option value="agent">agent</option>
              </select>
              <select className="select" style={{ width: 92 }} value={passFilter} onChange={(e) => setPassFilter(e.target.value)}>
                <option value="">全部结果</option>
                <option value="true">仅 PASS</option>
                <option value="false">仅 FAIL</option>
              </select>
            </div>
            <div style={{ maxHeight: 540, overflowY: 'auto' }}>
              {items.length === 0 ? (
                <div style={{ padding: 20, color: 'var(--text-muted)', fontSize: 12.5 }}>
                  当前筛选条件下暂无轨迹。
                </div>
              ) : (
                items.map((it) => (
                  <div
                    key={it.episode_id}
                    onClick={() => void loadDetail(it.episode_id)}
                    style={{
                      padding: '9px 12px',
                      borderBottom: '1px solid var(--border-subtle)',
                      cursor: 'pointer',
                      background: selectedEp?.episode_id === it.episode_id ? 'var(--accent-soft)' : 'transparent',
                    }}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 6 }}>
                      <span className="mono" style={{ fontSize: 11.5, fontWeight: 600 }}>
                        {it.task_id}
                      </span>
                      <span className={`pill ${it.passed ? 'pill-pass' : 'pill-fail'}`}>
                        {it.passed ? 'PASS' : 'FAIL'} · {it.final_reward.toFixed(2)}
                      </span>
                    </div>
                    <div style={{ display: 'flex', justifyContent: 'space-between', marginTop: 4, fontSize: 11, color: 'var(--text-muted)' }}>
                      <span>
                        {it.tier} · {it.model_name} (seed={it.seed})
                      </span>
                      <span className="mono">{it.total_steps} 步</span>
                    </div>
                  </div>
                ))
              )}
            </div>
          </div>

          {/* Right: Interactive Step-by-Step Optical Bench Replayer */}
          <div className="panel-surface">
            {!selectedEp ? (
              <div style={{ padding: 24, color: 'var(--text-muted)' }}>从左侧选择一条轨迹进行光路逐帧回放。</div>
            ) : (
              <>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8, marginBottom: 12 }}>
                  <div>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                      <strong className="mono" style={{ fontSize: 13.5 }}>{selectedEp.task_id}</strong>
                      <span className={`pill pill-tier-${selectedEp.tier}`}>{selectedEp.tier}</span>
                      <span className={`pill ${selectedEp.passed ? 'pill-pass' : 'pill-fail'}`}>
                        {selectedEp.passed ? 'PASS' : 'FAIL'} · R={selectedEp.final_reward.toFixed(3)}
                      </span>
                    </div>
                    <div style={{ fontSize: 11.5, color: 'var(--text-muted)', marginTop: 2 }}>
                      Episode <span className="mono">{selectedEp.episode_id}</span> · Actor: {selectedEp.model_name} · Seed: {selectedEp.seed}
                    </div>
                  </div>
                  <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
                    {onOpenTrajectoryOnBench && selectedEp.steps.length > 0 && (
                      <button
                        className="btn btn-primary btn-sm"
                        onClick={() => onOpenTrajectoryOnBench(selectedEp.episode_id, replayIdx)}
                      >
                        载入实验台并生成搭建蓝图
                      </button>
                    )}
                    <button
                      className="btn btn-danger btn-sm"
                      onClick={() => void deleteEpisode(selectedEp.episode_id)}
                    >
                      删除轨迹
                    </button>
                  </div>
                </div>

                {selectedEp.steps.length > 0 && currentStep ? (
                  <>
                    {/* Scrubber Controls */}
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 10 }}>
                      <button className="btn btn-sm" disabled={replayIdx <= 0} onClick={() => void handleScrub(replayIdx - 1)}>
                        上一步
                      </button>
                      <input
                        type="range"
                        className="range-input"
                        min={0}
                        max={Math.max(0, selectedEp.steps.length - 1)}
                        value={replayIdx}
                        onChange={(e) => void handleScrub(Number(e.target.value))}
                      />
                      <button
                        className="btn btn-sm"
                        disabled={replayIdx >= selectedEp.steps.length - 1}
                        onClick={() => void handleScrub(replayIdx + 1)}
                      >
                        下一步
                      </button>
                      <span className="pill mono">
                        Step {currentStep.step_idx} / {selectedEp.steps.length}
                      </span>
                    </div>

                    <OpticalBenchCanvas
                      bench={currentStep.bench_snapshot}
                      beams={replayBeams}
                      apds={replayApds}
                      selectedId={null}
                      armedType={null}
                      photonFlow={false}
                      readOnly={true}
                      onSelect={() => {}}
                      onPlaceAt={() => {}}
                      onMoveComponent={() => {}}
                    />

                    <div
                      style={{
                        marginTop: 12,
                        display: 'grid',
                        gridTemplateColumns: '1fr 1fr',
                        gap: 10,
                      }}
                    >
                      <div style={{ background: 'var(--bg-app)', border: '1px solid var(--border-subtle)', borderRadius: 6, padding: 10 }}>
                        <div style={{ fontSize: 11.5, color: 'var(--text-muted)', marginBottom: 4 }}>
                          物理推理笔记 (Thought)
                        </div>
                        <div style={{ fontSize: 12.5, color: 'var(--text-primary)' }}>
                          {currentStep.thought || '（无推理备注）'}
                        </div>
                      </div>
                      <div style={{ background: 'var(--bg-app)', border: '1px solid var(--border-subtle)', borderRadius: 6, padding: 10 }}>
                        <div style={{ fontSize: 11.5, color: 'var(--text-muted)', marginBottom: 4 }}>
                          执行动作 (Action) · Reward {currentStep.reward.toFixed(3)}
                        </div>
                        <div className="mono" style={{ fontSize: 11.5, color: '#7dd3fc', wordBreak: 'break-all' }}>
                          {currentStep.action.action_type}({JSON.stringify(currentStep.action.params)})
                        </div>
                      </div>
                    </div>
                  </>
                ) : (
                  <div style={{ color: 'var(--text-muted)', fontSize: 12 }}>该轨迹没有录制动作步骤。</div>
                )}
              </>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
