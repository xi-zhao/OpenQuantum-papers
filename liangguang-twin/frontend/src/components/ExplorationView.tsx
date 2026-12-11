import { useEffect, useRef, useState } from 'react';
import { api } from '../api';
import type { BenchState, ExplorationArena, ExplorationSessionSummary, ExplorationTrace } from '../types';
import { Evidence, Topology, verdicts } from './ExplorationPanels';

type Mode = 'frozen' | 'demo' | 'watch';
type OpenBench = (bench: BenchState) => Promise<void>;

function Notebook({
  trace,
  budget,
  live,
  onOpen,
}: {
  trace: ExplorationTrace;
  budget: number;
  live: boolean;
  onOpen: OpenBench;
}) {
  const rows = trace.history;
  const [cursor, setCursor] = useState<number | null>(live ? null : 0);
  const [playing, setPlaying] = useState(false);
  const [opening, setOpening] = useState(false);
  const [error, setError] = useState('');
  const index = Math.min(cursor ?? rows.length - 1, rows.length - 1);
  const step = rows[index];
  const bench = step?.bench_snapshot ?? trace.observation.current_bench_summary.bench;
  const remaining = (step?.budget_remaining ?? trace.observation.budget_remaining).photon_trials;
  const verdict = step?.verdict_card?.verdict;
  const status = verdict
    ? (verdicts[verdict] ?? verdict)
    : trace.done && index === rows.length - 1
      ? '探索结束 · 未封存'
      : '探索进行中';
  const select = (i: number) => {
    setPlaying(false);
    setCursor(i);
  };
  useEffect(() => {
    if (!playing) return;
    if (index >= rows.length - 1) {
      setPlaying(false);
      return;
    }
    const timer = window.setTimeout(() => setCursor(index + 1), 1300);
    return () => window.clearTimeout(timer);
  }, [playing, index, rows.length]);
  const open = async () => {
    setOpening(true);
    setError('');
    try {
      await onOpen(bench);
    } catch (err) {
      setError(String(err));
    } finally {
      setOpening(false);
    }
  };
  return (
    <>
      <div className="exp-summary">
        <span>
          记录步{' '}
          <b className="num-col">
            {step?.step_index ?? 0} / {rows.length}
          </b>
        </span>
        <span>
          剩余光子试次 <b className="num-col">{remaining.toLocaleString()}</b>
          <progress value={remaining} max={budget} aria-label="剩余光子试次" />
        </span>
        <span>
          器件 <b className="num-col">{bench.components.length}</b>
        </span>
        <strong className="exp-verdict">{status}</strong>
      </div>
      <div className="exp-columns">
        <aside className="exp-notes">
          <h2>实验记录本</h2>
          <div className="exp-controls">
            <button className="btn" disabled={index <= 0} onClick={() => select(index - 1)}>
              上一步
            </button>
            <button
              className="btn"
              disabled={rows.length < 2}
              onClick={() => {
                if (!playing && index >= rows.length - 1) setCursor(0);
                setPlaying(!playing);
              }}
            >
              {playing ? '暂停' : '播放'}
            </button>
            <button className="btn" disabled={index >= rows.length - 1} onClick={() => select(index + 1)}>
              下一步
            </button>
            {live && (
              <button
                className="btn"
                aria-pressed={cursor === null}
                onClick={() => {
                  setCursor(null);
                  setPlaying(false);
                }}
              >
                跟随最新
              </button>
            )}
          </div>
          {!step && <p>等待 Agent 的第一步动作。</p>}
          <ol className="exp-steps">
            {rows.map((r, i) => (
              <li key={r.step_index}>
                <button aria-current={index === i ? 'step' : undefined} onClick={() => select(i)}>
                  <span className="exp-step-head">
                    <span className="num-col">{String(r.step_index).padStart(2, '0')}</span>
                    <strong>{r.human_title}</strong>
                  </span>
                  <span>{r.human_summary}</span>
                  <small>
                    剩余 {r.budget_remaining.photon_trials.toLocaleString()} 试次 · 奖励 {r.reward}
                  </small>
                  {r.result.error_code && <code className="exp-error">{r.result.error_code}</code>}
                </button>
              </li>
            ))}
          </ol>
        </aside>
        <article className="exp-details">
          <section>
            <div className="exp-heading">
              <h2>光路拓扑</h2>
              <button className="btn" disabled={opening} onClick={open}>
                {opening ? '正在载入…' : '载入主实验台编辑 / 导出蓝图'}
              </button>
            </div>
            {error && <p role="alert">{error}</p>}
            <Topology bench={bench} />
          </section>
          <Evidence arena={trace.observation.arena_id} rows={rows.slice(0, index + 1)} />
        </article>
      </div>
    </>
  );
}

function LiveNotebook({
  session,
  step,
  refresh = 0,
  polling = false,
  finalTrace,
  budget,
  onOpen,
}: {
  session: string;
  step?: number;
  refresh?: number;
  polling?: boolean;
  finalTrace?: ExplorationTrace;
  budget: number;
  onOpen: OpenBench;
}) {
  const [trace, setTrace] = useState<ExplorationTrace>();
  const [error, setError] = useState('');
  useEffect(() => {
    if (finalTrace) return;
    const control = new AbortController();
    let timer: number;
    const read = async () => {
      try {
        const data = await api.explorationSession(session, control.signal);
        if (!control.signal.aborted) {
          setTrace(data);
          setError('');
        }
      } catch (err) {
        if (!control.signal.aborted) setError(String(err));
      } finally {
        if (polling && !control.signal.aborted) timer = window.setTimeout(read, 550);
      }
    };
    void read();
    return () => {
      control.abort();
      window.clearTimeout(timer);
    };
  }, [session, step, refresh, polling, finalTrace]);
  const notebook = finalTrace ?? trace;
  return (
    <>
      {error && !finalTrace && <p role="alert">{error}</p>}
      {notebook ? (
        <Notebook trace={notebook} budget={budget} live onOpen={onOpen} />
      ) : (
        <p>正在读取会话记录…</p>
      )}
    </>
  );
}

function Watch({ arenas, onOpen }: { arenas: ExplorationArena[]; onOpen: OpenBench }) {
  const [sessions, setSessions] = useState<ExplorationSessionSummary[]>([]);
  const [arena, setArena] = useState('');
  const [selected, setSelected] = useState('');
  const [refresh, setRefresh] = useState(0);
  const [error, setError] = useState('');
  const [loaded, setLoaded] = useState(false);
  useEffect(() => {
    const control = new AbortController();
    let timer: number;
    const poll = async () => {
      try {
        const data = await api.explorationSessions(control.signal);
        if (!control.signal.aborted) {
          setSessions(data);
          setLoaded(true);
          setError('');
        }
      } catch (err) {
        if (!control.signal.aborted) setError(String(err));
      } finally {
        if (!control.signal.aborted) timer = window.setTimeout(poll, 2000);
      }
    };
    void poll();
    return () => {
      control.abort();
      window.clearTimeout(timer);
    };
  }, [refresh]);
  const matches = sessions.filter((s) => !arena || s.arena_id === arena);
  const current = matches.find((s) => s.session_id === selected) ?? matches[0];
  useEffect(() => {
    if (current) setSelected(current.session_id);
  }, [current?.session_id]);
  return (
    <>
      <div className="exp-controls">
        <label>
          世界{' '}
          <select value={arena} onChange={(e) => setArena(e.target.value)}>
            <option value="">所有世界</option>
            {arenas.map((a) => (
              <option key={a.arena_id} value={a.arena_id}>
                {a.title}
              </option>
            ))}
          </select>
        </label>
        {current && (
          <label>
            在线会话{' '}
            <select value={current.session_id} onChange={(e) => setSelected(e.target.value)}>
              {matches.map((s) => (
                <option key={s.session_id} value={s.session_id}>
                  {arenas.find((a) => a.arena_id === s.arena_id)?.title} · {s.session_id.slice(0, 8)} ·{' '}
                  {s.done ? '已结束' : '进行中'}
                </option>
              ))}
            </select>
          </label>
        )}
        <button className="btn" onClick={() => setRefresh((n) => n + 1)}>
          立即刷新
        </button>
        <small>每 2 秒刷新</small>
      </div>
      {error && <p role="alert">{error}</p>}
      {current ? (
        <LiveNotebook
          key={current.session_id}
          session={current.session_id}
          step={current.step_index}
          refresh={refresh}
          budget={current.photon_budget}
          onOpen={onOpen}
        />
      ) : (
        <p>
          {loaded
            ? '当前没有匹配的在线会话。Agent 通过 REST 或连接到本服务的 MCP 开始探索后，会话将在此出现。'
            : '正在查询在线会话…'}
        </p>
      )}
    </>
  );
}

export function ExplorationView({ onOpen }: { onOpen: OpenBench }) {
  const [arenas, setArenas] = useState<ExplorationArena[]>([]);
  const [frozen, setFrozen] = useState<ExplorationTrace[]>([]);
  const [arena, setArena] = useState('arena_drift_polarimetry');
  const [mode, setMode] = useState<Mode>('frozen');
  const [id, setId] = useState('');
  const [demo, setDemo] = useState<ExplorationTrace>();
  const [running, setRunning] = useState(false);
  const [error, setError] = useState('');
  const [loadError, setLoadError] = useState('');
  const [reload, setReload] = useState(0);
  const generation = useRef(0);
  useEffect(() => {
    let active = true;
    api
      .explorationArenas()
      .then((data) => {
        if (active) setArenas(data);
      })
      .catch((err) => {
        if (active) setLoadError(String(err));
      });
    api
      .explorationTraces()
      .then((data) => {
        if (active) setFrozen(data.traces);
      })
      .catch((err) => {
        if (active) setLoadError(String(err));
      });
    return () => {
      active = false;
      generation.current++;
    };
  }, [reload]);
  const switchMode = (next: Mode) => {
    generation.current++;
    setMode(next);
    setId('');
    setDemo(undefined);
    setError('');
    setRunning(false);
  };
  const run = async (world = arena) => {
    switchMode('demo');
    const version = generation.current;
    setRunning(true);
    try {
      const session = await api.startExploration(world);
      if (generation.current !== version) return;
      setId(session.session_id);
      const result = await api.runExploration(session.session_id);
      if (generation.current === version) setDemo(result);
    } catch (err) {
      if (generation.current === version) setError(String(err));
    } finally {
      if (generation.current === version) setRunning(false);
    }
  };
  const trace = frozen.find((t) => t.observation.arena_id === arena);
  const budget = arenas.find((a) => a.arena_id === arena)?.photon_budget;
  return (
    <main className="exp-page">
      <div className="exp-wrap">
        <header className="exp-heading">
          <h1>Agent 探索</h1>
          <span className="exp-origin">合成隐藏实验台 · 离线演练</span>
        </header>
        <div className="exp-controls exp-modes">
          <button className="btn" aria-pressed={mode === 'frozen'} onClick={() => switchMode('frozen')}>
            冻结示范回放 (3 世界)
          </button>
          <button
            className="btn"
            aria-pressed={mode === 'demo'}
            disabled={running}
            onClick={() => void run()}
          >
            {running ? '示范探索运行中…' : '一键实时运行示范探索'}
          </button>
          <button className="btn" aria-pressed={mode === 'watch'} onClick={() => switchMode('watch')}>
            实时围观在线 Agent
          </button>
        </div>
        {loadError && (
          <p role="alert">
            {loadError}{' '}
            <button
              className="btn"
              onClick={() => {
                setLoadError('');
                setReload((n) => n + 1);
              }}
            >
              重新读取
            </button>
          </p>
        )}
        {mode === 'watch' ? (
          <Watch arenas={arenas} onOpen={onOpen} />
        ) : (
          <>
            <label>
              探索世界{' '}
              <select
                value={arena}
                onChange={(e) => {
                  setArena(e.target.value);
                  if (mode === 'demo') void run(e.target.value);
                }}
              >
                {arenas.map((a) => (
                  <option key={a.arena_id} value={a.arena_id}>
                    {a.title}
                  </option>
                ))}
              </select>
            </label>
            {error && <p role="alert">{error}</p>}
            {mode === 'frozen' && trace && budget ? (
              <Notebook
                key={mode + arena + id}
                trace={trace}
                budget={budget}
                live={false}
                onOpen={onOpen}
              />
            ) : mode === 'demo' && id && budget ? (
              <LiveNotebook
                key={id}
                session={id}
                polling={running}
                finalTrace={demo}
                budget={budget}
                onOpen={onOpen}
              />
            ) : (
              !error && !loadError && <p>{mode === 'frozen' && frozen.length && !trace
                ? '该世界提供实时示范。点击「一键实时运行示范探索」查看本次轨迹。'
                : '正在读取探索记录…'}</p>
            )}
          </>
        )}
      </div>
    </main>
  );
}
