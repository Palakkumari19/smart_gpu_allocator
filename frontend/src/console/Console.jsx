import React, { lazy, Suspense, useEffect, useState } from 'react';
import {
  LayoutDashboard,
  Activity,
  Network,
  ShieldAlert,
  Database,
  ChartNoAxesCombined,
  BookOpen,
  Workflow,
  PanelLeft,
  CodeXml,
  FileText,
  Menu,
  X,
  ChevronRight,
  Box,
  ArrowRight,
  CircleHelp,
  Server,
  Play,
  WifiOff,
} from 'lucide-react';
import socket, { base } from '../services/websocket';
import Overview from './Overview';
import { Button, repo, docs, policies } from './shared';
import './console.css';
const pages = [
  ['overview', 'Overview', LayoutDashboard, Overview],
  ['simulator', 'Simulator', Activity, lazy(() => import('./Simulator'))],
  ['agents', 'Agent Intelligence', Network, lazy(() => import('./Agents'))],
  ['faults', 'Fault & Recovery', ShieldAlert, lazy(() => import('./Faults'))],
  ['workloads', 'Real Workloads', Database, lazy(() => import('./Workloads'))],
  [
    'benchmarks',
    'Benchmarks',
    ChartNoAxesCombined,
    lazy(() => import('./Benchmarks')),
  ],
  ['research', 'Research', BookOpen, lazy(() => import('./Research'))],
  [
    'architecture',
    'Architecture',
    Workflow,
    lazy(() => import('./Architecture')),
  ],
];
const route = () =>
  pages.findIndex(([id]) => location.pathname.split('/')[1] === id);
const tour = [
  [
    'Run a sample',
    'Start six tasks on four simulated GPUs. Watch the allocation lanes fill and follow each placement in the event stream.',
  ],
  [
    'Follow the queue',
    'Pause or advance a single step. Select a task to see when it started and how much work it has finished.',
  ],
  [
    'Inspect a bid',
    'Open a task decision to see all four candidates, memory constraints and risk penalties.',
  ],
  [
    'Interrupt a task',
    'Run the recovery drill, suspend an active GPU and advance through its cooldown.',
  ],
  [
    'Replay a trace',
    'Choose observed token counts or CPU transcodes, then run the same inputs with another policy.',
  ],
  [
    'Check the evidence',
    'Compare the earlier workload and stress tests, then visit Research for the registered outcome.',
  ],
];
function Mark() {
  return (
    <svg width="29" height="30" viewBox="0 0 32 32" aria-hidden="true">
      <path fill="#34d399" d="M16 1 31 28H24L16 13 8 28H1Z" />
      <path fill="#96f8d4" d="m16 19 5 9H11Z" />
    </svg>
  );
}
export default function Console() {
  const [idx, setIdx] = useState(Math.max(0, route())),
    [mini, collapse] = useState(false),
    [open, drawer] = useState(false),
    [guide, show] = useState(null);
  const [s, snap] = useState(null),
    [connection, setConnection] = useState('Connecting'),
    [error, alert] = useState('');
  const [gpu, selectGpu] = useState(0);
  const [limits, setLimits] = useState({ memory: 85, temperature: 70 });
  const [task, select] = useState(null);
  const [id, title, , Page] = pages[idx];
  const online = connection === 'Connected';
  function go(i) {
    history.pushState(null, '', '/' + pages[i][0]);
    setIdx(i);
    drawer(false);
    window.scrollTo(0, 0);
  }
  useEffect(() => {
    const pop = () => setIdx(Math.max(0, route()));
    const esc = (e) => {
      if (e.key === 'Escape') {
        drawer(false);
        show(null);
      }
    };
    window.addEventListener('popstate', pop);
    window.addEventListener('keydown', esc);
    socket.connect(snap, setConnection);
    return () => {
      socket.disconnect();
      window.removeEventListener('popstate', pop);
      window.removeEventListener('keydown', esc);
    };
  }, []);
  useEffect(() => {
    document.title = title + ' · AETHERGRID';
  }, [title]);
  async function post(path, data = {}) {
    alert('');
    try {
      const res = await fetch(base + path, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(data),
        signal: AbortSignal.timeout(10000),
      });
      const result = await res.json();
      if (!res.ok)
        throw Error(
          typeof result.detail === 'string'
            ? result.detail
            : 'Invalid request. Check the inputs.',
        );
      return result;
    } catch (e) {
      alert(e.message);
    }
  }
  const load = (
    source = 'sample',
    size = 6,
    scheduler = s.scheduler,
    run = true,
  ) => {
    select(null);
    return post('/api/replay', { source, size, scheduler, run });
  };
  return (
    <div className={'ag' + (mini ? ' mini' : '') + (open ? ' drawer' : '')}>
      {open && (
        <button
          aria-label="Close navigation"
          className="scrim"
          onClick={() => drawer(false)}
        />
      )}
      <aside>
        <a
          href="/overview"
          onClick={(e) => {
            e.preventDefault();
            go(0);
          }}
          className="brand"
          aria-label="Aethergrid overview"
        >
          <Mark />
          <b>AETHERGRID</b>
        </a>
        <nav>
          {pages.map(([key, name, Icon], i) => (
            <React.Fragment key={key}>
              {{ 0: 'Workspace', 4: 'Evaluation', 7: 'System' }[i] && (
                <h3>{{ 0: 'Workspace', 4: 'Evaluation', 7: 'System' }[i]}</h3>
              )}
              <a
                title={name}
                aria-current={idx === i ? 'page' : undefined}
                href={'/' + key}
                onClick={(e) => {
                  if (!e.metaKey && !e.ctrlKey) {
                    e.preventDefault();
                    go(i);
                  }
                }}
              >
                <Icon size={18} />
                <span>{name}</span>
              </a>
            </React.Fragment>
          ))}
        </nav>
        <div className="foot">
          {!import.meta.env.VITE_PUBLIC_DEMO && (
            <a href="/local">
              <Box size={17} />
              <span>Local research tools</span>
            </a>
          )}
          <button
            onClick={() => {
              show(0);
              drawer(false);
              go(0);
            }}
            title="Guided tour"
          >
            <CircleHelp size={17} />
            <span>Guided tour</span>
          </button>
          <div>
            <Server size={17} />
            <span>
              CPU simulation<small>4 virtual GPUs · 32 GB</small>
            </span>
          </div>
        </div>
      </aside>
      <div className="workspace">
        <header>
          <button
            aria-label="Toggle sidebar"
            className="icon wide"
            onClick={() => collapse(!mini)}
          >
            <PanelLeft size={18} />
          </button>
          <button
            aria-label="Open navigation"
            className="icon narrow"
            onClick={() => drawer(true)}
          >
            <Menu size={20} />
          </button>
          <b className="word">AETHERGRID</b>
          <ChevronRight size={14} className="word" />
          <strong>{title}</strong>
          <div className="right">
            <span
              className={'dot ' + (online ? 'green' : 'yellow')}
              title={connection}
            >
              {online ? 'Connected' : connection}
            </span>
            <span>
              {!s
                ? 'Waiting'
                : s.running
                  ? 'Running'
                  : s.time_step >= 60
                    ? 'At limit'
                    : s.tasks.some((t) => t.end == null) || s.future
                      ? 'Paused'
                      : s.time_step
                        ? 'Finished'
                        : 'Ready'}
            </span>
            <b>
              {policies[s?.scheduler] || '—'}
              {['marl', 'rl'].includes(s?.scheduler) && (
                <span title="Initial Q tables · learning disabled">
                  {' '}
                  · Untrained
                </span>
              )}
            </b>
            <a
              title="Documentation"
              aria-label="Documentation"
              href={docs + 'README.md'}
              target="_blank"
              rel="noreferrer"
            >
              <FileText size={17} />
            </a>
            <a
              title="GitHub"
              aria-label="GitHub"
              href={repo}
              target="_blank"
              rel="noreferrer"
            >
              <CodeXml size={18} />
            </a>
          </div>
        </header>
        <main>
          {guide != null && (
            <div className="tour row">
              <div>
                <b>
                  {guide + 1} / 6 · {tour[guide][0]}
                </b>
                <p>{tour[guide][1]}</p>
              </div>
              <div className="buttons">
                <Button
                  icon={ArrowRight}
                  onClick={() => {
                    if (guide === 5) show(null);
                    else {
                      go(guide + 1);
                      show(guide + 1);
                    }
                  }}
                >
                  {guide === 5 ? 'Finish' : 'Next'}
                </Button>
                <Button
                  aria-label="Close guide"
                  icon={X}
                  onClick={() => show(null)}
                />
              </div>
            </div>
          )}
          {error && (
            <div className="row warning" role="alert">
              {error}
              <Button icon={X} aria-label="Dismiss" onClick={() => alert('')} />
            </div>
          )}
          {!online && (
            <div className="warning" role="status">
              <WifiOff size={16} /> {connection} ·{' '}
              {connection.includes('expired')
                ? 'Reload to begin a new session.'
                : 'The simulator can take a minute to wake up. Saved research remains available.'}
            </div>
          )}
          <Suspense fallback={<p role="status">Loading {title}…</p>}>
            {(s && online) || idx >= 5 ? (
              <Page
                key={id}
                {...{
                  s,
                  post,
                  go,
                  load,
                  task,
                  select,
                  show,
                  gpu,
                  selectGpu,
                  limits,
                  setLimits,
                }}
              />
            ) : (
              <p>Waiting for a live snapshot…</p>
            )}
          </Suspense>
        </main>
      </div>
    </div>
  );
}
