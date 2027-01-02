import React, { useState } from 'react';
import {
  ArrowUpRight,
  ChevronDown,
  Pause,
  Play,
  RotateCcw,
  SkipForward,
  Repeat2,
} from 'lucide-react';
export const repo = 'https://github.com/Palakkumari19/smart_gpu_allocator';
export const docs = repo + '/blob/deployment/render/';
export const colors = ['#34d399', '#60a5fa', '#b197fc', '#fbbf24'];
export const policies = {
  marl: 'Risk-aware MARL',
  rl: 'Single-agent RL',
  fcfs: 'FCFS',
  round_robin: 'Round Robin',
  least_loaded: 'Least Loaded',
  random: 'Random',
};
export const sources = {
  sample: 'Sample mix',
  video: 'UCI video',
  burst: 'BurstGPT',
  individual: 'Individual jobs',
};
export const fmt = (x, n = 2) => (x == null ? '—' : Number(x).toFixed(n));
export const label = (s) => String(s).replaceAll('_', ' ');
export const status = (g) =>
  g.crashed
    ? 'Recovering'
    : g.is_quarantined
      ? 'Quarantined'
      : g.running_tasks
        ? 'Running'
        : g.queue_length
          ? 'Queued'
          : 'Available';
export function Button({ icon: Icon, children, primary = false, ...props }) {
  return (
    <button className={primary ? 'primary' : ''} {...props}>
      {Icon && <Icon size={16} />}
      {children}
    </button>
  );
}
export function Select({ title, value, onChange, items, disabled = false }) {
  return (
    <label className="pick">
      {title}
      <select
        disabled={disabled}
        value={value}
        onChange={(e) => onChange(e.target.value)}
      >
        {Object.entries(items).map(([k, v]) => (
          <option key={k} value={k}>
            {v}
          </option>
        ))}
      </select>
    </label>
  );
}
export function Source({ href, children }) {
  return (
    <a className="source" target="_blank" rel="noreferrer" href={href}>
      {children} <ArrowUpRight size={14} />
    </a>
  );
}
export function Panel({ title, action, children, extra = '' }) {
  return (
    <section className={'panel ' + extra}>
      <div className="row">
        <h2>{title}</h2>
        {action}
      </div>
      {children}
    </section>
  );
}
export function Intro({ title, text, children }) {
  return (
    <div className="row intro">
      <div>
        <h1>{title}</h1>
        <p>{text}</p>
      </div>
      {children}
    </div>
  );
}
export function Kpis({ items }) {
  return (
    <div className="kpis">
      {items.map(([name, value, unit, Icon]) => (
        <div key={name}>
          <span>
            {Icon && <Icon size={15} />}
            {name}
          </span>
          <strong>{value}</strong> <small>{unit}</small>
        </div>
      ))}
    </div>
  );
}
export function Details({ title, children }) {
  return (
    <details>
      <summary>
        {title} <ChevronDown size={16} />
      </summary>
      <div>{children}</div>
    </details>
  );
}
export function Table({ heads, children }) {
  return (
    <div className="scroll" tabIndex={0}>
      <table>
        <thead>
          <tr>
            {heads.map((x) => (
              <th key={x.key || x}>{x}</th>
            ))}
          </tr>
        </thead>
        <tbody>{children}</tbody>
      </table>
    </div>
  );
}
export function Controls({ s, post, load, compact = false }) {
  const finished = s.time_step >= 60;
  return (
    <div className="buttons">
      <Button
        primary
        icon={s.running ? Pause : Play}
        disabled={finished}
        onClick={() => post(s.running ? '/pause' : '/start')}
      >
        {s.running ? 'Pause' : s.time_step ? 'Resume' : 'Start'}
      </Button>
      <Button
        disabled={finished || s.running}
        icon={SkipForward}
        onClick={() => post('/step')}
      >
        Step
      </Button>
      {!compact && s.size > 0 && (
        <Button
          icon={Repeat2}
          onClick={() => load(s.source, s.size, s.scheduler)}
        >
          Replay
        </Button>
      )}
      <Button icon={RotateCcw} onClick={() => post('/reset')}>
        Reset
      </Button>
    </div>
  );
}
export function Launcher({ s, load, post, source = 'sample', size, setSize }) {
  const [draft, set] = useState(null);
  const current = source === 'sample' && s.time_step === 0 && !s.running;
  const policy = current ? s.scheduler : (draft ?? s.scheduler);
  function choose(scheduler) {
    if (current) {
      set(null);
      post('/set-scheduler', { scheduler });
    } else set(scheduler);
  }
  return (
    <div className="buttons setup">
      <Select
        title={current ? 'Scheduler' : 'Next run scheduler'}
        value={policy}
        onChange={choose}
        items={policies}
      />
      <Select
        title="Intensity"
        value={size}
        onChange={(v) => setSize(Number(v))}
        items={{
          6: 'Light · 6 tasks',
          12: 'Medium · 12 tasks',
          24: 'Heavy · 24 tasks',
        }}
      />
      <Button primary icon={Play} onClick={() => load(source, size, policy)}>
        {source === 'sample' ? 'Start new sample' : 'Start new replay'}
      </Button>
    </div>
  );
}
