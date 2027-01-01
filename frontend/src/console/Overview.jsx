import React, { useState } from 'react';
import {
  Activity,
  ArrowRight,
  Cpu,
  Layers,
  CheckCheck,
  Clock3,
  Play,
  Compass,
  MemoryStick,
  Thermometer,
  Radio,
  CalendarClock,
} from 'lucide-react';
import {
  Panel,
  Button,
  Intro,
  Kpis,
  colors,
  policies,
  status,
  fmt,
  Controls,
} from './shared';
export function Devices({ s, onSelect, chosen }) {
  return (
    <div className="devices">
      {s.gpus.map((g, i) => {
        const color = colors[i],
          risk = g.risk_score,
          state = status(g);
        return (
          <button
            key={g.id}
            className={'device ' + (chosen === i ? 'chosen' : '')}
            onClick={() => onSelect(i)}
            style={{ '--tone': color }}
          >
            <div className="row">
              <b>
                <Cpu size={18} /> GPU {String(g.id).padStart(2, '0')}
              </b>
              <small
                className={
                  'dot ' +
                  (g.crashed ? 'red' : g.is_quarantined ? 'yellow' : 'green')
                }
              >
                {state}
              </small>
            </div>
            <div className="usage">
              <strong>
                {fmt(g.utilization, 0)}
                <small>%</small>
              </strong>
              <span>Utilization</span>
              <svg viewBox="0 0 100 30" aria-hidden="true">
                <polyline
                  fill="none"
                  stroke={color}
                  strokeWidth="2"
                  vectorEffect="non-scaling-stroke"
                  points={s.samples
                    .map((r) => [r[0], r[i + 1]])
                    .map(([x, y]) => [
                      (100 * x) / Math.max(s.time_step, 1),
                      28 - y * 0.26,
                    ])
                    .join(' ')}
                />
              </svg>
            </div>
            <div className="row">
              <span>VRAM</span>
              <b>
                {fmt(g.allocated, 1)} / {g.capacity} GB
              </b>
            </div>
            <div className="meter">
              <div style={{ width: (g.allocated / g.capacity) * 100 + '%' }} />
            </div>
            <div className="row">
              <small>{fmt(g.capacity - g.allocated, 1)} GB free</small>
              <small>{g.running_tasks} running</small>
            </div>
            <div className="row baseline">
              <b>
                <Thermometer size={14} />
                {fmt(g.temperature, 0)}°C
              </b>
              <span
                className={
                  risk >= 0.85 ? 'red' : risk >= 0.5 ? 'yellow' : 'green'
                }
              >
                Risk {fmt(risk, 3)}
              </span>
            </div>
          </button>
        );
      })}
    </div>
  );
}
export function Allocation({ s, select, go }) {
  return (
    <Panel title="Memory allocation" action={<small>32 GB total</small>}>
      <div className="lanes">
        {s.gpus.map((g, i) => (
          <div key={g.id}>
            <b style={{ color: colors[i] }}>GPU {g.id}</b>
            <div>
              {s.tasks
                .filter((t) => t.gpu === g.id && t.end == null)
                .map((t) => (
                  <button
                    key={t.task_id}
                    title={t.task_id + ' · ' + t.requested_memory_gb + ' GB'}
                    onClick={() => {
                      select(t.task_id);
                      go(1);
                    }}
                    style={{
                      width: (t.requested_memory_gb / 8) * 100 + '%',
                      background: colors[i],
                    }}
                  >
                    {t.requested_memory_gb >= 1
                      ? '#' + Number(t.task_id.slice(-4))
                      : ''}
                  </button>
                ))}
            </div>
            <small>{fmt(g.allocated, 1)} GB</small>
          </div>
        ))}
      </div>
      <p>
        {s.tasks.length
          ? 'Select an allocated segment to inspect its task.'
          : 'Each lane represents 8 GB of simulated VRAM.'}
      </p>
    </Panel>
  );
}
export default function Overview(props) {
  const { s, show, load, go, selectGpu } = props;
  const tasks = s.tasks,
    done = tasks.filter((t) => t.end != null).length,
    running = s.gpus.reduce((a, g) => a + g.running_tasks, 0);
  return (
    <>
      <Intro
        title="Cluster overview"
        text="AETHERGRID simulates risk-aware GPU scheduling. Compare traditional and reinforcement learning policies under changing workloads, thermal limits and simulated failures."
      >
        <div className="buttons">
          <Button icon={Compass} onClick={() => show(0)}>
            Guide
          </Button>
          {s.running ||
          running ||
          tasks.some((t) => t.end == null) ||
          s.future ? (
            <Controls {...props} compact />
          ) : (
            <Button primary icon={Play} onClick={() => load()}>
              Start Sample Simulation
            </Button>
          )}
        </div>
      </Intro>
      <Kpis
        items={[
          [
            'Cluster utilization',
            fmt(s.gpus.reduce((a, g) => a + g.utilization, 0) / 4, 1),
            '%',
            Activity,
          ],
          ['Active tasks', running, '', Layers],
          ['Pending', tasks.length - done - running, '', Clock3],
          ['Completed', done, '', CheckCheck],
          [
            'Throughput',
            s.time_step ? fmt(done / s.time_step) : '—',
            'tasks/step',
            Radio,
          ],
        ]}
      />
      <div className="row section">
        <h2>Simulated GPUs</h2>
        <small>
          Step {s.time_step} / 60 · {policies[s.scheduler]}
        </small>
      </div>
      <Devices
        s={s}
        onSelect={(i) => {
          selectGpu(i);
          go(3);
        }}
      />
      <div className="split">
        <Allocation {...props} />
        <Panel
          title="Event stream"
          action={
            <button className="text" onClick={() => go(1)}>
              Simulator <ArrowRight size={14} />
            </button>
          }
        >
          <div className="events">
            {[...s.events].reverse().map((e, i) => (
              <div key={i}>
                <small>{e.time}</small>
                <i className={e.type} />
                {e.message}
              </div>
            ))}
          </div>
          {!s.time_step && !tasks.length && (
            <p>Start a sample to trace placements, completions and faults.</p>
          )}
        </Panel>
      </div>
    </>
  );
}
