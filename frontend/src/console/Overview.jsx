import React from 'react';
import {
  Activity,
  ArrowRight,
  Cpu,
  Layers,
  CheckCheck,
  Clock3,
  Play,
  Compass,
  SlidersHorizontal,
  Thermometer,
  Radio,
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
  Select,
} from './shared';
// Samples are [step, GPU 1, GPU 2, GPU 3, GPU 4]. Never invent a step-zero baseline.
function History({ samples, device }) {
  const cluster = device == null;
  const values = samples.map(([step, ...readings]) => [
    step,
    cluster
      ? readings.reduce((a, b) => a + b, 0) / readings.length
      : readings[device],
  ]);
  if (values.length < 2)
    return cluster ? (
      <p>
        {values.length
          ? 'First reading recorded. Advance one more step to see the trend.'
          : 'Start the six-task sample or step through the Simulator. History appears after two steps.'}
      </p>
    ) : (
      <small className="awaiting">
        {values.length ? '1 reading' : 'No history'}
      </small>
    );
  const start = values[0][0],
    end = values.at(-1)[0],
    peak = Math.max(...values.map((v) => v[1]));
  const description =
    'Steps ' +
    start +
    '–' +
    end +
    ' · Peak ' +
    fmt(peak, 1) +
    '% · Latest ' +
    fmt(values.at(-1)[1], 1) +
    '%';
  const plot = (
    <svg
      role="img"
      aria-label={description}
      viewBox="0 0 100 100"
      preserveAspectRatio="none"
    >
      <title>{description}</title>
      {cluster &&
        [2, 50, 98].map((y) => (
          <line
            key={y}
            x2="100"
            y1={y}
            y2={y}
            stroke="#303c4c"
            vectorEffect="non-scaling-stroke"
          />
        ))}
      <polyline
        fill="none"
        stroke="var(--tone, #34d399)"
        strokeWidth="2"
        vectorEffect="non-scaling-stroke"
        points={values
          .map(([x, y]) => [(100 * (x - start)) / (end - start), 98 - y * 0.96])
          .join(' ')}
      />
    </svg>
  );
  if (!cluster) return plot;
  return (
    <div className="cluster-plot">
      <small>
        100%
        <br />
        50%
        <br />
        0%
      </small>
      {plot}
      <div className="row">
        <small>Step {start}</small>
        <small>Peak {fmt(peak, 1)}%</small>
        <small>Step {end}</small>
      </div>
    </div>
  );
}
function Warnings({ limits, setLimits }) {
  const update = (key) => (value) =>
    setLimits((prev) => ({ ...prev, [key]: Number(value) }));
  return (
    <details className="warnings">
      <summary>
        <SlidersHorizontal size={15} />
        Warning levels
      </summary>
      <div className="buttons setup">
        <Select
          title="VRAM warning"
          items={{ 70: '70%', 80: '80%', 85: '85%', 90: '90%', 95: '95%' }}
          value={limits.memory}
          onChange={update('memory')}
        />
        <Select
          title="Temperature warning"
          items={{
            50: '50°C',
            60: '60°C',
            65: '65°C',
            70: '70°C',
            75: '75°C',
            80: '80°C',
          }}
          value={limits.temperature}
          onChange={update('temperature')}
        />
        <p>Display only for this tab. The simulator still trips at 85°C.</p>
      </div>
    </details>
  );
}
export function Devices({ s, onSelect, chosen, limits }) {
  return (
    <div className="devices">
      {s.gpus.map((g, i) => {
        const color = colors[i],
          risk = g.risk_score,
          state = status(g);
        const hot = g.temperature >= limits.temperature,
          full = (100 * g.allocated) / g.capacity >= limits.memory;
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
              <History samples={s.samples} device={i} />
            </div>
            <div className="row">
              <span className={full ? 'yellow' : ''}>
                {full ? 'High VRAM' : 'VRAM'}
              </span>
              <b>
                {fmt(g.allocated, 1)} / {g.capacity} GB
              </b>
            </div>
            <div
              className="meter"
              style={full ? { '--tone': '#fbbf24' } : undefined}
            >
              <div style={{ width: (g.allocated / g.capacity) * 100 + '%' }} />
            </div>
            <div className="row">
              <small>{fmt(g.capacity - g.allocated, 1)} GB free</small>
              <small>{g.running_tasks} running</small>
            </div>
            <div className="row baseline">
              <b
                className={hot ? (g.temperature >= 85 ? 'red' : 'yellow') : ''}
              >
                {hot && 'Hot '}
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
        text={
          !tasks.length
            ? 'Start with six tasks on four simulated GPUs. Follow their placement, then try a different scheduler or a thermal failure.'
            : 'Watch GPU reservations and utilization change as tasks run. Select a GPU to inspect its risk factors.'
        }
      >
        <div className="buttons">
          <Button icon={Compass} onClick={() => show(0)}>
            Guided tour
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
      <div className="cluster-stats">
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
        <div className="trend">
          <div>
            <b>Cluster utilization history</b>
            <small>Mean across four GPUs</small>
          </div>
          <History samples={s.samples} />
        </div>
      </div>
      <div className="row section">
        <h2>Simulated GPUs</h2>
        <small>
          Step {s.time_step} / 60 · {policies[s.scheduler]}
        </small>
        <Warnings {...props} />
      </div>
      <Devices
        limits={props.limits}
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
