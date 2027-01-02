import React, { useState } from 'react';
import { Plus, Network, ArrowRight } from 'lucide-react';
import {
  Panel,
  Intro,
  Button,
  Controls,
  Launcher,
  Table,
  Select,
  colors,
  policies,
  sources,
  fmt,
} from './shared';
function taskState(j) {
  if (j.end != null) return 'Completed';
  if (j.status === 'PREEMPTED') return 'Suspended';
  if (j.status === 'RUNNING') return 'Running';
  if (['QUEUED', 'SCHEDULED', 'WAITING'].includes(j.status)) return 'Queued';
  return j.status;
}
export function Timeline({ s, task, select }) {
  const rows = [...s.tasks].reverse(),
    t = rows.find((x) => x.task_id === task) || rows[0];
  const n = Math.max(12, Math.ceil(s.time_step / 6) * 6);
  if (!rows.length)
    return <p>Start a run or submit a task to populate the timeline.</p>;
  return (
    <>
      <div className="legend">
        {colors.map((c, i) => (
          <span key={i} style={{ color: c }}>
            ● GPU {i + 1}
          </span>
        ))}
        <span>Queued</span>
        <span className="red">Suspended</span>
        <b className="cursor-key">Step {s.time_step}</b>
      </div>
      <div className="timeline scroll">
        <div style={{ '--cursor': (100 * s.time_step) / n + '%' }}>
          <div>
            <b>Step</b>
            <div className="row">
              {Array.from({ length: 7 }, (_, i) => (
                <small key={i}>{(n * i) / 6}</small>
              ))}
            </div>
          </div>
          {rows.map((j) => (
            <button
              key={j.task_id}
              aria-pressed={t === j}
              onClick={() => select(j.task_id)}
            >
              <b>
                {j.task_id}
                <small className={'phase ' + taskState(j)}>
                  {taskState(j)}
                </small>
              </b>
              <div
                className="track"
                style={{ gridTemplateColumns: `repeat(${n},1fr)` }}
              >
                {j.track.map((g, i) => (
                  <i
                    key={i}
                    title={
                      'Step ' +
                      (i + j.arrival + 1) +
                      ' · ' +
                      (g > 0 ? 'GPU ' + g : g === -1 ? 'Suspended' : 'Queued')
                    }
                    style={{
                      gridColumn: j.arrival + i + 1,
                      background:
                        g > 0
                          ? colors[g - 1]
                          : g === -1
                            ? '#f87171'
                            : '#52647b',
                    }}
                  />
                ))}
              </div>
            </button>
          ))}
        </div>
      </div>
      <div className="legend">
        <b>{t.task_id}</b>
        {taskState(t)} · {t.progress}/{t.execution_steps} execution steps ·{' '}
        {t.preemptions} interruptions
      </div>
    </>
  );
}
export function Runs({ s }) {
  return (
    <Panel title="Run comparison" action={<small>Last six runs</small>}>
      {!s.comparisons.length ? (
        <p>
          Finish a preset run to save it here. Replay the same input with a
          second policy to compare. Reset retains this list.
        </p>
      ) : (
        <Table
          heads={[
            'Workload',
            'Scheduler',
            'Completed',
            'Steps',
            'Tasks / step',
            'Interventions',
          ]}
        >
          {s.comparisons.map((r, i) => (
            <tr key={i}>
              <td>{sources[r.source]}</td>
              <td>{policies[r.scheduler]}</td>
              <td>
                <div className="completion">
                  {r.completed} / {r.size}
                  <span>
                    <i style={{ width: (100 * r.completed) / r.size + '%' }} />
                  </span>
                  {fmt((100 * r.completed) / r.size, 0)}%
                </div>
              </td>
              <td>{r.steps}</td>
              <td>{fmt(r.completed / r.steps)}</td>
              <td>{r.interventions}</td>
            </tr>
          ))}
        </Table>
      )}
    </Panel>
  );
}
export default function Simulator(props) {
  const { s, post, task, select, go } = props;
  const [size, set] = useState(6),
    [profile, pick] = useState('Medium');
  const profiles = {
    Light: [1, 3],
    Medium: [2.2, 5],
    Heavy: [3.8, 8],
    Extreme: [7.5, 12],
  };
  const [gb, duration] = profiles[profile];
  return (
    <>
      <Intro
        title="Simulator"
        text={
          sources[s.source] +
          ' · ' +
          policies[s.scheduler] +
          ' · Step ' +
          s.time_step +
          ' / 60 · ' +
          s.future +
          ' future arrivals'
        }
      >
        <Controls {...props} />
      </Intro>
      <Panel title="Sample workload">
        <Launcher {...props} size={size} setSize={set} />
        <p>
          {s.time_step || s.running
            ? 'The scheduler above applies to the next sample. Reset to change the current policy.'
            : 'The selected scheduler applies to individual tasks and samples.'}{' '}
          A new sample clears the queue. Replay repeats the original preset and
          policy. Random events may differ.
        </p>
        <div className="buttons setup">
          <Select
            title="Individual task"
            items={Object.fromEntries(
              Object.entries(profiles).map(([k, [m, t]]) => [
                k,
                k + ' · ' + m + ' GB / ' + t + ' steps',
              ]),
            )}
            value={profile}
            onChange={pick}
          />
          <Button
            icon={Plus}
            onClick={() =>
              post('/api/tasks', {
                profile_name: profile,
                memory_required: gb,
                execution_time: duration,
              })
            }
          >
            Submit task
          </Button>
        </div>
        <p>
          Adding a task excludes the run from preset comparisons. Limit 24
          tasks.
        </p>
      </Panel>
      <Panel
        title="Execution timeline"
        action={
          <Button icon={Network} onClick={() => go(2)}>
            Inspect bids
          </Button>
        }
      >
        <Timeline {...props} />
      </Panel>
      <Panel
        title="Task ledger"
        action={<small>Time in simulation steps</small>}
      >
        <Table
          heads={[
            'Task',
            'State',
            'GPU',
            'GB',
            'Arrival',
            'Wait',
            'Duration',
            'Done',
            'Preemptions',
          ]}
        >
          {s.tasks.map((j) => (
            <tr key={j.task_id}>
              <td>
                <button
                  className="text"
                  onClick={() => {
                    select(j.task_id);
                    go(2);
                  }}
                >
                  {j.task_id}
                  <ArrowRight size={13} />
                </button>
              </td>
              <td>
                <span className={'phase ' + taskState(j)}>{taskState(j)}</span>
              </td>
              <td>{j.gpu ?? '—'}</td>
              <td>{fmt(j.requested_memory_gb)}</td>
              <td>{j.arrival}</td>
              <td>
                {j.first == null
                  ? s.time_step - j.arrival
                  : j.first - j.arrival - 1}
              </td>
              <td>{j.execution_steps}</td>
              <td>{j.end ?? '—'}</td>
              <td>{j.preemptions}</td>
            </tr>
          ))}
        </Table>
        <p>
          Wait counts whole steps before first execution. The ledger retains the
          last observed placement.
        </p>
      </Panel>
      <Runs s={s} />
    </>
  );
}
