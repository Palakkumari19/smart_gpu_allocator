import React, { useState } from 'react';
import { Play, ShieldAlert, RotateCcw } from 'lucide-react';
import {
  Panel,
  Intro,
  Button,
  Controls,
  Table,
  fmt,
  Details,
  label,
} from './shared';
import { Devices } from './Overview';
import { Timeline } from './Simulator';
export default function Faults(props) {
  const { s, load, post, gpu: i, selectGpu: set } = props,
    g = s.gpus[i];
  async function drill() {
    if (await load('sample', 6, 'round_robin', false)) {
      set(0);
      await post('/step');
      await post('/step');
    }
  }
  return (
    <>
      <Intro
        title="Fault & recovery"
        text="Interrupt simulated hardware in your session. Each intervention pauses the clock."
      >
        <Button primary icon={Play} onClick={drill}>
          Prepare recovery drill
        </Button>
      </Intro>
      <Devices limits={props.limits} s={s} chosen={i} onSelect={set} />
      <Panel
        title={'GPU ' + g.id + ' · Failure controls'}
        action={<Controls {...props} compact />}
      >
        <p>
          Prepare the drill, select a busy device and trigger a thermal trip.
          Step through five cooldown ticks or recover manually. The task keeps
          its memory reservation and progress.
        </p>
        <div className="buttons">
          {Object.entries({
            thermal: 'Thermal trip · 85°C',
            crash: 'Fail GPU',
            quarantine: 'Quarantine',
            migrate: 'Preempt & retry',
            recover: 'Recover',
          }).map(([key, name]) => (
            <Button
              key={key}
              disabled={key === 'migrate' && !g.running_tasks}
              onClick={() => post('/api/fault/' + i + '/' + key)}
            >
              {name}
            </Button>
          ))}
          <Button
            onClick={() =>
              post('/api/tasks', {
                memory_required: 7.5,
                execution_time: 12,
                profile_name: 'Extreme',
              })
            }
          >
            Queue 7.5 GB task
          </Button>
        </div>
        <div className="legend">
          Cooldown {g.timer} · Admission hold {g.hold} · Suspended{' '}
          {g.suspended.length} · Queue {g.queue_length} · Interventions{' '}
          {s.interventions}/12
        </div>
        <p>
          Quarantine blocks new placement for five steps. Retry releases one
          running task for reassignment and blocks its original GPU. Existing
          work can continue. Queue a large task to test cluster memory pressure.
        </p>
      </Panel>
      <Details title={'GPU ' + g.id + ' · Risk factors and history'}>
        <div className="rank">
          {Object.entries(g.risk_components || {}).map(([k, v]) => (
            <div key={k}>
              <span>{label(k)}</span>
              <div>
                <i style={{ width: 100 * v + '%' }} />
              </div>
              <strong>{fmt(v, 3)}</strong>
            </div>
          ))}
        </div>
        <p>
          GPU health · {g.risk_level} · Expected failure cost {fmt(g.efc, 4)} ·{' '}
          {g.reliability_history?.crash_events} crashes. Automatic quarantine at
          0.85 with recovery below 0.75. The manual hold is independent.
        </p>
        <Table
          heads={['Step', 'Mean risk', 'Peak risk', 'Mean EFC', 'Quarantined']}
        >
          {[...s.risk_monitoring.history].reverse().map((r) => (
            <tr key={r.step}>
              <td>{r.step}</td>
              <td>{fmt(r.cluster_avg_risk, 4)}</td>
              <td>{fmt(r.max_gpu_risk, 4)}</td>
              <td>{fmt(r.avg_efc, 4)}</td>
              <td>{r.quarantined_count}</td>
            </tr>
          ))}
        </Table>
      </Details>
      <Panel title="Progress by task">
        <Timeline {...props} />
      </Panel>
      <Panel title="Transition history">
        {s.transitions.length ? (
          <Table
            heads={[
              'Step',
              'GPU',
              'Event',
              'Task',
              'Progress',
              'Queue',
              'GB held',
            ]}
          >
            {s.transitions.map((e, k) => (
              <tr key={k}>
                <td>{e.step}</td>
                <td>{e.gpu}</td>
                <td>{e.action}</td>
                <td>{e.task || '—'}</td>
                <td>{e.progress ?? '—'}</td>
                <td>{e.queue}</td>
                <td>{fmt(e.memory)}</td>
              </tr>
            ))}
          </Table>
        ) : (
          <p>No interventions yet. Run a drill to inspect state changes.</p>
        )}
      </Panel>
    </>
  );
}
