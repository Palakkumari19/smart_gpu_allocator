import React, { useState } from 'react';
import {
  PanelsTopLeft,
  Cloud,
  Workflow,
  Layers,
  BrainCircuit,
  Cpu,
  ShieldCheck,
  Radio,
  Container,
  ChartColumn,
  ArrowRight,
} from 'lucide-react';
import { Panel, Intro, Details, Source, docs } from './shared';
const nodes = [
  [
    PanelsTopLeft,
    'React console',
    'A same-origin client posts controls and receives versioned snapshots. Reconnect uses increasing delays up to ten seconds. A refresh can reuse a valid HttpOnly session cookie.',
  ],
  [
    Cloud,
    'FastAPI',
    'POST /api/tasks validates memory and execution bounds. A session owns its simulator. Each browser context receives an unpredictable cookie, shared by tabs in that context.',
  ],
  [
    Workflow,
    'Tick worker',
    'One asynchronous loop advances running sessions about once per second. Commands mutate state without yielding inside a step. A run stops when work drains or 60 steps elapse.',
  ],
  [
    Layers,
    'Task registry',
    'An RLock protects task metadata and assignment indexes. Nested queue operations can reacquire it on the same thread. The step lock serializes admission with simulation transitions.',
  ],
  [
    BrainCircuit,
    'Policy',
    'Each queued task reaches one of six policies. MARL ranks eligible accept bids using state, Q values, performance, risk and expected failure cost.',
  ],
  [
    Cpu,
    'GPU reservation',
    'Allocation locks the queue before the GPU, checks status, prior owner and available memory, then reserves capacity. Failed registration rolls back. Suspended tasks retain their reservation until recovery or release for retry.',
  ],
  [
    ShieldCheck,
    'Risk engine',
    'Thermal, memory, history and workload signals update simulated device risk. Quarantine blocks new work at 0.85. Natural recovery is checked below 0.75. A manual hold is separate.',
  ],
  [
    Radio,
    'WebSocket',
    'The socket observes session version changes and sends a full snapshot only when it changes. React replaces its view from that snapshot. A reconnect gets the current state immediately.',
  ],
  [
    Container,
    'Docker service',
    'Node builds the interface. One non-root Python worker serves static files, REST and sockets on one port. Multiple replicas would require shared session routing or external state.',
  ],
  [
    ChartColumn,
    'Offline studies',
    'Local loaders and calibration map measured inputs into simulated tasks. Analysis groups historical runs by seed and condition. Only compact, precomputed extracts enter the public dashboard.',
  ],
];
export default function Architecture() {
  const [idx, set] = useState(0),
    [Icon, title, text] = nodes[idx];
  return (
    <>
      <Intro
        title="System architecture"
        text="Follow one task from the browser to a simulated device and back. Select a component to inspect its responsibility."
      />
      <Panel
        title="Public request path"
        action={<small>Single process · CPU</small>}
      >
        <div className="graph">
          {nodes.map(([Symbol, name], i) => (
            <button aria-pressed={idx === i} key={name} onClick={() => set(i)}>
              <Symbol size={20} />
              <span>
                <small>
                  {i < 8 ? '0' + (i + 1) : i === 8 ? 'Runtime' : 'Offline'}
                </small>
                {name}
              </span>
              {i < 7 && <ArrowRight size={14} />}
            </button>
          ))}
        </div>
        <div className="tour">
          <h2>
            <Icon size={18} />
            {title}
          </h2>
          <p>{text}</p>
        </div>
      </Panel>
      <Details title="Concurrency and duplicate prevention">
        <p>
          The stress test starts four submission threads and joins them before
          stepping. The public loop schedules sessions serially. Queue and GPU
          RLocks protect nested state changes. A task already assigned cannot be
          admitted twice. Migration releases its old reservation before retry,
          and recovery checks queue membership.
        </p>
      </Details>
      <Details title="Local research server and public deployment">
        <p>
          backend.server shares a simulation across clients, supports uploads
          and full benchmark runs, and broadcasts to connected clients.
          backend.demo runs bounded, separate browser sessions. Local Vite
          exposes the console via a mounted demo API and the research tools at
          /local. Production excludes the research server.
        </p>
      </Details>
      <div className="buttons">
        {['backend', 'simulation', 'schedulers', 'evaluation'].map((k) => (
          <Source key={k} href={docs.replace('/blob/', '/tree/') + k}>
            {k}
          </Source>
        ))}
      </div>
    </>
  );
}
