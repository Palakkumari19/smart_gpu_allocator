import React, { useState } from 'react';
import {
  Panel,
  Intro,
  Button,
  Launcher,
  Controls,
  Source,
  Table,
  Details,
  policies,
  sources,
} from './shared';
import { Runs, Timeline } from './Simulator';
import data from './data/traces.json';
export default function Workloads(props) {
  const { s } = props,
    [src, set] = useState(s.source === 'video' ? 'video' : 'burst'),
    [size, limit] = useState(12),
    d = data[src],
    llm = src === 'burst',
    rows = d.rows.slice(0, size);
  return (
    <>
      <Intro
        title="Real workloads"
        text="Recorded inputs · Estimated resource needs · Simulated execution"
      />
      <Panel
        title="Dataset"
        action={
          <div className="buttons">
            {['burst', 'video'].map((k) => (
              <Button aria-pressed={src === k} key={k} onClick={() => set(k)}>
                {sources[k]}
              </Button>
            ))}
          </div>
        }
      >
        <p>
          {llm
            ? 'BurstGPT · Wang et al. · Production request and response token counts. A contiguous slice is compressed to an 11-step arrival window.'
            : 'UCI 335 · Deneke (2014) · CPU memory in KB and CPU time in seconds. No arrival timestamps exist. Two arrivals per step are modeled.'}
        </p>
        <div className="legend">
          {d.count.toLocaleString('en-US')} records · 24-row extract{' '}
          <Source
            href={
              llm
                ? 'https://github.com/HPMLL/BurstGPT'
                : 'https://doi.org/10.24432/C58C9K'
            }
          >
            Dataset and citation
          </Source>
          <Source href="https://creativecommons.org/licenses/by/4.0/">
            CC BY 4.0
          </Source>
        </div>
        <Launcher {...props} source={src} size={size} setSize={limit} />
        <p>
          Starting a replay replaces this simulation. Empirical quantiles map
          observed inputs to estimated memory and duration. Simulated faults are
          separate from the historical hazard overlay.
        </p>
      </Panel>
      <div className="two">
        {d.fields.map((f, i) => {
          const values = rows.map((r) => r.observed[i]),
            max = Math.max(...values, 1);
          return (
            <Panel
              title={f}
              key={f}
              action={<small>Peak {Math.max(...values)}</small>}
            >
              <div className="bars">
                {values.map((v, j) => (
                  <i
                    key={j}
                    title={'Record ' + (j + 1) + ' · ' + v}
                    style={{ height: (100 * v) / max + '%' }}
                  />
                ))}
              </div>
              <p>Observed values in replay order · {size} jobs</p>
            </Panel>
          );
        })}
      </div>
      <Details title="Arrival pattern and feature distributions">
        <p>Scheduled arrivals by step · {size} tasks</p>
        <div className="bars">
          {Array.from({ length: 12 }, (_, i) => {
            const count = rows.filter((r) => r.at === i).length;
            return (
              <i
                key={i}
                title={'Step ' + i + ' · ' + count}
                style={{ height: (100 * count) / size + '%' }}
              />
            );
          })}
        </div>
        <Table heads={['Observed feature', 'Minimum', 'Median', 'Maximum']}>
          {d.fields.map((f, i) => {
            const a = rows.map((r) => r.observed[i]).sort((x, y) => x - y);
            return (
              <tr key={f}>
                <td>{f}</td>
                <td>{a[0]}</td>
                <td>{(a[size / 2] + a[size / 2 - 1]) / 2}</td>
                <td>{a.at(-1)}</td>
              </tr>
            );
          })}
        </Table>
      </Details>
      <Details title="Inspect observed records and mapped tasks">
        <Table
          heads={[
            'Record',
            ...d.fields,
            'Offset (s)',
            'Arrival step',
            'Est. GB',
            'Est. steps',
          ]}
        >
          {rows.map((r) => (
            <tr key={r.index}>
              {[
                r.index,
                ...r.observed,
                r.seconds ?? '—',
                r.at,
                r.gb,
                r.steps,
              ].map((v, i) => (
                <td key={i}>{v}</td>
              ))}
            </tr>
          ))}
        </Table>
      </Details>
      <Panel
        title={'Active · ' + sources[s.source] + ' / ' + policies[s.scheduler]}
        action={<Controls {...props} />}
      >
        <p>
          {s.future} pending arrivals · Step {s.time_step}/60
        </p>
        <Timeline {...props} />
      </Panel>
      <Runs s={s} />
    </>
  );
}
