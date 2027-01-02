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
  fmt,
  sources,
} from './shared';
import { Runs, Timeline } from './Simulator';
import data from './data/traces.json';
const number = (v) => v.toLocaleString('en-US', { maximumFractionDigits: 3 });
function Bars({ values, axis, unit, offset = 1, selected, onSelect }) {
  const [hover, setHover] = useState(null);
  const peak = Math.max(...values),
    end = values.length - 1;
  const active = hover != null && hover <= end ? hover : null;
  const describe = (i) =>
    axis + ' ' + (i + offset) + ' · ' + number(values[i]) + ' ' + unit;
  return (
    <div className="observations">
      <small>
        {number(peak)}
        <br />0
      </small>
      <div className="columns" onMouseLeave={() => setHover(null)}>
        {values.map((v, i) => (
          <button
            key={i}
            aria-label={describe(i)}
            aria-pressed={onSelect ? selected === i : undefined}
            onMouseEnter={() => setHover(i)}
            onFocus={() => setHover(i)}
            onBlur={() => setHover(null)}
            onClick={() => {
              setHover(i);
              onSelect?.(i);
            }}
          >
            <i style={{ height: peak ? (100 * v) / peak + '%' : 0 }} />
          </button>
        ))}
        {active !== null && (
          <output
            style={{
              left: (100 * active) / end + '%',
              transform: 'translateX(-' + (100 * active) / end + '%)',
            }}
          >
            {describe(active)}
          </output>
        )}
      </div>
      <div className="row">
        <small>{offset}</small>
        <small>
          {axis} · {unit}
        </small>
        <small>{end + offset}</small>
      </div>
    </div>
  );
}
export default function Workloads(props) {
  const { s } = props,
    [src, set] = useState(s.source === 'video' ? 'video' : 'burst'),
    [size, limit] = useState(12),
    [index, inspect] = useState(0),
    d = data[src],
    llm = src === 'burst',
    rows = d.rows.slice(0, size),
    selected = rows[index],
    units = llm ? ['tokens', 'tokens'] : ['KB', 'seconds'],
    active =
      s.tasks.length || s.future
        ? sources[s.source] + ' · ' + policies[s.scheduler]
        : 'No workload loaded';
  return (
    <>
      <Intro
        title="Real workloads"
        text={'Active workload · ' + active + ' · Step ' + s.time_step + '/60'}
      />
      <Panel
        title={'Preview · ' + sources[src]}
        action={
          <div className="buttons">
            {['burst', 'video'].map((k) => (
              <Button
                aria-pressed={src === k}
                key={k}
                onClick={() => {
                  set(k);
                  inspect(0);
                }}
              >
                {sources[k]}
              </Button>
            ))}
          </div>
        }
      >
        <p>
          {llm
            ? 'BurstGPT · Wang et al. (2025) · Production request and response token counts. Source rows 20,000–20,023 (zero-based) map to arrival offsets 0–10.'
            : 'UCI 335 · Deneke (2014) · CPU memory in KB and CPU time in seconds. Seed 42 selects 24 records without timestamps. Two arrivals per step are modeled.'}
        </p>
        <div className="legend">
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
        <div className="legend summary-line">
          <span>
            Source <b>{number(d.count)} records</b>
          </span>
          <span>
            Extract <b>{d.rows.length} records</b>
          </span>
          <span>
            Next replay <b>{size} jobs</b>
          </span>
          <span>
            Mean estimated VRAM{' '}
            <b>{fmt(rows.reduce((n, r) => n + r.gb, 0) / size)} GB</b>
          </span>
        </div>
        <Launcher
          {...props}
          source={src}
          size={size}
          setSize={(v) => {
            limit(v);
            inspect(0);
          }}
        />
        <p>
          Preview changes leave the active run untouched. Start a new replay to
          replace it.
        </p>
      </Panel>
      <div className="two">
        {d.fields.map((f, i) => {
          const values = rows.map((r) => r.observed[i]);
          return (
            <Panel
              title={f}
              key={f}
              action={
                <small>
                  Peak {number(Math.max(...values))} {units[i]}
                </small>
              }
            >
              <Bars
                values={values}
                unit={units[i]}
                axis="Record"
                selected={index}
                onSelect={inspect}
              />
            </Panel>
          );
        })}
      </div>
      <div className="mapping">
        <b>Record {index + 1} · Select a bar to inspect a different input</b>
        <div className="legend">
          <span>
            Observed{' '}
            <b>
              {number(selected.observed[0])} {llm ? 'request tokens' : 'KB'} +{' '}
              {number(selected.observed[1])} {llm ? 'response tokens' : 's CPU'}
            </b>
          </span>
          <span>→ Empirical quantiles →</span>
          <span>
            Estimated{' '}
            <b>
              {selected.gb} GB · {selected.steps} steps
            </b>
          </span>
        </div>
        <p>
          {llm
            ? 'Total tokens determine memory. Response tokens determine duration.'
            : 'Log CPU memory determines VRAM. CPU time determines duration.'}{' '}
          Arrival offset {selected.at}. Simulated faults are independent of the
          historical hazard overlay.
        </p>
      </div>
      <Details title="Arrival pattern and feature distributions">
        <p>Scheduled arrivals · {size} tasks</p>
        <Bars
          values={Array.from(
            { length: llm ? 11 : 12 },
            (_, i) => rows.filter((r) => r.at === i).length,
          )}
          axis="Step offset"
          unit="jobs"
          offset={0}
        />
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
        title={
          s.tasks.length || s.future
            ? 'Active · ' + sources[s.source] + ' / ' + policies[s.scheduler]
            : 'Simulation controls'
        }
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
