import React, { useState } from 'react';
import {
  Panel,
  Intro,
  Button,
  Table,
  Select,
  Details,
  Source,
  docs,
  fmt,
  label,
  policies,
} from './shared';
import data from './data/benchmarks.json';
const groups = {
  replay: 'Trace replay',
  stress: 'Stress scenarios',
  synthetic: 'Synthetic',
};
const metrics = {
  replay: {
    completed: 'Completions',
    risk: 'Mean risk',
    offered: 'Tasks offered',
    crashes: 'Crashes',
    efc: 'Terminal EFC',
  },
  stress: {
    active: 'Active completion %',
    drain: 'Post-drain %',
    after: 'After drain',
    memory: 'Memory use %',
    delay: 'Queue delay score',
    retries: 'Failed attempts',
  },
  synthetic: {
    completed: 'Completions',
    throughput: 'Tasks / host second',
    waiting: 'Wait (seconds)',
    utilization: 'Utilization %',
    fairness: 'Jain fairness',
  },
};
export const names = {
  ...policies,
  marl: 'Risk-blind MARL',
  risk_aware_marl: 'Risk-aware MARL',
};
const unique = (rows, k) => [...new Set(rows.map((r) => r[k]))];
const mean = (v) => v.reduce((a, b) => a + b, 0) / v.length;
function Explorer({ kind }) {
  const stress = kind === 'stress',
    replay = kind === 'replay',
    rows = data[kind],
    fields = metrics[kind],
    namesHere = stress ? policies : names;
  const [metric, measure] = useState(Object.keys(fields)[0]),
    [filters, change] = useState(
      stress
        ? { scenario: rows.at(-1).scenario }
        : replay
          ? { regime: 'workload' }
          : {},
    ),
    [sort, order] = useState(['mean', -1]);
  const selected = rows.filter((r) =>
    Object.entries(filters).every(([k, v]) => !v || String(r[k]) === v),
  );
  const groups = unique(selected, 'policy')
    .map((k) => {
      const values = selected
        .filter((r) => r.policy === k)
        .map((r) => r[metric]);
      return {
        key: k,
        name: namesHere[k],
        values,
        n: values.length,
        mean: mean(values),
        min: Math.min(...values),
        max: Math.max(...values),
      };
    })
    .sort(
      (a, b) =>
        sort[1] *
        (sort[0] === 'name'
          ? a.name.localeCompare(b.name)
          : a[sort[0]] - b[sort[0]]),
    );
  const high = Math.max(...groups.map((g) => g.max), 0.000001);
  const filter = (k, title) => (
    <Select
      title={title}
      items={Object.fromEntries([
        ['', 'All'],
        ...unique(rows, k).map((v) => [
          v,
          k === 'policy' ? namesHere[v] : label(v),
        ]),
      ])}
      value={filters[k] || ''}
      onChange={(v) => change({ ...filters, [k]: v })}
    />
  );
  return (
    <>
      <Panel
        title={fields[metric]}
        action={<small>{selected.length} historical runs</small>}
      >
        <div className="buttons setup">
          {filter('policy', 'Algorithm')}
          {filter('scenario', replay ? 'Window' : 'Scenario')}
          {filter('seed', 'Seed')}
          {replay && filter('regime', 'Workload')}
          {replay && filter('load', 'Target ρ')}
          <Select
            title="Metric"
            items={fields}
            value={metric}
            onChange={measure}
          />
        </div>
        <div className="rank">
          {groups.map((g) => (
            <div key={g.key}>
              <span>{g.name}</span>
              <div>
                <i style={{ width: (100 * g.mean) / high + '%' }} />
                {g.values.map((v, i) => (
                  <b
                    key={i}
                    title={String(v)}
                    style={{ left: (100 * v) / high + '%' }}
                  />
                ))}
              </div>
              <strong>
                {fmt(
                  g.mean,
                  metric === 'active' ? 1 : metric === 'completed' ? 2 : 4,
                )}
              </strong>
            </div>
          ))}
        </div>
        <p>
          Bar length shows the arithmetic mean. Dots show individual
          measurements on the same zero-based scale. Coincident values overlap.
        </p>
        <Details title="Range and distribution · Select a column to sort">
          <Table
            heads={['name', 'n', 'min', 'mean', 'max'].map((k) => (
              <button
                key={k}
                className="text"
                onClick={() => order([k, k === sort[0] ? -sort[1] : 1])}
              >
                {k} {k === sort[0] ? (sort[1] > 0 ? '↑' : '↓') : ''}
              </button>
            ))}
          >
            {groups.map((g) => (
              <tr key={g.key}>
                <td>{g.name}</td>
                <td>{g.n}</td>
                {[g.min, g.mean, g.max].map((v, i) => (
                  <td key={i}>{fmt(v, 5)}</td>
                ))}
              </tr>
            ))}
          </Table>
        </Details>
      </Panel>
      {stress && (
        <Panel
          title="Scenario heatmap"
          action={<small>All scenarios · selected seeds</small>}
        >
          <Table heads={['Scenario', ...groups.map((g) => g.name)]}>
            {unique(rows, 'scenario').map((v) => (
              <tr key={v}>
                <td>
                  <button
                    className="text"
                    onClick={() => change({ ...filters, scenario: v })}
                  >
                    {v}
                  </button>
                </td>
                {groups.map((g) => {
                  const n = mean(
                    rows
                      .filter(
                        (r) =>
                          r.policy === g.key &&
                          r.scenario === v &&
                          (!filters.seed || String(r.seed) === filters.seed),
                      )
                      .map((r) => r[metric]),
                  );
                  return (
                    <td
                      key={g.key}
                      style={{
                        background:
                          'rgba(52,211,153,' +
                          (0.04 +
                            (0.29 * n) /
                              Math.max(1, ...rows.map((r) => r[metric]))) +
                          ')',
                      }}
                    >
                      {fmt(n, 1)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </Table>
        </Panel>
      )}
      <Panel title="Historical context · unfiltered">
        {stress ? (
          <>
            <p>
              Concurrent Scheduling Workload · Four threads submitted ten tasks
              each, then joined before 15 active steps. Risk-aware MARL
              completed 38, 39 and 39 of 40. Round Robin completed 37, 35 and
              36. Seeds 101–103 give 116/120 (96.7%) versus 108/120 (90.0%). The
              extra 10 drain steps are excluded.
            </p>
            <p>
              Rates use submitted tasks as denominator. Memory use averages
              device memory percentages over time. Delay is a queue score.
              Failed attempts can count repeated retries. The four-policy log
              rounds each seed to one decimal.
            </p>
            <Source
              href={docs + 'results/metrics/07_seven_scenario_completion.csv'}
            >
              Seven-scenario summary
            </Source>{' '}
            <Source href={docs + 'benchmarking/benchmark_risk_aware_marl.py'}>
              Runner
            </Source>
          </>
        ) : replay ? (
          <>
            <p>
              Final V1 replay · 6 policies × 2 windows × 3 nominal loads × 5
              seeds × 2 regimes = 360 episodes. Workload only, 30 rows per
              policy. Risk-aware MARL finished 563 / 30 = 18.77 tasks per
              episode versus single RL’s 190 / 30 = 6.33. Risk-blind MARL
              averaged 19.00.
            </p>
            <p>
              Low risk can mask starvation when few tasks run. The overlay adds
              modeled environmental hazards. V1 risk is the end-of-episode
              cluster average. Terminal EFC accumulates assignment costs. The
              original load calibration was later corrected.
            </p>
            {['workload_20261030_133854', 'overlay_20261030_134603'].map(
              (x) => (
                <Source
                  key={x}
                  href={docs + 'realdata/results/realdata_runs_' + x + '.csv'}
                >
                  {x.split('_')[0]} CSV
                </Source>
              ),
            )}
          </>
        ) : (
          <>
            <p>
              35 tasks per run, three seeds. Throughput and wait use host time
              and are sensitive to rounding. Jain’s index uses completions per
              GPU. A value of 1 indicates equal counts, including idle clusters
              in this implementation.
            </p>
            <Source
              href={
                docs +
                'benchmarking/results/experiment_bench_1793366834_72b892_runs.csv'
              }
            >
              Synthetic runs
            </Source>
          </>
        )}
      </Panel>
    </>
  );
}
export default function Benchmarks() {
  const [kind, set] = useState('replay');
  return (
    <>
      <Intro
        title="Benchmarks"
        text="Archived experiments · October 2026. Each suite uses its own policies, workloads and units."
      />
      <div className="buttons">
        {Object.entries(groups).map(([k, v]) => (
          <Button key={k} aria-pressed={kind === k} onClick={() => set(k)}>
            {v}
          </Button>
        ))}
      </div>
      <Explorer kind={kind} key={kind} />
    </>
  );
}
