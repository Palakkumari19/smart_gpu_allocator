import React, { useState } from 'react';
import {
  Panel,
  Intro,
  Kpis,
  Details,
  Source,
  docs,
  fmt,
  policies,
  Select,
} from './shared';
import study from './data/study.json';
const names = {
  ...policies,
  marl: 'Risk-blind MARL',
  risk_aware_marl: 'Risk-aware MARL',
};
export default function Research() {
  const base = study.means.filter((r) => r.regime === 'workload');
  const cutoff = 0.8 * Math.max(...base.map((r) => r.completed_tasks));
  const rl = base.find((r) => r.scheduler === 'rl');
  const descriptions = {
    risk_per_completed_task:
      'Mean episode risk divided by max(1, completed tasks), averaged over runs. Lower is better.',
    completed_tasks:
      'Mean tasks finished per episode. Higher is better. Only workload-only completions determine eligibility.',
    crash_count:
      'Average simulated crashes per episode. Fewer crashes can reflect less executed work.',
  };
  const [metric, set] = useState('risk_per_completed_task');
  const p = study.primary,
    rows = study.means,
    max = Math.max(...rows.map((r) => r[metric]));
  return (
    <>
      <Intro
        title="Registered study · V2"
        text="Historical evaluation · October 2026 · Saved episodes at near-capacity load, independent of the live simulator."
      />
      <Kpis
        items={[
          ['Recorded rows', study.rows.workload + study.rows.overlay],
          ['Primary pairs', p.n_pairs],
          ['MARL wins', study.wins],
          ['Win rate', p.win_rate * 100, '%'],
        ]}
      />
      <Panel
        title="Key Findings"
        action={<b className="yellow">{p.verdict}</b>}
      >
        <p>
          Risk-aware MARL won {study.wins} of {p.n_pairs} matched comparisons.
          It did not reduce risk per completed task enough to support the
          primary hypothesis.
        </p>
        <p>
          <b>Why Least Loaded?</b> A baseline needed at least 80% of the best
          average completion count ({fmt(cutoff)} tasks). Single-agent RL had a
          lower score ({fmt(rl.risk_per_completed_task, 6)}) but completed only{' '}
          {fmt(rl.completed_tasks)} tasks per episode. Least Loaded had the
          lowest score among eligible baselines.
        </p>
        <p>
          Least Loaded achieved {fmt(p.baseline_mean, 6)} mean risk per
          completed task versus {fmt(p.treatment_mean, 6)} for risk-aware MARL.
          Lower is better. Baseline minus treatment was {fmt(p.mean_diff, 6)}{' '}
          with a paired 95% bootstrap interval of [{fmt(p.ci_low, 6)},{' '}
          {fmt(p.ci_high, 6)}].
        </p>
        <div className="row">
          <b>Paired outcomes</b>
          <small>Seeds 100–129 per row</small>
        </div>
        <div className="pairs">
          {study.deltas.map((v, i) => (
            <i
              key={i}
              title={
                (i < 30 ? 'Burstiest' : 'Median') +
                ' · seed ' +
                (100 + (i % 30)) +
                ' · ' +
                fmt(v, 7)
              }
              style={{
                background: v > 0 ? '#34d399' : v < 0 ? '#6082b0' : '#94a3b8',
              }}
            />
          ))}
        </div>
        <p>
          Top row · burstiest window. Bottom row · median hour. Green marks a
          MARL win and blue a loss. The registered rule required statistical
          improvement and ≥60% wins.
        </p>
      </Panel>
      <Panel
        title="Near-capacity comparison · ρ 1.1"
        action={
          <Select
            title="Metric"
            value={metric}
            onChange={set}
            items={{
              risk_per_completed_task: 'Risk / completion',
              completed_tasks: 'Completions',
              crash_count: 'Crashes',
            }}
          />
        }
      >
        <p>{descriptions[metric]}</p>
        <div className="legend">
          <span className="green">Top · Workload only</span>
          <span className="blue">Bottom · Hazard overlay</span>60 runs per bar ·
          Scale 0–{fmt(max, metric === 'risk_per_completed_task' ? 6 : 2)}
        </div>
        <div className="rank research-bars">
          {rows
            .filter((x) => x.regime === 'workload')
            .map((x) => (
              <div key={x.scheduler}>
                <span>
                  {names[x.scheduler]}
                  {x.completed_tasks < cutoff && (
                    <small className="yellow">Below cutoff</small>
                  )}
                  {x.scheduler === p.strongest_baseline && (
                    <small className="green">Baseline</small>
                  )}
                </span>
                <div className="grouped">
                  {['workload', 'overlay'].map((k) => (
                    <i
                      key={k}
                      style={{
                        width:
                          (100 *
                            rows.find(
                              (y) =>
                                y.regime === k && y.scheduler === x.scheduler,
                            )[metric]) /
                            max +
                          '%',
                      }}
                    />
                  ))}
                </div>
                <strong>
                  {['workload', 'overlay'].map((k) => (
                    <span
                      key={k}
                      className={k === 'workload' ? 'green' : 'blue'}
                    >
                      {fmt(
                        rows.find(
                          (y) => y.regime === k && y.scheduler === x.scheduler,
                        )[metric],
                        metric === 'risk_per_completed_task' ? 6 : 2,
                      )}
                    </span>
                  ))}
                </strong>
              </div>
            ))}
        </div>
      </Panel>
      <Details title="Design, calibration and baseline selection">
        <p>
          Each regime contains 3,240 rows across three designs, three loads, six
          schedulers, two held-out windows and seeds 100–129. Only the final V2
          design at ρ 1.1 in workload-only runs defines the primary comparison.
          An earlier replay compressed arrivals too tightly. Corrected
          calibration uses memory-time demand over the replay horizon.
        </p>
        <p>
          Divide each episode’s mean risk by max(1, completions). Among
          baselines completing at least 80% of the best mean count, choose the
          lowest mean score. Pair on window and seed.
        </p>
      </Details>
      <Details title="Why earlier wins coexist with a rejected hypothesis">
        <p>
          Earlier results counted finished tasks versus single RL or Round
          Robin. V2 tested risk efficiency against the strongest eligible
          baseline. The throughput floor limits the advantage of starving work.
          These are different questions.
        </p>
      </Details>
      <Details title="Validity and next experiments">
        <p>
          CPU transcode measurements and token counts are proxies for GPU
          resources. Hazards are modeled. Two windows, simulated thermals and
          limited contention constrain generalization. Validate mappings with
          device traces and preregister a larger test with more contested
          placements.
        </p>
      </Details>
      <div className="buttons">
        {[
          ['Preregistration', 'realdata/PREREGISTRATION_V2.md'],
          ['Diagnosis', 'docs/07_diagnosis.md'],
          ['Results', 'docs/05_results_and_findings.md'],
          ['Saved rows', 'realdata/results'],
          ['Reproduce', 'v2/primary.py'],
        ].map(([k, path]) => (
          <Source
            key={k}
            href={
              (path === 'realdata/results'
                ? docs.replace('/blob/', '/tree/')
                : docs) + path
            }
          >
            {k}
          </Source>
        ))}
      </div>
    </>
  );
}
