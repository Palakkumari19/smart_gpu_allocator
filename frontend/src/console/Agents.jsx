import React from 'react';
import { Play } from 'lucide-react';
import {
  Panel,
  Intro,
  Button,
  Select,
  Table,
  Kpis,
  Details,
  fmt,
  colors,
  policies,
} from './shared';
export default function Agents({ s, task, select, load }) {
  const d = task ? s.bids.find((x) => x.task_id === task) : s.bids.at(-1);
  const best = d?.candidates.find((c) => c.gpu_id === d.selected_gpu_id);
  const alternative = d?.candidates
    .filter((c) => c.eligible && c !== best)
    .sort((a, b) => b.bid_score - a.bid_score)[0];
  return (
    <>
      <Intro
        title="Agent intelligence"
        text="Four agents evaluate a shared placement request. Inspect the latest recorded bid for each task."
      >
        <Button primary icon={Play} onClick={() => load('sample', 6, 'marl')}>
          New MARL sample
        </Button>
      </Intro>
      <Panel
        title="Policy state"
        action={<small className="dot green">Evaluation mode</small>}
      >
        <div className="legend">
          <b>{policies[s.scheduler]}</b>
          <span>Initial Q tables</span>
          <span>Learning off</span>
          <span>Exploration ε = 0</span>
        </div>
        <p>
          MARL ranks feasible accept bids. Decline, defer and expedite are
          defined in the action space but are not alternatives in this auction.
          No trained checkpoint is loaded.
        </p>
      </Panel>
      <Panel
        title="Decision inspector"
        action={
          s.bids.length > 0 && (
            <Select
              title="Task"
              value={d?.task_id || ''}
              items={Object.fromEntries(
                s.bids.map((x) => [x.task_id, x.task_id]),
              )}
              onChange={select}
            />
          )
        }
      >
        {!d ? (
          <p>
            {task ? 'No recorded bid for ' + task + '. ' : ''}Start a MARL
            sample to see candidate scores. Other policies do not run the
            auction.
          </p>
        ) : (
          <>
            <Kpis
              items={[
                ['Decision step', d.step],
                ['Selected', d.selected_gpu || 'None'],
                ['Required', d.task_memory, 'GB'],
                ['Reward', fmt(d.reward, 3)],
              ]}
            />
            <p>
              {best
                ? 'Highest feasible bid ' +
                  fmt(best.bid_score, 4) +
                  (alternative
                    ? ' · margin ' +
                      fmt(best.bid_score - alternative.bid_score, 4) +
                      ' over ' +
                      alternative.label
                    : ' · only eligible GPU') +
                  '. Equal scores use GPU order.'
                : 'No feasible placement. The task stays queued.'}
            </p>
            <Table
              heads={[
                'Agent',
                'Q accept',
                'Performance',
                '− Risk',
                '− Failure cost',
                'Bid',
                'Decision',
              ]}
            >
              {d.candidates.map((c, i) => (
                <tr key={i}>
                  <td style={{ color: colors[i] }}>{c.label}</td>
                  {[c.q_value, c.perf_score, c.risk_penalty, c.efc_penalty].map(
                    (v, k) => (
                      <td key={k}>{fmt(v, 4)}</td>
                    ),
                  )}
                  <td>{c.eligible ? fmt(c.bid_score, 4) : '—'}</td>
                  <td>
                    {c === best
                      ? 'Selected'
                      : c.ineligible_reason || 'Outranked'}
                  </td>
                </tr>
              ))}
            </Table>
            {d.candidates.map((c, i) => (
              <Details key={i} title={c.label + ' · State bins and headroom'}>
                <p className="mono">[{c.state_bins.join(', ')}]</p>
                <p>
                  Memory, load, temperature, risk, failure, status,
                  fragmentation, preemption, task memory, duration, impact,
                  expected failure cost, cluster utilization, idle count,
                  overloaded count and available memory.
                </p>
                <p>
                  Memory headroom {fmt(c.memory_headroom, 4)} · Risk{' '}
                  {fmt(c.risk_score, 4)} · Expected failure cost {fmt(c.efc, 4)}
                </p>
              </Details>
            ))}
          </>
        )}
      </Panel>
      <Panel title="Scoring and learning">
        <p className="mono">
          Bid = 0.5 × Q(accept) + performance − 0.25 × risk − 0.20 × min(1, EFC
          / 4)
        </p>
        <p>
          Performance combines memory headroom, queue length, temperature,
          running load and fragmentation. An infeasible device cannot win.
        </p>
        <Details title="How is reward different from a bid?">
          <p>
            The selected GPU earns a post-placement reward. Queue depth, running
            work, memory and temperature adjust the base reward. Risk costs 3 ×
            risk, failure cost subtracts 1.5 × min(3, EFC), and cooldown and
            constraint penalties apply. Local training can update Q values. This
            session only scores decisions.
          </p>
        </Details>
      </Panel>
    </>
  );
}
