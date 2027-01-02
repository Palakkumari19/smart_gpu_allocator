# Reading synthetic benchmark results

The benchmark and ablation runners export one row per run and summarize repetitions. These diagnostics apply to new synthetic runs. The recorded V2 comparison uses a different evaluation pipeline.

- **P95 and P99 turnaround** measure elapsed wall-clock seconds from task arrival through completion, using NumPy's linear percentile interpolation. They reflect host runtime, including scheduling overhead. They are unsuitable for comparing simulated hardware speeds across hosts.
- **Turnaround samples** count completed observations. A run without observations has null percentiles and contributes no latency sample to the aggregate. Summary means average the per-run percentiles. They differ from percentiles pooled across tasks.
- **Unstarted pending tasks** count registered tasks still queued, scheduled, waiting or retrying without a start timestamp at the cutoff. Check this alongside latency. Short runs and heavy workloads can produce unfinished work even with a fair scheduler.
- **Jain's fairness index** uses completed counts across GPUs. Equal nonzero counts yield 1, while a single active device in a four-device cluster yields 0.25. For backward compatibility an idle cluster also reports 1. Always check completion counts before interpreting this value.

The round-robin regression checks bounded service for eligible devices, including one rejoining after a crash. This does not guarantee a latency bound for every task.

## Incomplete experiments

A failed simulation step stops the synthetic run and logs its run ID and step. Earlier versions counted exceptions and continued. A malformed index now stops a save before writing artifacts. Preserve the damaged file and verify the summaries against a known backup before restoring it.

The store replaces individual files atomically and publishes the index last. An interrupted run can leave unindexed artifacts. This is not a multi-file transaction. Use a single writer per result directory.

Both runners now wait for placement queues, device queues, running tasks and paused work to drain after the last arrival, subject to the step limit. Previously, a final task could be omitted during device warmup. This can change completion counts and makespan for new runs. The single-task regression completes at step two after one warmup step.

## Console evidence and reproducibility

With development dependencies installed, run `python -m pytest tests/test_console.py -q` to compare the committed extracts with the source runs. Run `python -m v2.primary` to recompute the primary statistic. After acquiring the raw datasets, `python -m scripts.export_dashboard` regenerates the three compact JSON files. Inspect the diff before accepting an update.

| View | Source | Aggregation |
|---|---|---|
| Trace replay | [Workload](../realdata/results/realdata_runs_workload_20261030_133854.csv) and [overlay](../realdata/results/realdata_runs_overlay_20261030_134603.csv) | Two windows × three nominal loads × five seeds × six schedulers in each regime. Earlier pilot files are excluded. |
| Stress scenarios | [Runner](../benchmarking/benchmark_risk_aware_marl.py) and [summary](../results/metrics/07_seven_scenario_completion.csv) | Seven scenarios × four schedulers × seeds 101–103. The exporter parses the per-seed breakdown in the saved runner log. |
| Synthetic | [Run table](../benchmarking/results/experiment_bench_1793366834_72b892_runs.csv) | Six schedulers × three repetitions with 35 tasks. Wall-clock timing is host dependent. |
| Registered study | [Design](../realdata/PREREGISTRATION_V2.md) and [paired calculation](../v2/primary.py) | Six policies × 30 seeds × two windows × three design conditions × three loads × two regimes. |

V1 base completions per episode were 563/30 for risk-aware MARL and 190/30 for single-agent RL. Risk-blind MARL averaged 19.00. The V1 risk column is a terminal snapshot, and its utilization and throughput placeholders are omitted. Avoid comparing the units across suites.

Concurrent scheduling used four submitting threads, ten jobs each. The workers joined before the 15 active steps. Completion means finished jobs divided by submitted jobs. For the risk-aware policy the active counts were 38, 39 and 39, against Round Robin's 37, 35 and 36. The log's completed-count column includes ten extra drain steps. The dashboard uses the active percentage column for the headline and labels drain measurements separately. Its per-seed figures have the source log's precision.

V2 measures mean simulated risk divided by at least one completion per episode. Select the lowest-risk eligible baseline after the 80% throughput screen and pair by window and seed. Positive baseline-minus-treatment differences favor MARL. A 2,000-resample paired bootstrap with seed zero gives a 95% interval of [−0.000554, −0.000317]. Six wins among 60 pairs fall below the required 60%. Earlier task-count results against specific baselines and this negative risk-efficiency result answer different questions.
