# Development history

SmartGPU Allocator (AETHERGRID) was developed locally before its first surviving Git commit. The dates below use Indian Standard Time. An editor save establishes that a version existed by that date. An experiment timestamp dates an output. Only the Git entries identify complete committed trees.

## 25 September 2026 · Editor snapshots

Forty-two saved revisions across nine files document work on GPU simulation, execution tests and video workloads. The earliest surviving GPU code already includes memory management, failures and risk tracking. Later saves requeue preempted tasks and preserve execution progress on resume. Tests cover queue progression, parallel execution and memory release after completion.

Video analysis expanded into workload replay and scheduling diagnostics. Five saved versions, including the execution tests and both Phase 4 demonstrations, match the October Git baseline byte for byte. These saves establish a lower bound on the age of the implementation. They do not establish an exact project start date or a complete September release.

## 23 October 2026 · Experiment artifacts

Two benchmark sessions compared six schedulers with 35 tasks and three repetitions per policy. Each also recorded 12 ablation runs examining risk and expected failure cost. The [experiment index](../benchmarking/results/experiments_index.json) records IDs beginning with `bench_1792751381` and `bench_1792753671`. Their outputs survive in the baseline. The exact source revision used for these runs is unknown.

## 29 October 2026 · Local source and execution records

A 104-file inventory covers the integrated simulator, agents, backend, dashboard and benchmark tools. All 104 paths appear in the first Git tree. Captured output records a test run with 121 passing tests and a concurrency run reporting zero invariant violations. A 1,307-line project status report documented the implementation. These records describe the earlier test environment and are distinct from the current suite.

## 30 October 2026 · Git import and experimental design

| Commit | Engineering change |
|---|---|
| `1693685` | First surviving Git tree, with 112 files including the separate video execution service |
| `9d59f82` | Empirical trace pipeline, hazard overlay and first evaluation outputs |
| `67727ec` and `61cafaa` | Results, supporting logs and main branch documentation |
| `255f269` and `404dfae` | Diagnostics for the lack of differences between schedulers |
| `a829a28` | Calibrate offered memory-time demand against the replay horizon |
| `2857592` through `b0669b6` | Select workload conditions and tune on validation data |
| `3a0bcc3` and `713e0d5` | Freeze the [V2 design](../realdata/PREREGISTRATION_V2.md) and correct overlay initialization |

The V1 plan and initial results entered this history together. Git alone cannot establish their original order. V2 records the frozen configuration separately before the final evaluation.

## 31 October 2026 · Evaluation and reproducibility

The final run finished after midnight. Commit `4c95123` records 6,480 episode rows across two regimes. At near-capacity load, risk-aware MARL beat Least Loaded on risk per completion in only 6 of 60 pairs. The [primary hypothesis was rejected](05_results_and_findings.md).

Commit `4013a5f` corrected a hardcoded performance conclusion. Commits `ff19f83` and `8ff05c5` addressed dataset checksums and development dependencies. A further benchmark and ablation session at 01:50 survives as local output and is separate from the final study.

## January 2027 · Repository maintenance

The simulator, schedulers, training scripts and examples moved into dedicated packages. Maintenance also covered checkpoint restoration, dashboard reset behavior, portable reporting paths and a [read-only analysis command](../v2/primary.py) for the original comparison. Earlier source captures remain private. No retrospective Git commits were manufactured from them.
