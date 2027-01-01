# Reading synthetic benchmark results

The benchmark and ablation runners export one row per run and summarize repetitions. These diagnostics apply to new synthetic runs. The recorded V2 comparison uses a different evaluation pipeline.

- **P95 and P99 turnaround** measure elapsed wall-clock seconds from task arrival through completion, using NumPy's linear percentile interpolation. They reflect host runtime, including scheduling overhead. They are unsuitable for comparing simulated hardware speeds across hosts.
- **Turnaround samples** count completed observations. A run without observations has null percentiles and contributes no latency sample to the aggregate. Summary means average the per-run percentiles. They differ from percentiles pooled across tasks.
- **Unstarted pending tasks** count registered tasks still queued, scheduled, waiting or retrying without a start timestamp at the cutoff. Check this alongside latency. Short runs and heavy workloads can produce unfinished work even with a fair scheduler.
- **Jain's fairness index** uses completed counts across GPUs. Equal nonzero counts yield 1, while a single active device in a four-device cluster yields 0.25. For backward compatibility an idle cluster also reports 1. Always check completion counts before interpreting this value.

The round-robin regression checks bounded service for eligible devices, including one rejoining after a crash. This does not guarantee a latency bound for every task.
