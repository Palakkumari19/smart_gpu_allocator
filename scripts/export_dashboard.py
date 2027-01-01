"""Build bounded replay inputs and research extracts from the named, immutable runs."""

import json
import re
from pathlib import Path

import pandas as pd

from realdata.loaders import load_burstgpt_data, load_uci_video_data
from realdata.llm_mapper import LLMTaskMapper
from realdata.video_mapper import VideoTaskMapper
from v2.primary import primary_result

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "frontend/src/console/data"
RESULTS = ROOT / "realdata/results"


def traces():
    selected = {}
    for name, frame, mapper, fields in [
        (
            "burst",
            load_burstgpt_data(),
            LLMTaskMapper(seed=42),
            ["Request tokens", "Response tokens"],
        ),
        ("video", load_uci_video_data(), VideoTaskMapper(seed=42), ["umem", "utime"]),
    ]:
        # Keep relative arrival order for the LLM slice. Video has no arrival clock.
        sample = (
            frame.iloc[20000:20024]
            if name == "burst"
            else frame.sample(24, random_state=42)
        )
        if name == "burst":
            sample = sample.sort_values("Timestamp", kind="stable")
            start = sample.Timestamp.min()
            span = max(1, sample.Timestamp.max() - start)
        rows = []
        for i, (_, row) in enumerate(sample.iterrows()):
            task = mapper.map_row(row)
            offset = int(row.Timestamp - start) if name == "burst" else None
            rows.append(
                dict(
                    index=i + 1,
                    observed=[float(row[f]) for f in fields],
                    seconds=offset,
                    at=int(10 * offset / span) if offset is not None else i // 2,
                    gb=task.memory_required,
                    steps=task.execution_time,
                    priority=task.priority,
                )
            )
        selected[name] = dict(count=len(frame), fields=fields, rows=rows)
    return selected


def stress():
    rows = []
    for line in (
        (ROOT / "logs/run_benchmark_risk_aware_marl.log").read_text().splitlines()
    ):
        if line.startswith("---> Per-Seed Detailed Breakdown for "):
            scenario = line.split(" for ")[1].rstrip(":")
        if re.match(r"^10[123] +\|", line):
            seed, policy, active, drain, total, failed, latency, memory, *_ = map(
                str.strip, line.replace("%", "").split("|")
            )
            rows.append(
                dict(
                    seed=int(seed),
                    policy=policy,
                    scenario=scenario,
                    active=float(active),
                    drain=float(drain),
                    after=int(total),
                    retries=int(failed),
                    delay=float(latency),
                    memory=float(memory),
                )
            )
    if (
        len({(r["seed"], r["policy"], r["scenario"]) for r in rows}) != 84
        or len(rows) != 84
    ):
        raise ValueError("Stress seed coverage changed")
    return rows


def benchmarks():
    replay = []
    for regime, stamp in [("workload", "133854"), ("overlay", "134603")]:
        df = pd.read_csv(RESULTS / f"realdata_runs_{regime}_20261030_{stamp}.csv")
        if len(df) != 180 or df.duplicated(["condition_id", "scheduler"]).any():
            raise ValueError("Replay manifest mismatch")
        for r in df.itertuples():
            replay.append(
                dict(
                    policy=r.scheduler,
                    seed=r.seed,
                    scenario=r.window,
                    regime=regime,
                    load=r.target_utilization,
                    completed=r.completed_tasks,
                    risk=r.avg_risk_exposure,
                    crashes=r.crash_count,
                    offered=r.tasks_offered,
                    efc=r.terminal_efc,
                )
            )
    synthetic = pd.read_csv(
        ROOT / "benchmarking/results/experiment_bench_1793366834_72b892_runs.csv"
    )
    return dict(
        replay=replay,
        stress=stress(),
        synthetic=[
            dict(
                seed=r.seed,
                policy=r.scheduler_id,
                scenario="35 simulated tasks",
                fairness=r.jains_fairness_index,
                throughput=r.throughput_tasks_per_sec,
                utilization=r.avg_gpu_utilization_pct,
                waiting=r.avg_waiting_time_sec,
                completed=r.completed_tasks,
            )
            for r in synthetic.itertuples()
        ],
    )


def study():
    frames = [
        pd.read_csv(RESULTS / f"realdata_v2_runs_{s}_20261030_155951.csv")
        for s in ("workload", "overlay")
    ]
    df = pd.concat(frames)
    if (
        len(df) != 6480
        or df.duplicated(
            ["condition", "regime", "window", "target_rho", "seed", "scheduler"]
        ).any()
    ):
        raise ValueError("Unexpected V2 design")
    primary = primary_result(df)
    subset = df.query("condition=='v2' and target_rho==1.1")
    pairs = subset.query("regime=='workload'").pivot(
        index=["window", "seed"], columns="scheduler", values="risk_per_completed_task"
    )
    delta = pairs[primary["strongest_baseline"]] - pairs.risk_aware_marl
    return dict(
        primary=primary,
        wins=int((delta > 0).sum()),
        rows=df.groupby("regime").size().to_dict(),
        deltas=delta.tolist(),
        means=subset.groupby(["regime", "scheduler"])[
            ["completed_tasks", "risk_per_completed_task", "crash_count"]
        ]
        .mean()
        .reset_index()
        .to_dict("records"),
    )


if __name__ == "__main__":
    for name, fn in [("traces", traces), ("benchmarks", benchmarks), ("study", study)]:
        data = fn()
        (OUT / f"{name}.json").write_text(
            json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n"
        )
