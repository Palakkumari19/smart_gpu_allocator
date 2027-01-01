from types import SimpleNamespace

import pytest

from benchmarking.metrics import MetricsCalculator
from simulation.dynamic_queue import TaskStatus
from simulation.environment import GPUEnvironment


def measure(completions, durations):
    env = GPUEnvironment()
    for gpu, count in zip(env.gpus, completions):
        gpu.completed_tasks = count
    tasks = {
        i: (
            None,
            SimpleNamespace(
                arrival_time=0,
                start_time=0,
                completion_time=t,
                status=TaskStatus.COMPLETED,
            ),
        )
        for i, t in enumerate(durations)
    }
    tasks["waiting"] = (
        None,
        SimpleNamespace(
            arrival_time=0,
            start_time=None,
            completion_time=None,
            status=TaskStatus.QUEUED,
        ),
    )
    env.task_queue.get_all_tasks = lambda: tasks
    return MetricsCalculator.calculate_run_metrics(
        "run", "fcfs", "FCFS", 42, env, len(tasks), 1, 8
    )


def test_tail_metrics_separate_unstarted_tasks_from_completed_latency():
    run = measure([1, 1, 1, 1], [1, 2, 3, 4])
    assert run.jains_fairness_index == 1
    assert run.unstarted_pending_tasks == 1
    assert run.turnaround_samples == 4
    assert run.p95_turnaround_sec == pytest.approx(3.85)
    assert run.p99_turnaround_sec == pytest.approx(3.97)
    assert measure([4, 0, 0, 0], [1, 2, 3, 4]).jains_fairness_index == 0.25


def test_missing_latency_does_not_count_as_a_zero_sample():
    empty = measure([0] * 4, [])
    assert empty.p95_turnaround_sec is None
    assert empty.p99_turnaround_sec is None
    valid = measure([1, 0, 0, 0], [0.5])
    summary = MetricsCalculator.aggregate_runs("fcfs", "FCFS", [empty, valid])
    p95 = summary.metrics["p95_turnaround_sec"]
    assert p95.sample_size == 1
    assert p95.mean == 0.5
