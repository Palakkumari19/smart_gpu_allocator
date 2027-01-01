import json

import pytest

from benchmarking.benchmark_runner import BenchmarkRunner
from benchmarking.experiment_config import BenchmarkConfig
from benchmarking.results_store import ResultsStore
from simulation.environment import GPUEnvironment


def test_damaged_index_never_gets_replaced_by_new_run(tmp_path, caplog):
    store = ResultsStore(tmp_path)
    index = tmp_path / "experiments_index.json"
    index.write_text("[broken")
    with pytest.raises(ValueError):
        store.save_experiment("trial", {}, [], {})
    assert index.read_text() == "[broken"
    assert "index" in caplog.text.lower()


def test_interrupted_index_update_preserves_previous_experiment(tmp_path, monkeypatch):
    store = ResultsStore(tmp_path)
    store.save_experiment("first", {}, [], {})
    original = store.list_experiments()
    dump = json.dump

    def interrupted(value, output, *args, **kwargs):
        if isinstance(value, list):
            output.write("[")
            raise OSError("interrupted")
        return dump(value, output, *args, **kwargs)

    monkeypatch.setattr(json, "dump", interrupted)
    with pytest.raises(OSError):
        store.save_experiment("second", {}, [], {})
    assert store.list_experiments() == original
    assert not list(tmp_path.glob("*.tmp"))


def test_simulator_error_stops_experiment_before_publication(
    tmp_path, monkeypatch, caplog
):
    def fail(self):
        raise RuntimeError("simulated error")

    monkeypatch.setattr(GPUEnvironment, "step", fail)
    runner = BenchmarkRunner(ResultsStore(tmp_path))
    with pytest.raises(RuntimeError):
        runner.run_benchmark(BenchmarkConfig(schedulers=["fcfs"], num_repetitions=1))
    assert not runner.is_running
    assert runner.current_progress["status"] == "failed"
    assert not runner.results_store.list_experiments()
    assert "fcfs" in caplog.text


def test_last_arrival_waits_for_device_warmup(tmp_path):
    from benchmarking.scheduler_adapters import get_scheduler_adapter
    from benchmarking.workload_generator import WorkloadGenerator

    runner = BenchmarkRunner(ResultsStore(tmp_path))
    task = WorkloadGenerator.generate_stream(123, 1).tasks[0]
    task.execution_time = 1
    metrics, _ = runner._execute_single_run(
        "warmup", "fcfs", get_scheduler_adapter("fcfs"), 123, [[task]], 1, 10
    )
    assert metrics.completed_tasks == 1
    assert metrics.makespan_steps == 2
