import random
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from backend import server
from benchmarking.experiment_config import AblationConfig, BenchmarkConfig
from benchmarking.workload_generator import WorkloadGenerator


def test_seeded_stream_preserves_reference_sequence_without_global_seeding(monkeypatch):
    def reject_seed(*args):
        pytest.fail("Benchmark must not reseed the shared random generator")

    monkeypatch.setattr(random, "seed", reject_seed)

    def stream(seed):
        return [
            (t.profile_name, t.execution_time, t.memory_required)
            for t in WorkloadGenerator.generate_stream(seed, 5).tasks
        ]

    with ThreadPoolExecutor(4) as pool:
        samples = list(pool.map(stream, [123, 456] * 10))
    assert samples[0] == [
        ("Light", 1, 1.0),
        ("Light", 2, 1.0),
        ("Heavy", 3, 2.8),
        ("Medium", 2, 2.3),
        ("Medium", 3, 1.7),
    ]
    assert samples[0] != samples[1]
    assert samples == samples[:2] * 10


@pytest.mark.parametrize("config", [BenchmarkConfig, AblationConfig])
def test_invalid_experiments(config):
    for args in [
        dict(workload_type="typo"),
        dict(num_tasks=0),
        dict(num_repetitions=0),
        dict(max_steps_per_run=0),
        dict(seeds=[-1]),
    ]:
        with pytest.raises(ValueError):
            config(**args).validate()


def test_api_rejects_invalid_inputs_before_dispatch(monkeypatch):
    def unexpected(*args):
        pytest.fail("Invalid request reached the worker")

    monkeypatch.setattr(server._bit9_runner, "run_benchmark", unexpected)
    monkeypatch.setattr(server._bit9_ablation_runner, "run_ablation_study", unexpected)
    with TestClient(server.app) as client:
        for data in [
            {"schedulers": []},
            {"schedulers": ["bad"]},
            {"schedulers": ["fcfs", "fcfs"]},
            {"workload_type": "typo"},
            {"seed": -1},
        ]:
            assert client.post("/api/benchmarks/run", json=data).status_code == 422
        assert client.post("/api/benchmarks/ablation?tasks=0").status_code == 422


def test_api_persists_and_reads_a_real_run(tmp_path, monkeypatch):
    store = server.ResultsStore(tmp_path)
    monkeypatch.setattr(server, "_bit9_store", store)
    monkeypatch.setattr(server, "_bit9_runner", server.BenchmarkRunner(store))
    with TestClient(server.app) as client:
        assert client.get("/api/benchmarks/latest").json()["status"] == "empty"
        response = client.post(
            "/api/benchmarks/run",
            json={"schedulers": ["fcfs"], "num_tasks": 5, "num_repetitions": 1},
        )
        assert response.status_code == 200
        assert response.json()["experiment_id"] == store.list_experiments()[0]["experiment_id"]
        assert client.get("/api/benchmarks/latest").json()["status"] == "success"
