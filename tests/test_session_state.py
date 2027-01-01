import pickle

from fastapi.testclient import TestClient

from backend import server
from schedulers.marl_agent import MARLManager


def test_checkpoint_preserves_distinct_core_and_exact_values(tmp_path):
    manager = MARLManager()
    agent = manager.agents[0]
    state = tuple(range(16))
    core = agent.get_core_state(state)
    agent.q_table[state][0] = 3
    agent.core_q_table[core][0] = 7
    path = tmp_path / "policy.pkl"
    manager.save_models(path)
    restored = MARLManager()
    assert restored.load_models(path)
    other = restored.agents[0]
    assert other.q_table[state][0] == 3
    assert other.core_q_table[core][0] == 7
    assert other.q_table[(99,)][0] == 0


def test_legacy_and_invalid_checkpoint(tmp_path):
    manager = MARLManager(num_gpus=2)
    path = tmp_path / "policy.pkl"
    path.write_bytes(pickle.dumps({"agent_0": {(1,): [2] * 4}, "agent_1": {}}))
    assert manager.load_models(path)
    for data in (b"", pickle.dumps({"agent_0": {}, "agent_1": {(1,): [1]}})):
        path.write_bytes(data)
        assert not manager.load_models(path)
        assert manager.agents[0].q_table[(1,)][0] == 2


def test_reset_clears_previous_session():
    with TestClient(server.app) as client:
        server.uploaded_video_cache["old"] = (b"sample", ".mp4", "demo.mp4")
        server.last_handled_decision_counter = 9
        client.post("/step")
        assert client.post("/reset").json() == {"status": "reset"}
        assert client.get("/video-preview/old").status_code == 404
        assert not server.risk_history
        assert not server.scheduler_decisions
        assert not server.execution_events
        assert server.last_handled_decision_counter == 0


def test_upload_limit(monkeypatch):
    monkeypatch.setattr(server, "MAX_UPLOAD_BYTES", 3)
    with TestClient(server.app) as client:
        response = client.post("/analyze-video", files={"file": ("demo.mp4", b"1234")})
        assert response.status_code == 413
