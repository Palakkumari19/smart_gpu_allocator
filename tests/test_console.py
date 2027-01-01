import json
import pytest
from backend.demo import Session, Work
from scripts.export_dashboard import OUT, benchmarks, study
from fastapi.testclient import TestClient
from backend import demo


def test_published_extracts_and_claims():
    data = benchmarks()
    assert data == json.loads((OUT / "benchmarks.json").read_text())
    for policy, total in [("risk_aware_marl", 563), ("rl", 190)]:
        rows = [
            r
            for r in data["replay"]
            if r["regime"] == "workload" and r["policy"] == policy
        ]
        assert len(rows) == 30 and sum(r["completed"] for r in rows) == total
    for policy, total in [("marl", 116), ("round_robin", 108)]:
        rates = [
            r["active"]
            for r in data["stress"]
            if r["scenario"].startswith("7.") and r["policy"] == policy
        ]
        assert len(rates) == 3 and sum(rates) * 0.4 == pytest.approx(total)
    v = study()
    assert v == json.loads((OUT / "study.json").read_text())
    assert v["rows"] == {"workload": 3240, "overlay": 3240}
    assert v["wins"] == 6 and v["primary"]["verdict"] == "REJECTED"


@pytest.mark.parametrize("action", ["thermal", "crash", "migrate", "quarantine"])
def test_drill(action):
    s = Session()
    tid = s.add(Work(memory_required=2, execution_time=8))
    s.step()
    s.step()
    g = next(g for g in s.env.gpus if g.running_tasks)
    s.env.intervene(s.env.gpus.index(g), action)
    if action in ("thermal", "crash"):
        assert g.crashed and g.crash_cooldown_timer == 5
        for _ in range(5):
            s.step()
            assert s.env.jobs[tid]["progress"] == 1
        assert not g.crashed
    else:
        assert g.is_quarantined()
    for _ in range(12):
        s.step()
        assert sum(len(g.running_tasks) for g in s.env.gpus) <= 1
    assert not g.is_quarantined()
    assert s.env.jobs[tid]["progress"] == 8
    assert sum(g.completed_tasks for g in s.env.gpus) == 1
    assert all(g.current_memory == 0 for g in s.env.gpus)
    if action == "migrate":
        assert g.id != s.env.jobs[tid]["gpu"]


@pytest.mark.parametrize("source", ["video", "burst", "sample"])
def test_identical_inputs(source):
    session = Session()
    rows = []
    for policy in ["marl", "round_robin"]:
        session.reset(policy)
        session.prepare(source, 12)
        for _ in range(15):
            session.step()
        rows.append(
            [
                (j["arrival"], j["execution_steps"], j["requested_memory_gb"])
                for j in session.snapshot()["tasks"]
            ]
        )
    assert len(rows[0]) == 12 and rows[0] == rows[1]


def test_session_actions():
    with TestClient(
        demo.app, base_url="http://localhost", headers={"origin": "http://localhost"}
    ) as c:
        c.post("/api/session")
        cfg = dict(source="burst", size=6, scheduler="marl", run=False)
        assert c.post("/api/replay", json=cfg).is_success
        assert c.post("/api/replay", json=dict(cfg, size=120)).status_code == 422
        assert c.post("/step").is_success
        assert c.get("/api/status").json()["bids"][0]["candidates"][0]["state_bins"]
        assert c.post("/api/fault/0/thermal").is_success
        assert c.post("/api/fault/4/crash").status_code == 404
