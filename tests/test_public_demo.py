import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend import demo

BASE = "http://localhost"
ORIGIN = {"origin": BASE}


@pytest.fixture
def browser(monkeypatch):
    monkeypatch.setattr(demo, "HOST", None)
    monkeypatch.setattr(demo, "COOKIE", "aethergrid")
    with TestClient(demo.app, base_url=BASE, headers=ORIGIN) as client:
        assert client.post("/api/session").status_code == 200
        yield client


@pytest.mark.parametrize("policy", demo.Scheduler.__args__)
def test_actual_workload_and_reset(browser, policy):
    assert browser.post("/set-scheduler", json={"scheduler": policy}).is_success
    assert browser.post("/api/simulation/step").json()["time_step"] == 1
    state = browser.get("/dashboard-state").json()
    assert state["scheduler"] == policy
    assert len(state["tasks"]) == 6
    assert any(t["assigned_gpu"] is not None for t in state["tasks"])
    assert browser.post("/reset").is_success
    state = browser.get("/api/status").json()
    assert state["tasks"] == [] and state["scheduler"] == policy
    assert state["time_step"] == 0 and not state["running"]


def test_session_isolation_reconnect_and_origin(browser):
    with browser.websocket_connect("ws://localhost/ws", headers=ORIGIN) as socket:
        assert socket.receive_json()["tasks"] == []
        assert (
            browser.post(
                "/api/tasks", json={"memory_required": 2, "execution_time": 3}
            ).status_code
            == 201
        )
        assert len(socket.receive_json()["tasks"]) == 1
    with browser.websocket_connect(
        "ws://localhost/ws/simulation", headers=ORIGIN
    ) as socket:
        assert len(socket.receive_json()["tasks"]) == 1
    with pytest.raises(WebSocketDisconnect):
        with browser.websocket_connect(
            "ws://localhost/ws", headers={"origin": "https://example.org"}
        ):
            pass
    browser.cookies.clear()
    assert browser.get("/api/tasks").status_code == 401
    assert browser.post("/api/session").is_success
    assert browser.get("/api/tasks").json()["tasks"] == []


def test_restrictions_and_rate_limit(browser):
    assert (
        browser.post("/reset", headers={"origin": "https://example.org"}).status_code
        == 403
    )
    assert browser.post("/api/tasks", content=b"a" * 1025).status_code == 413
    for path in (
        "/analyze-video",
        "/api/benchmarks/run",
        "/run-benchmarks",
        "/real-execution/submit",
        "/api/benchmarks/ablation",
        "/train",
    ):
        assert browser.post(path).status_code in {404, 405, 422}
    for path in (
        "/api/no-such-resource",
        "/health/other",
        "/ws",
        "/.env",
        "/INTERVIEW_PREP.md",
    ):
        assert browser.get(path).status_code == 404
    assert (
        browser.post(
            "/api/tasks", json={"memory_required": 9, "execution_time": 999}
        ).status_code
        == 422
    )
    assert (
        browser.post("/set-scheduler", json={"scheduler": "unknown"}).status_code == 422
    )
    assert any(browser.post("/pause").status_code == 429 for _ in range(46))
    assert browser.get("/health").json()["status"] == "healthy"


def test_limits_and_comparison(monkeypatch, browser):
    monkeypatch.setattr(demo, "MAX_STEPS", 3)
    for _ in range(3):
        assert browser.post("/step").is_success
    assert browser.post("/step").status_code == 409
    assert browser.post("/reset").is_success
    assert browser.get("/api/status").json()["comparisons"][0]["steps"] == 3
    monkeypatch.setattr(demo, "MAX_TASKS", 1)
    task = {"memory_required": 2, "execution_time": 2}
    assert browser.post("/api/tasks", json=task).status_code == 201
    assert browser.post("/api/tasks", json=task).status_code == 409


def test_render_https_cookie(monkeypatch):
    monkeypatch.setattr(demo, "HOST", "demo.onrender.com")
    monkeypatch.setattr(demo, "COOKIE", "__Host-aethergrid")
    origin = "https://demo.onrender.com"
    with TestClient(demo.app, base_url=origin, headers={"origin": origin}) as client:
        cookie = client.post("/api/session").headers["set-cookie"]
        assert all(item in cookie for item in ("Secure", "HttpOnly", "SameSite=strict"))
        assert client.post("/step").is_success
        assert client.post("/step", headers={"origin": BASE}).status_code == 403
