"""Single-worker public entry point. Only the simulator and safe controls are exposed."""

import asyncio
import json
import logging
import os
import secrets
from collections import deque
from contextlib import asynccontextmanager, suppress
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic
from typing import Literal

from fastapi import (
    FastAPI,
    HTTPException,
    Query,
    Request,
    Response,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from backend.dashboard import serialize_tasks
from backend.live import LiveEnvironment, plan
from workload.task_generator import EnhancedTask

DIST = Path(__file__).resolve().parents[1] / "frontend/dist"
HOST = os.getenv("DEMO_HOST") or os.getenv("RENDER_EXTERNAL_HOSTNAME")
COOKIE = "__Host-aethergrid" if HOST else "aethergrid"
MAX_SESSIONS, MAX_STEPS, MAX_TASKS = 12, 60, 24
IDLE_SECONDS = 300
SAMPLE = [(1, 3), (2.2, 5), (3.8, 8), (7.5, 12), (2, 4), (3, 6)]
Scheduler = Literal["marl", "rl", "fcfs", "round_robin", "least_loaded", "random"]


class Policy(BaseModel):
    scheduler: Scheduler


class Work(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    memory_required: float = Field(gt=0, le=8)
    execution_time: int = Field(ge=1, le=12)
    priority: Literal["low", "medium", "high"] = "medium"
    profile_name: Literal["Light", "Medium", "Heavy", "Extreme"] = "Medium"
    workload_type: Literal["Video"] = "Video"
    description: str = Field(default="", max_length=80)


class Session:
    def __init__(self):
        self.active = monotonic()
        self.sockets = 0
        self.version = 0
        self.comparisons = deque(maxlen=6)
        self.reset("marl")

    def reset(self, scheduler):
        self.env = LiveEnvironment(scheduler)
        self.source = "individual"
        self.size = 0
        self.running = False
        self.sample = False
        self.history = deque(maxlen=30)
        self.decisions = deque(maxlen=12)
        self.version += 1

    def check_steps(self):
        if self.env.time_step >= MAX_STEPS:
            raise HTTPException(409, "Step limit reached. Reset to run again.")

    def add(self, work):
        self.check_steps()
        if self.env.total_tasks + len(self.env.pending) >= MAX_TASKS:
            raise HTTPException(409, "Task limit reached. Reset to run again.")
        task = EnhancedTask(
            "Video",
            work.memory_required,
            work.execution_time,
            work.description,
            work.priority,
        )
        task.profile_name = work.profile_name
        self.version += 1
        return self.env.queue(task)

    def prepare(self, source, size):
        rows = plan(source, size, SAMPLE)
        self.reset(self.env.scheduler)
        self.size = size
        self.source = source
        self.sample = True
        self.env.pending = list(rows)
        self.env.arrive(source)

    def risk(self):
        gpus = self.env.gpus
        risks = [
            g.get_risk_state().risk_score if g.get_risk_state() else 0 for g in gpus
        ]
        now = datetime.now(timezone.utc)
        return dict(
            step=self.env.time_step,
            timestamp=now.isoformat(),
            time_str=now.strftime("%H:%M:%S"),
            cluster_avg_risk=sum(risks) / len(gpus),
            max_gpu_risk=max(risks),
            max_risk_gpu_id=gpus[risks.index(max(risks))].id,
            avg_efc=sum(
                self.env.marl_manager.calculate_expected_failure_cost(g) for g in gpus
            )
            / len(gpus),
            quarantined_count=sum(g.is_quarantined() for g in gpus),
            cooldown_count=sum(g.is_in_cooldown() for g in gpus),
            scheduling_success_rate=(
                100
                * self.env.task_queue.get_task_counts()["completed"]
                / self.env.total_tasks
                if self.env.total_tasks
                else None
            ),
            risk_affected_decisions=sum(
                any(
                    c.get("risk_penalty", 0) > 0 or c.get("efc_penalty", 0) > 0
                    for c in d.get("candidates", [])
                )
                for d in self.decisions
            ),
            threshold_warning=0.75,
            threshold_quarantine=0.85,
        )

    def step(self):
        self.check_steps()
        self.env.arrive(self.source)
        self.env.step()
        self.history.append(self.risk())
        decision = self.env.last_marl_decision
        if decision and (not self.decisions or decision != self.decisions[0]):
            self.decisions.appendleft(decision)
        if self.env.time_step >= MAX_STEPS or not self.env.busy():
            self.running = False
            if self.sample:
                self.comparisons.appendleft(
                    dict(
                        scheduler=self.env.scheduler,
                        source=self.source,
                        size=self.size,
                        interventions=self.env.interventions,
                        steps=self.env.time_step,
                        completed=self.env.task_queue.get_task_counts()["completed"],
                    )
                )
                self.sample = False
        self.version += 1

    def snapshot(self):
        state = self.env.get_dashboard_state()
        state["metrics"]["step"] = self.env.time_step
        total, tasks = serialize_tasks(self.env)
        monitoring = dict(
            summary=self.risk(),
            history=list(self.history),
            recent_decisions=list(self.decisions),
            latest_decision=self.env.last_marl_decision,
        )
        return {
            key: state[key]
            for key in (
                "scheduler",
                "gpus",
                "time_step",
                "metrics",
                "events",
                "last_marl_decision",
            )
        } | dict(
            **self.env.instrument(state, tasks),
            source=self.source,
            size=self.size,
            comparisons=list(self.comparisons),
            running=self.running,
            tasks=tasks,
            total_tasks=total,
            risk_monitoring=monitoring,
        )


sessions = {}
limits = {}


async def tick():
    while True:
        await asyncio.sleep(1)
        now = monotonic()
        for key, session in list(sessions.items()):
            if now - session.active >= IDLE_SECONDS:
                del sessions[key]
            elif session.running:
                try:
                    session.step()
                except Exception:
                    session.running = False
                    session.version += 1
                    logging.exception("Simulation paused after a failed step")
        for key, (_, deadline) in list(limits.items()):
            if now >= deadline:
                del limits[key]


@asynccontextmanager
async def lifespan(app):
    worker = asyncio.create_task(tick())
    try:
        yield
    finally:
        worker.cancel()
        with suppress(asyncio.CancelledError):
            await worker
        sessions.clear()
        limits.clear()


app = FastAPI(lifespan=lifespan, openapi_url=None, redirect_slashes=False)


def allowed(conn):
    host = conn.headers.get("host", "")
    origin = conn.headers.get("origin")
    if HOST:
        return host == HOST and origin == f"https://{HOST}"
    return (
        host.split(":")[0] in {"127.0.0.1", "localhost"} and origin == f"http://{host}"
    )


def permit(conn, action, maximum):
    # Count the direct peer only. Never use arbitrary forwarded IP headers.
    key = (
        action
        if action in sessions
        else (conn.client.host if conn.client else "unknown", action)
    )
    now = monotonic()
    count, deadline = limits.get(key, (0, now + 60))
    if now >= deadline:
        count, deadline = 0, now + 60
    if count >= maximum or (key not in limits and len(limits) >= 2048):
        return False
    limits[key] = count + 1, deadline
    return True


@app.middleware("http")
async def protect(request: Request, call_next):
    path = request.url.path.removeprefix(request.scope.get("root_path", ""))
    if path not in ("/health", "/api/health") and not path.startswith("/assets/"):
        post = request.method == "POST"
        if (post or "origin" in request.headers) and not allowed(request):
            return JSONResponse({"detail": "Origin denied"}, 403)
        if post:
            length = request.headers.get("content-length", "")
            if (
                not length.isdecimal()
                or len(length) > 4
                or int(length) > 1024
                or "transfer-encoding" in request.headers
            ):
                return JSONResponse(
                    {"detail": "Send at most 1 KiB with Content-Length"}, 413
                )
        if not permit(request, "write" if post else "read", 240 if post else 360):
            return JSONResponse({"detail": "Slow down and retry in a minute"}, 429)
        if path.startswith("/api/") or post or path == "/dashboard-state":
            session = sessions.get(request.cookies.get(COOKIE))
            if path != "/api/session" and not session:
                return JSONResponse({"detail": "Start a demo session first"}, 401)
            request.state.demo = session
            if session and post:
                if not permit(request, request.cookies[COOKIE], 45):
                    return JSONResponse({"detail": "Retry in a minute"}, 429)
                session.active = monotonic()
    response = await call_next(request)
    response.headers.update(
        {
            "Cache-Control": "public, max-age=31536000, immutable"
            if path.startswith("/assets/") and response.status_code == 200
            else "no-store",
            "X-Content-Type-Options": "nosniff",
            "X-Frame-Options": "DENY",
            "Referrer-Policy": "no-referrer",
        }
    )
    return response


@app.get("/health")
@app.get("/api/health")
async def health():
    return {"status": "healthy", "mode": "simulation"}


@app.post("/api/session")
async def connect(request: Request, response: Response):
    if not request.state.demo:
        if len(sessions) >= MAX_SESSIONS or not permit(request, "new", 12):
            raise HTTPException(429, "Demo busy. Retry shortly.")
        key = secrets.token_urlsafe(32)
        sessions[key] = Session()
        response.set_cookie(
            COOKIE, key, httponly=True, samesite="strict", secure=bool(HOST)
        )
    return {"mode": "simulation"}


@app.post("/api/tasks", status_code=201)
async def submit(request: Request, work: Work):
    task_id = request.state.demo.add(work)
    request.state.demo.sample = False
    return {"task_id": task_id, "status": "QUEUED"}


@app.get("/api/tasks")
async def tasks(request: Request, limit: int = Query(50, ge=1, le=100)):
    total, rows = serialize_tasks(request.state.demo.env, limit)
    return {"tasks": rows, "total": total}


@app.post("/set-scheduler")
@app.post("/api/simulation/set-scheduler")
async def select(request: Request, policy: Policy):
    demo = request.state.demo
    if demo.env.time_step:
        raise HTTPException(409, "Reset before changing policy.")
    demo.env.scheduler = policy.scheduler
    demo.env.last_marl_decision = {}
    demo.version += 1
    return {"scheduler": policy.scheduler}


class Replay(BaseModel):
    source: Literal["sample", "burst", "video"]
    size: Literal[6, 12, 24]
    scheduler: Scheduler
    run: bool = True


@app.post("/api/replay")
async def replay(request: Request, body: Replay):
    demo = request.state.demo
    demo.prepare(body.source, body.size)
    demo.env.scheduler = body.scheduler
    demo.running = body.run
    return {"total": body.size}


@app.post("/api/fault/{index}/{action}")
async def fault(
    request: Request,
    index: int,
    action: Literal["thermal", "crash", "recover", "quarantine", "migrate"],
):
    demo = request.state.demo
    demo.check_steps()
    if index not in range(len(demo.env.gpus)):
        raise HTTPException(404)
    demo.env.intervene(index, action)
    demo.running = False
    demo.version += 1
    return {"step": demo.env.time_step}


@app.post("/api/simulation/{action}")
@app.post("/{action}")
async def control(request: Request, action: Literal["start", "step", "pause", "reset"]):
    demo = request.state.demo
    if action == "reset":
        demo.reset(demo.env.scheduler)
    elif action == "pause":
        demo.running = False
    else:
        demo.check_steps()
        if demo.env.total_tasks == 0 and not demo.env.busy():
            demo.prepare("sample", 6)
        if action == "step":
            demo.step()
        elif demo.env.busy():
            demo.running = True
        else:
            raise HTTPException(409, "All tasks finished. Add a task or reset.")
    demo.version += 1
    return {"time_step": demo.env.time_step, "running": demo.running}


@app.get("/dashboard-state")
@app.get("/api/simulation/dashboard-state")
@app.get("/api/status")
async def state(request: Request):
    return request.state.demo.snapshot()


@app.get("/api/{view:path}")
async def telemetry(request: Request, view: str):
    demo = request.state.demo
    if view not in {
        "risk",
        "risk/history",
        "risk/monitoring",
        "gpus",
        "events",
        "scheduler/decisions",
    }:
        raise HTTPException(404)
    snapshot = demo.snapshot()
    return {
        "risk": snapshot["risk_monitoring"]["summary"],
        "risk/history": {"history": list(demo.history)},
        "risk/monitoring": {
            "monitoring": snapshot["risk_monitoring"],
            "gpus": snapshot["gpus"],
        },
        "gpus": {"gpus": snapshot["gpus"]},
        "events": {"events": snapshot["events"]},
        "scheduler/decisions": {"decisions": list(demo.decisions)},
    }[view]


@app.websocket("/ws")
@app.websocket("/ws/simulation")
async def stream(socket: WebSocket):
    key = socket.cookies.get(COOKIE)
    demo = sessions.get(key)
    if (
        not permit(socket, "ws", 60)
        or not allowed(socket)
        or not demo
        or demo.sockets >= 2
    ):
        await socket.close(code=1008)
        return
    demo.sockets += 1
    try:
        await socket.accept()
        version = -1
        while sessions.get(key) is demo:
            if version != demo.version:
                version = demo.version
                await asyncio.wait_for(
                    socket.send_text(json.dumps(demo.snapshot())), timeout=4
                )
            try:
                event = await asyncio.wait_for(socket.receive(), timeout=0.25)
            except TimeoutError:
                continue
            if event["type"] != "websocket.disconnect":
                await socket.close(code=1008)
            return
        await socket.close(code=4001)
    except (WebSocketDisconnect, OSError, TimeoutError):
        pass
    finally:
        demo.sockets -= 1


app.mount(
    "/assets", StaticFiles(directory=DIST / "assets", check_dir=False), name="assets"
)


@app.get("/{path:path}")
async def frontend(path: str):
    if (
        path.lstrip("/").split("/")[0]
        in {
            "api",
            "start",
            "pause",
            "step",
            "reset",
            "set-scheduler",
            "health",
            "ws",
            "docs",
            "openapi.json",
            "video-preview",
            "benchmarks",
            "real-execution",
            "run-benchmarks",
            "analyze-video",
        }
        or "." in path
    ):
        raise HTTPException(404)
    return FileResponse(DIST / "index.html")
