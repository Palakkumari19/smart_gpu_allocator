# Local API and session lifecycle

Start one Uvicorn worker using the [quick start](../README.md). The [interactive schema](http://127.0.0.1:8000/docs) lists request fields and aliases.

```bash
base=http://127.0.0.1:8000
curl -fsS "$base/api/health"
curl -fsS -X POST "$base/reset"
curl -fsS -H 'Content-Type: application/json' -d '{"memory_required":2,"execution_time":3}' "$base/api/tasks"
curl -fsS -X POST "$base/step"
curl -fsS "$base/api/tasks"
curl -fsS "$base/api/risk/history?limit=10"
curl -fsS -F file=@sample_videos/sample.mp4 "$base/analyze-video"
```

A successful submission returns HTTP 201 with task_id, status, memory_required, execution_time, decision and timestamp. Acceptance does not guarantee completion. Nonpositive memory fails validation (422), and requests above 8 GB return 400. Execution time ranges from 1 to 100 steps.

| Method | Path | Use |
|---|---|---|
| POST | `/start`, `/pause`, `/step`, `/reset` | Control shared simulation. Reset clears previews and telemetry, retaining the scheduler |
| GET | `/dashboard-state`, `/api/gpus`, `/api/scheduler/decisions`, `/api/events` | Inspect current state and bounded history |
| WebSocket | `ws://127.0.0.1:8000/ws` | Subscribe to snapshots and typed updates. Refresh state after reconnect |
| POST | `/analyze-video` | Multipart file. Check the error field for unsupported or empty files. Oversize supported files return 413 |
| GET | `/video-preview/{task_id}` | In-memory preview, 404 when absent |
| GET | `/api/real-execution/status` | Optional execution service status |
| POST | `/api/benchmarks/run`, `/api/benchmarks/ablation` | Run experiments that write files and update the index |
| GET | `/api/benchmarks/history`, `/api/benchmarks/latest` | Read persistent research results |

Use only trusted local files. CORS is permissive, execution requests can reference local paths, and there is no tenant isolation. The upload limit applies after multipart parsing. Total preview memory can grow until reset. Physical execution may leave temporary files on disk.

## Synthetic benchmark inputs

POST `/api/benchmarks/run` accepts a nonempty list of distinct schedulers. Supported workload profiles are `mixed`, `light_heavy`, `extreme_heavy` and `burst`. Unknown profiles, duplicate policies and invalid seed ranges return 422 before execution. Ablation requests accept 5–300 tasks and 1–10 repetitions. Each repetition uses an unsigned 32-bit seed.

The synthetic stream uses a private random generator per seed. This keeps the existing task sequence reproducible during concurrent generation. Compare task attributes and placement outcomes across repeats. Wall-clock latency, timestamps and experiment IDs vary.

## Isolated console API

The Docker app serves the following paths directly. Local Vite prefixes them with `/console-api` to reach the bounded app mounted on the local server. Unprefixed local requests still operate the shared research server.

First send `POST /api/session` with a same-origin browser request. Keep its HttpOnly cookie. Connect to `/ws` or `/ws/simulation` with the same cookie and origin. Initial and changed snapshots contain the current simulation. An idle close with code 4001 requires a refresh.

| Method | Path | Behavior |
|---|---|---|
| GET | `/health` | Readiness without allocating state |
| POST | `/api/tasks` | Queue an individual task, up to 8 GB and 12 steps |
| POST | `/api/replay` | Replace the current queue with a named preset |
| POST | `/api/fault/{index}/{action}` | Apply one intervention, then pause |
| POST | `/start`, `/pause`, `/step`, `/reset` | Control only this session |
| POST | `/set-scheduler` | Change policy before stepping |
| GET | `/api/status` | Full snapshot including task histories and latest bid per task |

Example replay body

```json
{"source":"burst","size":12,"scheduler":"marl","run":true}
```

Sources are `sample`, `burst` and `video`. Sizes are 6, 12 or 24. The six policy IDs are `marl`, `rl`, `fcfs`, `least_loaded`, `round_robin` and `random`. Set `run` to false to prepare a paused replay. Fault indexes 0–3 correspond to GPU labels 1–4. Actions are `thermal`, `crash`, `quarantine`, `migrate` and `recover`. A run allows 12 interventions. Unavailable extracts return 503. Invalid inputs return 422, unavailable actions 409 and rate limits 429.

The task timeline uses simulation steps. A positive track value identifies a device that advanced execution. Null means waiting and −1 means suspended. Arrival is the boundary before processing. Initial waiting equals first execution step minus arrival minus one. Wall-clock fields belong to the host. Use `execution_steps` for the mapped duration.
