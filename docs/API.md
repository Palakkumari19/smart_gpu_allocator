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
