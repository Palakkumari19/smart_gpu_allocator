# AETHERGRID on Render

The Docker image serves the compiled React dashboard, FastAPI and WebSockets at one origin. It runs one Uvicorn worker and one service instance because each browser's simulator lives in process memory. No database, GPU, dataset, model download, API key or persistent disk is required.

## Choose the entry point

| Entry point | Intended use |
|---|---|
| `backend.demo:app` | Public CPU simulation with browser sessions, a limited API and the Vite production build |
| `backend.server:app` | Local research tools, shared state, uploads and full benchmarks. Keep this service on loopback |

The public image imports the same `GPUEnvironment`, GPU, queue and scheduling implementations as the research tools. It sets evaluation mode and uses initial policy values. The repository contains no deployed trained checkpoint. This interactive comparison does not reproduce the registered study. See [research findings](05_results_and_findings.md).

## Build and run locally

Run from the repository root with Docker Desktop or Docker Engine running.

```bash
docker build -t aethergrid:render .
docker run --rm --name aethergrid-demo --cpus=0.1 --memory=512m --memory-swap=512m \
  -p 127.0.0.1:10000:10000 -e PORT=10000 aethergrid:render
```

Visit [the local demo](http://127.0.0.1:10000). In another terminal check readiness and container usage.

```bash
curl -fsS http://127.0.0.1:10000/health
docker stats --no-stream aethergrid-demo
docker exec aethergrid-demo cat /sys/fs/cgroup/memory.peak
```

The peak counter requires cgroup v2. Use `docker stop aethergrid-demo` to stop this test. For the full local development workflow use the [README](../README.md#live-dashboard).

## Publish after review

Check the six local experiment changes separately. Pushing this branch sends committed files only.

```bash
git switch deployment/render
git fetch origin
git merge-base --is-ancestor 68db3c7 HEAD &&
git merge-base --is-ancestor origin/integration/history-and-quality HEAD &&
git push -u origin deployment/render
```

If either ancestry check fails, review branch divergence before publishing.

## Create one Render service

After publication choose one of these paths. Creating the service starts its first deployment.

1. In Render choose **New → Blueprint**, connect the repository, select `deployment/render`, use `render.yaml` at the repository root and review the single Free web service before applying. Alternatively use **New → Web Service** with the settings below.
2. Pick an available region near your audience, for example Singapore for India. Use the assigned onrender.com hostname. If the proposed service name is taken, choose a unique suffix.
3. Wait for a successful build and healthy status. Visit the assigned HTTPS URL and test the checks below before adding the URL to GitHub or a résumé.
4. Automatic deploys are off. Use **Manual Deploy → Deploy latest commit** for reviewed updates. If the branch changes after merging, update both the service branch and Blueprint first.

| Dashboard field | Value |
|---|---|
| Repository | `Palakkumari19/smart_gpu_allocator` |
| Service name | `aethergrid-demo` if available |
| Branch | `deployment/render` |
| Runtime | Docker |
| Root directory | Leave blank |
| Dockerfile path | `./Dockerfile` |
| Docker build context | `.` |
| Docker command, pre-deploy command | Leave blank |
| Health check path | `/health` |
| Instance | Free, one replica |
| Auto-deploy | Off |
| Secrets, disk, build arguments | None |

### Environment and routing

- Render supplies `PORT` and `RENDER_EXTERNAL_HOSTNAME`. The container binds to `0.0.0.0` on that port, defaulting to 10000. Do not override the generated hostname.
- Only set `DEMO_HOST` if using a custom HTTPS domain. Supply the exact hostname without scheme or path. This replaces the allowed Render hostname. Send visitors to the configured origin.
- Without either hostname the demo only accepts browser controls from HTTP loopback. HTTPS deployments issue a Secure, HttpOnly, SameSite Strict host cookie. Cross-origin requests require no CORS exceptions. Browser writes and sockets require an exact origin match.
- Docker builds with `VITE_PUBLIC_DEMO=true`. The server's allowlist applies independently of the UI. Vite development uses the local API proxy. Production uses relative requests and same-host `wss` over HTTPS.
- [Render service ports](https://render.com/docs/web-services), [environment variables](https://render.com/docs/environment-variables), [WebSockets](https://render.com/docs/websocket) and [Blueprint settings](https://render.com/docs/blueprint-spec) describe the hosting interface.

## Verify the demo

1. Open `/health` and check for healthy simulation status. Refresh `/live/dashboard` and wait for Connected. The browser creates a session at `POST /api/session` before opening `/ws`. The alternate socket is `/ws/simulation`.
2. Select a scheduler, then Start Simulation with an empty queue. Six jobs arrive together. A step normally runs once a second. Pause, single-step and resume. Compare the recorded completion count and elapsed steps after resetting and selecting another policy. Random choices and simulated faults can vary.
3. Reset and submit a custom profile. The task is queued until the next step. Check the GPU, queue, risk and event panels. Only MARL produces bidding decisions.
4. Open a separate private browser context. Confirm its queue starts empty and that resetting it leaves the first queue intact. Tabs sharing cookies share one session. Refresh restores active state.
5. Interrupt the network briefly and reconnect. The UI retries with backoff and receives a new snapshot. An expired session asks for a refresh. A process restart discards all sessions.

## Operating limits

- 12 browser sessions, two sockets each, five minutes without controls before expiry. Reset clears the simulation and retains up to six sample comparisons. A restart discards comparisons.
- At most 24 submitted tasks per run, 8 GB simulated memory and 12 steps per task, 60 steps per run. Execution pauses when work drains or the cap is reached. A run can take longer than 60 wall-clock seconds under CPU contention or while paused.
- 1 KiB request bodies and incoming socket frames. Sockets deliver updates only. No file uploads, arbitrary model execution, server-side training or unrestricted benchmark jobs.
- Each session allows 45 writes per minute. Direct peer ceilings per minute are 12 new sessions, 240 writes, 360 reads and 60 socket attempts. Proxied users can share a peer limit. Health and static assets are exempt. A 429 means wait and retry. These in-process limits are intended for a small demo.
- [Render Free](https://render.com/docs/free) can spin down after 15 minutes without incoming traffic. Allow time for the first request to wake the service. [Compute plans](https://render.com/docs/blueprint-spec) list Free at 0.1 CPU and 512 MB. For interviews where cold starts are unacceptable, consider one paid 0.5 CPU, 512 MB instance.
- A 403 on controls usually indicates a hostname or protocol mismatch. Check the HTTPS origin and hostname variables. A 401 means the cookie or session is missing. Check browser cookie settings and reload. A health check can succeed even if the browser origin is misconfigured.

## Local verification baseline

Docker Desktop on ARM64, with 0.1 CPU and a 512 MiB memory limit, reached health in 20.7 seconds from container launch with the image already built. The cgroup peak was 55.9 MiB across startup, the browser checks and ten concurrent six-task sample runs. Those concurrent runs finished in 14.1 seconds overall. The uncompressed image was about 335 MB. These are local measurements of a small workload. Hosted cold starts, CPU contention and larger queues will vary.
