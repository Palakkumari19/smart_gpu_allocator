# AETHERGRID · Smart GPU Allocator

**[Open the live demo](https://aethergrid-demo.onrender.com)** · [Dashboard V2 walkthrough](#live-dashboard) · [Quick start](#quick-start) · [Experiment results](#experiment-results) · [Architecture](#architecture) · [Contributors](#contributors)

**A GPU scheduling simulator for comparing multi-agent reinforcement learning with traditional placement rules.** Replay real workload traces on four virtual 8 GB GPUs, inspect individual scheduling decisions, and measure how much work finishes at a given level of risk.

## What does a safer placement look like?

A video job needs 3 GB of memory. One GPU has a short queue but only 2 GB free. Another has room but is recovering from a crash. How should the scheduler choose between the two remaining cards?

AETHERGRID lets you follow that decision from arrival to completion.

- **Compare six policies in the registered study** on the same arrivals, from first come, first served (FCFS), Round Robin and Least Loaded to single-agent Q-learning, multi-agent reinforcement learning (MARL) and risk-aware MARL.
- **Inspect each bid** to see how Q values, memory headroom, temperature and expected failure cost affect the winner.
- **Replay measured workloads** from BurstGPT and the UCI video transcoding dataset, or generate synthetic traffic and inject simulated faults.

## Quick start

The simulator and saved experiment analysis run on a CPU. No GPU, account, database or dataset download is required for these commands. Use Python 3.14 and run from the repository root in a POSIX shell.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m examples.baseline
python -m v2.primary
```

The first demo prints placement decisions from traditional schedulers. The second command reads saved episode data and reports the strongest eligible baseline, confidence interval and win rate. To see agents bid for tasks, run `python -m examples.marl`.

## Live dashboard

The [hosted demo](https://aethergrid-demo.onrender.com) runs on Render. It may take a moment to wake up after inactivity. The hosted version can differ from Dashboard V2 on this branch.

### Try Dashboard V2

1. On **Overview**, choose **Guided tour** for a walkthrough or **Start Sample Simulation** to run six tasks. Cluster and GPU trends appear after two recorded steps.
2. In **Simulator**, let the sample finish. Choose another scheduler, keep the same intensity and select **Start new sample**. Compare both runs in **Run comparison**.
3. In **Real Workloads**, select a chart bar to see how a recorded input maps to estimated GPU memory and duration. The current workload continues until you choose **Start new replay**.

| Route | What to try |
|---|---|
| `/overview` | Track cluster utilization and adjust VRAM and temperature warnings |
| `/simulator` | Follow the current step and inspect queued, running, suspended and completed tasks |
| `/agents` | Inspect per-task bids, feasibility, state bins, Q values and reward |
| `/faults` | Prepare the drill, interrupt a GPU and observe recovery or retry |
| `/workloads` | Compare presets derived from [BurstGPT and UCI 335](realdata/reports/data_profile.md) |
| `/benchmarks` | Filter historical replay, stress and synthetic measurements |
| `/research` | Review the historical findings, baseline cutoff and paired outcomes |
| `/architecture` | Follow the control and telemetry paths |

The live policies are risk-aware MARL, single-agent RL, FCFS, Round Robin, Least Loaded and Random. Historical six-policy studies substitute risk-blind MARL for Random.

**RL policy status.** The console labels both RL policies **Untrained**. They use initial Q tables with learning disabled. The Research page shows saved experiment results independently of your live session.

For a reproducible, local-only training example, run `python -m scripts.train_policy`. It saves a fresh 120-step model to the ignored path `outputs/local-demo.pkl` and refuses to overwrite an existing export. Load only your own trusted export using `env.marl_manager.load_models(path)` on a new `GPUEnvironment("marl")`, then call `env.set_eval_mode()`. This exercise makes no claim about historical weights or improved performance.

### Run the dashboard locally

For a bounded CPU demo with separate browser sessions, follow the [Docker and Render deployment guide](docs/DEPLOYMENT.md). The public build serves the dashboard and API together. The steps below run the full local research environment.

After [Quick start](#quick-start), start the API with the virtual environment active. Defaults work without an environment file. For custom settings, see [configuration](docs/02_how_to_run.md#configuration).

```bash
python -m uvicorn backend.server:app --host 127.0.0.1 --port 8000
```

In another terminal, use Node.js 20.20 and npm to start the frontend from the repository root.

```bash
cd frontend
npm ci
npm run dev -- --host 127.0.0.1
```

Open the [dashboard](http://127.0.0.1:3000) and start a sample. For the separate local research server, submit a 2 GB task through the [interactive API](http://127.0.0.1:8000/docs) or run the following command, then advance the simulation and inspect the GPU cards and decision history.

```bash
curl -fsS http://127.0.0.1:8000/api/tasks \
  -H 'Content-Type: application/json' \
  -d '{"memory_required":2,"execution_time":3}'
```

Use [/local](http://127.0.0.1:3000/local) for video and full research tools. The unprefixed research API shares a single simulation across clients and has no authentication. The console uses a separate cookie-scoped API at `/console-api`. Keep it on localhost. The [API guide](docs/API.md) covers simulation controls, WebSocket updates and video uploads.

## Experiment results

**Least Loaded achieved lower risk per completed task than risk-aware MARL.** The preregistered comparison used two workload windows and 30 seeds at near-capacity offered load (ρ = 1.1). Risk-aware MARL won 6 of 60 matched comparisons (10%), below the required 60% win rate. The primary hypothesis was **rejected**.

| Scheduler | Mean risk per completed task ↓ |
|---|---:|
| Least Loaded | **0.002666** |
| Risk-aware MARL | 0.003095 |

**Why Least Loaded?** To qualify, a baseline had to complete at least 80% of the best average task count in the workload-only runs (121.04 of 151.30 tasks). Single-agent RL scored lower on risk per completed task (0.002202) but averaged only 108.53 completions. Least Loaded averaged 151.18 completions and had the lowest risk per completed task among eligible baselines.

![Risk per completed task across six policies and paired differences between risk-aware MARL and Least Loaded](results/graphs/v2/v2_08_primary_hypothesis.png)

The score divides each episode’s mean simulated risk by its completed task count, with a minimum denominator of one. It measures the simulator’s behavior. Physical GPU failure rates would require independent hardware telemetry.

An earlier experiment compressed one hour of arrivals into 120 simulation steps. Most jobs had no feasible placement, so scheduler choice rarely mattered. The revised experiment measures the memory and duration of incoming tasks against the available capacity over the same time horizon.

[Study design](realdata/PREREGISTRATION_V2.md) · [Load calibration diagnosis](docs/07_diagnosis.md) · [Detailed findings](docs/05_results_and_findings.md) · [Workload data](realdata/reports/data_profile.md)

## Architecture

```mermaid
flowchart TD
    UI[React dashboard] <-->|HTTP and WebSocket| API[FastAPI]
    API --> Env[GPUEnvironment]
    Data[Synthetic jobs and mapped traces] --> Runner[Experiment runner]
    Runner --> Env
    Env --> Policy[Scheduler]
    Policy --> GPU[Admission and simulated execution]
    GPU --> Risk[Risk and reliability history]
    Risk --> Policy
    GPU --> Env
    Env --> Runner
    Runner --> Files[Episode CSV and JSON]
    Files --> Analysis[Paired statistical analysis]
```

The scheduler proposes a placement. The GPU checks capacity and health again before reserving memory. This separation lets the simulator enforce the same admission rules across policies.

| Directory | Responsibility |
|---|---|
| [simulation/](simulation/) | GPU state, task queues, risk scoring and fault injection |
| [schedulers/](schedulers/) | Traditional policies and NumPy-based Q-learning agents |
| [workload/](workload/) · [realdata/](realdata/) | Synthetic traffic, dataset loaders and trace mapping |
| [training/](training/) · [benchmarking/](benchmarking/) | Standalone training, scheduler comparisons and ablation studies |
| [evaluation/](evaluation/) · [v2/](v2/) | Paired statistics, corrected load calibration and frozen experiment design |
| [backend/](backend/) · [frontend/](frontend/) | FastAPI, WebSockets, React, Vite, Tailwind CSS and Recharts |
| [execution/](execution/) | Optional OpenCV and PyTorch video processing, separate from simulated placement |
| [examples/](examples/) · [scripts/](scripts/) · [tests/](tests/) | Runnable demos, manual checks and pytest suites |
| [docs/](docs/) · [results/](results/) | Technical guides, metrics and figures |

## Testing and reproducibility

See [Reading synthetic benchmark results](docs/BENCHMARKING.md) for latency units, unfinished tasks and GPU fairness.

Install the development dependencies in the same virtual environment. They include PyTorch for video execution tests.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests -q -rs
```

Eleven calibration tests skip when raw data is absent. To include them, download the datasets and rerun the suite.

```bash
python -m realdata.fetch_data
python -m pytest tests -q
```

See [setup and configuration](docs/02_how_to_run.md) for environment variables and replay instructions, the [demo guide](docs/DEMO_COMMANDS.md) for a short walkthrough, and the [codebase overview](docs/01_codebase_overview.md) for implementation details.

## Development History

The [development timeline](docs/DEVELOPMENT_HISTORY.md) traces the September prototype, October experiments and January maintenance, with the evidence for each milestone.

## License

The repository has no project-wide license file. The frontend package declares ISC. The datasets have separate terms.

## Contributors

BMS Institute of Technology and Management, Department of Computer Science & Business Systems

- Amisha Verma
- Chitrbhanu B
- Palak Kumari
- Payal A Bhavesh

**Project guide** — Dr. Pradeep Kumar G M, Professor
