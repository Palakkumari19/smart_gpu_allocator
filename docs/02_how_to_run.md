# Setup and experiment workflow

Follow the [README](../README.md) for Python 3.14 and Node 20.20 setup. Run commands from the root with the virtual environment active. Install requirements-dev.txt for the full suite. The OpenCV pin avoids a source build on the tested Mac. PyTorch 2.16 aborted during import there, so the development environment uses 2.15.

## Configuration

Defaults work without a file. To override them, copy .env.example to .env and run the following command.

```bash
python -m uvicorn backend.server:app --env-file .env --host 127.0.0.1 --port 8000
```

AETHERGRID_UPLOAD_MB sets the per-file limit in MiB (positive integer, default 64). AETHERGRID_EXECUTION_MODE defaults to simulation. The optional real_gpu setting requests cuda:0 for video processing. Verify availability at /api/real-execution/status. The scheduler still simulates four GPUs. Never load untrusted pickle checkpoints.

## Data and testing

```bash
python -m pytest tests -q -rs
python -m realdata.fetch_data
python -m pytest tests -q
python -m v2.primary
```

The first run can skip 11 calibration tests until both raw files exist. The downloader uses URLs in realdata/config.py and stores BurstGPT_1.csv and transcoding_mesurment.tsv under realdata/data/raw/. Existing calibration JSON and episode CSVs are tracked. The primary command reads the latest workload CSV and validates complete pairing. The aggregate analysis below covers multiple loads.

## Replaying experiments

Run in a disposable checkout with the datasets. These commands can replace calibration files, plots and reports. Historical timings depend on hardware.

```bash
python -m realdata.run_realdata_benchmark --smoke
python -m v2.analyze
python -m v2.make_results_graphs
```

The smoke run exercises the earlier pipeline. The two v2 commands reuse saved episode files. To rebuild the optional presentation, supply the original template at results/mp.pptx, then run python results/build_ppt.py followed by python results/build_ppt_v2.py. The template is external.

## The v2 investigation

The v2 work asks *why* v1 produced the result it did, fixes what was genuinely broken, and re-tests
under a pre-registration written before the run. It lives in new files and **does not modify any
existing scheduler, the simulator, or `realdata/trace_builder.py`** — so every v1 command above still
behaves exactly as before.

Run these from the repository root with the datasets already downloaded (§3).

### Step 1 — Diagnose (about 6 minutes)

```bash
PYTHONPATH=. .venv/bin/python v2/diagnose.py
PYTHONPATH=. .venv/bin/python v2/make_diagnosis_graphs.py
```

Writes `results/metrics/v2/d1_*`…`d6_*` and six figures `v2_01`…`v2_06`. The one to look at is
`v2_01_choice_availability.png`: it shows that 99.28 % of v1's scheduling decisions had **no eligible
GPU**, which is why every scheduler behaved identically. Written up in `docs/07_diagnosis.md`.

### Step 2 — Verify the corrected load calibration (seconds)

```bash
.venv/bin/python -m pytest tests/v2/test_load_scale_v2.py -v
```

11 tests. They assert that delivered utilisation matches the intended value, that the old v1 path
still reproduces its ~30× defect, and that the calibration scales monotonically.

### Step 3 — Design selection and tuning (about 40 minutes)

```bash
PYTHONPATH=. .venv/bin/python v2/design_select.py
PYTHONPATH=. .venv/bin/python v2/tune.py          # 12 configurations
PYTHONPATH=. .venv/bin/python v2/tune_stage2.py   # 8 more
PYTHONPATH=. .venv/bin/python v2/freeze_config.py # mechanical selection + bootstrap SE
```

**All tuning uses VALIDATION windows and seeds only — never test data.** Every configuration tried,
including the failures, is appended to `logs/v2_tuning_log.csv`. `freeze_config.py` applies the
selection rules mechanically (95 % throughput floor → best score → 1 % tie band → cheapest tie-break)
and writes `results/metrics/v2/frozen_training.json`.

Expect an honest negative: 20 configurations produce only **4 distinct scores**, and the bootstrap
standard error (4.19 %) is wider than the tie band. The chosen configuration is a deterministic
tie-break, not a demonstrated optimum.

### Step 4 — The final test (about 3.3 hours, runs once)

```bash
caffeinate -i env PYTHONPATH=. .venv/bin/python -u v2/final_test.py \
    --regimes workload overlay --conditions v1 v1_corrected v2 \
    > logs/v2/final_test.log 2>&1
```

- `caffeinate -i` stops macOS sleeping mid-run. On Linux, drop it.
- The script **refuses to start** unless `realdata/PREREGISTRATION_V2.md`, `realdata/config_v2.py` and
  `results/metrics/v2/frozen_training.json` are all committed and clean, and it records the
  pre-registration's commit hash in every output file.
- 6,480 episodes: 3 conditions × 2 regimes × 2 windows × 3 loads × 30 seeds × 6 schedulers.
- Progress estimates in the log are unreliable in the first half — the `v1` condition is ~80× slower
  per episode because its broken load scale genuinely simulates ~30× more work.

**This is intended to be run once.** Re-running it after seeing the results would break the
pre-registration.

### Step 5 — Analyse and draw (about 1 minute)

```bash
PYTHONPATH=. .venv/bin/python v2/analyze.py
PYTHONPATH=. .venv/bin/python v2/make_results_graphs.py
```

Reads only the CSVs the final test produced. Writes `results/metrics/v2/v2_analysis.json` and figures
`v2_07`…`v2_13`.

### Where the v2 outputs go

| Path | Contents |
|---|---|
| `realdata/results/realdata_v2_runs_{workload,overlay}_*.csv` | every episode, one row each |
| `realdata/results/realdata_v2_summary_*.json` | config + pre-registration commit hash |
| `results/metrics/v2/` | diagnosis metrics, tuning summaries, frozen config, final analysis |
| `results/graphs/v2/` | 13 figures (`v2_01`–`v2_13`) |
| `logs/v2_tuning_log.csv` | all 20 tuning configurations, failures included |
| `logs/v2/final_test.log` | console output of the final run |

### v2 troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `... is not committed. Commit it before the final test.` | The pre-registration guard is doing its job | Commit the named file, or pass `--allow-dirty-prereg` only for a dry run you will not report |
| Final test seems stuck early on | The `v1` condition simulates ~30× more work per episode | Expected; the second half runs far faster |
| `FileNotFoundError: no v2 results for regime 'overlay'` | `analyze.py` run before the final test finished | Wait for `FINAL TEST COMPLETE` in the log |
| Figures look empty or stale | Analysis not re-run after a new final test | Re-run `v2/analyze.py` before `v2/make_results_graphs.py` |

## Continuous integration

On pushes and pull requests, GitHub Actions runs Python checks on macOS with Python 3.14 and builds the dashboard on Linux with Node 20.20.0. CI uses saved results and skips raw-data tests when the datasets are absent. The dashboard uses the npm lockfile.

To reproduce the Python job, create a fresh virtual environment and run the commands below. The constraints record the tested macOS dependency versions. Other platforms may need additional platform-specific dependencies.

```bash
python -m pip install -r requirements-dev.txt -c .github/ci-constraints.txt
python -m pip check
ruff check --select E9,F63,F7,F82 .
python -m pytest tests -q -rs
python -m v2.primary
```

When updating constraints, install in a dedicated environment, review the version changes and rerun the entire job before merging.
