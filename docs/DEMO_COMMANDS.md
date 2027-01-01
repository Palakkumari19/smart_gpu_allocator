# Local demo

Complete the [setup](02_how_to_run.md) first. Run from the repository root with the virtual environment active.

1. Run `python -m examples.baseline` to compare FCFS, Round Robin and Least Loaded placements.
2. Run `python -m pytest tests/test_marl_bidding.py tests/test_marl_reward.py tests/test_gpu_memory_accounting.py -q` to check bidding, rewards and capacity.
3. Start both servers in the [quick start](../README.md). Use the [API examples](API.md) to submit a 2 GB job. Step through the GPU and risk views. Reset after the demo.
4. Run `python -m v2.primary` and explain why the negative signed improvement favors Least Loaded. Show the [saved plot](../results/graphs/v2/v2_08_primary_hypothesis.png) if a live demo is unavailable.

For a disconnected dashboard, check port 8000 and use the same hostname for both servers. Run a single API worker. If the raw data is absent, use the saved comparison.
