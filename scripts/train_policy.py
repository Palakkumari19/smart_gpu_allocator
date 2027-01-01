"""Seeded local demonstration of training and exporting a fresh MARL table."""

import random
from pathlib import Path
import numpy as np
from simulation.environment import GPUEnvironment
from workload.task_generator import EnhancedTask


def train(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    env = GPUEnvironment("marl")
    env.enable_deterministic_physics()
    rng = random.Random(seed)
    env.attach_workload_trace(
        [
            [EnhancedTask("Video", rng.choice([1, 2, 3, 4]), rng.randint(2, 8))]
            for _ in range(120)
        ]
    )
    for _ in range(120):
        env.step()
    return env.marl_manager


if __name__ == "__main__":
    target = Path("outputs/local-demo.pkl")
    if target.exists():
        raise SystemExit("Move the previous local export before training again.")
    target.parent.mkdir(exist_ok=True)
    manager = train()
    manager.save_models(target)
    print(target, sum(len(a.q_table) for a in manager.agents), "states")
