"""Recompute the preregistered comparison from saved workload episodes."""

import json
from itertools import product

import pandas as pd

from realdata import config_v2 as config
from v2.analyze import eligibility, latest, paired_test


def primary_result(frame):
    """Require one observation per scheduler, test window and seed."""
    rows = frame.query(
        "condition == 'v2' and regime == 'workload' and target_rho == 1.1"
    )
    keys = ["window", "seed", "scheduler"]
    expected = set(product(config.TEST_WINDOWS, config.TEST_SEEDS, config.SCHEDULERS))
    actual = set(rows[keys].itertuples(index=False, name=None))
    if actual != expected or len(rows) != len(expected):
        raise ValueError("Incomplete or duplicated primary comparison")
    metric = "risk_per_completed_task"
    if rows[[metric, "completed_tasks"]].isna().any().any():
        raise ValueError("Missing primary measurements")
    return paired_test(
        rows, metric, config.TREATMENT, eligibility(rows)["eligible"], False
    )


if __name__ == "__main__":
    source = latest("workload")
    print(
        json.dumps(
            {"source": source.name, **primary_result(pd.read_csv(source))}, indent=2
        )
    )
