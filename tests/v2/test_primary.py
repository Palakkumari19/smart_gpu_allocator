import pandas as pd
import pytest

from v2.analyze import latest
from v2.primary import primary_result


def test_primary_pairing():
    rows = pd.read_csv(latest("workload")).query(
        "condition == 'v2' and target_rho == 1.1"
    )
    assert primary_result(rows)["n_pairs"] == 60
    for broken in (rows.iloc[1:], pd.concat([rows, rows.iloc[:1]])):
        with pytest.raises(ValueError, match="duplicated"):
            primary_result(broken)
