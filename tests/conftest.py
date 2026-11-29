import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def data():
    """Simulated dataset (generated once if data/ is missing)."""
    import run_pipeline as rp
    from simulate import simulate

    if not (ROOT / "data" / "raw" / "municipalities.csv").exists():
        simulate(ROOT / "data")
    muni, counts, ops, adj = rp.load_data()
    df, ref = rp.assemble(muni, counts, ops)
    return df, ref, adj, counts


@pytest.fixture(scope="session")
def clustered(data):
    from clustering import run_clustering

    df, ref, adj, _ = data
    cl, diag = run_clustering(df, 2024)
    return df.merge(cl, on="muni_id"), diag, adj


def toy_counts(rows):
    return pd.DataFrame(rows, columns=["muni_id", "year", "population", "lvc"])
