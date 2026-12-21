"""Build the version 2 README figures from the results of scripts/run_v2.py.

    python scripts/run_v2.py
    python scripts/make_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import plots  # noqa: E402

RESULTS = ROOT / "data" / "processed"
IMAGES = ROOT / "docs" / "images"


def main() -> None:
    premium = pd.read_parquet(RESULTS / "vrp.parquet")
    trades = pd.read_parquet(RESULTS / "straddles.parquet").astype(float)
    strategies = pd.read_parquet(RESULTS / "vol_target.parquet")
    weekly = pd.read_parquet(RESULTS / "weekly_returns.parquet")
    for name, figure in (
        ("vrp.png", plots.plot_vrp(premium)),
        ("straddles.png", plots.plot_straddles(trades)),
        ("vol_target.png", plots.plot_vol_target(strategies, weekly)),
    ):
        print(plots.save_figure(figure, IMAGES / name))


if __name__ == "__main__":
    main()
