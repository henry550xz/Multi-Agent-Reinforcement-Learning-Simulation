from __future__ import annotations

from pathlib import Path

import pandas as pd


RESULTS_TO_SUMMARIZE = [
    ("Baselines", "results/baselines.csv", "policy"),
    ("K sweep", "results/sweep_k.csv", "k"),
    ("Peer population sweep", "results/sweep_population.csv", "population"),
]

METRIC_COLUMNS = [
    "total_profit",
    "avg_profit",
    "win_rate",
    "market_share",
    "avg_price",
    "price_volatility",
    "profit_margin_avg",
    "demand_capture_efficiency",
    "relative_profit_rank",
    "regret_to_best_peer",
    "runtime_seconds",
]


def summarize_file(label: str, csv_path: str, group_column: str) -> None:
    path = Path(csv_path)
    if not path.exists():
        print(f"\n{label}: missing {csv_path}, skipping.")
        return

    df = pd.read_csv(path)
    if group_column not in df.columns:
        print(f"\n{label}: {csv_path} has no '{group_column}' column, skipping.")
        return

    available_metrics = [column for column in METRIC_COLUMNS if column in df.columns]
    missing_metrics = [column for column in METRIC_COLUMNS if column not in df.columns]
    if not available_metrics:
        print(f"\n{label}: {csv_path} has no requested metric columns, skipping.")
        return

    summary = df.groupby(group_column)[available_metrics].agg(["mean", "std"])

    print(f"\n{label}: {csv_path}")
    if missing_metrics:
        print(f"Missing metric columns: {', '.join(missing_metrics)}")
    print(summary.round(4).to_string())


def main() -> None:
    for label, csv_path, group_column in RESULTS_TO_SUMMARIZE:
        summarize_file(label, csv_path, group_column)


if __name__ == "__main__":
    main()
