#!/usr/bin/env python3
"""Plot PPO metrics from a CSV log."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def load_series(csv_path: Path) -> tuple[list[float], list[float]]:
    steps: list[float] = []
    returns: list[float] = []

    with csv_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if "charts/global_step" not in reader.fieldnames or "charts/normalized_returns_mean" not in reader.fieldnames:
            raise SystemExit("CSV missing expected columns")
        for row in reader:
            if not row.get("charts/global_step"):
                continue
            steps.append(float(row["charts/global_step"]))
            returns.append(float(row["charts/normalized_returns_mean"]))

    if not steps:
        raise SystemExit("CSV has no data rows")
    return steps, returns


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="csv_path", required=True, help="CSV metrics file")
    parser.add_argument("--out", dest="out_path", required=True, help="Output PNG")
    args = parser.parse_args()

    csv_path = Path(args.csv_path)
    out_path = Path(args.out_path)

    steps, returns = load_series(csv_path)

    plt.figure(figsize=(8, 5))
    plt.plot(steps, returns, marker="o", linewidth=1.5)
    plt.xlabel("Global step")
    plt.ylabel("Normalized returns (mean)")
    plt.title("AC-Solver PPO Training")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=160)


if __name__ == "__main__":
    main()
