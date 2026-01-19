#!/usr/bin/env python3
"""Run PPO training and log key metrics to a CSV file for plotting."""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import wandb


CSV_FIELDS = [
    "charts/global_step",
    "charts/episode",
    "charts/normalized_returns_mean",
    "charts/normalized_lengths_mean",
    "charts/learning_rate",
    "charts/solved",
    "charts/unsolved",
    "charts/highest_solved",
    "losses/value_loss",
    "losses/policy_loss",
    "losses/entropy_loss",
    "losses/approx_kl",
    "losses/explained_variance",
    "losses/clipfrac",
    "losses/sil_loss",
    "losses/sil_policy_loss",
    "losses/sil_value_loss",
    "debug/advantages_mean",
    "debug/advantages_std",
    "debug/sil_buffer_size",
    "charts/curriculum_limit",
]


class CsvLogger:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("w", newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=CSV_FIELDS)
        self._writer.writeheader()

    def log(self, data: dict) -> None:
        row = {key: data.get(key) for key in CSV_FIELDS}
        self._writer.writerow(row)
        self._file.flush()

    def close(self) -> None:
        self._file.close()


def main() -> None:
    csv_path = Path(os.environ.get("AC_SOLVER_CSV", "outputs/ppo_metrics.csv"))
    csv_logger = CsvLogger(csv_path)

    orig_init = wandb.init

    def init_wrapper(*args, **kwargs):
        run = orig_init(*args, **kwargs)
        orig_log = wandb.log

        def log_wrapper(data, *log_args, **log_kwargs):
            csv_logger.log(data)
            return orig_log(data, *log_args, **log_kwargs)

        wandb.log = log_wrapper  # type: ignore[assignment]
        return run

    wandb.init = init_wrapper  # type: ignore[assignment]

    if "--wandb-log" not in sys.argv:
        sys.argv.append("--wandb-log")
    if "--exp-name" not in sys.argv:
        sys.argv.extend(["--exp-name", "ac_solver_ppo_csv"])

    from ac_solver.agents.ppo import train_ppo

    try:
        train_ppo()
    finally:
        csv_logger.close()


if __name__ == "__main__":
    main()
