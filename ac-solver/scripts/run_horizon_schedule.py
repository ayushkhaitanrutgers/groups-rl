#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

DEFAULT_PHASES = [200, 400, 800, 1200]
DEFAULT_TIMESTEPS = [10_000_000, 15_000_000, 25_000_000, 50_000_000]


def _load_checkpoint_steps(path: Path) -> int:
    try:
        import torch
    except ImportError:
        return 0
    try:
        checkpoint = torch.load(path, map_location="cpu")
    except Exception as exc:
        print(f"Warning: failed to load checkpoint {path}: {exc}")
        return 0
    return int(checkpoint.get("global_step", 0) or 0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PPO across multiple horizons.")
    parser.add_argument(
        "--phases",
        nargs="+",
        type=int,
        default=DEFAULT_PHASES,
        help="sequence of horizon lengths",
    )
    parser.add_argument(
        "--timesteps",
        nargs="+",
        type=int,
        default=DEFAULT_TIMESTEPS,
        help="total timesteps for each phase",
    )
    parser.add_argument(
        "--exp-prefix",
        type=str,
        default="ac_solver_curriculum",
        help="prefix for experiment names",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="outputs/checkpoints",
        help="directory where phase checkpoints are stored",
    )
    parser.add_argument(
        "--csv-dir",
        type=str,
        default="outputs",
        help="directory where CSV metrics are stored",
    )
    parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="checkpoint to seed the first phase",
    )
    parser.add_argument(
        "--demo-dataset",
        type=str,
        default=None,
        help="demo dataset for imitation loss",
    )
    parser.add_argument(
        "--demo-weight",
        type=float,
        default=0.0,
        help="weight for demo loss",
    )
    parser.add_argument(
        "--demo-batch-size",
        type=int,
        default=256,
        help="demo batch size",
    )
    parser.add_argument(
        "--python",
        type=str,
        default=sys.executable,
        help="python interpreter to use",
    )

    args, extra_args = parser.parse_known_args()
    extra_args = [arg for arg in extra_args if arg != "--"]

    if len(args.phases) != len(args.timesteps):
        raise SystemExit("phases and timesteps must have the same length")

    checkpoint_dir = Path(args.checkpoint_dir)
    csv_dir = Path(args.csv_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    csv_dir.mkdir(parents=True, exist_ok=True)

    resume_from = args.resume_from

    for horizon, total_steps in zip(args.phases, args.timesteps):
        run_name = f"{args.exp_prefix}_h{horizon}"
        phase_out_dir = checkpoint_dir / run_name
        phase_out_dir.mkdir(parents=True, exist_ok=True)
        phase_resume = resume_from
        phase_total_steps = int(total_steps)

        phase_final = phase_out_dir / "ckpt_final.pt"
        phase_ckpt = phase_out_dir / "ckpt.pt"

        if phase_final.exists():
            print(f"Skipping {run_name}: found {phase_final}")
            resume_from = str(phase_final)
            continue

        if phase_ckpt.exists():
            completed_steps = _load_checkpoint_steps(phase_ckpt)
            remaining = max(0, phase_total_steps - completed_steps)
            if remaining <= 0:
                print(
                    f"Skipping {run_name}: checkpoint already at {completed_steps} steps"
                )
                resume_from = str(phase_ckpt)
                continue
            phase_total_steps = remaining
            phase_resume = str(phase_ckpt)
            print(
                f"Resuming {run_name} from {phase_ckpt} "
                f"(remaining steps: {phase_total_steps})"
            )

        cmd = [
            args.python,
            "scripts/ppo_with_csv.py",
            "--exp-name",
            run_name,
            "--run-name",
            run_name,
            "--horizon-length",
            str(horizon),
            "--num-steps",
            str(horizon),
            "--total-timesteps",
            str(int(phase_total_steps)),
            "--out-dir",
            str(checkpoint_dir),
        ]
        if phase_resume:
            cmd.extend(["--resume-from", phase_resume])
        if args.demo_dataset:
            cmd.extend(
                [
                    "--demo-dataset",
                    args.demo_dataset,
                    "--demo-weight",
                    str(args.demo_weight),
                    "--demo-batch-size",
                    str(args.demo_batch_size),
                ]
            )
        cmd.extend(extra_args)

        env = os.environ.copy()
        env["AC_SOLVER_CSV"] = str(csv_dir / f"ppo_metrics_{run_name}.csv")

        print("Running:", " ".join(cmd))
        subprocess.run(cmd, check=True, env=env)

        final_ckpt = phase_out_dir / "ckpt_final.pt"
        ckpt = final_ckpt if final_ckpt.exists() else phase_out_dir / "ckpt.pt"
        resume_from = str(ckpt)

    print(f"Curriculum complete. Last checkpoint: {resume_from}")


if __name__ == "__main__":
    main()
