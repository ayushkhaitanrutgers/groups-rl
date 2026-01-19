# Groups-RL

This repo bundles the AC-Solver codebase and supporting workflows used in our experiments:

- `ac-solver/`: PPO + search on the Andrews-Curtis environment, with extra tooling for demos, behavior cloning, self-imitation learning, and horizon curricula.
- `slurm/`: cluster job scripts used on Amarel.

Nothing in here depends on private data. Model weights and large outputs are intentionally excluded.

## Repo layout

```
.
├── ac-solver/        PPO + AC environment code
├── slurm/            job scripts for Amarel
└── README.md         this file
```

## Requirements

Local machine:
- Python 3.10+ (3.10 recommended)
- Git
- C/C++ toolchain (for some optional barcode analysis utilities)

Cluster (Amarel or similar):
- Slurm
- A conda install under your home or scratch
- AC-Solver is mostly CPU-bound; a GPU is optional

## AC-Solver: setup and usage

### 1) Create a conda env (local or cluster)

```
conda create -n ac-solver python=3.10 -y
conda activate ac-solver
cd ac-solver
pip install -e .
```

### 2) Quick PPO run

```
python ac_solver/agents/ppo.py \
  --seed 1 \
  --num-envs 8 \
  --horizon-length 200 \
  --num-steps 200 \
  --total-timesteps 2000000
```

### 3) Generate search demonstrations

```
python scripts/generate_search_demos.py \
  --states all \
  --limit 512 \
  --search greedy \
  --max-nodes 100000 \
  --out outputs/demos/greedy_demos.npz
```

### 4) Behavior cloning pretrain

```
python scripts/pretrain_bc.py \
  --demos outputs/demos/greedy_demos.npz \
  --out outputs/checkpoints/bc_init.pt \
  --epochs 5 \
  --batch-size 1024 \
  --learning-rate 1e-4 \
  --nodes-counts 512 512
```

### 5) PPO with SIL + curriculum (single run)

```
python scripts/ppo_with_csv.py \
  --exp-name ac_solver_sil \
  --horizon-length 200 \
  --num-steps 200 \
  --total-timesteps 40000000 \
  --num-envs 28 \
  --nodes-counts 512 512 \
  --learning-rate 2.3e-4 \
  --gamma 0.999 \
  --num-minibatches 4 \
  --update-epochs 1 \
  --anneal-lr False \
  --sil-weight 0.1 \
  --sil-batch-size 512 \
  --sil-buffer-size 200000 \
  --sil-min-adv 0.0 \
  --sil-value-coef 0.5 \
  --curriculum \
  --curriculum-start 0 \
  --curriculum-end 0 \
  --curriculum-warmup 0.1
```

### 6) Horizon schedule (200 -> 400 -> 800 -> 1200)

```
python scripts/run_horizon_schedule.py \
  --checkpoint-dir outputs/checkpoints/schedule_run \
  --csv-dir outputs/metrics_schedule_run \
  --exp-prefix ac_solver_curriculum \
  --phases 200 400 800 1200 \
  --timesteps 10000000 15000000 25000000 50000000 \
  --seed 1 \
  --num-envs 28 \
  --nodes-counts 512 512 \
  --learning-rate 2.3e-4 \
  --gamma 0.999 \
  --num-minibatches 4 \
  --update-epochs 1 \
  --anneal-lr False \
  --sil-weight 0.1 \
  --sil-batch-size 512 \
  --sil-buffer-size 200000 \
  --sil-min-adv 0.0 \
  --sil-value-coef 0.5 \
  --curriculum \
  --curriculum-start 0 \
  --curriculum-end 0 \
  --curriculum-warmup 0.1
```

The schedule runner will resume from existing checkpoints in the target directory. If it finds `ckpt_final.pt` for a phase, it will skip that phase.

### 7) Metrics

Each run writes a CSV to `outputs/metrics_*/ppo_metrics_*.csv`. The most important columns are:
- `charts/solved`: number of distinct presentations solved
- `charts/highest_solved`: highest solved index
- `charts/global_step`: total environment interactions

## Amarel (Slurm) workflows

All job scripts we used are in `slurm/`. You can submit them with `sbatch` from your login node.

Examples:

```
sbatch slurm/run_ac_solver_sil_curriculum_long.slurm
sbatch slurm/run_ac_solver_sil_curr_long_resume.slurm
```

Common status commands:

```
squeue -u $USER
sacct -j <jobid> --format=JobID,State,Elapsed,Start,End
```

To resume a timed-out run:
- Point `run_horizon_schedule.py` at the existing checkpoint directory.
- It will skip completed phases and continue from the latest `ckpt.pt`.

## Notes

- Model weights are not committed. Download or point to models separately.
- Large outputs and W&B logs are ignored by git.
- If you want the paper’s 431 solved result, run h200 for ~750M timesteps with `anneal_lr=False` and a stable seed (e.g., 42).

## License

See `ac-solver/LICENSE.md`.
