#!/bin/bash
#SBATCH --job-name=ac_hybrid
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/home/ak2530/ac_solver_hybrid_%j.out
#SBATCH --error=/home/ak2530/ac_solver_hybrid_%j.err
#SBATCH --mail-user=ayush.khaitan@rutgers.edu
#SBATCH --mail-type=END,FAIL

set -euo pipefail

cd /scratch/ak2530/ac-solver

export WANDB_MODE=offline
export WANDB_SILENT=true

DEMO_PATH="outputs/demos/greedy_demos_${SLURM_JOB_ID}.npz"
BC_PATH="outputs/checkpoints/bc_init_${SLURM_JOB_ID}.pt"
CHECKPOINT_DIR="outputs/checkpoints/hybrid_${SLURM_JOB_ID}"
CSV_DIR="outputs/metrics_hybrid_${SLURM_JOB_ID}"
mkdir -p "${CSV_DIR}"

CONDA_BIN="/home/ak2530/miniconda3_new/bin/conda"
ENV_PATH="/scratch/ak2530/conda/envs/ac-solver"

${CONDA_BIN} run --no-capture-output -p "${ENV_PATH}" \
  python scripts/generate_search_demos.py \
  --states all \
  --limit 512 \
  --search greedy \
  --max-nodes 100000 \
  --out "${DEMO_PATH}"

${CONDA_BIN} run --no-capture-output -p "${ENV_PATH}" \
  python scripts/pretrain_bc.py \
  --demos "${DEMO_PATH}" \
  --out "${BC_PATH}" \
  --epochs 5 \
  --batch-size 1024 \
  --learning-rate 1e-4 \
  --nodes-counts 512 512 \
  --cuda

${CONDA_BIN} run --no-capture-output -p "${ENV_PATH}" \
  python scripts/run_horizon_schedule.py \
  --resume-from "${BC_PATH}" \
  --demo-dataset "${DEMO_PATH}" \
  --demo-weight 0.1 \
  --demo-batch-size 256 \
  --checkpoint-dir "${CHECKPOINT_DIR}" \
  --csv-dir "${CSV_DIR}" \
  --exp-prefix "ac_solver_hybrid" \
  --phases 200 400 800 1200 \
  --timesteps 10000000 15000000 25000000 50000000 \
  --seed 1 \
  --num-envs 28 \
  --nodes-counts 512 512 \
  --learning-rate 1e-4 \
  --gamma 0.999 \
  --num-minibatches 4 \
  --update-epochs 1 \
  --clip-coef 0.2 \
  --ent-coef 0.01 \
  --vf-coef 0.5 \
  --epsilon 1e-5 \
  --target-kl 0.01 \
  --gae-lambda 0.95 \
  --lr-decay linear \
  --min-lr-frac 0 \
  --anneal-lr True \
  --norm-adv True \
  --clip-vloss True
