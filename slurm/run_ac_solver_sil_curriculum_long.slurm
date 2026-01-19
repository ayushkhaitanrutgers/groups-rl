#!/bin/bash
#SBATCH --job-name=ac_silcur_long
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/home/ak2530/ac_solver_sil_curr_long_%j.out
#SBATCH --error=/home/ak2530/ac_solver_sil_curr_long_%j.err
#SBATCH --mail-user=ayush.khaitan@rutgers.edu
#SBATCH --mail-type=END,FAIL
#SBATCH --requeue
#SBATCH --signal=B:USR1@120

set -euo pipefail

requeue_job() {
  echo "Caught signal, requeueing job ${SLURM_JOB_ID}" >&2
  scontrol requeue "${SLURM_JOB_ID}"
  exit 0
}

trap requeue_job USR1
trap requeue_job TERM

cd /scratch/ak2530/ac-solver

export WANDB_MODE=offline
export WANDB_SILENT=true
export PYTHONUNBUFFERED=1

CHECKPOINT_DIR="outputs/checkpoints/sil_curr_long_${SLURM_JOB_ID}"
CSV_DIR="outputs/metrics_sil_curr_long_${SLURM_JOB_ID}"
mkdir -p "${CSV_DIR}"

CONDA_BIN="/home/ak2530/miniconda3_new/bin/conda"
ENV_PATH="/scratch/ak2530/conda/envs/ac-solver"

${CONDA_BIN} run --no-capture-output -p "${ENV_PATH}" \
  python scripts/run_horizon_schedule.py \
  --checkpoint-dir "${CHECKPOINT_DIR}" \
  --csv-dir "${CSV_DIR}" \
  --exp-prefix "ac_solver_sil_curr_long" \
  --phases 200 400 800 1200 \
  --timesteps 60000000 90000000 150000000 300000000 \
  --seed 1 \
  --num-envs 28 \
  --nodes-counts 512 512 \
  --learning-rate 2.3e-4 \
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
  --anneal-lr False \
  --norm-adv True \
  --clip-vloss True \
  --sil-weight 0.1 \
  --sil-batch-size 512 \
  --sil-buffer-size 200000 \
  --sil-min-adv 0.0 \
  --sil-value-coef 0.5 \
  --curriculum \
  --curriculum-start 0 \
  --curriculum-end 0 \
  --curriculum-warmup 0.1 \
  --resume-optimizer True \
  --checkpoint-interval 50
