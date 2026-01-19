#!/bin/bash
#SBATCH --job-name=ac_paper_t200
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/home/ak2530/ac_solver_paper_t200_%j.out
#SBATCH --error=/home/ak2530/ac_solver_paper_t200_%j.err

set -euo pipefail

cd /scratch/ak2530/ac-solver

export WANDB_MODE=offline
export WANDB_SILENT=true
export AC_SOLVER_CSV=/scratch/ak2530/ac-solver/outputs/ppo_metrics_paper_t200_${SLURM_JOB_ID}.csv

/home/ak2530/miniconda3_new/bin/conda run --no-capture-output -p /scratch/ak2530/conda/envs/ac-solver   python scripts/ppo_with_csv.py     --exp-name ac_solver_paper_t200     --seed 1     --horizon-length 200     --num-steps 200     --num-envs 28     --total-timesteps 40000000     --nodes-counts 512 512     --learning-rate 1e-4     --gamma 0.999     --num-minibatches 4     --update-epochs 1     --clip-coef 0.2     --ent-coef 0.01     --vf-coef 0.5     --epsilon 1e-5     --target-kl 0.01     --gae-lambda 0.95     --lr-decay linear     --min-lr-frac 0     --anneal-lr True     --norm-adv True     --clip-vloss True
