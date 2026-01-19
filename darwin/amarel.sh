#!/bin/bash
#SBATCH --partition=gpu           # Partition (job queue)
#SBATCH --gres=gpu:3

#SBATCH --requeue                 # Return job to the queue if preempted

#SBATCH --job-name=darwin      # Assign a short name to your job

#SBATCH --nodes=1                 # Number of nodes you require

# #SBATCH --array=1-5               # Run the job 5 times

#SBATCH --ntasks=1

#SBATCH --cpus-per-task=12   # Cores per task (>1 if multithread tasks)

#SBATCH --mem=100G                # Real memory (RAM) required

#SBATCH --time=3:00:00           # Total run time limit (HH:MM:SS)

#SBATCH --output="/scratch/%u/JOB-%j/slurm-out.out"
#SBATCH --error="/scratch/%u/JOB-%j/slurm-error.err"
#SBATCH --mail-user=ayush.khaitan@rutgers.edu
#SBATCH --mail-type=END,FAIL

module purge
module load cuda/12.1.0

cd $HOME/darwin

export BASE_LOG_PATH="/scratch/$USER/JOB-$SLURM_JOB_ID/"

export GPT_SERVER_MODEL_DIR="/scratch/ak2530/models/qwen2.5-3b-instruct"
export GPT_SERVER_FORCE_CPU=0
export CUDA_VISIBLE_DEVICES=0

export DARWIN_TARGET_SCORE=0.1
export DARWIN_MAX_NEW_TOKENS=256
export DARWIN_TEMPERATURE=0.8
export DARWIN_TOP_P=0.95
export DARWIN_MIN_SHARED=4
export DARWIN_MIN_PAIRWISE=1
export DARWIN_NOTIFY_EMAIL="ayush.khaitan@rutgers.edu"
export DARWIN_REQUEST_TIMEOUT=300

# Start local Qwen server
srun --overlap --gres=gpu:1 -n1 gpt-server > "$BASE_LOG_PATH/gpt-server.log" 2>&1 &

# Wait for the server to be ready
for i in $(seq 1 60); do
  if curl -s "http://127.0.0.1:8000/health" >/dev/null 2>&1; then
    break
  fi
  sleep 2
done

# Start Darwin
srun --overlap -n1 /scratch/ak2530/venvs/darwin/bin/python run.py > "$BASE_LOG_PATH/darwin.log" 2>&1 &
wait
