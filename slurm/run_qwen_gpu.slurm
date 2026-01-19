#!/bin/bash
#SBATCH --job-name=qwen-query
#SBATCH --output=qwen-query-%j.out
#SBATCH --time=3:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G

set -euo pipefail

echo "=== Qwen GPU Query ==="
echo "Host: $(hostname)"
echo "Job ID: $SLURM_JOB_ID"
echo "Start: $(date)"

source /home/ak2530/miniconda3_new/etc/profile.d/conda.sh
conda activate /scratch/ak2530/conda/envs/llm-qwen

export TRANSFORMERS_OFFLINE=1
export MODEL_DIR="$HOME/models/qwen2.5-1.5b"
export PROMPT="Write a short essay on good manners."

python - <<'PY'
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_dir = os.environ["MODEL_DIR"]
prompt = os.environ["PROMPT"]

tokenizer = AutoTokenizer.from_pretrained(model_dir)
dtype = torch.float16 if torch.cuda.is_available() else torch.float32
model = AutoModelForCausalLM.from_pretrained(
    model_dir,
    torch_dtype=dtype,
    low_cpu_mem_usage=True,
)
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
model.eval()

inputs = tokenizer(prompt, return_tensors="pt").to(device)
with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=200,
        do_sample=False,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id,
    )

completion_ids = outputs[0][inputs["input_ids"].shape[1]:]
text = tokenizer.decode(completion_ids, skip_special_tokens=True).strip()
print(text)
PY

echo "End: $(date)"
