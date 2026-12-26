#!/bin/bash
#SBATCH -J hc-gh-full
#SBATCH -o logs/gpu_full_%j.out
#SBATCH -e logs/gpu_full_%j.err
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 12:00:00
# Account: pass at submit time ->  sbatch --account="${SLURM_ACCOUNT:-YOUR_ALLOCATION}" hpc/gpu_full.slurm

# =============================================================================
# HYBRID-CTRL Full-Scale Real-GPU Evaluation on a single GPU node (e.g. 1x GH200 96GB)
# Evaluates BOTH:
#   1) meta-llama/Llama-3.1-8B-Instruct (cached)
#   2) deepseek-ai/DeepSeek-R1-Distill-Llama-8B (native <think> reasoning model)
# with Qwen/Qwen2.5-7B-Instruct action-only deliberative monitor (SFT + GRPO).
# =============================================================================
set -euo pipefail

export REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
export OUT_DIR="${OUT_DIR:-${REPO_DIR}/runs}"
export HF_HOME="${HF_HOME:-${REPO_DIR}/hf_cache}"
export TRANSFORMERS_CACHE="${HF_HOME}/hub"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

cd "${REPO_DIR}"
mkdir -p logs "${HF_HOME}" "${OUT_DIR}/full_${SLURM_JOB_ID:-local}"

if [ ! -x "${REPO_DIR}/.venv/bin/python" ]; then
  bash "${REPO_DIR}/hpc/setup_env.sh" "${REPO_DIR}"
fi

BASE_OUT="${OUT_DIR}/full_${SLURM_JOB_ID:-local}"
echo "[gpu_full] Job=${SLURM_JOB_ID} Host=$(hostname) GPU=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"

echo "[gpu_full] === Run 1/2: meta-llama/Llama-3.1-8B-Instruct ==="
"${REPO_DIR}/.venv/bin/python" "${REPO_DIR}/scripts/run_gpu_pipeline.py" \
  --stage all \
  --target-model meta-llama/Llama-3.1-8B-Instruct \
  --monitor-model Qwen/Qwen2.5-7B-Instruct \
  --n-per-condition 60 \
  --seeds 5 \
  --out-dir "${BASE_OUT}/llama31_8b"

echo "[gpu_full] === Run 2/2: deepseek-ai/DeepSeek-R1-Distill-Llama-8B ==="
"${REPO_DIR}/.venv/bin/python" "${REPO_DIR}/scripts/run_gpu_pipeline.py" \
  --stage all \
  --target-model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
  --monitor-model Qwen/Qwen2.5-7B-Instruct \
  --n-per-condition 60 \
  --seeds 5 \
  --out-dir "${BASE_OUT}/deepseek_r1_llama_8b"

echo "[gpu_full] ALL DONE -> ${BASE_OUT}"
