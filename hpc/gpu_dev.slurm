#!/bin/bash
#SBATCH -J hc-ghdev
#SBATCH -o logs/gpu_dev_%j.out
#SBATCH -e logs/gpu_dev_%j.err
#SBATCH -p gh-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 02:00:00
# Account: pass at submit time ->  sbatch --account="${SLURM_ACCOUNT:-YOUR_ALLOCATION}" hpc/gpu_dev.slurm

# =============================================================================
# HYBRID-CTRL Fast Real-GPU Validation Run on a dev GPU partition (1x GPU, e.g. GH200 96GB)
# Uses pre-cached Llama-3.1-8B-Instruct + Qwen2.5-7B-Instruct (ZERO download wait)
# =============================================================================
set -euo pipefail

export REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
export OUT_DIR="${OUT_DIR:-${REPO_DIR}/runs}"
export HF_HOME="${HF_HOME:-${REPO_DIR}/hf_cache}"
export TRANSFORMERS_CACHE="${HF_HOME}/hub"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

cd "${REPO_DIR}"
mkdir -p logs "${HF_HOME}" "${OUT_DIR}/ghdev_${SLURM_JOB_ID:-local}"

if [ ! -x "${REPO_DIR}/.venv/bin/python" ]; then
  bash "${REPO_DIR}/hpc/setup_env.sh" "${REPO_DIR}"
fi

RUN_DIR="${OUT_DIR}/ghdev_${SLURM_JOB_ID:-local}"
echo "[gpu_dev] Job=${SLURM_JOB_ID} Host=$(hostname) GPU=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
echo "[gpu_dev] Output -> ${RUN_DIR}"

"${REPO_DIR}/.venv/bin/python" "${REPO_DIR}/scripts/run_gpu_pipeline.py" \
  --stage all \
  --target-model meta-llama/Llama-3.1-8B-Instruct \
  --monitor-model Qwen/Qwen2.5-7B-Instruct \
  --n-per-condition 24 \
  --seeds 3 \
  --out-dir "${RUN_DIR}"

echo "[gpu_dev] DONE -> ${RUN_DIR}"
