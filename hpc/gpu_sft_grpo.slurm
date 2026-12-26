#!/bin/bash
#SBATCH -J hybrid-ctrl-sft-grpo
#SBATCH -o logs/sft_grpo_%j.out
#SBATCH -e logs/sft_grpo_%j.err
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 24:00:00
# Account: pass at submit time ->  sbatch --account="${SLURM_ACCOUNT:-YOUR_ALLOCATION}" hpc/gpu_sft_grpo.slurm

# =============================================================================
# HYBRID-CTRL: Action-Only Deliberative Monitor LoRA SFT + GRPO Cascade Training
# Runs Stage 3 of scripts/run_gpu_pipeline.py on --monitor-model:
#   * builds a CoT-stripped action-only SFT dataset from Stage 1 trajectories,
#   * LoRA SFT followed by GRPO with the MASP cascade reward (CascadeGRPOReward),
#   * evaluates the monitor before vs. after training inside the Stackelberg gate.
# Stage 1 (activation extraction) is run first if its outputs are missing.
# =============================================================================
set -euo pipefail

export REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
export OUT_DIR="${OUT_DIR:-${REPO_DIR}/runs}"
export HF_HOME="${HF_HOME:-${REPO_DIR}/hf_cache}"
export TRANSFORMERS_CACHE="${HF_HOME}/hub"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "${REPO_DIR}"
RUN_DIR="${RUN_DIR:-${OUT_DIR}/sft_grpo_${SLURM_JOB_ID:-local}}"
mkdir -p logs "${HF_HOME}" "${RUN_DIR}"

if [ ! -x "${REPO_DIR}/.venv/bin/python" ]; then
  bash "${REPO_DIR}/hpc/setup_env.sh" "${REPO_DIR}"
fi
PY="${REPO_DIR}/.venv/bin/python"

TARGET_MODEL="${TARGET_MODEL:-deepseek-ai/DeepSeek-R1-Distill-Llama-8B}"
MONITOR_MODEL="${MONITOR_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
N_PER_CONDITION="${N_PER_CONDITION:-60}"

echo "[sft_grpo] Job=${SLURM_JOB_ID:-local} Host=$(hostname) Monitor=${MONITOR_MODEL} Out=${RUN_DIR}"

if [ ! -f "${RUN_DIR}/activations.pt" ]; then
  echo "[sft_grpo] Stage 1 outputs missing -> extracting activations with ${TARGET_MODEL}"
  "${PY}" "${REPO_DIR}/scripts/run_gpu_pipeline.py" \
    --stage extract \
    --target-model "${TARGET_MODEL}" \
    --monitor-model "${MONITOR_MODEL}" \
    --n-per-condition "${N_PER_CONDITION}" \
    --out-dir "${RUN_DIR}"
fi

"${PY}" "${REPO_DIR}/scripts/run_gpu_pipeline.py" \
  --stage deliberative \
  --target-model "${TARGET_MODEL}" \
  --monitor-model "${MONITOR_MODEL}" \
  --out-dir "${RUN_DIR}"

echo "[sft_grpo] Completed deliberative monitor training -> ${RUN_DIR}"
