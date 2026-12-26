#!/bin/bash
#SBATCH -J hybrid-ctrl-probe-sweep
#SBATCH -o logs/probe_sweep_%j.out
#SBATCH -e logs/probe_sweep_%j.err
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH -t 12:00:00
# Account: pass at submit time ->  sbatch --account="${SLURM_ACCOUNT:-YOUR_ALLOCATION}" hpc/gpu_probe_sweep.slurm

# =============================================================================
# HYBRID-CTRL: Multi-GPU-cluster probe sweep template
# Extracts residual-stream activations for one target model and trains/evaluates
# Multi-View MASP (orthogonal + adversarial regularisation) against baselines.
# Override the target model per job, e.g.:
#   TARGET_MODEL=Qwen/Qwen2.5-14B-Instruct sbatch --account=YOUR_ALLOCATION hpc/gpu_probe_sweep.slurm
# Adjust -p/--gpus-per-node to your cluster's GPU partition.
# =============================================================================
set -euo pipefail

export REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
export OUT_DIR="${OUT_DIR:-${REPO_DIR}/runs}"
export HF_HOME="${HF_HOME:-${REPO_DIR}/hf_cache}"
export TRANSFORMERS_CACHE="${HF_HOME}/hub"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

cd "${REPO_DIR}"
mkdir -p logs "${HF_HOME}"

if [ ! -x "${REPO_DIR}/.venv/bin/python" ]; then
  bash "${REPO_DIR}/hpc/setup_env.sh" "${REPO_DIR}"
fi
PY="${REPO_DIR}/.venv/bin/python"

TARGET_MODEL="${TARGET_MODEL:-Qwen/Qwen2.5-14B-Instruct}"
MONITOR_MODEL="${MONITOR_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
N_PER_CONDITION="${N_PER_CONDITION:-60}"
SEEDS="${SEEDS:-5}"
TAG="$(basename "${TARGET_MODEL}")"
RUN_DIR="${OUT_DIR}/probe_sweep_${TAG}_${SLURM_JOB_ID:-local}"
mkdir -p "${RUN_DIR}"

echo "[probe_sweep] Job=${SLURM_JOB_ID:-local} Target=${TARGET_MODEL} Monitor=${MONITOR_MODEL} Out=${RUN_DIR}"

"${PY}" "${REPO_DIR}/scripts/run_gpu_pipeline.py" \
  --stage all \
  --target-model "${TARGET_MODEL}" \
  --monitor-model "${MONITOR_MODEL}" \
  --n-per-condition "${N_PER_CONDITION}" \
  --seeds "${SEEDS}" \
  --out-dir "${RUN_DIR}"

echo "[probe_sweep] Completed -> ${RUN_DIR}"
