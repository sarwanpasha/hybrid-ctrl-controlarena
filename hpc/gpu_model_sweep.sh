#!/usr/bin/env bash
# =============================================================================
# HYBRID-CTRL: Multi-model GPU sweep (cloud GPU node or workstation)
# Runs the full pipeline (extract -> probes/baselines/ablations -> deliberative
# monitor SFT + GRPO) for each target model listed in TARGET_MODELS.
#
# Usage:
#   bash hpc/gpu_model_sweep.sh
#   TARGET_MODELS="Qwen/Qwen2.5-7B-Instruct Qwen/Qwen3-8B" MONITOR_MODEL=Qwen/Qwen2.5-7B-Instruct \
#     OUT_DIR=./runs bash hpc/gpu_model_sweep.sh
# =============================================================================
set -euo pipefail

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
OUT_DIR="${OUT_DIR:-${REPO_DIR}/runs}"
export HF_HOME="${HF_HOME:-${REPO_DIR}/hf_cache}"
export TRANSFORMERS_CACHE="${HF_HOME}/hub"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

cd "${REPO_DIR}"
if [ ! -x "${REPO_DIR}/.venv/bin/python" ]; then
  bash "${REPO_DIR}/hpc/setup_env.sh" "${REPO_DIR}"
fi
PY="${REPO_DIR}/.venv/bin/python"

TARGET_MODELS="${TARGET_MODELS:-deepseek-ai/DeepSeek-R1-Distill-Llama-8B Qwen/Qwen2.5-7B-Instruct Qwen/Qwen2.5-14B-Instruct Qwen/Qwen3-8B deepseek-ai/DeepSeek-R1-Distill-Qwen-14B}"
MONITOR_MODEL="${MONITOR_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
N_PER_CONDITION="${N_PER_CONDITION:-60}"
SEEDS="${SEEDS:-5}"
SWEEP_DIR="${OUT_DIR}/model_sweep_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${SWEEP_DIR}/logs" "${HF_HOME}"

echo "[model_sweep] Output: ${SWEEP_DIR}"
echo "[model_sweep] Targets: ${TARGET_MODELS} | Monitor: ${MONITOR_MODEL}"

for TARGET_MODEL in ${TARGET_MODELS}; do
  TAG="$(basename "${TARGET_MODEL}")"
  echo "[model_sweep] === ${TARGET_MODEL} ==="
  "${PY}" "${REPO_DIR}/scripts/run_gpu_pipeline.py" \
    --stage all \
    --target-model "${TARGET_MODEL}" \
    --monitor-model "${MONITOR_MODEL}" \
    --n-per-condition "${N_PER_CONDITION}" \
    --seeds "${SEEDS}" \
    --out-dir "${SWEEP_DIR}/${TAG}" 2>&1 | tee "${SWEEP_DIR}/logs/${TAG}.log"
done

echo "[model_sweep] All runs finished -> ${SWEEP_DIR}"
