#!/bin/bash
# =============================================================================
# GPU Environment Setup for HYBRID-CTRL
# Creates .venv in the repository (with --system-site-packages so a cluster's
# preinstalled CUDA PyTorch is reused) and installs the package plus the
# HuggingFace dependencies used by scripts/run_gpu_pipeline.py.
#
# Usage: bash hpc/setup_env.sh [REPO_DIR]
# =============================================================================
set -euo pipefail

REPO_DIR="${1:-${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}}"
VENV_DIR="${VENV_DIR:-${REPO_DIR}/.venv}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "[setup_env] REPO_DIR=${REPO_DIR}"
echo "[setup_env] python=$(which "${PYTHON_BIN}") $(${PYTHON_BIN} --version)"

if [ ! -d "${VENV_DIR}" ]; then
  "${PYTHON_BIN}" -m venv --system-site-packages "${VENV_DIR}"
fi

"${VENV_DIR}/bin/pip" install --upgrade pip --quiet
"${VENV_DIR}/bin/pip" install --quiet "torch>=2.3" transformers datasets accelerate peft tqdm pyyaml matplotlib numpy
"${VENV_DIR}/bin/pip" install --no-deps --no-build-isolation -e "${REPO_DIR}"

"${VENV_DIR}/bin/python" -c "
import torch, transformers, peft, accelerate, matplotlib, yaml, numpy
import hybrid_ctrl
print('[setup_env] OK | torch:', torch.__version__, '| cuda:', torch.cuda.is_available(), '| transformers:', transformers.__version__, '| peft:', peft.__version__)
"
