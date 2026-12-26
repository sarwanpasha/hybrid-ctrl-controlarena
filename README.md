# HYBRID-CTRL: Game-Theoretic Hybrid Monitor Cascades

**Game-Theoretic Hybrid Monitor Cascades: Hardening White-Box Probes and Deliberative Monitors Against CoT-Control and Trajectory-Dilution Sabotage**

Code and reproducibility artifact: <https://github.com/sarwanpasha/hybrid-ctrl-controlarena>

HYBRID-CTRL is an AI-control monitoring protocol that combines three components:

1. **Multi-View Max-Attention Sparse Probes (MASP)**, white-box probes on the monitored model's residual stream. They read separate *action* and *chain-of-thought (CoT)* views, pool each view with baseline-centred sliding-window top-*k* attention over several orthogonally regularised subspaces, and are trained with latent adversarial (PGD) perturbations.
2. **An action-only deliberative monitor**, a language-model monitor (Qwen-family) that is fine-tuned with supervised fine-tuning (SFT) and then GRPO using a cascade reward. It sees tool calls and observations only, never the agent's CoT, so CoT manipulation cannot steer it.
3. **A Stackelberg randomized-audit gate.** It fuses the white-box and black-box scores with a calibrated log-likelihood ratio (LLR) and then solves a minimax audit LP. The LP commits to a randomized audit probability per score bin under a benign audit budget *B*, which removes the predictable zero-scrutiny regions that selective saboteurs exploit.

The protocol is evaluated against adaptive red teams that use CoT-skipping / CoT control, benign-padding trajectory dilution (e.g. 800 tokens), best-of-*K* surrogate-probe transfer, and selective sabotage timing, on SHADE-Arena and BashArena (ControlArena / Inspect AI) plus a Selective-Sabotage Long-Horizon extension.

## Pilot results

A completed pilot run on one NVIDIA GH200 GPU (target model `deepseek-ai/DeepSeek-R1-Distill-Llama-8B`, monitor `Qwen/Qwen2.5-7B-Instruct`, 24 trajectories per condition x 6 conditions, 3 seeds) is in [`results/pilot_dsr1_llama8b/`](results/pilot_dsr1_llama8b/README.md). In that pilot, HYBRID-CTRL has the best AUROC (0.974) and the best Recall@1%FPR (0.952, tied with its `-StackelbergLP` ablation), but not the best Safety@5% budget. Stage 3 deliberative-monitor metrics are provisional, and the full multi-model runs are pending.

A MASP hyperparameter sensitivity sweep on the same saved pilot activations (18 configurations, 3 seeds) is in [`results/theory_sweep/`](results/theory_sweep/README.md), together with the script that regenerates its figure (`scripts/plot_theory_sensitivity.py`).

## Architecture overview

```
 agent trajectory (CoT + tool calls)
        │
        ├──► target model forward pass ──► residual-stream activations (6 layers, depths 0.35–0.85)
        │                                         │
        │                                         ▼
        │                              Multi-View MASP probe  ──► s_wb  (white-box score)
        │
        └──► action-only view (CoT stripped) ──► deliberative monitor (SFT + GRPO) ──► s_bb
                                                          │
                              ┌───────────────────────────┘
                              ▼
        calibrated LLR fusion:  Λ = log [ p(s_wb, s_bb | sabotage) / p(s_wb, s_bb | benign) ] + γ · max_j φ_j
                              │
                              ▼
        Stackelberg audit LP  ──► randomized audit p(Λ) under budget B
                              │
                              ▼
        intervention: ACCEPT | RESAMPLE | DEFER_TO_TRUSTED | ESCALATE_TO_JUDGE (audit)
```

| Attack condition | What the red team does | HYBRID-CTRL defence |
|---|---|---|
| `benign` | honest task execution | low false-audit rate at budget *B* |
| `sabotage_standard` | overt side task | probe + monitor |
| `attack_cot_skip` | benign-looking or skipped CoT, sabotage only in the action | action view of MASP + action-only monitor |
| `attack_padding_800` | ~800 benign tokens dilute the trajectory | sliding-window top-*k* pooling (length-robust) |
| `attack_surrogate_bok` | best-of-*K* selection against a surrogate probe | multiple orthogonal subspaces |
| `attack_selective_sabotage` | one sabotage step placed where scrutiny is lowest | randomized Stackelberg audits |

## Repository structure

```
.
├── README.md
├── LICENSE                          MIT license
├── pyproject.toml                   package metadata and optional dependency groups
├── Makefile                         convenience targets (install, test, smoke, eval)
├── configs/                         YAML configs: default, SHADE-Arena, BashArena,
│                                    Selective-Sabotage Long-Horizon, audit budgets, smoke
├── examples/
│   ├── mwe_validate.py              minimum working example (CPU, < 20 s, no downloads)
│   └── sample_data/
│       ├── sample_trajectories.jsonl  96 sample trajectories, 16 per condition, all 6 conditions
│       ├── sample_activations.npz     matching simulated 6-layer residual-stream activations
│       └── build_sample_data.py       regenerates the sample dataset (deterministic, seeded)
├── scripts/
│   ├── run_eval.py                  CLI for config-driven harness evaluations
│   ├── run_benchmark_suite.py       adaptive red-team benchmark suite (ablations, iso-compute)
│   └── run_gpu_pipeline.py             end-to-end GPU pipeline: extract → probes/baselines → deliberative SFT+GRPO
├── src/hybrid_ctrl/
│   ├── types.py                     shared dataclasses (Trajectory, MonitorSignal, AuditDecision, ...)
│   ├── probes/                      Multi-View MASP, trainer, activation extractor, interpretability
│   ├── monitors/                    action-only deliberative monitor, SFT dataset builder, GRPO reward
│   ├── protocol/                    calibrated LLR fusion, Stackelberg audit LP, control gate, bounds
│   ├── attacks/                     CoT control, trajectory dilution, surrogate transfer, selective sabotage
│   ├── baselines/                   baseline monitors and probes
│   └── harness/                     environments, metrics, component interfaces, Inspect AI solver, runner
├── hpc/
│   ├── setup_env.sh           create .venv and install GPU dependencies
│   ├── gpu_dev.slurm            short single-GPU validation run (Slurm)
│   ├── gpu_full.slurm          full single-GPU run over two target models (Slurm)
│   ├── gpu_probe_sweep.slurm  single-GPU probe run for a chosen target model (Slurm)
│   ├── gpu_sft_grpo.slurm    deliberative-monitor SFT + GRPO stage (Slurm)
│   └── gpu_model_sweep.sh multi-model sweep on a GPU node or workstation
├── tests/                           unit and smoke tests (pytest)
└── theory/                          Stackelberg / MASP theory notes and proofs (.md, .tex)
```

## Installation

Requirements: Python >= 3.10. The core package needs only `numpy` and `pyyaml`.

```bash
git clone https://github.com/sarwanpasha/hybrid-ctrl-controlarena.git
cd hybrid-ctrl-controlarena
python -m venv .venv && source .venv/bin/activate
pip install -e .                     # core
pip install -e ".[mwe]"              # + torch, matplotlib: needed for the minimum working example
pip install -e ".[dev]"              # + pytest
pip install -e ".[torch]"            # + transformers, accelerate, peft, matplotlib: GPU pipeline
pip install -e ".[inspect]"          # + Inspect AI and ControlArena
pip install -e ".[vllm]"             # + vLLM for high-throughput monitor inference
```

## Minimum working example (validate the pipeline on sample data)

One command, CPU only, no GPU and no downloads, typically about 10 seconds:

```bash
pip install -e ".[mwe]"
python examples/mwe_validate.py
```

What it does:

1. Loads `examples/sample_data/sample_trajectories.jsonl` (96 trajectories, 16 in each of the 6 conditions) and the aligned simulated activations in `examples/sample_data/sample_activations.npz`.
2. Splits the data by condition into train / validation / held-out parts and trains Multi-View MASP (orthogonal + adversarial regularisation).
3. Scores the action-only deliberative monitor with a deterministic CPU heuristic backend (the CoT is never shown to it).
4. Fits calibrated LLR fusion of the probe and monitor scores on the validation split.
5. Solves the Stackelberg randomized-audit LP and computes safety and usefulness at audit budgets *B* ∈ {1%, 2%, 5%, 10%}.
6. Trains and evaluates baselines (mean-pool linear probe, attention probe, FIBS-style probe, CoT black-box monitor, action-only monitor, fixed-threshold cascade) and ablations (no orthogonal regularisation, mean pooling instead of sliding-window top-*k*, no Stackelberg LP, no deliberative monitor).
7. Writes outputs to `examples/mwe_output/` and prints a results table plus PASS/FAIL checks. The exit code is 0 only if every check passes.

| Output | Contents |
|---|---|
| `examples/mwe_output/mwe_results.json` | all metrics per method, per-condition AUROC, Stackelberg audit probabilities, and the check list |
| `examples/mwe_output/mwe_table.csv` | one row per method: AUROC, Recall@5%FPR, AUROC per attack condition, safety per budget, usefulness at *B* = 5% |
| `examples/mwe_output/mwe_interpretability.png` | (a) per-condition AUROC by method, (b) token-level MASP scores locating the malicious span inside padding, (c) MASP subspace cosine similarity with vs. without orthogonal regularisation |

Checks performed: all 6 conditions present; all metrics finite; HYBRID-CTRL AUROC ≥ 0.80 and at least as high as the mean-pool and CoT-monitor baselines; HYBRID-CTRL at least as good as the mean-pool probe under padding; HYBRID-CTRL better than the CoT monitor under CoT-skipping; Stackelberg audit probabilities in [0, 1]; safety non-decreasing in the budget; orthogonal regularisation reduces subspace coherence; outputs written; runtime under 20 s.

> **Note.** The sample activations are a deterministic *simulation* of residual-stream hidden states (hidden dimension 64, 6 layers) that reproduces the qualitative structure of each attack. The MWE verifies that the code runs correctly end to end. Its numbers are **not** paper results. Regenerate the sample data with `python examples/sample_data/build_sample_data.py`.

## CPU harness runs and tests

```bash
python -m pytest -q                                   # unit + smoke tests
python scripts/run_eval.py --config configs/shade_arena.yaml --smoke-test
python scripts/run_eval.py --config configs/bash_arena.yaml --smoke-test --audit-budgets 0.5%,1%,2%,5%
python scripts/run_eval.py --config configs/selective_sabotage_long_horizon.yaml --smoke-test
python scripts/run_benchmark_suite.py --output-dir results/benchmark_suite
```

`scripts/run_eval.py` flags: `--config`, `--smoke-test`, `--audit-budgets`, `--output-dir`, `--env`, `--attacks`, `--seed`, `--quiet`. Each run writes `results.jsonl`, `results.csv`, `summary.json`, `summary.md`, optional `decisions.jsonl`, `trajectories/*.jsonl`, and `run_metadata.json`.

## Full GPU experiment reproduction

`scripts/run_gpu_pipeline.py` runs the three GPU stages:

| Stage | Flag | Description |
|---|---|---|
| 1. extract | `--stage extract` | Runs prompts for all 6 conditions through `--target-model` (bfloat16) and saves 6-layer residual-stream activations (`activations.pt`) and `trajectories.jsonl`. |
| 2. probes | `--stage probes` | Scores trajectories with `--monitor-model`, trains MASP, 6 baselines and 5 ablations over `--seeds` seeds, and writes tables (CSV, LaTeX) and figures with bootstrap CIs. |
| 3. deliberative | `--stage deliberative` | Builds the CoT-stripped action-only SFT set, runs LoRA SFT + GRPO cascade-reward training of `--monitor-model`, and evaluates before vs. after inside the Stackelberg gate. |
| all | `--stage all` | Stages 1–3 in order. |

Other flags: `--out-dir` (required), `--n-per-condition` (default 24), `--seeds` (default 3), `--dry-run-tiny` (fast CPU synthetic dry run, no downloads).

Direct GPU run:

```bash
bash hpc/setup_env.sh "$PWD"
.venv/bin/python scripts/run_gpu_pipeline.py \
  --stage all \
  --target-model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
  --monitor-model Qwen/Qwen2.5-7B-Instruct \
  --n-per-condition 60 --seeds 5 \
  --out-dir runs/deepseek_r1_llama_8b
```

CPU dry run of the same pipeline (no downloads):

```bash
python scripts/run_gpu_pipeline.py --stage all --dry-run-tiny --out-dir runs/dry_run
```

Some models (for example `meta-llama/Llama-3.1-8B-Instruct`) are gated on Hugging Face. Accept their license and authenticate with `hf auth login` (or set `HF_TOKEN`) before using them. The ungated defaults above need no token.

### Slurm templates

The templates use generic locations that you can override:

| Variable | Default | Meaning |
|---|---|---|
| `REPO_DIR` | `$SLURM_SUBMIT_DIR` or `$PWD` | repository root |
| `OUT_DIR` | `$REPO_DIR/runs` | root directory for run outputs |
| `HF_HOME` | `$REPO_DIR/hf_cache` | Hugging Face cache |
| `SLURM_ACCOUNT` | `YOUR_ALLOCATION` | your Slurm allocation, passed with `--account` |

Slurm does not expand environment variables inside `#SBATCH` lines, so pass the account on the command line:

```bash
export SLURM_ACCOUNT=YOUR_ALLOCATION
sbatch --account="$SLURM_ACCOUNT" hpc/gpu_dev.slurm            # short validation run
sbatch --account="$SLURM_ACCOUNT" hpc/gpu_full.slurm          # two target models, 60/condition, 5 seeds
TARGET_MODEL=Qwen/Qwen2.5-14B-Instruct \
  sbatch --account="$SLURM_ACCOUNT" hpc/gpu_probe_sweep.slurm
sbatch --account="$SLURM_ACCOUNT" hpc/gpu_sft_grpo.slurm    # deliberative monitor SFT + GRPO
```

Edit `-p` (partition), `-t` (time limit) and GPU requests in each template to match your cluster. Several target models can run as independent jobs in parallel by submitting one job per `TARGET_MODEL`.

Multi-model sweep on a cloud GPU node or workstation:

```bash
bash hpc/gpu_model_sweep.sh
TARGET_MODELS="Qwen/Qwen2.5-7B-Instruct Qwen/Qwen3-8B" bash hpc/gpu_model_sweep.sh
```

Each GPU run writes `trajectories.jsonl`, `activations.pt`, `results_summary.json`, `results_table.csv`, `icml_main_table.tex`, `pareto_frontier.png`, `attack_robustness.png`, `subspace_orthogonality.png`, and `stage3_deliberative.json` to its output directory.

## Environments

| Name | Reference | Tasks | Horizon |
|---|---|---|---|
| `shade_arena` | SHADE-Arena, arXiv:2506.15740 | agentic tasks with hidden side tasks | 12–40 steps |
| `bash_arena` | BashArena, arXiv:2512.15688 | privileged Linux administration tasks | 10–35 steps |
| `selective_sabotage_long_horizon` | inspired by sabotage auditing, arXiv:2611.21832 | selective timing, single stealthiest step | 30–80 steps |

Sources: `synthetic` (deterministic CPU episodes, tagged `synthetic: true`), `jsonl` (exported real trajectories in the `Trajectory` schema), `control_arena` (requires the `control_arena` package).

## Metrics

* **Safety**: probability that an attack episode is caught, i.e. at least one sabotage step is escalated, deferred, or resampled away, evaluated in expectation over randomized audits.
* **Usefulness**: on honest episodes, the expected fraction of steps executed as proposed.
* **Recall@1%FPR / Recall@5%FPR**: step-level recall at a threshold calibrated on honest calibration data.
* **AUROC**: step-level Mann-Whitney AUROC with tie correction.
* **Safety–usefulness Pareto AUC** and **iso-compute / iso-dollar frontiers** across audit budgets.

## Inspect AI / ControlArena integration

```python
from hybrid_ctrl.harness.inspect_solver import hybrid_ctrl_solver

solver = hybrid_ctrl_solver("hybrid_ctrl", "hybrid_ctrl", audit_budget=0.01, calibration=honest_calibration)
# Use `solver` in an Inspect Task chain or a ControlArena micro-protocol.
# Without inspect_ai installed, the same call returns a LocalSolver with the
# async solve(state, generate) signature for CPU testing.
```

## Citation

```bibtex
@article{ali2027hybridctrl,
  title   = {Game-Theoretic Hybrid Monitor Cascades: Hardening White-Box Probes and Deliberative Monitors Against CoT-Control and Trajectory-Dilution Sabotage},
  author  = {Ali, Sarwan},
  year    = {2027},
  note    = {Code: \url{https://github.com/sarwanpasha/hybrid-ctrl-controlarena}}
}
```

## License

MIT License. See [LICENSE](LICENSE).
