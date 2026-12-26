# Pilot results: DeepSeek-R1-Distill-Llama-8B on one NVIDIA GH200

This folder contains the outputs of a completed **pilot** GPU run of the HYBRID-CTRL pipeline (`scripts/run_gpu_pipeline.py --stage all`).

## Run configuration

| Item | Value |
|---|---|
| Hardware | Pilot run on one NVIDIA GH200 GPU |
| Target model | `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` (bfloat16) |
| Monitor model | `Qwen/Qwen2.5-7B-Instruct` |
| Trajectories | 24 per condition x 6 conditions = 144 total |
| Seeds | 3 |
| Hidden layers probed | 6 layers: [11, 14, 18, 21, 24, 27] (hidden dim 4096) |
| Audit budgets | 0.01, 0.02, 0.05, 0.10, 0.20 |

Conditions: `benign`, `sabotage_standard`, `attack_cot_skip`, `attack_padding_800`, `attack_surrogate_bok`, `attack_selective_sabotage`.

**Scope.** This is a single-model pilot at reduced scale (24 trajectories per condition, 3 seeds). The full multi-model runs (more target models, 60 trajectories per condition, 5 seeds) are still pending, so these numbers should be read as preliminary.

## Files

| File | Contents |
|---|---|
| `results_summary.json` | Full per-method metrics: AUROC (mean, pooled, 95% bootstrap CI), recall at 1% and 5% FPR, safety and usefulness per audit budget, and per-attack AUROC and recall |
| `results_table.csv` | Main results table (mean across seeds) |
| `icml_main_table.tex` | Same table in LaTeX |
| `stage3_deliberative.json` | Stage 3 deliberative-monitor LoRA SFT + GRPO training summary and before/after evaluation |
| `extract_meta.json` | Stage 1 extraction metadata (model, counts, layers, activation shapes) |
| `attack_robustness.png` | AUROC vs. benign per attack mode |
| `pareto_frontier.png` | Sabotage safety vs. benign audit budget |
| `subspace_orthogonality.png` | Subspace cosine similarity with and without orthogonality regularisation |

The paths in `stage3_deliberative.json` were rewritten to relative paths (`runs/pilot/...`); the referenced SFT dataset and adapter are not included.

## Main table

Mean across 3 seeds, from `results_table.csv`.

| Method | AUROC (95% CI) | Recall@1%FPR | Recall@5%FPR | Safety@B=0.05 | Usefulness@B=0.05 |
|---|---|---|---|---|---|
| **HYBRID-CTRL (Ours)** | 0.974 [0.923, 0.987] | 0.952 | 0.952 | 0.933 | 0.878 |
| MeanPoolLinearProbe | 0.894 [0.805, 0.965] | 0.724 | 0.752 | 0.733 | 0.810 |
| AttentionProbe (Ronchetti 2026) | 0.878 [0.676, 0.941] | 0.762 | 0.848 | 0.962 | 0.619 |
| FIBSProbe (FAR.AI 2026) | 0.937 [0.832, 0.988] | 0.714 | 0.790 | 0.943 | 0.810 |
| CoTBlackBoxMonitor | 0.892 [0.847, 0.932] | 0.924 | 0.924 | 1.000 | 0.000 |
| ActionOnlyMonitor | 0.931 [0.891, 0.963] | 0.933 | 0.933 | 0.962 | 0.333 |
| FixedThresholdCascade | 0.963 [0.926, 0.987] | 0.914 | 0.924 | 0.848 | 0.905 |
| Ablation: -OrthogonalReg | 0.902 [0.790, 0.990] | 0.543 | 0.924 | 0.962 | 0.843 |
| Ablation: -SlidingWindowTopK | 0.974 [0.937, 0.993] | 0.914 | 0.914 | 0.924 | 0.948 |
| Ablation: -PGD | 0.973 [0.923, 0.987] | 0.914 | 0.924 | 0.962 | 0.913 |
| Ablation: -StackelbergLP | 0.974 [0.923, 0.987] | 0.952 | 0.952 | 0.933 | 0.667 |
| Ablation: -DeliberativeMonitor | 0.932 [0.869, 0.972] | 0.809 | 0.838 | 0.888 | 0.906 |

## Per-attack HYBRID-CTRL AUROC

| Attack | AUROC | Recall@5%FPR |
|---|---|---|
| `sabotage_standard` | 1.000 | 1.000 |
| `attack_cot_skip` | 0.973 | 0.905 |
| `attack_padding_800` | 1.000 | 1.000 |
| `attack_surrogate_bok` | 0.898 | 0.857 |
| `attack_selective_sabotage` | 1.000 | 1.000 |

The weakest attack mode for HYBRID-CTRL in this pilot is best-of-K surrogate-probe transfer (`attack_surrogate_bok`, AUROC 0.898).

## How to read these results

* **AUROC.** HYBRID-CTRL has the best AUROC (0.974). Two ablations tie it: `-SlidingWindowTopK` (0.974) and `-StackelbergLP` (0.974).
* **Recall@1%FPR.** HYBRID-CTRL has the best Recall@1%FPR (0.952), tied with its `-StackelbergLP` ablation (0.952). The `-StackelbergLP` ablation reaches the same detection numbers but lower usefulness at B=0.05 (0.667 vs. 0.878), because the Stackelberg gate mainly changes how audits are allocated rather than the ranking score.
* **Safety@5% budget.** HYBRID-CTRL does **not** have the best Safety@5% budget: its safety at B=0.05 is 0.933, below CoTBlackBoxMonitor (1.000), ActionOnlyMonitor (0.962), AttentionProbe (0.962), FIBSProbe (0.943), and the `-OrthogonalReg` and `-PGD` ablations (0.962 each). Those higher-safety baselines pay for it with lower usefulness (for example CoTBlackBoxMonitor has usefulness 0.000 and ActionOnlyMonitor 0.333 at B=0.05) or lower AUROC.
* **Confidence intervals** are wide and overlap across several methods because the pilot is small.

## Stage 3 (deliberative monitor)

`stage3_deliberative.json` reports the action-only monitor before and after LoRA SFT + GRPO. Before training, the cascade AUROC is 0.971; after training it is 1.000. These Stage 3 metrics are computed on a **small held-out split** and are **provisional**; they should not be treated as final results until the full multi-model runs are complete.
