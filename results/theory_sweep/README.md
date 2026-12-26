# MASP hyperparameter sensitivity sweep

This folder contains the aggregated results of a sensitivity sweep of the Tier 1 Multi-View Max-Attention Sparse Probe (MASP) on the saved pilot activations of `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` (144 trajectories). The sweep retrains the probe on those saved activations; it is not a new activation-extraction run, and it uses no synthetic data.

## Sweep design

| Item | Value |
|---|---|
| Target model | `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` |
| Trajectories | 144 (saved pilot activations) |
| Seeds | 3 (42, 59, 76) |
| Configurations | 18 (17 MASP settings + the MeanPoolLinearProbe baseline) |
| Epochs | 45 |
| Default setting | `lambda_orth = 0.5`, `num_subspaces = 8`, `window_size = 32`, `pgd_steps = 2` |

One hyperparameter is varied at a time:

| Family | Values |
|---|---|
| `lambda_orth` | 0.0, 0.1, 0.25, 0.5, 1.0, 2.0 |
| `num_subspaces` | 2, 4, 8, 16 |
| `window_size` | 8, 16, 32, 64, 128 |
| `pgd_steps` | 0, 1, 2, 4, 8 |

## Files

| File | Contents |
|---|---|
| `sweep_results.csv` | One row per configuration: AUROC and recall at 1% and 5% FPR (mean and standard deviation over seeds), Stackelberg-gate and fixed-threshold safety and usefulness at audit budgets 0.01, 0.02, 0.05, 0.10 and 0.20, per-attack AUROC and recall, the swept hyperparameters, white-box-only AUROC, and subspace mutual coherence |
| `sensitivity_sweep.png` | 2x2 figure of AUROC and Recall@5%FPR for the four sweeps, with the mean-pool linear probe as a reference |
| `../../scripts/plot_theory_sensitivity.py` | Script that regenerates the figure from the CSV |

`config_id` encodes the setting as `lo<lambda_orth>_M<num_subspaces>_W<window_size>_pgd<pgd_steps>`. The `family` column names the hyperparameter varied in that row; the default configuration is listed under `lambda_orth`.

## Summary (mean over 3 seeds)

| Configuration | AUROC | Recall@5%FPR |
|---|---|---|
| MeanPoolLinearProbe | 0.8966 +/- 0.0837 | 0.7524 |
| Default MASP (`lo0.5_M8_W32_pgd2`) | 0.9728 +/- 0.0102 | 0.9048 |
| Window 16 (`lo0.5_M8_W16_pgd2`) | 0.9755 +/- 0.0000 | 0.9238 |
| Window 8 (`lo0.5_M8_W8_pgd2`) | 0.9755 +/- 0.0067 | 0.9143 |
| PGD 4 (`lo0.5_M8_W32_pgd4`) | 0.9755 +/- 0.0088 | 0.8952 |

AUROC by swept value (other hyperparameters at the default):

- `lambda_orth`: 0.0 -> 0.9184, 0.1 -> 0.8830, 0.25 -> 0.9510, 0.5 -> 0.9728, 1.0 -> 0.9728, 2.0 -> 0.8694
- `num_subspaces`: 2 -> 0.9442, 4 -> 0.9184, 8 -> 0.9728, 16 -> 0.9497
- `window_size`: 8 -> 0.9755, 16 -> 0.9755, 32 -> 0.9728, 64 -> 0.9293, 128 -> 0.7796
- `pgd_steps`: 0 -> 0.9333, 1 -> 0.9156, 2 -> 0.9728, 4 -> 0.9755, 8 -> 0.9741

At audit budget 0.05, the default setting gives Stackelberg-gate safety 0.9150 and usefulness 0.9302, versus 0.9143 and 0.8095 for a fixed threshold.

## Regenerate the figure

```bash
pip install matplotlib
python scripts/plot_theory_sensitivity.py \
    --csv results/theory_sweep/sweep_results.csv \
    --out results/theory_sweep/sensitivity_sweep.png
```
