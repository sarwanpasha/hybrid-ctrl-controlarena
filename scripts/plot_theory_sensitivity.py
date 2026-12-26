#!/usr/bin/env python3
"""Plot the HYBRID-CTRL MASP hyperparameter sensitivity sweep.

Reads the aggregated sweep table (one row per configuration, mean and standard
deviation over seeds) and draws a 2x2 panel figure: AUROC and Recall@5%FPR as
functions of the orthogonality weight lambda_orth, the number of probe
subspaces M, the sliding-window size, and the number of PGD steps. The
mean-pool linear probe baseline is drawn as a horizontal reference line and the
default configuration is marked.

Usage:
  python scripts/plot_theory_sensitivity.py \
      --csv results/theory_sweep/sweep_results.csv \
      --out results/theory_sweep/sensitivity_sweep.png
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT = {"lambda_orth": 0.5, "num_subspaces": 8.0, "window_size": 32.0, "pgd_steps": 2.0}

# (column holding the swept value, panel title, x-axis label)
PANELS = [
    ("lambda_orth", "(a) Orthogonality weight $\\lambda_{\\mathrm{orth}}$", "$\\lambda_{\\mathrm{orth}}$"),
    ("num_subspaces", "(b) Probe subspaces $M$", "Number of subspaces $M$"),
    ("window_size", "(c) Sliding-window size", "Window size (tokens)"),
    ("pgd_steps", "(d) PGD adversarial steps", "PGD steps"),
]


def apply_large_font_style() -> None:
    """Large fonts so every label stays readable after LaTeX downscaling."""
    plt.rcParams.update(
        {
            "font.size": 24,
            "axes.titlesize": 27,
            "axes.labelsize": 26,
            "xtick.labelsize": 23,
            "ytick.labelsize": 23,
            "legend.fontsize": 23,
            "figure.titlesize": 28,
            "axes.titleweight": "bold",
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 1.6,
        }
    )


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def series_for(rows: list[dict[str, str]], key: str) -> list[dict[str, str]]:
    """Rows that vary only the swept column (the default row is shared by all panels)."""
    picked = []
    for row in rows:
        if row["family"] == "baseline":
            continue
        others_default = all(
            abs(float(row[k]) - v) < 1e-12 for k, v in DEFAULT.items() if k != key
        )
        if others_default:
            picked.append(row)
    picked.sort(key=lambda r: float(r[key]))
    return picked


def fmt_tick(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, default=REPO_ROOT / "results" / "theory_sweep" / "sweep_results.csv")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "theory_sweep" / "sensitivity_sweep.png")
    args = ap.parse_args()

    apply_large_font_style()
    rows = load_rows(args.csv)
    baseline = next(r for r in rows if r["family"] == "baseline")
    base_auroc = float(baseline["auroc_mean"])
    base_recall = float(baseline["recall_at_5pct_fpr_mean"])

    fig, axes = plt.subplots(2, 2, figsize=(17.0, 13.6))
    handles = None
    for ax, (key, title, xlabel) in zip(axes.flat, PANELS):
        pts = series_for(rows, key)
        xs = list(range(len(pts)))
        vals = [float(p[key]) for p in pts]
        auroc = [float(p["auroc_mean"]) for p in pts]
        auroc_sd = [float(p["auroc_std"]) for p in pts]
        rec = [float(p["recall_at_5pct_fpr_mean"]) for p in pts]
        rec_sd = [float(p["recall_at_5pct_fpr_std"]) for p in pts]

        h1 = ax.errorbar(xs, auroc, yerr=auroc_sd, marker="o", markersize=15, linewidth=4.0,
                         capsize=9, capthick=2.6, elinewidth=2.6, color="#1f4e9e", label="MASP AUROC")
        h2 = ax.errorbar(xs, rec, yerr=rec_sd, marker="s", markersize=14, linewidth=4.0,
                         capsize=9, capthick=2.6, elinewidth=2.6, color="#d1620a", linestyle="--",
                         label="MASP Recall@5% FPR")
        h3 = ax.axhline(base_auroc, color="#1f4e9e", linestyle=":", linewidth=3.2,
                        label="Mean-pool probe AUROC")
        h4 = ax.axhline(base_recall, color="#d1620a", linestyle=":", linewidth=3.2,
                        label="Mean-pool probe Recall@5% FPR")
        d_idx = min(range(len(vals)), key=lambda i: abs(vals[i] - DEFAULT[key]))
        h5 = ax.axvline(d_idx, color="#555555", linestyle="-.", linewidth=2.4, alpha=0.8,
                        label="Default setting")
        handles = [h1, h2, h3, h4, h5]

        ax.set_xticks(xs)
        ax.set_xticklabels([fmt_tick(v) for v in vals])
        ax.set_xlim(-0.45, len(xs) - 0.55)
        ax.set_ylim(0.12, 1.14)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_title(title, pad=12)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Score (mean $\\pm$ std, 3 seeds)")
        ax.tick_params(width=1.6, length=7)
        ax.grid(axis="y", alpha=0.3, linewidth=1.2)
        print(key, [(fmt_tick(v), round(a, 4), round(r, 4)) for v, a, r in zip(vals, auroc, rec)])

    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.005), columnspacing=1.6, handlelength=2.6)
    fig.tight_layout(rect=(0, 0.09, 1, 1), h_pad=2.4, w_pad=2.6)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=300, bbox_inches="tight")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
