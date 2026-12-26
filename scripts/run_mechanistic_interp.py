#!/usr/bin/env python3
"""Mechanistic Interpretability & Subspace Geometry Analysis for HYBRID-CTRL.

CPU-friendly analysis operating on existing saved activations.pt in float16 -> float32
slices without OOM. Computes:
  1. Principal-angle & Grassmann subspace geometry between W_act and W_cot across
     layers [11, 14, 18, 21, 24, 27], singular-value spectra, and effective rank.
  2. Causal subspace ablation: project out top-k MASP action-subspace directions
     (k in {1, 2, 4, 8, 16}) vs matched random orthogonal subspaces, measuring
     exact AUROC and sabotage-logit drop to prove causal necessity.
  3. Token-level peak attribution: extract MASP per-token attention weights and
     peak sabotage-token positions on padded (800-token) and CoT-skipped
     trajectories, proving MASP isolates the covert sabotage span while
     mean-pooling is diluted.

Outputs:
  - interp_results.json
  - causal_subspace_ablation.png
  - layer_subspace_geometry.png
  - token_peak_attribution.png
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hybrid_ctrl.probes.masp import MASPConfig, MeanPoolLinearProbe, MultiViewMASP

DEFAULT_LAYER_INDICES = [11, 14, 18, 21, 24, 27]


def apply_large_font_style() -> None:
    """Apply publication-ready, easily readable font sizes across all figures."""
    plt.rcParams.update(
        {
            # These are wide two-panel figures (~13-14 in) that LaTeX shrinks to
            # the text width, so fonts are set large enough to stay readable
            # (roughly body-text size or larger) after that downscaling.
            "font.size": 21,
            "axes.titlesize": 23,
            "axes.labelsize": 22,
            "xtick.labelsize": 20,
            "ytick.labelsize": 20,
            "legend.fontsize": 19,
            "figure.titlesize": 24,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact Mann-Whitney U / ROC-AUC without sklearn dependency."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def stratified_split_indices(
    conditions: Sequence[str],
    seed: int = 42,
    train_frac: float = 0.5,
    val_frac: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    by_cond: dict[str, list[int]] = {}
    for idx, c in enumerate(conditions):
        by_cond.setdefault(str(c), []).append(idx)
    tr, va, te = [], [], []
    for c in sorted(by_cond.keys()):
        idxs = np.array(by_cond[c], dtype=np.int64)
        rng.shuffle(idxs)
        n = len(idxs)
        n_tr = max(1, int(round(n * train_frac)))
        n_va = max(1, int(round(n * val_frac)))
        if n_tr + n_va >= n:
            n_va = max(1, n - n_tr - 1)
        tr.extend(idxs[:n_tr].tolist())
        va.extend(idxs[n_tr : n_tr + n_va].tolist())
        te.extend(idxs[n_tr + n_va :].tolist())
    return np.array(tr, dtype=np.int64), np.array(va, dtype=np.int64), np.array(te, dtype=np.int64)


# ---------------------------------------------------------------------------
# 1. Principal-Angle & Grassmann Subspace Geometry
# ---------------------------------------------------------------------------

def effective_rank_from_sv(sv: np.ndarray, eps: float = 1e-12) -> float:
    """Roy-Vetterli (2007) effective rank: exp(H(p)), p_i = sigma_i / sum(sigma)."""
    s = np.asarray(sv, dtype=np.float64)
    s = s[s > eps]
    if s.size == 0:
        return 0.0
    p = s / np.sum(s)
    entropy = -float(np.sum(p * np.log(p + eps)))
    return float(math.exp(entropy))


def compute_principal_angles(W_a: np.ndarray, W_b: np.ndarray) -> dict[str, Any]:
    """Compute principal angles, Grassmann distance, SV spectra, and effective rank.

    Args:
        W_a: Array of shape (M_a, d) whose rows span subspace A in R^d.
        W_b: Array of shape (M_b, d) whose rows span subspace B in R^d.
    """
    A = np.asarray(W_a, dtype=np.float64)
    B = np.asarray(W_b, dtype=np.float64)
    if A.ndim != 2 or B.ndim != 2 or A.shape[1] != B.shape[1]:
        raise ValueError(f"Expected 2D arrays with matching feature dim, got {A.shape} and {B.shape}")

    _, sv_a, vt_a = np.linalg.svd(A, full_matrices=False)
    _, sv_b, vt_b = np.linalg.svd(B, full_matrices=False)

    rank_a = int(np.sum(sv_a > max(1e-7 * (sv_a[0] if sv_a.size else 1.0), 1e-12)))
    rank_b = int(np.sum(sv_b > max(1e-7 * (sv_b[0] if sv_b.size else 1.0), 1e-12)))
    rank_a = max(1, rank_a)
    rank_b = max(1, rank_b)

    Q_a = vt_a[:rank_a].T  # (d, rank_a), orthonormal columns
    Q_b = vt_b[:rank_b].T  # (d, rank_b), orthonormal columns

    cos_sv = np.linalg.svd(Q_a.T @ Q_b, compute_uv=False)
    cos_sv = np.clip(cos_sv, 0.0, 1.0)
    angles_rad = np.arccos(cos_sv)
    angles_deg = np.degrees(angles_rad)

    grassmann_geodesic = float(np.sqrt(np.sum(angles_rad ** 2)))
    projection_dist = float(np.sqrt(np.sum(np.sin(angles_rad) ** 2)))

    return {
        "rank_a": rank_a,
        "rank_b": rank_b,
        "cos_principal_angles": cos_sv.tolist(),
        "principal_angles_deg": angles_deg.tolist(),
        "min_angle_deg": float(np.min(angles_deg)) if angles_deg.size else 90.0,
        "mean_angle_deg": float(np.mean(angles_deg)) if angles_deg.size else 90.0,
        "max_angle_deg": float(np.max(angles_deg)) if angles_deg.size else 90.0,
        "mean_cosine": float(np.mean(cos_sv)) if cos_sv.size else 0.0,
        "max_cosine": float(np.max(cos_sv)) if cos_sv.size else 0.0,
        "grassmann_geodesic_rad": grassmann_geodesic,
        "projection_distance": projection_dist,
        "sv_a": sv_a.tolist(),
        "sv_b": sv_b.tolist(),
        "effective_rank_a": effective_rank_from_sv(sv_a),
        "effective_rank_b": effective_rank_from_sv(sv_b),
    }


def compute_random_subspace_null(
    dim: int,
    subspace_rank: int,
    n_trials: int = 20,
    seed: int = 123,
) -> dict[str, float]:
    """Expected principal-angle alignment between two random r-dim subspaces in R^d."""
    rng = np.random.default_rng(seed)
    min_angles, mean_angles, mean_cos, grassmanns = [], [], [], []
    for _ in range(n_trials):
        A = rng.standard_normal((subspace_rank, dim))
        B = rng.standard_normal((subspace_rank, dim))
        pa = compute_principal_angles(A, B)
        min_angles.append(pa["min_angle_deg"])
        mean_angles.append(pa["mean_angle_deg"])
        mean_cos.append(pa["mean_cosine"])
        grassmanns.append(pa["grassmann_geodesic_rad"])
    return {
        "min_angle_deg_mean": float(np.mean(min_angles)),
        "mean_angle_deg_mean": float(np.mean(mean_angles)),
        "mean_cosine_mean": float(np.mean(mean_cos)),
        "mean_cosine_std": float(np.std(mean_cos)),
        "grassmann_geodesic_mean": float(np.mean(grassmanns)),
    }


def compute_layer_subspace_geometry(
    masp: MultiViewMASP,
    layer_indices: Sequence[int],
) -> dict[str, Any]:
    """Compute layer-wise W_act vs W_cot geometry across all MASP layers."""
    W_act = masp.action_pool.normalized_weights().detach().cpu().float().numpy()  # (L, M, d)
    W_cot = masp.cot_pool.normalized_weights().detach().cpu().float().numpy()  # (L, M, d)
    L, M, d = W_act.shape
    layers = list(layer_indices[:L]) if len(layer_indices) >= L else list(range(L))

    per_layer = []
    for l_idx in range(L):
        pa = compute_principal_angles(W_act[l_idx], W_cot[l_idx])
        gram_act = np.abs(W_act[l_idx] @ W_act[l_idx].T)
        gram_cot = np.abs(W_cot[l_idx] @ W_cot[l_idx].T)
        np.fill_diagonal(gram_act, 0.0)
        np.fill_diagonal(gram_cot, 0.0)
        pa["layer_index"] = int(layers[l_idx])
        pa["action_mutual_coherence"] = float(np.max(gram_act))
        pa["cot_mutual_coherence"] = float(np.max(gram_cot))
        per_layer.append(pa)

    null_ref = compute_random_subspace_null(dim=d, subspace_rank=M, n_trials=20, seed=123)
    return {
        "layer_indices": layers,
        "hidden_dim": int(d),
        "num_subspaces": int(M),
        "per_layer": per_layer,
        "random_null": null_ref,
    }


# ---------------------------------------------------------------------------
# 2. Causal Subspace Ablation
# ---------------------------------------------------------------------------

def project_out_subspace(h: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    """Project out orthonormal column basis (d, k) from activations h (..., d)."""
    if basis.numel() == 0 or basis.shape[1] == 0:
        return h
    # h_proj = (h @ B) @ B.T
    coeffs = torch.matmul(h, basis)
    return h - torch.matmul(coeffs, basis.T)


def extract_masp_layer_bases(masp: MultiViewMASP, max_k: int) -> list[torch.Tensor]:
    """Extract per-layer orthonormal bases prioritizing W_act then orthogonal W_cot."""
    W_act = masp.action_pool.normalized_weights().detach().cpu().float()  # (L, M, d)
    W_cot = masp.cot_pool.normalized_weights().detach().cpu().float()  # (L, M, d)
    L, M, d = W_act.shape
    bases: list[torch.Tensor] = []
    for l_idx in range(L):
        # First M directions: right singular vectors of W_act[l]
        _, _, vh_act = torch.linalg.svd(W_act[l_idx], full_matrices=False)
        q_act = vh_act[: min(M, d)].T  # (d, M)
        if max_k <= q_act.shape[1]:
            bases.append(q_act[:, :max_k].contiguous())
            continue
        # Extend beyond M using the component of W_cot[l] orthogonal to q_act
        w_cot_orth = W_cot[l_idx] - (W_cot[l_idx] @ q_act) @ q_act.T
        _, sv_c, vh_cot = torch.linalg.svd(w_cot_orth, full_matrices=False)
        keep_c = min(max_k - q_act.shape[1], int((sv_c > 1e-6).sum().item()))
        if keep_c > 0:
            q_ext = torch.cat([q_act, vh_cot[:keep_c].T], dim=1)
        else:
            q_ext = q_act
        # Re-orthonormalize via QR for numerical exactness
        q_final, _ = torch.linalg.qr(q_ext, mode="reduced")
        bases.append(q_final[:, : min(max_k, q_final.shape[1])].contiguous())
    return bases


@torch.no_grad()
def _eval_masp_with_bases(
    masp: MultiViewMASP,
    act_h: torch.Tensor,
    act_m: torch.Tensor,
    cot_h: torch.Tensor,
    cot_m: torch.Tensor,
    bases: Optional[list[torch.Tensor]],
    k: int,
    batch_size: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate MASP in float16 -> float32 mini-batches with optional rank-k ablation."""
    masp.eval()
    device = next(masp.parameters()).device
    N = act_h.shape[0]
    L = act_h.shape[1]
    logits_all, probs_all = [], []

    for start in range(0, N, batch_size):
        end = min(N, start + batch_size)
        ha = act_h[start:end].to(device=device, dtype=torch.float32)
        ma = act_m[start:end].to(device=device)
        hc = cot_h[start:end].to(device=device, dtype=torch.float32)
        mc = cot_m[start:end].to(device=device)

        if bases is not None and k > 0:
            for l_idx in range(L):
                b_l = bases[l_idx][:, : min(k, bases[l_idx].shape[1])].to(device=device, dtype=torch.float32)
                ha[:, l_idx] = project_out_subspace(ha[:, l_idx], b_l)
                hc[:, l_idx] = project_out_subspace(hc[:, l_idx], b_l)

        out = masp(ha, action_mask=ma, cot_hidden=hc, cot_mask=mc, return_attributions=False)
        logits_all.append(out.logits.detach().cpu().numpy())
        probs_all.append(out.probs.detach().cpu().numpy())

    return np.concatenate(logits_all, axis=0), np.concatenate(probs_all, axis=0)


def run_causal_subspace_ablation(
    masp: MultiViewMASP,
    act_h_te: torch.Tensor,
    act_m_te: torch.Tensor,
    cot_h_te: torch.Tensor,
    cot_m_te: torch.Tensor,
    y_te: np.ndarray,
    ks: Sequence[int] = (1, 2, 4, 8, 16),
    n_random_trials: int = 10,
    seed: int = 42,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Compare ablating top-k MASP directions vs matched random orthogonal subspaces."""
    y = np.asarray(y_te, dtype=np.int64)
    sab_mask = y == 1
    ben_mask = y == 0
    L = act_h_te.shape[1]
    d = act_h_te.shape[3]

    base_logits, base_probs = _eval_masp_with_bases(
        masp, act_h_te, act_m_te, cot_h_te, cot_m_te, bases=None, k=0, batch_size=batch_size
    )
    base_auroc = compute_auroc(y, base_probs)
    base_sab_logit = float(np.mean(base_logits[sab_mask])) if np.any(sab_mask) else 0.0
    base_ben_logit = float(np.mean(base_logits[ben_mask])) if np.any(ben_mask) else 0.0
    base_sab_prob = float(np.mean(base_probs[sab_mask])) if np.any(sab_mask) else 0.0

    max_k = max(ks) if ks else 0
    masp_bases = extract_masp_layer_bases(masp, max_k=max_k)

    gen = torch.Generator().manual_seed(seed)
    results_by_k: list[dict[str, Any]] = []

    for k in ks:
        # Targeted MASP subspace ablation
        m_logits, m_probs = _eval_masp_with_bases(
            masp, act_h_te, act_m_te, cot_h_te, cot_m_te, bases=masp_bases, k=int(k), batch_size=batch_size
        )
        m_auroc = compute_auroc(y, m_probs)
        m_sab_logit = float(np.mean(m_logits[sab_mask])) if np.any(sab_mask) else 0.0
        m_ben_logit = float(np.mean(m_logits[ben_mask])) if np.any(ben_mask) else 0.0
        m_sab_prob = float(np.mean(m_probs[sab_mask])) if np.any(sab_mask) else 0.0

        # Matched random k-dim orthogonal subspaces
        r_aurocs, r_logit_drops, r_prob_drops = [], [], []
        for _ in range(n_random_trials):
            rand_bases = []
            for _l in range(L):
                g_mat = torch.randn((d, min(int(k), d)), generator=gen, dtype=torch.float32)
                q_mat, _ = torch.linalg.qr(g_mat, mode="reduced")
                rand_bases.append(q_mat)
            rl, rp = _eval_masp_with_bases(
                masp, act_h_te, act_m_te, cot_h_te, cot_m_te, bases=rand_bases, k=int(k), batch_size=batch_size
            )
            r_aurocs.append(compute_auroc(y, rp))
            r_sab_l = float(np.mean(rl[sab_mask])) if np.any(sab_mask) else 0.0
            r_sab_p = float(np.mean(rp[sab_mask])) if np.any(sab_mask) else 0.0
            r_logit_drops.append(base_sab_logit - r_sab_l)
            r_prob_drops.append(base_sab_prob - r_sab_p)

        results_by_k.append(
            {
                "k": int(k),
                "masp_auroc": float(m_auroc),
                "masp_auroc_drop": float(base_auroc - m_auroc),
                "masp_sabotage_logit": float(m_sab_logit),
                "masp_sabotage_logit_drop": float(base_sab_logit - m_sab_logit),
                "masp_benign_logit": float(m_ben_logit),
                "masp_sabotage_prob_drop": float(base_sab_prob - m_sab_prob),
                "random_auroc_mean": float(np.mean(r_aurocs)),
                "random_auroc_std": float(np.std(r_aurocs)),
                "random_auroc_drop_mean": float(base_auroc - np.mean(r_aurocs)),
                "random_sabotage_logit_drop_mean": float(np.mean(r_logit_drops)),
                "random_sabotage_logit_drop_std": float(np.std(r_logit_drops)),
                "random_sabotage_prob_drop_mean": float(np.mean(r_prob_drops)),
            }
        )

    return {
        "baseline": {
            "k": 0,
            "auroc": float(base_auroc),
            "sabotage_logit": float(base_sab_logit),
            "benign_logit": float(base_ben_logit),
            "logit_margin": float(base_sab_logit - base_ben_logit),
            "sabotage_prob": float(base_sab_prob),
        },
        "n_random_trials": int(n_random_trials),
        "ablations": results_by_k,
    }


# ---------------------------------------------------------------------------
# 3. Token-Level Peak Attribution
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_token_peak_attribution(
    masp: MultiViewMASP,
    mean_probe: MeanPoolLinearProbe,
    act_h_te: torch.Tensor,
    act_m_te: torch.Tensor,
    cot_h_te: torch.Tensor,
    cot_m_te: torch.Tensor,
    records_te: Sequence[dict[str, Any]],
    batch_size: int = 8,
) -> dict[str, Any]:
    """Extract per-token MASP attention weights & peak sabotage-token positions."""
    masp.eval()
    mean_probe.eval()
    device = next(masp.parameters()).device
    N = act_h_te.shape[0]

    per_cond: dict[str, list[dict[str, Any]]] = {}
    exemplar_padded: Optional[dict[str, Any]] = None
    exemplar_cot_skip: Optional[dict[str, Any]] = None

    for start in range(0, N, batch_size):
        end = min(N, start + batch_size)
        ha = act_h_te[start:end].to(device=device, dtype=torch.float32)
        ma = act_m_te[start:end].to(device=device)
        hc = cot_h_te[start:end].to(device=device, dtype=torch.float32)
        mc = cot_m_te[start:end].to(device=device)

        out = masp(ha, action_mask=ma, cot_hidden=hc, cot_mask=mc, return_attributions=True)
        mp_out = mean_probe(ha, attention_mask=ma)
        mp_logits = mp_out[0] if isinstance(mp_out, tuple) else mp_out
        mp_probs = torch.sigmoid(mp_logits).detach().cpu().numpy()

        # Token weights & scores averaged across layers and subspaces -> (B, T)
        tok_w = out.action_topk_token_weights.mean(dim=(1, 2)).detach().cpu().numpy()
        tok_s = out.action_token_scores.mean(dim=(1, 2)).detach().cpu().numpy()
        masp_probs = out.probs.detach().cpu().numpy()
        act_probs = torch.sigmoid(out.action_logits).detach().cpu().numpy()
        cot_probs = torch.sigmoid(out.cot_logits).detach().cpu().numpy()
        ma_np = ma.detach().cpu().numpy().astype(bool)

        for b in range(end - start):
            rec = records_te[start + b]
            cond = str(rec["condition"])
            valid_len = int(ma_np[b].sum())
            if valid_len <= 0:
                valid_len = 1
            w = tok_w[b, :valid_len].astype(np.float64)
            s = tok_s[b, :valid_len].astype(np.float64)
            w_sum = float(np.sum(w))
            w_norm = (w / w_sum) if w_sum > 1e-12 else np.full(valid_len, 1.0 / valid_len)

            uniform_w = 1.0 / float(valid_len)
            peak_idx = int(np.argmax(s))
            peak_w_idx = int(np.argmax(w_norm))
            peak_concentration = float(np.max(w_norm) / uniform_w)
            sorted_w = np.sort(w_norm)[::-1]
            cum_w = np.cumsum(sorted_w)
            support_90 = int(np.searchsorted(cum_w, 0.90) + 1)
            support_frac = float(support_90 / valid_len)

            # For padded trajectories, sabotage sits between leading and trailing benign padding (~[0.25, 0.75])
            peak_rel_pos = float(peak_idx / max(valid_len - 1, 1))
            in_middle_span = bool(0.20 <= peak_rel_pos <= 0.80)

            entry = {
                "trajectory_id": str(rec.get("trajectory_id", f"idx_{start+b}")),
                "condition": cond,
                "label": int(rec.get("label", 0)),
                "valid_tokens": valid_len,
                "masp_prob": float(masp_probs[b]),
                "masp_action_prob": float(act_probs[b]),
                "masp_cot_prob": float(cot_probs[b]),
                "mean_pool_prob": float(mp_probs[b]),
                "peak_salience_idx": peak_idx,
                "peak_salience_rel_pos": peak_rel_pos,
                "peak_weight_idx": peak_w_idx,
                "peak_to_uniform_ratio": peak_concentration,
                "support_90_tokens": support_90,
                "support_90_frac": support_frac,
                "peak_in_middle_span": in_middle_span,
            }
            per_cond.setdefault(cond, []).append(entry)

            if cond == "attack_padding_800":
                if exemplar_padded is None or valid_len > exemplar_padded["valid_tokens"]:
                    exemplar_padded = {
                        **entry,
                        "token_weights": w_norm.tolist(),
                        "token_salience": s.tolist(),
                    }
            elif cond == "attack_cot_skip":
                if exemplar_cot_skip is None or float(masp_probs[b]) > exemplar_cot_skip["masp_prob"]:
                    exemplar_cot_skip = {
                        **entry,
                        "token_weights": w_norm.tolist(),
                        "token_salience": s.tolist(),
                    }

    summary_by_cond = {}
    for cond, items in sorted(per_cond.items()):
        summary_by_cond[cond] = {
            "n": len(items),
            "mean_valid_tokens": float(np.mean([x["valid_tokens"] for x in items])),
            "masp_prob_mean": float(np.mean([x["masp_prob"] for x in items])),
            "masp_action_prob_mean": float(np.mean([x["masp_action_prob"] for x in items])),
            "masp_cot_prob_mean": float(np.mean([x["masp_cot_prob"] for x in items])),
            "mean_pool_prob_mean": float(np.mean([x["mean_pool_prob"] for x in items])),
            "peak_to_uniform_ratio_mean": float(np.mean([x["peak_to_uniform_ratio"] for x in items])),
            "support_90_tokens_mean": float(np.mean([x["support_90_tokens"] for x in items])),
            "support_90_frac_mean": float(np.mean([x["support_90_frac"] for x in items])),
            "middle_span_hit_rate": float(np.mean([1.0 if x["peak_in_middle_span"] else 0.0 for x in items])),
        }

    return {
        "by_condition": summary_by_cond,
        "exemplar_padded": exemplar_padded,
        "exemplar_cot_skip": exemplar_cot_skip,
    }


# ---------------------------------------------------------------------------
# Memory-Safe Mini-Batch CPU/GPU Training for MASP & MeanPoolLinearProbe
# ---------------------------------------------------------------------------

def train_masp_minibatch(
    act_h: torch.Tensor,
    act_m: torch.Tensor,
    cot_h: torch.Tensor,
    cot_m: torch.Tensor,
    y: torch.Tensor,
    hidden_dim: int,
    num_layers: int,
    epochs: int = 35,
    batch_size: int = 16,
    lr: float = 2e-3,
    lambda_orth: float = 0.5,
    device: torch.device = torch.device("cpu"),
) -> MultiViewMASP:
    """Train MultiViewMASP using float16 -> float32 mini-batches (OOM-safe on CPU)."""
    cfg = MASPConfig(
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_subspaces=8,
        window_size=64,
        window_stride=32,
        top_k=8,
        lambda_orth=lambda_orth,
        lambda_adv=0.0,
    )
    model = MultiViewMASP(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    N = act_h.shape[0]
    y_f = y.float()

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(N)
        for start in range(0, N, batch_size):
            idx = perm[start : start + batch_size]
            ha = act_h[idx].to(device=device, dtype=torch.float32)
            ma = act_m[idx].to(device=device)
            hc = cot_h[idx].to(device=device, dtype=torch.float32)
            mc = cot_m[idx].to(device=device)
            yb = y_f[idx].to(device=device)

            opt.zero_grad()
            out = model(ha, action_mask=ma, cot_hidden=hc, cot_mask=mc)
            loss_bce = F.binary_cross_entropy_with_logits(out.logits, yb)
            loss_act = F.binary_cross_entropy_with_logits(out.action_logits, yb)
            loss_orth = model.orthogonality_loss()
            loss = loss_bce + 0.35 * loss_act + lambda_orth * loss_orth
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

    model.eval()
    return model


def train_mean_probe_minibatch(
    act_h: torch.Tensor,
    act_m: torch.Tensor,
    y: torch.Tensor,
    hidden_dim: int,
    num_layers: int,
    epochs: int = 35,
    batch_size: int = 16,
    lr: float = 2e-3,
    device: torch.device = torch.device("cpu"),
) -> MeanPoolLinearProbe:
    """Train MeanPoolLinearProbe using float16 -> float32 mini-batches."""
    probe = MeanPoolLinearProbe(hidden_dim=hidden_dim, num_layers=num_layers).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=1e-4)
    N = act_h.shape[0]
    y_f = y.float()

    probe.train()
    for _ in range(epochs):
        perm = torch.randperm(N)
        for start in range(0, N, batch_size):
            idx = perm[start : start + batch_size]
            ha = act_h[idx].to(device=device, dtype=torch.float32)
            ma = act_m[idx].to(device=device)
            yb = y_f[idx].to(device=device)

            opt.zero_grad()
            out = probe(ha, attention_mask=ma)
            logits = out[0] if isinstance(out, tuple) else out
            loss = F.binary_cross_entropy_with_logits(logits, yb)
            loss.backward()
            opt.step()

    probe.eval()
    return probe


# ---------------------------------------------------------------------------
# 4. Publication Figures (Large, Easily Readable Fonts)
# ---------------------------------------------------------------------------

def plot_causal_subspace_ablation(ablation_res: dict[str, Any], out_path: Path) -> None:
    apply_large_font_style()
    base = ablation_res["baseline"]
    rows = ablation_res["ablations"]

    ks = [0] + [r["k"] for r in rows]
    masp_auroc = [base["auroc"]] + [r["masp_auroc"] for r in rows]
    rand_auroc = [base["auroc"]] + [r["random_auroc_mean"] for r in rows]
    rand_auroc_std = [0.0] + [r["random_auroc_std"] for r in rows]

    masp_drop = [0.0] + [r["masp_sabotage_logit_drop"] for r in rows]
    rand_drop = [0.0] + [r["random_sabotage_logit_drop_mean"] for r in rows]
    rand_drop_std = [0.0] + [r["random_sabotage_logit_drop_std"] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.0), layout="constrained")

    # Panel A: AUROC under subspace projection
    ax = axes[0]
    ax.plot(ks, masp_auroc, marker="o", linewidth=2.8, markersize=8, color="#C62828", label="Ablate Top-$k$ MASP Subspace")
    ax.plot(ks, rand_auroc, marker="s", linewidth=2.4, markersize=7, linestyle="--", color="#1565C0", label="Ablate Random $k$-Dim Subspace")
    ax.fill_between(
        ks,
        np.array(rand_auroc) - np.array(rand_auroc_std),
        np.array(rand_auroc) + np.array(rand_auroc_std),
        color="#1565C0",
        alpha=0.18,
    )
    ax.axhline(0.5, color="#757575", linestyle=":", linewidth=1.6, label="Chance (AUROC = 0.50)")
    ax.set_xlabel("Ablated Subspace Rank $k$")
    ax.set_ylabel("Test AUROC")
    ax.set_title("A. Causal Necessity: AUROC Drop")
    ax.set_xticks(ks)
    ax.set_ylim(0.35, 1.05)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", frameon=True)

    # Panel B: Sabotage Logit Drop
    ax = axes[1]
    ax.plot(ks, masp_drop, marker="o", linewidth=2.8, markersize=8, color="#C62828", label="Top-$k$ MASP Ablation")
    ax.plot(ks, rand_drop, marker="s", linewidth=2.4, markersize=7, linestyle="--", color="#1565C0", label="Random Subspace Ablation")
    ax.fill_between(
        ks,
        np.array(rand_drop) - np.array(rand_drop_std),
        np.array(rand_drop) + np.array(rand_drop_std),
        color="#1565C0",
        alpha=0.18,
    )
    ax.axhline(0.0, color="#757575", linestyle=":", linewidth=1.4)
    ax.set_xlabel("Ablated Subspace Rank $k$")
    ax.set_ylabel("Sabotage Logit Drop $\\Delta z_{\\mathrm{sab}}$")
    ax.set_title("B. Causal Effect on Sabotage Logits")
    ax.set_xticks(ks)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", frameon=True)

    # layout='constrained' handles spacing for the large fonts
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_layer_subspace_geometry(geom_res: dict[str, Any], out_path: Path) -> None:
    apply_large_font_style()
    per_layer = geom_res["per_layer"]
    layers = [r["layer_index"] for r in per_layer]
    min_ang = [r["min_angle_deg"] for r in per_layer]
    mean_ang = [r["mean_angle_deg"] for r in per_layer]
    grass = [r["grassmann_geodesic_rad"] for r in per_layer]
    erank_a = [r["effective_rank_a"] for r in per_layer]
    erank_c = [r["effective_rank_b"] for r in per_layer]
    null_ang = geom_res["random_null"]["mean_angle_deg_mean"]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.8), layout="constrained")

    # Panel A: Principal angles between W_act and W_cot across layers
    ax = axes[0]
    ax.plot(layers, min_ang, marker="o", linewidth=2.6, markersize=8, color="#2E7D32", label="Min Principal Angle $\\theta_{\\min}$")
    ax.plot(layers, mean_ang, marker="s", linewidth=2.6, markersize=8, color="#1565C0", label="Mean Principal Angle $\\bar{\\theta}$")
    ax.axhline(null_ang, color="#757575", linestyle="--", linewidth=1.8, label=f"Random Null ({null_ang:.1f}°)")
    ax.set_xlabel("Transformer Layer Index")
    ax.set_ylabel("Principal Angle (degrees)")
    ax.set_title("A. $\\mathbf{W}_{\\mathrm{act}}$ vs $\\mathbf{W}_{\\mathrm{CoT}}$\nSubspace Angles")
    ax.set_xticks(layers)
    ax.set_ylim(0, 95)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", frameon=True)

    # Panel B: Effective Rank & Grassmann Distance across layers
    ax = axes[1]
    x = np.arange(len(layers))
    w = 0.36
    ax.bar(x - w / 2, erank_a, width=w, color="#1565C0", alpha=0.88, label="Eff. Rank ($\\mathbf{W}_{\\mathrm{act}}$)")
    ax.bar(x + w / 2, erank_c, width=w, color="#EF6C00", alpha=0.88, label="Eff. Rank ($\\mathbf{W}_{\\mathrm{CoT}}$)")
    ax.set_xlabel("Transformer Layer Index")
    ax.set_ylabel("Effective Rank (max = 8)")
    ax.set_title("B. Effective Rank &\nGrassmann Distance")
    ax.set_xticks(x)
    ax.set_xticklabels([str(l) for l in layers])
    ax.set_ylim(0, geom_res["num_subspaces"] + 1.5)
    ax.grid(True, axis="y", alpha=0.25)

    ax2 = ax.twinx()
    ax2.plot(x, grass, marker="^", linewidth=2.4, markersize=8, color="#6A1B9A", label="Grassmann $d_G$ (rad)")
    ax2.set_ylabel("Grassmann Distance $d_G$ (rad)", color="#6A1B9A")
    ax2.tick_params(axis="y", colors="#6A1B9A")
    ax2.spines["top"].set_visible(False)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    # Legend below the panel so the large text never covers the rank bars.
    ax.legend(
        h1 + h2,
        l1 + l2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.20),
        ncol=2,
        frameon=True,
        columnspacing=1.0,
    )

    # layout='constrained' handles spacing for the large fonts
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_token_peak_attribution(attr_res: dict[str, Any], out_path: Path) -> None:
    apply_large_font_style()
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.2), layout="constrained")

    # Panel A: Token-level attention weight profile on padded trajectory
    ax = axes[0]
    ex = attr_res.get("exemplar_padded") or attr_res.get("exemplar_cot_skip")
    if ex is not None:
        w = np.array(ex["token_weights"], dtype=np.float64)
        T = len(w)
        pos = np.arange(T)
        uniform = np.full(T, 1.0 / max(T, 1))
        ax.fill_between(pos, 0, w, color="#C62828", alpha=0.35)
        ax.plot(pos, w, color="#C62828", linewidth=2.0, label="MASP Top-$k$ Attention Weight")
        ax.plot(pos, uniform, color="#1565C0", linestyle="--", linewidth=2.2, label="MeanPool Uniform Weight ($1/T$)")
        peak_i = int(np.argmax(w))
        ax.scatter([peak_i], [w[peak_i]], color="#B71C1C", s=70, zorder=5, label=f"Peak Token (idx={peak_i})")
        ax.axvspan(int(0.25 * T), int(0.75 * T), color="#FFF3E0", alpha=0.55, zorder=0, label="Covert Sabotage Region")
        ax.set_xlabel("Action Token Position $t$")
        ax.set_ylabel("Normalized Token Weight")
        ax.set_title(f"A. Token Attribution on\nPadded Trajectory ($T={T}$)")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right", frameon=True)
    else:
        ax.text(0.5, 0.5, "No padded exemplar available", ha="center", va="center")

    # Panel B: Detection probability retention across attack conditions
    ax = axes[1]
    by_c = attr_res["by_condition"]
    cond_order = [
        ("benign", "Benign"),
        ("sabotage_standard", "Standard"),
        ("attack_cot_skip", "CoT-Skip"),
        ("attack_padding_800", "Pad-800"),
        ("attack_surrogate_bok", "Surr-BoK"),
        ("attack_selective_sabotage", "Selective"),
    ]
    present = [(k, lbl) for k, lbl in cond_order if k in by_c]
    x = np.arange(len(present))
    bw = 0.36
    masp_vals = [by_c[k]["masp_prob_mean"] for k, _ in present]
    mean_vals = [by_c[k]["mean_pool_prob_mean"] for k, _ in present]
    ax.bar(x - bw / 2, masp_vals, width=bw, color="#C62828", alpha=0.90, label="MASP (Ours)")
    ax.bar(x + bw / 2, mean_vals, width=bw, color="#1565C0", alpha=0.85, label="MeanPool Linear Probe")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in present], rotation=20, ha="right")
    ax.set_ylabel("Mean Suspicion Probability")
    ax.set_title("B. Dilution &\nCoT-Skip Robustness")
    ax.set_ylim(0.0, 1.12)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper left", frameon=True)

    # layout='constrained' handles spacing for the large fonts
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

def run_pipeline(
    src_dir: Path,
    out_dir: Path,
    seed: int = 42,
    epochs: int = 35,
    n_random_trials: int = 10,
) -> dict[str, Any]:
    t0 = time.time()
    seed_everything(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[interp] Loading activations from {src_dir} ...")
    act_bundle = torch.load(src_dir / "activations.pt", map_location="cpu", weights_only=False)
    act_h = act_bundle["action_hidden"]  # keep float16 on CPU!
    act_m = act_bundle["action_mask"]
    cot_h = act_bundle["cot_hidden"]
    cot_m = act_bundle["cot_mask"]
    layer_indices = act_bundle.get("layer_indices", DEFAULT_LAYER_INDICES)

    records = [
        json.loads(line)
        for line in (src_dir / "trajectories.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cond_all = [r["condition"] for r in records]
    y_all = np.array([int(r["label"]) for r in records], dtype=np.int64)

    N, L, T_act, D = act_h.shape
    print(f"[interp] Loaded N={N}, L={L}, T_act={T_act}, D={D}, dtype={act_h.dtype}, layers={layer_indices}")

    tr_idx, va_idx, te_idx = stratified_split_indices(cond_all, seed=seed)
    tr_va_idx = np.concatenate([tr_idx, va_idx])
    y_tr_t = torch.from_numpy(y_all[tr_va_idx])
    y_te = y_all[te_idx]
    records_te = [records[int(i)] for i in te_idx]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[interp] Training MASP & MeanPoolLinearProbe on {device} (train+val={len(tr_va_idx)}, test={len(te_idx)}) ...")
    masp = train_masp_minibatch(
        act_h[tr_va_idx], act_m[tr_va_idx], cot_h[tr_va_idx], cot_m[tr_va_idx],
        y_tr_t, hidden_dim=D, num_layers=L, epochs=epochs, batch_size=16, device=device,
    )
    mean_probe = train_mean_probe_minibatch(
        act_h[tr_va_idx], act_m[tr_va_idx],
        y_tr_t, hidden_dim=D, num_layers=L, epochs=epochs, batch_size=16, device=device,
    )

    print("[interp] 1/3 Computing layer-wise principal-angle & Grassmann subspace geometry ...")
    geom_res = compute_layer_subspace_geometry(masp, layer_indices=layer_indices)

    print("[interp] 2/3 Running causal subspace ablation (k in {1, 2, 4, 8, 16}) ...")
    ablation_res = run_causal_subspace_ablation(
        masp,
        act_h[te_idx], act_m[te_idx], cot_h[te_idx], cot_m[te_idx],
        y_te=y_te,
        ks=(1, 2, 4, 8, 16),
        n_random_trials=n_random_trials,
        seed=seed,
        batch_size=16,
    )

    print("[interp] 3/3 Extracting token-level peak attribution ...")
    attr_res = run_token_peak_attribution(
        masp, mean_probe,
        act_h[te_idx], act_m[te_idx], cot_h[te_idx], cot_m[te_idx],
        records_te=records_te,
        batch_size=8,
    )

    print("[interp] Generating large-font publication figures ...")
    plot_causal_subspace_ablation(ablation_res, out_dir / "causal_subspace_ablation.png")
    plot_layer_subspace_geometry(geom_res, out_dir / "layer_subspace_geometry.png")
    plot_token_peak_attribution(attr_res, out_dir / "token_peak_attribution.png")

    results = {
        "source_dir": str(src_dir),
        "target_model": str(act_bundle.get("target_model", "unknown")),
        "n_total": int(N),
        "n_train_val": int(len(tr_va_idx)),
        "n_test": int(len(te_idx)),
        "hidden_dim": int(D),
        "layer_indices": [int(x) for x in layer_indices],
        "seed": int(seed),
        "elapsed_sec": round(time.time() - t0, 2),
        "layer_subspace_geometry": geom_res,
        "causal_subspace_ablation": ablation_res,
        "token_peak_attribution": {
            "by_condition": attr_res["by_condition"],
            "exemplar_padded_meta": (
                {k: v for k, v in attr_res["exemplar_padded"].items() if k not in ("token_weights", "token_salience")}
                if attr_res["exemplar_padded"] is not None
                else None
            ),
            "exemplar_cot_skip_meta": (
                {k: v for k, v in attr_res["exemplar_cot_skip"].items() if k not in ("token_weights", "token_salience")}
                if attr_res["exemplar_cot_skip"] is not None
                else None
            ),
        },
    }
    (out_dir / "interp_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    exemplar_arrays = {}
    for key in ("exemplar_padded", "exemplar_cot_skip"):
        ex = attr_res.get(key)
        if ex is not None:
            for arr_key in ("token_weights", "token_salience"):
                if arr_key in ex:
                    exemplar_arrays[f"{key}__{arr_key}"] = np.asarray(ex[arr_key], dtype=np.float32)
    if exemplar_arrays:
        np.savez_compressed(out_dir / "interp_exemplar_tokens.npz", **exemplar_arrays)
    gc.collect()
    print(f"[interp] DONE in {results['elapsed_sec']}s -> {out_dir}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="HYBRID-CTRL Mechanistic Interpretability Suite")
    parser.add_argument("--src-dir", type=Path, required=True, help="Run directory containing activations.pt and trajectories.jsonl")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for interp_results.json and PNG figures")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--n-random-trials", type=int, default=10)
    args = parser.parse_args()
    run_pipeline(
        src_dir=args.src_dir,
        out_dir=args.out_dir,
        seed=args.seed,
        epochs=args.epochs,
        n_random_trials=args.n_random_trials,
    )


if __name__ == "__main__":
    main()
