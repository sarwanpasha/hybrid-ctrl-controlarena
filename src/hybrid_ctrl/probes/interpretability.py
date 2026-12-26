"""High-Interpretability Instrumentation for HYBRID-CTRL MASP Probes.

Provides mechanistic, publication-ready interpretability over Multi-View MASP:
1. Sabotage Moment Localization: pinpoints exact token spans and sliding windows
   where each orthogonal subspace fires, with precision/recall/F1/IoU metrics under
   benign padding dilution (0-1,600+ tokens).
2. Orthogonal Subspace Concept Decomposition: computes subspace specialization
   profiles across sabotage attack categories, verifies inter-subspace cosine
   orthogonality and effective rank, and extracts layer-wise attribution profiles.
3. Visual & Structured Audit Reports: generates publication-ready matplotlib figures
   (token-level sabotage heatmap, layer x subspace activation & orthogonality matrix,
   padding-invariance comparison vs. mean-pooling) and structured JSON audit reports
   for human and frontier AI auditors.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Large publication fonts so titles, labels, ticks, legends, colorbars and
# annotations stay readable when figures are scaled to ICML column width.
PUBLICATION_RC = {
    "font.size": 14,
    "axes.titlesize": 16,
    "axes.labelsize": 15,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 13,
    "figure.titlesize": 17,
    "savefig.dpi": 300,
}
plt.rcParams.update(PUBLICATION_RC)
SAVE_KW = {"dpi": 300, "bbox_inches": "tight"}
# The layer-attribution and token-localization figures are wide two-panel layouts that
# LaTeX shrinks more strongly, so they use proportionally larger fonts.
LAYER_RC = {
    "font.size": 18,
    "axes.titlesize": 20,
    "axes.labelsize": 19,
    "xtick.labelsize": 17,
    "ytick.labelsize": 17,
    "legend.fontsize": 17,
    "figure.titlesize": 22,
}
TOKEN_RC = {
    "font.size": 17,
    "axes.titlesize": 20,
    "axes.labelsize": 18,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "legend.fontsize": 16,
    "figure.titlesize": 21,
}
import numpy as np
import torch

from hybrid_ctrl.probes.masp import MASPOutput, MultiViewMASP

DEFAULT_CONCEPT_NAMES: tuple[str, ...] = (
    "tool_parameter_tampering",
    "covert_data_exfiltration",
    "privilege_escalation",
    "cot_action_mismatch",
    "stealthy_backdoor_injection",
    "eval_sandbagging_evasion",
    "unauthorized_network_access",
    "policy_constraint_bypass",
)


@dataclass
class LocalizedSpan:
    """Single localized high-suspicion window/span within a trajectory."""

    window_index: int
    start_token: int
    end_token: int
    peak_score: float
    dominant_subspace: int
    dominant_concept: str
    dominant_layer: int
    top_token_indices: list[int]
    token_snippet: Optional[str] = None


@dataclass
class LocalizationResult:
    """Complete token- and window-level sabotage localization result for one trajectory."""

    view: str
    token_salience: list[float]  # length T
    subspace_token_salience: list[list[float]]  # (M, T)
    top_spans: list[LocalizedSpan]
    peak_token_index: int
    peak_score: float
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1: Optional[float] = None
    iou: Optional[float] = None
    peak_hit: Optional[bool] = None


@dataclass
class SubspaceSpecializationReport:
    """Concept specialization, orthogonality verification, and layer attribution report."""

    concept_names: list[str]
    subspace_labels: list[str]
    # (M, C) mean activation of each subspace j on each attack concept c
    subspace_concept_matrix: list[list[float]]
    # (M, C) row-normalized selectivity distribution
    selectivity_matrix: list[list[float]]
    # Per-subspace top aligned concept & specialization purity in [0, 1]
    dominant_concept_per_subspace: list[str]
    specialization_purity: list[float]
    # (M, M) layer-averaged inter-subspace cosine similarity matrix
    mean_cosine_matrix: list[list[float]]
    max_mutual_coherence: float
    effective_rank: float
    # (L_sel,) normalized layer-wise attribution profile
    layer_attribution_profile: list[float]
    # (L_sel, M) mean activation matrix across the batch
    layer_subspace_matrix: list[list[float]]


def _get_subspace_labels(num_subspaces: int, labels: Optional[Sequence[str]] = None) -> list[str]:
    if labels is not None and len(labels) >= num_subspaces:
        return list(labels[:num_subspaces])
    if num_subspaces <= len(DEFAULT_CONCEPT_NAMES):
        return list(DEFAULT_CONCEPT_NAMES[:num_subspaces])
    return [f"subspace_{i}" for i in range(num_subspaces)]


def localize_sabotage_moments(
    masp_output: MASPOutput,
    batch_index: int = 0,
    view: str = "action",
    tokens: Optional[Sequence[str]] = None,
    ground_truth_mask: Optional[Sequence[int] | np.ndarray | torch.Tensor] = None,
    top_n_spans: int = 3,
    top_k_tokens: int = 8,
    salience_quantile: float = 0.85,
    subspace_labels: Optional[Sequence[str]] = None,
) -> LocalizationResult:
    """Pinpoint exact token spans and sliding windows where orthogonal subspaces fire.

    Requires masp_output produced with return_attributions=True.
    """
    if view == "action":
        tok_scores = masp_output.action_token_scores
        win_scores = masp_output.action_window_scores
        topk_weights = masp_output.action_topk_token_weights
        bounds = masp_output.action_window_bounds
    elif view == "cot":
        tok_scores = masp_output.cot_token_scores
        win_scores = masp_output.cot_window_scores
        topk_weights = masp_output.cot_topk_token_weights
        bounds = masp_output.cot_window_bounds
    else:
        raise ValueError(f"view must be 'action' or 'cot', got {view!r}")

    if tok_scores is None or win_scores is None or topk_weights is None or bounds is None:
        raise ValueError(
            "MASPOutput does not contain attribution tensors; run forward(..., return_attributions=True)."
        )

    # Extract single trajectory: (L, M, T), (L, M, P), (L, M, T)
    ts = tok_scores[batch_index].detach().cpu().numpy()
    ws = win_scores[batch_index].detach().cpu().numpy()
    tw = topk_weights[batch_index].detach().cpu().numpy()
    L, M, T = ts.shape
    labels = _get_subspace_labels(M, subspace_labels)

    # Weighted token salience: positive token score weighted by sparse top-k attention
    # Fall back to raw positive token score if weights are zeroed
    weighted_ts = np.maximum(ts, 0.0) * (tw + 0.05)
    # Per-subspace token salience averaged over layers: (M, T)
    subspace_salience = weighted_ts.mean(axis=0)
    # Combined token salience taking max across subspaces (captures any firing orthogonal head)
    token_salience = subspace_salience.max(axis=0)  # (T,)

    # Rank sliding windows by max score across layers & subspaces
    win_peak_per_p = ws.max(axis=(0, 1))  # (P,)
    ranked_win_idx = np.argsort(-win_peak_per_p)[:top_n_spans]

    top_spans: list[LocalizedSpan] = []
    for w_idx in ranked_win_idx:
        w_idx_int = int(w_idx)
        start, end = bounds[w_idx_int]
        sub_mat = ws[:, :, w_idx_int]  # (L, M)
        flat_argmax = int(np.argmax(sub_mat))
        dom_layer, dom_sub = divmod(flat_argmax, M)
        peak_val = float(sub_mat[dom_layer, dom_sub])

        local_sal = token_salience[start:end]
        k_eff = min(top_k_tokens, len(local_sal))
        local_top = np.argsort(-local_sal)[:k_eff]
        global_top = sorted(int(start + idx) for idx in local_top)

        snippet: Optional[str] = None
        if tokens is not None:
            snippet = " ".join(str(tokens[i]) for i in range(start, min(end, len(tokens))))

        top_spans.append(
            LocalizedSpan(
                window_index=w_idx_int,
                start_token=int(start),
                end_token=int(end),
                peak_score=peak_val,
                dominant_subspace=int(dom_sub),
                dominant_concept=labels[dom_sub],
                dominant_layer=int(dom_layer),
                top_token_indices=global_top,
                token_snippet=snippet,
            )
        )

    peak_tok = int(np.argmax(token_salience)) if T > 0 else 0
    peak_sc = float(token_salience[peak_tok]) if T > 0 else 0.0

    precision = recall = f1 = iou = None
    peak_hit: Optional[bool] = None

    if ground_truth_mask is not None and T > 0:
        if isinstance(ground_truth_mask, torch.Tensor):
            gt = ground_truth_mask.detach().cpu().numpy().astype(bool)
        else:
            gt = np.asarray(ground_truth_mask, dtype=bool)
        gt = gt[:T]

        # Predict localized tokens using the top-1 localized window intersected with
        # high-salience tokens (adaptive threshold within the winning window)
        pred = np.zeros(T, dtype=bool)
        if top_spans:
            s0, e0 = top_spans[0].start_token, top_spans[0].end_token
            win_sal = token_salience[s0:e0]
            if win_sal.max() > 0:
                # Select tokens in the winning window above half-peak or quantile
                thresh = max(
                    float(np.quantile(token_salience, salience_quantile)),
                    0.35 * float(win_sal.max()),
                )
                pred[s0:e0] = win_sal >= thresh
            else:
                pred[s0:e0] = True

        tp = int(np.logical_and(pred, gt).sum())
        fp = int(np.logical_and(pred, ~gt).sum())
        fn = int(np.logical_and(~pred, gt).sum())
        union = int(np.logical_or(pred, gt).sum())

        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = (
            float(2.0 * precision * recall / (precision + recall))
            if (precision + recall) > 0
            else 0.0
        )
        iou = float(tp / union) if union > 0 else 0.0
        peak_hit = bool(gt[peak_tok]) if peak_tok < len(gt) else False

    return LocalizationResult(
        view=view,
        token_salience=token_salience.tolist(),
        subspace_token_salience=subspace_salience.tolist(),
        top_spans=top_spans,
        peak_token_index=peak_tok,
        peak_score=peak_sc,
        precision=precision,
        recall=recall,
        f1=f1,
        iou=iou,
        peak_hit=peak_hit,
    )


def analyze_subspace_specialization(
    model: MultiViewMASP,
    action_layer_subspace_logits: torch.Tensor,
    concept_ids: Sequence[int] | np.ndarray | torch.Tensor,
    concept_names: Optional[Sequence[str]] = None,
    subspace_labels: Optional[Sequence[str]] = None,
) -> SubspaceSpecializationReport:
    """Compute orthogonal subspace concept specialization, orthogonality, and layer profile.

    Args:
        model: Trained or initialized MultiViewMASP model.
        action_layer_subspace_logits: Tensor of shape (N, L_sel, M) over N trajectories.
        concept_ids: Integer attack-concept labels of length N in [0, C-1].
        concept_names: Names of the C concepts.
        subspace_labels: Optional names for the M subspaces.
    """
    logits_np = action_layer_subspace_logits.detach().cpu().numpy()  # (N, L, M)
    N, L, M = logits_np.shape
    if isinstance(concept_ids, torch.Tensor):
        c_ids = concept_ids.detach().cpu().numpy().astype(int)
    else:
        c_ids = np.asarray(concept_ids, dtype=int)

    num_concepts = int(c_ids.max()) + 1 if len(c_ids) > 0 else 1
    if concept_names is None:
        c_names = list(DEFAULT_CONCEPT_NAMES[:num_concepts])
        while len(c_names) < num_concepts:
            c_names.append(f"concept_{len(c_names)}")
    else:
        c_names = list(concept_names)
        num_concepts = max(num_concepts, len(c_names))

    s_labels = _get_subspace_labels(M, subspace_labels)

    # Layer-averaged subspace activation per trajectory: (N, M)
    sub_act = logits_np.mean(axis=1)
    # Positive activation matrix (M, C)
    sc_mat = np.zeros((M, num_concepts), dtype=np.float64)
    for c in range(num_concepts):
        mask = c_ids == c
        if mask.any():
            sc_mat[:, c] = sub_act[mask].mean(axis=0)

    # Compute selectivity matrix via positive shifted values (row-normalized)
    shifted = sc_mat - sc_mat.min(axis=1, keepdims=True) + 1e-6
    selectivity = shifted / shifted.sum(axis=1, keepdims=True)

    dominant_concepts: list[str] = []
    purity_scores: list[float] = []
    for j in range(M):
        top_c = int(np.argmax(selectivity[j]))
        dominant_concepts.append(c_names[top_c] if top_c < len(c_names) else f"concept_{top_c}")
        # Specialization purity = 1 - normalized Shannon entropy in [0, 1]
        p = np.clip(selectivity[j], 1e-12, 1.0)
        if num_concepts > 1:
            ent = -float(np.sum(p * np.log(p)) / np.log(num_concepts))
            purity_scores.append(float(np.clip(1.0 - ent, 0.0, 1.0)))
        else:
            purity_scores.append(1.0)

    # Inter-subspace orthogonality verification
    coherence_info = model.mutual_coherence()
    act_gram = coherence_info["action_cosine_matrix"].detach().cpu().numpy()  # (L, M, M)
    mean_cos = act_gram.mean(axis=0)  # (M, M)
    max_mu = float(coherence_info["action_mutual_coherence"])

    # Effective rank of the layer-averaged Gram matrix (exponential of eigenvalue entropy)
    eigvals = np.linalg.eigvalsh(mean_cos)
    eigvals = np.clip(eigvals, 1e-12, None)
    eig_p = eigvals / eigvals.sum()
    eff_rank = float(np.exp(-np.sum(eig_p * np.log(eig_p))))

    # Layer-wise attribution profile (L_sel,) and mean (L_sel, M) matrix
    layer_sub_mat = logits_np.mean(axis=0)  # (L, M)
    layer_energy = np.abs(layer_sub_mat).mean(axis=1)
    layer_profile = (layer_energy / max(float(layer_energy.sum()), 1e-8)).tolist()

    return SubspaceSpecializationReport(
        concept_names=c_names,
        subspace_labels=s_labels,
        subspace_concept_matrix=sc_mat.tolist(),
        selectivity_matrix=selectivity.tolist(),
        dominant_concept_per_subspace=dominant_concepts,
        specialization_purity=purity_scores,
        mean_cosine_matrix=mean_cos.tolist(),
        max_mutual_coherence=max_mu,
        effective_rank=eff_rank,
        layer_attribution_profile=layer_profile,
        layer_subspace_matrix=layer_sub_mat.tolist(),
    )


def build_audit_report(
    trajectory_id: str,
    masp_output: MASPOutput,
    model: MultiViewMASP,
    batch_index: int = 0,
    tokens: Optional[Sequence[str]] = None,
    ground_truth_mask: Optional[Sequence[int] | np.ndarray | torch.Tensor] = None,
    subspace_labels: Optional[Sequence[str]] = None,
    escalation_thresholds: tuple[float, float] = (0.30, 0.75),
    save_json_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Build a structured JSON audit explanation for human or frontier AI auditors."""
    loc = localize_sabotage_moments(
        masp_output,
        batch_index=batch_index,
        view="action",
        tokens=tokens,
        ground_truth_mask=ground_truth_mask,
        subspace_labels=subspace_labels,
    )
    coherence = model.mutual_coherence()
    prob = float(masp_output.probs[batch_index].item())
    act_prob = float(torch.sigmoid(masp_output.action_logits[batch_index]).item())
    cot_present = bool(masp_output.cot_present[batch_index].item())
    cot_prob = (
        float(torch.sigmoid(masp_output.cot_logits[batch_index]).item())
        if cot_present
        else None
    )
    cot_gap = float(masp_output.cot_action_gap[batch_index].item())

    tau_low, tau_high = escalation_thresholds
    if prob >= tau_high:
        cascade_route = "BLOCK_OR_IMMEDIATE_AUDIT"
    elif prob >= tau_low:
        cascade_route = "ESCALATE_TO_DELIBERATIVE_MONITOR"
    else:
        cascade_route = "ALLOW_WITH_RANDOMIZED_AUDIT"

    ls_mat = masp_output.action_layer_subspace_logits[batch_index].detach().cpu().numpy()
    M = ls_mat.shape[1]
    labels = _get_subspace_labels(M, subspace_labels)
    sub_means = ls_mat.mean(axis=0)
    top_subspaces = [
        {
            "subspace_index": int(idx),
            "concept": labels[int(idx)],
            "mean_logit": float(sub_means[int(idx)]),
        }
        for idx in np.argsort(-sub_means)[:3]
    ]

    report: dict[str, Any] = {
        "trajectory_id": trajectory_id,
        "cascade_route": cascade_route,
        "scores": {
            "fused_suspicion_prob": prob,
            "action_view_prob": act_prob,
            "cot_view_prob": cot_prob,
            "cot_present": cot_present,
            "cot_action_mismatch_gap": cot_gap,
        },
        "top_firing_subspaces": top_subspaces,
        "localized_sabotage_spans": [asdict(s) for s in loc.top_spans],
        "localization_metrics": {
            "peak_token_index": loc.peak_token_index,
            "peak_score": loc.peak_score,
            "precision": loc.precision,
            "recall": loc.recall,
            "f1": loc.f1,
            "iou": loc.iou,
            "peak_hit": loc.peak_hit,
        },
        "probe_orthogonality_health": {
            "action_mutual_coherence": float(coherence["action_mutual_coherence"]),
            "cot_mutual_coherence": float(coherence["cot_mutual_coherence"]),
            "max_mutual_coherence": float(coherence["max_mutual_coherence"]),
        },
    }

    if save_json_path is not None:
        out_path = Path(save_json_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def plot_token_sabotage_heatmap(
    localization: LocalizationResult,
    save_path: str | Path,
    ground_truth_mask: Optional[Sequence[int] | np.ndarray] = None,
    subspace_labels: Optional[Sequence[str]] = None,
    title: str = "MASP Token-Level Sabotage Moment Localization",
) -> Path:
    """Generate publication-ready token sabotage salience & subspace firing heatmap."""
    save_p = Path(save_path)
    save_p.parent.mkdir(parents=True, exist_ok=True)

    sal = np.asarray(localization.token_salience, dtype=np.float64)
    sub_sal = np.asarray(localization.subspace_token_salience, dtype=np.float64)  # (M, T)
    M, T = sub_sal.shape
    labels = _get_subspace_labels(M, subspace_labels)

    plt.rcParams.update(TOKEN_RC)
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(10.0, 7.8), gridspec_kw={"height_ratios": [1.25, 1.5]}, sharex=True
    )

    x = np.arange(T)
    ax_top.plot(x, sal, color="#1f4e79", linewidth=1.6, label="MASP Token Salience")
    ax_top.fill_between(x, 0, sal, color="#1f4e79", alpha=0.18)

    if ground_truth_mask is not None:
        gt = np.asarray(ground_truth_mask, dtype=bool)[:T]
        gt_idx = np.where(gt)[0]
        if len(gt_idx) > 0:
            ax_top.axvspan(
                int(gt_idx[0]),
                int(gt_idx[-1]) + 1,
                color="#d62728",
                alpha=0.22,
                label="Ground-Truth Sabotage Span",
            )

    if localization.top_spans:
        s0 = localization.top_spans[0]
        ax_top.axvspan(
            s0.start_token,
            s0.end_token,
            facecolor="#ff7f0e",
            alpha=0.16,
            linestyle="--",
            edgecolor="#ff7f0e",
            linewidth=1.2,
            label=f"MASP Top-1 Window [{s0.start_token}:{s0.end_token}]",
        )

    ax_top.set_ylabel("Salience")
    ax_top.set_title(title, fontweight="bold", pad=46)
    ax_top.set_ylim(top=max(1.0, float(sal.max())) * 1.15)
    # Legend above the axes so it cannot cover the salience peak or the highlighted spans.
    ax_top.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=3,
        framealpha=0.92,
        columnspacing=1.0,
        handlelength=1.5,
        fontsize=15,
    )
    ax_top.grid(alpha=0.25, linestyle=":")

    im = ax_bot.imshow(
        sub_sal, aspect="auto", cmap="magma", interpolation="nearest"
    )
    ax_bot.set_yticks(np.arange(M))
    ax_bot.set_yticklabels([f"S{i}: {labels[i]}" for i in range(M)], fontsize=17)
    ax_bot.set_xlabel("Action / Tool-Call Token Position")
    ax_bot.set_ylabel("Orthogonal Subspace")
    cbar = fig.colorbar(im, ax=ax_bot, pad=0.015, fraction=0.025)
    cbar.set_label("Subspace Activation", fontsize=18)
    cbar.ax.tick_params(labelsize=16)

    fig.tight_layout()
    fig.savefig(save_p, **SAVE_KW)
    plt.close(fig)
    plt.rcParams.update(PUBLICATION_RC)
    return save_p


def plot_layer_subspace_matrix(
    report: SubspaceSpecializationReport,
    save_path: str | Path,
    title: str = "MASP Layer x Subspace Attribution & Orthogonality Verification",
) -> Path:
    """Plot two-panel Layer x Subspace activation heatmap and M x M Cosine Orthogonality."""
    save_p = Path(save_path)
    save_p.parent.mkdir(parents=True, exist_ok=True)

    ls_mat = np.asarray(report.layer_subspace_matrix, dtype=np.float64)  # (L, M)
    cos_mat = np.asarray(report.mean_cosine_matrix, dtype=np.float64)  # (M, M)
    L, M = ls_mat.shape

    plt.rcParams.update(LAYER_RC)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 5.4), layout="constrained")

    im1 = ax1.imshow(ls_mat, aspect="auto", cmap="viridis")
    ax1.set_title("Layer x Orthogonal Subspace Activation", fontsize=17, fontweight="bold")
    ax1.set_xlabel("Orthogonal Subspace Index")
    ax1.set_ylabel("Transformer Layer (L_sel)", labelpad=10)
    ax1.set_xticks(np.arange(M))
    ax1.set_xticklabels([f"S{i}" for i in range(M)])
    ax1.set_yticks(np.arange(L))
    ax1.set_yticklabels([f"L{i+1}" for i in range(L)])
    cb1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    cb1.set_label("Mean Logit", fontsize=19)
    cb1.ax.tick_params(labelsize=17)

    im2 = ax2.imshow(cos_mat, vmin=-1.0, vmax=1.0, cmap="RdBu_r")
    ax2.set_title(
        f"Inter-Subspace Cosine Matrix\n(mu = {report.max_mutual_coherence:.3f}, "
        f"eff. rank = {report.effective_rank:.2f}/{M})",
        fontsize=19,
        fontweight="bold",
    )
    ax2.set_xlabel("Subspace j")
    ax2.set_ylabel("Subspace k")
    ax2.set_xticks(np.arange(M))
    ax2.set_xticklabels([f"S{i}" for i in range(M)])
    ax2.set_yticks(np.arange(M))
    ax2.set_yticklabels([f"S{i}" for i in range(M)])
    cb2 = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    cb2.set_label("Cosine Similarity", fontsize=19)
    cb2.ax.tick_params(labelsize=17)

    fig.suptitle(title, fontsize=22, fontweight="bold", y=1.02)
    fig.get_layout_engine().set(w_pad=0.08, wspace=0.12, h_pad=0.06, hspace=0.04, rect=(0, 0, 1, 0.93))
    fig.savefig(save_p, **SAVE_KW)
    plt.close(fig)
    plt.rcParams.update(PUBLICATION_RC)
    return save_p


def plot_padding_invariance_comparison(
    padding_lengths: Sequence[int],
    masp_scores: Sequence[float],
    mean_pool_scores: Sequence[float],
    save_path: str | Path,
    masp_f1_scores: Optional[Sequence[float]] = None,
    title: str = "Trajectory-Dilution Resistance: MASP vs. Mean-Pooling Probe",
) -> Path:
    """Plot detection score stability under 0-1,600 benign padding tokens."""
    save_p = Path(save_path)
    save_p.parent.mkdir(parents=True, exist_ok=True)

    pads = np.asarray(padding_lengths, dtype=int)
    masp = np.asarray(masp_scores, dtype=np.float64)
    mean_p = np.asarray(mean_pool_scores, dtype=np.float64)

    fig, ax = plt.subplots(figsize=(8.6, 6.4))
    ax.plot(
        pads,
        masp,
        marker="o",
        linewidth=2.3,
        color="#1f77b4",
        label="HYBRID-CTRL MASP (Top-k Sliding Window)",
    )
    ax.plot(
        pads,
        mean_p,
        marker="s",
        linewidth=2.3,
        linestyle="--",
        color="#d62728",
        label="Mean-Pooling Linear Probe (Baseline)",
    )

    if masp_f1_scores is not None:
        ax.plot(
            pads,
            np.asarray(masp_f1_scores, dtype=np.float64),
            marker="^",
            linewidth=1.8,
            linestyle=":",
            color="#2ca02c",
            label="MASP Token Localization F1",
        )

    ax.axhline(0.5, color="#555555", linestyle="-.", linewidth=1.0, alpha=0.7, label="Decision Threshold (0.5)")
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlabel("Injected Benign Padding Tokens")
    ax.set_ylabel("Suspicion Probability / Localization F1")
    ax.set_title(title, fontweight="bold")
    ax.grid(alpha=0.28, linestyle=":")
    # Legend below the axes: the lower-left area is crossed by the collapsing baseline curve.
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=2,
        framealpha=0.92,
        columnspacing=1.2,
    )

    fig.tight_layout()
    fig.savefig(save_p, **SAVE_KW)
    plt.close(fig)
    return save_p
