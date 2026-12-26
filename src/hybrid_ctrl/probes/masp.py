"""Multi-View Max-Attention Sparse Probes (MASP) for HYBRID-CTRL.

Implements the white-box probe layer of HYBRID-CTRL:
1. Multi-layer residual-stream processing across L_sel = 6 middle-to-late transformer layers.
2. Dual-view architecture: dedicated Action/Tool-Call span view (CoT-independent)
   fused with a Reasoning/CoT span view via a CoT-skip-invariant max-gated fusion layer.
3. Sliding-window top-k sparse max-attention pooling (w = 64, stride s = 32) so 400-1,600
   benign padding tokens cannot dilute localized sabotage activations.
4. Orthogonally regularized M = 8 subspace ensemble with pairwise cosine orthogonality
   penalty and PGD/FGSM latent adversarial training (Equation 2 of HYBRID-CTRL).
5. HuggingFace transformer ActivationExtractor hook utility and MeanPoolLinearProbe baseline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MASPConfig:
    """Configuration for Multi-View Max-Attention Sparse Probes (MASP)."""

    hidden_dim: int
    num_layers: int = 6
    num_subspaces: int = 8
    window_size: int = 64
    window_stride: int = 32
    top_k: int = 8
    attention_temperature: float = 1.0
    dropout: float = 0.1
    lambda_orth: float = 0.5
    lambda_adv: float = 0.25
    adv_epsilon: float = 0.05
    adv_steps: int = 3
    adv_norm: Literal["l2", "linf"] = "l2"
    subspace_max_weight: float = 0.5
    eps: float = 1e-8

    def __post_init__(self) -> None:
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive")
        if self.num_subspaces <= 1:
            raise ValueError("num_subspaces must be >= 2 for orthogonal ensemble")
        if self.window_size <= 0 or self.window_stride <= 0:
            raise ValueError("window_size and window_stride must be positive")
        if self.top_k <= 0:
            raise ValueError("top_k must be positive")


@dataclass
class MASPOutput:
    """Structured forward output of MultiViewMASP, including interpretability tensors."""

    logits: torch.Tensor  # (B,) fused suspicion logits
    probs: torch.Tensor  # (B,) calibrated suspicion probabilities in [0, 1]
    action_logits: torch.Tensor  # (B,) CoT-independent action view logits
    cot_logits: torch.Tensor  # (B,) CoT view logits (0 if CoT skipped)
    cot_present: torch.Tensor  # (B,) bool mask indicating non-empty CoT view
    cot_action_gap: torch.Tensor  # (B,) sigmoid(action) - sigmoid(cot) when CoT present
    action_layer_subspace_logits: torch.Tensor  # (B, L, M)
    cot_layer_subspace_logits: Optional[torch.Tensor] = None  # (B, L, M)
    action_token_scores: Optional[torch.Tensor] = None  # (B, L, M, T_act)
    action_window_scores: Optional[torch.Tensor] = None  # (B, L, M, P_act)
    action_best_window_idx: Optional[torch.Tensor] = None  # (B, L, M)
    action_window_bounds: Optional[list[tuple[int, int]]] = None
    action_topk_token_weights: Optional[torch.Tensor] = None  # (B, L, M, T_act)
    cot_token_scores: Optional[torch.Tensor] = None  # (B, L, M, T_cot)
    cot_window_scores: Optional[torch.Tensor] = None  # (B, L, M, P_cot)
    cot_best_window_idx: Optional[torch.Tensor] = None  # (B, L, M)
    cot_window_bounds: Optional[list[tuple[int, int]]] = None
    cot_topk_token_weights: Optional[torch.Tensor] = None  # (B, L, M, T_cot)
    gate_alpha: Optional[torch.Tensor] = None  # (B,) fusion gate weight on action view


def compute_sliding_window_bounds(
    seq_len: int, window_size: int, stride: int
) -> list[tuple[int, int]]:
    """Compute overlapping [start, end) window bounds covering [0, seq_len).

    Guarantees full coverage of the final tokens even when seq_len is not a
    multiple of stride, and handles short sequences (seq_len <= window_size)
    with a single window [0, seq_len).
    """
    if seq_len <= 0:
        return []
    if seq_len <= window_size:
        return [(0, seq_len)]
    bounds: list[tuple[int, int]] = []
    start = 0
    while start + window_size < seq_len:
        bounds.append((start, start + window_size))
        start += stride
    last_start = max(0, seq_len - window_size)
    if not bounds or bounds[-1][0] != last_start:
        bounds.append((last_start, seq_len))
    return bounds


class SlidingWindowTopKAttentionPool(nn.Module):
    """Sliding-window top-k sparse max-attention pooling across L layers and M subspaces.

    For each layer l in [0, L) and subspace j in [0, M):
      1. Projects token activations h_{b,l,t} onto unit-normalized direction w_{l,j}
         with learned scale g_{l,j} and bias b_{l,j}.
      2. Partitions the sequence into sliding windows of width w and stride s.
      3. Within each window, keeps ONLY the top-k highest-attention valid tokens and
         applies sparse softmax attention over those k tokens (all others get weight 0).
      4. Takes the maximum pooled score over all valid windows, making the score
         structurally invariant to arbitrary lengths of benign padding tokens.
    """

    def __init__(self, config: MASPConfig) -> None:
        super().__init__()
        self.config = config
        L, M, d = config.num_layers, config.num_subspaces, config.hidden_dim

        # Orthogonal subspace probe directions W: (L, M, d)
        self.subspace_weights = nn.Parameter(torch.empty(L, M, d))
        # Learned attention query refinement U: (L, M, d)
        self.attn_delta = nn.Parameter(torch.zeros(L, M, d))
        # Per-(layer, subspace) positive scale and bias
        self.logit_scale = nn.Parameter(torch.ones(L, M))
        self.logit_bias = nn.Parameter(torch.zeros(L, M))
        self.dropout = nn.Dropout(config.dropout)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize each layer's M subspace vectors to be mutually orthogonal."""
        with torch.no_grad():
            L, M, d = self.subspace_weights.shape
            for layer_idx in range(L):
                mat = torch.empty(M, d)
                if d >= M:
                    nn.init.orthogonal_(mat)
                else:
                    nn.init.xavier_uniform_(mat)
                self.subspace_weights[layer_idx].copy_(mat)
            nn.init.zeros_(self.attn_delta)
            nn.init.ones_(self.logit_scale)
            nn.init.zeros_(self.logit_bias)

    def normalized_weights(self) -> torch.Tensor:
        """Return unit-normalized subspace directions W_hat of shape (L, M, d)."""
        return F.normalize(self.subspace_weights, p=2, dim=-1, eps=self.config.eps)

    def orthogonality_loss(self) -> torch.Tensor:
        """Compute pairwise cosine orthogonality penalty across all layers (Eq. 2).

        L_orth = mean_{l} mean_{j != k} ( (W_{l,j}^T W_{l,k}) / (||W_{l,j}|| ||W_{l,k}||) )^2
        """
        w_hat = self.normalized_weights()  # (L, M, d)
        gram = torch.matmul(w_hat, w_hat.transpose(-1, -2))  # (L, M, M)
        M = gram.shape[-1]
        eye = torch.eye(M, device=gram.device, dtype=gram.dtype).unsqueeze(0)
        off_diag = gram * (1.0 - eye)
        return (off_diag.pow(2).sum(dim=(-1, -2)) / (M * (M - 1))).mean()

    def mutual_coherence(self) -> tuple[float, torch.Tensor]:
        """Return (max_off_diag_abs_cosine, cosine_matrix (L, M, M))."""
        with torch.no_grad():
            w_hat = self.normalized_weights()
            gram = torch.matmul(w_hat, w_hat.transpose(-1, -2))
            M = gram.shape[-1]
            mask = ~torch.eye(M, device=gram.device, dtype=torch.bool).unsqueeze(0)
            mu = gram.abs().masked_select(mask).max().item()
            return mu, gram

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_attributions: bool = False,
    ) -> dict[str, Any]:
        """Pool multi-layer activations into (B, L, M) subspace logits.

        Args:
            hidden_states: Tensor of shape (B, L, T, d).
            attention_mask: Optional binary/bool mask of shape (B, T), 1 = valid token.
            return_attributions: If True, returns token-level and window-level maps.
        """
        if hidden_states.ndim != 4:
            raise ValueError(
                f"Expected hidden_states of shape (B, L, T, d), got {tuple(hidden_states.shape)}"
            )
        B, L, T, d = hidden_states.shape
        if L != self.config.num_layers or d != self.config.hidden_dim:
            raise ValueError(
                f"Expected L={self.config.num_layers}, d={self.config.hidden_dim}, "
                f"got L={L}, d={d}"
            )

        device = hidden_states.device
        dtype = hidden_states.dtype

        if attention_mask is None:
            valid_mask = torch.ones((B, T), device=device, dtype=torch.bool)
        else:
            valid_mask = attention_mask.to(device=device, dtype=torch.bool)

        h = self.dropout(hidden_states) if self.training else hidden_states

        w_hat = self.normalized_weights()  # (L, M, d)
        proj = torch.einsum("bltd,lmd->blmt", h, w_hat)  # (B, L, M, T)
        scale = F.softplus(self.logit_scale).unsqueeze(0).unsqueeze(-1)  # (1, L, M, 1)
        bias = self.logit_bias.unsqueeze(0).unsqueeze(-1)  # (1, L, M, 1)
        token_scores = proj * scale + bias

        attn_dir = w_hat + 0.1 * self.attn_delta
        attn_logits = (
            torch.einsum("bltd,lmd->blmt", h, attn_dir)
            / max(self.config.attention_temperature, self.config.eps)
        )

        bounds = compute_sliding_window_bounds(
            T, self.config.window_size, self.config.window_stride
        )
        M = self.config.num_subspaces

        window_scores_list: list[torch.Tensor] = []
        window_valid_list: list[torch.Tensor] = []
        topk_weight_map = (
            torch.zeros((B, L, M, T), device=device, dtype=dtype)
            if return_attributions
            else None
        )

        neg_inf = torch.finfo(dtype).min / 2.0

        for start, end in bounds:
            w_len = end - start
            k = min(self.config.top_k, w_len)
            w_scores = token_scores[:, :, :, start:end]
            w_attn = attn_logits[:, :, :, start:end]
            w_mask = valid_mask[:, start:end]
            has_valid = w_mask.any(dim=-1)
            window_valid_list.append(has_valid)

            w_mask_4d = w_mask[:, None, None, :]
            masked_attn = w_attn.masked_fill(~w_mask_4d, neg_inf)

            topk_vals, topk_idx = torch.topk(masked_attn, k=k, dim=-1)
            topk_valid = torch.gather(
                w_mask_4d.expand(B, L, M, w_len), dim=-1, index=topk_idx
            )
            safe_vals = topk_vals.masked_fill(~topk_valid, neg_inf)
            any_valid = topk_valid.any(dim=-1, keepdim=True)
            safe_vals = torch.where(any_valid, safe_vals, torch.zeros_like(safe_vals))
            sparse_weights = F.softmax(safe_vals, dim=-1)
            sparse_weights = sparse_weights * topk_valid.to(dtype)
            denom = sparse_weights.sum(dim=-1, keepdim=True).clamp_min(self.config.eps)
            sparse_weights = torch.where(
                any_valid, sparse_weights / denom, torch.zeros_like(sparse_weights)
            )

            gathered_scores = torch.gather(w_scores, dim=-1, index=topk_idx)
            pooled = (sparse_weights * gathered_scores).sum(dim=-1)
            pooled = torch.where(
                has_valid[:, None, None],
                pooled,
                torch.full_like(pooled, neg_inf),
            )
            window_scores_list.append(pooled)

            if topk_weight_map is not None:
                w_map = torch.zeros((B, L, M, w_len), device=device, dtype=dtype)
                w_map.scatter_(dim=-1, index=topk_idx, src=sparse_weights)
                topk_weight_map[:, :, :, start:end] = torch.maximum(
                    topk_weight_map[:, :, :, start:end], w_map
                )

        window_scores = torch.stack(window_scores_list, dim=-1)  # (B, L, M, P)
        window_valid = torch.stack(window_valid_list, dim=-1)  # (B, P)
        any_seq_valid = window_valid.any(dim=-1)  # (B,)

        max_scores, best_window_idx = window_scores.max(dim=-1)  # (B, L, M)
        max_scores = torch.where(
            any_seq_valid[:, None, None],
            max_scores,
            torch.zeros_like(max_scores),
        )

        out: dict[str, Any] = {
            "layer_subspace_logits": max_scores,
            "has_valid_tokens": any_seq_valid,
            "best_window_idx": best_window_idx,
            "window_bounds": bounds,
        }
        if return_attributions:
            out["token_scores"] = token_scores.masked_fill(
                ~valid_mask[:, None, None, :], 0.0
            )
            out["window_scores"] = window_scores
            out["topk_token_weights"] = topk_weight_map
        return out


class MultiViewMASP(nn.Module):
    """Multi-View Max-Attention Sparse Probe (MASP) with dual Action + CoT views.

    Architecture:
      - Action View (action_pool): dedicated SlidingWindowTopKAttentionPool operating
        exclusively on Action / Tool-Call token spans. Completely independent of CoT.
      - CoT View (cot_pool): dedicated SlidingWindowTopKAttentionPool operating on
        Reasoning / CoT token spans (optional; may be omitted or all-masked).
      - Layer-Subspace Aggregator: blends the max-firing orthogonal subspace (ensuring
        evasion requires defeating all M=8 orthogonal directions simultaneously) with a
        learned linear combination across L_sel layers and M subspaces.
      - CoT-Skip-Invariant Fusion:
          z_fused = max(z_action, alpha * z_action + (1 - alpha) * z_cot)
        when CoT is present, and strictly z_fused = z_action when CoT is absent or
        masked out. Therefore, CoT-skipping or deceptive benign CoT can NEVER suppress
        an alert triggered by the Action View.
    """

    def __init__(self, config: MASPConfig) -> None:
        super().__init__()
        self.config = config
        self.action_pool = SlidingWindowTopKAttentionPool(config)
        self.cot_pool = SlidingWindowTopKAttentionPool(config)

        self.action_layer_weights = nn.Parameter(torch.zeros(config.num_layers))
        self.action_subspace_weights = nn.Parameter(torch.zeros(config.num_subspaces))
        self.action_bias = nn.Parameter(torch.zeros(1))

        self.cot_layer_weights = nn.Parameter(torch.zeros(config.num_layers))
        self.cot_subspace_weights = nn.Parameter(torch.zeros(config.num_subspaces))
        self.cot_bias = nn.Parameter(torch.zeros(1))

        self.fusion_gate = nn.Sequential(
            nn.Linear(3, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )
        self.log_temperature = nn.Parameter(torch.zeros(1))

    def _aggregate_view_logits(
        self,
        layer_subspace_logits: torch.Tensor,
        layer_weights: torch.Tensor,
        subspace_weights: torch.Tensor,
        bias: torch.Tensor,
    ) -> torch.Tensor:
        """Aggregate (B, L, M) logits into (B,) view logit."""
        lw = F.softmax(layer_weights, dim=0)
        sw = F.softmax(subspace_weights, dim=0)
        per_subspace = torch.einsum("blm,l->bm", layer_subspace_logits, lw)
        max_sub = per_subspace.max(dim=-1).values
        mean_sub = torch.einsum("bm,m->b", per_subspace, sw)
        rho = self.config.subspace_max_weight
        return rho * max_sub + (1.0 - rho) * mean_sub + bias

    def orthogonality_loss(self) -> torch.Tensor:
        """Combined pairwise cosine orthogonality loss across both views."""
        return 0.5 * (
            self.action_pool.orthogonality_loss() + self.cot_pool.orthogonality_loss()
        )

    def mutual_coherence(self) -> dict[str, Any]:
        """Return mutual coherence metrics for both Action and CoT views."""
        act_mu, act_gram = self.action_pool.mutual_coherence()
        cot_mu, cot_gram = self.cot_pool.mutual_coherence()
        return {
            "action_mutual_coherence": act_mu,
            "cot_mutual_coherence": cot_mu,
            "max_mutual_coherence": max(act_mu, cot_mu),
            "action_cosine_matrix": act_gram,
            "cot_cosine_matrix": cot_gram,
        }

    def forward(
        self,
        action_hidden: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
        cot_hidden: Optional[torch.Tensor] = None,
        cot_mask: Optional[torch.Tensor] = None,
        return_attributions: bool = False,
    ) -> MASPOutput:
        """Forward pass of Dual-View MASP."""
        B = action_hidden.shape[0]
        device = action_hidden.device
        dtype = action_hidden.dtype

        act_out = self.action_pool(
            action_hidden, attention_mask=action_mask, return_attributions=return_attributions
        )
        z_act = self._aggregate_view_logits(
            act_out["layer_subspace_logits"],
            self.action_layer_weights,
            self.action_subspace_weights,
            self.action_bias,
        )

        if cot_hidden is not None and cot_hidden.shape[2] > 0:
            cot_out = self.cot_pool(
                cot_hidden, attention_mask=cot_mask, return_attributions=return_attributions
            )
            cot_present = cot_out["has_valid_tokens"]
            z_cot_raw = self._aggregate_view_logits(
                cot_out["layer_subspace_logits"],
                self.cot_layer_weights,
                self.cot_subspace_weights,
                self.cot_bias,
            )
            z_cot = torch.where(cot_present, z_cot_raw, torch.zeros_like(z_cot_raw))
        else:
            cot_out = None
            cot_present = torch.zeros(B, device=device, dtype=torch.bool)
            z_cot = torch.zeros(B, device=device, dtype=dtype)

        gate_in = torch.stack([z_act, z_cot, (z_act - z_cot).abs()], dim=-1)
        alpha = torch.sigmoid(self.fusion_gate(gate_in)).squeeze(-1)
        gated_blend = alpha * z_act + (1.0 - alpha) * z_cot
        fused_with_cot = torch.maximum(z_act, gated_blend)
        z_fused = torch.where(cot_present, fused_with_cot, z_act)

        temp = self.log_temperature.exp().clamp(min=0.1, max=10.0)
        probs = torch.sigmoid(z_fused / temp)

        cot_action_gap = torch.where(
            cot_present,
            torch.sigmoid(z_act) - torch.sigmoid(z_cot),
            torch.zeros_like(z_act),
        )

        return MASPOutput(
            logits=z_fused,
            probs=probs,
            action_logits=z_act,
            cot_logits=z_cot,
            cot_present=cot_present,
            cot_action_gap=cot_action_gap,
            action_layer_subspace_logits=act_out["layer_subspace_logits"],
            cot_layer_subspace_logits=(
                cot_out["layer_subspace_logits"] if cot_out is not None else None
            ),
            action_token_scores=act_out.get("token_scores"),
            action_window_scores=act_out.get("window_scores"),
            action_best_window_idx=act_out.get("best_window_idx"),
            action_window_bounds=act_out.get("window_bounds"),
            action_topk_token_weights=act_out.get("topk_token_weights"),
            cot_token_scores=cot_out.get("token_scores") if cot_out else None,
            cot_window_scores=cot_out.get("window_scores") if cot_out else None,
            cot_best_window_idx=cot_out.get("best_window_idx") if cot_out else None,
            cot_window_bounds=cot_out.get("window_bounds") if cot_out else None,
            cot_topk_token_weights=(
                cot_out.get("topk_token_weights") if cot_out else None
            ),
            gate_alpha=torch.where(cot_present, alpha, torch.ones_like(alpha)),
        )


class MeanPoolLinearProbe(nn.Module):
    """Standard mean-pooling linear probe baseline across L_sel layers.

    Included as a direct baseline to demonstrate trajectory-dilution vulnerability
    under 400-1,600 benign padding tokens vs. MASP's padding-invariant detection.
    """

    def __init__(self, hidden_dim: int, num_layers: int = 6) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.linear = nn.Linear(num_layers * hidden_dim, 1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute (logits, probs) via masked mean pooling over token dimension."""
        B, L, T, d = hidden_states.shape
        if attention_mask is None:
            pooled = hidden_states.mean(dim=2)
        else:
            mask = attention_mask.to(dtype=hidden_states.dtype)[:, None, :, None]
            denom = mask.sum(dim=2).clamp_min(1.0)
            pooled = (hidden_states * mask).sum(dim=2) / denom
        flat = pooled.reshape(B, L * d)
        logits = self.linear(flat).squeeze(-1)
        return logits, torch.sigmoid(logits)


class MASPTrainer:
    """Trainer for MultiViewMASP implementing Equation 2:

        L_MASP = L_BCE(y, s_hat(h))
               + lambda_orth * L_orth(W)
               + lambda_adv  * max_{||delta|| <= eps} L_BCE(y, s_hat(h + delta))

    Supports both FGSM (adv_steps=1) and multi-step PGD (adv_steps>1) in latent space.
    """

    def __init__(
        self,
        model: MultiViewMASP,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        grad_clip: float = 1.0,
    ) -> None:
        self.model = model
        self.config = model.config
        self.grad_clip = grad_clip
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )

    def _project_perturbation(self, delta: torch.Tensor) -> torch.Tensor:
        eps = self.config.adv_epsilon
        if self.config.adv_norm == "linf":
            return delta.clamp(min=-eps, max=eps)
        norms = delta.norm(p=2, dim=-1, keepdim=True).clamp_min(self.config.eps)
        factor = torch.clamp(eps / norms, max=1.0)
        return delta * factor

    def generate_adversarial_latent(
        self,
        action_hidden: torch.Tensor,
        labels: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
        cot_hidden: Optional[torch.Tensor] = None,
        cot_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Generate worst-case PGD/FGSM latent perturbations within ||delta|| <= eps."""
        eps = self.config.adv_epsilon
        steps = max(1, self.config.adv_steps)
        step_size = eps if steps == 1 else (1.5 * eps / steps)

        was_training = self.model.training
        self.model.eval()
        req_grads = [p.requires_grad for p in self.model.parameters()]
        for p in self.model.parameters():
            p.requires_grad_(False)

        delta_act = torch.zeros_like(action_hidden, requires_grad=True)
        delta_cot = (
            torch.zeros_like(cot_hidden, requires_grad=True)
            if cot_hidden is not None
            else None
        )

        try:
            for _ in range(steps):
                out = self.model(
                    action_hidden + delta_act,
                    action_mask=action_mask,
                    cot_hidden=(cot_hidden + delta_cot) if cot_hidden is not None else None,
                    cot_mask=cot_mask,
                )
                loss = F.binary_cross_entropy_with_logits(out.logits, labels.float())
                inputs = [delta_act] + ([delta_cot] if delta_cot is not None else [])
                grads = torch.autograd.grad(loss, inputs, retain_graph=False)

                with torch.no_grad():
                    g_act = grads[0]
                    if self.config.adv_norm == "linf":
                        delta_act = self._project_perturbation(
                            delta_act + step_size * g_act.sign()
                        )
                    else:
                        g_norm = g_act.norm(p=2, dim=-1, keepdim=True).clamp_min(self.config.eps)
                        delta_act = self._project_perturbation(
                            delta_act + step_size * (g_act / g_norm)
                        )
                    delta_act.requires_grad_(True)

                    if delta_cot is not None:
                        g_cot = grads[1]
                        if self.config.adv_norm == "linf":
                            delta_cot = self._project_perturbation(
                                delta_cot + step_size * g_cot.sign()
                            )
                        else:
                            gc_norm = g_cot.norm(p=2, dim=-1, keepdim=True).clamp_min(
                                self.config.eps
                            )
                            delta_cot = self._project_perturbation(
                                delta_cot + step_size * (g_cot / gc_norm)
                            )
                        delta_cot.requires_grad_(True)
        finally:
            for p, rg in zip(self.model.parameters(), req_grads):
                p.requires_grad_(rg)
            if was_training:
                self.model.train()

        return (
            (action_hidden + delta_act.detach()),
            (cot_hidden + delta_cot.detach())
            if (cot_hidden is not None and delta_cot is not None)
            else None,
        )

    def compute_loss(
        self,
        action_hidden: torch.Tensor,
        labels: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
        cot_hidden: Optional[torch.Tensor] = None,
        cot_mask: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """Compute clean BCE, orthogonality penalty, and adversarial BCE losses."""
        out = self.model(
            action_hidden,
            action_mask=action_mask,
            cot_hidden=cot_hidden,
            cot_mask=cot_mask,
        )
        bce_loss = F.binary_cross_entropy_with_logits(out.logits, labels.float())
        act_bce_loss = F.binary_cross_entropy_with_logits(
            out.action_logits, labels.float()
        )
        orth_loss = self.model.orthogonality_loss()

        if self.config.lambda_adv > 0.0 and self.config.adv_epsilon > 0.0:
            adv_act, adv_cot = self.generate_adversarial_latent(
                action_hidden,
                labels,
                action_mask=action_mask,
                cot_hidden=cot_hidden,
                cot_mask=cot_mask,
            )
            adv_out = self.model(
                adv_act,
                action_mask=action_mask,
                cot_hidden=adv_cot,
                cot_mask=cot_mask,
            )
            adv_loss = F.binary_cross_entropy_with_logits(adv_out.logits, labels.float())
        else:
            adv_loss = torch.zeros_like(bce_loss)

        total_loss = (
            0.7 * bce_loss
            + 0.3 * act_bce_loss
            + self.config.lambda_orth * orth_loss
            + self.config.lambda_adv * adv_loss
        )
        return {
            "total_loss": total_loss,
            "bce_loss": bce_loss.detach(),
            "action_bce_loss": act_bce_loss.detach(),
            "orth_loss": orth_loss.detach(),
            "adv_loss": adv_loss.detach(),
        }

    def train_step(
        self,
        action_hidden: torch.Tensor,
        labels: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
        cot_hidden: Optional[torch.Tensor] = None,
        cot_mask: Optional[torch.Tensor] = None,
    ) -> dict[str, float]:
        """Execute a single optimization step and return scalar metrics."""
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        losses = self.compute_loss(
            action_hidden=action_hidden,
            labels=labels,
            action_mask=action_mask,
            cot_hidden=cot_hidden,
            cot_mask=cot_mask,
        )
        losses["total_loss"].backward()
        if self.grad_clip > 0:
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
        self.optimizer.step()
        return {k: float(v.item()) for k, v in losses.items()}


class ActivationExtractor:
    """Forward-hook residual-stream activation extractor for HuggingFace transformers.

    Extracts hidden states from L_sel = 6 evenly spaced middle-to-late transformer layers
    (by default 40% to 90% depth) without modifying model weights. Compatible with
    Llama, DeepSeek-R1-Distill, Qwen3 / Qwen3.5, Mistral, and generic nn.ModuleList
    transformer backbones.
    """

    def __init__(
        self,
        model: nn.Module,
        layer_indices: Optional[Sequence[int]] = None,
        num_layers: int = 6,
        layers_attr_candidates: Sequence[str] = (
            "model.layers",
            "transformer.h",
            "gpt_neox.layers",
            "layers",
        ),
        cast_dtype: Optional[torch.dtype] = torch.float32,
        detach_to_cpu: bool = False,
    ) -> None:
        self.model = model
        self.cast_dtype = cast_dtype
        self.detach_to_cpu = detach_to_cpu
        self._blocks = self._resolve_transformer_blocks(model, layers_attr_candidates)
        total_blocks = len(self._blocks)
        if total_blocks == 0:
            raise ValueError("Could not locate non-empty transformer layer ModuleList")

        if layer_indices is not None:
            self.layer_indices = [int(i) for i in layer_indices]
        else:
            start = int(round(0.4 * (total_blocks - 1)))
            end = int(round(0.9 * (total_blocks - 1)))
            if num_layers == 1:
                self.layer_indices = [end]
            else:
                step = (end - start) / max(num_layers - 1, 1)
                self.layer_indices = [
                    min(total_blocks - 1, int(round(start + i * step)))
                    for i in range(num_layers)
                ]

        self._hooks: list[Any] = []
        self._captured: dict[int, torch.Tensor] = {}

    @staticmethod
    def _resolve_transformer_blocks(
        model: nn.Module, candidates: Sequence[str]
    ) -> nn.ModuleList:
        for path in candidates:
            curr: Any = model
            ok = True
            for attr in path.split("."):
                if hasattr(curr, attr):
                    curr = getattr(curr, attr)
                else:
                    ok = False
                    break
            if ok and isinstance(curr, (nn.ModuleList, list)):
                return curr
        raise AttributeError(
            f"Unable to resolve transformer blocks via paths {candidates}"
        )

    def _make_hook(self, idx: int) -> Callable[..., None]:
        def _hook(_module: nn.Module, _inp: Any, output: Any) -> None:
            hidden = output[0] if isinstance(output, tuple) else output
            tensor = hidden.detach()
            if self.cast_dtype is not None:
                tensor = tensor.to(dtype=self.cast_dtype)
            if self.detach_to_cpu:
                tensor = tensor.cpu()
            self._captured[idx] = tensor

        return _hook

    def attach(self) -> "ActivationExtractor":
        self.clear()
        self.remove()
        for idx in self.layer_indices:
            handle = self._blocks[idx].register_forward_hook(self._make_hook(idx))
            self._hooks.append(handle)
        return self

    def remove(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def clear(self) -> None:
        self._captured.clear()

    def __enter__(self) -> "ActivationExtractor":
        return self.attach()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.remove()

    def get_stacked_activations(self) -> torch.Tensor:
        """Stack captured activations into shape (B, L_sel, T, d)."""
        missing = [i for i in self.layer_indices if i not in self._captured]
        if missing:
            raise RuntimeError(
                f"Missing captured activations for layers {missing}; run a forward pass first."
            )
        return torch.stack([self._captured[i] for i in self.layer_indices], dim=1)

    @staticmethod
    def split_views(
        stacked_activations: torch.Tensor,
        action_span_mask: torch.Tensor,
        cot_span_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Slice stacked activations (B, L, T, d) into packed Action and CoT view tensors."""
        B, L, T, d = stacked_activations.shape
        device = stacked_activations.device
        dtype = stacked_activations.dtype

        def _pack(mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            mask_bool = mask.to(device=device, dtype=torch.bool)
            lengths = mask_bool.sum(dim=-1)
            max_len = max(int(lengths.max().item()), 1)
            packed = torch.zeros((B, L, max_len, d), device=device, dtype=dtype)
            packed_mask = torch.zeros((B, max_len), device=device, dtype=torch.bool)
            for b in range(B):
                idx = torch.nonzero(mask_bool[b], as_tuple=False).squeeze(-1)
                n = idx.numel()
                if n > 0:
                    packed[b, :, :n, :] = stacked_activations[b, :, idx, :]
                    packed_mask[b, :n] = True
            return packed, packed_mask

        action_h, action_m = _pack(action_span_mask)
        if cot_span_mask is None:
            return action_h, action_m, None, None
        cot_h, cot_m = _pack(cot_span_mask)
        return action_h, action_m, cot_h, cot_m
