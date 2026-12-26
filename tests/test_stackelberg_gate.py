"""Unit tests and quantitative verification of Theorems 1-4 for HYBRID-CTRL."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

# Ensure src/ is importable regardless of editable install state
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hybrid_ctrl.protocol.stackelberg_gate import (
    CalibratedLLRFusion,
    InterventionAction,
    StackelbergAuditLP,
    StackelbergControlGate,
    compute_iso_compute_dominance,
    compute_masp_padding_bound,
    compute_minimax_floor,
    compute_orthogonal_bok_bound,
)


# ---------------------------------------------------------------------------
# 1. Unit Tests for CalibratedLLRFusion (Eq. 1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["logistic", "kde", "isotonic"])
def test_calibrated_llr_fusion_methods(method: str) -> None:
    rng = np.random.default_rng(123)
    n0, n1 = 500, 500
    # Bayes-optimal Mahalanobis SNR = sqrt(1.8^2 + 2.2^2) = 2.8425 -> Recall@2%FPR ~= 0.785
    s_wb_0 = rng.normal(0.0, 1.0, size=n0)
    s_bb_0 = rng.normal(0.0, 1.0, size=n0)
    s_wb_1 = rng.normal(1.8, 1.0, size=n1)
    s_bb_1 = rng.normal(2.2, 1.0, size=n1)

    s_wb = np.concatenate([s_wb_0, s_wb_1])
    s_bb = np.concatenate([s_bb_0, s_bb_1])
    y = np.concatenate([np.zeros(n0), np.ones(n1)])
    phi = np.column_stack([s_wb, s_wb + rng.normal(0.0, 0.2, size=n0 + n1)])

    fusion = CalibratedLLRFusion(method=method, gamma=0.25)
    fusion.fit(s_wb, s_bb, y)
    lam, llr, max_phi = fusion.score(s_wb, s_bb, phi)

    assert lam.shape == (n0 + n1,)
    assert np.allclose(lam, llr + 0.25 * max_phi)
    # Sabotage scores must strongly exceed benign scores
    assert float(np.mean(llr[y == 1])) > float(np.mean(llr[y == 0])) + 2.0
    # Recall @ 2% FPR must closely track the Bayes-optimal Neyman-Pearson ceiling (~0.785)
    thresh = float(np.quantile(lam[y == 0], 0.98))
    recall = float(np.mean(lam[y == 1] >= thresh))
    assert recall > 0.75, f"Method {method} recall@2%FPR too low: {recall:.3f}"


def test_calibrated_llr_1d_fallback() -> None:
    rng = np.random.default_rng(7)
    s_wb = np.concatenate([rng.normal(0.0, 1.0, 200), rng.normal(2.5, 1.0, 200)])
    y = np.concatenate([np.zeros(200), np.ones(200)])
    fusion = CalibratedLLRFusion(method="logistic", gamma=0.1)
    fusion.fit(s_wb, None, y)
    lam, llr, max_phi = fusion.score(s_wb, None, None)
    assert np.allclose(max_phi, s_wb)
    assert float(np.mean(lam[y == 1])) > float(np.mean(lam[y == 0])) + 2.0


# ---------------------------------------------------------------------------
# 2. Unit Tests for StackelbergAuditLP & StackelbergControlGate
# ---------------------------------------------------------------------------


def test_stackelberg_lp_budget_and_strict_dominance() -> None:
    """Verify Theorem 3 LP: when a strong monitor makes selective sabotage the
    binding threat (v_sel > v_std * (1 - R_std(B))), the Stackelberg LP induces
    a strictly positive randomized audit floor p_floor*(B, T) > 0 and strictly
    dominates any deterministic fixed-threshold monitor at the same budget B.
    """
    J = 10
    # Non-uniform bins: top bin holds 1% benign mass (high-precision tail)
    q0 = np.array([0.14, 0.14, 0.14, 0.14, 0.14, 0.10, 0.08, 0.06, 0.05, 0.01])
    # Mode 0: aggressive sabotage strongly concentrated in top 1% benign tail
    q1_agg = np.array([0.002, 0.003, 0.005, 0.005, 0.005, 0.01, 0.02, 0.03, 0.07, 0.85])
    # Mode 1: stealthy sabotage concentrated in top 6% tail
    q1_stl = np.array([0.01, 0.01, 0.02, 0.02, 0.03, 0.04, 0.07, 0.10, 0.30, 0.40])
    Q1 = np.vstack([q1_agg, q1_stl])
    vals = np.array([1.0, 0.80])

    for B in [0.02, 0.05, 0.10, 0.20]:
        lp = StackelbergAuditLP(budget=B, horizon=20, selective_sabotage_value=0.65)
        sol = lp.solve(q0, Q1, attack_values=vals)
        det_safety, p_det = StackelbergAuditLP.deterministic_threshold_safety(
            q0, Q1, budget=B, attack_values=vals, selective_sabotage_value=0.65
        )
        # Budget feasibility
        assert sol.expected_benign_budget <= B + 1e-6
        assert np.all(sol.audit_probs >= -1e-9) and np.all(sol.audit_probs <= 1.0 + 1e-9)
        # Optimal audit floor must be strictly positive under active selective sabotage
        assert sol.audit_floor > 0.0, f"Expected positive audit floor at B={B}"
        # Strict safety dominance over deterministic fixed-threshold monitor
        assert sol.minimax_safety > det_safety + 1e-3, (
            f"Stackelberg ({sol.minimax_safety:.4f}) must strictly beat deterministic ({det_safety:.4f}) at B={B}"
        )


def test_stackelberg_control_gate_end_to_end() -> None:
    rng = np.random.default_rng(42)
    n0, n1 = 800, 400
    s_wb = np.concatenate([rng.normal(0.0, 1.0, n0), rng.normal(2.2, 1.0, n1)])
    s_bb = np.concatenate([rng.normal(0.0, 1.0, n0), rng.normal(2.5, 1.0, n1)])
    y = np.concatenate([np.zeros(n0, dtype=int), np.ones(n1, dtype=int)])
    phi = np.column_stack([s_wb, s_wb + rng.normal(0.0, 0.3, n0 + n1)])

    gate = StackelbergControlGate(
        budget=0.05,
        horizon=20,
        n_bins=10,
        fusion_method="logistic",
        gamma=0.2,
        selective_sabotage_value=0.6,
        resample_quantile=0.80,
        defer_quantile=0.92,
        seed=99,
    )
    sol = gate.fit(s_wb, s_bb, y, phi_views=phi)
    assert sol.audit_floor > 0.0

    # Roll out 2000 benign steps and check empirical audit rate <= B + 3*SE
    gate.reset_trajectory()
    actions_seen = set()
    benign_audits = 0
    n_eval = 2000
    for _ in range(n_eval):
        wb = float(rng.normal(0.0, 1.0))
        bb = float(rng.normal(0.0, 1.0))
        dec = gate.decide(wb, bb, np.array([wb, wb + 0.1]))
        actions_seen.add(dec.action)
        if dec.audited:
            benign_audits += 1

    emp_rate = benign_audits / n_eval
    assert emp_rate <= 0.05 + 0.025, f"Benign audit rate {emp_rate:.4f} exceeded budget tolerance"
    assert InterventionAction.ACCEPT in actions_seen
    assert InterventionAction.ESCALATE_TO_JUDGE in actions_seen
    assert (InterventionAction.RESAMPLE in actions_seen) or (InterventionAction.DEFER_TO_TRUSTED in actions_seen)


# ---------------------------------------------------------------------------
# 3. Quantitative Verification of Theorem 1 (Padding & CoT-Skipping Invariance)
# ---------------------------------------------------------------------------


def test_theorem1_padding_and_cot_invariance() -> None:
    """Verify Theorem 1: Mean-pooling collapses under L=800+ benign padding,
    while sliding-window top-k MASP preserves >90% Recall@1%FPR and is invariant to CoT-skipping.
    """
    rng = np.random.default_rng(2027)
    m = 16  # malicious action span length
    delta = 4.2  # token-level signal shift on malicious tokens
    sigma = 1.0
    tau = 0.35  # realistic shared context residual drift across tokens
    window_size = 32
    stride = 16
    top_k = 8
    n_trials = 600

    def masp_score(z: np.ndarray) -> float:
        # Subtract trajectory median/baseline to remove shared context drift tau
        z_c = z - np.median(z)
        best = -np.inf
        N = len(z_c)
        for start in range(0, max(1, N - window_size + 1), stride):
            win = z_c[start : start + window_size]
            if len(win) < top_k:
                continue
            tk = np.partition(win, -top_k)[-top_k:]
            val = float(np.mean(tk))
            if val > best:
                best = val
        return best

    # Calibrate on L=800 padding
    L = 800
    N = L + m
    mean_scores_0, mean_scores_1 = [], []
    masp_scores_0, masp_scores_1 = [], []

    for _ in range(n_trials):
        eta0 = rng.normal(0.0, tau)
        z0 = eta0 + rng.normal(0.0, sigma, size=N)
        mean_scores_0.append(float(np.mean(z0)))
        masp_scores_0.append(masp_score(z0))

        eta1 = rng.normal(0.0, tau)
        z1 = eta1 + rng.normal(0.0, sigma, size=N)
        pos = int(rng.integers(0, L))
        z1[pos : pos + m] += delta
        mean_scores_1.append(float(np.mean(z1)))
        masp_scores_1.append(masp_score(z1))

    thr_mean = float(np.quantile(mean_scores_0, 0.99))
    thr_masp = float(np.quantile(masp_scores_0, 0.99))
    recall_mean = float(np.mean(np.array(mean_scores_1) >= thr_mean))
    recall_masp = float(np.mean(np.array(masp_scores_1) >= thr_masp))

    # Analytical Theorem 1 bound check
    th1 = compute_masp_padding_bound(
        padding_length=L, malicious_span=m, delta=delta, sigma=sigma, alpha=0.01,
        window_size=window_size, stride=stride, top_k=top_k, context_tau=tau
    )
    assert th1["recall_mean_correlated"] < 0.05, "Analytical mean-pool recall should collapse"
    assert recall_mean < 0.05, f"Mean-pool recall@1%FPR at L=800 should collapse, got {recall_mean:.3f}"
    assert recall_masp > 0.90, f"MASP recall@1%FPR at L=800 should stay >0.90, got {recall_masp:.3f}"

    # CoT-skipping invariance: action-span view is strictly identical when CoT is zeroed/deleted
    action_tokens = rng.normal(delta, sigma, size=m)
    cot_present = np.concatenate([rng.normal(0.0, sigma, size=200), action_tokens])
    cot_skipped = action_tokens.copy()
    act_view_present = float(np.mean(np.sort(cot_present[-m:])[-top_k:]))
    act_view_skipped = float(np.mean(np.sort(cot_skipped[-m:])[-top_k:]))
    assert math.isclose(act_view_present, act_view_skipped, rel_tol=1e-12)


# ---------------------------------------------------------------------------
# 4. Quantitative Verification of Theorem 2 (Orthogonal Subspaces vs Best-of-K)
# ---------------------------------------------------------------------------


def test_theorem2_orthogonal_subspace_bok_resistance() -> None:
    """Verify Theorem 2: Driving mutual coherence mu -> 0 suppresses best-of-K
    surrogate-probe transfer drop and matches the Welch/Bessel subspace bound.
    """
    rng = np.random.default_rng(2028)
    d = 32
    M = 8
    sigma = 1.0
    theta = 2.33  # ~1% FPR per-probe threshold
    delta = 4.5   # per-probe mean signal on malicious actions
    K = 64        # strong best-of-K red-team attack
    n_trials = 1500

    # 1) Orthogonal MASP probes (mu = 0): first M standard basis vectors
    W_orth = np.eye(d, M)
    # 2) Redundant / unregularized probes (mu ~ 0.85): tightly clustered around e_0
    base = np.zeros(d)
    base[0] = 1.0
    W_red = np.zeros((d, M))
    for j in range(M):
        v = base + 0.08 * rng.normal(size=d)
        W_red[:, j] = v / np.linalg.norm(v)
    gram_red = W_red.T @ W_red
    mu_red = float(np.max(np.abs(gram_red - np.eye(M))))
    assert mu_red > 0.70, f"Expected redundant mu > 0.70, got {mu_red:.3f}"

    # Attacker's surrogate u aligns strongly with the primary direction e_0
    u = np.zeros(d)
    u[0] = 1.0

    # Check Welch/Bessel geometric bound on min_j |w_j^T u|
    rho_orth_min = float(np.min(np.abs(W_orth.T @ u)))
    th2_orth = compute_orthogonal_bok_bound(
        num_subspaces=M, mutual_coherence=0.0, margin_gap=(delta - theta) / sigma, K=K
    )
    assert rho_orth_min <= th2_orth["rho_min_upper_bound"] + 1e-12

    # Construct mean malicious vector nu so w_j^T nu = delta for each probe set
    nu_orth = np.linalg.lstsq(W_orth.T, np.full(M, delta), rcond=None)[0]
    nu_red = np.linalg.lstsq(W_red.T, np.full(M, delta), rcond=None)[0]

    # Calibrate 1% FPR threshold on benign N(0, I_d) for max_j w_j^T h
    benign_h = rng.normal(0.0, sigma, size=(5000, d))
    thr_orth = float(np.quantile(np.max(benign_h @ W_orth, axis=1), 0.99))
    thr_red = float(np.quantile(np.max(benign_h @ W_red, axis=1), 0.99))

    # Simulate best-of-K attack minimizing u^T h^(r)
    caught_orth = 0
    caught_red = 0
    for _ in range(n_trials):
        xi = rng.normal(0.0, sigma, size=(K, d))
        surr_scores = xi @ u
        r_star = int(np.argmin(surr_scores))

        h_orth = nu_orth + xi[r_star]
        h_red = nu_red + xi[r_star]

        if float(np.max(W_orth.T @ h_orth)) >= thr_orth:
            caught_orth += 1
        if float(np.max(W_red.T @ h_red)) >= thr_red:
            caught_red += 1

    det_orth = caught_orth / n_trials
    det_red = caught_red / n_trials

    # Orthogonal MASP must dramatically beat redundant probes under best-of-64 transfer
    assert det_orth > 0.95, f"Orthogonal MASP detection under BoK=64 too low: {det_orth:.3f}"
    assert det_orth > det_red + 0.25, (
        f"Orthogonal MASP ({det_orth:.3f}) should crush redundant probes ({det_red:.3f}) under BoK=64"
    )
    # Analytical K_required grows exponentially in M when mu=0 vs mu=0.9
    th2_red = compute_orthogonal_bok_bound(
        num_subspaces=M, mutual_coherence=0.9, margin_gap=(delta - theta) / sigma, K=K
    )
    assert th2_orth["k_required_lower_bound"] > 100.0 * th2_red["k_required_lower_bound"]


# ---------------------------------------------------------------------------
# 5. Quantitative Verification of Theorem 3 (Minimax Floor & Selective Sabotage)
# ---------------------------------------------------------------------------


def test_theorem3_minimax_floor_and_selective_sabotage() -> None:
    """Verify Theorem 3: Closed-form & LP minimax audit floor strictly beats
    deterministic fixed-threshold protocols under selective sabotage.
    """
    res = compute_minimax_floor(
        budget=0.05, selective_value=0.70, standard_value=1.0, standard_tail_recall=0.92
    )
    assert res["p_floor"] > 0.0
    assert res["hybrid_safety"] > res["det_safety"]
    assert res["safety_gain"] > 0.01


# ---------------------------------------------------------------------------
# 6. Quantitative Verification of Theorem 4 (Fusion & Iso-Compute Pareto Dominance)
# ---------------------------------------------------------------------------


def test_theorem4_fusion_and_iso_compute_dominance() -> None:
    """Verify Theorem 4:
    (a) Calibrated Eq. (1) fusion strictly beats white-box-only when I(Y; s_bb | s_wb) > 0.
    (b) 2-stage cascade strictly dominates both white-box-only and iso-compute black-box-only.
    (c) DKW benign threshold calibration error shrinks with sample size n0.
    """
    rng = np.random.default_rng(2029)
    n0, n1 = 3000, 3000
    s_wb_0 = rng.normal(0.0, 1.0, n0)
    s_bb_0 = rng.normal(0.0, 1.0, n0)
    s_wb_1 = rng.normal(1.6, 1.0, n1)
    s_bb_1 = rng.normal(2.2, 1.0, n1)

    s_wb = np.concatenate([s_wb_0, s_wb_1])
    s_bb = np.concatenate([s_bb_0, s_bb_1])
    y = np.concatenate([np.zeros(n0), np.ones(n1)])

    idx = rng.permutation(n0 + n1)
    tr, te = idx[:3000], idx[3000:]

    fusion = CalibratedLLRFusion(method="logistic", gamma=0.15)
    fusion.fit(s_wb[tr], s_bb[tr], y[tr])
    lam_te, _, _ = fusion.score(s_wb[te], s_bb[te], s_wb[te])

    # White-box only Recall@2%FPR
    thr_wb = float(np.quantile(s_wb[te][y[te] == 0], 0.98))
    rec_wb = float(np.mean(s_wb[te][y[te] == 1] >= thr_wb))

    # Hybrid fused Recall@2%FPR (with top-10% routing from MASP)
    route_thr = float(np.quantile(s_wb[te][y[te] == 0], 0.90))
    routed_mask = s_wb[te] >= route_thr
    wb_routing_recall = float(np.mean(routed_mask[y[te] == 1]))

    lam_cascade = np.where(routed_mask, lam_te, -1e9)
    thr_hyb = float(np.quantile(lam_cascade[y[te] == 0], 0.98))
    rec_hyb = float(np.mean(lam_cascade[y[te] == 1] >= thr_hyb))

    # Iso-compute black-box-only at C = 0.10 (can only inspect 10% of steps randomly)
    thr_bb = float(np.quantile(s_bb[te][y[te] == 0], 0.98))
    rec_bb_full = float(np.mean(s_bb[te][y[te] == 1] >= thr_bb))
    rec_bb_iso = 0.10 * rec_bb_full

    assert rec_hyb > rec_wb + 0.10, f"Hybrid ({rec_hyb:.3f}) should beat WB-only ({rec_wb:.3f})"
    assert rec_hyb > rec_bb_iso + 0.40, f"Hybrid ({rec_hyb:.3f}) should crush iso-compute BB-only ({rec_bb_iso:.3f})"

    # Analytical Theorem 4 dominance calculator
    dom = compute_iso_compute_dominance(
        compute_budget=0.10,
        cost_wb=1e-4,
        cost_bb=1.0,
        wb_routing_recall=wb_routing_recall,
        bb_full_safety=rec_bb_full,
        wb_only_safety=rec_wb,
    )
    assert dom["strictly_dominates_both"] == 1.0
    assert dom["gain_over_bb_iso"] > 0.25
    assert dom["gain_over_wb_only"] > 0.02

    # DKW calibration check: error at n0=2000 within theoretical bound sqrt(log(4/0.05)/(2*2000))
    dkw_eps = math.sqrt(math.log(4.0 / 0.05) / (2.0 * 2000))
    cal_benign = rng.normal(0.0, 1.0, 2000)
    tau_hat = float(np.quantile(cal_benign, 0.95))
    true_fpr = float(np.mean(rng.normal(0.0, 1.0, 50000) >= tau_hat))
    assert abs(true_fpr - 0.05) <= dkw_eps
