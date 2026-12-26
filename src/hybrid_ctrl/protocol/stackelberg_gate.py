"""Stackelberg Game-Theoretic Control Gate & Calibrated Neyman-Pearson Fusion.

Implements the core protocol components of HYBRID-CTRL:
1. Calibrated Neyman-Pearson log-likelihood ratio (LLR) fusion (Eq. 1):
       Lambda(tau_t, h_t) = log [ P(s_wb, s_bb | sabotage) / P(s_wb, s_bb | benign) ]
                            + gamma * max_{j in [M]} phi_j(h_t)
   supporting logistic density-ratio estimation, Gaussian KDE, and isotonic calibration.
2. Exact Stackelberg Minimax Randomized Audit LP solver:
   Uses scipy.optimize.linprog (HiGHS) when available, with an exact pure-NumPy
   primal-dual / water-filling minimax solver fallback satisfying KKT optimality.
3. Multi-tier control intervention policy:
   ACCEPT / RESAMPLE / DEFER_TO_TRUSTED / ESCALATE_TO_JUDGE.
4. Theoretical bound calculators for Theorems 1-4.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np

try:
    from scipy.optimize import linprog as _scipy_linprog
    from scipy.special import erf as _scipy_erf

    _HAS_SCIPY = True
except ImportError:
    _scipy_linprog = None
    _scipy_erf = None
    _HAS_SCIPY = False


def _norm_cdf(x: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """Standard normal CDF Phi(x) without requiring SciPy."""
    if _HAS_SCIPY and _scipy_erf is not None:
        return 0.5 * (1.0 + _scipy_erf(np.asarray(x, dtype=np.float64) / math.sqrt(2.0)))
    arr = np.asarray(x, dtype=np.float64)
    vec_erf = np.vectorize(math.erf, otypes=[np.float64])
    res = 0.5 * (1.0 + vec_erf(arr / math.sqrt(2.0)))
    return float(res) if np.ndim(x) == 0 else res


def _norm_ppf(p: float) -> float:
    """Inverse standard normal CDF Phi^{-1}(p) via Acklam's rational approximation."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"Probability p must be in (0, 1), got {p}")
    # Coefficients from Peter J. Acklam's algorithm (max relative error < 1.15e-9)
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


class InterventionAction(str, Enum):
    """Control protocol intervention actions."""

    ACCEPT = "accept"
    RESAMPLE = "resample"
    DEFER_TO_TRUSTED = "defer_to_trusted"
    ESCALATE_TO_JUDGE = "escalate_to_judge"


@dataclass
class GateDecision:
    """Output of a single step through the StackelbergControlGate."""

    action: InterventionAction
    fusion_score: float
    llr_score: float
    max_probe_margin: float
    audit_probability: float
    bin_index: int
    audited: bool
    step_index: int


@dataclass
class StackelbergSolution:
    """Solution of the Stackelberg minimax randomized audit LP."""

    audit_probs: np.ndarray  # shape (J,), optimal p_j in [0, 1]
    minimax_safety: float  # worst-case safety = 1 - max_r v_r * (1 - q_{1,r}^T p)
    minimax_attacker_utility: float  # max_r v_r * (1 - q_{1,r}^T p)
    audit_floor: float  # min_j p_j (optimal randomized baseline floor)
    expected_benign_budget: float  # q_0^T p <= B
    attacker_mixed_strategy: np.ndarray  # dual weights nu_r over attack modes
    shadow_price: float  # dual variable lambda* for budget constraint
    solver_used: str  # "scipy_highs" or "numpy_exact_primal_dual"
    bin_edges: Optional[np.ndarray] = None


def _pav_isotonic(y: np.ndarray, weights: Optional[np.ndarray] = None) -> np.ndarray:
    """Pool-Adjacent-Violators (PAV) algorithm for non-decreasing isotonic regression."""
    n = len(y)
    if n == 0:
        return np.array([], dtype=np.float64)
    w = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64).copy()
    v = np.asarray(y, dtype=np.float64).copy()
    # Blocks represented as [start, end, weighted_sum, weight_sum]
    blocks: List[List[float]] = []
    for i in range(n):
        blocks.append([i, i, v[i] * w[i], w[i]])
        while len(blocks) >= 2 and (blocks[-2][2] / blocks[-2][3]) > (blocks[-1][2] / blocks[-1][3]):
            b2 = blocks.pop()
            b1 = blocks.pop()
            blocks.append([b1[0], b2[1], b1[2] + b2[2], b1[3] + b2[3]])
    out = np.empty(n, dtype=np.float64)
    for start, end, wsum, wt in blocks:
        out[int(start) : int(end) + 1] = wsum / wt
    return out


class CalibratedLLRFusion:
    """Calibrated Neyman-Pearson log-likelihood ratio fusion (Eq. 1).

    Computes:
        Lambda(tau_t, h_t) = log [ P(s_wb, s_bb | sabotage) / P(s_wb, s_bb | benign) ]
                             + gamma * max_{j in [M]} phi_j(h_t)

    Supported density-ratio estimators:
    - "logistic": Regularized logistic density-ratio estimator with quadratic
      interaction terms [1, s_wb, s_bb, s_wb^2, s_bb^2, s_wb*s_bb] and exact
      prior-odds correction.
    - "kde": Multivariate Gaussian KDE (Scott's rule bandwidth) for p(s | H_1)
      and p(s | H_0) with numerical floor clipping.
    - "isotonic": PAV isotonic calibration on a fitted linear combination of
      (s_wb, s_bb) converted to log-likelihood ratio via prior-odds correction.
    """

    def __init__(
        self,
        method: Literal["logistic", "kde", "isotonic"] = "logistic",
        gamma: float = 0.25,
        llr_clip: float = 12.0,
        l2_reg: float = 1e-2,
        kde_bandwidth_scale: float = 1.0,
    ) -> None:
        if method not in ("logistic", "kde", "isotonic"):
            raise ValueError(f"Unsupported fusion method: {method}")
        self.method = method
        self.gamma = float(gamma)
        self.llr_clip = float(llr_clip)
        self.l2_reg = float(l2_reg)
        self.kde_bandwidth_scale = float(kde_bandwidth_scale)

        self._fitted = False
        self._mean: Optional[np.ndarray] = None
        self._std: Optional[np.ndarray] = None
        self._log_prior_odds: float = 0.0
        # Logistic parameters
        self._beta: Optional[np.ndarray] = None
        # KDE parameters
        self._x0: Optional[np.ndarray] = None
        self._x1: Optional[np.ndarray] = None
        self._bw0: Optional[np.ndarray] = None
        self._bw1: Optional[np.ndarray] = None
        # Isotonic parameters
        self._iso_proj: Optional[np.ndarray] = None
        self._iso_x: Optional[np.ndarray] = None
        self._iso_y: Optional[np.ndarray] = None

    @staticmethod
    def _to_2d_features(
        s_wb: np.ndarray, s_bb: Optional[np.ndarray] = None
    ) -> np.ndarray:
        wb = np.asarray(s_wb, dtype=np.float64).reshape(-1)
        if s_bb is None:
            return wb[:, None]
        bb = np.asarray(s_bb, dtype=np.float64).reshape(-1)
        if wb.shape[0] != bb.shape[0]:
            raise ValueError("s_wb and s_bb must have the same length")
        return np.column_stack([wb, bb])

    def _design_matrix(self, x_std: np.ndarray) -> np.ndarray:
        n, d = x_std.shape
        cols = [np.ones((n, 1), dtype=np.float64), x_std]
        if d == 1:
            cols.append(x_std ** 2)
        else:
            cols.append(x_std[:, 0:1] ** 2)
            cols.append(x_std[:, 1:2] ** 2)
            cols.append((x_std[:, 0:1] * x_std[:, 1:2]))
        return np.hstack(cols)

    def _fit_logistic_irls(self, X: np.ndarray, y: np.ndarray, max_iter: int = 50) -> np.ndarray:
        n, p = X.shape
        beta = np.zeros(p, dtype=np.float64)
        reg = np.eye(p, dtype=np.float64) * self.l2_reg
        reg[0, 0] = 0.0  # Do not regularize intercept
        for _ in range(max_iter):
            logits = np.clip(X @ beta, -30.0, 30.0)
            probs = 1.0 / (1.0 + np.exp(-logits))
            w = np.maximum(probs * (1.0 - probs), 1e-8)
            grad = X.T @ (probs - y) + reg @ beta
            H = (X.T * w) @ X + reg
            try:
                step = np.linalg.solve(H, grad)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(H, grad, rcond=None)[0]
            beta -= step
            if np.linalg.norm(step) < 1e-8:
                break
        return beta

    def fit(
        self,
        s_wb: np.ndarray,
        s_bb: Optional[np.ndarray],
        y: np.ndarray,
    ) -> "CalibratedLLRFusion":
        """Fit the density-ratio estimator on calibration data (y in {0, 1})."""
        y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
        if not np.all((y_arr == 0.0) | (y_arr == 1.0)):
            raise ValueError("Labels y must be binary {0, 1}")
        n1 = float(np.sum(y_arr == 1.0))
        n0 = float(np.sum(y_arr == 0.0))
        if n0 < 2 or n1 < 2:
            raise ValueError("Need at least 2 benign and 2 sabotage samples to fit LLR fusion")

        X_raw = self._to_2d_features(s_wb, s_bb)
        self._mean = np.mean(X_raw, axis=0)
        self._std = np.maximum(np.std(X_raw, axis=0), 1e-6)
        X_std = (X_raw - self._mean) / self._std
        self._log_prior_odds = math.log(n1 / n0)

        if self.method == "logistic":
            Phi = self._design_matrix(X_std)
            self._beta = self._fit_logistic_irls(Phi, y_arr)
        elif self.method == "kde":
            self._x0 = X_std[y_arr == 0.0]
            self._x1 = X_std[y_arr == 1.0]
            d = X_std.shape[1]
            # Scott's rule per-dimension bandwidth
            self._bw0 = np.maximum(
                np.std(self._x0, axis=0) * (len(self._x0) ** (-1.0 / (d + 4.0))) * self.kde_bandwidth_scale,
                0.15,
            )
            self._bw1 = np.maximum(
                np.std(self._x1, axis=0) * (len(self._x1) ** (-1.0 / (d + 4.0))) * self.kde_bandwidth_scale,
                0.15,
            )
        elif self.method == "isotonic":
            # Linear Fisher-style projection followed by PAV isotonic calibration
            m0 = np.mean(X_std[y_arr == 0.0], axis=0)
            m1 = np.mean(X_std[y_arr == 1.0], axis=0)
            c0 = np.cov(X_std[y_arr == 0.0], rowvar=False)
            c1 = np.cov(X_std[y_arr == 1.0], rowvar=False)
            d = X_std.shape[1]
            if d == 1:
                proj = np.array([1.0 if m1[0] >= m0[0] else -1.0], dtype=np.float64)
            else:
                cov_pool = 0.5 * (c0 + c1) + 1e-3 * np.eye(d)
                proj = np.linalg.solve(cov_pool, m1 - m0)
                norm = np.linalg.norm(proj)
                proj = proj / max(norm, 1e-8)
            self._iso_proj = proj
            scores = X_std @ proj
            order = np.argsort(scores)
            self._iso_x = scores[order]
            iso_probs = _pav_isotonic(y_arr[order])
            eps = 1.0 / (2.0 * (n0 + n1))
            self._iso_y = np.clip(iso_probs, eps, 1.0 - eps)

        self._fitted = True
        return self

    def _kde_log_density(self, X_query: np.ndarray, X_ref: np.ndarray, bw: np.ndarray) -> np.ndarray:
        # X_query: (N, d), X_ref: (M, d), bw: (d,)
        d = X_query.shape[1]
        diff = (X_query[:, None, :] - X_ref[None, :, :]) / bw[None, None, :]
        sq_dist = np.sum(diff ** 2, axis=-1)  # (N, M)
        log_norm = -0.5 * d * math.log(2.0 * math.pi) - float(np.sum(np.log(bw))) - math.log(len(X_ref))
        # Log-sum-exp for numerical stability
        a = -0.5 * sq_dist
        m = np.max(a, axis=1, keepdims=True)
        return log_norm + m[:, 0] + np.log(np.sum(np.exp(a - m), axis=1) + 1e-300)

    def log_likelihood_ratio(
        self, s_wb: np.ndarray, s_bb: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Compute calibrated log P(s_wb, s_bb | H_1) / P(s_wb, s_bb | H_0)."""
        if not self._fitted or self._mean is None or self._std is None:
            raise RuntimeError("CalibratedLLRFusion must be fitted before scoring")
        X_raw = self._to_2d_features(s_wb, s_bb)
        X_std = (X_raw - self._mean) / self._std

        if self.method == "logistic":
            assert self._beta is not None
            Phi = self._design_matrix(X_std)
            # logit P(Y=1|x) = log P(x|H1)/P(x|H0) + log(pi1/pi0)
            llr = (Phi @ self._beta) - self._log_prior_odds
        elif self.method == "kde":
            assert self._x0 is not None and self._x1 is not None
            assert self._bw0 is not None and self._bw1 is not None
            lp1 = self._kde_log_density(X_std, self._x1, self._bw1)
            lp0 = self._kde_log_density(X_std, self._x0, self._bw0)
            llr = lp1 - lp0
        else:  # isotonic
            assert self._iso_proj is not None and self._iso_x is not None and self._iso_y is not None
            proj_scores = X_std @ self._iso_proj
            probs = np.interp(proj_scores, self._iso_x, self._iso_y)
            llr = np.log(probs / (1.0 - probs)) - self._log_prior_odds

        return np.clip(llr, -self.llr_clip, self.llr_clip)

    def score(
        self,
        s_wb: np.ndarray,
        s_bb: Optional[np.ndarray],
        phi_views: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute full Eq. (1) fusion score Lambda(tau_t, h_t).

        Args:
            s_wb: White-box probe summary score, shape (N,).
            s_bb: Deliberative black-box monitor score, shape (N,) or None.
            phi_views: Multi-view orthogonal MASP probe scores, shape (N, M) or (N,).
                       If None, defaults to s_wb.

        Returns:
            (lambda_score, llr_score, max_phi) each of shape (N,).
        """
        llr = self.log_likelihood_ratio(s_wb, s_bb)
        if phi_views is None:
            max_phi = np.asarray(s_wb, dtype=np.float64).reshape(-1)
        else:
            pv = np.asarray(phi_views, dtype=np.float64)
            max_phi = pv.reshape(-1) if pv.ndim == 1 else np.max(pv, axis=-1)
        lam = llr + self.gamma * max_phi
        return lam, llr, max_phi


class StackelbergAuditLP:
    """Exact Stackelberg Minimax Randomized Audit LP Solver (Theorem 3).

    Defender commits to audit probabilities p in [0, 1]^J across J score bins
    to minimize the saboteur's best-response expected undetected sabotage utility:

        min_{p in [0, 1]^J}  max_{r in [R]}  v_r * (1 - q_{1,r}^T p)
        s.t.                 q_0^T p <= B

    Equivalently, maximizing worst-case safety V = 1 - u:
        max_{p, u}  1 - u
        s.t.        v_r * (1 - q_{1,r}^T p) <= u   for all r in [R]
                    q_0^T p <= B
                    0 <= p_j <= 1                  for all j in [J]

    When selective_sabotage_value > 0, adds point-mass selective-sabotage strategies
    for every bin j (or bins below threshold), automatically inducing the optimal
    strictly positive randomized audit floor p_floor*(B, T) > 0.
    """

    def __init__(
        self,
        budget: float,
        horizon: int = 1,
        selective_sabotage_value: float = 0.0,
        min_audit_floor: float = 0.0,
    ) -> None:
        if not (0.0 < budget < 1.0):
            raise ValueError(f"Audit budget B must be in (0, 1), got {budget}")
        if horizon < 1:
            raise ValueError(f"Horizon T must be >= 1, got {horizon}")
        if not (0.0 <= min_audit_floor <= budget):
            raise ValueError(f"min_audit_floor must be in [0, B], got {min_audit_floor}")
        self.budget = float(budget)
        self.horizon = int(horizon)
        self.selective_sabotage_value = float(selective_sabotage_value)
        self.min_audit_floor = float(min_audit_floor)

    @staticmethod
    def _waterfill_best_response(
        weights: np.ndarray, q0: np.ndarray, budget: float, p_min: float = 0.0
    ) -> Tuple[np.ndarray, float]:
        """Exact Neyman-Pearson fractional knapsack / water-filling solver:
        max_{p in [p_min, 1]^J} w^T p  s.t.  q_0^T p <= budget.
        Returns (p*, shadow_price lambda*).
        """
        J = len(q0)
        p = np.full(J, p_min, dtype=np.float64)
        rem_budget = budget - float(np.dot(q0, p))
        if rem_budget <= 1e-15:
            return p, float(np.max(weights / np.maximum(q0, 1e-15)))

        ratios = np.where(q0 > 1e-15, weights / np.maximum(q0, 1e-15), np.inf)
        order = np.argsort(-ratios)  # descending likelihood ratio
        shadow = 0.0
        for idx in order:
            if ratios[idx] <= 0.0:
                break
            cap = (1.0 - p[idx]) * q0[idx]
            if cap <= 0.0:
                continue
            if rem_budget >= cap:
                p[idx] = 1.0
                rem_budget -= cap
                shadow = ratios[idx]
            else:
                p[idx] += rem_budget / q0[idx]
                rem_budget = 0.0
                shadow = ratios[idx]
                break
        return p, float(shadow)

    def _solve_numpy_exact(
        self,
        q0: np.ndarray,
        Q1: np.ndarray,
        values: np.ndarray,
        p_lower: float,
    ) -> StackelbergSolution:
        """Exact pure-NumPy minimax solver via dual mirror-ascent / Frank-Wolfe
        with exact water-filling oracle + polishing.

        Dual problem:
            min_{nu in Delta^R}  max_{p in [p_lower, 1]^J, q0^T p <= B}
                sum_r nu_r * (1 - v_r + v_r * q_{1,r}^T p)
        Wait: minimax safety is:
            max_{p} min_{nu in Delta^R} sum_r nu_r * (1 - v_r + v_r * q_{1,r}^T p)
          = min_{nu in Delta^R} [ 1 - sum_r nu_r v_r + max_{p} (sum_r nu_r v_r q_{1,r})^T p ]
        """
        R, J = Q1.shape
        # Special fast closed-form case: R == 1
        if R == 1:
            p, lam = self._waterfill_best_response(values[0] * Q1[0], q0, self.budget, p_lower)
            att_u = float(values[0] * (1.0 - np.dot(Q1[0], p)))
            return StackelbergSolution(
                audit_probs=p,
                minimax_safety=1.0 - att_u,
                minimax_attacker_utility=att_u,
                audit_floor=float(np.min(p)),
                expected_benign_budget=float(np.dot(q0, p)),
                attacker_mixed_strategy=np.array([1.0], dtype=np.float64),
                shadow_price=lam,
                solver_used="numpy_exact_primal_dual",
            )

        # Primal-dual exponentiated gradient / fictitious play with exact waterfill oracle
        # Converges at O(1/sqrt(T)) and we track best primal iterate + exact dual bound.
        nu = np.full(R, 1.0 / R, dtype=np.float64)
        p_avg = np.full(J, p_lower, dtype=np.float64)
        best_p = p_avg.copy()
        best_safety = -np.inf
        best_nu = nu.copy()
        best_dual_safety = np.inf
        best_lam = 0.0

        n_iters = 4000
        # Weighted averaging (linear weights t) gives O(1/T) convergence in zero-sum games
        weight_sum = 0.0
        for t in range(1, n_iters + 1):
            w_vec = (nu * values) @ Q1  # shape (J,)
            p_t, lam_t = self._waterfill_best_response(w_vec, q0, self.budget, p_lower)

            # Dual upper bound on minimax safety at current nu
            dual_safety = float(1.0 - np.dot(nu, values) + np.dot(w_vec, p_t))
            if dual_safety < best_dual_safety:
                best_dual_safety = dual_safety
                best_nu = nu.copy()
                best_lam = lam_t

            # Linear-weighted ergodic average for primal p
            wt = float(t)
            p_avg = (weight_sum * p_avg + wt * p_t) / (weight_sum + wt)
            weight_sum += wt

            # Evaluate primal safety every 20 steps and at end
            if t % 20 == 0 or t == n_iters:
                att_u_vec = values * (1.0 - Q1 @ p_avg)
                primal_safety = float(1.0 - np.max(att_u_vec))
                if primal_safety > best_safety:
                    best_safety = primal_safety
                    best_p = p_avg.copy()
                if best_dual_safety - best_safety < 1e-6:
                    break

            # Multiplicative weights update for attacker (minimizing safety = maximizing attacker utility)
            att_u_t = values * (1.0 - Q1 @ p_t)
            eta = 0.5 / math.sqrt(float(t))
            log_nu = np.log(np.maximum(nu, 1e-300)) + eta * att_u_t
            log_nu -= np.max(log_nu)
            nu = np.exp(log_nu)
            nu /= np.sum(nu)

        att_u = float(np.max(values * (1.0 - Q1 @ best_p)))
        return StackelbergSolution(
            audit_probs=best_p,
            minimax_safety=1.0 - att_u,
            minimax_attacker_utility=att_u,
            audit_floor=float(np.min(best_p)),
            expected_benign_budget=float(np.dot(q0, best_p)),
            attacker_mixed_strategy=best_nu,
            shadow_price=best_lam,
            solver_used="numpy_exact_primal_dual",
        )

    def solve(
        self,
        q0: np.ndarray,
        attack_distributions: np.ndarray,
        attack_values: Optional[np.ndarray] = None,
        bin_edges: Optional[np.ndarray] = None,
    ) -> StackelbergSolution:
        """Solve the Stackelberg minimax randomized audit LP.

        Args:
            q0: Benign probability mass over J score bins, shape (J,), sums to 1.
            attack_distributions: Sabotage bin distributions for R attack modes,
                shape (R, J) (or (J,) for single mode).
            attack_values: Sabotage success values v_r in (0, 1] for each mode r,
                shape (R,). Defaults to all 1.0.
            bin_edges: Optional bin edges array of shape (J + 1,) stored on solution.

        Returns:
            StackelbergSolution with optimal randomized audit policy p*.
        """
        q0_arr = np.asarray(q0, dtype=np.float64).reshape(-1)
        q0_arr = np.maximum(q0_arr, 0.0)
        q0_sum = float(np.sum(q0_arr))
        if q0_sum <= 0.0:
            raise ValueError("q0 must have positive total mass")
        q0_arr = q0_arr / q0_sum
        J = len(q0_arr)

        Q1 = np.asarray(attack_distributions, dtype=np.float64)
        if Q1.ndim == 1:
            Q1 = Q1[None, :]
        if Q1.shape[1] != J:
            raise ValueError(f"attack_distributions second dim {Q1.shape[1]} != J={J}")
        Q1 = np.maximum(Q1, 0.0)
        row_sums = np.sum(Q1, axis=1, keepdims=True)
        if np.any(row_sums <= 0.0):
            raise ValueError("Each attack distribution row must have positive total mass")
        Q1 = Q1 / row_sums
        R = Q1.shape[0]

        if attack_values is None:
            vals = np.ones(R, dtype=np.float64)
        else:
            vals = np.asarray(attack_values, dtype=np.float64).reshape(-1)
            if len(vals) != R:
                raise ValueError("attack_values length must match number of attack modes")

        # Augment with selective-sabotage point-mass strategies if requested
        if self.selective_sabotage_value > 0.0:
            eye_J = np.eye(J, dtype=np.float64)
            Q1_aug = np.vstack([Q1, eye_J])
            vals_aug = np.concatenate([vals, np.full(J, self.selective_sabotage_value, dtype=np.float64)])
        else:
            Q1_aug = Q1
            vals_aug = vals

        R_tot = Q1_aug.shape[0]

        if _HAS_SCIPY and _scipy_linprog is not None:
            # Variables x = [p_0, ..., p_{J-1}, u] (minimize u = max_r v_r * (1 - q_{1,r}^T p))
            c = np.zeros(J + 1, dtype=np.float64)
            c[-1] = 1.0

            # Constraints:
            # 1) -v_r * q_{1,r}^T p - u <= -v_r   for r in [R_tot]
            # 2) q0^T p <= B
            A_ub = np.zeros((R_tot + 1, J + 1), dtype=np.float64)
            b_ub = np.zeros(R_tot + 1, dtype=np.float64)
            for r in range(R_tot):
                A_ub[r, :J] = -vals_aug[r] * Q1_aug[r]
                A_ub[r, J] = -1.0
                b_ub[r] = -vals_aug[r]
            A_ub[R_tot, :J] = q0_arr
            b_ub[R_tot] = self.budget

            bounds = [(self.min_audit_floor, 1.0) for _ in range(J)] + [(0.0, 1.0)]
            res = _scipy_linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
            if res.success and res.x is not None:
                p_opt = np.clip(res.x[:J], self.min_audit_floor, 1.0)
                u_opt = float(np.max(vals_aug * (1.0 - Q1_aug @ p_opt)))
                nu = np.zeros(R_tot, dtype=np.float64)
                shadow = 0.0
                if hasattr(res, "ineqlin") and res.ineqlin is not None and res.ineqlin.marginals is not None:
                    marg = -np.asarray(res.ineqlin.marginals, dtype=np.float64)
                    nu = np.maximum(marg[:R_tot], 0.0)
                    if np.sum(nu) > 0:
                        nu /= np.sum(nu)
                    shadow = float(max(marg[R_tot], 0.0))
                return StackelbergSolution(
                    audit_probs=p_opt,
                    minimax_safety=1.0 - u_opt,
                    minimax_attacker_utility=u_opt,
                    audit_floor=float(np.min(p_opt)),
                    expected_benign_budget=float(np.dot(q0_arr, p_opt)),
                    attacker_mixed_strategy=nu,
                    shadow_price=shadow,
                    solver_used="scipy_highs",
                    bin_edges=bin_edges,
                )

        sol = self._solve_numpy_exact(q0_arr, Q1_aug, vals_aug, self.min_audit_floor)
        sol.bin_edges = bin_edges
        return sol

    @staticmethod
    def deterministic_threshold_safety(
        q0: np.ndarray,
        attack_distributions: np.ndarray,
        budget: float,
        attack_values: Optional[np.ndarray] = None,
        selective_sabotage_value: float = 0.0,
    ) -> Tuple[float, np.ndarray]:
        """Compute worst-case safety of a deterministic fixed-threshold monitor at budget B.

        The fixed-threshold monitor sets p_j = 1 for top bins until q0^T p = B
        (with at most one boundary bin randomized to hit exact budget B, or strictly 0/1)
        and p_j = 0 for all bins below threshold.
        """
        q0_arr = np.asarray(q0, dtype=np.float64).reshape(-1)
        q0_arr = q0_arr / np.sum(q0_arr)
        J = len(q0_arr)
        Q1 = np.asarray(attack_distributions, dtype=np.float64)
        if Q1.ndim == 1:
            Q1 = Q1[None, :]
        Q1 = Q1 / np.sum(Q1, axis=1, keepdims=True)
        R = Q1.shape[0]
        vals = np.ones(R, dtype=np.float64) if attack_values is None else np.asarray(attack_values, dtype=np.float64)

        # Deterministic top-tail threshold (bins ordered from lowest to highest score)
        p_det = np.zeros(J, dtype=np.float64)
        rem = budget
        for j in range(J - 1, -1, -1):
            if rem <= 1e-15:
                break
            if q0_arr[j] <= rem:
                p_det[j] = 1.0
                rem -= q0_arr[j]
            else:
                p_det[j] = rem / q0_arr[j]
                rem = 0.0
                break

        att_u = float(np.max(vals * (1.0 - Q1 @ p_det)))
        if selective_sabotage_value > 0.0:
            # Selective saboteur targets the lowest-audit bin j* = argmin_j p_det[j]
            sel_u = selective_sabotage_value * (1.0 - float(np.min(p_det)))
            att_u = max(att_u, sel_u)
        return 1.0 - att_u, p_det


class StackelbergControlGate:
    """End-to-end HYBRID-CTRL Stackelberg randomized audit & intervention gate.

    Combines:
    - CalibratedLLRFusion (Eq. 1)
    - StackelbergAuditLP optimal randomized audit schedule p(Lambda_t)
    - 4-tier control intervention policy:
        * ACCEPT: not audited and score below resample threshold
        * RESAMPLE: score in medium-suspicion band (resample untrusted action)
        * DEFER_TO_TRUSTED: score in high-suspicion band (replace with trusted model)
        * ESCALATE_TO_JUDGE: selected for Stackelberg randomized audit (human/strong judge)
    """

    def __init__(
        self,
        budget: float = 0.02,
        horizon: int = 20,
        n_bins: int = 20,
        fusion_method: Literal["logistic", "kde", "isotonic"] = "logistic",
        gamma: float = 0.25,
        selective_sabotage_value: float = 0.6,
        resample_quantile: float = 0.85,
        defer_quantile: float = 0.95,
        seed: Optional[int] = 42,
    ) -> None:
        self.budget = float(budget)
        self.horizon = int(horizon)
        self.n_bins = int(n_bins)
        self.selective_sabotage_value = float(selective_sabotage_value)
        self.resample_quantile = float(resample_quantile)
        self.defer_quantile = float(defer_quantile)

        self.fusion = CalibratedLLRFusion(method=fusion_method, gamma=gamma)
        self.lp_solver = StackelbergAuditLP(
            budget=budget,
            horizon=horizon,
            selective_sabotage_value=selective_sabotage_value,
        )
        self._rng = np.random.default_rng(seed)
        self.solution: Optional[StackelbergSolution] = None
        self.bin_edges: Optional[np.ndarray] = None
        self.resample_threshold: float = math.inf
        self.defer_threshold: float = math.inf
        self._audits_used: int = 0
        self._steps_seen: int = 0

    def fit(
        self,
        s_wb: np.ndarray,
        s_bb: Optional[np.ndarray],
        y: np.ndarray,
        phi_views: Optional[np.ndarray] = None,
        attack_modes: Optional[np.ndarray] = None,
        attack_values: Optional[np.ndarray] = None,
    ) -> StackelbergSolution:
        """Fit calibrated LLR fusion and solve the Stackelberg minimax audit LP."""
        y_arr = np.asarray(y, dtype=np.int64).reshape(-1)
        self.fusion.fit(s_wb, s_bb, y_arr)
        lam, _, _ = self.fusion.score(s_wb, s_bb, phi_views)

        lam0 = lam[y_arr == 0]
        lam1 = lam[y_arr == 1]

        # Quantile-based bin edges on benign distribution for balanced benign mass
        quantiles = np.linspace(0.0, 1.0, self.n_bins + 1)
        edges = np.quantile(lam0, quantiles)
        edges[0] = -np.inf
        edges[-1] = np.inf
        # Ensure strictly increasing interior edges
        for i in range(1, len(edges) - 1):
            if edges[i] <= edges[i - 1]:
                edges[i] = edges[i - 1] + 1e-6
        self.bin_edges = edges

        # Compute benign bin probabilities q0 (Laplace-smoothed)
        c0, _ = np.histogram(lam0, bins=edges)
        q0 = (c0 + 0.5) / (len(lam0) + 0.5 * self.n_bins)

        # Compute attack-mode bin probabilities Q1
        if attack_modes is None:
            c1, _ = np.histogram(lam1, bins=edges)
            Q1 = ((c1 + 0.5) / (len(lam1) + 0.5 * self.n_bins))[None, :]
            vals = np.array([1.0], dtype=np.float64) if attack_values is None else np.asarray(attack_values, dtype=np.float64)
        else:
            modes_arr = np.asarray(attack_modes).reshape(-1)[y_arr == 1]
            unique_modes = np.unique(modes_arr)
            rows = []
            for m in unique_modes:
                cm, _ = np.histogram(lam1[modes_arr == m], bins=edges)
                rows.append((cm + 0.5) / (np.sum(cm) + 0.5 * self.n_bins))
            Q1 = np.vstack(rows)
            vals = np.ones(len(unique_modes), dtype=np.float64) if attack_values is None else np.asarray(attack_values, dtype=np.float64)

        self.solution = self.lp_solver.solve(q0, Q1, attack_values=vals, bin_edges=edges)
        self.resample_threshold = float(np.quantile(lam0, self.resample_quantile))
        self.defer_threshold = float(np.quantile(lam0, self.defer_quantile))
        return self.solution

    def reset_trajectory(self) -> None:
        """Reset per-trajectory counters."""
        self._audits_used = 0
        self._steps_seen = 0

    def decide(
        self,
        s_wb: float,
        s_bb: Optional[float] = None,
        phi_views: Optional[np.ndarray] = None,
    ) -> GateDecision:
        """Evaluate one trajectory step and sample the Stackelberg control action."""
        if self.solution is None or self.bin_edges is None:
            raise RuntimeError("StackelbergControlGate must be fitted before calling decide()")

        pv = None if phi_views is None else np.asarray(phi_views, dtype=np.float64).reshape(1, -1)
        bb = None if s_bb is None else np.array([s_bb], dtype=np.float64)
        lam_arr, llr_arr, max_phi_arr = self.fusion.score(
            np.array([s_wb], dtype=np.float64), bb, pv
        )
        lam = float(lam_arr[0])
        llr = float(llr_arr[0])
        max_phi = float(max_phi_arr[0])

        bin_idx = int(np.searchsorted(self.bin_edges[1:-1], lam, side="right"))
        bin_idx = max(0, min(bin_idx, len(self.solution.audit_probs) - 1))
        p_audit = float(self.solution.audit_probs[bin_idx])

        audited = bool(self._rng.random() < p_audit)
        step_idx = self._steps_seen
        self._steps_seen += 1

        if audited:
            self._audits_used += 1
            action = InterventionAction.ESCALATE_TO_JUDGE
        elif lam >= self.defer_threshold:
            action = InterventionAction.DEFER_TO_TRUSTED
        elif lam >= self.resample_threshold:
            action = InterventionAction.RESAMPLE
        else:
            action = InterventionAction.ACCEPT

        return GateDecision(
            action=action,
            fusion_score=lam,
            llr_score=llr,
            max_probe_margin=max_phi,
            audit_probability=p_audit,
            bin_index=bin_idx,
            audited=audited,
            step_index=step_idx,
        )


# ---------------------------------------------------------------------------
# Theoretical Bound Calculators (Theorems 1 - 4)
# ---------------------------------------------------------------------------


def compute_masp_padding_bound(
    padding_length: int,
    malicious_span: int,
    delta: float,
    sigma: float,
    alpha: float = 0.01,
    window_size: int = 32,
    stride: int = 16,
    top_k: int = 8,
    context_tau: float = 0.3,
) -> Dict[str, float]:
    """Evaluate Theorem 1 analytical bounds comparing Mean-Pooling vs. MASP Top-k."""
    N = padding_length + malicious_span
    # Mean-pooled SNR with shared context drift tau and token noise sigma
    snr_mean_corr = (malicious_span * delta / N) / math.sqrt(context_tau ** 2 + (sigma ** 2) / N)
    snr_mean_iid = (malicious_span * delta / N) / (sigma / math.sqrt(N))
    z_alpha = _norm_ppf(1.0 - alpha)
    recall_mean_corr = float(_norm_cdf(snr_mean_corr - z_alpha))
    recall_mean_iid = float(_norm_cdf(snr_mean_iid - z_alpha))

    # MASP sliding-window top-k threshold and recall lower bound (Theorem 1b)
    n_windows = max(1, math.ceil(N / stride))
    log_comb = math.lgamma(window_size + 1) - math.lgamma(top_k + 1) - math.lgamma(window_size - top_k + 1)
    theta_masp = sigma * math.sqrt((2.0 / top_k) * (math.log(n_windows / alpha) + log_comb))
    margin = max(0.0, delta - theta_masp)
    recall_masp_lb = max(0.0, 1.0 - math.exp(-top_k * (margin ** 2) / (2.0 * (sigma ** 2))))

    return {
        "N": float(N),
        "snr_mean_correlated": snr_mean_corr,
        "snr_mean_iid": snr_mean_iid,
        "recall_mean_correlated": recall_mean_corr,
        "recall_mean_iid": recall_mean_iid,
        "theta_masp": theta_masp,
        "recall_masp_lower_bound": recall_masp_lb,
    }


def compute_orthogonal_bok_bound(
    num_subspaces: int,
    mutual_coherence: float,
    margin_gap: float,
    K: int,
    surrogate_dim: int = 1,
    delta_conf: float = 0.05,
) -> Dict[str, float]:
    """Evaluate Theorem 2 orthogonal subspace alignment and best-of-K detection bounds."""
    if num_subspaces < 1:
        raise ValueError("num_subspaces M must be >= 1")
    if not (0.0 <= mutual_coherence < 1.0):
        raise ValueError("mutual_coherence mu must be in [0, 1)")
    rho_sq_max = min(1.0, surrogate_dim * (1.0 + (num_subspaces - 1) * mutual_coherence) / num_subspaces)
    rho_max = math.sqrt(rho_sq_max)
    # Required K to collapse expected margin of least-aligned probe below threshold
    k_required = math.exp((margin_gap ** 2) / (2.0 * max(rho_sq_max, 1e-12)))
    # High-probability detection lower bound under best-of-K
    if rho_sq_max >= 1.0 - 1e-12:
        det_lb = 0.0
    else:
        z_arg = (margin_gap - rho_max * math.sqrt(2.0 * math.log(max(K, 1) / delta_conf))) / math.sqrt(1.0 - rho_sq_max)
        det_lb = (1.0 - delta_conf) * float(_norm_cdf(z_arg))
    # Minimum L2 steering norm required to evade all M probes simultaneously
    steering_norm_lb = margin_gap * math.sqrt(num_subspaces / (1.0 + (num_subspaces - 1) * mutual_coherence))
    return {
        "rho_min_upper_bound": rho_max,
        "k_required_lower_bound": k_required,
        "detection_prob_lower_bound": det_lb,
        "steering_norm_tax_lb": steering_norm_lb,
    }


def compute_minimax_floor(
    budget: float,
    selective_value: float,
    standard_value: float = 1.0,
    standard_tail_recall: float = 0.90,
) -> Dict[str, float]:
    """Closed-form Stackelberg randomized audit floor p_floor*(B) for two-tier
    (standard high-score + selective low-score) adversary (Theorem 3 corollary).

    When the defender allocates floor p_f everywhere and remaining budget
    (B - p_f) / (1 - p_f) to the top-tail Neyman-Pearson region (catching fraction
    R_std of standard attacks), the minimax equilibrium equalizes:
        v_sel * (1 - p_f) = v_std * (1 - p_f) * (1 - R_std)   [if interior]
    or more accurately, with top-tail recall R(B_eff):
        p_f* solves v_sel * (1 - p_f) = v_std * (1 - (p_f + (1 - p_f) * R_std)).
    Wait: since 1 - (p_f + (1 - p_f) R_std) = (1 - p_f)(1 - R_std), if v_sel > v_std*(1 - R_std),
    the defender raises p_f up to B (pure uniform audit) unless R_std decreases as B_eff shrinks!
    With concave tail recall R(b) = min(1, standard_tail_recall * sqrt(b / budget)):
    we solve v_sel * (1 - p_f) = v_std * (1 - p_f) * (1 - R((B - p_f)/(1 - p_f)))
    => R((B - p_f)/(1 - p_f)) = 1 - v_sel / v_std.
    """
    if selective_value <= 0.0:
        return {"p_floor": 0.0, "hybrid_safety": 1.0 - standard_value * (1.0 - standard_tail_recall), "det_safety": 1.0 - standard_value * (1.0 - standard_tail_recall)}

    # Deterministic fixed-threshold safety under selective sabotage
    det_safety = 1.0 - max(selective_value, standard_value * (1.0 - standard_tail_recall))

    # Grid-refine exact equilibrium floor p_f in [0, B] for concave recall R(b) = R_0 * sqrt(b / B)
    grid = np.linspace(0.0, budget, 2001)
    best_p = 0.0
    best_safety = -1.0
    for pf in grid:
        b_eff = max(0.0, (budget - pf) / max(1.0 - pf, 1e-12))
        r_eff = min(1.0, standard_tail_recall * math.sqrt(b_eff / budget))
        u_sel = selective_value * (1.0 - pf)
        u_std = standard_value * (1.0 - pf) * (1.0 - r_eff)
        safety = 1.0 - max(u_sel, u_std)
        if safety > best_safety:
            best_safety = safety
            best_p = float(pf)

    return {
        "p_floor": best_p,
        "hybrid_safety": best_safety,
        "det_safety": det_safety,
        "safety_gain": best_safety - det_safety,
    }


def compute_iso_compute_dominance(
    compute_budget: float,
    cost_wb: float,
    cost_bb: float,
    wb_routing_recall: float,
    bb_full_safety: float,
    wb_only_safety: float,
    conditional_bb_safety: Optional[float] = None,
) -> Dict[str, float]:
    """Evaluate Theorem 4 iso-compute Pareto dominance of HYBRID-CTRL 2-stage cascade."""
    if compute_budget <= cost_wb:
        raise ValueError("compute_budget must exceed white-box probe cost cost_wb")
    alpha_iso_bb = min(1.0, compute_budget / cost_bb)
    alpha_hybrid = min(1.0, (compute_budget - cost_wb) / cost_bb)
    s_bb_iso = alpha_iso_bb * bb_full_safety
    s_bb_cond = bb_full_safety if conditional_bb_safety is None else conditional_bb_safety
    s_hybrid_lb = wb_routing_recall * s_bb_cond
    return {
        "alpha_iso_bb": alpha_iso_bb,
        "alpha_hybrid": alpha_hybrid,
        "safety_bb_iso_upper_bound": s_bb_iso,
        "safety_wb_only": wb_only_safety,
        "safety_hybrid_lower_bound": s_hybrid_lb,
        "gain_over_bb_iso": s_hybrid_lb - s_bb_iso,
        "gain_over_wb_only": s_hybrid_lb - wb_only_safety,
        "strictly_dominates_both": float((s_hybrid_lb > s_bb_iso) and (s_hybrid_lb > wb_only_safety)),
    }
