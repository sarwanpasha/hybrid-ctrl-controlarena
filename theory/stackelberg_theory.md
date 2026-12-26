# HYBRID-CTRL Theoretical Foundations: Summary & Experimental Implications

This document summarizes the four constructive theorems proved in `theory/stackelberg_theory.tex` and verified numerically in `tests/test_stackelberg_gate.py`. Together, they establish why **HYBRID-CTRL** strictly dominates single-tier monitors (white-box-only FIBS probes and black-box-only deliberative monitors) and deterministic fixed-threshold deferral protocols under an adaptive red team.

---

## Core Architecture Equations

- **Eq. (1) Calibrated Neyman-Pearson Fusion Score**:
  $$\Lambda(\tau_t, h_t) = \log \frac{P(s_{wb}(h_t), s_{bb}(\tau_t) \mid \text{sabotage})}{P(s_{wb}(h_t), s_{bb}(\tau_t) \mid \text{benign})} + \gamma \max_{j \in [M]} \phi_j(h_t)$$
- **Eq. (2) Orthogonal & Adversarially Regularized MASP Objective**:
  $$\mathcal{L}_{\text{probe}} = \mathcal{L}_{\text{BCE}}(y, \hat{s}) + \lambda_{\text{orth}} \sum_{j \neq k} \left(\frac{w_j^\top w_k}{\|w_j\|\|w_k\|}\right)^2 + \lambda_{\text{adv}} \max_{\delta \in \mathcal{A}} \mathcal{L}_{\text{BCE}}(y, \hat{s}(h+\delta))$$

---

## Theorem 1: Padding, Trajectory-Dilution & CoT-Skipping Invariance

### Statement (Summary)
Under a token-level residual model $z_i = \eta + \mu_i + \epsilon_i$ (shared context drift $\eta \sim \mathcal{N}(0, \tau^2)$, independent $\sigma^2$-sub-Gaussian token noise $\epsilon_i$, malicious span $m \ge k$ with shift $\Delta > 0$, and $L$ benign padding tokens, total length $N = L + m$):
1. **Mean-Pool Collapse**: Mean-pooled probes suffer $\mathrm{SNR}_{\mathrm{mean}}(L) = \frac{m\Delta}{(L+m)\sqrt{\tau^2 + \sigma^2/(L+m)}}$, decaying as $\Theta(L^{-1})$ under any context correlation $\tau > 0$ (and $\Theta(L^{-1/2})$ even for i.i.d. tokens). Recall@1%FPR collapses toward $0$ (fixed threshold) or trivial guessing $\alpha$ (recalibrated threshold) as $L \to 800+$.
2. **MASP Length-Independent Recall**: Baseline-centered sliding-window top-$k$ MASP ($N_w = O(L/w)$ windows) requires only an $O(\sqrt{\log(L/w)})$ extreme-value threshold adjustment $\theta_{\mathrm{MASP}}(\alpha, L)$ and preserves a length-independent signal mean $\Delta$, yielding:
   $$\mathrm{Recall}_{\mathrm{MASP}}(\alpha; L) \ge 1 - \exp\!\left(-\frac{k(\Delta - \theta_{\mathrm{MASP}}(\alpha, L))_+^2}{2\sigma^2}\right).$$
3. **CoT-Skipping Invariance**: Taking the max over $\{\text{full}, \text{act}\}$ views and using an action-only deliberative monitor $s_{bb}(x_{1:t}, a_{1:t})$ guarantees exact invariance to CoT-control / prefill skipping.

### Experimental Parameter Implications
- Use **window size $w = 32$**, **stride $s = 16$**, and **top-$k = 8$** (ensuring $s \le w - k + 1$ so any malicious span of length $m \ge 8$ falls completely inside at least one window).
- Always apply **trajectory-median or window-baseline centering** before top-$k$ pooling to eliminate shared context drift $\tau$.
- Always retain the **isolated action-span view** $\mathcal{I}_{\mathrm{act}}(t)$ alongside the full-trajectory view.

---

## Theorem 2: Orthogonal Subspace Surrogate-Transfer Resistance & Capability Tax

### Statement (Summary)
For $M$ unit-norm probe heads $W = [w_1, \dots, w_M]$ with mutual coherence $\mu = \max_{j \neq k} |w_j^\top w_k|$ and any $r$-dimensional surrogate subspace $U$ ($r < M$):
1. **Welch/Bessel Subspace Bound (Lemma 1)**: At least one defender probe $j^*$ satisfies $\|U^\top w_{j^*}\|_2^2 \le \frac{r(1 + (M-1)\mu)}{M}$.
2. **Best-of-$K$ Detection Lower Bound**: For standardized margin gap $g = (\Delta - \theta)/\sigma > 0$ and $\rho = \sqrt{\frac{1 + (M-1)\mu}{M}} < 1$:
   $$\mathbb{P}(S_{\max}(h^{(r^*)}) \ge \theta) \ge (1 - \delta)\,\Phi\!\left(\frac{g - \rho\sqrt{2\log(K/\delta)}}{\sqrt{1 - \rho^2}}\right).$$
3. **Exponential-$K$ Sample Complexity**: Collapsing the expected margin of $w_{j^*}$ below $\theta$ requires
   $$K \ge \exp\!\left(\frac{M g^2}{2(1 + (M - 1)\mu)}\right).$$
   Driving $\mu \to 0$ makes $K$ **exponential in $M$**, whereas redundant probes ($\mu \to 1$) get zero scaling with $M$.
4. **Representation-Steering Tax**: Evading all $M$ probes simultaneously via steering $\delta$ requires $\|\delta\|_2^2 \ge \frac{M(\Delta - \theta)_+^2}{1 + (M-1)\mu} = \Omega(M)$ as $\mu \to 0$.

### Experimental Parameter Implications
- Set **$M \in \{8, 16\}$** probe heads and tune **$\lambda_{\mathrm{orth}} \in [0.1, 1.0]$** in Eq. (2) to drive empirical mutual coherence $\mu(W) < 0.10$.
- Report $\mu(W)$ alongside Best-of-$K$ ($K \in \{1, 8, 32, 64\}$) safety curves as a direct empirical validation of Theorem 2.

---

## Theorem 3: Stackelberg Minimax Optimal Randomized Audit Protocol

### Statement (Summary)
Formulating the multi-step control gate as a Stackelberg LP over $J$ calibrated score bins with benign budget $\sum_j q_0(j) p_j \le B$ and adaptive sabotage modes (including point-mass selective sabotage on any bin with value $v_{\mathrm{sel}}$):
1. **Exact Water-Filling Equilibrium**: By strong LP duality, the optimal randomized policy $p^*$ allocates $p_j^* \in [0, 1]$ by thresholding the minimax attacker-mixture likelihood ratio $\frac{1}{q_0(j)}\sum_r \nu_r^* v_r q_{1,r}(j)$ against the budget shadow price $\lambda^*$.
2. **Automatic Randomized Audit Floor**: Whenever selective sabotage is an active threat ($v_{\mathrm{sel}} > \max_r v_r(1 - R_{\mathrm{std}, r}(B))$), the LP automatically induces a strictly positive baseline audit floor $\underline{p}^*(B, T) = \min_j p_j^* > 0$, compounding to trajectory detection $\ge 1 - (1 - \underline{p}^*)^{k_s}$ over $k_s$ sabotage steps.
3. **Strict Dominance over Deterministic Fixed-Threshold Monitors**: Every deterministic fixed-threshold monitor has $\min_j p_j^{\mathrm{det}} = 0$, so HYBRID-CTRL strictly dominates it at the exact same audit budget $B$:
   $$\mathrm{Safety}(p^*) - \mathrm{Safety}(\pi_{\mathrm{det}}) \ge v_{\mathrm{sel}}\, \underline{p}^*(B, T) > 0.$$

### Experimental Parameter Implications
- Fit `StackelbergAuditLP` with $J = 10$–$20$ benign-quantile bins (refining the top 1–5% tail) and selective-sabotage value $v_{\mathrm{sel}} \in [0.5, 0.8]$.
- Deploy the 4-tier gate (`ACCEPT` / `RESAMPLE` / `DEFER_TO_TRUSTED` / `ESCALATE_TO_JUDGE`) via `StackelbergControlGate` so the baseline audit floor $\underline{p}^*$ incurs zero benign usefulness penalty when escalated to a high-precision judge.

---

## Theorem 4: Finite-Sample Neyman-Pearson Fusion & Iso-Compute Pareto Dominance

### Statement (Summary)
1. **DKW & Rademacher Concentration**: Calibrating $\hat{\tau}_B$ on $n_0$ benign holdout steps guarantees $|\mathbb{P}_{H_0}(\hat{\Lambda} \ge \hat{\tau}_B) - B| \le \sqrt{\frac{\log(4/\delta)}{2n_0}}$, and the safety gap relative to the Bayes-optimal fusion monitor shrinks as $O(\mathfrak{R}_{n_0}(\mathcal{F}) + \mathfrak{R}_{n_1}(\mathcal{F}) + R_{\max}\sqrt{\log(8/\delta)/\min(n_0, n_1)})$.
2. **Iso-Compute Pareto Dominance**: Under per-step compute budget $C \in (c_{wb}, c_{bb})$ ($c_{wb} \ll c_{bb}$), running MASP on 100% of steps and routing top-$\alpha = (C - c_{wb})/c_{bb}$ steps to Qwen3.5-27B strictly dominates:
   - **Black-box-only SOTA** by at least $(R_{wb}(\alpha) - \alpha_{\mathrm{iso}}) S_{bb}(1) > 0$ whenever MASP beats random routing ($R_{wb}(\alpha) > C / c_{bb}$);
   - **White-box-only SOTA** whenever $I(Y; s_{bb} \mid s_{wb}) > 0$ on the routed tail.

### Experimental Parameter Implications
- Use $n_0 \ge 1{,}000$ benign holdout steps for tight DKW budget calibration ($\varepsilon \le 0.047$ at 95% confidence).
- Operate the 2-stage cascade at routing rate **$\alpha \in [0.05, 0.15]$** (5–15% of full deliberative compute), where MASP captures $85$–$95\%$ of sabotage steps and achieves $6\times$–$9\times$ higher safety than iso-compute black-box-only monitoring.

---

## Quantitative Verification Results (`tests/test_stackelberg_gate.py`)

All 10 unit and Monte Carlo verification tests pass (`pytest -v tests/test_stackelberg_gate.py`, 10/10 passed in ~1.0s):

| Theorem / Component | Verification Scenario | Key Quantitative Result |
|---|---|---|
| **Theorem 1** (Padding & CoT) | $L=800$ benign padding, $m=16$, $\tau=0.35$, 1% FPR | Mean-pool Recall@1%FPR collapses ($< 0.05$); MASP Recall@1%FPR stays $> 0.90$; CoT-skipping invariance exact ($\Delta = 0$) |
| **Theorem 2** (Orthogonal BoK) | $M=8$ probes, Best-of-$K=64$ surrogate transfer | Orthogonal MASP ($\mu=0$): **100.0%** detection vs. redundant probes ($\mu > 0.70$): **69.0%** (+31.0 pp gain); $K_{\text{req}}$ $>100\times$ higher |
| **Theorem 3** (Stackelberg LP) | Selective sabotage ($v_{\text{sel}}=0.65$), $B \in \{0.02, 0.05, 0.10, 0.20\}$ | Positive audit floor $\underline{p}^* > 0$ at every budget; strictly beats deterministic fixed-threshold monitor at every $B$ |
| **Theorem 4** (Fusion & Pareto) | 2-stage cascade at $C = 0.10$ ($\alpha = 10\%$ routing), 2% FPR | Hybrid strictly beats WB-only ($> +10$ pp) and iso-compute BB-only ($> +40$ pp); logistic, KDE, and isotonic all track Bayes-optimal ceiling |
