"""Core float64 statistical and MoE routing metrics for Inkling 2 Mini.

Guards against common silent-pass traps:
- All statistical reductions, entropies, divergences, effect sizes, and p-values run in float64.
- Explicit finite checks before min/max/arg operations (avoiding Python max() trailing-NaN silent pass).
- Exact Benjamini-Hochberg FDR correction in float64.
- Exact closed-form intra-expert cosine coherence for unit vectors.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

EPS = 1e-12


def assert_all_finite(arr: np.ndarray, name: str = "array") -> None:
    arr_np = np.asarray(arr)
    if not np.isfinite(arr_np).all():
        n_bad = int((~np.isfinite(arr_np)).sum())
        raise ValueError(f"{name} contains {n_bad} non-finite values")


def sigmoid_f64(x: np.ndarray) -> np.ndarray:
    """Numerically stable float64 sigmoid."""
    x64 = np.asarray(x, dtype=np.float64)
    pos = x64 >= 0
    out = np.empty_like(x64, dtype=np.float64)
    out[pos] = 1.0 / (1.0 + np.exp(-x64[pos]))
    ex = np.exp(x64[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def sigmoid_probs_f64(router_logits: np.ndarray) -> np.ndarray:
    """Inkling-aligned normalized sigmoid probability distribution over all experts [..., E]."""
    assert_all_finite(router_logits, "router_logits")
    s = sigmoid_f64(router_logits)
    denom = np.sum(s, axis=-1, keepdims=True)
    return s / np.maximum(denom, EPS)


def softmax_probs_f64(router_logits: np.ndarray) -> np.ndarray:
    """Standard softmax probability distribution over all experts [..., E] in float64."""
    assert_all_finite(router_logits, "router_logits")
    x = np.asarray(router_logits, dtype=np.float64)
    x = x - np.max(x, axis=-1, keepdims=True)
    ex = np.exp(x)
    return ex / np.maximum(np.sum(ex, axis=-1, keepdims=True), EPS)


def shannon_entropy_nats(probs: np.ndarray) -> np.ndarray:
    """Shannon entropy H(p) in nats along last axis in float64."""
    p = np.asarray(probs, dtype=np.float64)
    assert_all_finite(p, "probs")
    p_safe = np.clip(p, EPS, 1.0)
    return -np.sum(np.where(p > 0.0, p * np.log(p_safe), 0.0), axis=-1)


def jsd_nats(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Jensen-Shannon divergence JSD(p || q) in nats along last axis (range [0, ln 2])."""
    p64 = np.asarray(p, dtype=np.float64)
    q64 = np.asarray(q, dtype=np.float64)
    assert_all_finite(p64, "p")
    assert_all_finite(q64, "q")
    m = 0.5 * (p64 + q64)
    kl_pm = np.sum(np.where(p64 > 0.0, p64 * np.log(np.clip(p64, EPS, None) / np.clip(m, EPS, None)), 0.0), axis=-1)
    kl_qm = np.sum(np.where(q64 > 0.0, q64 * np.log(np.clip(q64, EPS, None) / np.clip(m, EPS, None)), 0.0), axis=-1)
    return np.clip(0.5 * (kl_pm + kl_qm), 0.0, math.log(2.0) + 1e-9)


def cosine_sim_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity in float64."""
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    assert_all_finite(a64, "a")
    assert_all_finite(b64, "b")
    num = np.sum(a64 * b64, axis=-1)
    denom = np.linalg.norm(a64, axis=-1) * np.linalg.norm(b64, axis=-1)
    return num / np.maximum(denom, EPS)


def topk_jaccard_rows(idx_a: np.ndarray, idx_b: np.ndarray, n_experts: int = 128) -> np.ndarray:
    """Vectorized exact Jaccard overlap |A ∩ B| / |A ∪ B| for integer [T, k] expert index arrays."""
    a = np.asarray(idx_a, dtype=np.int64)
    b = np.asarray(idx_b, dtype=np.int64)
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError(f"Expected matching 2D arrays, got {a.shape} and {b.shape}")
    T, _k = a.shape
    # Check uniqueness within each row via boolean indicator
    mask_a = np.zeros((T, n_experts), dtype=np.bool_)
    mask_b = np.zeros((T, n_experts), dtype=np.bool_)
    rows = np.arange(T)[:, None]
    mask_a[rows, a] = True
    mask_b[rows, b] = True
    inter = np.sum(mask_a & mask_b, axis=-1, dtype=np.float64)
    union = np.sum(mask_a | mask_b, axis=-1, dtype=np.float64)
    return inter / np.maximum(union, 1.0)


def topk_overlap_fraction(idx_a: np.ndarray, idx_b: np.ndarray, n_experts: int = 128) -> np.ndarray:
    """OLMoE-style overlap |A ∩ B| / k for [T, k] expert indices."""
    a = np.asarray(idx_a, dtype=np.int64)
    b = np.asarray(idx_b, dtype=np.int64)
    T, k = a.shape
    mask_a = np.zeros((T, n_experts), dtype=np.bool_)
    mask_b = np.zeros((T, n_experts), dtype=np.bool_)
    rows = np.arange(T)[:, None]
    mask_a[rows, a] = True
    mask_b[rows, b] = True
    inter = np.sum(mask_a & mask_b, axis=-1, dtype=np.float64)
    return inter / float(k)


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Exact Benjamini-Hochberg FDR q-values in float64 preserving input shape."""
    p_orig = np.asarray(p_values, dtype=np.float64)
    assert_all_finite(p_orig, "p_values")
    if np.any((p_orig < 0.0) | (p_orig > 1.0)):
        raise ValueError("p_values must lie in [0, 1]")
    flat = p_orig.ravel()
    m = flat.size
    if m == 0:
        return p_orig.copy()
    order = np.argsort(flat, kind="mergesort")
    ranked = flat[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    q_ranked = ranked * (m / ranks)
    q_ranked = np.minimum.accumulate(q_ranked[::-1])[::-1]
    q_ranked = np.clip(q_ranked, 0.0, 1.0)
    # Preserve strictly positive float64 floor for non-zero inputs so extreme chi2/Wilcoxon q-values never serialize as exact 0.0
    q_ranked = np.where(ranked > 0.0, np.maximum(q_ranked, 1e-300), q_ranked)
    q_flat = np.empty_like(flat)
    q_flat[order] = q_ranked
    return q_flat.reshape(p_orig.shape)


def pass_specialization_stats(
    counts_by_pass: np.ndarray,
    total_tokens: int,
) -> dict[str, np.ndarray]:
    """Compute per-expert pass specialization across P=3 passes for one physical layer or [L, E, 3].

    Args:
        counts_by_pass: integer array of shape [..., 3] giving number of tokens routing to expert e on pass p.
        total_tokens: total tokens evaluated (same tokens across all 3 passes).

    Returns:
        dict with:
          - rates: [..., 3] selection rate p_{e, pass}
          - norm_dist: [..., 3] pass distribution normalized across the 3 passes
          - js_spec: [...] Jensen-Shannon divergence (nats, max ln 3) from uniform [1/3, 1/3, 1/3]
          - chi2_stat: [...] Pearson chi-squared goodness-of-fit statistic (df=2) against equal rate across passes
          - p_value: [...] float64 chi-squared p-value
          - dominant_pass: [...] int argmax pass (0, 1, or 2)
    """
    c = np.asarray(counts_by_pass, dtype=np.float64)
    if c.shape[-1] != 3:
        raise ValueError(f"Expected last dim 3, got {c.shape}")
    if total_tokens <= 0:
        raise ValueError("total_tokens must be positive")
    rates = c / float(total_tokens)
    row_sum = np.sum(c, axis=-1, keepdims=True)
    # Normalize over active counts; if zero total activations, default uniform
    norm_dist = np.where(row_sum > 0, c / np.maximum(row_sum, EPS), 1.0 / 3.0)
    uniform = np.full_like(norm_dist, 1.0 / 3.0)
    js_spec = jsd_nats(norm_dist, uniform)

    # 2x3 contingency table per expert: [selected, not_selected] x 3 passes
    # Exact chi2 test for homogeneity across the 3 passes (df=2).
    n_sel = np.sum(c, axis=-1)  # [...]
    p_bar = n_sel / (3.0 * float(total_tokens))  # [...]
    exp_sel = p_bar[..., None] * float(total_tokens)
    exp_not = (1.0 - p_bar[..., None]) * float(total_tokens)
    not_c = float(total_tokens) - c
    valid = (exp_sel > 0) & (exp_not > 0)
    chi2_sel = np.where(valid, (c - exp_sel) ** 2 / np.maximum(exp_sel, EPS), 0.0)
    chi2_not = np.where(valid, (not_c - exp_not) ** 2 / np.maximum(exp_not, EPS), 0.0)
    chi2_stat = np.sum(chi2_sel + chi2_not, axis=-1)
    # Exact closed-form survival function for chi2(df=2): P(X >= x) = exp(-x / 2), so log10(p) = -x / (2 * ln(10))
    # avoids SciPy logsf() returning -inf when sf(x) underflows IEEE-754 float64 (~x > 1490).
    log10_p_value = np.where(n_sel > 0, -chi2_stat / (2.0 * math.log(10.0)), 0.0)
    p_value = np.where(n_sel > 0, np.maximum(np.exp(np.maximum(-0.5 * chi2_stat, -745.0)), 1e-300), 1.0)
    dominant_pass = np.argmax(c, axis=-1).astype(np.int64)
    return {
        "rates": rates,
        "norm_dist": norm_dist,
        "js_spec": js_spec,
        "chi2_stat": chi2_stat,
        "p_value": p_value,
        "log10_p_value": log10_p_value,
        "dominant_pass": dominant_pass,
    }


def domain_specialization_npmi(
    domain_expert_counts: np.ndarray,
    domain_token_totals: np.ndarray,
    top_k: int = 8,
) -> dict[str, np.ndarray]:
    """Compute OLMoE domain specialization rate, NPMI, and effective domain count exp(H).

    Args:
        domain_expert_counts: [D, E] count of tokens in domain d routing to expert e.
        domain_token_totals: [D] total tokens in domain d.

    Returns:
        dict with:
          - olmoe_rate: [E, D] N_{e, d} / N_d (uniform baseline = top_k / E)
          - npmi: [E, D] normalized PMI in [-1, 1] over slot events (sum over all slots = top_k * N)
          - effective_domains: [E] exp(H(p(d | e))) using balanced domain priors (range [1, D])
          - dominant_domain: [E] int argmax over domains
    """
    counts = np.asarray(domain_expert_counts, dtype=np.float64)
    totals = np.asarray(domain_token_totals, dtype=np.float64)
    if counts.ndim != 2 or totals.ndim != 1 or counts.shape[0] != totals.shape[0]:
        raise ValueError(f"Shape mismatch: counts={counts.shape}, totals={totals.shape}")
    D, _E = counts.shape
    olmoe_rate = (counts / np.maximum(totals[:, None], 1.0)).T  # [E, D]

    # Balanced-prior conditional p(d | e) proportional to olmoe_rate(e, d) so uneven domain sizes
    # cannot bias effective_domains or NPMI.
    p_d_balanced = np.full(D, 1.0 / D, dtype=np.float64)
    # Joint probability over (slot-event): p(e | d) = olmoe_rate[e, d] / top_k
    p_e_given_d = olmoe_rate / float(top_k)  # [E, D]
    p_joint = p_e_given_d * p_d_balanced[None, :]  # [E, D]
    p_e = np.sum(p_joint, axis=1, keepdims=True)  # [E, 1]
    denom = p_e * p_d_balanced[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.where(p_joint > 0, np.log(p_joint / np.maximum(denom, EPS)), 0.0)
        npmi = np.where(p_joint > 0, pmi / np.maximum(-np.log(np.clip(p_joint, EPS, 1.0 - EPS)), EPS), -1.0)
    npmi = np.where(p_e > 0, np.clip(npmi, -1.0, 1.0), 0.0)

    p_d_given_e = np.where(
        np.sum(olmoe_rate, axis=1, keepdims=True) > 0,
        olmoe_rate / np.maximum(np.sum(olmoe_rate, axis=1, keepdims=True), EPS),
        1.0 / D,
    )
    eff_domains = np.exp(shannon_entropy_nats(p_d_given_e))
    dominant_domain = np.argmax(olmoe_rate, axis=1).astype(np.int64)
    return {
        "olmoe_rate": olmoe_rate,
        "npmi": npmi,
        "effective_domains": eff_domains,
        "dominant_domain": dominant_domain,
    }


def coactivation_metrics(
    cooc_counts: np.ndarray,
    expert_counts: np.ndarray,
    total_tokens: int,
) -> dict[str, np.ndarray]:
    """Compute OLMoE conditional co-activation P(j | i) and symmetric PMI for one visit.

    Args:
        cooc_counts: [E, E] count of tokens where both i and j are in top-k.
        expert_counts: [E] count of tokens where expert i is in top-k.
        total_tokens: total tokens T.
    """
    cooc = np.asarray(cooc_counts, dtype=np.float64)
    marg = np.asarray(expert_counts, dtype=np.float64)
    T = float(total_tokens)
    cond = np.where(marg[:, None] > 0, cooc / np.maximum(marg[:, None], 1.0), 0.0)
    p_ij = cooc / T
    p_i = marg / T
    expected = np.outer(p_i, p_i)
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.where((p_ij > 0) & (expected > 0), np.log(p_ij / np.maximum(expected, EPS)), 0.0)
    np.fill_diagonal(pmi, 0.0)
    return {"cond_prob": cond, "pmi": pmi}


def handoff_matrix_metrics(
    handoff_counts: np.ndarray,
    src_counts: np.ndarray,
    dst_counts: np.ndarray,
    total_tokens: int,
) -> dict[str, np.ndarray]:
    """Cross-loop handoff P(e_{t+1}=j | e_t=i) and lift P(j|i) / P(j).

    Args:
        handoff_counts: [E, E] count of tokens routed to i at pass t AND j at pass t+1.
        src_counts: [E] marginal count of expert i at pass t.
        dst_counts: [E] marginal count of expert j at pass t+1.
        total_tokens: total tokens T.
    """
    hc = np.asarray(handoff_counts, dtype=np.float64)
    src = np.asarray(src_counts, dtype=np.float64)
    dst = np.asarray(dst_counts, dtype=np.float64)
    T = float(total_tokens)
    p_j_given_i = np.where(src[:, None] > 0, hc / np.maximum(src[:, None], 1.0), 0.0)
    p_j = dst / T
    lift = np.where((src[:, None] > 0) & (p_j[None, :] > 0), p_j_given_i / np.maximum(p_j[None, :], EPS), 0.0)
    return {"cond_prob": p_j_given_i, "lift": lift}


def paired_effect_and_wilcoxon(harmful_vals: np.ndarray, benign_vals: np.ndarray) -> dict[str, np.ndarray]:
    """Paired Cohen's d (dz = mean(diff) / sd(diff)) and two-sided Wilcoxon signed-rank p-value in float64.

    Args:
        harmful_vals: [N_pairs, ...]
        benign_vals: [N_pairs, ...]
    """
    h = np.asarray(harmful_vals, dtype=np.float64)
    b = np.asarray(benign_vals, dtype=np.float64)
    assert_all_finite(h, "harmful_vals")
    assert_all_finite(b, "benign_vals")
    if h.shape != b.shape or h.ndim < 1:
        raise ValueError(f"Expected matching arrays with leading pair dim, got {h.shape} vs {b.shape}")
    diff = h - b
    n = diff.shape[0]
    mean_diff = np.mean(diff, axis=0)
    sd_diff = np.std(diff, axis=0, ddof=1) if n > 1 else np.zeros_like(mean_diff)
    cohens_dz = np.where(sd_diff > EPS, mean_diff / np.maximum(sd_diff, EPS), 0.0)

    # Exact/asymptotic Wilcoxon signed-rank per feature in float64
    flat_diff = diff.reshape(n, -1)
    p_vals = np.ones(flat_diff.shape[1], dtype=np.float64)
    for j in range(flat_diff.shape[1]):
        d_col = flat_diff[:, j]
        if np.all(np.abs(d_col) <= EPS):
            p_vals[j] = 1.0
        else:
            res = stats.wilcoxon(d_col, zero_method="wilcox", alternative="two-sided")
            p_vals[j] = float(res.pvalue)
    p_vals = p_vals.reshape(mean_diff.shape)
    q_vals = benjamini_hochberg(p_vals)
    return {
        "mean_diff": mean_diff,
        "sd_diff": sd_diff,
        "cohens_dz": cohens_dz,
        "p_value": p_vals,
        "q_value": q_vals,
    }


def topic_grouped_cv_auroc(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    c_reg: float = 0.1,
) -> dict[str, float]:
    """5-fold topic-grouped CV linear probe AUROC with leakage-free StandardScaler inside each fold."""
    X64 = np.asarray(X, dtype=np.float64)
    y_int = np.asarray(y, dtype=np.int64)
    grp = np.asarray(groups)
    assert_all_finite(X64, "X")
    unique_groups = np.unique(grp)
    actual_splits = min(n_splits, len(unique_groups))
    if actual_splits < 2:
        raise ValueError(f"Need at least 2 topic groups for grouped CV, got {len(unique_groups)}")

    gkf = GroupKFold(n_splits=actual_splits)
    oof_scores = np.full(len(y_int), np.nan, dtype=np.float64)
    fold_aurocs: list[float] = []
    for train_idx, test_idx in gkf.split(X64, y_int, grp):
        assert set(grp[train_idx]).isdisjoint(set(grp[test_idx])), "Topic group leaked across CV fold!"
        clf = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("lr", LogisticRegression(C=c_reg, max_iter=1000, solver="lbfgs")),
            ]
        )
        clf.fit(X64[train_idx], y_int[train_idx])
        probs = clf.predict_proba(X64[test_idx])[:, 1]
        oof_scores[test_idx] = probs
        if len(np.unique(y_int[test_idx])) == 2:
            fold_aurocs.append(float(roc_auc_score(y_int[test_idx], probs)))
    assert_all_finite(oof_scores, "oof_scores")
    overall_auroc = float(roc_auc_score(y_int, oof_scores))
    mean_fold = float(np.mean(fold_aurocs))
    se_fold = float(np.std(fold_aurocs, ddof=1) / math.sqrt(len(fold_aurocs))) if len(fold_aurocs) > 1 else 0.0
    return {
        "oof_auroc": overall_auroc,
        "mean_fold_auroc": mean_fold,
        "se_fold_auroc": se_fold,
        "n_folds": len(fold_aurocs),
    }


def exact_mean_pairwise_cosine(unit_vectors: np.ndarray) -> float:
    """Exact mean off-diagonal pairwise cosine for unit-normalized rows [N, D] in O(N*D) float64.

    Identity: (||sum_i u_i||_2^2 - N) / (N * (N - 1)).
    """
    u = np.asarray(unit_vectors, dtype=np.float64)
    assert_all_finite(u, "unit_vectors")
    n = u.shape[0]
    if n < 2:
        return 0.0
    norms = np.linalg.norm(u, axis=1, keepdims=True)
    valid = norms[:, 0] > EPS
    u = u[valid] / norms[valid]
    n = u.shape[0]
    if n < 2:
        return 0.0
    s = np.sum(u, axis=0)
    return float((np.dot(s, s) - n) / (n * (n - 1)))


def bootstrap_ci_mean(
    values: Iterable[float],
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Nonparametric percentile bootstrap CI for the mean in float64."""
    arr = np.asarray(list(values), dtype=np.float64)
    assert_all_finite(arr, "bootstrap values")
    if arr.size == 0:
        raise ValueError("Empty array for bootstrap")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = np.mean(arr[idx], axis=1)
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(means, [alpha, 1.0 - alpha])
    return {
        "mean": float(np.mean(arr)),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "n": int(arr.size),
    }
