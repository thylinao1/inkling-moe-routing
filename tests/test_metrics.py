"""Unit tests for Inkling 2 Mini constants and float64 MoE routing metrics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from inkling_moe.constants import (
    CORE_END,
    CORE_START,
    INTERMEDIATE_SIZE,
    N_EXPERTS,
    NUM_VISITS,
    flat_neuron_to_expert_unit,
    layer_pass_to_visit,
    visit_metadata,
    visit_to_layer_pass,
)
from inkling_moe.metrics import (
    benjamini_hochberg,
    coactivation_metrics,
    domain_specialization_npmi,
    exact_mean_pairwise_cosine,
    handoff_matrix_metrics,
    jsd_nats,
    paired_effect_and_wilcoxon,
    pass_specialization_stats,
    shannon_entropy_nats,
    sigmoid_probs_f64,
    topic_grouped_cv_auroc,
    topk_jaccard_rows,
)


def test_visit_layer_pass_bijection() -> None:
    seen = set()
    for v in range(NUM_VISITS):
        layer, p = visit_to_layer_pass(v)
        assert layer_pass_to_visit(layer, p) == v
        assert (layer, p) not in seen
        seen.add((layer, p))
        meta = visit_metadata(v)
        assert meta["visit"] == v
        assert meta["physical_layer"] == layer
        if v < CORE_START:
            assert meta["stage"] == "prelude"
            assert not meta["has_mlp_message"]
        elif v >= 42:
            assert meta["stage"] == "coda"
            assert not meta["has_mlp_message"]
        else:
            assert CORE_START <= layer < CORE_END
            assert meta["has_mlp_message"] == (p >= 1)
    assert visit_to_layer_pass(12) == (12, 0)
    assert visit_to_layer_pass(24) == (12, 1)
    assert visit_to_layer_pass(36) == (12, 2)
    assert visit_to_layer_pass(47) == (23, 0)


def test_flat_neuron_mapping() -> None:
    assert flat_neuron_to_expert_unit(0) == (0, 0)
    assert flat_neuron_to_expert_unit(INTERMEDIATE_SIZE) == (1, 0)
    assert flat_neuron_to_expert_unit(127 * INTERMEDIATE_SIZE + 1151) == (127, 1151)


def test_nan_rejected_everywhere() -> None:
    bad = np.array([[0.1, float("nan")]])
    with pytest.raises(ValueError, match="non-finite"):
        sigmoid_probs_f64(bad)
    with pytest.raises(ValueError, match="non-finite"):
        benjamini_hochberg(np.array([0.01, float("nan")]))


def test_jaccard_jsd_and_entropy() -> None:
    a = np.array([[0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 4, 5, 6, 7]])
    b = np.array([[0, 1, 2, 3, 4, 5, 6, 7], [4, 5, 6, 7, 8, 9, 10, 11]])
    j = topk_jaccard_rows(a, b, n_experts=N_EXPERTS)
    np.testing.assert_allclose(j, [1.0, 4.0 / 12.0])

    u = np.full((1, 8), 1.0 / 8.0)
    np.testing.assert_allclose(shannon_entropy_nats(u), [math.log(8.0)])
    np.testing.assert_allclose(jsd_nats(u, u), [0.0], atol=1e-12)
    p = np.array([[1.0, 0.0]])
    q = np.array([[0.0, 1.0]])
    np.testing.assert_allclose(jsd_nats(p, q), [math.log(2.0)], atol=1e-9)


def test_bh_fdr_exact() -> None:
    p = np.array([0.001, 0.04, 0.03, 0.50])
    q = benjamini_hochberg(p)
    # Sorted: 0.001*4/1=0.004, 0.03*4/2=0.06, 0.04*4/3=0.05333 -> monotonic -> 0.05333, 0.50*4/4=0.50
    expected = np.array([0.004, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.50])
    np.testing.assert_allclose(q, expected, rtol=1e-12)


def test_pass_specialization_and_handoff() -> None:
    counts = np.array([[100, 100, 100], [300, 0, 0], [50000, 0, 0]])
    res = pass_specialization_stats(counts, total_tokens=77069)
    assert res["chi2_stat"][0] == pytest.approx(0.0)
    assert res["p_value"][0] == pytest.approx(1.0)
    assert res["p_value"][1] < 1e-50
    assert res["dominant_pass"][1] == 0
    # Extreme chi2 must not underflow p_value to exact 0.0 and must carry finite exact log10_p_value
    assert res["p_value"][2] > 0.0
    assert math.isfinite(float(res["log10_p_value"][2]))
    assert res["log10_p_value"][2] == pytest.approx(-float(res["chi2_stat"][2]) / (2.0 * math.log(10.0)))
    assert res["log10_p_value"][2] < -1000.0
    q = benjamini_hochberg(res["p_value"])
    assert q[2] > 0.0

    hc = np.array([[80, 20], [10, 90]])
    src = np.array([100, 100])
    dst = np.array([90, 110])
    h = handoff_matrix_metrics(hc, src, dst, total_tokens=200)
    assert h["cond_prob"][0, 0] == pytest.approx(0.8)
    assert h["lift"][0, 0] == pytest.approx(0.8 / (90 / 200))


def test_domain_specialization_and_coactivation() -> None:
    # 2 domains, 4 experts, top_k=2; expert 0 only fires in domain 0
    counts = np.array([[100, 50, 50, 0], [0, 50, 50, 100]])
    totals = np.array([100, 100])
    ds = domain_specialization_npmi(counts, totals, top_k=2)
    assert ds["effective_domains"][0] == pytest.approx(1.0, abs=1e-6)
    assert ds["effective_domains"][1] == pytest.approx(2.0, abs=1e-6)
    assert ds["dominant_domain"][0] == 0
    assert ds["dominant_domain"][3] == 1

    cooc = np.array([[50, 50], [50, 50]])
    marg = np.array([50, 50])
    ca = coactivation_metrics(cooc, marg, total_tokens=200)
    assert ca["cond_prob"][0, 1] == pytest.approx(1.0)
    assert ca["pmi"][0, 1] == pytest.approx(math.log((50 / 200) / ((50 / 200) ** 2)))


def test_exact_pairwise_cosine_matches_bruteforce() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(40, 16))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    sim = x @ x.T
    brute = float((np.sum(sim) - np.trace(sim)) / (40 * 39))
    fast = exact_mean_pairwise_cosine(x)
    assert fast == pytest.approx(brute, rel=1e-12, abs=1e-12)


def test_paired_wilcoxon_and_grouped_cv() -> None:
    rng = np.random.default_rng(123)
    b = rng.normal(0.0, 1.0, size=(50, 4))
    h = b + rng.normal(0.0, 0.3, size=(50, 4))
    h[:, 0] += 1.0
    res = paired_effect_and_wilcoxon(h, b)
    assert res["q_value"][0] < 1e-6
    assert res["cohens_dz"][0] > 2.0
    assert res["q_value"][1] > 0.05

    # Grouped CV
    X = rng.normal(size=(100, 8))
    y = np.array([0, 1] * 50)
    groups = np.repeat(np.arange(50), 2)
    X[y == 1, 0] += 2.0
    cv = topic_grouped_cv_auroc(X, y, groups, n_splits=5)
    assert cv["oof_auroc"] > 0.90
    assert cv["n_folds"] == 5
