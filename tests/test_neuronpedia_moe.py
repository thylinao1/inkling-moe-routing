"""Regression tests for Neuronpedia MoE bundle helpers (triggers, hub-free lift, summaries)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from analyze_part0_parity import aligned_weight_max_abs, top1_by_weight
from build_neuronpedia_moe_bundle import compute_partner_list, compute_token_triggers
from summarize_experts_soclaas import clean_summary, validate_summary


def test_partner_list_eliminates_universal_hubs_and_self() -> None:
    # Total 10,000 tokens. Expert 0 fires on 1,000 tokens (10%).
    # Expert 1 is a 99.9% universal hub (9,990 tokens) -> co-occurs with E0 999 times (cond=0.999, lift=1.000).
    # Expert 2 is a genuine semantic partner firing on 500 tokens total, co-occurring with E0 300 times (cond=0.30, lift=6.0).
    # Expert 3 is noisy (count=10 < min_count=25).
    total = 10_000
    dst_counts = np.zeros(8, dtype=np.int64)
    dst_counts[0] = 1_000
    dst_counts[1] = 9_990
    dst_counts[2] = 500
    dst_counts[3] = 20

    joint = np.zeros(8, dtype=np.int64)
    joint[0] = 1_000  # self
    joint[1] = 999  # universal hub (lift = 1.0)
    joint[2] = 300  # genuine partner (lift = 6.0)
    joint[3] = 10  # below min_count

    partners = compute_partner_list(joint, src_count=1_000.0, dst_counts=dst_counts, total_tokens=total, self_expert=0)
    assert [p["expert"] for p in partners] == [2]
    assert partners[0]["cond_prob"] == 0.3
    assert partners[0]["lift"] == 6.0


def test_token_triggers_respect_ok_mask_and_rank_by_kl_gain() -> None:
    # Expert rate p_e = 0.05.
    # Tok 0: pos0-excluded (ok=False) despite 100% rate.
    # Tok 1: clean, 80/100 (rate=0.80, lift=16.0).
    # Tok 2: clean, 3/5 (count < 5 -> excluded).
    # Tok 3: clean, 10/200 (rate=0.05, lift=1.0 -> excluded).
    counts = np.array([100, 80, 3, 10], dtype=np.int64)
    totals = np.array([100, 100, 5, 200], dtype=np.int64)
    ok_mask = np.array([False, True, True, True], dtype=bool)
    vocab = ["Problem", " return", "rare", " the"]
    trigs = compute_token_triggers(counts, totals, ok_mask, p_expert=0.05, vocab_tokens=vocab)
    assert len(trigs) == 1
    assert trigs[0]["token"] == " return"
    assert trigs[0]["lift"] == 16.0
    assert trigs[0]["count"] == 80


def test_summary_cleaner_and_validator() -> None:
    assert clean_summary("  coercion, safety threats — and help requests! ") == "Coercion, safety threats , and help requests" or (
        "Coercion" in clean_summary("  coercion, safety threats — and help requests! ")
        and "—" not in clean_summary("  coercion, safety threats — and help requests! ")
        and "!" not in clean_summary("  coercion, safety threats — and help requests! ")
    )
    assert validate_summary("Coercion, safety threats, and help requests", is_dormant=False) == []
    assert "banned_word" in validate_summary("Remarkable hub for code syntax", is_dormant=False)
    assert "em_en_dash" in validate_summary("Code syntax — Python functions", is_dormant=False)
    assert "raw_jargon" in validate_summary("High NPMI code routing expert", is_dormant=False)
    assert validate_summary("Dormant on this visit (no scored neurons)", is_dormant=True) == []


def test_part0_parity_helpers_are_permutation_invariant() -> None:
    # Simulate vLLM (descending) vs PyTorch eager (arbitrary/unsorted) top-8 expert slots.
    ei_a = np.array([[83, 88, 61, 31], [12, 5, 9, 2]], dtype=np.int64)
    ew_a = np.array([[2.22, 2.26, 2.13, 0.64], [3.10, 1.50, 0.90, 0.50]], dtype=np.float64)
    perm = np.array([3, 2, 0, 1])
    ei_b = ei_a[:, perm]
    ew_b = ew_a[:, perm]
    assert np.array_equal(top1_by_weight(ei_a, ew_a), np.array([88, 12]))
    assert np.array_equal(top1_by_weight(ei_b, ew_b), np.array([88, 12]))
    assert aligned_weight_max_abs(ei_a, ew_a, ei_b, ew_b, n_experts=128) == 0.0
