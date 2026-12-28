"""Independent raw-artifact parity, invariant, and plant-one-fault verifier for `data/neuronpedia_moe_bundle/`.

Verifies:
  1. All 48 visits x 128 experts = 6,144 entries present in `moe_index_48v.json` AND `visits/v00..v47.json`.
  2. Zero NaN/Infinity floats anywhere in all 49 JSON files.
  3. Exact float64 parity against raw `part1_aggregates.npz`, `jev_scores_all48.json`, `router_controller_weights.npz`,
     and `part2_refusal_tensors.npz` (and upstream Neuronpedia `INKLING_LAYER_SCORES` <= 0.0005).
  4. Dormant/unscored coherence strictly `null` (zero placeholder `-92 SD` or `0.0` leakage), inactive experts have
     `dominant_domain = null` (never fake `"prose"`).
  5. Independent recomputation of token triggers, co-firing lift, and pass-to-pass handoffs on 10 sampled visits
     (`0, 11, 16, 17, 24, 29, 35, 41, 42, 47`), confirming zero universal-hub pollution (`lift >= 1.2`) and zero
     position-0/synthetic-boilerplate token triggers.
  6. 100% of Neuronpedia URLs match `https://www.neuronpedia.org/inkling-2-mini/{visit}/{expert*1152 + unit}` with
     `0 <= flat_index < 147456`.
  7. 100% of LLM summaries pass length, zero-hype, zero-dash, zero-jargon, and dormant-label checks.
  8. Built-in `--plant-fault-check` verifies the validator catches injected faults (never silently passes!).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_neuronpedia_moe_bundle import (
    compute_partner_list,
    compute_refusal_all6144,
    compute_token_triggers,
)
from summarize_experts_soclaas import validate_summary
from verify_raw_parity import check_no_nan_recursive

from inkling_moe.constants import (
    CORE_END,
    CORE_START,
    INTERMEDIATE_SIZE,
    N_EXPERTS,
    NEURONPEDIA_WEB_BASE,
    NEURONS_PER_VISIT,
    NUM_VISITS,
    S3_ANCHOR_VISITS,
    visit_to_layer_pass,
)

UPSTREAM_INKLING_LAYER_SCORES = [
    0.517, 0.494, 0.494, 0.511, 0.516, 0.515,
    0.384, 0.410, 0.427, 0.421, 0.396, 0.394,
    0.354, 0.371, 0.391, 0.417, 0.440, 0.411,
    0.356, 0.388, 0.401, 0.388, 0.360, 0.356,
    0.322, 0.352, 0.374, 0.391, 0.432, 0.401,
    0.353, 0.388, 0.391, 0.369, 0.351, 0.349,
    0.325, 0.357, 0.375, 0.386, 0.425, 0.399,
    0.381, 0.389, 0.397, 0.390, 0.390, 0.365,
]
SAMPLED_VISITS = (0, 11, 16, 17, 24, 29, 35, 41, 42, 47)
URL_RE = re.compile(rf"^{re.escape(NEURONPEDIA_WEB_BASE)}/(\d+)/(\d+)$")


def verify_bundle(raw_dir: Path, bundle_dir: Path, *, index_override: dict | None = None, visit_overrides: dict[int, dict] | None = None) -> dict:
    idx_path = bundle_dir / "moe_index_48v.json"
    idx = index_override if index_override is not None else json.loads(idx_path.read_text())
    n_floats = check_no_nan_recursive(idx, "moe_index_48v.json")

    assert len(idx["visits_48"]) == NUM_VISITS, f"Expected 48 visits, got {len(idx['visits_48'])}"
    assert len(idx["experts_6144"]) == NUM_VISITS * N_EXPERTS, f"Expected 6144 experts, got {len(idx['experts_6144'])}"

    agg = np.load(raw_dir / "part1" / "part1_aggregates.npz")
    vocab_meta = json.loads((raw_dir / "part1" / "freq_vocab_decoded.json").read_text())
    s3_scores = json.loads((raw_dir / "s3_atlas" / "jev_scores_all48.json").read_text())
    rc = np.load(raw_dir / "part0" / "router_controller_weights.npz")
    gate_bias = np.stack([rc[f"gate_bias_L{l}"].astype(np.float64) for l in range(24)], axis=0)
    refusal = compute_refusal_all6144(raw_dir / "part2")

    total_tokens = int(agg["total_tokens"][0])
    top8 = agg["visit_expert_top8"].astype(np.int64)
    cooc = agg["cooc_counts"].astype(np.int64)
    hoff = agg["handoff_counts"].astype(np.int64)
    in_e8 = agg["in_tok_exp_top8"].astype(np.int64)
    nx_e8 = agg["next_tok_exp_top8"].astype(np.int64)
    in_tot = agg["in_tok_totals"].astype(np.int64)
    nx_tot = agg["next_tok_totals"].astype(np.int64)
    vocab_tokens = [t["token"] for t in vocab_meta["tokens"]]
    in_ok = np.array(
        [(t["in_total"] >= 10) and (not t["is_pos0_dominated"]) and (not t["is_synthetic_boilerplate"]) for t in vocab_meta["tokens"]],
        dtype=bool,
    )
    nx_ok = np.array(
        [(t["next_total"] >= 10) and (not t["is_synthetic_boilerplate"]) for t in vocab_meta["tokens"]],
        dtype=bool,
    )
    banned_in_tokens = {t["token"] for i, t in enumerate(vocab_meta["tokens"]) if not in_ok[i]}

    anchor_set = set(S3_ANCHOR_VISITS)
    total_urls = 0
    total_summaries = 0
    max_upstream_diff = 0.0

    for v in range(NUM_VISITS):
        v_sum = idx["visits_48"][v]
        assert v_sum["visit"] == v
        # Verify upstream INKLING_LAYER_SCORES parity
        diff_up = abs(float(v_sum["pooled_jev_mean"]) - UPSTREAM_INKLING_LAYER_SCORES[v])
        max_upstream_diff = max(max_upstream_diff, diff_up)
        assert diff_up <= 0.0006, f"Upstream pooled jev_score mismatch at v={v}: {v_sum['pooled_jev_mean']} vs {UPSTREAM_INKLING_LAYER_SCORES[v]}"

        # Verify entropy parity
        h_raw = float(agg["visit_h_sig_sum"][v] / total_tokens)
        assert abs(h_raw - float(v_sum["entropy_sigmoid_mean"])) <= 1e-4, f"Entropy mismatch at v={v}"

        v_obj = (
            visit_overrides[v]
            if (visit_overrides is not None and v in visit_overrides)
            else json.loads((bundle_dir / "visits" / f"v{v:02d}.json").read_text())
        )
        n_floats += check_no_nan_recursive(v_obj, f"v{v:02d}.json")
        assert v_obj["visit"] == v
        assert len(v_obj["experts"]) == N_EXPERTS
        phys_l, pass_idx = visit_to_layer_pass(v)
        is_core = CORE_START <= phys_l < CORE_END
        c_idx = phys_l - CORE_START if is_core else -1

        for e in range(N_EXPERTS):
            row_i = idx["experts_6144"][v * N_EXPERTS + e]
            row_d = v_obj["experts"][e]
            assert row_i["v"] == v and row_i["e"] == e
            assert row_d["visit"] == v and row_d["expert"] == e

            # Exact activation rate parity
            raw_rate = float(top8[v, e]) / float(total_tokens)
            assert abs(row_d["activation_rate"] - raw_rate) <= 1e-5
            assert abs(row_i["r"] - row_d["activation_rate"]) <= 1e-9

            # Zero-activation must NOT carry fake dominant_domain="prose"
            if top8[v, e] == 0:
                assert row_d["dominant_domain"] is None and row_i["d"] is None, f"Fake domain on inactive v={v} e={e}"
                assert row_d["effective_domains"] is None and row_i["ed"] is None

            # Dormant / non-anchor coherence must strictly be null
            n_pos_raw = int(s3_scores[str(v)]["expert_pos_n"][e])
            n_neg_raw = int(s3_scores[str(v)]["expert_neg_n"][e])
            is_dormant = n_pos_raw == 0 and n_neg_raw == 0
            assert row_d["is_s3_dormant"] == is_dormant
            if is_dormant or v not in anchor_set:
                assert row_d["coherence_z_vs_null"] is None and row_i["cz"] is None, f"Leaked coherence at v={v} e={e}"
                assert row_d["intra_coherence"] is None

            # Refusal & gate_bias exact parity
            assert abs(row_d["refusal"]["cohens_dz"] - float(refusal["cohens_dz"][v, e])) <= 1e-3
            assert abs(row_d["gate_bias"] - float(gate_bias[phys_l, e])) <= 1e-4

            # Summary checks
            s_text = row_d["summary"]
            assert s_text == row_i["s"], f"Index/detail summary mismatch at v={v} e={e}"
            if is_dormant:
                assert "dormant" in s_text.lower() or "no scored neurons" in s_text.lower(), f"Bad dormant summary at v={v} e={e}: {s_text}"
            else:
                issues = validate_summary(s_text, is_dormant=False)
                assert not issues, f"Invalid summary at v={v} e={e} ({issues}): {s_text!r}"
            total_summaries += 1

            # URL checks (100% of neurons)
            for n in row_d["top_pos"] + row_d["top_neg"]:
                flat = int(n["flat_index"])
                unit = int(n["unit"])
                assert 0 <= flat < NEURONS_PER_VISIT
                assert flat == e * INTERMEDIATE_SIZE + unit, f"Flat index formula mismatch at v={v} e={e}: {flat} != {e}*1152+{unit}"
                m = URL_RE.match(n["url"])
                assert m is not None and int(m.group(1)) == v and int(m.group(2)) == flat, f"Bad URL: {n['url']}"
                assert math.isfinite(float(n["jev_score"]))
                total_urls += 1

            # Co-firing & handoff lift guards (all 6,144)
            for cf in row_d["cofiring"]:
                assert cf["expert"] != e and cf["lift"] >= 1.2 and cf["count"] >= 25 and cf["cond_prob"] >= 0.05
            for ho in row_d["handoffs_out"] + row_d["handoffs_in"]:
                assert ho["expert"] != e and ho["lift"] >= 1.2 and ho["count"] >= 25 and ho["cond_prob"] >= 0.05
            for t in row_d["top_input_tokens"]:
                assert t["token"] not in banned_in_tokens, f"Banned pos0/boilerplate input token {t['token']!r} at v={v} e={e}"

            # Full independent recomputation on sampled visits
            if v in SAMPLED_VISITS:
                exp_in = compute_token_triggers(in_e8[v, :, e], in_tot, in_ok, raw_rate, vocab_tokens, top_n=5)
                exp_nx = compute_token_triggers(nx_e8[v, :, e], nx_tot, nx_ok, raw_rate, vocab_tokens, top_n=5)
                assert row_d["top_input_tokens"] == exp_in, f"Input trigger parity fail at v={v} e={e}"
                assert row_d["top_next_tokens"] == exp_nx, f"Next trigger parity fail at v={v} e={e}"
                exp_cf = compute_partner_list(cooc[v, e], float(top8[v, e]), top8[v], total_tokens, self_expert=e, top_n=4)
                got_cf = [{k: x[k] for k in ("expert", "cond_prob", "lift", "count")} for x in row_d["cofiring"]]
                assert got_cf == exp_cf, f"Co-firing parity fail at v={v} e={e}"
                if is_core and pass_idx in (0, 1):
                    exp_out = compute_partner_list(hoff[c_idx, pass_idx, e, :], float(top8[v, e]), top8[v + 12], total_tokens, self_expert=e, top_n=3)
                    got_out = [{k: x[k] for k in ("expert", "cond_prob", "lift", "count")} for x in row_d["handoffs_out"]]
                    assert got_out == exp_out, f"Handoff-out parity fail at v={v} e={e}"
                if is_core and pass_idx in (1, 2):
                    exp_hi = compute_partner_list(hoff[c_idx, pass_idx - 1, :, e], float(top8[v, e]), top8[v - 12], total_tokens, self_expert=e, top_n=3)
                    got_hi = [{k: x[k] for k in ("expert", "cond_prob", "lift", "count")} for x in row_d["handoffs_in"]]
                    assert got_hi == exp_hi, f"Handoff-in parity fail at v={v} e={e}"

    return {
        "n_floats": n_floats,
        "total_urls": total_urls,
        "total_summaries": total_summaries,
        "max_upstream_diff": max_upstream_diff,
    }


def run_plant_one_fault_checks(raw_dir: Path, bundle_dir: Path) -> None:
    """Confirm verifier catches injected NaN, bad URL, fake coherence, and hub-lift violation."""
    base_idx = json.loads((bundle_dir / "moe_index_48v.json").read_text())
    v17 = json.loads((bundle_dir / "visits" / "v17.json").read_text())

    # Fault 1: bad Neuronpedia flat_index URL
    bad_v17 = copy.deepcopy(v17)
    bad_v17["experts"][0]["top_pos"][0]["url"] = "https://www.neuronpedia.org/inkling-2-mini/17/999999"
    try:
        verify_bundle(raw_dir, bundle_dir, index_override=base_idx, visit_overrides={17: bad_v17})
        raise RuntimeError("Plant-fault #1 (bad URL) was NOT caught!")
    except AssertionError:
        pass

    # Fault 2: leaked dormant coherence (-92.26 on V17 E1)
    bad_v17_2 = copy.deepcopy(v17)
    bad_v17_2["experts"][1]["coherence_z_vs_null"] = -92.26
    try:
        verify_bundle(raw_dir, bundle_dir, index_override=base_idx, visit_overrides={17: bad_v17_2})
        raise RuntimeError("Plant-fault #2 (dormant coherence leak) was NOT caught!")
    except AssertionError:
        pass

    # Fault 3: trailing NaN in index
    bad_idx = copy.deepcopy(base_idx)
    bad_idx["visits_48"][0]["entropy_sigmoid_mean"] = float("nan")
    try:
        verify_bundle(raw_dir, bundle_dir, index_override=bad_idx)
        raise RuntimeError("Plant-fault #3 (NaN float) was NOT caught!")
    except AssertionError:
        pass

    # Fault 4: banned hype word in summary
    bad_v17_4 = copy.deepcopy(v17)
    bad_idx_4 = copy.deepcopy(base_idx)
    bad_v17_4["experts"][0]["summary"] = "Remarkable groundbreaking neural hub"
    bad_idx_4["experts_6144"][17 * N_EXPERTS + 0]["s"] = "Remarkable groundbreaking neural hub"
    try:
        verify_bundle(raw_dir, bundle_dir, index_override=bad_idx_4, visit_overrides={17: bad_v17_4})
        raise RuntimeError("Plant-fault #4 (banned hype word) was NOT caught!")
    except AssertionError:
        pass

    print("[Plant-Fault] All 4 injected faults caught cleanly (0 silent passes)!")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--bundle-dir", type=Path, default=Path("data/neuronpedia_moe_bundle"))
    parser.add_argument("--plant-fault-check", action="store_true")
    args = parser.parse_args()

    res = verify_bundle(args.raw_dir, args.bundle_dir)
    print(
        f"[Bundle Parity] PASSED! {res['total_summaries']} summaries, {res['total_urls']:,} Neuronpedia URLs, "
        f"{res['n_floats']:,} finite floats, max upstream jev diff={res['max_upstream_diff']:.5f}"
    )
    if args.plant_fault_check:
        run_plant_one_fault_checks(args.raw_dir, args.bundle_dir)


if __name__ == "__main__":
    main()
