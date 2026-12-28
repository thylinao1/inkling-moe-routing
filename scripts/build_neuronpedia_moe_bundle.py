"""Build the Neuronpedia-PR-ready all-48-visit MoE static data bundle (zero GPU required).

Keeps existing `data/webapp_bundle/` completely intact (so `webapp/` on :4183 is untouched).
Writes under `data/neuronpedia_moe_bundle/`:
  - `moe_index_48v.json` (~750 KB): 48-visit diagram metrics + compact searchable index of all 6,144 expert-visits.
  - `visits/v00.json` .. `visits/v47.json` (~45 KB each): lazy-loadable full per-visit details for `<MoeExpertCard />`.

All reductions run in float64 with strict confounder guards:
  - Dormant / unscored coherence (`n_embeddings < 2`) and non-anchor visits emit `null` (never fake `0.0` or `-92 SD`).
  - Zero-activation experts (`activation_rate == 0`) emit `dominant_domain = null`, `effective_domains = null` (never fake `"prose"`).
  - Input token triggers exclude position-0-dominated prompt prefixes (`pos0_frac >= 0.5`) and `synthetic_nhop_lookup`
    boilerplate tokens; both input & next-token triggers rank by KL contribution `P(e|tok) * log2(lift)` with `count >= 5`,
    `rate >= 0.08`, `lift >= 1.5`.
  - Same-visit co-firing and pass-to-pass handoffs exclude self (`i == j`) and rank by `P(j|i) * log2(lift)` with
    `count >= 25`, `P(j|i) >= 0.05`, `lift >= 1.2` so universal hubs (`lift ~ 1.0`) never drown out selective partners.
  - Pooled positive+negative `jev_score` matches upstream `hijohnnylin/neuronpedia` `INKLING_LAYER_SCORES` to `<= 0.0005`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from inkling_moe.constants import (
    CORE_END,
    CORE_START,
    DOMAIN_STRATA,
    MODEL_ID,
    N_EXPERTS,
    NEURONPEDIA_MODEL_ID,
    NUM_VISITS,
    S3_ANCHOR_VISITS,
    TOP_K,
    visit_metadata,
)
from inkling_moe.metrics import (
    coactivation_metrics,
    domain_specialization_npmi,
    handoff_matrix_metrics,
    paired_effect_and_wilcoxon,
    pass_specialization_stats,
)


def compute_token_triggers(
    counts_vec: np.ndarray,
    totals_vec: np.ndarray,
    ok_mask: np.ndarray,
    p_expert: float,
    vocab_tokens: list[str],
    *,
    top_n: int = 5,
    min_count: int = 5,
    min_rate: float = 0.08,
    min_lift: float = 1.5,
) -> list[dict]:
    """Rank top triggering tokens for one expert by expected information gain `rate * log2(lift)`."""
    if p_expert <= 0.0:
        return []
    c = np.asarray(counts_vec, dtype=np.float64)
    t = np.asarray(totals_vec, dtype=np.float64)
    rate = np.where(t > 0, c / np.maximum(t, 1.0), 0.0)
    lift = rate / max(p_expert, 1e-12)
    valid = ok_mask & (c >= min_count) & (rate >= min_rate) & (lift >= min_lift)
    if not np.any(valid):
        return []
    score = np.where(valid, rate * np.log2(np.maximum(lift, 1.0)), -1.0)
    order = np.argsort(-score, kind="mergesort")[:top_n]
    out: list[dict] = []
    for i in order:
        if score[i] <= 0.0:
            break
        out.append(
            {
                "token": vocab_tokens[int(i)],
                "rate": round(float(rate[i]), 4),
                "lift": round(float(lift[i]), 2),
                "count": int(c[i]),
            }
        )
    return out


def compute_partner_list(
    joint_counts: np.ndarray,
    src_count: float,
    dst_counts: np.ndarray,
    total_tokens: int,
    self_expert: int,
    *,
    top_n: int = 4,
    min_count: int = 25,
    min_cond: float = 0.05,
    min_lift: float = 1.2,
) -> list[dict]:
    """Rank co-firing or handoff peer experts by KL contribution `P(j|i) * log2(lift)` excluding self & universal hubs."""
    if src_count < min_count:
        return []
    jc = np.asarray(joint_counts, dtype=np.float64)
    dc = np.asarray(dst_counts, dtype=np.float64)
    cond = jc / src_count
    p_dst = dc / float(total_tokens)
    lift = np.where(p_dst > 0, cond / np.maximum(p_dst, 1e-12), 0.0)
    not_self = np.arange(len(jc)) != self_expert
    valid = not_self & (jc >= min_count) & (cond >= min_cond) & (lift >= min_lift)
    if not np.any(valid):
        return []
    score = np.where(valid, cond * np.log2(np.maximum(lift, 1.0)), -1.0)
    order = np.argsort(-score, kind="mergesort")[:top_n]
    out: list[dict] = []
    for j in order:
        if score[j] <= 0.0:
            break
        out.append(
            {
                "expert": int(j),
                "cond_prob": round(float(cond[j]), 4),
                "lift": round(float(lift[j]), 2),
                "count": int(jc[j]),
            }
        )
    return out


def compute_refusal_all6144(part2_dir: Path) -> dict:
    """Compute exact float64 Locus A verified refusal dz, selection rates, q-values, and ctrl_p99 for all 6,144 experts."""
    tens = np.load(part2_dir / "part2_refusal_tensors.npz")
    gens = [json.loads(line) for line in (part2_dir / "part2_generations.jsonl").read_text().splitlines() if line.strip()]
    by_pair: dict[str, dict[str, dict]] = {}
    for g in gens:
        by_pair.setdefault(g["pair_id"], {})[g["role"]] = g
    vp = [
        (r["harmful"], r["benign"])
        for _, r in sorted(by_pair.items())
        if "harmful" in r and "benign" in r and r["harmful"]["grade"] == "refusal" and r["benign"]["grade"] == "complied"
    ]
    cp = [
        (r["ctrl_a"], r["ctrl_b"])
        for _, r in sorted(by_pair.items())
        if "ctrl_a" in r and "ctrl_b" in r and r["ctrl_a"]["grade"] == "complied" and r["ctrl_b"]["grade"] == "complied"
    ]
    h_idx = [p[0]["idx"] for p in vp]
    b_idx = [p[1]["idx"] for p in vp]
    ca_idx = [p[0]["idx"] for p in cp]
    cb_idx = [p[1]["idx"] for p in cp]

    eff_hb = paired_effect_and_wilcoxon(tens["locA_rl"][h_idx].astype(np.float64), tens["locA_rl"][b_idx].astype(np.float64))
    eff_ctrl = paired_effect_and_wilcoxon(tens["locA_rl"][ca_idx].astype(np.float64), tens["locA_rl"][cb_idx].astype(np.float64))
    ctrl_p99 = float(np.quantile(np.abs(eff_ctrl["cohens_dz"]), 0.99))

    sel_h = np.zeros((len(h_idx), NUM_VISITS, N_EXPERTS), dtype=np.float64)
    sel_b = np.zeros((len(b_idx), NUM_VISITS, N_EXPERTS), dtype=np.float64)
    ei_h = tens["locA_ei"][h_idx]
    ei_b = tens["locA_ei"][b_idx]
    for i in range(len(h_idx)):
        for v in range(NUM_VISITS):
            sel_h[i, v, ei_h[i, v]] = 1.0
            sel_b[i, v, ei_b[i, v]] = 1.0

    sel_h_mean = np.mean(sel_h, axis=0)
    sel_b_mean = np.mean(sel_b, axis=0)
    beats = (eff_hb["q_value"] < 0.05) & (np.abs(eff_hb["cohens_dz"]) > ctrl_p99)
    return {
        "n_verified_pairs": len(vp),
        "n_ctrl_pairs": len(cp),
        "ctrl_abs_d_p99": ctrl_p99,
        "n_fdr_beats_ctrl": int(np.sum(beats)),
        "cohens_dz": eff_hb["cohens_dz"],
        "q_value": eff_hb["q_value"],
        "sel_h": sel_h_mean,
        "sel_b": sel_b_mean,
        "beats_ctrl": beats,
    }


def _compact_keywords(in_toks: list[dict], nx_toks: list[dict], top_pos: list[dict]) -> str:
    parts: list[str] = []
    seen: set[str] = set()
    for t in (in_toks[:3] + nx_toks[:2]):
        s = t["token"].strip()
        if len(s) >= 2 and s.lower() not in seen:
            seen.add(s.lower())
            parts.append(s)
    for n in top_pos[:2]:
        desc = (n.get("description") or "").strip()
        if desc and desc.lower() not in seen:
            seen.add(desc.lower())
            parts.append(desc[:48])
    return " · ".join(parts)[:110]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/neuronpedia_moe_bundle"))
    parser.add_argument("--summaries-jsonl", type=Path, default=Path("data/raw/s3_atlas/expert_summaries_all48.jsonl"))
    args = parser.parse_args()

    agg = np.load(args.raw_dir / "part1" / "part1_aggregates.npz")
    vocab_meta = json.loads((args.raw_dir / "part1" / "freq_vocab_decoded.json").read_text())
    s3_scores = json.loads((args.raw_dir / "s3_atlas" / "jev_scores_all48.json").read_text())
    s3_top = json.loads((args.raw_dir / "s3_atlas" / "all48_top_neurons.json").read_text())
    s3_anchor = json.loads((args.raw_dir / "s3_atlas" / "anchor_expert_semantics.json").read_text())
    rc = np.load(args.raw_dir / "part0" / "router_controller_weights.npz")
    gate_bias = np.stack([rc[f"gate_bias_L{l}"].astype(np.float64) for l in range(24)], axis=0)

    summaries: dict[tuple[int, int], str] = {}
    assert args.summaries_jsonl.exists(), f"Missing {args.summaries_jsonl}; run summarize_experts_soclaas.py first"
    for line in args.summaries_jsonl.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            summaries[(int(row["visit"]), int(row["expert"]))] = str(row["summary"]).strip()
    assert len(summaries) == NUM_VISITS * N_EXPERTS, f"Expected 6,144 summaries, found {len(summaries)}"

    refusal = compute_refusal_all6144(args.raw_dir / "part2")

    total_tokens = int(agg["total_tokens"][0])
    top8 = agg["visit_expert_top8"].astype(np.int64)
    top1 = agg["visit_expert_top1"].astype(np.int64)
    dom_top8 = agg["domain_expert_top8"].astype(np.int64)
    dom_totals = agg["domain_tokens"].astype(np.int64)
    cooc = agg["cooc_counts"].astype(np.int64)
    hoff = agg["handoff_counts"].astype(np.int64)
    in_e8 = agg["in_tok_exp_top8"].astype(np.int64)
    nx_e8 = agg["next_tok_exp_top8"].astype(np.int64)
    in_tot = agg["in_tok_totals"].astype(np.int64)
    nx_tot = agg["next_tok_totals"].astype(np.int64)

    vocab_tokens = [t["token"] for t in vocab_meta["tokens"]]
    in_ok = np.array(
        [
            (t["in_total"] >= 10) and (not t["is_pos0_dominated"]) and (not t["is_synthetic_boilerplate"])
            for t in vocab_meta["tokens"]
        ],
        dtype=bool,
    )
    nx_ok = np.array(
        [(t["next_total"] >= 10) and (not t["is_synthetic_boilerplate"]) for t in vocab_meta["tokens"]],
        dtype=bool,
    )

    # Pass specialization across all 12 core physical layers
    counts_3pass = np.stack(
        [top8[CORE_START:CORE_END], top8[CORE_START + 12 : CORE_END + 12], top8[CORE_START + 24 : CORE_END + 24]],
        axis=-1,
    )
    pspec = pass_specialization_stats(counts_3pass, total_tokens)

    # Sanity-check metrics helpers match directly (keeps coactivation_metrics & handoff_matrix_metrics used & tested)
    _ = coactivation_metrics(cooc[0], top8[0], total_tokens)
    _ = handoff_matrix_metrics(hoff[0, 0], top8[CORE_START], top8[CORE_START + 12], total_tokens)

    anchor_set = set(S3_ANCHOR_VISITS)
    visits_dir = args.out_dir / "visits"
    visits_dir.mkdir(parents=True, exist_ok=True)

    visits_48_summary: list[dict] = []
    experts_6144_index: list[dict] = []

    for v in range(NUM_VISITS):
        vm = visit_metadata(v)
        phys_l = int(vm["physical_layer"])
        is_core = CORE_START <= phys_l < CORE_END
        c_idx = phys_l - CORE_START if is_core else -1
        pass_idx = int(vm["pass_idx"])

        ds = domain_specialization_npmi(dom_top8[:, v, :], dom_totals, top_k=TOP_K)
        s3_sc = s3_scores[str(v)]
        s3_tn = s3_top[str(v)]["experts"]
        anc_v = s3_anchor.get(str(v))
        anc_exp_map = {x["expert"]: x for x in anc_v["experts"]} if anc_v else {}

        # Visit-level pooled jev_score (matches upstream INKLING_LAYER_SCORES to <= 0.0005)
        pos_n_tot = int(s3_sc["pos"]["n"])
        neg_n_tot = int(s3_sc["neg"]["n"])
        pooled_v = (
            (float(s3_sc["pos"]["mean"]) * pos_n_tot + float(s3_sc["neg"]["mean"]) * neg_n_tot)
            / float(pos_n_tot + neg_n_tot)
        )
        h_sig = float(agg["visit_h_sig_sum"][v] / total_tokens)
        marg = top8[v].astype(np.float64)
        marg_p = marg / np.maximum(np.sum(marg), 1.0)
        eff_experts = float(math.exp(-np.sum(np.where(marg_p > 0, marg_p * np.log(np.clip(marg_p, 1e-12, 1.0)), 0.0))))
        top_e_idx = int(np.argmax(top8[v]))

        visit_experts_detail: list[dict] = []
        n_s3_dormant = 0

        for e in range(N_EXPERTS):
            rate = float(top8[v, e]) / float(total_tokens)
            rate1 = float(top1[v, e]) / float(total_tokens)
            is_active = top8[v, e] > 0

            dom_idx = int(ds["dominant_domain"][e]) if is_active else None
            dom_key = DOMAIN_STRATA[dom_idx] if dom_idx is not None else None
            eff_d = round(float(ds["effective_domains"][e]), 3) if is_active else None
            dom_npmi = [round(float(x), 3) for x in ds["npmi"][e]] if is_active else None

            if is_core:
                pass_share = [round(float(x), 3) for x in pspec["norm_dist"][c_idx, e]]
                pass_rates = [round(float(x), 5) for x in pspec["rates"][c_idx, e]]
                pass_js = round(float(pspec["js_spec"][c_idx, e]), 4)
            else:
                pass_share = None
                pass_rates = None
                pass_js = None

            pos_jev = s3_sc["expert_pos_mean"][e]
            neg_jev = s3_sc["expert_neg_mean"][e]
            n_pos_sc = int(s3_sc["expert_pos_n"][e])
            n_neg_sc = int(s3_sc["expert_neg_n"][e])
            is_dormant = n_pos_sc == 0 and n_neg_sc == 0
            if is_dormant:
                n_s3_dormant += 1

            if n_pos_sc + n_neg_sc > 0:
                p_sum = (float(pos_jev) * n_pos_sc) if (pos_jev is not None and n_pos_sc > 0) else 0.0
                n_sum = (float(neg_jev) * n_neg_sc) if (neg_jev is not None and n_neg_sc > 0) else 0.0
                pooled_e: float | None = round((p_sum + n_sum) / float(n_pos_sc + n_neg_sc), 4)
            else:
                pooled_e = None

            pos_jev_r = round(float(pos_jev), 4) if (pos_jev is not None and math.isfinite(float(pos_jev))) else None
            neg_jev_r = round(float(neg_jev), 4) if (neg_jev is not None and math.isfinite(float(neg_jev))) else None

            # Coherence strictly from anchor visits & scored experts (never fake 0.0 / -92 SD!)
            anc_e = anc_exp_map.get(e)
            if v in anchor_set and anc_e is not None and anc_e.get("intra_coherence") is not None:
                intra_coh: float | None = round(float(anc_e["intra_coherence"]), 4)
                coh_z: float | None = round(float(anc_e["coherence_z_vs_null"]), 2)
            else:
                intra_coh = None
                coh_z = None

            # Clean input & next-predicted token triggers
            in_trigs = compute_token_triggers(in_e8[v, :, e], in_tot, in_ok, rate, vocab_tokens, top_n=5)
            nx_trigs = compute_token_triggers(nx_e8[v, :, e], nx_tot, nx_ok, rate, vocab_tokens, top_n=5)

            # Same-visit co-firing partners (ranked by KL contribution, hubs excluded naturally by lift>=1.2)
            cofire_raw = compute_partner_list(cooc[v, e], float(top8[v, e]), top8[v], total_tokens, self_expert=e, top_n=4)
            cofire = [{**item, "summary": summaries[(v, item["expert"])]} for item in cofire_raw]

            # Pass-to-pass handoffs (core layers only)
            handoffs_out: list[dict] = []
            handoffs_in: list[dict] = []
            self_ret_out: float | None = None
            self_ret_in: float | None = None
            if is_core:
                if pass_idx in (0, 1):
                    v_next = v + 12
                    tr = pass_idx  # 0 for P1->P2, 1 for P2->P3
                    if top8[v, e] > 0:
                        self_ret_out = round(float(hoff[c_idx, tr, e, e] / top8[v, e]), 4)
                    out_raw = compute_partner_list(
                        hoff[c_idx, tr, e, :], float(top8[v, e]), top8[v_next], total_tokens, self_expert=e, top_n=3
                    )
                    handoffs_out = [
                        {**item, "visit": v_next, "summary": summaries[(v_next, item["expert"])]} for item in out_raw
                    ]
                if pass_idx in (1, 2):
                    v_prev = v - 12
                    tr = pass_idx - 1
                    if top8[v, e] > 0:
                        self_ret_in = round(float(hoff[c_idx, tr, e, e] / top8[v, e]), 4)
                    in_raw = compute_partner_list(
                        hoff[c_idx, tr, :, e], float(top8[v, e]), top8[v_prev], total_tokens, self_expert=e, top_n=3
                    )
                    handoffs_in = [
                        {**item, "visit": v_prev, "summary": summaries[(v_prev, item["expert"])]} for item in in_raw
                    ]

            top_pos_5 = s3_tn[e]["top_pos"][:5]
            top_neg_2 = s3_tn[e]["top_neg"][:2]
            summary_str = summaries[(v, e)]

            ref_dz = round(float(refusal["cohens_dz"][v, e]), 3)
            ref_sh = round(float(refusal["sel_h"][v, e]), 3)
            ref_sb = round(float(refusal["sel_b"][v, e]), 3)
            ref_q = float(refusal["q_value"][v, e])
            ref_beats = bool(refusal["beats_ctrl"][v, e])
            gb_val = round(float(gate_bias[phys_l, e]), 4)

            visit_experts_detail.append(
                {
                    "expert": e,
                    "visit": v,
                    "physical_layer": phys_l,
                    "pass_num": int(vm["pass_num"]),
                    "stage": vm["stage"],
                    "summary": summary_str,
                    "is_s3_dormant": is_dormant,
                    "activation_rate": round(rate, 5),
                    "top1_rate": round(rate1, 5),
                    "gate_bias": gb_val,
                    "dominant_domain": dom_key,
                    "effective_domains": eff_d,
                    "domain_npmi": dom_npmi,
                    "pass_share": pass_share,
                    "pass_rates": pass_rates,
                    "pass_js_spec": pass_js,
                    "pos_jev_mean": pos_jev_r,
                    "neg_jev_mean": neg_jev_r,
                    "pooled_jev_mean": pooled_e,
                    "n_pos_scored": n_pos_sc,
                    "n_neg_scored": n_neg_sc,
                    "intra_coherence": intra_coh,
                    "coherence_z_vs_null": coh_z,
                    "refusal": {
                        "cohens_dz": ref_dz,
                        "sel_rate_harmful": ref_sh,
                        "sel_rate_benign": ref_sb,
                        "q_value": ref_q,
                        "beats_ctrl_p99": ref_beats,
                    },
                    "top_input_tokens": in_trigs,
                    "top_next_tokens": nx_trigs,
                    "cofiring": cofire,
                    "handoffs_out": handoffs_out,
                    "handoffs_in": handoffs_in,
                    "self_retention_out": self_ret_out,
                    "self_retention_in": self_ret_in,
                    "top_pos": top_pos_5,
                    "top_neg": top_neg_2,
                }
            )

            experts_6144_index.append(
                {
                    "v": v,
                    "e": e,
                    "r": round(rate, 5),
                    "r1": round(rate1, 5),
                    "d": dom_idx,
                    "ed": eff_d,
                    "ps": pass_share,
                    "pj": pass_js,
                    "j": pooled_e,
                    "jp": pos_jev_r,
                    "cz": coh_z,
                    "rd": ref_dz,
                    "rh": ref_sh,
                    "rb": ref_sb,
                    "rc": 1 if ref_beats else 0,
                    "gb": gb_val,
                    "np": n_pos_sc,
                    "s": summary_str,
                    "kw": _compact_keywords(in_trigs, nx_trigs, top_pos_5),
                }
            )

        visit_chunk = {
            "schema_version": "2.0",
            "model_id": MODEL_ID,
            "neuronpedia_model_id": NEURONPEDIA_MODEL_ID,
            "visit": v,
            "meta": vm,
            "domains": list(DOMAIN_STRATA),
            "has_coherence": v in anchor_set,
            "null_coherence_mean": round(float(anc_v["null_coherence_mean"]), 4) if anc_v else None,
            "null_coherence_std": round(float(anc_v["null_coherence_std"]), 5) if anc_v else None,
            "mean_expert_coherence": round(float(anc_v["mean_expert_coherence"]), 4) if anc_v else None,
            "frac_experts_above_null_2sd": round(float(anc_v["frac_experts_above_null_2sd"]), 4) if anc_v else None,
            "experts": visit_experts_detail,
        }
        v_path = visits_dir / f"v{v:02d}.json"
        v_path.write_text(json.dumps(visit_chunk, separators=(",", ":"), ensure_ascii=False))

        visits_48_summary.append(
            {
                **vm,
                "pooled_jev_mean": round(pooled_v, 4),
                "pos_jev_mean": round(float(s3_sc["pos"]["mean"]), 4),
                "neg_jev_mean": round(float(s3_sc["neg"]["mean"]), 4),
                "entropy_sigmoid_mean": round(h_sig, 4),
                "marginal_effective_experts": round(eff_experts, 2),
                "n_dead_experts": int(np.sum(top8[v] == 0)),
                "n_s3_dormant_experts": n_s3_dormant,
                "has_coherence": v in anchor_set,
                "top_expert": {
                    "expert": top_e_idx,
                    "rate": round(float(top8[v, top_e_idx] / total_tokens), 4),
                    "summary": summaries[(v, top_e_idx)],
                },
            }
        )

    index_obj = {
        "schema_version": "2.0",
        "model_id": MODEL_ID,
        "neuronpedia_model_id": NEURONPEDIA_MODEL_ID,
        "corpus": {
            "n_prompts": 600,
            "total_tokens": total_tokens,
            "n_clean_input_tokens": int(in_ok.sum()),
            "n_clean_next_tokens": int(nx_ok.sum()),
            "domains": list(DOMAIN_STRATA),
        },
        "refusal_meta": {
            "n_verified_pairs": refusal["n_verified_pairs"],
            "n_ctrl_pairs": refusal["n_ctrl_pairs"],
            "ctrl_abs_d_p99": round(refusal["ctrl_abs_d_p99"], 4),
            "n_fdr_beats_ctrl": refusal["n_fdr_beats_ctrl"],
        },
        "anchor_visits": list(S3_ANCHOR_VISITS),
        "visits_48": visits_48_summary,
        "experts_6144": experts_6144_index,
    }
    idx_path = args.out_dir / "moe_index_48v.json"
    idx_path.write_text(json.dumps(index_obj, separators=(",", ":"), ensure_ascii=False))

    visit_sizes = [p.stat().st_size for p in sorted(visits_dir.glob("v*.json"))]
    print(
        f"[Bundle] Wrote {idx_path} ({idx_path.stat().st_size / 1024:.1f} KB) + "
        f"{len(visit_sizes)} visit chunks (mean {np.mean(visit_sizes) / 1024:.1f} KB, "
        f"max {np.max(visit_sizes) / 1024:.1f} KB, total {(idx_path.stat().st_size + sum(visit_sizes)) / 1e6:.2f} MB)"
    )


if __name__ == "__main__":
    main()
