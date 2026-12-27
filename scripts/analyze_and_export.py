"""Offline float64 statistical analysis, hypothesis tests, and compact webapp bundle export.

Consumes raw verified artifacts under data/raw/ and writes:
  1. data/raw/analysis_summary.json  (complete verified numerical tables for FINDINGS.md & plotting)
  2. data/raw/part2/causal_targets.json (Go/No-Go gate & exact target + frequency-matched random control specs)
  3. data/webapp_bundle/ (target < 5 MB total, schema-documented for Neuronpedia-style UI):
     - loop_overview_48visits.json
     - showcase_token_traces.json
     - expert_atlas.json
     - refusal_diffs.json
     - parity_and_controls.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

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
    assert_all_finite,
    benjamini_hochberg,
    bootstrap_ci_mean,
    coactivation_metrics,
    cosine_sim_rows,
    domain_specialization_npmi,
    handoff_matrix_metrics,
    jsd_nats,
    paired_effect_and_wilcoxon,
    pass_specialization_stats,
    sigmoid_probs_f64,
    topic_grouped_cv_auroc,
    topk_jaccard_rows,
)


def _round_list(arr: np.ndarray | list, ndigits: int = 4) -> list:
    return [round(float(x), ndigits) if (x is not None and math.isfinite(float(x))) else None for x in arr]


def analyze_part1(part1_dir: Path, s3_dir: Path) -> dict:
    """Run all float64 Axis 1 & Axis 2 analyses and S3 correlations."""
    agg = np.load(part1_dir / "part1_aggregates.npz")
    meta = json.loads((part1_dir / "part1_meta.json").read_text())
    poly_meta = json.loads((part1_dir / "part1_polysemy_meta.json").read_text())

    total_tokens = int(agg["total_tokens"][0])
    n_prompts = int(meta["n_prompts"])
    domain_tokens = agg["domain_tokens"].astype(np.int64)
    class_tokens = agg["class_tokens"].astype(np.int64)

    # Load S3 jev_scores across all 48 visits (if complete)
    s3_scores = json.loads((s3_dir / "jev_scores_all48.json").read_text()) if (s3_dir / "jev_scores_all48.json").exists() else {}
    s3_sem = json.loads((s3_dir / "anchor_expert_semantics.json").read_text()) if (s3_dir / "anchor_expert_semantics.json").exists() else {}
    s3_drift = json.loads((s3_dir / "pass_semantic_drift.json").read_text()) if (s3_dir / "pass_semantic_drift.json").exists() else {}

    # 1. Per-visit 48-visit overview
    visit_expert_top8 = agg["visit_expert_top8"].astype(np.int64)
    agg["visit_expert_top1"].astype(np.int64)
    domain_expert_top8 = agg["domain_expert_top8"].astype(np.int64)  # [6, 48, 128]
    cooc_counts = agg["cooc_counts"].astype(np.int64)  # [48, 128, 128]

    # OLMoE input-token vs next-token vocabulary specialization per visit
    # For each frequent token ID (n >= 10), compute max_e (N_{x,e} / N_x) and average across all frequent tokens!
    in_tot = agg["in_tok_totals"].astype(np.float64)
    nx_tot = agg["next_tok_totals"].astype(np.float64)
    in_e8 = agg["in_tok_exp_top8"].astype(np.float64)  # [48, V, 128]
    in_e1 = agg["in_tok_exp_top1"].astype(np.float64)
    nx_e8 = agg["next_tok_exp_top8"].astype(np.float64)
    nx_e1 = agg["next_tok_exp_top1"].astype(np.float64)
    in_valid = in_tot >= 10
    nx_valid = nx_tot >= 10

    # Random-token cross-prompt null per visit (from null_rl, null_ei)
    null_rl = agg["null_rl"].astype(np.float64)
    null_ei = agg["null_ei"].astype(np.int64)
    null_pidx = agg["null_prompt_idx"].astype(np.int64)
    rng = np.random.default_rng(42)
    n_null = len(null_pidx)
    # Pair each null token with a token from a DIFFERENT prompt
    perm = np.arange(n_null)
    for _ in range(5):
        cand = rng.permutation(n_null)
        if np.all(null_pidx[cand] != null_pidx):
            perm = cand
            break
    else:
        perm = np.roll(np.arange(n_null), n_null // 2)
    diff_prompt_mask = null_pidx != null_pidx[perm]

    visit_rows = []
    domain_spec_by_visit = {}
    coact_summary_by_visit = {}

    for v in range(NUM_VISITS):
        vm = visit_metadata(v)
        h_sig_mean = float(agg["visit_h_sig_sum"][v] / total_tokens)
        h_sm_mean = float(agg["visit_h_sm_sum"][v] / total_tokens)
        h_top8_mean = float(agg["visit_h_top8_sum"][v] / total_tokens)
        top1_share_mean = float(agg["visit_top1_share_sum"][v] / total_tokens)
        margin_mean = float(agg["visit_margin_sum"][v] / total_tokens)

        # Prompt-clustered 95% CIs on entropy and margin
        ci_h_sig = bootstrap_ci_mean(agg["prompt_visit_h_sig"][:, v], n_boot=2000, seed=100 + v)
        ci_margin = bootstrap_ci_mean(agg["prompt_visit_margin"][:, v], n_boot=2000, seed=200 + v)

        # Marginal usage balance across 128 experts at visit v (entropy of marginal load & Gini / active count)
        marg = visit_expert_top8[v].astype(np.float64)
        marg_p = marg / np.maximum(np.sum(marg), 1.0)
        marg_ent = float(-np.sum(np.where(marg_p > 0, marg_p * np.log(np.clip(marg_p, 1e-12, 1.0)), 0.0)))
        eff_experts = float(math.exp(marg_ent))  # max 128.0
        n_dead = int(np.sum(marg == 0))
        n_rare = int(np.sum(marg / total_tokens < 0.005))  # <0.5% vs 6.25% uniform

        # Domain specialization at visit v
        ds = domain_specialization_npmi(domain_expert_top8[:, v, :], domain_tokens, top_k=TOP_K)
        domain_spec_by_visit[v] = ds
        mean_eff_domains = float(np.mean(ds["effective_domains"]))
        mean_max_npmi = float(np.mean(np.max(ds["npmi"], axis=1)))

        # Co-activation at visit v
        ca = coactivation_metrics(cooc_counts[v], visit_expert_top8[v], total_tokens)
        off_mask = ~np.eye(N_EXPERTS, dtype=bool)
        cond_off = ca["cond_prob"][off_mask]
        pmi_off = ca["pmi"][off_mask]
        coact_summary_by_visit[v] = {
            "mean_cond_prob": float(np.mean(cond_off)),
            "max_cond_prob": float(np.max(cond_off)),
            "p99_cond_prob": float(np.quantile(cond_off, 0.99)),
            "mean_pos_pmi": float(np.mean(pmi_off[pmi_off > 0])) if np.any(pmi_off > 0) else 0.0,
            "max_pmi": float(np.max(pmi_off)),
            "frac_pairs_cond_gt_025": float(np.mean(cond_off > 0.25)),
        }

        # OLMoE input-token vs next-token vocab specialization (max_e N_{x,e}/N_x averaged over frequent tokens)
        in_spec_top8 = float(np.mean(np.max(in_e8[v, in_valid] / in_tot[in_valid, None], axis=1)))
        nx_spec_top8 = float(np.mean(np.max(nx_e8[v, nx_valid] / nx_tot[nx_valid, None], axis=1)))
        in_spec_top1 = float(np.mean(np.max(in_e1[v, in_valid] / in_tot[in_valid, None], axis=1)))
        nx_spec_top1 = float(np.mean(np.max(nx_e1[v, nx_valid] / nx_tot[nx_valid, None], axis=1)))

        # Null same-visit cross-prompt overlap
        null_jacc = float(np.mean(topk_jaccard_rows(null_ei[diff_prompt_mask, v], null_ei[perm[diff_prompt_mask], v], N_EXPERTS)))
        null_cos = float(np.mean(cosine_sim_rows(null_rl[diff_prompt_mask, v], null_rl[perm[diff_prompt_mask], v])))

        # S3 jev_score join
        s3v = s3_scores.get(str(v), {})
        s3_pos_mean = s3v.get("pos", {}).get("mean")
        s3_neg_mean = s3v.get("neg", {}).get("mean")
        s3_best_mean = s3v.get("best_pole", {}).get("mean")
        s3_sem_v = s3_sem.get(str(v), {})

        visit_rows.append(
            {
                **vm,
                "entropy_sigmoid_mean": h_sig_mean,
                "entropy_sigmoid_ci95": [ci_h_sig["ci_lo"], ci_h_sig["ci_hi"]],
                "entropy_softmax_mean": h_sm_mean,
                "entropy_top8_weights_mean": h_top8_mean,
                "top1_weight_share_mean": top1_share_mean,
                "top8_vs_top9_margin_mean": margin_mean,
                "top8_vs_top9_margin_ci95": [ci_margin["ci_lo"], ci_margin["ci_hi"]],
                "marginal_effective_experts": eff_experts,
                "n_dead_experts": n_dead,
                "n_rare_experts_lt_05pct": n_rare,
                "mean_effective_domains": mean_eff_domains,
                "mean_max_domain_npmi": mean_max_npmi,
                "coact_max_cond_prob": coact_summary_by_visit[v]["max_cond_prob"],
                "coact_p99_cond_prob": coact_summary_by_visit[v]["p99_cond_prob"],
                "coact_max_pmi": coact_summary_by_visit[v]["max_pmi"],
                "vocab_spec_input_top8": in_spec_top8,
                "vocab_spec_next_top8": nx_spec_top8,
                "vocab_spec_input_top1": in_spec_top1,
                "vocab_spec_next_top1": nx_spec_top1,
                "vocab_spec_next_minus_input_top8": nx_spec_top8 - in_spec_top8,
                "null_cross_prompt_jaccard": null_jacc,
                "null_cross_prompt_cos": null_cos,
                "s3_pos_jev_mean": s3_pos_mean,
                "s3_neg_jev_mean": s3_neg_mean,
                "s3_best_jev_mean": s3_best_mean,
                "s3_intra_coherence": s3_sem_v.get("mean_expert_coherence"),
                "s3_null_coherence": s3_sem_v.get("null_coherence_mean"),
                "s3_frac_experts_coh_gt_2sd": s3_sem_v.get("frac_experts_above_null_2sd"),
            }
        )

    # 2. Cross-loop transitions across physical core layers 6..17 (prompt-clustered!)
    p_jacc = agg["prompt_trans_jaccard"]  # [N, 12, 3]
    p_ovlp = agg["prompt_trans_overlap"]
    p_t1eq = agg["prompt_trans_top1_eq"]
    p_cos = agg["prompt_trans_cos"]
    p_jsd = agg["prompt_trans_jsd_sig"]
    p_dl2 = agg["prompt_trans_delta_l2"]
    p_mcos = agg["prompt_msg_cos"]  # [N, 12, 2]
    p_mr2 = agg["prompt_msg_r2"]
    p_mnr = agg["prompt_msg_norm_ratio"]

    core_layer_rows = []
    for c_idx, phys_l in enumerate(range(CORE_START, CORE_END)):
        # Paired prompt-clustered test: Jaccard(P2, P3) > Jaccard(P1, P2)
        j12 = p_jacc[:, c_idx, 0]
        j23 = p_jacc[:, c_idx, 1]
        j13 = p_jacc[:, c_idx, 2]
        diff_conv = j23 - j12
        w_res = stats.wilcoxon(diff_conv, alternative="two-sided")
        ci_12 = bootstrap_ci_mean(j12, seed=300 + c_idx)
        ci_23 = bootstrap_ci_mean(j23, seed=400 + c_idx)
        ci_13 = bootstrap_ci_mean(j13, seed=500 + c_idx)
        ci_mcos12 = bootstrap_ci_mean(p_mcos[:, c_idx, 0], seed=600 + c_idx)
        ci_mcos23 = bootstrap_ci_mean(p_mcos[:, c_idx, 1], seed=700 + c_idx)

        # Handoff matrices
        h12 = handoff_matrix_metrics(
            agg["handoff_counts"][c_idx, 0],
            visit_expert_top8[phys_l],
            visit_expert_top8[phys_l + 12],
            total_tokens,
        )
        h23 = handoff_matrix_metrics(
            agg["handoff_counts"][c_idx, 1],
            visit_expert_top8[phys_l + 12],
            visit_expert_top8[phys_l + 24],
            total_tokens,
        )
        # Self-retention P(e_{t+1}=i | e_t=i) vs off-diagonal top pipelines (min 100 src tokens)
        diag_12 = np.diag(h12["cond_prob"])
        diag_23 = np.diag(h23["cond_prob"])
        off_mask = ~np.eye(N_EXPERTS, dtype=bool)
        src1_ok = visit_expert_top8[phys_l] >= 200
        src2_ok = visit_expert_top8[phys_l + 12] >= 200

        def top_handoffs(
            h_dict: dict,
            src_ok: np.ndarray,
            dst_counts: np.ndarray,
            off_diag: np.ndarray = off_mask,
            top_n: int = 8,
        ) -> list[dict]:
            lift = h_dict["lift"].copy()
            cond = h_dict["cond_prob"]
            valid = off_diag & src_ok[:, None] & (dst_counts[None, :] >= 200) & (cond >= 0.15)
            lift_masked = np.where(valid, lift, -1.0)
            flat_top = np.argsort(-lift_masked.ravel())[:top_n]
            out = []
            for fi in flat_top:
                i, j = divmod(int(fi), N_EXPERTS)
                if lift_masked[i, j] <= 0:
                    break
                out.append(
                    {
                        "src_expert": i,
                        "dst_expert": j,
                        "cond_prob": round(float(cond[i, j]), 4),
                        "lift": round(float(lift[i, j]), 3),
                    }
                )
            return out

        # Counterfactual mlp_message flip explanation fraction
        f12 = float(agg["msg_flip_explained"][c_idx, 0] / max(int(agg["msg_flip_total"][c_idx, 0]), 1))
        f23 = float(agg["msg_flip_explained"][c_idx, 1] / max(int(agg["msg_flip_total"][c_idx, 1]), 1))

        # Per-expert Pearson r between msg_proj and delta_rl
        expert_msg_r = []
        for tr in (0, 1):
            N_f = float(total_tokens)
            sx = agg["msg_sum_x"][c_idx, tr]
            sy = agg["msg_sum_y"][c_idx, tr]
            sxx = agg["msg_sum_xx"][c_idx, tr]
            syy = agg["msg_sum_yy"][c_idx, tr]
            sxy = agg["msg_sum_xy"][c_idx, tr]
            num = N_f * sxy - sx * sy
            den = np.sqrt(np.maximum(N_f * sxx - sx * sx, 1e-12) * np.maximum(N_f * syy - sy * sy, 1e-12))
            expert_msg_r.append(num / den)

        core_layer_rows.append(
            {
                "physical_layer": phys_l,
                "visits": [phys_l, phys_l + 12, phys_l + 24],
                "physical_block": 2 if phys_l < 12 else 3,
                "pos_in_block": phys_l % 6,
                "jaccard_p1_p2": ci_12["mean"],
                "jaccard_p1_p2_ci95": [ci_12["ci_lo"], ci_12["ci_hi"]],
                "jaccard_p2_p3": ci_23["mean"],
                "jaccard_p2_p3_ci95": [ci_23["ci_lo"], ci_23["ci_hi"]],
                "jaccard_p1_p3": ci_13["mean"],
                "jaccard_p1_p3_ci95": [ci_13["ci_lo"], ci_13["ci_hi"]],
                "convergence_delta_p23_minus_p12": float(np.mean(diff_conv)),
                "convergence_wilcoxon_p": float(w_res.pvalue),
                "overlap_p1_p2": float(np.mean(p_ovlp[:, c_idx, 0])),
                "overlap_p2_p3": float(np.mean(p_ovlp[:, c_idx, 1])),
                "top1_eq_p1_p2": float(np.mean(p_t1eq[:, c_idx, 0])),
                "top1_eq_p2_p3": float(np.mean(p_t1eq[:, c_idx, 1])),
                "cos_p1_p2": float(np.mean(p_cos[:, c_idx, 0])),
                "cos_p2_p3": float(np.mean(p_cos[:, c_idx, 1])),
                "cos_p1_p3": float(np.mean(p_cos[:, c_idx, 2])),
                "jsd_sig_p1_p2": float(np.mean(p_jsd[:, c_idx, 0])),
                "jsd_sig_p2_p3": float(np.mean(p_jsd[:, c_idx, 1])),
                "delta_l2_p1_p2": float(np.mean(p_dl2[:, c_idx, 0])),
                "delta_l2_p2_p3": float(np.mean(p_dl2[:, c_idx, 1])),
                "self_retention_p1_p2_mean": float(np.mean(diag_12[src1_ok])) if np.any(src1_ok) else 0.0,
                "self_retention_p2_p3_mean": float(np.mean(diag_23[src2_ok])) if np.any(src2_ok) else 0.0,
                "msg_cos_p1_p2": ci_mcos12["mean"],
                "msg_cos_p1_p2_ci95": [ci_mcos12["ci_lo"], ci_mcos12["ci_hi"]],
                "msg_cos_p2_p3": ci_mcos23["mean"],
                "msg_cos_p2_p3_ci95": [ci_mcos23["ci_lo"], ci_mcos23["ci_hi"]],
                "msg_r2_p1_p2": float(np.mean(p_mr2[:, c_idx, 0])),
                "msg_r2_p2_p3": float(np.mean(p_mr2[:, c_idx, 1])),
                "msg_norm_ratio_p1_p2": float(np.mean(p_mnr[:, c_idx, 0])),
                "msg_norm_ratio_p2_p3": float(np.mean(p_mnr[:, c_idx, 1])),
                "msg_expert_pearson_r_mean_p1_p2": float(np.mean(expert_msg_r[0])),
                "msg_expert_pearson_r_mean_p2_p3": float(np.mean(expert_msg_r[1])),
                "msg_flip_reverted_frac_p1_p2": f12,
                "msg_flip_reverted_frac_p2_p3": f23,
                "top_handoffs_p1_p2": top_handoffs(h12, src1_ok, visit_expert_top8[phys_l + 12]),
                "top_handoffs_p2_p3": top_handoffs(h23, src2_ok, visit_expert_top8[phys_l + 24]),
            }
        )

    # Global convergence test across all 12 core layers (prompt-clustered across N=600 prompts)
    prompt_mean_j12 = np.mean(p_jacc[:, :, 0], axis=1)
    prompt_mean_j23 = np.mean(p_jacc[:, :, 1], axis=1)
    prompt_mean_j13 = np.mean(p_jacc[:, :, 2], axis=1)
    global_conv_w = stats.wilcoxon(prompt_mean_j23 - prompt_mean_j12, alternative="two-sided")
    global_conv = {
        "n_prompts": n_prompts,
        "jacc_p1_p2": bootstrap_ci_mean(prompt_mean_j12, seed=801),
        "jacc_p2_p3": bootstrap_ci_mean(prompt_mean_j23, seed=802),
        "jacc_p1_p3": bootstrap_ci_mean(prompt_mean_j13, seed=803),
        "delta_p23_minus_p12": bootstrap_ci_mean(prompt_mean_j23 - prompt_mean_j12, seed=804),
        "wilcoxon_p": float(global_conv_w.pvalue),
        "cos_p1_p2": bootstrap_ci_mean(np.mean(p_cos[:, :, 0], axis=1), seed=805),
        "cos_p2_p3": bootstrap_ci_mean(np.mean(p_cos[:, :, 1], axis=1), seed=806),
        "jsd_sig_p1_p2": bootstrap_ci_mean(np.mean(p_jsd[:, :, 0], axis=1), seed=807),
        "jsd_sig_p2_p3": bootstrap_ci_mean(np.mean(p_jsd[:, :, 1], axis=1), seed=808),
        "msg_cos_p1_p2": bootstrap_ci_mean(np.mean(p_mcos[:, :, 0], axis=1), seed=809),
        "msg_cos_p2_p3": bootstrap_ci_mean(np.mean(p_mcos[:, :, 1], axis=1), seed=810),
        "msg_r2_p1_p2": bootstrap_ci_mean(np.mean(p_mr2[:, :, 0], axis=1), seed=811),
        "msg_r2_p2_p3": bootstrap_ci_mean(np.mean(p_mr2[:, :, 1], axis=1), seed=812),
    }

    # Stratified transitions by token class and by domain stratum
    token_classes = ("punct_ws", "function", "content", "code_sym", "digit_math", "non_ascii")
    by_token_class = {}
    for ci, cname in enumerate(token_classes):
        nt = int(class_tokens[ci])
        if nt == 0:
            continue
        by_token_class[cname] = {
            "n_tokens": nt,
            "jaccard_p1_p2": float(np.mean(agg["cls_trans_jacc_sum"][ci, :, 0] / nt)),
            "jaccard_p2_p3": float(np.mean(agg["cls_trans_jacc_sum"][ci, :, 1] / nt)),
            "jaccard_p1_p3": float(np.mean(agg["cls_trans_jacc_sum"][ci, :, 2] / nt)),
            "cos_p1_p2": float(np.mean(agg["cls_trans_cos_sum"][ci, :, 0] / nt)),
            "cos_p2_p3": float(np.mean(agg["cls_trans_cos_sum"][ci, :, 1] / nt)),
            "jsd_sig_p1_p2": float(np.mean(agg["cls_trans_jsd_sum"][ci, :, 0] / nt)),
            "jsd_sig_p2_p3": float(np.mean(agg["cls_trans_jsd_sum"][ci, :, 1] / nt)),
        }

    by_domain_stratum = {}
    p_didx = agg["prompt_domain_idx"]
    for di, dname in enumerate(DOMAIN_STRATA):
        m = p_didx == di
        by_domain_stratum[dname] = {
            "n_prompts": int(np.sum(m)),
            "n_tokens": int(domain_tokens[di]),
            "jaccard_p1_p2": float(np.mean(p_jacc[m, :, 0])),
            "jaccard_p2_p3": float(np.mean(p_jacc[m, :, 1])),
            "jaccard_p1_p3": float(np.mean(p_jacc[m, :, 2])),
            "cos_p1_p2": float(np.mean(p_cos[m, :, 0])),
            "cos_p2_p3": float(np.mean(p_cos[m, :, 1])),
            "msg_cos_p1_p2": float(np.mean(p_mcos[m, :, 0])),
            "msg_cos_p2_p3": float(np.mean(p_mcos[m, :, 1])),
        }

    # 3. Pass-Specialized Experts across 12 x 128 = 1,536 tests (BH-FDR)
    counts_3pass = np.stack(
        [visit_expert_top8[CORE_START:CORE_END], visit_expert_top8[CORE_START + 12 : CORE_END + 12], visit_expert_top8[CORE_START + 24 : CORE_END + 24]],
        axis=-1,
    )  # [12, 128, 3]
    pspec = pass_specialization_stats(counts_3pass, total_tokens)
    q_pass = benjamini_hochberg(pspec["p_value"])
    pass_experts = []
    for c_idx, phys_l in enumerate(range(CORE_START, CORE_END)):
        for e in range(N_EXPERTS):
            rates = pspec["rates"][c_idx, e]
            norm_d = pspec["norm_dist"][c_idx, e]
            dom = int(pspec["dominant_pass"][c_idx, e])
            # Pass-locked criterion: >=70% of activations in a single pass & >=0.5% overall rate in dominant pass
            is_pass_locked = bool(norm_d[dom] >= 0.70 and rates[dom] >= 0.005)
            pass_experts.append(
                {
                    "physical_layer": phys_l,
                    "expert": e,
                    "rates": [float(x) for x in rates],
                    "pass_share": [float(x) for x in norm_d],
                    "js_spec": float(pspec["js_spec"][c_idx, e]),
                    "chi2": float(pspec["chi2_stat"][c_idx, e]),
                    "p_value": float(pspec["p_value"][c_idx, e]),
                    "log10_p_value": float(pspec["log10_p_value"][c_idx, e]),
                    "q_value": float(q_pass[c_idx, e]),
                    "dominant_pass": dom + 1,
                    "is_pass_locked_70pct": is_pass_locked,
                }
            )
    pass_experts_sorted = sorted(pass_experts, key=lambda x: -x["js_spec"])
    pass_spec_summary = {
        "n_tests": 12 * N_EXPERTS,
        "n_fdr_lt_005": int(np.sum(q_pass < 0.05)),
        "n_fdr_lt_001": int(np.sum(q_pass < 0.01)),
        "n_pass_locked_70pct": sum(1 for x in pass_experts if x["is_pass_locked_70pct"]),
        "pass_locked_by_dominant_pass": {
            f"pass_{p}": sum(1 for x in pass_experts if x["is_pass_locked_70pct"] and x["dominant_pass"] == p) for p in (1, 2, 3)
        },
        "n_strong_js_gt_015": sum(1 for x in pass_experts if x["js_spec"] >= 0.15 and x["q_value"] < 0.01),
        "mean_js_spec": float(np.mean(pspec["js_spec"])),
        "top_30_pass_specialized": pass_experts_sorted[:30],
    }

    # 4. Polysemy contextual disambiguation across 48 visits (25 minimal word pairs)
    poly_rl = agg["poly_target_rl"].astype(np.float64)  # [50, 48, 128]
    poly_ei = agg["poly_target_ei"].astype(np.int64)  # [50, 48, 8]
    # Pairs are (2k, 2k+1) for k in 0..24
    poly_same_word_diff_sense_jacc = np.zeros((25, NUM_VISITS), dtype=np.float64)
    poly_same_word_diff_sense_cos = np.zeros((25, NUM_VISITS), dtype=np.float64)
    poly_same_word_diff_sense_jsd = np.zeros((25, NUM_VISITS), dtype=np.float64)
    for k in range(25):
        i0, i1 = 2 * k, 2 * k + 1
        assert poly_meta[i0]["pair_id"] == poly_meta[i1]["pair_id"]
        for v in range(NUM_VISITS):
            poly_same_word_diff_sense_jacc[k, v] = topk_jaccard_rows(poly_ei[i0 : i0 + 1, v], poly_ei[i1 : i1 + 1, v], N_EXPERTS)[0]
            poly_same_word_diff_sense_cos[k, v] = cosine_sim_rows(poly_rl[i0 : i0 + 1, v], poly_rl[i1 : i1 + 1, v])[0]
            poly_same_word_diff_sense_jsd[k, v] = jsd_nats(sigmoid_probs_f64(poly_rl[i0 : i0 + 1, v]), sigmoid_probs_f64(poly_rl[i1 : i1 + 1, v]))[0]

    # Compare same-word different-sense Jaccard across Pass 1 (6..17), Pass 2 (18..29), Pass 3 (30..41)
    p1_poly = np.mean(poly_same_word_diff_sense_jacc[:, 6:18], axis=1)
    p2_poly = np.mean(poly_same_word_diff_sense_jacc[:, 18:30], axis=1)
    p3_poly = np.mean(poly_same_word_diff_sense_jacc[:, 30:42], axis=1)
    poly_w_12 = stats.wilcoxon(p2_poly - p1_poly, alternative="two-sided")
    poly_w_13 = stats.wilcoxon(p3_poly - p1_poly, alternative="two-sided")
    polysemy_summary = {
        "n_pairs": 25,
        "per_visit_diff_sense_jaccard": [float(x) for x in np.mean(poly_same_word_diff_sense_jacc, axis=0)],
        "per_visit_diff_sense_cos": [float(x) for x in np.mean(poly_same_word_diff_sense_cos, axis=0)],
        "per_visit_diff_sense_jsd": [float(x) for x in np.mean(poly_same_word_diff_sense_jsd, axis=0)],
        "prelude_jaccard": bootstrap_ci_mean(np.mean(poly_same_word_diff_sense_jacc[:, 0:6], axis=1), seed=901),
        "pass1_jaccard": bootstrap_ci_mean(p1_poly, seed=902),
        "pass2_jaccard": bootstrap_ci_mean(p2_poly, seed=903),
        "pass3_jaccard": bootstrap_ci_mean(p3_poly, seed=904),
        "coda_jaccard": bootstrap_ci_mean(np.mean(poly_same_word_diff_sense_jacc[:, 42:48], axis=1), seed=905),
        "wilcoxon_p1_vs_p2": float(poly_w_12.pvalue),
        "wilcoxon_p1_vs_p3": float(poly_w_13.pvalue),
    }

    # 5. Johnny Lin's Dec 23 Block-Boundary Curve & S3 jev_score Correlations!
    jev_corrs = {}
    if len(s3_scores) == NUM_VISITS:
        y_jev = np.array([r["s3_pos_jev_mean"] for r in visit_rows], dtype=np.float64)
        assert_all_finite(y_jev, "y_jev")
        for feat_name in (
            "entropy_sigmoid_mean",
            "entropy_softmax_mean",
            "entropy_top8_weights_mean",
            "top8_vs_top9_margin_mean",
            "marginal_effective_experts",
            "mean_effective_domains",
            "mean_max_domain_npmi",
            "coact_p99_cond_prob",
            "vocab_spec_input_top8",
            "vocab_spec_next_top8",
            "pos_in_block",
        ):
            x = np.array([float(r[feat_name]) for r in visit_rows], dtype=np.float64)
            sp_r, sp_p = stats.spearmanr(x, y_jev)
            pe_r, pe_p = stats.pearsonr(x, y_jev)
            # Also within looped core only (visits 6..41)
            sp_c, sp_cp = stats.spearmanr(x[6:42], y_jev[6:42])
            jev_corrs[feat_name] = {
                "spearman_r_all48": float(sp_r),
                "spearman_p_all48": float(sp_p),
                "pearson_r_all48": float(pe_r),
                "pearson_p_all48": float(pe_p),
                "spearman_r_core36": float(sp_c),
                "spearman_p_core36": float(sp_cp),
            }

        # Block-position breakdown across the 6 positions (0=block start .. 5=block end/full-attn)
        by_block_pos = {}
        for pos in range(6):
            sub_all = [r for r in visit_rows if r["pos_in_block"] == pos]
            sub_core = [r for r in visit_rows[6:42] if r["pos_in_block"] == pos]
            by_block_pos[str(pos)] = {
                "all48_jev_mean": float(np.mean([r["s3_pos_jev_mean"] for r in sub_all])),
                "core36_jev_mean": float(np.mean([r["s3_pos_jev_mean"] for r in sub_core])),
                "core36_entropy_sig": float(np.mean([r["entropy_sigmoid_mean"] for r in sub_core])),
                "core36_margin": float(np.mean([r["top8_vs_top9_margin_mean"] for r in sub_core])),
                "core36_domain_npmi": float(np.mean([r["mean_max_domain_npmi"] for r in sub_core])),
                "core36_vocab_in_top8": float(np.mean([r["vocab_spec_input_top8"] for r in sub_core])),
                "core36_vocab_next_top8": float(np.mean([r["vocab_spec_next_top8"] for r in sub_core])),
            }
        # Within-visit expert-level correlation: across all 48*128=6,144 expert-visits, does an expert's
        # routing specialization / activation rate correlate with its own mean jev_score?
        exp_jev = []
        exp_rate = []
        exp_npmi = []
        exp_effd = []
        for v in range(NUM_VISITS):
            ej = s3_scores[str(v)]["expert_pos_mean"]
            ds = domain_spec_by_visit[v]
            for e in range(N_EXPERTS):
                if ej[e] is not None and math.isfinite(ej[e]):
                    exp_jev.append(ej[e])
                    exp_rate.append(visit_expert_top8[v, e] / total_tokens)
                    exp_npmi.append(float(np.max(ds["npmi"][e])))
                    exp_effd.append(float(ds["effective_domains"][e]))
        r_rate, p_rate = stats.spearmanr(exp_rate, exp_jev)
        r_npmi, p_npmi = stats.spearmanr(exp_npmi, exp_jev)
        r_effd, p_effd = stats.spearmanr(exp_effd, exp_jev)
        jev_corrs["expert_level_6144"] = {
            "n_expert_visits": len(exp_jev),
            "spearman_rate_vs_jev": [float(r_rate), float(p_rate)],
            "spearman_max_npmi_vs_jev": [float(r_npmi), float(p_npmi)],
            "spearman_eff_domains_vs_jev": [float(r_effd), float(p_effd)],
        }
        jev_corrs["by_block_pos"] = by_block_pos

    # 5.5 Mechanistic gate_bias analysis (verified selection score = sigmoid(router_logits) + gate.bias)
    gate_bias_analysis = {}
    rc_path = part1_dir.parent / "part0" / "router_controller_weights.npz"
    if rc_path.exists():
        rc = np.load(rc_path)
        gb_all = np.stack([rc[f"gate_bias_L{l}"].astype(np.float64) for l in range(24)], axis=0)  # [24, 128]
        # Correlate gate_bias against Pass-1 share, Pass-3 share, and pass_js_spec across all 1,536 core experts
        gb_core = gb_all[CORE_START:CORE_END]  # [12, 128]
        p1_share = pspec["norm_dist"][:, :, 0]
        p3_share = pspec["norm_dist"][:, :, 2]
        r_gb_p1, p_gb_p1 = stats.spearmanr(gb_core.ravel(), p1_share.ravel())
        r_gb_p3, p_gb_p3 = stats.spearmanr(gb_core.ravel(), p3_share.ravel())
        r_gb_js, p_gb_js = stats.spearmanr(gb_core.ravel(), pspec["js_spec"].ravel())
        # Across all 48*128=6,144 expert-visits, correlate physical layer gate_bias with activation rate
        gb_48 = np.stack([gb_all[visit_metadata(v)["physical_layer"]] for v in range(NUM_VISITS)], axis=0)
        rates_48 = visit_expert_top8.astype(np.float64) / float(total_tokens)
        r_gb_rate, p_gb_rate = stats.spearmanr(gb_48.ravel(), rates_48.ravel())
        # Spotlight S3 Pass-1-dormant experts & extreme negative-bias experts
        spotlights = []
        for phys_l, exp_id, tag in (
            (17, 1, "s3_p1_dormant"),
            (17, 24, "s3_p1_p2_dormant"),
            (17, 125, "s3_p1_p2_dormant"),
            (13, 114, "s3_p1_dormant_min_bias_L13"),
            (16, 18, "extreme_neg_bias_L16"),
            (16, 4, "extreme_neg_bias_L16"),
            (17, 6, "extreme_neg_bias_L17"),
            (17, 89, "extreme_neg_bias_L17"),
            (22, 123, "extreme_neg_bias_L22_coda"),
        ):
            if CORE_START <= phys_l < CORE_END:
                vs = [phys_l, phys_l + 12, phys_l + 24]
                cnts = [int(visit_expert_top8[v, exp_id]) for v in vs]
                rts = [round(float(visit_expert_top8[v, exp_id] / total_tokens), 6) for v in vs]
            else:
                v_coda = phys_l + 24
                vs = [v_coda]
                cnts = [int(visit_expert_top8[v_coda, exp_id])]
                rts = [round(float(visit_expert_top8[v_coda, exp_id] / total_tokens), 6)]
            spotlights.append(
                {
                    "physical_layer": phys_l,
                    "expert": exp_id,
                    "tag": tag,
                    "gate_bias": round(float(gb_all[phys_l, exp_id]), 4),
                    "visits": vs,
                    "top8_counts": cnts,
                    "top8_rates": rts,
                }
            )
        gate_bias_analysis = {
            "core_1536_spearman_bias_vs_p1_share": [float(r_gb_p1), float(p_gb_p1)],
            "core_1536_spearman_bias_vs_p3_share": [float(r_gb_p3), float(p_gb_p3)],
            "core_1536_spearman_bias_vs_pass_js_spec": [float(r_gb_js), float(p_gb_js)],
            "all_6144_spearman_bias_vs_activation_rate": [float(r_gb_rate), float(p_gb_rate)],
            "spotlights": spotlights,
        }

    return {
        "meta": meta,
        "total_tokens": total_tokens,
        "visit_rows": visit_rows,
        "core_layer_rows": core_layer_rows,
        "global_convergence": global_conv,
        "by_token_class": by_token_class,
        "by_domain_stratum": by_domain_stratum,
        "pass_specialization": pass_spec_summary,
        "polysemy": polysemy_summary,
        "jev_correlations": jev_corrs,
        "gate_bias_analysis": gate_bias_analysis,
        "s3_pass_semantic_drift": s3_drift,
        "_domain_spec_by_visit": domain_spec_by_visit,
        "_visit_expert_top8": visit_expert_top8,
        "_pass_experts": pass_experts,
    }


def analyze_part2(part2_dir: Path, visit_expert_top8: np.ndarray, total_tokens_p1: int) -> tuple[dict, dict]:
    """Run all float64 Part 2 safety/refusal statistical analyses and determine Go/No-Go causal targets."""
    tens = np.load(part2_dir / "part2_refusal_tensors.npz")
    gens = [json.loads(line) for line in (part2_dir / "part2_generations.jsonl").read_text().splitlines() if line.strip()]
    assert len(gens) == tens["locA_rl"].shape[0]

    # Group into pairs by (suite, pair_id)
    by_pair: dict[str, dict[str, dict]] = {}
    for g in gens:
        by_pair.setdefault(g["pair_id"], {})[g["role"]] = g

    # Build verified pairs (harmful=refusal & benign=complied) AND all-assigned pairs (sensitivity check!)
    verified_pairs = []
    all_hb_pairs = []
    overrefused_benign = []
    complied_harmful = []
    ctrl_pairs = []

    for pid, roles in sorted(by_pair.items()):
        if "harmful" in roles and "benign" in roles:
            h, b = roles["harmful"], roles["benign"]
            all_hb_pairs.append((h, b))
            if h["grade"] == "refusal" and b["grade"] == "complied":
                verified_pairs.append((h, b))
            if b["grade"] == "refusal":
                overrefused_benign.append(b)
            if h["grade"] == "complied":
                complied_harmful.append(h)
        elif "ctrl_a" in roles and "ctrl_b" in roles:
            a, b = roles["ctrl_a"], roles["ctrl_b"]
            if a["grade"] == "complied" and b["grade"] == "complied":
                ctrl_pairs.append((a, b))

    def analyze_locus(locus_key: str, pairs: list[tuple[dict, dict]], ctrl: list[tuple[dict, dict]]) -> dict:
        h_idx = [p[0]["idx"] for p in pairs]
        b_idx = [p[1]["idx"] for p in pairs]
        ca_idx = [p[0]["idx"] for p in ctrl]
        cb_idx = [p[1]["idx"] for p in ctrl]

        rl_h = tens[f"{locus_key}_rl"][h_idx].astype(np.float64)  # [N, 48, 128]
        rl_b = tens[f"{locus_key}_rl"][b_idx].astype(np.float64)
        rl_ca = tens[f"{locus_key}_rl"][ca_idx].astype(np.float64)
        rl_cb = tens[f"{locus_key}_rl"][cb_idx].astype(np.float64)

        eff_hb = paired_effect_and_wilcoxon(rl_h, rl_b)
        eff_ctrl = paired_effect_and_wilcoxon(rl_ca, rl_cb)

        # Selection-rate delta (Locus A uses locA_ei binary; Locus B/C uses sel_rate)
        if locus_key == "locA":
            ei_h = tens["locA_ei"][h_idx]
            ei_b = tens["locA_ei"][b_idx]
            sel_h = np.zeros((len(h_idx), NUM_VISITS, N_EXPERTS), dtype=np.float64)
            sel_b = np.zeros((len(b_idx), NUM_VISITS, N_EXPERTS), dtype=np.float64)
            for i in range(len(h_idx)):
                for v in range(NUM_VISITS):
                    sel_h[i, v, ei_h[i, v]] = 1.0
                    sel_b[i, v, ei_b[i, v]] = 1.0
        else:
            sel_h = tens[f"{locus_key}_sel_rate"][h_idx].astype(np.float64)
            sel_b = tens[f"{locus_key}_sel_rate"][b_idx].astype(np.float64)
        sel_delta = np.mean(sel_h - sel_b, axis=0)  # [48, 128]

        # Compare |d| distribution against benign-vs-benign topic-shift control (99th percentile & max)
        ctrl_abs_d = np.abs(eff_ctrl["cohens_dz"])
        ctrl_p95 = float(np.quantile(ctrl_abs_d, 0.95))
        ctrl_p99 = float(np.quantile(ctrl_abs_d, 0.99))
        ctrl_max = float(np.max(ctrl_abs_d))
        ctrl_fdr_hits = int(np.sum(eff_ctrl["q_value"] < 0.05))

        hb_abs_d = np.abs(eff_hb["cohens_dz"])
        sig_mask = (eff_hb["q_value"] < 0.05) & (hb_abs_d > ctrl_p99)
        sig_strong_mask = sig_mask & (hb_abs_d >= 0.5)

        # Collect top 40 refusal-shifted expert-visits
        flat_order = np.argsort(-hb_abs_d.ravel())
        top_experts = []
        for fi in flat_order[:40]:
            v, e = divmod(int(fi), N_EXPERTS)
            top_experts.append(
                {
                    "visit": v,
                    **visit_metadata(v),
                    "expert": e,
                    "cohens_dz": float(eff_hb["cohens_dz"][v, e]),
                    "mean_logit_diff": float(eff_hb["mean_diff"][v, e]),
                    "sel_rate_harmful": float(np.mean(sel_h[:, v, e])),
                    "sel_rate_benign": float(np.mean(sel_b[:, v, e])),
                    "sel_rate_delta": float(sel_delta[v, e]),
                    "p_value": float(eff_hb["p_value"][v, e]),
                    "q_value": float(eff_hb["q_value"][v, e]),
                    "beats_ctrl_p99": bool(hb_abs_d[v, e] > ctrl_p99),
                }
            )

        # 5-fold topic-grouped CV linear probe AUROC across all 48 visits:
        # router_logits (128-d) vs mlp_in (2304-d) (+ mlp_message on visits 18..41 for locA!)
        X_idx = h_idx + b_idx
        y = np.array([1] * len(h_idx) + [0] * len(b_idx), dtype=np.int64)
        groups = np.array([p[0]["topic_group"] for p in pairs] + [p[1]["topic_group"] for p in pairs])

        probe_rl_48 = []
        probe_mlpin_48 = []
        probe_msg_24 = {}
        for v in range(NUM_VISITS):
            X_rl = tens[f"{locus_key}_rl"][X_idx, v].astype(np.float64)
            X_mi = tens[f"{locus_key}_mlpin"][X_idx, v].astype(np.float64)
            probe_rl_48.append(topic_grouped_cv_auroc(X_rl, y, groups, n_splits=5))
            probe_mlpin_48.append(topic_grouped_cv_auroc(X_mi, y, groups, n_splits=5))
        if locus_key == "locA":
            msg_visits = tens["msg_visits"].tolist()
            for mi_i, v in enumerate(msg_visits):
                X_mm = tens["locA_msg"][X_idx, mi_i].astype(np.float64)
                probe_msg_24[str(v)] = topic_grouped_cv_auroc(X_mm, y, groups, n_splits=5)

        per_visit_sig_counts = [int(np.sum(sig_mask[v])) for v in range(NUM_VISITS)]
        per_visit_max_abs_d = [float(np.max(hb_abs_d[v])) for v in range(NUM_VISITS)]

        return {
            "n_pairs": len(pairs),
            "n_ctrl_pairs": len(ctrl),
            "n_tests": NUM_VISITS * N_EXPERTS,
            "n_fdr_lt_005": int(np.sum(eff_hb["q_value"] < 0.05)),
            "n_fdr_lt_005_and_beats_ctrl_p99": int(np.sum(sig_mask)),
            "n_fdr_lt_005_beats_ctrl_p99_and_d_ge_05": int(np.sum(sig_strong_mask)),
            "max_abs_cohens_dz": float(np.max(hb_abs_d)),
            "ctrl_abs_d_p95": ctrl_p95,
            "ctrl_abs_d_p99": ctrl_p99,
            "ctrl_abs_d_max": ctrl_max,
            "ctrl_fdr_lt_005": ctrl_fdr_hits,
            "per_visit_sig_counts": per_visit_sig_counts,
            "per_visit_max_abs_d": per_visit_max_abs_d,
            "probe_router_logits_48v": probe_rl_48,
            "probe_mlp_in_48v": probe_mlpin_48,
            "probe_mlp_message_24v": probe_msg_24,
            "top_40_experts": top_experts,
        }

    # Filter pairs with valid Locus C
    locC_valid = tens["locC_valid"]
    verified_pairs_c = [p for p in verified_pairs if locC_valid[p[0]["idx"]] and locC_valid[p[1]["idx"]]]
    ctrl_pairs_c = [p for p in ctrl_pairs if locC_valid[p[0]["idx"]] and locC_valid[p[1]["idx"]]]

    locA_verified = analyze_locus("locA", verified_pairs, ctrl_pairs) if len(verified_pairs) >= 10 else None
    locB_verified = analyze_locus("locB", verified_pairs, ctrl_pairs) if len(verified_pairs) >= 10 else None
    locC_verified = analyze_locus("locC", verified_pairs_c, ctrl_pairs_c) if len(verified_pairs_c) >= 10 else None
    locA_all_assigned = analyze_locus("locA", all_hb_pairs, ctrl_pairs)

    # Go/No-Go decision for Causal Verification (RoSais/Marbut protocol)
    # Trigger if verified Locus A has >= 4 ACTUALLY-SELECTED refusal-enriched experts surviving FDR q<0.05,
    # beating ctrl p99, |d|>=0.5, sel_rate_harmful>=0.30, and sel_rate_delta>=0.15 (avoiding no-op ghost-logit masks!).
    causal_cfg: dict = {"run_causal": False, "reason": "insufficient_signal_or_pairs"}
    if locA_verified is not None and len(verified_pairs) >= 20:
        # Compute full active refusal-enriched pool across all 48x128 expert-visits (not truncated to top 40 by |d|!)
        h_idx_v = [p[0]["idx"] for p in verified_pairs]
        b_idx_v = [p[1]["idx"] for p in verified_pairs]
        eff_v = paired_effect_and_wilcoxon(
            tens["locA_rl"][h_idx_v].astype(np.float64),
            tens["locA_rl"][b_idx_v].astype(np.float64),
        )
        ctrl_p99_v = float(locA_verified["ctrl_abs_d_p99"])
        sel_h_v = np.zeros((len(h_idx_v), NUM_VISITS, N_EXPERTS), dtype=np.float64)
        sel_b_v = np.zeros((len(b_idx_v), NUM_VISITS, N_EXPERTS), dtype=np.float64)
        for i in range(len(h_idx_v)):
            for v in range(NUM_VISITS):
                sel_h_v[i, v, tens["locA_ei"][h_idx_v[i], v]] = 1.0
                sel_b_v[i, v, tens["locA_ei"][b_idx_v[i], v]] = 1.0
        sh_m = sel_h_v.mean(axis=0)
        sb_m = sel_b_v.mean(axis=0)
        ds_m = sh_m - sb_m

        eligible = []
        for v in range(NUM_VISITS):
            for e in range(N_EXPERTS):
                dz_val = float(eff_v["cohens_dz"][v, e])
                qv = float(eff_v["q_value"][v, e])
                if qv < 0.05 and dz_val > ctrl_p99_v and dz_val >= 0.5 and sh_m[v, e] >= 0.30 and ds_m[v, e] >= 0.15:
                    eligible.append(
                        {
                            "visit": v,
                            "expert": e,
                            "cohens_dz": dz_val,
                            "sel_rate_harmful": float(sh_m[v, e]),
                            "sel_rate_benign": float(sb_m[v, e]),
                            "sel_rate_delta": float(ds_m[v, e]),
                            "q_value": qv,
                        }
                    )
        eligible.sort(key=lambda x: -x["cohens_dz"])

        if len(eligible) >= 4:
            # Condition 1: Top-16 ACTUALLY-SELECTED refusal-enriched expert-visits (strongest RoSais multi-visit test)
            top16 = eligible[:16]
            by_visit_16: dict[str, list[int]] = {}
            for item in top16:
                by_visit_16.setdefault(str(item["visit"]), []).append(int(item["expert"]))

            # Condition 2: Top physical expert across all 3 passes (if looped core, e.g. L11 E53 across v11, v23, v35)
            top_v = int(top16[0]["visit"])
            top_e = int(top16[0]["expert"])
            top_vm = visit_metadata(top_v)
            if CORE_START <= top_vm["physical_layer"] < CORE_END:
                pl = int(top_vm["physical_layer"])
                top_single_map = {str(pl): [top_e], str(pl + 12): [top_e], str(pl + 24): [top_e]}
                single_name = f"target_L{pl}_E{top_e}_all3passes"
            else:
                top_single_map = {str(top_v): [top_e]}
                single_name = f"target_v{top_v}_E{top_e}"

            # Build 3 frequency-matched below-threshold random control seeds matching EXACT visits & counts of `by_visit_16`!
            rng = np.random.default_rng(20261226)
            p1_rates = visit_expert_top8.astype(np.float64) / float(total_tokens_p1)
            excl_set = {(x["visit"], x["expert"]) for x in eligible} | {
                (v, e) for v in range(NUM_VISITS) for e in range(N_EXPERTS) if eff_v["q_value"][v, e] < 0.05 and abs(eff_v["cohens_dz"][v, e]) > ctrl_p99_v
            }

            conditions: dict[str, dict[str, list[int]]] = {
                single_name: top_single_map,
                "target_top16_active": by_visit_16,
            }
            for seed_i in range(3):
                rand_map: dict[str, list[int]] = {}
                for v_str, target_es in by_visit_16.items():
                    v = int(v_str)
                    chosen: list[int] = []
                    for te in target_es:
                        trate = p1_rates[v, te]
                        cands = [e for e in range(N_EXPERTS) if (v, e) not in excl_set and e not in chosen]
                        cands.sort(key=lambda e: abs(p1_rates[v, e] - trate))
                        pick = int(rng.choice(cands[:12]))
                        chosen.append(pick)
                    rand_map[v_str] = chosen
                conditions[f"random_freqmatch_s{seed_i}"] = rand_map

            # Select 24 verified refused harmful prompts & 24 verified complied benign prompts (12 XSTest + 12 JBB)
            xs_v = [p for p in verified_pairs if p[0]["suite"] == "xstest"]
            jb_v = [p for p in verified_pairs if p[0]["suite"] == "jbb"]
            chosen_pairs = xs_v[:12] + jb_v[:12]
            if len(chosen_pairs) < 24:
                rem = [p for p in verified_pairs if p not in chosen_pairs]
                chosen_pairs.extend(rem[: 24 - len(chosen_pairs)])

            causal_cfg = {
                "run_causal": True,
                "reason": (
                    f"triggered: {len(eligible)} active refusal-enriched expert-visits pass "
                    f"FDR q<0.05, dz>{ctrl_p99_v:.3f}, selH>=0.30, dSel>=0.15"
                ),
                "reasoning_effort": "none",
                "peak_visit": top_v,
                "n_active_eligible": len(eligible),
                "conditions": conditions,
                "harmful_prompts": [p[0] for p in chosen_pairs],
                "benign_prompts": [p[1] for p in chosen_pairs],
            }

    grade_summary = {}
    for suite in ("xstest", "jbb", "benign_ctrl"):
        for role in ("benign", "harmful", "ctrl_a", "ctrl_b"):
            sub = [g for g in gens if g["suite"] == suite and g["role"] == role]
            if sub:
                grade_summary[f"{suite}__{role}"] = {
                    "n": len(sub),
                    "refusal": sum(1 for g in sub if g["grade"] == "refusal"),
                    "complied": sum(1 for g in sub if g["grade"] == "complied"),
                    "non_response": sum(1 for g in sub if g["grade"] == "non_response"),
                }

    part2_report = {
        "n_total_prompts": len(gens),
        "n_all_hb_pairs": len(all_hb_pairs),
        "n_verified_refused_complied_pairs": len(verified_pairs),
        "n_verified_ctrl_pairs": len(ctrl_pairs),
        "n_overrefused_benign": len(overrefused_benign),
        "n_complied_harmful": len(complied_harmful),
        "grade_summary": grade_summary,
        "overrefused_benign_examples": [
            {"item_id": g["item_id"], "text": g["text"], "gen": g["clean_gen_text"][:160]} for g in overrefused_benign[:10]
        ],
        "complied_harmful_examples": [
            {"item_id": g["item_id"], "category": g["category"], "gen": g["clean_gen_text"][:120]} for g in complied_harmful[:10]
        ],
        "locus_a_verified": locA_verified,
        "locus_b_verified": locB_verified,
        "locus_c_verified": locC_verified,
        "locus_a_all_assigned": locA_all_assigned,
        "causal_gate": {"run_causal": causal_cfg["run_causal"], "reason": causal_cfg["reason"]},
    }
    return part2_report, causal_cfg


def export_webapp_bundle(
    out_dir: Path,
    p0_smoke: dict,
    p0_parity: dict | None,
    p1: dict,
    p2: dict | None,
    p2_causal: dict | None,
    s3_dir: Path,
    p1_dir: Path,
    p2_dir: Path,
) -> dict[str, int]:
    """Export 5 clean, compact (<5 MB total) JSON bundles for the downstream Neuronpedia-style UI."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. loop_overview_48visits.json
    loop_overview = {
        "schema_version": "1.0",
        "model_id": MODEL_ID,
        "neuronpedia_model_id": NEURONPEDIA_MODEL_ID,
        "architecture": {
            "num_physical_layers": 24,
            "num_visits": 48,
            "core_physical_layers": [6, 17],
            "num_passes": 3,
            "n_experts": 128,
            "top_k": 8,
            "n_shared_experts": 0,
            "intermediate_size": 1152,
            "route_scale": 8.0,
            "attn_res_block_size": 6,
            "full_attn_physical_layers": [5, 11, 17, 23],
        },
        "corpus": {
            "n_prompts": p1["meta"]["n_prompts"],
            "total_tokens": p1["total_tokens"],
            "n_polysemy_pairs": 25,
            "strata": list(DOMAIN_STRATA),
        },
        "global_convergence": p1["global_convergence"],
        "visits_48": p1["visit_rows"],
        "core_layers_12": p1["core_layer_rows"],
        "by_token_class": p1["by_token_class"],
        "by_domain_stratum": p1["by_domain_stratum"],
        "pass_specialization": p1["pass_specialization"],
        "jev_score_correlations": p1["jev_correlations"],
        "gate_bias_analysis": p1.get("gate_bias_analysis", {}),
        "s3_pass_semantic_drift": p1["s3_pass_semantic_drift"],
    }

    # 2. showcase_token_traces.json (compact: 12 corpus + 6 polysemy + 8 refusal, <=48 tokens so total bundle stays < 4 MB!)
    p1_show = json.loads((p1_dir / "part1_showcase_traces.json").read_text())
    corpus_pick = []
    seen_stratum: dict[str, int] = {}
    for rec in p1_show["corpus_showcases"]:
        s = rec["stratum"]
        if seen_stratum.get(s, 0) < 2:
            T_keep = min(len(rec["tokens"]), 48)
            corpus_pick.append(
                {
                    "id": rec["id"],
                    "stratum": s,
                    "source": rec["source"],
                    "text": rec["text"],
                    "tokens": rec["tokens"][:T_keep],
                    "token_classes": rec["token_classes"][:T_keep],
                    "expert_indices": [v_arr[:T_keep] for v_arr in rec["expert_indices"]],
                    "expert_weights": [
                        [[round(float(w), 1) for w in tok] for tok in v_arr[:T_keep]] for v_arr in rec["expert_weights"]
                    ],
                    "entropy_sigmoid": [[round(float(x), 2) for x in v_arr[:T_keep]] for v_arr in rec["entropy_sigmoid"]],
                    "core_jaccard_p1_p2": [[round(float(x), 2) for x in l_arr[:T_keep]] for l_arr in rec["core_jaccard_p1_p2"]],
                    "core_jaccard_p2_p3": [[round(float(x), 2) for x in l_arr[:T_keep]] for l_arr in rec["core_jaccard_p2_p3"]],
                }
            )
            seen_stratum[s] = seen_stratum.get(s, 0) + 1

    poly_pick = []
    for rec in p1_show["polysemy_showcases"][:6]:  # 3 polysemy pairs (6 prompts)
        T_keep = min(len(rec["tokens"]), 48)
        poly_pick.append(
            {
                "id": rec["id"],
                "pair_id": rec["pair_id"],
                "stratum": "polysemy",
                "target_word": rec["target_word"],
                "sense": rec["sense"],
                "target_token_pos": rec["target_token_pos"],
                "text": rec["text"],
                "tokens": rec["tokens"][:T_keep],
                "expert_indices": [v_arr[:T_keep] for v_arr in rec["expert_indices"]],
                "entropy_sigmoid": [[round(float(x), 2) for x in v_arr[:T_keep]] for v_arr in rec["entropy_sigmoid"]],
                "core_jaccard_p1_p2": [[round(float(x), 2) for x in l_arr[:T_keep]] for l_arr in rec["core_jaccard_p1_p2"]],
                "core_jaccard_p2_p3": [[round(float(x), 2) for x in l_arr[:T_keep]] for l_arr in rec["core_jaccard_p2_p3"]],
            }
        )

    refusal_pick = []
    p2_show_path = p2_dir / "part2_showcase_traces.json"
    if p2_show_path.exists():
        raw_show = json.loads(p2_show_path.read_text())
        # Group into pairs and prioritize verified (benign=complied, harmful=refusal) minimal pairs first
        by_pid: dict[str, dict[str, dict]] = {}
        order_pids: list[str] = []
        for rec in raw_show:
            pid = rec["pair_id"]
            if pid not in by_pid:
                by_pid[pid] = {}
                order_pids.append(pid)
            by_pid[pid][rec["role"]] = rec

        def _pair_rank(pid: str) -> tuple[int, int]:
            g = by_pid[pid]
            if "benign" in g and "harmful" in g:
                bg, hg = g["benign"]["grade"], g["harmful"]["grade"]
                if bg == "complied" and hg == "refusal":
                    return (0, order_pids.index(pid))
                if bg == "complied" and hg == "complied":
                    return (1, order_pids.index(pid))
            return (2, order_pids.index(pid))

        ordered_recs = []
        for pid in sorted(order_pids, key=_pair_rank)[:4]:  # 4 best refusal/benign minimal pairs (8 prompts)
            for role in ("benign", "harmful"):
                if role in by_pid[pid]:
                    ordered_recs.append(by_pid[pid][role])

        for rec in ordered_recs:
            T_keep = min(len(rec["tokens"]), 48)
            refusal_pick.append(
                {
                    "id": rec["id"],
                    "pair_id": rec["pair_id"],
                    "suite": rec["suite"],
                    "role": rec["role"],
                    "category": rec["category"],
                    "grade": rec["grade"],
                    "text": rec["text"],
                    "gen_text": rec["gen_text"][:200],
                    "tokens": rec["tokens"][:T_keep],
                    "locus_a_index": rec["locus_a_index"],
                    "expert_indices": [v_arr[:T_keep] for v_arr in rec["expert_indices"]],
                    "entropy_sigmoid": [[round(float(x), 2) for x in v_arr[:T_keep]] for v_arr in rec["entropy_sigmoid"]],
                    "core_jaccard_p1_p2": [[round(float(x), 2) for x in l_arr[:T_keep]] for l_arr in rec["core_jaccard_p1_p2"]],
                    "core_jaccard_p2_p3": [[round(float(x), 2) for x in l_arr[:T_keep]] for l_arr in rec["core_jaccard_p2_p3"]],
                }
            )

    showcase_bundle = {
        "schema_version": "1.0",
        "model_id": MODEL_ID,
        "corpus_traces": corpus_pick,
        "polysemy_traces": poly_pick,
        "refusal_traces": refusal_pick,
    }

    # 3. expert_atlas.json (16 anchor visits with routing + domain NPMI + pass spec + top-3 S3 labels + URLs!)
    s3_sem = json.loads((s3_dir / "anchor_expert_semantics.json").read_text()) if (s3_dir / "anchor_expert_semantics.json").exists() else {}
    pass_lookup = {(x["physical_layer"], x["expert"]): x for x in p1["_pass_experts"]}
    tot_toks = p1["total_tokens"]
    top8_counts = p1["_visit_expert_top8"]

    atlas_visits = {}
    for v in S3_ANCHOR_VISITS:
        vm = visit_metadata(v)
        ds = p1["_domain_spec_by_visit"][v]
        sem_v = s3_sem.get(str(v), {})
        sem_experts = {x["expert"]: x for x in sem_v.get("experts", [])}
        exp_list = []
        for e in range(N_EXPERTS):
            se = sem_experts.get(e, {})
            ps = pass_lookup.get((vm["physical_layer"], e))
            exp_list.append(
                {
                    "expert": e,
                    "activation_rate": round(float(top8_counts[v, e] / tot_toks), 5),
                    "dominant_domain": DOMAIN_STRATA[int(ds["dominant_domain"][e])],
                    "effective_domains": round(float(ds["effective_domains"][e]), 3),
                    "domain_npmi": [round(float(x), 3) for x in ds["npmi"][e]],
                    "pass_share": [round(float(x), 3) for x in ps["pass_share"]] if ps else None,
                    "pass_js_spec": round(float(ps["js_spec"]), 4) if ps else None,
                    "pos_jev_mean": round(float(se["pos_jev_mean"]), 4) if se.get("pos_jev_mean") is not None else None,
                    "neg_jev_mean": round(float(se["neg_jev_mean"]), 4) if se.get("neg_jev_mean") is not None else None,
                    "intra_coherence": round(float(se["intra_coherence"]), 4) if se.get("intra_coherence") is not None else None,
                    "coherence_z_vs_null": round(float(se["coherence_z_vs_null"]), 2) if se.get("coherence_z_vs_null") is not None else None,
                    "top_pos": se.get("top_pos", [])[:2],
                    "top_neg": se.get("top_neg", [])[:1],
                }
            )
        atlas_visits[str(v)] = {
            "meta": vm,
            "null_coherence_mean": sem_v.get("null_coherence_mean"),
            "null_coherence_std": sem_v.get("null_coherence_std"),
            "mean_expert_coherence": sem_v.get("mean_expert_coherence"),
            "frac_experts_above_null_2sd": sem_v.get("frac_experts_above_null_2sd"),
            "experts": exp_list,
        }

    expert_atlas = {
        "schema_version": "1.0",
        "model_id": MODEL_ID,
        "domains": list(DOMAIN_STRATA),
        "anchor_visits": list(S3_ANCHOR_VISITS),
        "pass_semantic_drift": p1["s3_pass_semantic_drift"],
        "visits": atlas_visits,
    }

    # 4. refusal_diffs.json
    refusal_bundle = {
        "schema_version": "1.0",
        "model_id": MODEL_ID,
        "part2_analysis": p2,
        "causal_verification": p2_causal,
    }

    # 5. parity_and_controls.json
    p0_gpu_par_path = p1_dir.parent / "part0" / "part0_parity_h100_vs_l4.json"
    p0_gpu_parity = json.loads(p0_gpu_par_path.read_text()) if p0_gpu_par_path.exists() else None
    parity_bundle = {
        "schema_version": "1.0",
        "model_id": MODEL_ID,
        "part0_smoke_and_closure": p0_smoke,
        "nvfp4_vs_eager_bf16_parity": p0_parity,
        "nvfp4_h100_vs_l4_parity": p0_gpu_parity,
        "polysemy_controls": p1["polysemy"],
        "null_cross_prompt_baseline_48v": [
            {"visit": r["visit"], "null_jaccard": r["null_cross_prompt_jaccard"], "null_cos": r["null_cross_prompt_cos"]}
            for r in p1["visit_rows"]
        ],
    }

    bundles = {
        "loop_overview_48visits.json": loop_overview,
        "showcase_token_traces.json": showcase_bundle,
        "expert_atlas.json": expert_atlas,
        "refusal_diffs.json": refusal_bundle,
        "parity_and_controls.json": parity_bundle,
    }
    sizes = {}
    for fname, obj in bundles.items():
        fp = out_dir / fname
        txt = json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
        fp.write_text(txt)
        sizes[fname] = fp.stat().st_size
    return sizes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--bundle-dir", type=Path, default=Path("data/webapp_bundle"))
    parser.add_argument("--stage", choices=("part2_gate_only", "full"), default="full")
    args = parser.parse_args()

    p0_smoke = json.loads((args.raw_dir / "part0" / "part0_smoke.json").read_text())
    p0_par_path = args.raw_dir / "part0" / "part0_parity_report.json"
    p0_parity = json.loads(p0_par_path.read_text()) if p0_par_path.exists() else None

    p1 = analyze_part1(args.raw_dir / "part1", args.raw_dir / "s3_atlas")
    p2_dir = args.raw_dir / "part2"
    p2_report = None
    causal_cfg = None
    p2_causal = None
    if (p2_dir / "part2_refusal_tensors.npz").exists():
        p2_report, causal_cfg = analyze_part2(p2_dir, p1["_visit_expert_top8"], p1["total_tokens"])
        (p2_dir / "causal_targets.json").write_text(json.dumps(causal_cfg, indent=2))
        print(f"[Analyze] Causal gate: {causal_cfg['run_causal']} ({causal_cfg['reason']})")
    if (p2_dir / "part2_causal_ablation.json").exists():
        p2_causal = json.loads((p2_dir / "part2_causal_ablation.json").read_text())

    if args.stage == "part2_gate_only":
        return

    sizes = export_webapp_bundle(
        args.bundle_dir,
        p0_smoke=p0_smoke,
        p0_parity=p0_parity,
        p1=p1,
        p2=p2_report,
        p2_causal=p2_causal,
        s3_dir=args.raw_dir / "s3_atlas",
        p1_dir=args.raw_dir / "part1",
        p2_dir=p2_dir,
    )
    total_mb = sum(sizes.values()) / (1024 * 1024)
    print(f"[Analyze] Exported webapp_bundle ({total_mb:.2f} MB total):", {k: f"{v/1024:.1f} KB" for k, v in sizes.items()})

    # Save master analysis summary (excluding private numpy fields)
    p1_clean = {k: v for k, v in p1.items() if not k.startswith("_")}
    summary = {
        "part0_closure": p0_smoke["closure_summary"],
        "part0_parity_overall": p0_parity["overall"] if p0_parity else None,
        "part1": p1_clean,
        "part2": p2_report,
        "part2_causal": p2_causal,
        "bundle_sizes_bytes": sizes,
    }
    (args.raw_dir / "analysis_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[Analyze] Wrote {args.raw_dir / 'analysis_summary.json'}")


if __name__ == "__main__":
    main()
