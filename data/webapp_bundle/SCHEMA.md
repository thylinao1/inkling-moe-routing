# Webapp Data Bundle Schema (`data/webapp_bundle/`)

Clean, compact (`< 5 MB` total), pre-verified JSON bundles ready for building a Neuronpedia-style interactive MoE routing explorer for **Inkling 2 Mini** (`thinkingmachines/Inkling-2-Mini`). All statistical reductions and p-values were computed in `float64` and verified against raw `.npz`/`.jsonl` artifacts via `scripts/verify_raw_parity.py`.

## Model Coordinate System
- **Unrolled Visits (`0..47`)**:
  - `0..5`: Prelude (physical layers `0..5`, Block 1, pass 0)
  - `6..17`: Looped Core Pass 1 (physical layers `6..17`, Blocks 2–3, `pass_num=1`)
  - `18..29`: Looped Core Pass 2 (physical layers `6..17`, Blocks 2–3, `pass_num=2`)
  - `30..41`: Looped Core Pass 3 (physical layers `6..17`, Blocks 2–3, `pass_num=3`)
  - `42..47`: Coda (physical layers `18..23`, Block 4, pass 0)
- **Experts & Neurons**: `128` routed experts per visit (`top_k=8`, `n_shared_experts=0`, `route_scale=8.0`), `1,152` units per expert (`147,456` neurons/visit, `7,077,888` total). Neuronpedia flat index mapping: `flat_index = expert * 1152 + unit`, URL `https://www.neuronpedia.org/inkling-2-mini/{visit}/{flat_index}`.

---

## Files

### 1. `loop_overview_48visits.json`
High-level 48-visit, 12-core-layer, token-class, domain-stratum, pass-specialization, and Neuronpedia S3 `jev_score` correlation curves.
- `architecture`: model dimensions, block structure, full-attention layers `[5, 11, 17, 23]`.
- `corpus`: `{n_prompts, total_tokens, n_polysemy_pairs, strata}`.
- `global_convergence`: prompt-clustered bootstrap 95% CIs (`n=600` prompts) for `jacc_p1_p2`, `jacc_p2_p3`, `jacc_p1_p3`, `delta_p23_minus_p12`, paired Wilcoxon `wilcoxon_p`, `cos_p1_p2/p2_p3`, `jsd_sig_p1_p2/p2_p3`, `msg_cos_p1_p2/p2_p3`, `msg_r2_p1_p2/p2_p3`.
- `visits_48`: array of 48 visit objects:
  - Visit metadata (`visit`, `physical_layer`, `pass_idx`, `pass_num`, `stage`, `physical_block`, `unrolled_block`, `pos_in_block`, `is_block_start`, `is_block_end`, `is_full_attention`, `has_mlp_message`).
  - Routing metrics: `entropy_sigmoid_mean`, `entropy_sigmoid_ci95`, `entropy_softmax_mean`, `entropy_top8_weights_mean`, `top1_weight_share_mean`, `top8_vs_top9_margin_mean`, `top8_vs_top9_margin_ci95`, `marginal_effective_experts`, `n_dead_experts`, `n_rare_experts_lt_05pct`.
  - Specialization & co-activation: `mean_effective_domains`, `mean_max_domain_npmi`, `coact_max_cond_prob`, `coact_p99_cond_prob`, `coact_max_pmi`, `vocab_spec_input_top8`, `vocab_spec_next_top8`, `vocab_spec_input_top1`, `vocab_spec_next_top1`, `vocab_spec_next_minus_input_top8`.
  - Null & S3 join: `null_cross_prompt_jaccard`, `null_cross_prompt_cos`, `s3_pos_jev_mean`, `s3_neg_jev_mean`, `s3_best_jev_mean`, `s3_intra_coherence`, `s3_null_coherence`, `s3_frac_experts_coh_gt_2sd`.
- `core_layers_12`: array of 12 physical looped layers (`6..17`) with cross-loop Jaccard/overlap/top1/cosine/JSD/delta-L2, self-retention, `mlp_message` attribution (`msg_cos`, `msg_r2`, `msg_expert_pearson_r_mean`, `msg_flip_reverted_frac`), and `top_handoffs_p1_p2` / `top_handoffs_p2_p3` (`src_expert`, `dst_expert`, `cond_prob`, `lift`).
- `by_token_class`, `by_domain_stratum`: stratified cross-loop stability metrics.
- `pass_specialization`: BH-FDR corrected pass-specialization summary across `1,536` `(layer, expert)` pairs + `top_30_pass_specialized`.
- `jev_score_correlations`: Spearman/Pearson correlations across all 48 visits, core 36 visits, 6-position block-boundary sawtooth (`by_block_pos`), and expert-level 6,144-pair correlations (`expert_level_6144`).
- `s3_pass_semantic_drift`: Pass 1 -> 2 -> 3 explanation-embedding centroid cosines vs. off-diagonal cross-expert null for physical layers `6, 11, 12, 17`.

### 2. `showcase_token_traces.json`
Interactive token-by-token routing inspector traces (all captured at strict `batch_size=1`).
- `corpus_traces`: 12 diverse prompts (2 per domain stratum, up to 72 tokens each) with `tokens`, `token_classes`, `expert_indices[48][T][8]`, `expert_weights[48][T][8]`, `entropy_sigmoid[48][T]`, `core_jaccard_p1_p2[12][T]`, `core_jaccard_p2_p3[12][T]`.
- `polysemy_traces`: 3 same-word different-sense pairs (6 prompts) with `target_word`, `sense`, `target_token_pos`, and full 48-visit traces.
- `refusal_traces`: 4 topic-matched harmful/benign minimal pairs (8 prompts) with `grade`, `gen_text`, `locus_a_index`, and full 48-visit traces.

### 3. `expert_atlas.json`
Combined routing + Neuronpedia S3 semantic atlas for the 16 anchor visits (`0, 5, 6, 11, 12, 17, 18, 23, 24, 29, 30, 35, 36, 41, 42, 47`).
- `domains`, `anchor_visits`, `pass_semantic_drift`.
- `visits[visit_str]`: visit-level coherence vs random-1,152-neuron null + `experts[0..127]`:
  - `expert`, `activation_rate`, `dominant_domain`, `effective_domains`, `domain_npmi[6]`, `pass_share[3]`, `pass_js_spec`, `pos_jev_mean`, `neg_jev_mean`, `intra_coherence`, `coherence_z_vs_null`, `top_pos` (top-3 highest-`jev_score` positive neuron descriptions + live `neuronpedia.org` URLs), `top_neg` (top-2 negative descriptions + URLs).

### 4. `refusal_diffs.json`
Topic-matched safety/refusal routing diff analysis (XSTest + JailbreakBench + benign-vs-benign controls, strict `batch_size=1`, `reasoning_effort="none"`).
- `part2_analysis`:
  - `grade_summary`, `n_verified_refused_complied_pairs`, `n_verified_ctrl_pairs`, `n_overrefused_benign`, `n_complied_harmful`, examples.
  - `locus_a_verified` (zero-lexical-confounder final prompt token), `locus_b_verified` (mean prompt content), `locus_c_verified` (first 3 generated tokens), `locus_a_all_assigned`:
    - BH-FDR counts (`q < 0.05`), comparison against benign topic-shift control `ctrl_abs_d_p95/p99/max`, `per_visit_sig_counts[48]`, `per_visit_max_abs_d[48]`.
    - 5-fold topic-grouped CV linear probe AUROCs (`oof_auroc`, `mean_fold_auroc`, `se_fold_auroc`) for `probe_router_logits_48v`, `probe_mlp_in_48v`, and `probe_mlp_message_24v`.
    - `top_40_experts`: highest `|cohens_dz|` expert-visits with `p_value`, `q_value`, `sel_rate_harmful`, `sel_rate_benign`, `beats_ctrl_p99`.
- `causal_verification`: Go/No-Go RoSais-style per-visit expert masking vs. 3 frequency-matched below-threshold random seeds across 30 refused harmful + 30 complied benign utility-control prompts (or explicit `{"ran": false, "reason": ...}` record if gate did not trigger).

### 5. `parity_and_controls.json`
Hardware/quantization sensitivity bars, Part 0 exact router closure, polysemy controls, and random-token baselines.
- `part0_smoke_and_closure`: exact router logit/bias/weight closure metrics, `reasoning_effort="none"` vs `"high"` routing similarity, and single-unit steering sanity check.
- `nvfp4_vs_eager_bf16_parity`: 20-prompt locked comparison between `vllm` NVFP4 and `eager` bf16 across all 48 visits (`rl_cos_mean`, `top8_jaccard_mean`, `top1_match_mean`, `jsd_sig_mean`, and `headline_loop_metric_sensitivity`).
- `polysemy_controls`: 25 same-word different-sense pairs across all 48 visits + paired Wilcoxon tests across passes.
- `null_cross_prompt_baseline_48v`: same-visit random cross-prompt token Jaccard & cosine null baselines.
