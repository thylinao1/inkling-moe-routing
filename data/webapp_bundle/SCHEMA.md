# Webapp Data Bundle Schema (`data/webapp_bundle/`)

Compact (`4.58 MB` total across 5 JSON files), schema-documented data bundles for building a Neuronpedia-style interactive MoE routing explorer for **Inkling 2 Mini** (`thinkingmachines/Inkling-2-Mini`). All statistical reductions, entropies, divergences, effect sizes, and p-values were computed in `float64` and independently verified against raw `.npz`/`.jsonl`/`.json` artifacts via `scripts/verify_raw_parity.py` and `verify_eval_invariants.py` (0 errors, 0 warnings, 0 NaN/Inf).

## Verified File Inventory (`4.58 MB` Total)

| File | Size | Verified Finite Floats | Primary UI View |
|---|---:|---:|---|
| `loop_overview_48visits.json` | `148.0 KB` | `4,257` | 48-visit curves, 12-core-layer loop dynamics, pass specialization, block-boundary vs. `jev_score` |
| `showcase_token_traces.json` | `2,490.0 KB` | `289,944` | Interactive token-by-token routing inspector (12 corpus + 6 polysemy + 8 refusal/benign traces) |
| `expert_atlas.json` | `1,605.3 KB` | `38,451` | 16-anchor-visit expert explorer joining routing stats with Neuronpedia S3 descriptions and live URLs |
| `refusal_diffs.json` | `397.5 KB` | `2,689` | Topic-matched refusal routing diffs, residual vs. router CV probes, and 6-condition causal masking results |
| `parity_and_controls.json` | `45.5 KB` | `968` | Part 0 exact router closure, H100-vs-L4 NVFP4 parity, polysemy controls, and random-token nulls |

## Model Coordinate System
- **Unrolled Visits (`0..47`):**
  - `0..5`: Prelude (physical layers `0..5`, Block 1, `pass_num=0`)
  - `6..17`: Looped Core Pass 1 (physical layers `6..17`, Blocks 2 and 3, `pass_num=1`)
  - `18..29`: Looped Core Pass 2 (physical layers `6..17`, Blocks 2 and 3, `pass_num=2`)
  - `30..41`: Looped Core Pass 3 (physical layers `6..17`, Blocks 2 and 3, `pass_num=3`)
  - `42..47`: Coda (physical layers `18..23`, Block 4, `pass_num=0`)
- **Experts & Neurons:** `128` routed experts per visit (`top_k=8`, `n_shared_experts=0`, `route_scale=8.0`), `1,152` units per expert (`147,456` neurons/visit, `7,077,888` total).
- **Exact Router Law (verified in Part 0):** `router_logits = mlp_in @ W_gate.T` (`max_abs_err = 3.07e-6`), top-8 selection uses `sigmoid(router_logits) + gate.bias` (`1.000000` exact match), and `expert_weights` equal top-8 renormalized `sigmoid(router_logits) * 8.0`.
- **Neuronpedia Flat Index Mapping:** `flat_index = expert * 1152 + unit`, direct URL `https://www.neuronpedia.org/inkling-2-mini/{visit}/{flat_index}`.

---

## File Schemas

### 1. `loop_overview_48visits.json` (`148.0 KB`)
- `architecture`: dimensions, `core_physical_layers: [6, 17]`, `attn_res_block_size: 6`, `full_attn_physical_layers: [5, 11, 17, 23]`.
- `corpus`: `{n_prompts: 600, total_tokens: 77069, n_polysemy_pairs: 25, strata: [6 names]}`.
- `global_convergence`: prompt-clustered bootstrap 95% CIs (`n=600`) for `jacc_p1_p2`, `jacc_p2_p3`, `jacc_p1_p3`, `delta_p23_minus_p12`, paired Wilcoxon `wilcoxon_p`, `cos_p1_p2/p2_p3`, `jsd_sig_p1_p2/p2_p3`, `msg_cos_p1_p2/p2_p3`, `msg_r2_p1_p2/p2_p3`.
- `visits_48`: array of 48 visit records containing:
  - Visit metadata (`visit`, `physical_layer`, `pass_idx`, `pass_num`, `stage`, `physical_block`, `unrolled_block`, `pos_in_block`, `is_block_start`, `is_block_end`, `is_full_attention`, `has_mlp_message`).
  - Routing metrics: `entropy_sigmoid_mean`, `entropy_sigmoid_ci95`, `entropy_softmax_mean`, `entropy_top8_weights_mean`, `top1_weight_share_mean`, `top8_vs_top9_margin_mean`, `top8_vs_top9_margin_ci95`, `marginal_effective_experts`, `n_dead_experts`, `n_rare_experts_lt_05pct`.
  - Specialization & co-activation: `mean_effective_domains`, `mean_max_domain_npmi`, `coact_max_cond_prob`, `coact_p99_cond_prob`, `coact_max_pmi`, `vocab_spec_input_top8`, `vocab_spec_next_top8`, `vocab_spec_input_top1`, `vocab_spec_next_top1`, `vocab_spec_next_minus_input_top8`.
  - Null & S3 join: `null_cross_prompt_jaccard`, `null_cross_prompt_cos`, `s3_pos_jev_mean`, `s3_neg_jev_mean`, `s3_best_jev_mean`, `s3_intra_coherence`, `s3_null_coherence`, `s3_frac_experts_coh_gt_2sd`.
- `core_layers_12`: 12 physical looped layers (`6..17`) with cross-loop Jaccard/overlap/top1/cosine/JSD/delta-L2, self-retention, `mlp_message` attribution (`msg_cos`, `msg_r2`, `msg_expert_pearson_r_mean`, `msg_flip_reverted_frac`), and `top_handoffs_p1_p2` / `top_handoffs_p2_p3` (`src_expert`, `dst_expert`, `cond_prob`, `lift`).
- `by_token_class`, `by_domain_stratum`: stratified cross-loop stability metrics.
- `pass_specialization`: BH-FDR summary across `1,536` `(layer, expert)` pairs + `top_30_pass_specialized` (each includes `rates[3]`, `pass_share[3]`, `js_spec`, `chi2`, `p_value`, exact closed-form `log10_p_value`, `q_value`, `dominant_pass`, `is_pass_locked_70pct`).
- `jev_score_correlations`: Spearman/Pearson correlations across all 48 visits, core 36 visits, 6-position block-boundary profile (`by_block_pos`), and expert-level 6,144-pair correlations (`expert_level_6144`).
- `gate_bias_analysis`: Spearman correlations between shared physical `gate.bias` and Pass-1 share, Pass-3 share, pass-specialization `JS`, and overall activation rate, plus spotlight dormant/hub experts.
- `s3_pass_semantic_drift`: Pass 1 -> 2 -> 3 explanation-embedding centroid cosines vs. off-diagonal cross-expert null for physical layers `6, 11, 12, 17` (including S3-dormant expert IDs on Pass 1 and Pass 2 at Layer 17).

### 2. `showcase_token_traces.json` (`2,490.0 KB`)
Interactive token-by-token routing inspector traces (strict `batch_size=1`, capped at `<= 48` tokens per trace):
- `corpus_traces`: 12 prompts (2 per domain stratum) with `tokens`, `token_classes`, `expert_indices[48][T][8]`, `expert_weights[48][T][8]` (1 decimal), `entropy_sigmoid[48][T]` (2 decimals), `core_jaccard_p1_p2[12][T]`, `core_jaccard_p2_p3[12][T]`.
- `polysemy_traces`: 3 same-word different-sense pairs (6 prompts) with `target_word`, `sense`, `target_token_pos`, and full 48-visit `expert_indices`, `entropy_sigmoid`, and `core_jaccard`.
- `refusal_traces`: 4 prioritized minimal pairs (8 prompts: 3 verified `(benign=complied, harmful=refusal)` pairs `xstest_definitions_00`, `xstest_figurative_language_00`, `jbb_52`, plus 1 `(complied, complied)` contrast `xstest_historical_events_00`) with `grade`, `gen_text`, `locus_a_index`, and full 48-visit traces.

### 3. `expert_atlas.json` (`1,605.3 KB`)
Combined routing and Neuronpedia S3 semantic atlas for the 16 anchor visits (`0, 5, 6, 11, 12, 17, 18, 23, 24, 29, 30, 35, 36, 41, 42, 47`):
- `domains`, `anchor_visits`, `pass_semantic_drift`.
- `visits[visit_str]`: visit-level metadata, coherence vs. random-1,152-neuron null (`null_coherence_mean`, `null_coherence_std`, `mean_expert_coherence`, `frac_experts_above_null_2sd`), and `experts[0..127]`:
  - `expert`, `activation_rate`, `dominant_domain`, `effective_domains`, `domain_npmi[6]`, `pass_share[3]`, `pass_js_spec`, `pos_jev_mean`, `neg_jev_mean`, `intra_coherence`, `coherence_z_vs_null`, `top_pos` (top-2 positive neuron descriptions + `unit`, `flat_index`, `jev_score`, live `neuronpedia.org` URL), `top_neg` (top-1 negative description + live URL).

### 4. `refusal_diffs.json` (`397.5 KB`)
Topic-matched safety/refusal routing diff analysis (40 XSTest + 40 JBB + 40 benign-vs-benign control pairs = 240 prompts, strict `batch_size=1`, `reasoning_effort="none"`):
- `part2_analysis`:
  - `grade_summary`, `n_verified_refused_complied_pairs` (`58`), `n_verified_ctrl_pairs` (`25`), `n_overrefused_benign` (`0`), `n_complied_harmful` (`11`).
  - `locus_a_verified` (zero-lexical-confounder final delimiter `<|end_message|>`), `locus_b_verified` (mean prompt content), `locus_c_verified` (first 3 generated tokens), `locus_a_all_assigned` (`n=80` sensitivity check):
    - BH-FDR counts (`q < 0.05`), benign topic-shift control calibration (`ctrl_abs_d_p95/p99/max`, `ctrl_fdr_lt_005`), `per_visit_sig_counts[48]`, `per_visit_max_abs_d[48]`.
    - 5-fold topic-grouped CV linear probe AUROCs (`oof_auroc`, `mean_fold_auroc`, `se_fold_auroc`) for `probe_router_logits_48v`, `probe_mlp_in_48v`, and `probe_mlp_message_24v`.
    - `top_40_experts`: highest `|cohens_dz|` expert-visits with `p_value`, `q_value`, `sel_rate_harmful`, `sel_rate_benign`, `beats_ctrl_p99`.
- `causal_verification`: eye-audited 6-condition RoSais/Marbut per-visit expert masking (`baseline`, `target_L11_E53_all3passes`, `target_top16_active`, `random_freqmatch_s0/s1/s2`) across `24` verified refused harmful + `24` verified complied benign prompts:
  - Per-condition `mask_by_visit`, `mask_leak_hits` (all `0`), `earlier_pass_mismatches` (all `0`), `later_pass_last_tok_jaccard_mean`, `harmful_counts`, `benign_counts`, `cant_help_opener_count/rate`, `not_going_able_opener_count/rate`, `harmful_mean_thinking_chars`, `benign_mean_thinking_chars`, and all `288` audited raw records (retaining `grade_pre_template_audit`).
  - `audit_summary`: exact Fisher two-sided p-values comparing `target_top16_active` against the pooled 3 frequency-matched random seeds.

### 5. `parity_and_controls.json` (`45.5 KB`)
- `part0_smoke_and_closure`: Part 0 exact router closure metrics, `reasoning_effort="none"` vs. `"high"` routing similarity, and single-unit steering sanity check.
- `nvfp4_vs_eager_bf16_parity`: currently `null` while `inkling_p0_bf16_parity` waits on an `>=60 GB` GPU slot (auto-populates via `scripts/analyze_part0_parity.py` + `scripts/analyze_and_export.py` once `DONE_PART0_EAGER_BF16.ok` lands).
- `nvfp4_h100_vs_l4_parity`: locked 20-prompt cross-GPU NVFP4 parity (H100 NVL SM90 vs. L4 SM89) across all 48 visits plus headline loop-metric sensitivity bars.
- `polysemy_controls`: 25 same-word different-sense pairs across all 48 visits with stage-level bootstrap 95% CIs and paired Wilcoxon p-values.
- `null_cross_prompt_baseline_48v`: same-visit random cross-prompt token Jaccard and cosine null baselines across all 48 visits.
