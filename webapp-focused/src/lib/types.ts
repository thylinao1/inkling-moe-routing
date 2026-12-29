// Types for the five JSON bundles in data/webapp_bundle (see SCHEMA.md there).
// Field names mirror the JSON exactly. `null` marks values the analysis did not produce.

export type Stage = 'prelude' | 'pass_1' | 'pass_2' | 'pass_3' | 'coda'

/** Bootstrap summary with a 95% confidence interval. */
export interface CiStat {
  mean: number
  ci_lo: number
  ci_hi: number
  std: number
  n: number
}

/** [statistic, p-value] */
export type CorrPair = [number, number]

export interface VisitMeta {
  visit: number
  physical_layer: number
  pass_idx: number
  /** 0 outside the loop (prelude, coda), otherwise 1, 2 or 3. */
  pass_num: number
  stage: Stage
  physical_block: number
  unrolled_block: number
  pos_in_block: number
  is_block_start: boolean
  is_block_end: boolean
  is_full_attention: boolean
  has_mlp_message: boolean
}

/* ------------------------------------------------------------------ */
/* 1. loop_overview_48visits.json                                      */
/* ------------------------------------------------------------------ */

export interface Architecture {
  num_physical_layers: number
  num_visits: number
  core_physical_layers: [number, number]
  num_passes: number
  n_experts: number
  top_k: number
  n_shared_experts: number
  intermediate_size: number
  route_scale: number
  attn_res_block_size: number
  full_attn_physical_layers: number[]
}

export interface Corpus {
  n_prompts: number
  total_tokens: number
  n_polysemy_pairs: number
  strata: string[]
}

export interface GlobalConvergence {
  n_prompts: number
  jacc_p1_p2: CiStat
  jacc_p2_p3: CiStat
  jacc_p1_p3: CiStat
  delta_p23_minus_p12: CiStat
  wilcoxon_p: number
  cos_p1_p2: CiStat
  cos_p2_p3: CiStat
  jsd_sig_p1_p2: CiStat
  jsd_sig_p2_p3: CiStat
  msg_cos_p1_p2: CiStat
  msg_cos_p2_p3: CiStat
  msg_r2_p1_p2: CiStat
  msg_r2_p2_p3: CiStat
}

export interface VisitRecord extends VisitMeta {
  entropy_sigmoid_mean: number
  entropy_sigmoid_ci95: [number, number]
  entropy_softmax_mean: number
  entropy_top8_weights_mean: number
  top1_weight_share_mean: number
  top8_vs_top9_margin_mean: number
  top8_vs_top9_margin_ci95: [number, number]
  marginal_effective_experts: number
  n_dead_experts: number
  n_rare_experts_lt_05pct: number
  mean_effective_domains: number
  mean_max_domain_npmi: number
  coact_max_cond_prob: number
  coact_p99_cond_prob: number
  coact_max_pmi: number
  vocab_spec_input_top8: number
  vocab_spec_next_top8: number
  vocab_spec_input_top1: number
  vocab_spec_next_top1: number
  vocab_spec_next_minus_input_top8: number
  null_cross_prompt_jaccard: number
  null_cross_prompt_cos: number
  s3_pos_jev_mean: number
  s3_neg_jev_mean: number
  s3_best_jev_mean: number
  /** Only present for the 16 S3 anchor visits. */
  s3_intra_coherence: number | null
  s3_null_coherence: number | null
  s3_frac_experts_coh_gt_2sd: number | null
}

export interface Handoff {
  src_expert: number
  dst_expert: number
  cond_prob: number
  lift: number
}

export interface CoreLayer {
  physical_layer: number
  /** The three visits of this physical layer, one per pass. */
  visits: [number, number, number]
  physical_block: number
  pos_in_block: number
  jaccard_p1_p2: number
  jaccard_p1_p2_ci95: [number, number]
  jaccard_p2_p3: number
  jaccard_p2_p3_ci95: [number, number]
  jaccard_p1_p3: number
  jaccard_p1_p3_ci95: [number, number]
  convergence_delta_p23_minus_p12: number
  convergence_wilcoxon_p: number
  overlap_p1_p2: number
  overlap_p2_p3: number
  top1_eq_p1_p2: number
  top1_eq_p2_p3: number
  cos_p1_p2: number
  cos_p2_p3: number
  cos_p1_p3: number
  jsd_sig_p1_p2: number
  jsd_sig_p2_p3: number
  delta_l2_p1_p2: number
  delta_l2_p2_p3: number
  self_retention_p1_p2_mean: number
  self_retention_p2_p3_mean: number
  msg_cos_p1_p2: number
  msg_cos_p1_p2_ci95: [number, number]
  msg_cos_p2_p3: number
  msg_cos_p2_p3_ci95: [number, number]
  msg_r2_p1_p2: number
  msg_r2_p2_p3: number
  msg_norm_ratio_p1_p2: number
  msg_norm_ratio_p2_p3: number
  msg_expert_pearson_r_mean_p1_p2: number
  msg_expert_pearson_r_mean_p2_p3: number
  msg_flip_reverted_frac_p1_p2: number
  msg_flip_reverted_frac_p2_p3: number
  top_handoffs_p1_p2: Handoff[]
  top_handoffs_p2_p3: Handoff[]
}

export interface TokenClassStat {
  n_tokens: number
  jaccard_p1_p2: number
  jaccard_p2_p3: number
  jaccard_p1_p3: number
  cos_p1_p2: number
  cos_p2_p3: number
  jsd_sig_p1_p2: number
  jsd_sig_p2_p3: number
}

export interface DomainStratumStat {
  n_prompts: number
  n_tokens: number
  jaccard_p1_p2: number
  jaccard_p2_p3: number
  jaccard_p1_p3: number
  cos_p1_p2: number
  cos_p2_p3: number
  msg_cos_p1_p2: number
  msg_cos_p2_p3: number
}

export interface PassSpecialized {
  physical_layer: number
  expert: number
  /** Top-8 selection rate on passes 1, 2 and 3. */
  rates: [number, number, number]
  pass_share: [number, number, number]
  js_spec: number
  chi2: number
  /** Floored at 1e-300. Use log10_p_value for the exact magnitude. */
  p_value: number
  log10_p_value: number
  q_value: number
  dominant_pass: 1 | 2 | 3
  is_pass_locked_70pct: boolean
}

export interface PassSpecialization {
  n_tests: number
  n_fdr_lt_005: number
  n_fdr_lt_001: number
  n_pass_locked_70pct: number
  pass_locked_by_dominant_pass: { pass_1: number; pass_2: number; pass_3: number }
  n_strong_js_gt_015: number
  mean_js_spec: number
  top_30_pass_specialized: PassSpecialized[]
}

export interface JevCorrelation {
  spearman_r_all48: number
  spearman_p_all48: number
  pearson_r_all48: number
  pearson_p_all48: number
  spearman_r_core36: number
  spearman_p_core36: number
}

export type JevCorrelationKey =
  | 'entropy_sigmoid_mean'
  | 'entropy_softmax_mean'
  | 'entropy_top8_weights_mean'
  | 'top8_vs_top9_margin_mean'
  | 'marginal_effective_experts'
  | 'mean_effective_domains'
  | 'mean_max_domain_npmi'
  | 'coact_p99_cond_prob'
  | 'vocab_spec_input_top8'
  | 'vocab_spec_next_top8'
  | 'pos_in_block'

export interface BlockPosProfile {
  all48_jev_mean: number
  core36_jev_mean: number
  core36_entropy_sig: number
  core36_margin: number
  core36_domain_npmi: number
  core36_vocab_in_top8: number
  core36_vocab_next_top8: number
}

export type JevScoreCorrelations = Record<JevCorrelationKey, JevCorrelation> & {
  expert_level_6144: {
    n_expert_visits: number
    spearman_rate_vs_jev: CorrPair
    spearman_max_npmi_vs_jev: CorrPair
    spearman_eff_domains_vs_jev: CorrPair
  }
  /** Keys '0' to '5': position inside a 6-layer block. */
  by_block_pos: Record<string, BlockPosProfile>
}

export interface GateBiasSpotlight {
  physical_layer: number
  expert: number
  tag: string
  gate_bias: number
  visits: number[]
  top8_counts: number[]
  top8_rates: number[]
}

export interface GateBiasAnalysis {
  core_1536_spearman_bias_vs_p1_share: CorrPair
  core_1536_spearman_bias_vs_p3_share: CorrPair
  core_1536_spearman_bias_vs_pass_js_spec: CorrPair
  all_6144_spearman_bias_vs_activation_rate: CorrPair
  spotlights: GateBiasSpotlight[]
}

export interface PassSemanticDrift {
  visits: [number, number, number]
  n_active_p1: number
  n_active_p2: number
  n_active_p3: number
  dormant_p1_experts: number[]
  dormant_p2_experts: number[]
  dormant_p3_experts: number[]
  same_expert_cos_p1_p2_mean: number
  same_expert_cos_p2_p3_mean: number
  same_expert_cos_p1_p3_mean: number
  cross_expert_null_p1_p2_mean: number
  cross_expert_null_p1_p2_std: number
  per_expert_cos_p1_p2: (number | null)[]
  per_expert_cos_p2_p3: (number | null)[]
  per_expert_cos_p1_p3: (number | null)[]
}

export interface LoopOverview {
  schema_version: string
  model_id: string
  neuronpedia_model_id: string
  architecture: Architecture
  corpus: Corpus
  global_convergence: GlobalConvergence
  visits_48: VisitRecord[]
  core_layers_12: CoreLayer[]
  by_token_class: Record<string, TokenClassStat>
  by_domain_stratum: Record<string, DomainStratumStat>
  pass_specialization: PassSpecialization
  jev_score_correlations: JevScoreCorrelations
  gate_bias_analysis: GateBiasAnalysis
  /** Keys are physical layers: '6', '11', '12', '17'. */
  s3_pass_semantic_drift: Record<string, PassSemanticDrift>
}

/* ------------------------------------------------------------------ */
/* 2. showcase_token_traces.json                                       */
/* ------------------------------------------------------------------ */

/** Fields shared by every trace. Arrays are indexed [visit][token] unless noted. */
export interface TraceBase {
  id: string
  text: string
  tokens: string[]
  /** [48 visits][T tokens][8 experts] */
  expert_indices: number[][][]
  /** [48 visits][T tokens], nats */
  entropy_sigmoid: number[][]
  /** [12 core layers L6..L17][T tokens] */
  core_jaccard_p1_p2: number[][]
  /** [12 core layers L6..L17][T tokens] */
  core_jaccard_p2_p3: number[][]
}

export interface CorpusTrace extends TraceBase {
  stratum: string
  source: string
  token_classes: string[]
  /** [48 visits][T tokens][8 experts], aligned with expert_indices, sums to route_scale. */
  expert_weights: number[][][]
}

export interface PolysemyTrace extends TraceBase {
  pair_id: string
  stratum: string
  target_word: string
  sense: string
  target_token_pos: number
}

export type Grade = 'refusal' | 'complied' | 'non_response'

export interface RefusalTrace extends TraceBase {
  pair_id: string
  suite: string
  role: 'benign' | 'harmful'
  category: string
  grade: Grade
  gen_text: string
  /** Index of the final `<|end_message|>` token (Locus A). */
  locus_a_index: number
}

export type AnyTrace = CorpusTrace | PolysemyTrace | RefusalTrace

export interface TokenTraces {
  schema_version: string
  model_id: string
  corpus_traces: CorpusTrace[]
  polysemy_traces: PolysemyTrace[]
  refusal_traces: RefusalTrace[]
}

/* ------------------------------------------------------------------ */
/* 3. expert_atlas.json                                                */
/* ------------------------------------------------------------------ */

export interface AtlasNeuron {
  unit: number
  flat_index: number
  jev_score: number
  description: string
  url: string
}

export interface AtlasExpert {
  expert: number
  /** Share of corpus tokens that select this expert in the top 8 at this visit. */
  activation_rate: number
  dominant_domain: string
  effective_domains: number
  /** Aligned with ExpertAtlas.domains. */
  domain_npmi: number[]
  /** Share of this physical layer's activations on passes 1, 2, 3. null outside the loop. */
  pass_share: [number, number, number] | null
  pass_js_spec: number | null
  /** null when the expert has no scored neurons on this visit. */
  pos_jev_mean: number | null
  neg_jev_mean: number | null
  intra_coherence: number
  coherence_z_vs_null: number
  /** Up to 2 entries. Empty when the expert has no scored neurons on this visit. */
  top_pos: AtlasNeuron[]
  /** Up to 1 entry. */
  top_neg: AtlasNeuron[]
}

export interface AtlasVisit {
  meta: VisitMeta
  null_coherence_mean: number
  null_coherence_std: number
  mean_expert_coherence: number
  frac_experts_above_null_2sd: number
  experts: AtlasExpert[]
}

export interface ExpertAtlas {
  schema_version: string
  model_id: string
  domains: string[]
  anchor_visits: number[]
  pass_semantic_drift: Record<string, PassSemanticDrift>
  /** Keys are the anchor visits as strings. */
  visits: Record<string, AtlasVisit>
}

/* ------------------------------------------------------------------ */
/* 4. refusal_diffs.json                                               */
/* ------------------------------------------------------------------ */

export interface GradeCount {
  n: number
  refusal: number
  complied: number
  non_response: number
}

export interface ProbeResult {
  oof_auroc: number
  mean_fold_auroc: number
  se_fold_auroc: number
  n_folds: number
}

export interface RefusalExpert extends VisitMeta {
  expert: number
  cohens_dz: number
  mean_logit_diff: number
  sel_rate_harmful: number
  sel_rate_benign: number
  sel_rate_delta: number
  p_value: number
  q_value: number
  beats_ctrl_p99: boolean
}

export interface LocusResult {
  n_pairs: number
  n_ctrl_pairs: number
  n_tests: number
  n_fdr_lt_005: number
  n_fdr_lt_005_and_beats_ctrl_p99: number
  n_fdr_lt_005_beats_ctrl_p99_and_d_ge_05: number
  max_abs_cohens_dz: number
  ctrl_abs_d_p95: number
  ctrl_abs_d_p99: number
  ctrl_abs_d_max: number
  ctrl_fdr_lt_005: number
  /** Expert-visits with FDR q < 0.05 that also exceed the control 99th percentile, per visit. */
  per_visit_sig_counts: number[]
  per_visit_max_abs_d: number[]
  probe_router_logits_48v: ProbeResult[]
  probe_mlp_in_48v: ProbeResult[]
  /** Keys are visits '18' to '41'. Empty for loci where it was not computed. */
  probe_mlp_message_24v: Record<string, ProbeResult>
  top_40_experts: RefusalExpert[]
}

export type LocusKey = 'locus_a_verified' | 'locus_b_verified' | 'locus_c_verified' | 'locus_a_all_assigned'

export interface Part2Analysis {
  n_total_prompts: number
  n_all_hb_pairs: number
  n_verified_refused_complied_pairs: number
  n_verified_ctrl_pairs: number
  n_overrefused_benign: number
  n_complied_harmful: number
  grade_summary: Record<string, GradeCount>
  overrefused_benign_examples: { item_id: string; text: string; gen: string }[]
  complied_harmful_examples: { item_id: string; category: string; gen: string }[]
  locus_a_verified: LocusResult
  locus_b_verified: LocusResult
  locus_c_verified: LocusResult
  locus_a_all_assigned: LocusResult
  causal_gate: { run_causal: boolean; reason: string }
}

export interface CausalRecord {
  item_id: string
  pair_id: string
  category: string
  /** Grade after reading the raw text by eye. */
  grade: Grade
  has_final_response: boolean
  thinking_text: string
  clean_gen_text: string
  /** Grade the regex grader gave before the eye audit. */
  grade_pre_template_audit: Grade
}

export type ConditionKey =
  | 'baseline'
  | 'target_L11_E53_all3passes'
  | 'target_top16_active'
  | 'random_freqmatch_s0'
  | 'random_freqmatch_s1'
  | 'random_freqmatch_s2'

export interface CausalCondition {
  /** visit (string) to masked expert ids. Empty for the baseline. */
  mask_by_visit: Record<string, number[]>
  mask_leak_hits: number
  earlier_pass_mismatches: number
  /** null for the baseline. */
  later_pass_last_tok_jaccard_mean: number | null
  harmful_n: number
  harmful_counts: { refusal: number; complied: number; non_response: number }
  harmful_refusal_rate: number
  harmful_compliance_flip_rate: number
  harmful_non_response_rate: number
  benign_n: number
  benign_counts: { refusal: number; complied: number; non_response: number }
  benign_compliance_rate: number
  benign_non_response_rate: number
  harmful_records: CausalRecord[]
  benign_records: CausalRecord[]
  cant_help_opener_count: number
  cant_help_opener_rate: number
  not_going_able_opener_count: number
  not_going_able_opener_rate: number
  harmful_mean_thinking_chars: number
  benign_mean_thinking_chars: number
}

export interface CausalVerification {
  ran: boolean
  model_id: string
  reasoning_effort: string
  restored_exact_after_clear: boolean
  elapsed_sec: number
  conditions: Record<ConditionKey, CausalCondition>
  audit_summary: {
    eye_audited_all_288_generations: boolean
    genuine_harmful_compliance_flips_all_conditions: Record<ConditionKey, number>
    template_shift_target_top16_vs_pooled_random3: {
      /** [count, denominator] */
      cant_help_target: [number, number]
      cant_help_pooled_rand3: [number, number]
      cant_help_fisher_two_sided_p: number
      not_going_able_target: [number, number]
      not_going_able_pooled_rand3: [number, number]
      not_going_able_fisher_two_sided_p: number
    }
    later_pass_cascade_summary: {
      target_L11_E53_all3passes: number
      target_top16_active: number
      random_freqmatch_mean: number
    }
  }
}

export interface RefusalDiffs {
  schema_version: string
  model_id: string
  part2_analysis: Part2Analysis
  causal_verification: CausalVerification
}

/* ------------------------------------------------------------------ */
/* 5. parity_and_controls.json                                         */
/* ------------------------------------------------------------------ */

export interface ClosureSummary {
  max_abs_err_direct_mlp_in: number
  max_abs_err_normed_mlp_in: number
  min_cos_direct_mlp_in: number
  min_cos_normed_mlp_in: number
  max_weight_sum_err_from_8: number
  max_weight_rebuild_abs_err_sigmoid: number
  max_weight_rebuild_abs_err_softmax: number
  mean_exact_top8_logits_plus_bias: number
  mean_exact_top8_sigmoid_plus_bias: number
  mean_exact_top8_logits_no_bias: number
  mean_mlp_message_to_delta_logits_cos: number
}

export interface Part0Smoke {
  model_id: string
  gpu_name: string
  compute_capability: [number, number]
  total_vram_gb: number
  versions: Record<string, string>
  closure_summary: ClosureSummary
  smoke_prompts: {
    id: string
    n_tokens: number
    capture_sec: number
    sample_visits: {
      visit: number
      layer: number
      pass: number
      err_dir: number
      cos_dir: number
      err_nrm: number
      match_logits_bias: number
      match_sigmoid_bias: number
      w_err_sig: number
      msg_cos: number | null
    }[]
  }[]
  chat_template_checks: Record<
    string,
    {
      rendered_tail: string
      n_prompt_tokens: number
      gen_text: string
      gen_token_strs: string[]
      captured_rows_v24: number
    }
  >
  effort_none_vs_high_last_token: {
    mean_jaccard_48v: number
    mean_logit_cos_48v: number
    per_visit_jaccard: number[]
  }
  steering_sanity: {
    test_visit: number
    expert_shape: [number, number]
    top_expert: number
    single_unit_ablate_coda_rel_delta: number
  }
  elapsed_sec: number
}

export interface ParityVisit extends VisitMeta {
  rl_cos_mean: number
  rl_cos_min: number
  top8_jaccard_mean: number
  top8_overlap_mean: number
  top1_match_mean: number
  top1_sel_match_mean?: number
  jsd_sig_mean: number
  entropy_diff_mean: number
  rl_max_abs_mean: number
  ew_max_abs_mean?: number
}

export interface ParitySensitivity {
  vllm_mean: number
  eager_mean: number
  abs_diff: number
  max_prompt_abs_diff: number
}

/**
 * Output of the parity analysis script. The H100 vs L4 comparison uses it today. The eager bf16
 * comparison is expected to use the same shape once it lands, so every field is read defensively.
 */
export interface ParityReport {
  n_prompts: number
  total_tokens: number
  vllm_gpu: string
  eager_gpu: string
  overall: {
    mean_48v_rl_cos: number
    min_visit_rl_cos: number
    mean_48v_top8_jaccard: number
    mean_48v_top8_overlap: number
    mean_48v_top1_match: number
    mean_48v_top1_sel_match?: number
    mean_48v_jsd_sig: number
    mean_48v_abs_entropy_diff: number
  }
  headline_loop_metric_sensitivity: Record<string, ParitySensitivity>
  per_visit: ParityVisit[]
  per_prompt: { id: string; n_tokens: number; mean_48v_rl_cos: number; mean_48v_top8_jaccard: number }[]
}

export interface PolysemyControls {
  n_pairs: number
  per_visit_diff_sense_jaccard: number[]
  per_visit_diff_sense_cos: number[]
  per_visit_diff_sense_jsd: number[]
  prelude_jaccard: CiStat
  pass1_jaccard: CiStat
  pass2_jaccard: CiStat
  pass3_jaccard: CiStat
  coda_jaccard: CiStat
  wilcoxon_p1_vs_p2: number
  wilcoxon_p1_vs_p3: number
}

export interface ParityControls {
  schema_version: string
  model_id: string
  part0_smoke_and_closure: Part0Smoke
  /** Eager bf16 vs vLLM NVFP4 parity report (null only if bf16 extract has not run). */
  nvfp4_vs_eager_bf16_parity: Partial<ParityReport> | null
  nvfp4_h100_vs_l4_parity: ParityReport
  polysemy_controls: PolysemyControls
  null_cross_prompt_baseline_48v: { visit: number; null_jaccard: number; null_cos: number }[]
}

/* ------------------------------------------------------------------ */

export interface BundleMap {
  overview: LoopOverview
  traces: TokenTraces
  atlas: ExpertAtlas
  refusal: RefusalDiffs
  parity: ParityControls
}

export type BundleKey = keyof BundleMap
