// Standalone types for the zero-GPU-infra Inkling 2 Mini MoE static bundle.
// Designed for direct drop-in integration into hijohnnylin/neuronpedia.

export type MoeStage = 'prelude' | 'pass_1' | 'pass_2' | 'pass_3' | 'coda'

export type DiagramColorMode = 'explanation' | 'entropy' | 'active_experts'

export type ExpertMetricKey =
  | 'hubs_p1_p2'
  | 'pass3_locked'
  | 'topic_specialists'
  | 'refusal_shifted'
  | 'theme_coherence'
  | 'visit_active'

export interface MoeVisitSummary {
  visit: number
  physical_layer: number
  pass_idx: number
  pass_num: number
  stage: MoeStage
  physical_block: number
  unrolled_block: number
  pos_in_block: number
  is_block_start: boolean
  is_block_end: boolean
  is_full_attention: boolean
  has_mlp_message: boolean
  pooled_jev_mean: number
  pos_jev_mean: number
  neg_jev_mean: number
  entropy_sigmoid_mean: number
  marginal_effective_experts: number
  n_dead_experts: number
  n_s3_dormant_experts: number
  has_coherence: boolean
  top_expert: {
    expert: number
    rate: number
    summary: string
  }
}

/** Compact searchable index entry for one of the 6,144 (visit, expert) pairs. */
export interface MoeExpertIndexEntry {
  /** Unrolled visit index 0..47 */
  v: number
  /** Expert index 0..127 */
  e: number
  /** Top-8 activation rate (0..1) */
  r: number
  /** Top-1 activation rate (0..1) */
  r1: number
  /** Dominant domain index (0..5) or null when inactive in corpus */
  d: number | null
  /** Effective number of domains (1..6) or null when inactive */
  ed: number | null
  /** Pass share [P1, P2, P3] or null outside looped core */
  ps: [number, number, number] | null
  /** Pass specialization JS divergence or null outside core */
  pj: number | null
  /** Pooled positive+negative explanation score mean, or null if dormant */
  j: number | null
  /** Positive explanation score mean, or null if dormant */
  jp: number | null
  /** Intra-expert theme coherence z-score vs random null (16 anchor visits only) */
  cz: number | null
  /** Paired Cohen's dz (harmful vs benign) at final prompt token */
  rd: number
  /** Harmful selection rate at final prompt token */
  rh: number
  /** Benign selection rate at final prompt token */
  rb: number
  /** 1 if FDR q < 0.05 and beats benign topic-shift control p99, else 0 */
  rc: 0 | 1
  /** Shared physical router gate.bias for this expert */
  gb: number
  /** Number of scored positive neurons (of 1,152) */
  np: number
  /** Plain-English 1-line expert summary */
  s: string
  /** Compact search keywords (top triggers + top neuron labels) */
  kw: string
}

export interface MoeIndex48v {
  schema_version: string
  model_id: string
  neuronpedia_model_id: string
  corpus: {
    n_prompts: number
    total_tokens: number
    n_clean_input_tokens: number
    n_clean_next_tokens: number
    domains: string[]
  }
  refusal_meta: {
    n_verified_pairs: number
    n_ctrl_pairs: number
    ctrl_abs_d_p99: number
    n_fdr_beats_ctrl: number
  }
  anchor_visits: number[]
  visits_48: MoeVisitSummary[]
  experts_6144: MoeExpertIndexEntry[]
}

export interface MoeTokenTrigger {
  token: string
  rate: number
  lift: number
  count: number
}

export interface MoePartner {
  expert: number
  cond_prob: number
  lift: number
  count: number
  summary: string
}

export interface MoeHandoff extends MoePartner {
  visit: number
}

export interface MoeNeuronItem {
  unit: number
  flat_index: number
  jev_score: number
  description: string
  url: string
}

export interface MoeExpertDetail {
  expert: number
  visit: number
  physical_layer: number
  pass_num: number
  stage: MoeStage
  summary: string
  is_s3_dormant: boolean
  activation_rate: number
  top1_rate: number
  gate_bias: number
  dominant_domain: string | null
  effective_domains: number | null
  domain_npmi: number[] | null
  pass_share: [number, number, number] | null
  pass_rates: [number, number, number] | null
  pass_js_spec: number | null
  pos_jev_mean: number | null
  neg_jev_mean: number | null
  pooled_jev_mean: number | null
  n_pos_scored: number
  n_neg_scored: number
  intra_coherence: number | null
  coherence_z_vs_null: number | null
  refusal: {
    cohens_dz: number
    sel_rate_harmful: number
    sel_rate_benign: number
    q_value: number
    beats_ctrl_p99: boolean
  }
  top_input_tokens: MoeTokenTrigger[]
  top_next_tokens: MoeTokenTrigger[]
  cofiring: MoePartner[]
  handoffs_out: MoeHandoff[]
  handoffs_in: MoeHandoff[]
  self_retention_out: number | null
  self_retention_in: number | null
  top_pos: MoeNeuronItem[]
  top_neg: MoeNeuronItem[]
}

export interface MoeVisitDetail {
  schema_version: string
  model_id: string
  neuronpedia_model_id: string
  visit: number
  meta: {
    visit: number
    physical_layer: number
    pass_idx: number
    pass_num: number
    stage: MoeStage
    physical_block: number
    unrolled_block: number
    pos_in_block: number
    is_block_start: boolean
    is_block_end: boolean
    is_full_attention: boolean
    has_mlp_message: boolean
  }
  domains: string[]
  has_coherence: boolean
  null_coherence_mean: number | null
  null_coherence_std: number | null
  mean_expert_coherence: number | null
  frac_experts_above_null_2sd: number | null
  experts: MoeExpertDetail[]
}
