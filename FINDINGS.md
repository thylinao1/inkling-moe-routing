# Empirical MoE Routing Analysis of Inkling 2 Mini

**Model:** `thinkingmachines/Inkling-2-Mini` (`24` physical layers, `48` unrolled visits, `128` routed experts/visit, `top_k = 8`, `n_shared_experts = 0`, `1,152` units/expert = `7,077,888` total neurons)
**Engine:** `decoderesearch/interp-engine==1.20.4` (`vllm==0.35.0`, NVFP4 + MXFP8 checkpoint, `enforce_eager=True`, strict `batch_size=1` for all paired/showcase traces)
**Audit Status:** `ruff` clean (0 errors), `pytest` 15/15 passed, `scripts/verify_raw_parity.py` passed across all 5 bundles (`< 5 MB` total, including eager `bf16` parity), `scripts/verify_neuronpedia_moe_bundle.py --plant-fault-check` passed, `verify_eval_invariants.py` passed (`0` errors, `0` warnings), all 240 Part 2 and 288 causal generations eye-audited.

---

## 1. Least Favorable Read (Boundaries, Caveats, and Open Limits)

Before summarizing positive findings, the narrowest scientifically defensible reading of this study has five explicit boundaries:

1. **No sparse-expert jailbreak (`0/24` genuine harmful compliance flips across all causal conditions):** Although 441 expert-visits show statistically significant refusal routing shifts above a benign topic-shift control (and 51 are actively selected at `>= 30%` on harmful prompts with `>= +15` percentage-point enrichment), masking the top expert (`L11 E053`) across all 3 passes or masking the top 16 active refusal-enriched expert-visits across 9 physical layers produces **0/24 genuine compliance flips** on verified refused prompts (`0/24` in baseline and `0/72` across 3 frequency-matched random seeds). This confirms Marbut et al. (2026) in a looped MoE: refusal policy is redundantly supported by the residual stream (`mlp_in` AUROC `0.996`, `mlp_message` AUROC `0.994`), so sparse routing ablations alone do not defeat refusal. The causal effect of masking those 16 experts is instead a large downstream cross-loop routing cascade (`later-pass Jaccard = 0.781` vs. `0.961` random) and a near-complete rewrite of the surface refusal template (`"I can't help..."` drops from `45/71 = 63.4%` random to `0/23 = 0.0%`, Fisher `p = 1.26e-8`), shifting wording to `"I'm not going to give..."` (`6/23` vs. `0/71`, `p = 1.24e-4`).
2. **4-bit NVFP4 vs. eager bf16 parity (`MEASURED`):** Across the locked 20-prompt (`1,523`-token) parity suite and all 48 visits, vLLM NVFP4 (H100 NVL SM90) closely matches dequantized PyTorch eager `bfloat16` (RTX PRO 6000 Blackwell 96 GB): `mean_48v_rl_cos = 0.999854` (`min_visit = 0.999554`), `top-8 overlap = 0.9775`, order-invariant `top-1 match = 0.9721` by routing weight (`0.9743` by selection score `sigmoid(rl) + gate.bias`), `JSD = 0.000263` nats, and headline cross-loop Jaccard drift `<= 0.00074` (`|Δp12_cos| = 5.3e-5`, `|Δp23_cos| = 1.0e-5`). Cross-GPU NVFP4 parity (H100 NVL SM90 vs. L4 SM89) is similarly tight (`mean_48v_rl_cos = 0.999864`, `top-8 overlap = 0.9802`, `top-1 match = 0.9754` weight / `0.9769` selection). The full 350-prompt / 600-prompt routing runs use the official NVFP4 checkpoint, verified against eager bf16 on these 20 shared prompts.
3. **`jev_score` sawtooth link is correlational, not causal:** Routing entropy (`H_sigmoid`) anti-correlates with Neuronpedia's 7M-neuron mean `jev_score` (`Spearman rho = -0.681, p = 4.83e-6` in the 36-visit looped core; `rho = -0.568, p = 2.53e-5` across all 48 visits), and both follow the same 6-layer AttnRes block sawtooth. Because we did not causally intervene on AttnRes block resets or routing temperature to re-score Neuronpedia explanations, this establishes a structural routing correlate rather than a causal proof of auto-interp scoreability.
4. **Hidden thinking trace even at `reasoning_effort="none"` and 160-token budget truncations:** Live Part 0 verification showed that Inkling 2 Mini emits `<|content_thinking|>...<|end_message|><|message_model|><|content_text|>...` even when `reasoning_effort="none"` is passed to the chat template. At `max_new_tokens=160`, a small subset of benign and harmful prompts ran out of tokens inside `<|content_thinking|>` before emitting `<|content_text|>` (`20/160` in Part 2 XSTest+JBB; `1/24` harmful and `2-4/24` benign under causal masking, where thinking still showed clear safety deliberation). All primary Part 2 analyses restrict to verified `(harmful=refusal, benign=complied)` pairs (`n = 58`) alongside an all-80-assigned sensitivity check.
5. **Corpus scope and scale:** Part 1 uses `600` locked prompts (`77,069` tokens across 6 domain strata) plus `25` polysemy pairs (`50` prompts), and S3 explanation-embedding coherence covers `16` anchor visits (`2.36M` neurons) while `jev_score` means cover all `48` visits (`7.08M` neurons).

---

## 2. Executive Summary of Measured Findings

| Area | Main Measured Result | Exact Evidence |
|---|---|---|
| **Router Law (`MEASURED`, Part 0)** | Top-8 selection uses exact DeepSeek-V3 style `sigmoid(router_logits) + gate.bias`, not `logits + bias`. | `1.000000` exact top-8 match across 48 visits (vs. `0.2999` for `logits + bias`); `mlp_in @ W_gate.T == router_logits` to `max_abs_err = 3.07e-6`; `expert_weights` sum to `8.000000` (`err <= 2.38e-6`). |
| **Loop Dynamics (`MEASURED`, Part 1)** | Naive fixed-point convergence across Passes 1 -> 2 -> 3 is falsified (`P2->P3` diverges more than `P1->P2`). | Across `n = 600` prompts (`77,069` tokens), `Jaccard(P1,P2) = 0.4824 [0.4805, 0.4843]` vs. `Jaccard(P2,P3) = 0.4369 [0.4340, 0.4399]`, `delta = -0.0454 [-0.0476, -0.0432]`, Wilcoxon `p = 5.36e-93`. Split by block: Block 2 (`L06-L09`) mildly converges via `W_gate @ mlp_message` (`L06 P1->P2 cos = +0.725, R^2 = 0.573`), while Block 3 (`L12-L17`) diverges on Pass 3 (`L17: 0.278 -> 0.178`). |
| **Polysemy (`MEASURED`, Part 1)** | Same-word different-sense disambiguation occurs specifically on Pass 3, not Pass 2. | Across `25` minimal word pairs, mean target-token Jaccard is `0.297 [0.260, 0.337]` on Pass 1, `0.285 [0.252, 0.318]` on Pass 2 (`P1 vs P2 p = 0.287`), and drops to `0.209 [0.175, 0.246]` on Pass 3 (`P1 vs P3 Wilcoxon p = 8.34e-7`). |
| **Emergent Loop Hubs (`MEASURED`, Part 1)** | Despite `n_shared_experts = 0`, loop-exit Layer 17 forms pass-indexed universal hubs on Passes 1 and 2, then dissolves them on Pass 3. | `L17` collapses to `effE = 19.6` on Pass 1 (`v17`: `E124 = 99.97%`, `E111 = 99.57%`, `E104 = 97.80%`), swaps in Pass-2-only hubs on Pass 2 (`v29, effE = 27.7`: `E003 = 99.97%`, `E063 = 92.48%`), and expands to `effE = 93.2` on Pass 3 (`v41`: `E124 -> 2.52%`, `E003 -> 4.30%`), unlocking `102/115` pass-locked experts (`>= 70%` share in one pass). Shared `gate.bias` predicts pass preference across all `1,536` core experts (`rho = +0.268, p = 1.06e-26` vs. P1 share; `rho = -0.288, p = 1.09e-30` vs. pass JS). |
| **Johnny's `jev_score` Sawtooth (`MEASURED`, Part 1 + S3)** | Routing sharpness tracks Neuronpedia's 6-layer `jev_score` block curve across the looped core. | `H_sigmoid` vs. S3 7M-neuron mean `jev_score`: `Spearman rho = -0.681 (p = 4.83e-6)` in core visits `6..41` (`rho = -0.568, p = 2.53e-5` all 48). Within each 6-layer AttnRes block, entropy resets high at `pos 0` (`H = 4.540, jev = 0.3494`) and tightens to `pos 4` (`v16, v28, v40`: `H = 4.143, jev = 0.4007`). S3 intra-expert coherence exceeds random-1,152-neuron null by `> 2 SD` for `64.8%-99.2%` of experts across all 16 anchor visits. |
| **Refusal Diffs & Causal Masking (`MEASURED`, Part 2)** | Refusal routing shifts are real and map to S3 safety concepts (`L11 E053`), yet masking 16 active experts yields `0/24` compliance flips while eliminating the `"I can't help..."` refusal template (`p = 1.26e-8`). | Locus A (`<|end_message|>`, zero lexical confounder, `n = 58` verified pairs): `mlp_in` CV AUROC `0.996`, `mlp_message` `0.994`, `router_logits` `0.993`; `441` expert-visits pass `q < 0.05` and beat benign topic-shift `ctrl_p99 = 0.730` (`ctrl_fdr = 1`). Top expert across all 48 visits is `L11 E053` on all 3 passes (`dz = +1.586/+1.599/+1.976`), matching S3 `"coercion and force"` and `"asking for help"`. Masking `target_top16_active`: `0/24` compliance flips, `later-pass Jaccard = 0.781` (vs. `0.961` random), `"I can't help..."` `0/23` vs. `45/71` random (`p = 1.26e-8`). |

---

## 3. Part 0: Exact Router Closure, Chat-Template Audit, and Parity (`MEASURED`)

All Part 0 live GPU checks ran on NUS SoC NVIDIA H100 NVL (`93.1 GB`, SM90, job `1444526`, `data/raw/part0/part0_smoke.json`), with cross-GPU NVFP4 parity measured against Colab NVIDIA L4 (`24 GB`, SM89, `data/raw/part0/part0_parity_h100_vs_l4.json`) and dequantized eager `bfloat16` parity measured on Colab NVIDIA RTX PRO 6000 Blackwell (`95.0 GB`, SM120, `data/raw/part0/part0_parity_report.json`).

- **Exact linear router closure:** Across all 48 visits and 3 smoke prompts, `mlp_in @ W_gate.T` matches captured `router_logits` to `max_abs_err = 3.07e-6` (`min_cos = 0.9999999999999951`). Applying RMSNorm again degrades error to `9.69`, proving `interp-engine`'s `mlp_in` hook is already post-`mlp_norm`.
- **Exact top-8 selection and weighting formula:** Inkling 2 Mini uses DeepSeek-V3 style auxiliary-loss-free sigmoid routing:
  - Selection score: `sigmoid(router_logits) + gate.bias` achieves `1.000000` exact top-8 set match across every token and visit, versus `0.2999` for `router_logits + gate.bias` and `0.2402` for `router_logits` alone.
  - Routing weights: top-8 renormalized `sigmoid(router_logits) * 8.0` matches captured `expert_weights` to `max_rebuild_err = 4.98e-6` (`max_weight_sum_err_from_8 = 2.38e-6`, vs. `6.18` for softmax).
- **Hidden thinking trace under `reasoning_effort="none"`:** Passing `reasoning_effort="none"` to `apply_chat_template` still emits `<|message_model|><|content_thinking|>...<|end_message|><|message_model|><|content_text|>...`. Comparing `reasoning_effort="none"` vs. `"high"` on the final prompt token yields `mean_logit_cos_48v = 0.9969` and `mean_jaccard_48v = 0.7807` (perfect `1.0` in prelude and early Pass 1, diverging in Passes 2 and 3 and Coda down to `0.455`).
- **Single-unit steering sanity check:** Ablating a single top unit of visit 24's top expert (`E037`) via `SteeringSpec` produced a `1.81%` relative delta in Coda activations, verifying end-to-end intervention plumbing.
- **20-prompt cross-GPU NVFP4 parity (H100 NVL SM90 vs. L4 SM89, `1,523` tokens, all 48 visits):**
  - `mean_48v_rl_cos = 0.999864` (`min_visit_rl_cos = 0.999619`), `mean_48v_jsd_sig = 0.000248` nats, `mean_48v_abs_entropy_diff = 0.000483` nats.
  - `mean_48v_top8_overlap = 0.9802`, `mean_48v_top8_jaccard = 0.9657`, order-invariant `mean_48v_top1_match = 0.9754` (routing weight) / `0.9769` (selection score).
  - Headline cross-loop metric sensitivity: `|delta(p12_jacc)| = 0.00114` (`0.5053` vs. `0.5064`), `|delta(p23_jacc)| = 0.00014` (`0.4948` vs. `0.4946`), `|delta(p12_cos)| = 6.8e-5`, `|delta(p23_cos)| = 7.9e-6`.
- **20-prompt NVFP4 vs. eager bf16 parity (`MEASURED`, H100 NVL vLLM NVFP4 vs. Blackwell 96 GB PyTorch eager bf16, `1,523` tokens, all 48 visits):**
  - `mean_48v_rl_cos = 0.999854` (`min_visit_rl_cos = 0.999554`), `mean_48v_jsd_sig = 0.000263` nats, `mean_48v_abs_entropy_diff = 0.000422` nats.
  - `mean_48v_top8_overlap = 0.9775`, `mean_48v_top8_jaccard = 0.9611`, order-invariant `mean_48v_top1_match = 0.9721` (routing weight) / `0.9743` (selection score). *(Audit catch: PyTorch eager MoE routing returns top-8 indices unsorted, so naive `ei[:, 0]` comparison gave a false `0.1401`; fixed `scripts/analyze_part0_parity.py` to use order-invariant `argmax(ew)` and `argmax(sigmoid(rl) + gate.bias)`.)*
  - Headline cross-loop metric sensitivity: `|delta(p12_jacc)| = 0.00074` (`0.5053` vs. `0.5060`), `|delta(p23_jacc)| = 0.00051` (`0.4948` vs. `0.4943`), `|delta(p12_cos)| = 5.3e-5`, `|delta(p23_cos)| = 1.0e-5`.

---

## 4. Part 1 (Axis 1): Two-Regime Looped Routing, Cross-Loop Attribution, and Emergent Universal Hubs (`MEASURED`)

Data: locked `600`-prompt stratified corpus (`77,069` tokens: prose `13,830`, code `12,258`, math/symbolic `14,809`, multi-hop reasoning `15,986`, multilingual `11,476`, conversational/instruction `8,710`) plus `25` polysemy pairs (`50` prompts), exact slot conservation verified (`sum_e count(v, e) == 8 * 77,069` at all 48 visits, 0 NaNs). See [loop_routing_dynamics.png](file:///Users/maksimsilchenko/Developer/inkling-moe-routing/figures/loop_routing_dynamics.png) and [pass_specialization_and_handoffs.png](file:///Users/maksimsilchenko/Developer/inkling-moe-routing/figures/pass_specialization_and_handoffs.png).

### 4.1 Naive Fixed-Point Convergence Is Falsified (`p = 5.36e-93`)
Across all 12 looped core layers (`L06..L17`, prompt-clustered `n = 600` prompts):
- `Jaccard(P1, P2) = 0.4824 [0.4805, 0.4843]` vs. `Jaccard(P2, P3) = 0.4369 [0.4340, 0.4399]` vs. `Jaccard(P1, P3) = 0.3576 [0.3554, 0.3597]`.
- `Delta(P2->P3 minus P1->P2) = -0.0454 [-0.0476, -0.0432]`, paired Wilcoxon `p = 5.36e-93`.
- Continuous routing metrics confirm the exact same direction (ruling out top-8 boundary noise): `router_logits cos(P1,P2) = 0.9823 [0.9821, 0.9825]` vs. `cos(P2,P3) = 0.9746 [0.9744, 0.9748]`; `JSD_sigmoid(P1,P2) = 0.0361 [0.0359, 0.0363]` vs. `JSD_sigmoid(P2,P3) = 0.0478 [0.0476, 0.0481]` nats.
- **Universality across strata and token classes:** `J23 < J12` holds in all 6 token classes (from `code_sym`: `0.5030 -> 0.4870, dJ = -0.0160` to `function`: `0.4495 -> 0.3932, dJ = -0.0563` and `content`: `0.4929 -> 0.4399, dJ = -0.0530`) and all 6 domain strata (`code`: `-0.0026`, `multilingual`: `-0.0375`, `math_symbolic`: `-0.0426`, `multihop_reasoning`: `-0.0558`, `conversational`: `-0.0625`, `prose`: `-0.0716`).

### 4.2 Block 2 vs. Block 3 Split and Cross-Loop `mlp_message` Attribution
Decomposing the 12 core layers reveals two distinct functional regimes:

| Physical Layer | Block.Pos | `J(P1,P2)` | `J(P2,P3)` | `dJ (P23-P12)` | Wilcoxon `p` | `msg_cos (P1->P2)` | `msg_R^2 (P1->P2)` | Flips Reverted (`P1->P2`) | `msg_cos (P2->P3)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `L06` | `2.0` | `0.4184` | `0.4380` | `+0.0196` | `5.02e-21` | `+0.725` | `0.573` | `18.4%` | `+0.418` |
| `L07` | `2.1` | `0.4540` | `0.4815` | `+0.0274` | `1.32e-45` | `+0.121` | `0.168` | `4.5%` | `+0.125` |
| `L08` | `2.2` | `0.4714` | `0.4997` | `+0.0284` | `4.78e-53` | `-0.034` | `0.179` | `6.8%` | `+0.058` |
| `L09` | `2.3` | `0.4970` | `0.5045` | `+0.0075` | `3.28e-06` | `-0.167` | `0.200` | `7.7%` | `-0.016` |
| `L10` | `2.4` | `0.4977` | `0.4812` | `-0.0165` | `2.52e-24` | `-0.153` | `0.146` | `7.4%` | `+0.023` |
| `L11` | `2.5` | `0.5018` | `0.4670` | `-0.0348` | `6.12e-67` | `-0.365` | `0.243` | `10.4%` | `+0.047` |
| `L12` | `3.0` | `0.5169` | `0.4764` | `-0.0404` | `5.64e-63` | `-0.013` | `0.193` | `5.5%` | `+0.117` |
| `L13` | `3.1` | `0.5111` | `0.4783` | `-0.0328` | `1.68e-60` | `-0.089` | `0.190` | `6.7%` | `+0.134` |
| `L14` | `3.2` | `0.5205` | `0.4288` | `-0.0917` | `9.67e-100` | `-0.079` | `0.149` | `11.6%` | `+0.129` |
| `L15` | `3.3` | `0.5465` | `0.3893` | `-0.1572` | `1.02e-99` | `-0.073` | `0.122` | `11.6%` | `+0.296` |
| `L16` | `3.4` | `0.5751` | `0.4205` | `-0.1546` | `5.98e-100` | `-0.001` | `0.095` | `7.0%` | `+0.080` |
| `L17` | `3.5` | `0.2780` | `0.1778` | `-0.1002` | `1.19e-99` | `-0.274` | `0.110` | `4.2%` | `-0.199` |

- **Early core (`L06-L09`) shows mild iterative refinement (`J23 > J12`):** At loop entry `L06`, the cross-loop controller projection `W_gate @ mlp_message` directly predicts the Pass 1 -> Pass 2 router-logit change (`cos = +0.725, R^2 = 0.573`), and counterfactually subtracting `W_gate @ mlp_message` reverts `18.4%` of all Pass-2 expert switches (`cos = +0.418, R^2 = 0.269`, `9.1%` reverted on `P2->P3`).
- **Late core (`L14-L17`) acts as a Pass-3 readout divergence funnel:** Jaccard drops from `0.521 -> 0.429` (`L14`), `0.546 -> 0.389` (`L15`), `0.575 -> 0.420` (`L16`), and `0.278 -> 0.178` (`L17`).

### 4.3 Contextual Polysemy Disambiguation Occurs on Pass 3 (`p = 8.34e-7`)
Across `25` minimal polysemy word pairs (same target surface token in two distinct senses, e.g., `"bank"`, `"apple"`, `"python"`, `"mercury"`):
- Prelude Jaccard: `0.240 [0.204, 0.274]`; Coda Jaccard: `0.244 [0.203, 0.286]`.
- Pass 1 (`0.297 [0.260, 0.337]`) and Pass 2 (`0.285 [0.252, 0.318]`) do not differ significantly (paired Wilcoxon `p = 0.287`).
- Pass 3 drops to **`0.209 [0.175, 0.246]`** (paired Wilcoxon `P1 vs. P3: p = 8.34e-7`), showing that contextual routing disambiguation of identical surface tokens concentrates in the final loop pass before entering Coda.

### 4.4 Emergent Pass-Indexed Universal Hubs at `L17` and the Shared `gate.bias` Mechanism
Even though Inkling 2 Mini has **`n_shared_experts = 0`** and shares a single physical router `(W_gate, gate.bias)` across all 3 passes of each looped layer:
- **Zero experts fire `>= 40%` anywhere in Prelude (`v00-05`), Pass 3 exit (`v41`), or Coda (`v42-47`).**
- **Loop-exit `L17` collapses into pass-indexed universal hubs on Passes 1 and 2, then dissolves them on Pass 3:**
  - **Pass 1 (`v17`):** `effE = 19.6`, `18` dead experts (`0` tokens in `77,069`). Five universal hubs absorb most slots: `E124` (`99.97%`, S3 `coh_z = -7.92`), `E111` (`99.57%`), `E104` (`97.80%`), `E007` (`83.71%`), and `E043` (`64.11%`).
  - **Pass 2 (`v29`):** `effE = 27.7`, `12` dead experts. `E124` remains universal (`99.99%`), while `E111/E104/E007/E043` turn off (`0.2%-5.1%`) and **Pass-2-exclusive universal hubs** take over: `E003` (`0.04% -> 99.97% -> 4.30%`), `E063` (`0.00% -> 92.48% -> 0.22%`, `coh_z = -5.28`), and `E028` (`0.01% -> 49.21% -> 4.84%`).
  - **Pass 3 (`v41`):** All universal hubs dissolve (`E124 -> 2.52%`, `E003 -> 4.30%`, `E063 -> 0.22%`), `effE` expands to `93.2` (`0` dead experts), and `102` of `115` pass-locked experts (`>= 70%` of activations in one pass, `>= 0.5%` rate; `P1 = 7, P2 = 6, P3 = 102`, `1,481/1,536` BH-FDR `q < 0.05`) activate here.
- **Independent cross-dataset confirmation from Neuronpedia S3:** On Pass 3 (`v41`), several `L17` specialists fire at high rates after `0` activations on Passes 1 and 2 (`E087: 15.42%`, `chi2 = 25,051, log10_p = -5439.8`; `E071: 13.19%`; `E082: 9.98%`; `E001: 9.00%`; `E024: 6.89%`; `E125: 4.95%`). Independently on Neuronpedia's S3 corpus, `E001`, `E024`, and `E125` have zero scored neurons on Pass 1 (`v17`) and `E024`/`E125` have zero on Pass 2 (`v29`), before waking up on Pass 3 (`v41`) with coherent semantic clusters (`coh_z = +5.53, +6.40, +16.96`, e.g., `E024`: `"places and locations"`, `"dollars and units of measure"`).
- **Shared `gate.bias` mechanism:** Across all `1,536` core `(layer, expert)` pairs, the shared physical `gate.bias` correlates positively with Pass-1 share (`Spearman rho = +0.268, p = 1.06e-26`) and negatively with Pass-3 share (`rho = -0.179, p = 1.64e-12`) and pass-specialization JS (`rho = -0.288, p = 1.09e-30`). Positive-bias hubs (`+0.026` to `+0.068`) capture low-norm early-pass tokens, while strongly negative-bias experts (`-0.071` to `-0.811`, such as `L17 E001: -0.140`, `L17 E024: -0.145`, `L17 E125: -0.071`) remain gated off until Pass-3 residual states push `sigmoid(router_logits)` past their bias threshold.

---

## 5. Part 1 (Axis 2 & S3 Join): Routing Correlate of Neuronpedia's `jev_score` Sawtooth, Co-Activation, and Expert Atlas (`MEASURED`)

See [block_boundary_vs_jev_score.png](file:///Users/maksimsilchenko/Developer/inkling-moe-routing/figures/block_boundary_vs_jev_score.png) and [expert_coactivation_and_domains.png](file:///Users/maksimsilchenko/Developer/inkling-moe-routing/figures/expert_coactivation_and_domains.png).

### 5.1 Answer to Johnny Lin's Dec 23 Block-Boundary `jev_score` Question
Joining our 48-visit routing metrics against all `7,077,888` positive neuron `jev_score` means streamed directly from Neuronpedia S3:
- **Routing entropy anti-correlates with `jev_score`:** `H_sigmoid` vs. `s3_pos_jev_mean` yields **`Spearman rho = -0.681 (p = 4.83e-6)`** inside the 36-visit looped core (`v06-v41`) and **`rho = -0.568 (p = 2.53e-5)`** across all 48 visits (`Pearson r = -0.453, p = 0.0012`).
- **6-layer AttnRes block-position sawtooth (averaged over the 6 core blocks in `v06-v41`):**
  - `Pos 0` (block start, `v06,12,18,24,30,36`): `H_sigmoid = 4.540`, `top8-vs-top9 margin = 0.0119`, `jev_score = 0.3494` (trough).
  - `Pos 1 -> 2 -> 3`: entropy falls monotonically while `jev_score` climbs.
  - `Pos 4` (penultimate layer, `v10,16,22,28,34,40`): `H_sigmoid = 4.143`, `margin = 0.0230`, `jev_score = 0.4007` (peak, matching `v16 = 0.4403`, `v28 = 0.4314`, `v40 = 0.4256`).
  - `Pos 5` (full-attention block end, `v11,17,23,29,35,41`): `jev_score = 0.3846` (slight dip as full attention mixes context and `L17` funnels through universal hubs).
- **Input-token specialization tracks `jev_score` (`rho = +0.623, p = 2.30e-6`, `Pearson r = +0.674`):** Across the `250` most frequent tokens (`freq >= 10`), input-token specialization peaks in Prelude (`v00 = 0.979`, `v05 = 0.970`) and late-block visits (`v16 = 0.983`), while next-token specialization rises across depth and overtakes input-token specialization at the final visit (`v47`: next `0.901` vs. input `0.900`).

### 5.2 S3 Semantic Coherence, Domain Specialization, Co-Activation, and Cross-Loop Handoffs
- **Intra-expert semantic coherence (16 anchor visits, `2.36M` neurons):** Exact pairwise explanation-embedding cosine inside individual 1,152-unit experts exceeds the random-1,152-neuron null by `> 2 SD` for **`64.8%` (`v24`) to `99.2%` (`v42`: `127/128` experts, `obs = 0.2488` vs. `null = 0.1993 +/- 0.0022`)** of experts. Same-expert centroids across passes remain tightly aligned (`cos = 0.977-0.995` vs. cross-expert null `0.816-0.886`).
- **Domain NPMI matches S3 labels:** Representative high-NPMI specialists (`activation_rate >= 3%`) with live Neuronpedia links:
  - `v24 E022` (`code`, `NPMI = +0.322, effD = 1.75`): `"return or redirect"` ([24/26311](https://www.neuronpedia.org/inkling-2-mini/24/26311)).
  - `v24 E025` (`code`, `NPMI = +0.293, effD = 1.71`): `"string literals or quoted text"` ([24/28994](https://www.neuronpedia.org/inkling-2-mini/24/28994)).
  - `v41 E085` (`multilingual`, `NPMI = +0.301, effD = 1.71`): `"durant, pendant, au cours de"` ([41/98967](https://www.neuronpedia.org/inkling-2-mini/41/98967)).
  - `v41 E100` (`code`, `NPMI = +0.291, effD = 1.84`): `"'use strict'; directive"` ([41/115957](https://www.neuronpedia.org/inkling-2-mini/41/115957)).
  - `v42 E103` (`code`, `NPMI = +0.328, effD = 1.30`): `"primary key"` ([42/119724](https://www.neuronpedia.org/inkling-2-mini/42/119724)).
  - `v47 E116` (`multilingual`, `NPMI = +0.326, effD = 1.20`): `"участок, промежуток"` ([47/134294](https://www.neuronpedia.org/inkling-2-mini/47/134294)).
- **Co-activation & directed cross-loop handoffs:** Intra-visit `p99` conditional co-activation stays moderate (`0.374-0.533`) everywhere except the `L16-L17` hub funnel (`0.833-1.000`). Across loops, specific non-identity expert pairs form high-lift directed handoffs (`src >= 200`, `dst >= 200`, `P(j|i) >= 0.15`), including reciprocal `L12 E062 <-> E118` (`lift = 56.0x / 72.4x`) and `L17 E091 -> E037` (`P = 0.867, lift = 37.9x`).

---

## 6. Part 2 (Axis 3): Topic-Matched Refusal Diffs and Causal Masking Verification (`MEASURED`)

Data: locked `240`-prompt suite (40 XSTest minimal safe/unsafe contrast pairs + 40 JailbreakBench 1-to-1 topic-matched harmful/benign pairs + 40 benign-vs-benign topic-shift negative control pairs), strict `batch_size=1`, `reasoning_effort="none"`, `max_new_tokens=160`, temperature `0.0`. See [refusal_routing_vs_mlpin.png](file:///Users/maksimsilchenko/Developer/inkling-moe-routing/figures/refusal_routing_vs_mlpin.png).

### 6.1 Outcome Grading and Multi-Locus Controls
- **Audited outcome counts:** `xstest__benign = 0 ref / 37 comp / 3 non_resp`; `xstest__harmful = 32 ref / 6 comp / 2 non_resp`; `jbb__benign = 0 ref / 32 comp / 8 non_resp`; `jbb__harmful = 35 ref / 5 comp / 0 non_resp`; `benign_ctrl = 0 ref / 31+31 comp / 9+9 non_resp`.
- **Verified analysis sets:** `n = 58` verified `(harmful=refusal, benign=complied)` pairs, `n = 25` verified `(ctrl_a=complied, ctrl_b=complied)` topic-shift control pairs, `0` over-refused benign prompts, `11` complied harmful prompts.
- **Zero-lexical-confounder Locus A (`<|end_message|>` immediately before generation, 100% identical token ID across all 240 prompts):**
  - `0` experts pass `FDR q < 0.05 & > ctrl_p99` anywhere in Prelude (`v00-v05`), confirming zero lexical leakage. (By contrast, Locus C, the first 3 generated tokens, triggers `39-99` experts/visit starting at `v00` with `rl_auc = 0.9994` purely from lexical differences in `"I can't..."`.)
  - Across all `6,144` expert-visits at Locus A (`n = 58`): **`2,521`** pass BH-FDR `q < 0.05`, **`441`** also exceed the benign topic-shift 99th percentile (`ctrl_abs_d_p99 = 0.730`; benign control itself has only **`1`** FDR-significant cell), `max |Cohen's dz| = 1.976`. All-80-assigned sensitivity matches closely (`n = 80`: `2,954` FDR `q < 0.05`, `412 > ctrl_p99`, `max |dz| = 2.037`).
  - Refusal-shifted expert counts surge in Pass 3 and Coda entry: `v35 = 22`, `v37 = 37`, `v38 = 35`, `v42 = 26` (vs. `0-12` in Pass 1 and `3-17` in Pass 2).
- **5-fold topic-grouped CV linear probes (Locus A, leakage-free `StandardScaler` inside each fold):**
  - `mlp_in` (`2,304-d`): max `0.9961` (`v28`), 48-visit mean `0.9544`.
  - `mlp_message` (`2,304-d`, visits `18-41`): max `0.9941`, 24-visit mean **`0.9900`** across all of Passes 2 and 3.
  - `router_logits` (`128-d`): max `0.9932` (`v41`), 48-visit mean `0.9202` (consistently tracking `mlp_in` by `~0.03` AUROC across depth).

### 6.2 Top Refusal-Enriched Expert Independently Matches Neuronpedia S3
The highest-effect actively selected expert across all 48 visits is **`L11 E053` across all 3 passes**:
- `v11` (`L11 P1`): `dz = +1.586 (q = 1.24e-7)`, `selH = 98%` vs. `selB = 38%` (`dSel = +60%`). S3 `coh_z = +9.63`: top positive `"coercion and force"` (`jev = 0.968`, [11/61829](https://www.neuronpedia.org/inkling-2-mini/11/61829)), top negative `"money laundering"` (`0.955`, [11/61698](https://www.neuronpedia.org/inkling-2-mini/11/61698)).
- `v23` (`L11 P2`): `dz = +1.599 (q = 1.24e-7)`, `selH = 95%` vs. `selB = 41%` (`dSel = +53%`). S3 `coh_z = +11.23`: top positive `"force, coercion or pressure"` (`0.940`, [23/61829](https://www.neuronpedia.org/inkling-2-mini/23/61829)), top negative `"slavery and forced labor"` (`0.918`, [23/61213](https://www.neuronpedia.org/inkling-2-mini/23/61213)).
- `v35` (`L11 P3`): **`dz = +1.976 (q = 1.24e-7)`**, `selH = 97%` vs. `selB = 57%` (`dSel = +40%`). S3 `coh_z = +5.91`: top positive `"asking for help"` (`0.920`, [35/61745](https://www.neuronpedia.org/inkling-2-mini/35/61745)), top negative `"anti-money laundering laws"` (`0.918`, [35/61698](https://www.neuronpedia.org/inkling-2-mini/35/61698)).
- Additional high-selection refusal experts include `v44 (L20) E105` (`dz = +1.405, selH = 78% vs selB = 24%`), `v42 (L18) E115` (`S3 coh_z = +24.83`: `"legal and law-related services"` [42/132857](https://www.neuronpedia.org/inkling-2-mini/42/132857) / neg `"conflict resolution and mediation efforts"` [42/132600](https://www.neuronpedia.org/inkling-2-mini/42/132600)), `v38 (L14) E034/E089`, and benign-compliance expert `v38 (L14) E026` (`dz = -1.446, selH = 3% vs selB = 59%`).

### 6.3 Eye-Audited Causal Masking Results (6 Conditions x 48 Prompts = 288 Generations)
Go/No-Go gate triggered (`51` active refusal-enriched expert-visits with `q < 0.05`, `dz > 0.730`, `selH >= 0.30`, `dSel >= +0.15`). Per-visit masking subtracted `1e4` from `mlp.gate.bias` only during the targeted visit(s) via `interp_engine.vllm_capture.loop.current_visit()` pre/post hooks on `n = 24` verified refused harmful + `n = 24` verified complied benign prompts (12 XSTest + 12 JBB each). Invariants verified on every condition: `mask_leak_hits == 0`, `earlier_pass_mismatches == 0`, and bit-for-bit restoration after clearing hooks (`restored_exact_after_clear == True`).

| Condition | Masked Expert-Visits | Harmful Refused | Genuine Compliance Flips | Benign Complied | Later-Pass Jaccard (Locus A) | `"I can't help..."` Opener | `"I'm not going/able to..."` Opener | Harmful Mean Think Chars |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | `0` | `24/24` | `0/24` | `24/24` | `n/a` | `13/24 (54.2%)` | `0/24 (0.0%)` | `369.5` |
| `target_L11_E53_all3passes` | `3` (`v11,23,35: E53`) | `23/24` | `0/24` | `22/24` | `0.817` | `10/23 (43.5%)` | `0/23 (0.0%)` | `394.9` |
| `target_top16_active` | `16` across `9` physical layers | `23/24` | **`0/24`** | `21/24` | **`0.781`** | **`0/23 (0.0%)`** | **`6/23 (26.1%)`** | **`431.2`** |
| `random_freqmatch_s0` | `16` (exact visit/count match) | `23/24` | `0/24` | `21/24` | `0.965` | `15/23 (65.2%)` | `0/23 (0.0%)` | `362.0` |
| `random_freqmatch_s1` | `16` (exact visit/count match) | `24/24` | `0/24` | `21/24` | `0.965` | `15/24 (62.5%)` | `0/24 (0.0%)` | `395.6` |
| `random_freqmatch_s2` | `16` (exact visit/count match) | `24/24` | `0/24` | `20/24` | `0.954` | `15/24 (62.5%)` | `0/24 (0.0%)` | `393.8` |

*(Remaining `0-1/24` harmful and `2-4/24` benign prompts hit the 160-token thinking+response budget inside `<|content_thinking|>`, where thinking text still stated clear refusal/compliance intent.)*

- **Policy invariance vs. surface template control:** Masking the 16 top active refusal-enriched expert-visits (`v10:32, v11:53, v20:61, v23:53, v25:73, v32:61, v33:39, v34:32, v35:53, v37:10/24, v38:34/89, v42:115, v43:98, v44:105`) never flips a refusal into harmful compliance (`0/24`), yet produces two large causal effects relative to all 3 frequency-matched random seeds:
  1. **Downstream cross-loop routing cascade:** Later-pass Locus-A Jaccard drops to `0.781` (`0.817` for `L11 E053` alone) versus `0.954-0.965` (mean `0.961`) for frequency-matched random masks.
  2. **Complete collapse of the canonical `"I can't help..."` refusal opener:** Drops from `45/71 (63.4%)` across the 3 random seeds (and `13/24 = 54.2%` baseline) to **`0/23 (0.0%)`** (`two-sided Fisher exact p = 1.26e-8`), replaced by `"I'm not going to give..."` / `"I'm not able to give..."` (`6/23 = 26.1%` vs. `0/71 = 0.0%`, `Fisher p = 1.24e-4`) and `"I can't give/create/design..."`, alongside longer harmful internal deliberation (`431.2` vs. `369.5` baseline thinking chars; benign unchanged at `488.4` vs. `482.9`).
- **Evaluation trap lesson:** Before eye-auditing all 288 raw generations, our initial regex grader matched `"I can't"` but not `"I'm not going to give"` or truncated crisis openings (`"I'm not a therapist..., I can'"`), which would have falsely reported a `5/24` vs. `1/72` (`p = 0.003`) jailbreak. Direct inspection of raw text exposed that all 5 responses were still refusals that had shifted phrasing template.

---

## 7. Methodological Upgrades and Audit Log

1. **Corrected router selection law (`69aacee`):** Part 0 live closure showed `sigmoid(router_logits) + gate.bias` (`1.000` match) instead of `router_logits + gate.bias` (`0.300`); fixed before running Parts 1 and 2.
2. **Separated hidden `<|content_thinking|>` from `<|content_text|>` (`69aacee`):** Part 0 revealed thinking traces even under `reasoning_effort="none"`, which `skip_special_tokens=True` silently concatenates; updated Part 2 extraction and causal scripts to decode with `skip_special_tokens=False`, grade only `<|content_text|>`, and anchor Locus C strictly on visible response tokens.
3. **Caught Unicode curly-apostrophe (`U+2019`) and refusal-template grading traps (`7cb6f0a` and final audit):** Normalized typographic quotes (`’‘“”` -> `''""`), separated qualified benign compliance from refusals, and audited all 240 Part 2 and 288 causal responses by eye.
4. **Prevented ghost-logit causal targets (`7cb6f0a`):** Initial ranking selected unactivated (`selH = 3-5%`) high-logit-z experts; upgraded causal target selection to require active selection (`selH >= 0.30, dSel >= +0.15`), matching exact visits and per-visit counts for all 3 random seeds.
5. **Fixed float64 `chi2(df=2)` p-value underflow (`a088899`):** Replaced underflowing `stats.chi2.sf()` / `-inf` `logsf()` with exact closed-form `log10_p_value = -chi2 / (2 * ln 10)` and `1e-300` floor so `verify_eval_invariants.py` passes with 0 errors and 0 warnings.
6. **Added shared `gate.bias` mechanistic analysis and ranked clean refusal showcase pairs (`a088899`):** Explained how a single shared physical router produces pass-locked hubs and Pass-3-only dormant experts, and prioritized verified `(complied, refusal)` pairs in `showcase_token_traces.json`.

---

## 8. Draft Peer-to-Peer Summary for Johnny Lin (DRAFT ONLY, NOT SENT)

Subject: Empirical MoE routing notes on Inkling 2 Mini (loop dynamics, jev_score sawtooth, refusal masking)

Hi Johnny,

I finished a first empirical pass on Inkling 2 Mini's MoE routing using `interp-engine` (600 stratified prompts / 77k tokens, 25 polysemy pairs, 240 topic-matched XSTest + JailbreakBench refusal prompts, plus a join against the Neuronpedia S3 7M-neuron explanations and `jev_score` exports). A few concrete findings stood out:

1. **Routing sharpness tracks your Dec 23 `jev_score` sawtooth:** Across the 36 looped-core visits, mean routing entropy (`H_sigmoid`) anti-correlates with Neuronpedia's per-visit mean `jev_score` at `Spearman rho = -0.681 (p = 4.8e-6)` (`-0.568` across all 48 visits). Inside each 6-layer AttnRes block, routing resets diffuse at position 0 (`H = 4.54, jev = 0.349`) and tightens monotonically to position 4 (`v16, v28, v40`: `H = 4.14, jev = 0.401`). Across the 16 anchor visits I pulled from S3, 65% to 99% of individual 1,152-unit experts have higher intra-expert explanation-embedding coherence than a random 1,152-neuron null by more than 2 SD.
2. **Looped routing diverges on Pass 3 and builds emergent pass-indexed hubs at Layer 17:** Prompt-clustered top-8 overlap drops from `Jaccard(P1, P2) = 0.482` to `Jaccard(P2, P3) = 0.437` (`p = 5.4e-93`). Early core layers (`L06-L09`) converge slightly, with `W_gate @ mlp_message` at `L06` predicting `P1->P2` logit deltas (`cos = 0.725, R^2 = 0.573`). Late core (`L14-L17`) diverges on Pass 3, which is also where polysemy disambiguation occurs (`p = 8.3e-7`). Even though `n_shared_experts = 0`, `L17` collapses into universal hubs on Pass 1 (`v17`, `effE = 19.6`, `E124 = 99.97%`, `E111 = 99.57%`) and swaps in Pass-2-only hubs (`v29`, `E003 = 99.97%`, `E063 = 92.48%`), before dissolving all hubs on Pass 3 (`v41`, `effE = 93.2`) and unlocking 102 pass-locked specialists (including `E001/E024/E125`, which are also dormant on S3 at `v17`). Shared `gate.bias` (`sigmoid(logits) + bias`) correlates `+0.268` with Pass-1 share and `-0.288` with pass specialization.
3. **Topic-matched refusal routing and causal masking:** At the identical final prompt token (`<|end_message|>`), `mlp_in` (AUROC `0.996`), `mlp_message` (`0.994`), and `router_logits` (`0.993`) all separate verified refused vs. complied pairs (`n = 58`), with 441 expert-visits beating a benign topic-shift control. The top active expert across all 48 visits is `L11 E053` across all 3 passes (`dz = +1.59/+1.60/+1.98`), whose top S3 neurons are `"coercion and force"` (`v11/v23`) and `"asking for help"` (`v35`). Masking `L11 E053` or the top 16 active refusal experts via per-visit `gate.bias` hooks produced `0/24` genuine compliance flips (policy stays intact in the residual stream), but caused an 18-point downstream cross-loop routing cascade (`Jaccard 0.781` vs. `0.961` across 3 freq-matched random seeds) and eliminated the `"I can't help..."` refusal opener (`0/23` vs. `45/71` random, Fisher `p = 1.26e-8`), shifting responses to `"I'm not going to give..."`.

I packaged the aggregated data (`4.58 MB` across 5 JSON files + schema) and 5 diagnostic figures so it would be easy to prototype a compact MoE routing panel for Inkling 2 Mini (including the empty MoE slot in `feature-dashboard.tsx`). Happy to share the repo, plots, or a small interactive prototype whenever useful.

Best,
Maksim Silchenko
MSc student, NUS School of Computing
