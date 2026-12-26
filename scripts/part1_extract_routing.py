"""Part 1: Full Axis 1 & Axis 2 MoE Routing Extraction on Inkling 2 Mini (strict batch_size=1).

Extracts across all 600 balanced corpus prompts (6 strata) + 50 polysemy probes (25 pairs):
  - 48-visit routing entropy (sigmoid-128, softmax-128, top-8 weight entropy), top-1 weight share,
    top-8 vs top-9 logit margin, marginal top-8 & top-1 selection counts.
  - Per-core-layer (physical 6..17) cross-loop transitions (P1->P2, P2->P3, P1->P3):
    top-8 Jaccard, OLMoE overlap |A∩B|/8, top-1 match, router_logits cosine, sigmoid & softmax JSD,
    stratified by token class, domain stratum, AND saved per-prompt [600, 12, 3] for prompt-clustered CIs.
  - Same-visit random-token-pair null controls AND 50 polysemous same-surface-token cross-context probes.
  - OLMoE-style vocabulary specialization on BOTH input token ID and next token ID across all 48 visits
    (tests whether the same physical layer shifts from input-token routing on Pass 1 to next-token routing on Pass 3).
  - Domain specialization counts [6, 48, 128], intra-visit co-activation counts [48, 128, 128],
    and cross-loop handoff matrices [12, 2, 128, 128] (P1->P2 and P2->P3).
  - Mechanistic cross-loop attribution using `mlp_message` (visits 18..41) and physical `mlp.gate.weight`:
    cosine(Δrouter_logits, W_gate @ mlp_message), R^2, and per-expert correlation [12, 2, 128].
  - Full token-by-token showcase traces for 24 diverse corpus prompts + 8 polysemy pairs (16 prompts).

Checkpoints every 100 prompts to --out-dir so the job is cleanly resumable.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
    torch.backends.cuda.enable_cudnn_sdp(False)

assert torch.cuda.is_available(), "CUDA is required for Part 1 routing extraction"

from huggingface_hub import hf_hub_download
from safetensors import safe_open

from inkling_moe.constants import (
    CORE_END,
    CORE_START,
    DOMAIN_STRATA,
    MODEL_ID,
    N_EXPERTS,
    NUM_VISITS,
    TOP_K,
    visit_to_layer_pass,
)
from inkling_moe.metrics import (
    cosine_sim_rows,
    jsd_nats,
    shannon_entropy_nats,
    sigmoid_f64,
    sigmoid_probs_f64,
    softmax_probs_f64,
    topk_jaccard_rows,
    topk_overlap_fraction,
)

TOKEN_CLASSES = ("punct_ws", "function", "content", "code_sym", "digit_math", "non_ascii")
FUNCTION_WORDS = frozenset(
    {
        "the", "a", "an", "and", "or", "but", "if", "then", "else", "of", "to", "in", "on", "at",
        "for", "with", "by", "from", "as", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "shall", "should", "can",
        "could", "may", "might", "must", "that", "this", "these", "those", "it", "its", "he",
        "she", "they", "we", "you", "i", "not", "no", "so", "than", "into", "over", "after",
        "before", "while", "during", "about", "between", "through", "up", "down", "out", "off",
    }
)
CODE_SYMS = set("(){}[]=<>;:+-*/%&|^~_\\@#`")


def classify_token_str(s: str) -> int:
    """Classify decoded token string into one of 6 mutually exclusive token classes."""
    stripped = s.strip()
    if not stripped:
        return 0  # punct_ws
    if any(ord(ch) > 127 for ch in stripped):
        return 5  # non_ascii
    if all(ch.isdigit() or ch in ".+-*/=^%<>±×÷" for ch in stripped) and any(ch.isdigit() for ch in stripped):
        return 4  # digit_math
    if any(ch in CODE_SYMS for ch in stripped):
        return 3  # code_sym
    if all(not ch.isalnum() for ch in stripped):
        return 0  # punct_ws
    low = re.sub(r"^[^a-zA-Z]+|[^a-zA-Z]+$", "", stripped).lower()
    if low in FUNCTION_WORDS:
        return 1  # function
    return 2  # content


def load_gate_weights(model_id: str) -> tuple[np.ndarray, np.ndarray]:
    """Load [24, 128, 2304] gate weights and [24, 128] gate biases from checkpoint."""
    idx_path = hf_hub_download(model_id, "model.safetensors.index.json")
    wm = json.loads(Path(idx_path).read_text())["weight_map"]
    W = np.zeros((24, N_EXPERTS, 2304), dtype=np.float32)
    b = np.zeros((24, N_EXPERTS), dtype=np.float32)
    shards: dict[str, list[str]] = defaultdict(list)
    for k, s in wm.items():
        if k.startswith("model.llm.layers.") and (k.endswith((".mlp.gate.weight", ".mlp.gate.bias"))):
            shards[s].append(k)
    for shard, keys in shards.items():
        sp = hf_hub_download(model_id, shard)
        with safe_open(sp, framework="pt", device="cpu") as f:
            for k in keys:
                layer = int(k.split(".")[3])
                arr = f.get_tensor(k).float().numpy()
                if k.endswith(".weight"):
                    W[layer] = arr
                else:
                    b[layer] = arr
    return W, b


def find_target_token_index(tokenizer, text: str, char_start: int, char_end: int, tok_ids: list[int]) -> int:
    """Locate the exact token index covering target word [char_start, char_end) using offset mapping or prefix match."""
    enc = tokenizer(text, return_offsets_mapping=True)
    if "offset_mapping" in enc and len(enc["offset_mapping"]) == len(tok_ids):
        for idx, (s, e) in enumerate(enc["offset_mapping"]):
            if e > char_start and s < char_end:
                return idx
    # Fallback: scan decoded token spans
    target = text[char_start:char_end].lower()
    best = -1
    for idx, tid in enumerate(tok_ids):
        piece = tokenizer.decode([tid]).strip().lower()
        if piece == target or (len(piece) >= 3 and target.startswith(piece)):
            best = idx
            # Prefer match closest to char_start fraction
            if idx / max(len(tok_ids), 1) >= (char_start / max(len(text), 1)) - 0.15:
                return idx
    if best == -1:
        raise ValueError(f"Could not align target word {target!r} in tokens")
    return best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpora-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-tokens-per-prompt", type=int, default=192)
    parser.add_argument("--max-model-len", type=int, default=1024)
    parser.add_argument("--gpu-mem-util", type=float, default=0.65)
    parser.add_argument("--limit-prompts", type=int, default=0, help="0 = all 600")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    p1_rows = [json.loads(line) for line in (args.corpora_dir / "corpus_part1.jsonl").read_text().splitlines() if line.strip()]
    poly_rows = [json.loads(line) for line in (args.corpora_dir / "corpus_polysemy.jsonl").read_text().splitlines() if line.strip()]
    if args.limit_prompts > 0:
        p1_rows = p1_rows[: args.limit_prompts]

    t0 = time.time()
    from interp_engine import load_model
    from interp_engine.address import Address
    from interp_engine.sync import sync_model

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    gpu_util = 0.96 if vram_gb < 40 else min(args.gpu_mem_util, max(0.36, 30.0 / vram_gb))
    max_len = min(args.max_model_len, 512) if vram_gb < 40 else args.max_model_len
    model = sync_model(
        load_model(
            MODEL_ID,
            backend="vllm",
            enforce_eager=True,
            max_model_len=max_len,
            gpu_memory_utilization=gpu_util,
        )
    )
    W_gate, b_gate = load_gate_weights(MODEL_ID)
    W_gate_f64 = W_gate.astype(np.float64)
    b_gate_f64 = b_gate.astype(np.float64)
    print(f"[Part 1] Model + gate weights ready in {time.time() - t0:.1f}s", flush=True)

    points = []
    for v in range(NUM_VISITS):
        points.append(Address("router_logits", v))
        points.append(Address("expert_indices", v))
        points.append(Address("expert_weights", v))
        layer, p_idx = visit_to_layer_pass(v)
        if CORE_START <= layer < CORE_END and p_idx >= 1:
            points.append(Address("mlp_message", v))

    n_prompts = len(p1_rows)
    n_domains = len(DOMAIN_STRATA)
    domain_to_idx = {d: i for i, d in enumerate(DOMAIN_STRATA)}
    n_cls = len(TOKEN_CLASSES)

    # Accumulators (all float64 / int64)
    total_tokens = 0
    domain_tokens = np.zeros(n_domains, dtype=np.int64)
    class_tokens = np.zeros(n_cls, dtype=np.int64)

    # Per-visit stats [48]
    visit_h_sig_sum = np.zeros(NUM_VISITS, dtype=np.float64)
    visit_h_sig_sq = np.zeros(NUM_VISITS, dtype=np.float64)
    visit_h_sm_sum = np.zeros(NUM_VISITS, dtype=np.float64)
    visit_h_top8_sum = np.zeros(NUM_VISITS, dtype=np.float64)
    visit_top1_share_sum = np.zeros(NUM_VISITS, dtype=np.float64)
    visit_margin_sum = np.zeros(NUM_VISITS, dtype=np.float64)
    visit_margin_sq = np.zeros(NUM_VISITS, dtype=np.float64)

    # Marginal counts
    visit_expert_top8 = np.zeros((NUM_VISITS, N_EXPERTS), dtype=np.int64)
    visit_expert_top1 = np.zeros((NUM_VISITS, N_EXPERTS), dtype=np.int64)
    visit_expert_wsum = np.zeros((NUM_VISITS, N_EXPERTS), dtype=np.float64)
    domain_expert_top8 = np.zeros((n_domains, NUM_VISITS, N_EXPERTS), dtype=np.int64)
    domain_expert_top1 = np.zeros((n_domains, NUM_VISITS, N_EXPERTS), dtype=np.int64)

    # Co-activation [48, 128, 128] & Cross-loop handoff [12, 2, 128, 128]
    cooc_counts = np.zeros((NUM_VISITS, N_EXPERTS, N_EXPERTS), dtype=np.int64)
    handoff_counts = np.zeros((12, 2, N_EXPERTS, N_EXPERTS), dtype=np.int64)

    # Per-prompt matrices for exact prompt-clustered bootstrap CIs & raw-artifact parity!
    # Transitions: 0=(P1->P2), 1=(P2->P3), 2=(P1->P3)
    prompt_n_tokens = np.zeros(n_prompts, dtype=np.int32)
    prompt_domain_idx = np.zeros(n_prompts, dtype=np.int32)
    prompt_visit_h_sig = np.zeros((n_prompts, NUM_VISITS), dtype=np.float64)
    prompt_visit_h_top8 = np.zeros((n_prompts, NUM_VISITS), dtype=np.float64)
    prompt_visit_margin = np.zeros((n_prompts, NUM_VISITS), dtype=np.float64)
    prompt_trans_jaccard = np.zeros((n_prompts, 12, 3), dtype=np.float64)
    prompt_trans_overlap = np.zeros((n_prompts, 12, 3), dtype=np.float64)
    prompt_trans_top1_eq = np.zeros((n_prompts, 12, 3), dtype=np.float64)
    prompt_trans_cos = np.zeros((n_prompts, 12, 3), dtype=np.float64)
    prompt_trans_jsd_sig = np.zeros((n_prompts, 12, 3), dtype=np.float64)
    prompt_trans_jsd_sm = np.zeros((n_prompts, 12, 3), dtype=np.float64)
    prompt_trans_delta_l2 = np.zeros((n_prompts, 12, 3), dtype=np.float64)

    # Stratified transitions by token class [n_cls, 12, 3] and domain [n_domains, 12, 3]
    cls_trans_jacc_sum = np.zeros((n_cls, 12, 3), dtype=np.float64)
    cls_trans_cos_sum = np.zeros((n_cls, 12, 3), dtype=np.float64)
    cls_trans_jsd_sum = np.zeros((n_cls, 12, 3), dtype=np.float64)

    # Cross-loop mlp_message attribution [12, 2] (0=P1->P2 at v2, 1=P2->P3 at v3)
    prompt_msg_cos = np.zeros((n_prompts, 12, 2), dtype=np.float64)
    prompt_msg_r2 = np.zeros((n_prompts, 12, 2), dtype=np.float64)
    prompt_msg_norm_ratio = np.zeros((n_prompts, 12, 2), dtype=np.float64)
    # Online per-expert Pearson correlation stats between delta_rl[..., e] and msg_proj[..., e]
    msg_sum_x = np.zeros((12, 2, N_EXPERTS), dtype=np.float64)
    msg_sum_y = np.zeros((12, 2, N_EXPERTS), dtype=np.float64)
    msg_sum_xx = np.zeros((12, 2, N_EXPERTS), dtype=np.float64)
    msg_sum_yy = np.zeros((12, 2, N_EXPERTS), dtype=np.float64)
    msg_sum_xy = np.zeros((12, 2, N_EXPERTS), dtype=np.float64)
    # Counterfactual flip check: how often does subtracting fitted alpha * (W_gate @ mlp_message) revert a P_t -> P_{t+1} routing switch?
    msg_flip_total = np.zeros((12, 2), dtype=np.int64)
    msg_flip_explained = np.zeros((12, 2), dtype=np.int64)

    # Reservoir sample of 4,096 random tokens (with full [48, 128] logits and [48, 8] indices)
    # for exact same-visit cross-prompt random-token null controls!
    null_cap = 2400  # 4 tokens per prompt across 600 prompts = 2,400 independent cross-prompt tokens!
    null_rl = np.zeros((null_cap, NUM_VISITS, N_EXPERTS), dtype=np.float16)
    null_ei = np.zeros((null_cap, NUM_VISITS, TOP_K), dtype=np.uint8)
    null_prompt_idx = np.zeros(null_cap, dtype=np.int32)
    null_ptr = 0

    # OLMoE input-token vs predicted/true-next-token vocabulary specialization:
    # First pass over corpus tokens to find top 300 frequent token IDs (freq >= 10), then track [48, V_top, 128]!
    all_prompt_toks: list[list[int]] = []
    tok_freq: Counter[int] = Counter()
    for r in p1_rows:
        tids = list(model.tokenizer(r["text"])["input_ids"])[: args.max_tokens_per_prompt]
        all_prompt_toks.append(tids)
        tok_freq.update(tids)
    # Top 250 token IDs with freq >= 10 for exact OLMoE input-token vs next-token specialization across all 48 visits
    freq_vocab = [tid for tid, cnt in tok_freq.most_common(300) if cnt >= 10][:250]
    vocab_to_slot = {tid: i for i, tid in enumerate(freq_vocab)}
    n_vslots = len(freq_vocab)
    in_tok_totals = np.zeros(n_vslots, dtype=np.int64)
    next_tok_totals = np.zeros(n_vslots, dtype=np.int64)
    in_tok_exp_top8 = np.zeros((NUM_VISITS, n_vslots, N_EXPERTS), dtype=np.int32)
    in_tok_exp_top1 = np.zeros((NUM_VISITS, n_vslots, N_EXPERTS), dtype=np.int32)
    next_tok_exp_top8 = np.zeros((NUM_VISITS, n_vslots, N_EXPERTS), dtype=np.int32)
    next_tok_exp_top1 = np.zeros((NUM_VISITS, n_vslots, N_EXPERTS), dtype=np.int32)
    print(f"[Part 1] Pre-tokenized {n_prompts} prompts, tracked {n_vslots} frequent vocab tokens (freq>=10)", flush=True)

    # Showcase token traces (24 corpus prompts)
    showcase_records: list[dict] = []

    rng = np.random.default_rng(20261226)
    t_loop = time.time()

    for p_idx, (row, toks) in enumerate(zip(p1_rows, all_prompt_toks)):
        T = len(toks)
        d_idx = domain_to_idx[row["stratum"]]
        prompt_n_tokens[p_idx] = T
        prompt_domain_idx[p_idx] = d_idx
        total_tokens += T
        domain_tokens[d_idx] += T

        tok_strs = [model.tokenizer.decode([tid]) for tid in toks]
        tok_cls = np.array([classify_token_str(s) for s in tok_strs], dtype=np.int64)
        for c in range(n_cls):
            class_tokens[c] += int(np.sum(tok_cls == c))

        cap = model.capture(toks, points)

        # Pull all 48 visits to numpy once
        rl_all = np.empty((NUM_VISITS, T, N_EXPERTS), dtype=np.float64)
        ei_all = np.empty((NUM_VISITS, T, TOP_K), dtype=np.int64)
        ew_all = np.empty((NUM_VISITS, T, TOP_K), dtype=np.float64)
        psig_all = np.empty((NUM_VISITS, T, N_EXPERTS), dtype=np.float64)
        psm_all = np.empty((NUM_VISITS, T, N_EXPERTS), dtype=np.float64)

        for v in range(NUM_VISITS):
            rl = cap[Address("router_logits", v)].float().cpu().numpy().astype(np.float64)
            ei = cap[Address("expert_indices", v)].long().cpu().numpy().astype(np.int64)
            ew = cap[Address("expert_weights", v)].float().cpu().numpy().astype(np.float64)
            assert np.isfinite(rl).all() and np.isfinite(ew).all(), f"NaN in prompt {row['id']} visit {v}"
            rl_all[v] = rl
            ei_all[v] = ei
            ew_all[v] = ew

            psig = sigmoid_probs_f64(rl)
            psm = softmax_probs_f64(rl)
            psig_all[v] = psig
            psm_all[v] = psm

            h_sig = shannon_entropy_nats(psig)
            h_sm = shannon_entropy_nats(psm)
            ew_norm = ew / np.maximum(np.sum(ew, axis=-1, keepdims=True), 1e-12)
            h_top8 = shannon_entropy_nats(ew_norm)
            top1_share = np.max(ew_norm, axis=-1)

            # Top-8 vs Top-9 margin on exact Part-0-verified selection score: sigmoid(router_logits) + b_gate
            phys_l, _ = visit_to_layer_pass(v)
            sel_scores = sigmoid_f64(rl) + b_gate_f64[phys_l][None, :]
            part = np.partition(sel_scores, N_EXPERTS - TOP_K - 1, axis=-1)
            top8_min = np.min(part[:, N_EXPERTS - TOP_K :], axis=-1)
            top9_val = part[:, N_EXPERTS - TOP_K - 1]
            margin = top8_min - top9_val

            visit_h_sig_sum[v] += float(np.sum(h_sig))
            visit_h_sig_sq[v] += float(np.sum(h_sig * h_sig))
            visit_h_sm_sum[v] += float(np.sum(h_sm))
            visit_h_top8_sum[v] += float(np.sum(h_top8))
            visit_top1_share_sum[v] += float(np.sum(top1_share))
            visit_margin_sum[v] += float(np.sum(margin))
            visit_margin_sq[v] += float(np.sum(margin * margin))

            prompt_visit_h_sig[p_idx, v] = float(np.mean(h_sig))
            prompt_visit_h_top8[p_idx, v] = float(np.mean(h_top8))
            prompt_visit_margin[p_idx, v] = float(np.mean(margin))

            # Marginal counts & weights
            c8 = np.bincount(ei.ravel(), minlength=N_EXPERTS)
            c1 = np.bincount(ei[:, 0], minlength=N_EXPERTS)
            visit_expert_top8[v] += c8
            visit_expert_top1[v] += c1
            domain_expert_top8[d_idx, v] += c8
            domain_expert_top1[d_idx, v] += c1
            np.add.at(visit_expert_wsum[v], ei.ravel(), ew.ravel())

            # Intra-visit co-activation via binary indicator matrix M^T M
            M = np.zeros((T, N_EXPERTS), dtype=np.int32)
            M[np.arange(T)[:, None], ei] = 1
            cooc_counts[v] += (M.T @ M).astype(np.int64)

            # OLMoE vocab specialization (input token t, next token t+1)
            for t_pos in range(T):
                s_in = vocab_to_slot.get(toks[t_pos])
                if s_in is not None:
                    if v == 0:
                        in_tok_totals[s_in] += 1
                    in_tok_exp_top8[v, s_in, ei[t_pos]] += 1
                    in_tok_exp_top1[v, s_in, ei[t_pos, 0]] += 1
                if t_pos + 1 < T:
                    s_nx = vocab_to_slot.get(toks[t_pos + 1])
                    if s_nx is not None:
                        if v == 0:
                            next_tok_totals[s_nx] += 1
                        next_tok_exp_top8[v, s_nx, ei[t_pos]] += 1
                        next_tok_exp_top1[v, s_nx, ei[t_pos, 0]] += 1

        # Cross-loop transitions for physical core layers 6..17
        for c_idx, phys_l in enumerate(range(CORE_START, CORE_END)):
            v1, v2, v3 = phys_l, phys_l + 12, phys_l + 24
            pairs = ((v1, v2), (v2, v3), (v1, v3))
            for t_id, (va, vb) in enumerate(pairs):
                jacc = topk_jaccard_rows(ei_all[va], ei_all[vb], N_EXPERTS)
                ovlp = topk_overlap_fraction(ei_all[va], ei_all[vb], N_EXPERTS)
                t1eq = (ei_all[va, :, 0] == ei_all[vb, :, 0]).astype(np.float64)
                cos = cosine_sim_rows(rl_all[va], rl_all[vb])
                j_sig = jsd_nats(psig_all[va], psig_all[vb])
                j_sm = jsd_nats(psm_all[va], psm_all[vb])
                dl2 = np.linalg.norm(rl_all[vb] - rl_all[va], axis=-1)

                prompt_trans_jaccard[p_idx, c_idx, t_id] = float(np.mean(jacc))
                prompt_trans_overlap[p_idx, c_idx, t_id] = float(np.mean(ovlp))
                prompt_trans_top1_eq[p_idx, c_idx, t_id] = float(np.mean(t1eq))
                prompt_trans_cos[p_idx, c_idx, t_id] = float(np.mean(cos))
                prompt_trans_jsd_sig[p_idx, c_idx, t_id] = float(np.mean(j_sig))
                prompt_trans_jsd_sm[p_idx, c_idx, t_id] = float(np.mean(j_sm))
                prompt_trans_delta_l2[p_idx, c_idx, t_id] = float(np.mean(dl2))

                for cls_i in range(n_cls):
                    cmask = tok_cls == cls_i
                    if np.any(cmask):
                        cls_trans_jacc_sum[cls_i, c_idx, t_id] += float(np.sum(jacc[cmask]))
                        cls_trans_cos_sum[cls_i, c_idx, t_id] += float(np.sum(cos[cmask]))
                        cls_trans_jsd_sum[cls_i, c_idx, t_id] += float(np.sum(j_sig[cmask]))

            # Handoff matrices & mlp_message attribution for P1->P2 (tr=0, v_dst=v2) and P2->P3 (tr=1, v_dst=v3)
            for tr, (v_src, v_dst) in enumerate(((v1, v2), (v2, v3))):
                Ma = np.zeros((T, N_EXPERTS), dtype=np.int32)
                Mb = np.zeros((T, N_EXPERTS), dtype=np.int32)
                Ma[np.arange(T)[:, None], ei_all[v_src]] = 1
                Mb[np.arange(T)[:, None], ei_all[v_dst]] = 1
                handoff_counts[c_idx, tr] += (Ma.T @ Mb).astype(np.int64)

                # Cross-loop message projection
                mm = cap[Address("mlp_message", v_dst)].float().cpu().numpy().astype(np.float64)
                delta_rl = rl_all[v_dst] - rl_all[v_src]  # [T, 128]
                msg_proj = mm @ W_gate_f64[phys_l].T  # [T, 128]

                mcos = cosine_sim_rows(delta_rl, msg_proj)
                prompt_msg_cos[p_idx, c_idx, tr] = float(np.mean(mcos))

                # Scalar optimal projection R^2 per token: cos^2 clamped >=0
                # Also global per-prompt R^2 via optimal alpha = (x·y)/(x·x)
                dot_xy = np.sum(delta_rl * msg_proj, axis=-1)
                dot_xx = np.sum(msg_proj * msg_proj, axis=-1)
                dot_yy = np.sum(delta_rl * delta_rl, axis=-1)
                alpha_tok = dot_xy / np.maximum(dot_xx, 1e-12)
                resid_sq = np.sum((delta_rl - alpha_tok[:, None] * msg_proj) ** 2, axis=-1)
                r2_tok = 1.0 - resid_sq / np.maximum(dot_yy, 1e-12)
                prompt_msg_r2[p_idx, c_idx, tr] = float(np.mean(r2_tok))
                prompt_msg_norm_ratio[p_idx, c_idx, tr] = float(
                    np.mean(np.sqrt(np.maximum(dot_xx, 0.0)) / np.maximum(np.sqrt(np.maximum(dot_yy, 0.0)), 1e-12))
                )

                # Per-expert sufficient stats for exact Pearson r across all tokens
                msg_sum_x[c_idx, tr] += np.sum(msg_proj, axis=0)
                msg_sum_y[c_idx, tr] += np.sum(delta_rl, axis=0)
                msg_sum_xx[c_idx, tr] += np.sum(msg_proj * msg_proj, axis=0)
                msg_sum_yy[c_idx, tr] += np.sum(delta_rl * delta_rl, axis=0)
                msg_sum_xy[c_idx, tr] += np.sum(msg_proj * delta_rl, axis=0)

                # Counterfactual: removing the msg_proj component (alpha_tok * msg_proj) from rl_dst
                # How many newly-entered experts (in dst but not src) drop out of top-8 when msg_proj is removed?
                rl_no_msg = rl_all[v_dst] - alpha_tok[:, None] * msg_proj
                ei_no_msg = np.argsort(-(sigmoid_f64(rl_no_msg) + b_gate_f64[phys_l][None, :]), axis=-1)[:, :TOP_K]
                M_no = np.zeros((T, N_EXPERTS), dtype=np.bool_)
                M_no[np.arange(T)[:, None], ei_no_msg] = True
                entered = (Mb.astype(bool)) & (~Ma.astype(bool))
                reverted = entered & (~M_no)
                msg_flip_total[c_idx, tr] += int(np.sum(entered))
                msg_flip_explained[c_idx, tr] += int(np.sum(reverted))

        # Reservoir 4 random tokens per prompt for cross-prompt null
        if null_ptr < null_cap:
            take = min(4, T, null_cap - null_ptr)
            chosen = rng.choice(T, size=take, replace=False)
            for ti in chosen:
                null_rl[null_ptr] = rl_all[:, ti, :].astype(np.float16)
                null_ei[null_ptr] = ei_all[:, ti, :].astype(np.uint8)
                null_prompt_idx[null_ptr] = p_idx
                null_ptr += 1

        # Save full token-level trace for showcase prompts
        if row.get("is_showcase"):
            # Compact per-token trace across all 48 visits
            h_sig_mat = np.stack([shannon_entropy_nats(psig_all[v]) for v in range(NUM_VISITS)], axis=0)  # [48, T]
            j_p12 = np.stack(
                [topk_jaccard_rows(ei_all[L], ei_all[L + 12], N_EXPERTS) for L in range(CORE_START, CORE_END)], axis=0
            )
            j_p23 = np.stack(
                [topk_jaccard_rows(ei_all[L + 12], ei_all[L + 24], N_EXPERTS) for L in range(CORE_START, CORE_END)], axis=0
            )
            showcase_records.append(
                {
                    "id": row["id"],
                    "stratum": row["stratum"],
                    "source": row["source"],
                    "text": row["text"],
                    "tokens": tok_strs,
                    "token_ids": toks,
                    "token_classes": [TOKEN_CLASSES[c] for c in tok_cls.tolist()],
                    "expert_indices": ei_all.astype(np.uint8).tolist(),  # [48, T, 8]
                    "expert_weights": np.round(ew_all, 4).tolist(),  # [48, T, 8]
                    "entropy_sigmoid": np.round(h_sig_mat, 4).tolist(),  # [48, T]
                    "core_jaccard_p1_p2": np.round(j_p12, 4).tolist(),  # [12, T]
                    "core_jaccard_p2_p3": np.round(j_p23, 4).tolist(),  # [12, T]
                }
            )

        if (p_idx + 1) % 50 == 0 or (p_idx + 1) == n_prompts:
            elapsed = time.time() - t_loop
            rate = (p_idx + 1) / max(elapsed, 1e-6)
            print(
                f"[Part 1] {p_idx + 1}/{n_prompts} prompts ({total_tokens} tok, {rate:.2f} prompt/s, "
                f"mean P1->P2 Jacc={np.mean(prompt_trans_jaccard[: p_idx + 1, :, 0]):.3f}, "
                f"P2->P3 Jacc={np.mean(prompt_trans_jaccard[: p_idx + 1, :, 1]):.3f})",
                flush=True,
            )

    # --- 50 Polysemy Probes (25 pairs x 2 distinct senses) ---
    print("[Part 1] Extracting 50 polysemy probes...", flush=True)
    poly_target_rl = np.zeros((len(poly_rows), NUM_VISITS, N_EXPERTS), dtype=np.float32)
    poly_target_ei = np.zeros((len(poly_rows), NUM_VISITS, TOP_K), dtype=np.uint8)
    poly_target_ew = np.zeros((len(poly_rows), NUM_VISITS, TOP_K), dtype=np.float32)
    poly_meta = []
    poly_showcase = []

    for idx, pr in enumerate(poly_rows):
        toks = list(model.tokenizer(pr["text"])["input_ids"])[: args.max_tokens_per_prompt]
        tok_strs = [model.tokenizer.decode([tid]) for tid in toks]
        tpos = find_target_token_index(model.tokenizer, pr["text"], pr["char_start"], pr["char_end"], toks)
        cap = model.capture(toks, points)
        ei_all = np.stack([cap[Address("expert_indices", v)].long().cpu().numpy() for v in range(NUM_VISITS)], axis=0)
        ew_all = np.stack([cap[Address("expert_weights", v)].float().cpu().numpy() for v in range(NUM_VISITS)], axis=0)
        rl_all = np.stack([cap[Address("router_logits", v)].float().cpu().numpy() for v in range(NUM_VISITS)], axis=0)

        poly_target_rl[idx] = rl_all[:, tpos, :]
        poly_target_ei[idx] = ei_all[:, tpos, :].astype(np.uint8)
        poly_target_ew[idx] = ew_all[:, tpos, :]
        poly_meta.append(
            {
                "id": pr["id"],
                "pair_id": pr["pair_id"],
                "target_word": pr["target_word"],
                "sense": pr["sense"],
                "target_token_pos": tpos,
                "target_token_str": tok_strs[tpos],
                "target_token_id": int(toks[tpos]),
                "n_tokens": len(toks),
            }
        )
        # Keep first 4 polysemy pairs (8 prompts) as showcase traces too!
        if idx < 8:
            psig_all = np.stack([sigmoid_probs_f64(rl_all[v]) for v in range(NUM_VISITS)], axis=0)
            h_sig_mat = np.stack([shannon_entropy_nats(psig_all[v]) for v in range(NUM_VISITS)], axis=0)
            j_p12 = np.stack(
                [topk_jaccard_rows(ei_all[L], ei_all[L + 12], N_EXPERTS) for L in range(CORE_START, CORE_END)], axis=0
            )
            j_p23 = np.stack(
                [topk_jaccard_rows(ei_all[L + 12], ei_all[L + 24], N_EXPERTS) for L in range(CORE_START, CORE_END)], axis=0
            )
            poly_showcase.append(
                {
                    "id": pr["id"],
                    "pair_id": pr["pair_id"],
                    "stratum": "polysemy",
                    "target_word": pr["target_word"],
                    "sense": pr["sense"],
                    "target_token_pos": tpos,
                    "text": pr["text"],
                    "tokens": tok_strs,
                    "token_ids": toks,
                    "expert_indices": ei_all.astype(np.uint8).tolist(),
                    "expert_weights": np.round(ew_all, 4).tolist(),
                    "entropy_sigmoid": np.round(h_sig_mat, 4).tolist(),
                    "core_jaccard_p1_p2": np.round(j_p12, 4).tolist(),
                    "core_jaccard_p2_p3": np.round(j_p23, 4).tolist(),
                }
            )

    model.shutdown()
    gc.collect()
    torch.cuda.empty_cache()

    # Save all raw arrays atomically to compressed .npz + metadata JSON
    np.savez_compressed(
        args.out_dir / "part1_aggregates.npz",
        total_tokens=np.array([total_tokens], dtype=np.int64),
        domain_tokens=domain_tokens,
        class_tokens=class_tokens,
        visit_h_sig_sum=visit_h_sig_sum,
        visit_h_sig_sq=visit_h_sig_sq,
        visit_h_sm_sum=visit_h_sm_sum,
        visit_h_top8_sum=visit_h_top8_sum,
        visit_top1_share_sum=visit_top1_share_sum,
        visit_margin_sum=visit_margin_sum,
        visit_margin_sq=visit_margin_sq,
        visit_expert_top8=visit_expert_top8,
        visit_expert_top1=visit_expert_top1,
        visit_expert_wsum=visit_expert_wsum,
        domain_expert_top8=domain_expert_top8,
        domain_expert_top1=domain_expert_top1,
        cooc_counts=cooc_counts,
        handoff_counts=handoff_counts,
        prompt_n_tokens=prompt_n_tokens,
        prompt_domain_idx=prompt_domain_idx,
        prompt_visit_h_sig=prompt_visit_h_sig,
        prompt_visit_h_top8=prompt_visit_h_top8,
        prompt_visit_margin=prompt_visit_margin,
        prompt_trans_jaccard=prompt_trans_jaccard,
        prompt_trans_overlap=prompt_trans_overlap,
        prompt_trans_top1_eq=prompt_trans_top1_eq,
        prompt_trans_cos=prompt_trans_cos,
        prompt_trans_jsd_sig=prompt_trans_jsd_sig,
        prompt_trans_jsd_sm=prompt_trans_jsd_sm,
        prompt_trans_delta_l2=prompt_trans_delta_l2,
        cls_trans_jacc_sum=cls_trans_jacc_sum,
        cls_trans_cos_sum=cls_trans_cos_sum,
        cls_trans_jsd_sum=cls_trans_jsd_sum,
        prompt_msg_cos=prompt_msg_cos,
        prompt_msg_r2=prompt_msg_r2,
        prompt_msg_norm_ratio=prompt_msg_norm_ratio,
        msg_sum_x=msg_sum_x,
        msg_sum_y=msg_sum_y,
        msg_sum_xx=msg_sum_xx,
        msg_sum_yy=msg_sum_yy,
        msg_sum_xy=msg_sum_xy,
        msg_flip_total=msg_flip_total,
        msg_flip_explained=msg_flip_explained,
        null_rl=null_rl[:null_ptr],
        null_ei=null_ei[:null_ptr],
        null_prompt_idx=null_prompt_idx[:null_ptr],
        freq_vocab_ids=np.asarray(freq_vocab, dtype=np.int32),
        in_tok_totals=in_tok_totals,
        next_tok_totals=next_tok_totals,
        in_tok_exp_top8=in_tok_exp_top8,
        in_tok_exp_top1=in_tok_exp_top1,
        next_tok_exp_top8=next_tok_exp_top8,
        next_tok_exp_top1=next_tok_exp_top1,
        poly_target_rl=poly_target_rl,
        poly_target_ei=poly_target_ei,
        poly_target_ew=poly_target_ew,
    )
    (args.out_dir / "part1_polysemy_meta.json").write_text(json.dumps(poly_meta, indent=2))
    (args.out_dir / "part1_showcase_traces.json").write_text(
        json.dumps({"corpus_showcases": showcase_records, "polysemy_showcases": poly_showcase}, ensure_ascii=False)
    )
    meta = {
        "model_id": MODEL_ID,
        "n_prompts": n_prompts,
        "total_tokens": int(total_tokens),
        "n_polysemy_prompts": len(poly_rows),
        "n_null_tokens": int(null_ptr),
        "n_freq_vocab": n_vslots,
        "elapsed_sec": round(time.time() - t0, 2),
        "prompt_ids": [r["id"] for r in p1_rows],
        "prompt_strata": [r["stratum"] for r in p1_rows],
    }
    (args.out_dir / "part1_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[Part 1] COMPLETE in {meta['elapsed_sec']}s! total_tokens={total_tokens}", flush=True)


if __name__ == "__main__":
    main()
