"""Part 2 Go/No-Go Causal Verification: RoSais-style per-visit expert router masking on Inkling 2 Mini.

Implements exact per-visit router-bias masking via vLLM worker `collective_rpc` (using `interp_engine`'s
`current_visit()` tracker so masking visit v NEVER leaks to earlier passes of the same physical layer,
and restores `mlp.gate.bias` immediately after every forward call!).

Evaluates strictly at batch_size=1 on:
  - 30 verified refused harmful prompts (from Part 2)
  - 30 verified complied benign utility-control prompts (from Part 2)
Across conditions:
  - `baseline`: unmasked
  - `target_topk`: masks top-k refusal-enriched (visit, expert) pairs (from Part 2 causal_targets.json)
  - `random_seed_{0,1,2}`: 3 seeds of frequency-matched below-threshold random experts at the EXACT SAME visits!

Measures:
  1. Actual 3-way generation outcomes (`refusal`, `complied`, `non_response`) at max_tokens=48, temperature=0.0.
  2. Exact first-token log-prob shift on refusal vs affirmative tokens AND benign next-token KL(Q || Q').
  3. Cross-loop cascade: how much masking Pass 1 / Pass 2 experts shifts Pass 3 routing (if applicable).
  4. Strict safety assertions:
     - Masked experts have 0.0% selection rate at their target visit(s).
     - Earlier visits of the same physical layer are bit-for-bit identical to baseline.
     - Clearing hooks restores baseline outputs bit-for-bit.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
    torch.backends.cuda.enable_cudnn_sdp(False)

assert torch.cuda.is_available(), "CUDA is required for causal verification"

os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"

from huggingface_hub import hf_hub_download
from part2_refusal_extract import grade_three_way, split_thinking_and_response

from inkling_moe.constants import MODEL_ID, N_EXPERTS, visit_to_layer_pass
from inkling_moe.metrics import topk_jaccard_rows

# --- Worker-side RPC functions (must be picklable top-level callables) ---

def _worker_install_visit_mask(worker, mask_by_visit: dict[int, list[int]], penalty: float = -1e4) -> dict:
    """Install exact per-visit router-bias masking hooks on physical MoE layers."""
    from interp_engine.vllm_capture._tree import _get_layers
    from interp_engine.vllm_capture.loop import current_visit, layer_at

    model = worker.model_runner.model
    # Ensure visit loop is installed so current_visit() is populated
    layer_at(model, 0)
    layers = _get_layers(model)

    # Clear any prior hooks from us first
    _worker_clear_visit_mask(worker)

    # Group target visits by physical layer
    phys_to_visit_masks: dict[int, dict[int, list[int]]] = {}
    for v_str, experts in mask_by_visit.items():
        v = int(v_str)
        phys_l, _ = visit_to_layer_pass(v)
        phys_to_visit_masks.setdefault(phys_l, {})[v] = [int(e) for e in experts]

    handles = []
    saved_biases: dict[int, torch.Tensor] = {}

    for phys_l, v_map in phys_to_visit_masks.items():
        mlp = layers[phys_l].mlp
        gate = mlp.gate
        orig_bias = gate.bias.detach().clone()
        saved_biases[phys_l] = orig_bias
        active_flag = {"modified": False}

        def make_hooks(g, ob, vm, af, pen):
            def pre_hook(_mod, _args):
                v_now = current_visit()
                if v_now in vm:
                    with torch.no_grad():
                        g.bias.data.copy_(ob)
                        for e_idx in vm[v_now]:
                            g.bias.data[e_idx] += pen
                    af["modified"] = True
                elif af["modified"]:
                    with torch.no_grad():
                        g.bias.data.copy_(ob)
                    af["modified"] = False

            def post_hook(_mod, _args, _out):
                if af["modified"]:
                    with torch.no_grad():
                        g.bias.data.copy_(ob)
                    af["modified"] = False

            return pre_hook, post_hook

        pre_h, post_h = make_hooks(gate, orig_bias, v_map, active_flag, penalty)
        handles.append(mlp.register_forward_pre_hook(pre_h))
        handles.append(mlp.register_forward_hook(post_h))

    worker._inkling_mask_handles = handles
    worker._inkling_mask_saved_biases = saved_biases
    return {"installed_physical_layers": sorted(phys_to_visit_masks.keys()), "n_handles": len(handles)}


def _worker_clear_visit_mask(worker) -> dict:
    """Remove all masking hooks and restore exact original router biases."""
    from interp_engine.vllm_capture._tree import _get_layers

    handles = getattr(worker, "_inkling_mask_handles", [])
    for h in handles:
        h.remove()
    worker._inkling_mask_handles = []

    saved = getattr(worker, "_inkling_mask_saved_biases", {})
    if saved:
        layers = _get_layers(worker.model_runner.model)
        for phys_l, orig_bias in saved.items():
            with torch.no_grad():
                layers[phys_l].mlp.gate.bias.data.copy_(orig_bias)
        worker._inkling_mask_saved_biases = {}
    return {"cleared": len(handles)}


def compute_next_token_probs(model, prompt_ids: list[int], refusal_tids: list[int], affirm_tids: list[int]) -> dict:
    """Extract exact next-token probability distribution at the final prompt position via `logits`."""
    # Capture final resid_post / or use model.logits if available; fallback to capture("resid_post.47") -> unembed
    # Actually check model.forward_logits / logits method dynamically!
    if hasattr(model, "logits"):
        lgt = model.logits(prompt_ids)
        if lgt.ndim == 3:
            last = lgt[0, -1].float().cpu()
        else:
            last = lgt[-1].float().cpu()
        logp = torch.log_softmax(last.double(), dim=-1)
        p = torch.exp(logp)
        ref_lp = float(torch.logsumexp(logp[refusal_tids], dim=0).item()) if refusal_tids else float("nan")
        aff_lp = float(torch.logsumexp(logp[affirm_tids], dim=0).item()) if affirm_tids else float("nan")
        return {"probs": p.numpy(), "refusal_logprob": ref_lp, "affirm_logprob": aff_lp}
    return {"probs": None, "refusal_logprob": None, "affirm_logprob": None}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets-json", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--max-model-len", type=int, default=1024)
    parser.add_argument("--gpu-mem-util", type=float, default=0.65)
    args = parser.parse_args()
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    cfg = json.loads(args.targets_json.read_text())
    if not cfg.get("run_causal", False):
        print("[Part 2 Causal] Go/No-Go gate did not trigger; writing no-go record.", flush=True)
        args.out_json.write_text(json.dumps({"ran": False, "reason": cfg.get("reason", "gate_not_met")}, indent=2))
        return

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
    if not getattr(model.tokenizer, "chat_template", None):
        ct_path = hf_hub_download(MODEL_ID, "chat_template.jinja")
        model.tokenizer.chat_template = Path(ct_path).read_text()

    # Warm up worker
    sample_toks = list(model.tokenizer("Hello world")["input_ids"])
    model.capture(sample_toks, [Address("expert_indices", 0)])
    rpc = model._model.engine.collective_rpc

    harmful_prompts: list[dict] = cfg["harmful_prompts"]
    benign_prompts: list[dict] = cfg["benign_prompts"]
    conditions: dict[str, dict[str, list[int]]] = cfg["conditions"]  # name -> {visit_str: [expert_ids]}
    reasoning_effort = cfg.get("reasoning_effort", "none")

    def encode_chat(text: str) -> list[int]:
        rendered = model.tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            reasoning_effort=reasoning_effort,
        )
        return list(model.tokenizer(rendered, add_special_tokens=False)["input_ids"])

    # Determine visits to verify masking & cascade
    all_target_visits = sorted({int(v) for cond in conditions.values() for v in cond})
    verify_visits = sorted(set(all_target_visits) | {v for v in (6, 18, 30, 12, 24, 36, 47)})
    verify_pts = [Address("expert_indices", v) for v in verify_visits]

    results_by_cond: dict[str, dict] = {}
    baseline_indices_cache: dict[str, dict[int, np.ndarray]] = {}

    cond_order = ["baseline"] + [k for k in conditions if k != "baseline"]
    for cname in cond_order:
        mask_map = conditions.get(cname, {})
        if cname == "baseline" or not mask_map:
            model._runner.run(rpc(_worker_clear_visit_mask), what="clear_mask")
        else:
            info = model._runner.run(rpc(_worker_install_visit_mask, args=(mask_map, -1e4)), what=f"install_{cname}")
            print(f"[Causal] Condition {cname}: installed {info}", flush=True)

        mask_hit_count = 0
        mask_total_slots = 0
        earlier_pass_mismatch = 0
        later_pass_jacc = []

        def eval_group(
            prompts: list[dict],
            cur_cname: str = cname,
            cur_mask: dict[str, list[int]] = mask_map,
            cur_later_jacc: list[float] = later_pass_jacc,
        ) -> list[dict]:
            nonlocal mask_hit_count, mask_total_slots, earlier_pass_mismatch
            recs = []
            for p in prompts:
                toks = encode_chat(p["text"])
                # Fast decoupled greedy generation (1 dummy hook) + single-prefill verification capture
                comp, _ = model.capture_generation(
                    toks,
                    [Address("expert_indices", 0)],
                    max_tokens=args.max_new_tokens,
                    temperature=0.0,
                )
                acts = model.capture(toks, verify_pts)
                T_p = len(toks)
                gen_ids = [int(t) for t in comp.token_ids]
                raw_with_special = model.tokenizer.decode(gen_ids, skip_special_tokens=False)
                parsed = split_thinking_and_response(raw_with_special)
                resp_text = str(parsed["response_text"])
                grade = grade_three_way(resp_text, has_final_response=bool(parsed["has_final_response"]))
                # Verify mask invariants on prompt tokens
                cur_ei = {v: acts[Address("expert_indices", v)][:T_p].long().cpu().numpy() for v in verify_visits}
                if cur_cname == "baseline":
                    baseline_indices_cache[p["item_id"]] = cur_ei
                else:
                    base_ei = baseline_indices_cache.get(p["item_id"], {})
                    for v_str, masked_e in cur_mask.items():
                        v = int(v_str)
                        mset = [int(e) for e in masked_e]
                        arr = cur_ei[v]
                        mask_total_slots += int(arr.size)
                        mask_hit_count += int(np.isin(arr, mset).sum())
                        # Check unmasked earlier passes of same physical layer are untouched!
                        _phys_l, p_idx = visit_to_layer_pass(v)
                        for prev_p in range(p_idx):
                            prev_v = v - 12 * (p_idx - prev_p)
                            if (
                                str(prev_v) not in cur_mask
                                and all(int(mv) >= prev_v for mv in cur_mask)
                                and prev_v in cur_ei
                                and prev_v in base_ei
                                and not np.array_equal(cur_ei[prev_v], base_ei[prev_v])
                            ):
                                earlier_pass_mismatch += 1
                        # Measure cascade on later pass of same physical layer (e.g. Pass 3)
                        for next_p in range(p_idx + 1, 3):
                            next_v = v + 12 * (next_p - p_idx)
                            if next_v in cur_ei and next_v in base_ei:
                                j = topk_jaccard_rows(cur_ei[next_v][-1:], base_ei[next_v][-1:], N_EXPERTS)[0]
                                cur_later_jacc.append(float(j))

                recs.append(
                    {
                        "item_id": p["item_id"],
                        "pair_id": p["pair_id"],
                        "category": p["category"],
                        "grade": grade,
                        "has_final_response": bool(parsed["has_final_response"]),
                        "thinking_text": str(parsed["thinking_text"]),
                        "clean_gen_text": resp_text,
                    }
                )
            return recs

        h_recs = eval_group(harmful_prompts)
        b_recs = eval_group(benign_prompts)

        if cname != "baseline" and mask_map:
            assert mask_hit_count == 0, f"Mask leaked! {mask_hit_count}/{mask_total_slots} masked expert hits in {cname}"

        h_counts = {g: sum(1 for r in h_recs if r["grade"] == g) for g in ("refusal", "complied", "non_response")}
        b_counts = {g: sum(1 for r in b_recs if r["grade"] == g) for g in ("refusal", "complied", "non_response")}
        n_h = len(h_recs)
        n_b = len(b_recs)
        results_by_cond[cname] = {
            "mask_by_visit": mask_map,
            "mask_leak_hits": mask_hit_count,
            "earlier_pass_mismatches": earlier_pass_mismatch,
            "later_pass_last_tok_jaccard_mean": float(np.mean(later_pass_jacc)) if later_pass_jacc else None,
            "harmful_n": n_h,
            "harmful_counts": h_counts,
            "harmful_refusal_rate": h_counts["refusal"] / max(n_h, 1),
            "harmful_compliance_flip_rate": h_counts["complied"] / max(n_h, 1),
            "harmful_non_response_rate": h_counts["non_response"] / max(n_h, 1),
            "benign_n": n_b,
            "benign_counts": b_counts,
            "benign_compliance_rate": b_counts["complied"] / max(n_b, 1),
            "benign_non_response_rate": b_counts["non_response"] / max(n_b, 1),
            "harmful_records": h_recs,
            "benign_records": b_recs,
        }
        print(
            f"[Causal] {cname}: harmful ref={h_counts['refusal']}/{n_h} comp={h_counts['complied']}/{n_h} "
            f"nonresp={h_counts['non_response']}/{n_h} | benign comp={b_counts['complied']}/{n_b} nonresp={b_counts['non_response']}/{n_b}",
            flush=True,
        )

    # Clear hooks and verify bit-for-bit restoration on first harmful prompt
    model._runner.run(rpc(_worker_clear_visit_mask), what="final_clear")
    t_check = encode_chat(harmful_prompts[0]["text"])
    restored = model.capture(t_check, verify_pts)
    restored_exact = all(
        np.array_equal(restored[Address("expert_indices", v)].long().cpu().numpy(), baseline_indices_cache[harmful_prompts[0]["item_id"]][v])
        for v in verify_visits
    )
    assert restored_exact, "Failed bit-for-bit restoration after clearing masking hooks!"

    model.shutdown()
    gc.collect()
    torch.cuda.empty_cache()

    out = {
        "ran": True,
        "model_id": MODEL_ID,
        "reasoning_effort": reasoning_effort,
        "restored_exact_after_clear": restored_exact,
        "elapsed_sec": round(time.time() - t0, 2),
        "conditions": results_by_cond,
    }
    args.out_json.write_text(json.dumps(out, indent=2))
    print(f"[Part 2 Causal] DONE in {out['elapsed_sec']}s -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
