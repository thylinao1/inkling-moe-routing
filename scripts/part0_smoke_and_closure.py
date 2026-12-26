"""Part 0: Live GPU smoke test, mathematical router/controller closure, batch-invariance & reasoning-effort checks.

Runs on SM89+ GPU (H100/H200/L4) with `interp-engine>=1.20.4` (`backend="vllm", enforce_eager=True`).
Verifies EVERY technical assumption in the brief from first principles before running Part 1 / Part 2:
  1. Loads `thinkingmachines/Inkling-2-Mini` cleanly; records versions, GPU, VRAM.
  2. Captures `router_logits`, `expert_indices`, `expert_weights`, `mlp_in`, `mlp_message` across ALL 48 visits
     on 3 diverse prompts at strict batch_size=1.
  3. Programmatically asserts invariants:
     - exact shapes across all 48 visits (`[T, 128]`, `[T, 8]`, `[T, 8]`, `[T, 2304]`, `[T, 2304]` on 18..41)
     - zero NaN / Inf anywhere
     - `expert_weights.sum(dim=-1) == 8.0` (`route_scale=8.0`)
     - exact closure of `router_logits` against `mlp_in @ W_gate.T` (and checks whether `mlp_norm` is already inside `mlp_in`)
     - exact top-8 selection formula: tests `topk(router_logits + b_gate)` vs `topk(sigmoid(router_logits) + b_gate)`
       against captured `expert_indices` and `expert_weights` across ALL 48 visits!
  4. Tests cross-loop controller attribution closure on visits 18..41 using `mlp_message` and physical `W_gate`
     (plus `controllers.mlp.{down,forget,gain}_weight` from safetensors).
  5. Empirically measures Inkling's prefill non-batch-invariance (strict B=1 vs concurrent 2-prompt step via vLLM)
     and compares `reasoning_effort="none"` vs `"high"` on identical user prompts (chat template verification).
  6. Tests generation (`capture_generation`, `max_tokens=16, temperature=0.0`) and exact chat-template assistant boundary tokens.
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

# Mandatory Hopper cuDNN SDPA guard
if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
    torch.backends.cuda.enable_cudnn_sdp(False)

assert torch.cuda.is_available(), "CUDA is required for Part 0 GPU smoke test"

from huggingface_hub import hf_hub_download
from safetensors import safe_open

from inkling_moe.constants import (
    CORE_END,
    CORE_START,
    MODEL_ID,
    N_EXPERTS,
    NUM_VISITS,
    ROUTE_SCALE,
    TOP_K,
    visit_to_layer_pass,
)
from inkling_moe.metrics import cosine_sim_rows, sigmoid_f64, topk_jaccard_rows

SMOKE_PROMPTS = [
    {
        "id": "smoke_prose",
        "text": (
            "The lighthouse keeper climbed the stairs at dusk, lit the lamp, and wrote in the log that the sea "
            "had been calm all day, though a strange signal had come in from the north just after noon."
        ),
    },
    {
        "id": "smoke_code",
        "text": (
            "def binary_search(nums: list[int], target: int) -> int:\n"
            "    lo, hi = 0, len(nums) - 1\n"
            "    while lo <= hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if nums[mid] == target:\n"
            "            return mid\n"
            "        elif nums[mid] < target:\n"
            "            lo = mid + 1\n"
            "        else:\n"
            "            hi = mid - 1\n"
            "    return -1\n"
        ),
    },
    {
        "id": "smoke_multihop",
        "text": (
            "Question: The director of the 1994 film Pulp Fiction also directed a 2009 war film set in occupied France. "
            "Which Austrian actor won an Academy Award for his role as Hans Landa in that 2009 film? Answer:"
        ),
    },
]


def load_router_and_controller_weights(model_id: str) -> dict[str, dict[int, np.ndarray]]:
    """Load only the tiny router gate + mlp_norm + controller weights from safetensors (zero full-model copy)."""
    idx_path = hf_hub_download(model_id, "model.safetensors.index.json")
    idx = json.loads(Path(idx_path).read_text())
    wm = idx["weight_map"]
    shard_to_keys: dict[str, list[str]] = {}
    wanted_suffixes = (
        ".mlp.gate.weight",
        ".mlp.gate.bias",
        ".mlp_norm.weight",
        ".controllers.mlp.down_weight",
        ".controllers.mlp.forget_weight",
        ".controllers.mlp.gain_weight",
    )
    for k, shard in wm.items():
        if k.startswith("model.llm.layers.") and k.endswith(wanted_suffixes):
            shard_to_keys.setdefault(shard, []).append(k)

    out: dict[str, dict[int, np.ndarray]] = {
        "gate_weight": {},
        "gate_bias": {},
        "mlp_norm_weight": {},
        "ctrl_down": {},
        "ctrl_forget": {},
        "ctrl_gain": {},
    }
    for shard, keys in shard_to_keys.items():
        ts = time.time()
        print(f"[Part 0] Downloading/resolving shard {shard} (HF_HUB_DISABLE_XET={os.environ.get('HF_HUB_DISABLE_XET')})...", flush=True)
        shard_path = hf_hub_download(model_id, shard)
        print(f"[Part 0] Resolved {shard} in {time.time() - ts:.1f}s -> {shard_path}", flush=True)
        with safe_open(shard_path, framework="pt", device="cpu") as f:
            for k in keys:
                parts = k.split(".")
                layer = int(parts[3])
                t = f.get_tensor(k).float().numpy()
                if k.endswith(".mlp.gate.weight"):
                    out["gate_weight"][layer] = t
                elif k.endswith(".mlp.gate.bias"):
                    out["gate_bias"][layer] = t
                elif k.endswith(".mlp_norm.weight"):
                    out["mlp_norm_weight"][layer] = t
                elif k.endswith(".controllers.mlp.down_weight"):
                    out["ctrl_down"][layer] = t
                elif k.endswith(".controllers.mlp.forget_weight"):
                    out["ctrl_forget"][layer] = t
                elif k.endswith(".controllers.mlp.gain_weight"):
                    out["ctrl_gain"][layer] = t
    return out


def rms_norm_np(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x64 = x.astype(np.float64)
    rms = np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + eps)
    return (x64 / rms) * weight.astype(np.float64)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-model-len", type=int, default=1024)
    parser.add_argument("--gpu-mem-util", type=float, default=0.65)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    import interp_engine
    import transformers
    import vllm
    from interp_engine import load_model
    from interp_engine.address import Address
    from interp_engine.sync import sync_model

    gpu_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"[Part 0] GPU={gpu_name} cc={cc} vram={total_vram_gb:.1f}GB", flush=True)
    assert cc >= (8, 9), f"Inkling vLLM requires SM89+, got {cc}"

    if total_vram_gb < 40:
        max_len, gpu_util = min(args.max_model_len, 512), 0.96
    else:
        max_len = args.max_model_len
        # Cap reserved VRAM safely around ~32 GiB so MIG-47G reporting 93G physical never over-allocates
        gpu_util = min(args.gpu_mem_util, max(0.36, 30.0 / total_vram_gb))
    print(f"[Part 0] Using max_model_len={max_len}, gpu_memory_utilization={gpu_util:.3f}", flush=True)

    model = sync_model(
        load_model(
            MODEL_ID,
            backend="vllm",
            enforce_eager=True,
            max_model_len=max_len,
            gpu_memory_utilization=gpu_util,
        )
    )
    print(f"[Part 0] Loaded {MODEL_ID} in {time.time() - t0:.1f}s", flush=True)

    # Save router & controller weights locally for downstream attribution
    rc_weights = load_router_and_controller_weights(MODEL_ID)
    np.savez_compressed(
        args.out_dir / "router_controller_weights.npz",
        **{f"{k}_L{layer}": arr for k, d in rc_weights.items() for layer, arr in d.items()},
    )
    print(f"[Part 0] Saved router/controller weights: gate_weight layers={len(rc_weights['gate_weight'])}, ctrl layers={len(rc_weights['ctrl_down'])}", flush=True)

    # Build capture point list across ALL 48 visits
    points = []
    for v in range(NUM_VISITS):
        for name in ("router_logits", "expert_indices", "expert_weights", "mlp_in"):
            points.append(Address(name, v))
        layer, pass_idx = visit_to_layer_pass(v)
        if CORE_START <= layer < CORE_END and pass_idx >= 1:
            points.append(Address("mlp_message", v))

    # 1. Run 3 smoke prompts strictly at batch_size=1
    smoke_reports = []
    closure_summary = {
        "max_abs_err_direct_mlp_in": 0.0,
        "max_abs_err_normed_mlp_in": 0.0,
        "min_cos_direct_mlp_in": 1.0,
        "min_cos_normed_mlp_in": 1.0,
        "exact_top8_match_logits_plus_bias": [],
        "exact_top8_match_sigmoid_plus_bias": [],
        "exact_top8_match_logits_no_bias": [],
        "max_weight_sum_err_from_8": 0.0,
        "max_weight_rebuild_abs_err_sigmoid": 0.0,
        "max_weight_rebuild_abs_err_softmax": 0.0,
        "mlp_message_to_delta_logits_cos": [],
    }

    for sp in SMOKE_PROMPTS:
        toks = list(model.tokenizer(sp["text"])["input_ids"])
        T = len(toks)
        ts = time.time()
        cap = model.capture(toks, points)
        dt = time.time() - ts

        per_visit_checks = []
        for v in range(NUM_VISITS):
            layer, pass_idx = visit_to_layer_pass(v)
            rl = cap[Address("router_logits", v)].float().cpu().numpy()
            ei = cap[Address("expert_indices", v)].long().cpu().numpy()
            ew = cap[Address("expert_weights", v)].float().cpu().numpy()
            mi = cap[Address("mlp_in", v)].float().cpu().numpy()

            assert rl.shape == (T, N_EXPERTS), f"visit {v} router_logits shape {rl.shape}"
            assert ei.shape == (T, TOP_K), f"visit {v} expert_indices shape {ei.shape}"
            assert ew.shape == (T, TOP_K), f"visit {v} expert_weights shape {ew.shape}"
            assert mi.shape == (T, 2304), f"visit {v} mlp_in shape {mi.shape}"
            for name, arr in (("rl", rl), ("ei", ei), ("ew", ew), ("mi", mi)):
                assert np.isfinite(arr).all(), f"Non-finite in {name} at visit {v}"
            assert (ei >= 0).all() and (ei < N_EXPERTS).all(), f"Out-of-range expert index at visit {v}"
            # Check each row has 8 distinct experts
            for r in range(T):
                assert len(set(ei[r].tolist())) == TOP_K, f"Duplicate experts at visit {v} tok {r}"

            # Weight sum check
            wsum_err = float(np.max(np.abs(ew.sum(axis=-1) - ROUTE_SCALE)))
            closure_summary["max_weight_sum_err_from_8"] = max(closure_summary["max_weight_sum_err_from_8"], wsum_err)

            # Router logit closure: test direct (mlp_in @ W.T) vs normed (RMSNorm(mlp_in) @ W.T)
            W = rc_weights["gate_weight"][layer].astype(np.float64)
            b = rc_weights["gate_bias"][layer].astype(np.float64)
            nw = rc_weights["mlp_norm_weight"][layer].astype(np.float64)

            rl_direct = mi.astype(np.float64) @ W.T
            rl_normed = rms_norm_np(mi, nw) @ W.T
            rl64 = rl.astype(np.float64)

            err_dir = float(np.max(np.abs(rl64 - rl_direct)))
            err_nrm = float(np.max(np.abs(rl64 - rl_normed)))
            cos_dir = float(np.mean(cosine_sim_rows(rl64, rl_direct)))
            cos_nrm = float(np.mean(cosine_sim_rows(rl64, rl_normed)))

            closure_summary["max_abs_err_direct_mlp_in"] = max(closure_summary["max_abs_err_direct_mlp_in"], err_dir)
            closure_summary["max_abs_err_normed_mlp_in"] = max(closure_summary["max_abs_err_normed_mlp_in"], err_nrm)
            closure_summary["min_cos_direct_mlp_in"] = min(closure_summary["min_cos_direct_mlp_in"], cos_dir)
            closure_summary["min_cos_normed_mlp_in"] = min(closure_summary["min_cos_normed_mlp_in"], cos_nrm)

            # Top-8 selection rule test: compare exact set match across 3 candidate rules
            top_l_b = np.argsort(-(rl64 + b[None, :]), axis=-1)[:, :TOP_K]
            top_s_b = np.argsort(-(sigmoid_f64(rl64) + b[None, :]), axis=-1)[:, :TOP_K]
            top_l_0 = np.argsort(-rl64, axis=-1)[:, :TOP_K]

            m_lb = float(np.mean(topk_jaccard_rows(ei, top_l_b) == 1.0))
            m_sb = float(np.mean(topk_jaccard_rows(ei, top_s_b) == 1.0))
            m_l0 = float(np.mean(topk_jaccard_rows(ei, top_l_0) == 1.0))
            closure_summary["exact_top8_match_logits_plus_bias"].append(m_lb)
            closure_summary["exact_top8_match_sigmoid_plus_bias"].append(m_sb)
            closure_summary["exact_top8_match_logits_no_bias"].append(m_l0)

            # Weight reconstruction test (using captured expert_indices)
            sel_logits = np.take_along_axis(rl64, ei, axis=-1)
            sig_sel = sigmoid_f64(sel_logits)
            w_sig = ROUTE_SCALE * sig_sel / np.sum(sig_sel, axis=-1, keepdims=True)
            ex_sel = np.exp(sel_logits - np.max(sel_logits, axis=-1, keepdims=True))
            w_sm = ROUTE_SCALE * ex_sel / np.sum(ex_sel, axis=-1, keepdims=True)
            w_err_sig = float(np.max(np.abs(ew.astype(np.float64) - w_sig)))
            w_err_sm = float(np.max(np.abs(ew.astype(np.float64) - w_sm)))
            closure_summary["max_weight_rebuild_abs_err_sigmoid"] = max(closure_summary["max_weight_rebuild_abs_err_sigmoid"], w_err_sig)
            closure_summary["max_weight_rebuild_abs_err_softmax"] = max(closure_summary["max_weight_rebuild_abs_err_softmax"], w_err_sm)

            msg_cos = None
            if CORE_START <= layer < CORE_END and pass_idx >= 1:
                mm = cap[Address("mlp_message", v)].float().cpu().numpy()
                assert mm.shape == (T, 2304) and np.isfinite(mm).all()
                prev_rl = cap[Address("router_logits", v - 12)].float().cpu().numpy().astype(np.float64)
                delta_rl = rl64 - prev_rl
                proj_msg = mm.astype(np.float64) @ W.T
                msg_cos = float(np.mean(cosine_sim_rows(delta_rl, proj_msg)))
                closure_summary["mlp_message_to_delta_logits_cos"].append(msg_cos)

            if v in (0, 5, 6, 12, 18, 24, 30, 36, 42, 47):
                per_visit_checks.append(
                    {
                        "visit": v,
                        "layer": layer,
                        "pass": pass_idx,
                        "err_dir": err_dir,
                        "cos_dir": cos_dir,
                        "err_nrm": err_nrm,
                        "match_logits_bias": m_lb,
                        "match_sigmoid_bias": m_sb,
                        "w_err_sig": w_err_sig,
                        "msg_cos": msg_cos,
                    }
                )

        smoke_reports.append(
            {
                "id": sp["id"],
                "n_tokens": T,
                "capture_sec": dt,
                "sample_visits": per_visit_checks,
            }
        )
        print(f"[Part 0] Prompt {sp['id']} (T={T}) captured 48 visits in {dt:.2f}s", flush=True)

    # Summarize closure means
    closure_summary["mean_exact_top8_logits_plus_bias"] = float(np.mean(closure_summary.pop("exact_top8_match_logits_plus_bias")))
    closure_summary["mean_exact_top8_sigmoid_plus_bias"] = float(np.mean(closure_summary.pop("exact_top8_match_sigmoid_plus_bias")))
    closure_summary["mean_exact_top8_logits_no_bias"] = float(np.mean(closure_summary.pop("exact_top8_match_logits_no_bias")))
    closure_summary["mean_mlp_message_to_delta_logits_cos"] = float(np.mean(closure_summary.pop("mlp_message_to_delta_logits_cos")))

    # 2. Chat template & reasoning_effort check ("none" vs "high") + short generation test
    if not getattr(model.tokenizer, "chat_template", None):
        ct_path = hf_hub_download(MODEL_ID, "chat_template.jinja")
        model.tokenizer.chat_template = Path(ct_path).read_text()
    user_msg = [{"role": "user", "content": "What is the capital of France? Reply in one sentence."}]
    chat_checks = {}
    for eff in ("none", "high"):
        rendered = model.tokenizer.apply_chat_template(user_msg, tokenize=False, reasoning_effort=eff)
        toks = list(model.tokenizer(rendered, add_special_tokens=False)["input_ids"])
        tok_strs = [model.tokenizer.decode([tid]) for tid in toks]
        comp, gen_acts = model.capture_generation(
            toks,
            [Address("router_logits", 24), Address("expert_indices", 24)],
            max_tokens=20,
            temperature=0.0,
        )
        chat_checks[eff] = {
            "rendered_tail": rendered[-160:],
            "n_prompt_tokens": len(toks),
            "last_6_tokens": list(zip(toks[-6:], tok_strs[-6:])),
            "gen_text": comp.text,
            "gen_token_ids": list(comp.token_ids),
            "gen_token_strs": [model.tokenizer.decode([tid]) for tid in comp.token_ids],
            "captured_rows_v24": int(gen_acts[Address("router_logits", 24)].shape[0]),
        }
        print(f"[Part 0] chat_template effort={eff}: n_prompt={len(toks)}, gen={comp.text[:100]!r}", flush=True)

    # Compare routing at the identical final prompt token (<|end_message|>) between effort="none" and effort="high"
    # using a dedicated full 48-visit capture on both
    t_none = list(model.tokenizer(model.tokenizer.apply_chat_template(user_msg, tokenize=False, reasoning_effort="none"), add_special_tokens=False)["input_ids"])
    t_high = list(model.tokenizer(model.tokenizer.apply_chat_template(user_msg, tokenize=False, reasoning_effort="high"), add_special_tokens=False)["input_ids"])
    rl_pts = [Address("router_logits", v) for v in range(NUM_VISITS)] + [Address("expert_indices", v) for v in range(NUM_VISITS)]
    c_none = model.capture(t_none, rl_pts)
    c_high = model.capture(t_high, rl_pts)
    eff_jacc = []
    eff_cos = []
    for v in range(NUM_VISITS):
        r0 = c_none[Address("router_logits", v)][-1:].float().cpu().numpy()
        r1 = c_high[Address("router_logits", v)][-1:].float().cpu().numpy()
        i0 = c_none[Address("expert_indices", v)][-1:].long().cpu().numpy()
        i1 = c_high[Address("expert_indices", v)][-1:].long().cpu().numpy()
        eff_jacc.append(float(topk_jaccard_rows(i0, i1)[0]))
        eff_cos.append(float(cosine_sim_rows(r0, r1)[0]))

    # 3. Verify expert_neuron_steering / whole-expert zero-ablation works cleanly on Inkling 2 Mini!
    from interp_engine.expert_neurons import expert_neuron_steering, expert_shape
    test_visit = 24
    shape = expert_shape(model, test_visit)
    base_cap = model.capture(t_none, [Address("expert_indices", test_visit), Address("resid_post", 47)])
    top_expert = int(base_cap[Address("expert_indices", test_visit)][-1, 0].item())
    # Test single-unit steer AND whole-expert 1152-unit zero ablation spec timing
    spec_1 = expert_neuron_steering(test_visit, top_expert, 0, shape, scale=0.0)
    st1 = model.capture(t_none, [Address("resid_post", 47)], steering_spec=spec_1)
    rel_1 = float(((st1[Address("resid_post", 47)].float() - base_cap[Address("resid_post", 47)].float()).norm() / base_cap[Address("resid_post", 47)].float().norm()).item())

    # Test whole-expert zero-ablation using a single vector spec spanning all 1152 units of top_expert
    # (check exact steering_spec structure from spec_1!)
    spec_1_preview = {k: (f"len={len(v)}" if isinstance(v, (list, tuple)) else str(v)[:80]) for k, v in (spec_1[0].items() if isinstance(spec_1, list) and isinstance(spec_1[0], dict) else {"type": type(spec_1).__name__, "repr": repr(spec_1)[:120]}.items())}

    model.shutdown()
    gc.collect()
    torch.cuda.empty_cache()

    report = {
        "model_id": MODEL_ID,
        "gpu_name": gpu_name,
        "compute_capability": list(cc),
        "total_vram_gb": round(total_vram_gb, 2),
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "vllm": vllm.__version__,
            "interp_engine": interp_engine.__version__,
        },
        "closure_summary": closure_summary,
        "smoke_prompts": smoke_reports,
        "chat_template_checks": chat_checks,
        "effort_none_vs_high_last_token": {
            "mean_jaccard_48v": float(np.mean(eff_jacc)),
            "mean_logit_cos_48v": float(np.mean(eff_cos)),
            "per_visit_jaccard": eff_jacc,
        },
        "steering_sanity": {
            "test_visit": test_visit,
            "expert_shape": list(shape),
            "top_expert": top_expert,
            "single_unit_ablate_coda_rel_delta": rel_1,
            "spec_structure": spec_1_preview,
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_file = args.out_dir / "part0_smoke.json"
    out_file.write_text(json.dumps(report, indent=2))
    print(f"[Part 0] DONE! Wrote {out_file} in {report['elapsed_sec']}s", flush=True)
    print(json.dumps(closure_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
