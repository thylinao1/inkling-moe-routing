"""Part 0: Extract routing tensors on the locked 20-prompt parity suite for one backend (`vllm` or `eager`).

Decoupling vLLM NVFP4 (SM89+ h100-47/96/h200-141) from eager bf16 (60G+ a100-80/h100-96/h200-141)
lets both run on their optimal GPU tiers cleanly and be compared in float64 offline.
All prompts run strictly at batch_size=1.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
    torch.backends.cuda.enable_cudnn_sdp(False)

assert torch.cuda.is_available(), "CUDA is required for parity extraction"

from huggingface_hub import hf_hub_download

from inkling_moe.constants import MODEL_ID, NUM_VISITS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("vllm", "eager"), required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--out-npz", type=Path, required=True)
    parser.add_argument("--max-model-len", type=int, default=1024)
    args = parser.parse_args()
    args.out_npz.parent.mkdir(parents=True, exist_ok=True)

    prompts = json.loads(args.prompts.read_text())
    assert len(prompts) == 20, f"Expected 20 parity prompts, got {len(prompts)}"

    t0 = time.time()
    from interp_engine import load_model
    from interp_engine.address import Address
    from interp_engine.sync import sync_model

    gpu_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"[Parity-{args.backend}] GPU={gpu_name} cc={cc} vram={vram_gb:.1f}GB", flush=True)

    if args.backend == "vllm":
        assert cc >= (8, 9), f"vLLM NVFP4 requires SM89+, got {cc}"
        gpu_util = 0.96 if vram_gb < 40 else min(0.65, max(0.36, 30.0 / vram_gb))
        model = sync_model(
            load_model(
                MODEL_ID,
                backend="vllm",
                enforce_eager=True,
                max_model_len=args.max_model_len,
                gpu_memory_utilization=gpu_util,
            )
        )
    else:
        assert vram_gb >= 60, f"Eager bf16 dequantized Inkling-2-Mini needs >=60GB VRAM, got {vram_gb:.1f}GB"
        model = sync_model(
            load_model(
                MODEL_ID,
                backend="eager",
                device="cuda",
                dtype="bfloat16",
            )
        )

    if not getattr(model.tokenizer, "chat_template", None):
        ct_path = hf_hub_download(MODEL_ID, "chat_template.jinja")
        model.tokenizer.chat_template = Path(ct_path).read_text()

    points = []
    for v in range(NUM_VISITS):
        points.append(Address("router_logits", v))
        points.append(Address("expert_indices", v))
        points.append(Address("expert_weights", v))

    save_dict: dict[str, np.ndarray] = {}
    meta_rows = []
    for p in prompts:
        pid = p["id"]
        if p.get("use_chat"):
            rendered = model.tokenizer.apply_chat_template(
                [{"role": "user", "content": p["text"]}],
                tokenize=False,
                reasoning_effort="none",
            )
            toks = list(model.tokenizer(rendered, add_special_tokens=False)["input_ids"])
        else:
            toks = list(model.tokenizer(p["text"])["input_ids"])
        # Cap length to 256 tokens for crisp parity
        toks = toks[:256]
        cap = model.capture(toks, points)
        rl_all = np.stack([cap[Address("router_logits", v)].float().cpu().numpy() for v in range(NUM_VISITS)], axis=0).astype(np.float16)
        ei_all = np.stack([cap[Address("expert_indices", v)].long().cpu().numpy() for v in range(NUM_VISITS)], axis=0).astype(np.uint8)
        ew_all = np.stack([cap[Address("expert_weights", v)].float().cpu().numpy() for v in range(NUM_VISITS)], axis=0).astype(np.float16)

        assert np.isfinite(rl_all).all() and np.isfinite(ew_all).all(), f"Non-finite values for {pid}"
        save_dict[f"{pid}__rl"] = rl_all
        save_dict[f"{pid}__ei"] = ei_all
        save_dict[f"{pid}__ew"] = ew_all
        save_dict[f"{pid}__toks"] = np.asarray(toks, dtype=np.int32)
        meta_rows.append({"id": pid, "kind": p["kind"], "use_chat": bool(p.get("use_chat")), "n_tokens": len(toks)})
        print(f"[Parity-{args.backend}] {pid}: T={len(toks)}", flush=True)

    model.shutdown()
    gc.collect()
    torch.cuda.empty_cache()

    np.savez_compressed(args.out_npz, **save_dict)
    meta = {
        "backend": args.backend,
        "model_id": MODEL_ID,
        "gpu_name": gpu_name,
        "compute_capability": list(cc),
        "total_vram_gb": round(vram_gb, 2),
        "elapsed_sec": round(time.time() - t0, 2),
        "prompts": meta_rows,
    }
    meta_path = args.out_npz.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"[Parity-{args.backend}] DONE in {meta['elapsed_sec']}s -> {args.out_npz}", flush=True)


if __name__ == "__main__":
    main()
