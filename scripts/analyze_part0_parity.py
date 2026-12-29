"""Compare locked 20-prompt parity extracts: vLLM NVFP4 vs eager bf16 in float64."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from inkling_moe.constants import CORE_END, CORE_START, N_EXPERTS, NUM_VISITS, visit_metadata
from inkling_moe.metrics import (
    cosine_sim_rows,
    jsd_nats,
    shannon_entropy_nats,
    sigmoid_probs_f64,
    topk_jaccard_rows,
    topk_overlap_fraction,
)


def top1_by_weight(ei: np.ndarray, ew: np.ndarray) -> np.ndarray:
    """Return the highest-weight expert per token, invariant to top-k slot ordering.

    PyTorch eager MoE routing returns top-k indices unsorted (sorted=False), whereas
    vLLM sorts by selection score. Comparing ei[:, 0] directly across backends produces
    ~1/k (~0.125) false agreement; indexing by argmax(ew) is strictly order-invariant.
    """
    rows = np.arange(ei.shape[0])
    return ei[rows, np.argmax(ew, axis=-1)]


def aligned_weight_max_abs(ei_a: np.ndarray, ew_a: np.ndarray, ei_b: np.ndarray, ew_b: np.ndarray, n_experts: int) -> float:
    """Compute max |w_a - w_b| after scattering sparse top-k weights onto dense expert indices."""
    t_len = ei_a.shape[0]
    w_a = np.zeros((t_len, n_experts), dtype=np.float64)
    w_b = np.zeros((t_len, n_experts), dtype=np.float64)
    np.put_along_axis(w_a, ei_a, ew_a, axis=-1)
    np.put_along_axis(w_b, ei_b, ew_b, axis=-1)
    return float(np.max(np.abs(w_a - w_b)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vllm-npz", type=Path, required=True)
    parser.add_argument("--eager-npz", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--weights-npz", type=Path, default=None)
    args = parser.parse_args()

    v_data = np.load(args.vllm_npz)
    e_data = np.load(args.eager_npz)
    v_meta = json.loads(args.vllm_npz.with_suffix(".meta.json").read_text())
    e_meta = json.loads(args.eager_npz.with_suffix(".meta.json").read_text())

    weights_path = args.weights_npz or (args.vllm_npz.parent / "router_controller_weights.npz")
    gate_bias_by_visit: list[np.ndarray] | None = None
    if weights_path.exists():
        rc = np.load(weights_path)
        gate_bias_by_visit = [
            rc[f"gate_bias_L{visit_metadata(vis)['physical_layer']}"].astype(np.float64) for vis in range(NUM_VISITS)
        ]

    prompt_ids = [p["id"] for p in v_meta["prompts"]]
    assert prompt_ids == [p["id"] for p in e_meta["prompts"]], "Prompt ID mismatch between backends"

    per_visit = {
        "rl_cos": [[] for _ in range(NUM_VISITS)],
        "rl_max_abs": [[] for _ in range(NUM_VISITS)],
        "top8_jaccard": [[] for _ in range(NUM_VISITS)],
        "top8_overlap": [[] for _ in range(NUM_VISITS)],
        "top1_match": [[] for _ in range(NUM_VISITS)],
        "top1_sel_match": [[] for _ in range(NUM_VISITS)],
        "jsd_sig": [[] for _ in range(NUM_VISITS)],
        "entropy_diff": [[] for _ in range(NUM_VISITS)],
        "ew_max_abs": [[] for _ in range(NUM_VISITS)],
    }

    # Also compare headline cross-loop transition metrics (P1->P2 and P2->P3 Jaccard & cosine)
    loop_metric_vllm = {"p12_jacc": [], "p23_jacc": [], "p12_cos": [], "p23_cos": []}
    loop_metric_eager = {"p12_jacc": [], "p23_jacc": [], "p12_cos": [], "p23_cos": []}

    per_prompt_summary = []
    total_tokens = 0
    for pid in prompt_ids:
        tok_v = v_data[f"{pid}__toks"]
        tok_e = e_data[f"{pid}__toks"]
        assert np.array_equal(tok_v, tok_e), f"Token mismatch on {pid}"
        T = len(tok_v)
        total_tokens += T

        rl_v = v_data[f"{pid}__rl"].astype(np.float64)
        rl_e = e_data[f"{pid}__rl"].astype(np.float64)
        ei_v = v_data[f"{pid}__ei"].astype(np.int64)
        ei_e = e_data[f"{pid}__ei"].astype(np.int64)
        ew_v = v_data[f"{pid}__ew"].astype(np.float64)
        ew_e = e_data[f"{pid}__ew"].astype(np.float64)

        p_jacc = []
        p_cos = []
        for v in range(NUM_VISITS):
            cos = cosine_sim_rows(rl_v[v], rl_e[v])
            jacc = topk_jaccard_rows(ei_v[v], ei_e[v], N_EXPERTS)
            ovlp = topk_overlap_fraction(ei_v[v], ei_e[v], N_EXPERTS)
            t1 = (top1_by_weight(ei_v[v], ew_v[v]) == top1_by_weight(ei_e[v], ew_e[v])).astype(np.float64)
            pv = sigmoid_probs_f64(rl_v[v])
            pe = sigmoid_probs_f64(rl_e[v])
            jsd = jsd_nats(pv, pe)
            h_diff = shannon_entropy_nats(pv) - shannon_entropy_nats(pe)

            per_visit["rl_cos"][v].append(float(np.mean(cos)))
            per_visit["rl_max_abs"][v].append(float(np.max(np.abs(rl_v[v] - rl_e[v]))))
            per_visit["top8_jaccard"][v].append(float(np.mean(jacc)))
            per_visit["top8_overlap"][v].append(float(np.mean(ovlp)))
            per_visit["top1_match"][v].append(float(np.mean(t1)))
            if gate_bias_by_visit is not None:
                bias = gate_bias_by_visit[v]
                sel_v = 1.0 / (1.0 + np.exp(-np.clip(rl_v[v], -60.0, 60.0))) + bias
                sel_e = 1.0 / (1.0 + np.exp(-np.clip(rl_e[v], -60.0, 60.0))) + bias
                t1_sel = (np.argmax(sel_v, axis=-1) == np.argmax(sel_e, axis=-1)).astype(np.float64)
                per_visit["top1_sel_match"][v].append(float(np.mean(t1_sel)))
            per_visit["jsd_sig"][v].append(float(np.mean(jsd)))
            per_visit["entropy_diff"][v].append(float(np.mean(h_diff)))
            per_visit["ew_max_abs"][v].append(aligned_weight_max_abs(ei_v[v], ew_v[v], ei_e[v], ew_e[v], N_EXPERTS))
            p_jacc.append(float(np.mean(jacc)))
            p_cos.append(float(np.mean(cos)))

        # Headline cross-loop metric parity per prompt
        v_p12_j = np.mean([np.mean(topk_jaccard_rows(ei_v[L], ei_v[L + 12], N_EXPERTS)) for L in range(CORE_START, CORE_END)])
        v_p23_j = np.mean([np.mean(topk_jaccard_rows(ei_v[L + 12], ei_v[L + 24], N_EXPERTS)) for L in range(CORE_START, CORE_END)])
        e_p12_j = np.mean([np.mean(topk_jaccard_rows(ei_e[L], ei_e[L + 12], N_EXPERTS)) for L in range(CORE_START, CORE_END)])
        e_p23_j = np.mean([np.mean(topk_jaccard_rows(ei_e[L + 12], ei_e[L + 24], N_EXPERTS)) for L in range(CORE_START, CORE_END)])
        v_p12_c = np.mean([np.mean(cosine_sim_rows(rl_v[L], rl_v[L + 12])) for L in range(CORE_START, CORE_END)])
        v_p23_c = np.mean([np.mean(cosine_sim_rows(rl_v[L + 12], rl_v[L + 24])) for L in range(CORE_START, CORE_END)])
        e_p12_c = np.mean([np.mean(cosine_sim_rows(rl_e[L], rl_e[L + 12])) for L in range(CORE_START, CORE_END)])
        e_p23_c = np.mean([np.mean(cosine_sim_rows(rl_e[L + 12], rl_e[L + 24])) for L in range(CORE_START, CORE_END)])

        loop_metric_vllm["p12_jacc"].append(float(v_p12_j))
        loop_metric_vllm["p23_jacc"].append(float(v_p23_j))
        loop_metric_eager["p12_jacc"].append(float(e_p12_j))
        loop_metric_eager["p23_jacc"].append(float(e_p23_j))
        loop_metric_vllm["p12_cos"].append(float(v_p12_c))
        loop_metric_vllm["p23_cos"].append(float(v_p23_c))
        loop_metric_eager["p12_cos"].append(float(e_p12_c))
        loop_metric_eager["p23_cos"].append(float(e_p23_c))

        per_prompt_summary.append(
            {
                "id": pid,
                "n_tokens": T,
                "mean_48v_rl_cos": float(np.mean(p_cos)),
                "mean_48v_top8_jaccard": float(np.mean(p_jacc)),
            }
        )

    visit_rows = []
    for v in range(NUM_VISITS):
        visit_rows.append(
            {
                **visit_metadata(v),
                "rl_cos_mean": float(np.mean(per_visit["rl_cos"][v])),
                "rl_cos_min": float(np.min(per_visit["rl_cos"][v])),
                "top8_jaccard_mean": float(np.mean(per_visit["top8_jaccard"][v])),
                "top8_overlap_mean": float(np.mean(per_visit["top8_overlap"][v])),
                "top1_match_mean": float(np.mean(per_visit["top1_match"][v])),
                **(
                    {"top1_sel_match_mean": float(np.mean(per_visit["top1_sel_match"][v]))}
                    if gate_bias_by_visit is not None
                    else {}
                ),
                "jsd_sig_mean": float(np.mean(per_visit["jsd_sig"][v])),
                "entropy_diff_mean": float(np.mean(per_visit["entropy_diff"][v])),
                "rl_max_abs_mean": float(np.mean(per_visit["rl_max_abs"][v])),
                "ew_max_abs_mean": float(np.mean(per_visit["ew_max_abs"][v])),
            }
        )

    report = {
        "n_prompts": len(prompt_ids),
        "total_tokens": total_tokens,
        "vllm_gpu": v_meta["gpu_name"],
        "eager_gpu": e_meta["gpu_name"],
        "overall": {
            "mean_48v_rl_cos": float(np.mean([r["rl_cos_mean"] for r in visit_rows])),
            "min_visit_rl_cos": float(np.min([r["rl_cos_mean"] for r in visit_rows])),
            "mean_48v_top8_jaccard": float(np.mean([r["top8_jaccard_mean"] for r in visit_rows])),
            "mean_48v_top8_overlap": float(np.mean([r["top8_overlap_mean"] for r in visit_rows])),
            "mean_48v_top1_match": float(np.mean([r["top1_match_mean"] for r in visit_rows])),
            **(
                {"mean_48v_top1_sel_match": float(np.mean([r["top1_sel_match_mean"] for r in visit_rows]))}
                if gate_bias_by_visit is not None
                else {}
            ),
            "mean_48v_jsd_sig": float(np.mean([r["jsd_sig_mean"] for r in visit_rows])),
            "mean_48v_abs_entropy_diff": float(np.mean([abs(r["entropy_diff_mean"]) for r in visit_rows])),
        },
        "headline_loop_metric_sensitivity": {
            k: {
                "vllm_mean": float(np.mean(loop_metric_vllm[k])),
                "eager_mean": float(np.mean(loop_metric_eager[k])),
                "abs_diff": float(abs(np.mean(loop_metric_vllm[k]) - np.mean(loop_metric_eager[k]))),
                "max_prompt_abs_diff": float(np.max(np.abs(np.array(loop_metric_vllm[k]) - np.array(loop_metric_eager[k])))),
            }
            for k in loop_metric_vllm
        },
        "per_visit": visit_rows,
        "per_prompt": per_prompt_summary,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2))
    print(json.dumps(report["overall"], indent=2))
    print(json.dumps(report["headline_loop_metric_sensitivity"], indent=2))


if __name__ == "__main__":
    main()
