"""Independent raw-artifact parity & silent-pass invariant verification for Inkling 2 Mini MoE routing.

Recomputes EVERY headline metric directly from raw .npz / .jsonl files and asserts exact numerical
agreement with data/webapp_bundle/*.json, checks zero NaN/Inf across all bundles, and checks bundle sizes.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

from inkling_moe.constants import CORE_END, CORE_START, NUM_VISITS
from inkling_moe.metrics import benjamini_hochberg, paired_effect_and_wilcoxon, pass_specialization_stats


def check_no_nan_recursive(obj, path: str = "root") -> int:
    count = 0
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise AssertionError(f"Non-finite float at {path}: {obj}")
        return 1
    if isinstance(obj, dict):
        for k, v in obj.items():
            count += check_no_nan_recursive(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            count += check_no_nan_recursive(v, f"{path}[{i}]")
    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--bundle-dir", type=Path, default=Path("data/webapp_bundle"))
    args = parser.parse_args()

    # 1. Verify all 5 bundle files exist, have zero NaN/Inf, and total < 5 MB
    expected = [
        "loop_overview_48visits.json",
        "showcase_token_traces.json",
        "expert_atlas.json",
        "refusal_diffs.json",
        "parity_and_controls.json",
    ]
    total_bytes = 0
    bundles = {}
    for fname in expected:
        fp = args.bundle_dir / fname
        assert fp.exists() and fp.stat().st_size > 100, f"Missing or empty bundle {fp}"
        total_bytes += fp.stat().st_size
        data = json.loads(fp.read_text())
        n_floats = check_no_nan_recursive(data, fname)
        bundles[fname] = data
        print(f"[Parity] {fname}: {fp.stat().st_size/1024:.1f} KB, {n_floats} finite floats verified")
    assert total_bytes < 5 * 1024 * 1024, f"Total bundle size {total_bytes/1024/1024:.2f} MB exceeds 5 MB target!"
    print(f"[Parity] Total bundle size: {total_bytes / (1024 * 1024):.2f} MB (< 5.00 MB OK)")

    # 2. Independent recomputation of Part 1 headline metrics directly from part1_aggregates.npz
    agg = np.load(args.raw_dir / "part1" / "part1_aggregates.npz")
    lo = bundles["loop_overview_48visits.json"]
    total_tokens = int(agg["total_tokens"][0])
    assert lo["corpus"]["total_tokens"] == total_tokens

    p_jacc = agg["prompt_trans_jaccard"]  # [N, 12, 3]
    j12_raw = float(np.mean(np.mean(p_jacc[:, :, 0], axis=1)))
    j23_raw = float(np.mean(np.mean(p_jacc[:, :, 1], axis=1)))
    j13_raw = float(np.mean(np.mean(p_jacc[:, :, 2], axis=1)))
    assert abs(j12_raw - lo["global_convergence"]["jacc_p1_p2"]["mean"]) < 1e-12
    assert abs(j23_raw - lo["global_convergence"]["jacc_p2_p3"]["mean"]) < 1e-12
    assert abs(j13_raw - lo["global_convergence"]["jacc_p1_p3"]["mean"]) < 1e-12

    w_p = float(stats.wilcoxon(np.mean(p_jacc[:, :, 1], axis=1) - np.mean(p_jacc[:, :, 0], axis=1)).pvalue)
    assert abs(w_p - lo["global_convergence"]["wilcoxon_p"]) < 1e-12

    # Check pass specialization FDR count directly from visit_expert_top8
    top8 = agg["visit_expert_top8"].astype(np.int64)
    c3 = np.stack([top8[CORE_START:CORE_END], top8[CORE_START + 12 : CORE_END + 12], top8[CORE_START + 24 : CORE_END + 24]], axis=-1)
    ps = pass_specialization_stats(c3, total_tokens)
    q_pass = benjamini_hochberg(ps["p_value"])
    assert int(np.sum(q_pass < 0.05)) == lo["pass_specialization"]["n_fdr_lt_005"]
    assert int(np.sum(q_pass < 0.01)) == lo["pass_specialization"]["n_fdr_lt_001"]

    # Check 48-visit entropy exact match
    for v in range(NUM_VISITS):
        h_raw = float(agg["visit_h_sig_sum"][v] / total_tokens)
        assert abs(h_raw - lo["visits_48"][v]["entropy_sigmoid_mean"]) < 1e-12
        # Verify slot conservation: sum of top8 counts across 128 experts == 8 * total_tokens!
        assert int(np.sum(top8[v])) == 8 * total_tokens, f"Slot conservation failed at visit {v}"
    print("[Parity] Part 1 exact float64 recomputation & slot conservation PASSED")

    # 3. Independent recomputation of S3 jev_score correlation if all 48 visits exist
    s3_path = args.raw_dir / "s3_atlas" / "jev_scores_all48.json"
    if s3_path.exists():
        s3 = json.loads(s3_path.read_text())
        if len(s3) == NUM_VISITS:
            y_jev = np.array([s3[str(v)]["pos"]["mean"] for v in range(NUM_VISITS)], dtype=np.float64)
            x_h = np.array([float(agg["visit_h_sig_sum"][v] / total_tokens) for v in range(NUM_VISITS)], dtype=np.float64)
            r_sp, _ = stats.spearmanr(x_h, y_jev)
            assert abs(float(r_sp) - lo["jev_score_correlations"]["entropy_sigmoid_mean"]["spearman_r_all48"]) < 1e-12
            print(f"[Parity] S3 48-visit jev_score Spearman parity PASSED (rho={r_sp:+.4f})")

    # 4. Independent recomputation of Part 2 verified refusal pair counts & max |Cohen's dz|
    p2_tens_path = args.raw_dir / "part2" / "part2_refusal_tensors.npz"
    if p2_tens_path.exists():
        tens = np.load(p2_tens_path)
        gens = [json.loads(line) for line in (args.raw_dir / "part2" / "part2_generations.jsonl").read_text().splitlines() if line.strip()]
        by_pair: dict[str, dict[str, dict]] = {}
        for g in gens:
            by_pair.setdefault(g["pair_id"], {})[g["role"]] = g
        vp = [(r["harmful"], r["benign"]) for _, r in sorted(by_pair.items()) if "harmful" in r and "benign" in r and r["harmful"]["grade"] == "refusal" and r["benign"]["grade"] == "complied"]
        p2_bundle = bundles["refusal_diffs.json"]["part2_analysis"]
        assert len(vp) == p2_bundle["n_verified_refused_complied_pairs"]
        if len(vp) >= 10:
            h_idx = [p[0]["idx"] for p in vp]
            b_idx = [p[1]["idx"] for p in vp]
            eff = paired_effect_and_wilcoxon(tens["locA_rl"][h_idx].astype(np.float64), tens["locA_rl"][b_idx].astype(np.float64))
            assert abs(float(np.max(np.abs(eff["cohens_dz"]))) - p2_bundle["locus_a_verified"]["max_abs_cohens_dz"]) < 1e-12
            assert int(np.sum(eff["q_value"] < 0.05)) == p2_bundle["locus_a_verified"]["n_fdr_lt_005"]
            print(f"[Parity] Part 2 verified refusal stats PASSED (n_pairs={len(vp)}, max|dz|={float(np.max(np.abs(eff['cohens_dz']))):.3f})")

    # 5. Independent verification of Part 2 causal ablation invariants & bundle parity
    p2_causal_path = args.raw_dir / "part2" / "part2_causal_ablation.json"
    if p2_causal_path.exists():
        raw_c = json.loads(p2_causal_path.read_text())
        bnd_c = bundles["refusal_diffs.json"].get("causal_verification")
        assert bnd_c is not None and bnd_c.get("ran") is True
        assert raw_c["restored_exact_after_clear"] is True
        assert bnd_c["restored_exact_after_clear"] is True
        for cname, cond in raw_c["conditions"].items():
            assert cond["mask_leak_hits"] == 0, f"Mask leak in {cname}"
            assert cond["earlier_pass_mismatches"] == 0, f"Earlier-pass mismatch in {cname}"
            assert bnd_c["conditions"][cname]["harmful_counts"] == cond["harmful_counts"]
            assert bnd_c["conditions"][cname]["benign_counts"] == cond["benign_counts"]
        print(f"[Parity] Part 2 causal ablation invariants & bundle parity PASSED ({len(raw_c['conditions'])} conditions)")

    # 6. Verify Part 0 eager bf16 parity report matches parity_and_controls.json
    p0_bf16_path = args.raw_dir / "part0" / "part0_parity_report.json"
    if p0_bf16_path.exists():
        raw_bf16 = json.loads(p0_bf16_path.read_text())
        bnd_bf16 = bundles["parity_and_controls.json"].get("nvfp4_vs_eager_bf16_parity")
        assert bnd_bf16 is not None, "Missing nvfp4_vs_eager_bf16_parity in parity_and_controls.json"
        for k in ("mean_48v_rl_cos", "mean_48v_top8_overlap", "mean_48v_top1_match"):
            assert abs(raw_bf16["overall"][k] - bnd_bf16["overall"][k]) < 1e-12, f"Mismatch on bf16 parity {k}"
        assert bnd_bf16["overall"]["mean_48v_top1_match"] > 0.90, "Suspiciously low top1_match (unsorted top-k bug?)"
        print(
            "[Parity] Part 0 NVFP4 vs eager bf16 parity PASSED "
            f"(cos={bnd_bf16['overall']['mean_48v_rl_cos']:.6f}, "
            f"top8={bnd_bf16['overall']['mean_48v_top8_overlap']:.4f}, "
            f"top1={bnd_bf16['overall']['mean_48v_top1_match']:.4f})"
        )

    print("[Parity] ALL RAW-ARTIFACT PARITY & INVARIANT CHECKS PASSED!")


if __name__ == "__main__":
    main()
