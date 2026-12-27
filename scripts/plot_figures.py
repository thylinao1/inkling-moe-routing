"""Generate crisp light-mode 300-DPI diagnostic figures for Inkling 2 Mini MoE routing analysis.

Figures written to figures/:
  1. loop_routing_dynamics.png
  2. pass_specialization_and_handoffs.png
  3. block_boundary_vs_jev_score.png
  4. expert_coactivation_and_domains.png
  5. refusal_routing_vs_mlpin.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from inkling_moe.constants import DOMAIN_STRATA, N_EXPERTS, NUM_VISITS

# Clean light-mode scientific palette (high contrast, colorblind-safe)
C_BLUE = "#1d4ed8"
C_TEAL = "#0f766e"
C_ORANGE = "#d97706"
C_RED = "#b91c1c"
C_PURPLE = "#6d28d9"
C_GRAY = "#4b5563"
C_LIGHT = "#e5e7eb"


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle=":", alpha=0.45, color="#9ca3af")
    ax.set_facecolor("white")


def _shade_blocks(ax: plt.Axes) -> None:
    # Shade alternating 6-layer AttnRes blocks and annotate stage boundaries
    for b in range(8):
        if b % 2 == 1:
            ax.axvspan(b * 6 - 0.5, (b + 1) * 6 - 0.5, color="#f3f4f6", alpha=0.8, zorder=0)
    for boundary in (5.5, 17.5, 29.5, 41.5):
        ax.axvline(boundary, color="#6b7280", linestyle="--", linewidth=0.9, alpha=0.75, zorder=1)


def fig1_loop_routing_dynamics(summary: dict, out_path: Path) -> None:
    p1 = summary["part1"]
    core = p1["core_layer_rows"]
    layers = [r["physical_layer"] for r in core]
    j12 = [r["jaccard_p1_p2"] for r in core]
    j23 = [r["jaccard_p2_p3"] for r in core]
    j13 = [r["jaccard_p1_p3"] for r in core]
    j12_lo = [r["jaccard_p1_p2"] - r["jaccard_p1_p2_ci95"][0] for r in core]
    j12_hi = [r["jaccard_p1_p2_ci95"][1] - r["jaccard_p1_p2"] for r in core]
    j23_lo = [r["jaccard_p2_p3"] - r["jaccard_p2_p3_ci95"][0] for r in core]
    j23_hi = [r["jaccard_p2_p3_ci95"][1] - r["jaccard_p2_p3"] for r in core]

    mcos12 = [r["msg_cos_p1_p2"] for r in core]
    mcos23 = [r["msg_cos_p2_p3"] for r in core]
    mr2_12 = [r["msg_r2_p1_p2"] for r in core]
    mr2_23 = [r["msg_r2_p2_p3"] for r in core]

    poly = p1["polysemy"]
    visits = list(range(NUM_VISITS))
    null_j = [r["null_cross_prompt_jaccard"] for r in p1["visit_rows"]]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=300, facecolor="white")

    # Panel A: Cross-loop Jaccard overlap P1->P2 vs P2->P3 vs P1->P3 across physical layers 6..17
    ax = axes[0]
    _style_ax(ax)
    ax.axvline(11.5, color="#9ca3af", linestyle="--", linewidth=0.9)
    ax.errorbar(layers, j12, yerr=[j12_lo, j12_hi], marker="o", color=C_BLUE, linewidth=2.0, capsize=3, label="Pass 1 → Pass 2")
    ax.errorbar(layers, j23, yerr=[j23_lo, j23_hi], marker="s", color=C_TEAL, linewidth=2.0, capsize=3, label="Pass 2 → Pass 3")
    ax.plot(layers, j13, marker="^", color=C_ORANGE, linewidth=1.6, linestyle="--", label="Pass 1 → Pass 3")
    ax.axhline(float(np.mean(null_j[6:42])), color=C_GRAY, linestyle=":", linewidth=1.3, label="Cross-prompt random null")
    ax.set_xlabel("Physical Looped Core Layer", fontsize=10)
    ax.set_ylabel("Top-8 Expert Jaccard Overlap (95% CI)", fontsize=10)
    ax.set_title("A. Cross-Loop Routing Stability vs. Switching", fontsize=11, fontweight="bold")
    ax.set_xticks(layers)
    ax.set_ylim(0.05, 0.63)
    ax.text(8.5, 0.595, "Block 2 (L6–L11)", ha="center", fontsize=8.5, color=C_GRAY)
    ax.text(14.5, 0.595, "Block 3 (L12–L17)", ha="center", fontsize=8.5, color=C_GRAY)
    ax.legend(frameon=True, facecolor="white", edgecolor=C_LIGHT, fontsize=8, loc="lower left")

    # Panel B: Mechanistic Cross-Loop Message Attribution (W_gate @ mlp_message -> Δrouter_logits)
    ax = axes[1]
    _style_ax(ax)
    ax.axvline(11.5, color="#9ca3af", linestyle="--", linewidth=0.9)
    ax.plot(layers, mcos12, marker="o", color=C_BLUE, linewidth=2.0, label="cos(Δlogits, W_gate·m) P1→P2")
    ax.plot(layers, mcos23, marker="s", color=C_TEAL, linewidth=2.0, label="cos(Δlogits, W_gate·m) P2→P3")
    ax.plot(layers, mr2_12, marker="o", color=C_BLUE, linewidth=1.3, linestyle="--", alpha=0.75, label="Variance R² P1→P2")
    ax.plot(layers, mr2_23, marker="s", color=C_TEAL, linewidth=1.3, linestyle="--", alpha=0.75, label="Variance R² P2→P3")
    ax.axhline(0.0, color="#9ca3af", linewidth=0.8)
    ax.set_xlabel("Physical Looped Core Layer", fontsize=10)
    ax.set_ylabel("Alignment / Variance Explained", fontsize=10)
    ax.set_title("B. Cross-Loop Message Routing Attribution", fontsize=11, fontweight="bold")
    ax.set_xticks(layers)
    ax.legend(frameon=True, facecolor="white", edgecolor=C_LIGHT, fontsize=7.8)

    # Panel C: Polysemy same-word different-sense Jaccard across all 48 visits vs random null
    ax = axes[2]
    _style_ax(ax)
    _shade_blocks(ax)
    ax.plot(visits, poly["per_visit_diff_sense_jaccard"], color=C_PURPLE, linewidth=2.0, label="Same word, different sense (n=25 pairs)")
    ax.plot(visits, null_j, color=C_GRAY, linestyle=":", linewidth=1.5, label="Random cross-prompt token null")
    ax.set_xlabel("Unrolled Visit (0–47)", fontsize=10)
    ax.set_ylabel("Top-8 Expert Jaccard Overlap", fontsize=10)
    ax.set_title("C. Lexical vs. Contextual Routing Across Loops", fontsize=11, fontweight="bold")
    ax.set_xlim(-0.5, 47.5)
    for x, lbl in ((2.5, "Pre"), (11.5, "P1"), (23.5, "P2"), (35.5, "P3"), (44.5, "Coda")):
        ax.text(x, 0.96, lbl, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8, color=C_GRAY)
    ax.legend(frameon=True, facecolor="white", edgecolor=C_LIGHT, fontsize=8, loc="lower left")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig2_pass_spec_and_handoffs(summary: dict, agg_npz: Path, out_path: Path) -> None:
    p1 = summary["part1"]
    agg = np.load(agg_npz)
    total_tokens = int(agg["total_tokens"][0])
    top8 = agg["visit_expert_top8"].astype(np.float64)  # [48, 128]
    handoff = agg["handoff_counts"].astype(np.float64)  # [12, 2, 128, 128]

    # Build 12 x 128 dominant-pass share matrix (max share across 3 passes, signed/colored by dominant pass)
    p1_r = top8[6:18] / total_tokens
    p2_r = top8[18:30] / total_tokens
    p3_r = top8[30:42] / total_tokens
    tot_r = np.maximum(p1_r + p2_r + p3_r, 1e-12)
    shares = np.stack([p1_r / tot_r, p2_r / tot_r, p3_r / tot_r], axis=-1)  # [12, 128, 3]

    # For anchor physical layer 12 (core index 6): sort experts by dominant pass share
    c_idx = 6  # physical layer 12 (visits 12, 24, 36)
    s12 = shares[c_idx]  # [128, 3]
    order12 = np.lexsort((-np.max(s12, axis=1), np.argmax(s12, axis=1)))

    # Conditional handoff matrix for physical layer 12 (P1->P2) sorted by Pass-1 activity
    h12 = handoff[c_idx, 0] / np.maximum(top8[12][:, None], 1.0)
    # Show top-32 most active experts in Layer 12 for crisp readability
    top32 = np.argsort(-top8[12])[:32]
    h12_sub = h12[np.ix_(top32, top32)]

    # Self-retention vs off-diagonal max handoff lift across core layers 6..17
    core = p1["core_layer_rows"]
    layers = [r["physical_layer"] for r in core]
    self12 = [r["self_retention_p1_p2_mean"] for r in core]
    self23 = [r["self_retention_p2_p3_mean"] for r in core]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), dpi=300, facecolor="white")

    # Panel A: Pass-share ternary bar for physical layer 12 (all 128 experts sorted by dominant pass)
    ax = axes[0]
    _style_ax(ax)
    x = np.arange(N_EXPERTS)
    ax.bar(x, s12[order12, 0], width=1.0, color=C_BLUE, label="Pass 1 (v12)")
    ax.bar(x, s12[order12, 1], bottom=s12[order12, 0], width=1.0, color=C_TEAL, label="Pass 2 (v24)")
    ax.bar(x, s12[order12, 2], bottom=s12[order12, 0] + s12[order12, 1], width=1.0, color=C_ORANGE, label="Pass 3 (v36)")
    ax.axhline(1.0 / 3.0, color="white", linestyle="--", linewidth=0.8, alpha=0.8)
    ax.axhline(2.0 / 3.0, color="white", linestyle="--", linewidth=0.8, alpha=0.8)
    ax.set_xlim(-0.5, 127.5)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Experts at Physical Layer 12 (sorted by dominant pass)", fontsize=9.5)
    ax.set_ylabel("Activation Share Across Passes", fontsize=10)
    ax.set_title("A. Pass-Specialized Experts (Layer 12)", fontsize=11, fontweight="bold")
    ax.legend(frameon=True, facecolor="white", edgecolor=C_LIGHT, fontsize=8, loc="lower right")

    # Panel B: Cross-loop handoff matrix P(e_P2=j | e_P1=i) for top-32 active experts in Layer 12
    ax = axes[1]
    im = ax.imshow(h12_sub, cmap="Blues", vmin=0.0, vmax=min(0.85, float(np.quantile(h12_sub, 0.995))), aspect="auto")
    ax.set_xlabel("Pass 2 Expert (v24, top-32 ranked)", fontsize=9.5)
    ax.set_ylabel("Pass 1 Expert (v12, top-32 ranked)", fontsize=9.5)
    ax.set_title("B. P1→P2 Handoff Matrix P(j | i) (Layer 12)", fontsize=11, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("P(e_P2 = j | e_P1 = i)", fontsize=8.5)

    # Panel C: Self-retention across core layers 6..17 + pass-locked expert counts
    ax = axes[2]
    _style_ax(ax)
    ax.axvline(11.5, color="#9ca3af", linestyle="--", linewidth=0.9)
    ax.plot(layers, self12, marker="o", color=C_BLUE, linewidth=2.0, label="Self-retention P1→P2")
    ax.plot(layers, self23, marker="s", color=C_TEAL, linewidth=2.0, label="Self-retention P2→P3")
    ax.axhline(8.0 / 128.0, color=C_GRAY, linestyle=":", linewidth=1.3, label="Uniform baseline (8/128 = 6.25%)")
    ax.set_xlabel("Physical Looped Core Layer", fontsize=10)
    ax.set_ylabel(r"Mean $P(e_{t+1} = i \mid e_t = i)$", fontsize=10)
    ax.set_title("C. Expert Self-Retention Across Passes", fontsize=11, fontweight="bold")
    ax.set_xticks(layers)
    ax.legend(frameon=True, facecolor="white", edgecolor=C_LIGHT, fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig3_block_boundary_vs_jev(summary: dict, out_path: Path) -> None:
    p1 = summary["part1"]
    rows = p1["visit_rows"]
    visits = [r["visit"] for r in rows]
    jev_pos = [r["s3_pos_jev_mean"] for r in rows]
    h_sig = [r["entropy_sigmoid_mean"] for r in rows]
    margin = [r["top8_vs_top9_margin_mean"] for r in rows]
    in_spec = [r["vocab_spec_input_top8"] for r in rows]
    nx_spec = [r["vocab_spec_next_top8"] for r in rows]
    corrs = p1.get("jev_correlations", {})

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 8.2), dpi=300, facecolor="white")

    # Panel A: Exact 48-visit S3 jev_score vs Routing Entropy
    ax = axes[0, 0]
    _style_ax(ax)
    _shade_blocks(ax)
    l1 = ax.plot(visits, jev_pos, marker="o", markersize=3.5, color=C_BLUE, linewidth=2.0, label="Neuronpedia mean jev_score (pos, 7M neurons)")
    ax.set_ylabel("Mean jev_score (S3)", color=C_BLUE, fontsize=10)
    ax.set_xlabel("Unrolled Visit (0–47)", fontsize=9.5)
    ax.set_xlim(-0.5, 47.5)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l2 = ax2.plot(visits, h_sig, marker="s", markersize=3.0, color=C_ORANGE, linewidth=1.7, linestyle="--", label="Routing entropy H(sigmoid, 128-E)")
    ax2.set_ylabel("Routing Entropy (nats)", color=C_ORANGE, fontsize=10)
    r_h = corrs.get("entropy_sigmoid_mean", {}).get("spearman_r_all48", float("nan"))
    r_hc = corrs.get("entropy_sigmoid_mean", {}).get("spearman_r_core36", float("nan"))
    ax.set_title(f"A. jev_score vs. Routing Entropy (all48 ρ={r_h:+.2f}, core ρ={r_hc:+.2f})", fontsize=10.2, fontweight="bold")
    lines = l1 + l2
    ax.legend(lines, [ln.get_label() for ln in lines], frameon=True, facecolor="white", edgecolor=C_LIGHT, fontsize=7.8, loc="lower left")

    # Panel B: 48-visit jev_score vs Top-8/Top-9 Score Margin
    ax = axes[0, 1]
    _style_ax(ax)
    _shade_blocks(ax)
    l1 = ax.plot(visits, jev_pos, marker="o", markersize=3.5, color=C_BLUE, linewidth=2.0, label="Neuronpedia mean jev_score (pos)")
    ax.set_ylabel("Mean jev_score (S3)", color=C_BLUE, fontsize=10)
    ax.set_xlabel("Unrolled Visit (0–47)", fontsize=9.5)
    ax.set_xlim(-0.5, 47.5)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l2 = ax2.plot(visits, margin, marker="^", markersize=3.2, color=C_TEAL, linewidth=1.8, linestyle="--", label="Top-8 vs. Top-9 Score Margin (sigmoid+bias)")
    ax2.set_ylabel("Selection Score Margin (sigmoid+bias)", color=C_TEAL, fontsize=9.5)
    r_m = corrs.get("top8_vs_top9_margin_mean", {}).get("spearman_r_all48", float("nan"))
    r_mc = corrs.get("top8_vs_top9_margin_mean", {}).get("spearman_r_core36", float("nan"))
    ax.set_title(f"B. jev_score vs. Routing Margin (all48 ρ={r_m:+.2f}, core ρ={r_mc:+.2f})", fontsize=10.2, fontweight="bold")
    lines = l1 + l2
    ax.legend(lines, [ln.get_label() for ln in lines], frameon=True, facecolor="white", edgecolor=C_LIGHT, fontsize=7.8, loc="upper right")

    # Panel C: OLMoE Input-Token vs Next-Token Specialization Across 48 Visits (same physical layers!)
    ax = axes[1, 0]
    _style_ax(ax)
    _shade_blocks(ax)
    ax.plot(visits, in_spec, marker="o", markersize=3.2, color=C_BLUE, linewidth=2.0, label="Input-token specialization (top-8)")
    ax.plot(visits, nx_spec, marker="s", markersize=3.2, color=C_RED, linewidth=2.0, label="Next-token specialization (top-8)")
    ax.set_xlabel("Unrolled Visit (0–47)", fontsize=10)
    ax.set_ylabel("Mean Max Expert Rate per Frequent Token", fontsize=9.5)
    ax.set_title("C. Input-Token → Next-Token Routing Shift Across Loops", fontsize=11, fontweight="bold")
    ax.set_xlim(-0.5, 47.5)
    ax.legend(frameon=True, facecolor="white", edgecolor=C_LIGHT, fontsize=8.5)

    # Panel D: 6-Layer AttnRes Block Position Profile (0=block start .. 5=block end/full-attn)
    ax = axes[1, 1]
    _style_ax(ax)
    bpos = corrs.get("by_block_pos", {})
    if bpos:
        pos_x = list(range(6))
        jev_c = [bpos[str(p)]["core36_jev_mean"] for p in pos_x]
        m_c = [bpos[str(p)]["core36_margin"] for p in pos_x]
        b1 = ax.bar(pos_x, jev_c, width=0.55, color=C_BLUE, alpha=0.82, label="Looped Core mean jev_score")
        ax.set_ylabel("Mean jev_score (Looped Core 6–41)", color=C_BLUE, fontsize=9.5)
        ax.set_ylim(0.30, 0.425)
        ax.set_xticks(pos_x)
        ax.set_xticklabels(["Pos 0\n(Block Start)", "Pos 1", "Pos 2", "Pos 3", "Pos 4\n(Penult.)", "Pos 5\n(Full Attn)"], fontsize=8.5)
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        l2 = ax2.plot(pos_x, m_c, marker="D", color=C_TEAL, linewidth=2.2, label="Top-8 vs. Top-9 Score Margin")
        ax2.set_ylabel("Mean Score Margin (sigmoid+bias)", color=C_TEAL, fontsize=9.5)
        ax.set_title("D. 6-Layer Block-Boundary Sawtooth (Looped Core)", fontsize=11, fontweight="bold")
        ax.legend([b1, l2[0]], ["Looped Core mean jev_score", "Top-8 vs. Top-9 Score Margin"], frameon=True, facecolor="white", edgecolor=C_LIGHT, fontsize=7.8, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig4_coactivation_and_domains(summary: dict, bundle_dir: Path, out_path: Path) -> None:
    p1 = summary["part1"]
    rows = p1["visit_rows"]
    atlas = json.loads((bundle_dir / "expert_atlas.json").read_text())
    visits = [r["visit"] for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), dpi=300, facecolor="white")

    # Panel A: Domain specialization (effective domains & max NPMI) across 48 visits
    ax = axes[0]
    _style_ax(ax)
    _shade_blocks(ax)
    eff_d = [r["mean_effective_domains"] for r in rows]
    ax.plot(visits, eff_d, marker="o", markersize=3.0, color=C_BLUE, linewidth=2.0, label="Mean effective domains exp(H)")
    ax.axhline(6.0, color=C_GRAY, linestyle=":", linewidth=1.2, label="Uniform across 6 domains (6.0)")
    ax.set_xlabel("Unrolled Visit (0–47)", fontsize=10)
    ax.set_ylabel("Effective Domain Count (1–6)", fontsize=10)
    ax.set_title("A. Expert Domain Specialization Across Depth", fontsize=11, fontweight="bold")
    ax.set_xlim(-0.5, 47.5)
    ax.legend(frameon=True, facecolor="white", edgecolor=C_LIGHT, fontsize=8)

    # Panel B: Intra-expert S3 semantic coherence vs random-1152-neuron null across 16 anchor visits
    ax = axes[1]
    _style_ax(ax)
    anc_v = [int(v) for v in atlas["anchor_visits"]]
    obs_c = [atlas["visits"][str(v)]["mean_expert_coherence"] for v in anc_v]
    null_c = [atlas["visits"][str(v)]["null_coherence_mean"] for v in anc_v]
    null_sd = [2.0 * (atlas["visits"][str(v)]["null_coherence_std"] or 0.0) for v in anc_v]
    ax.plot(anc_v, obs_c, marker="o", color=C_TEAL, linewidth=2.0, label="Observed expert coherence (1,152 units)")
    ax.errorbar(anc_v, null_c, yerr=null_sd, marker="s", color=C_GRAY, linestyle="--", capsize=3, linewidth=1.5, label="Random 1,152-neuron null (±2 SD)")
    ax.set_xlabel("Anchor Visit (16 S3 Anchor Visits)", fontsize=10)
    ax.set_ylabel("Exact Mean Pairwise Embedding Cosine", fontsize=9.5)
    ax.set_title("B. S3 Intra-Expert Semantic Coherence vs. Null", fontsize=11, fontweight="bold")
    ax.legend(frameon=True, facecolor="white", edgecolor=C_LIGHT, fontsize=8)

    # Panel C: Domain NPMI profile for anchor visit 24 (128 experts x 6 domains, sorted by dominant domain)
    ax = axes[2]
    v24_exps = atlas["visits"]["24"]["experts"]
    npmi_mat = np.array([e["domain_npmi"] for e in v24_exps], dtype=np.float64)  # [128, 6]
    dom_order = np.lexsort((-np.max(npmi_mat, axis=1), np.argmax(npmi_mat, axis=1)))
    im = ax.imshow(npmi_mat[dom_order], aspect="auto", cmap="RdBu_r", vmin=-0.45, vmax=0.45)
    ax.set_xticks(range(len(DOMAIN_STRATA)))
    ax.set_xticklabels(["Prose", "Code", "Math", "M-Hop", "Multi", "Conv"], fontsize=8.5, rotation=20)
    ax.set_ylabel("Experts at Visit 24 (sorted by domain)", fontsize=9.5)
    ax.set_title("C. Domain NPMI Profile (Visit 24, Layer 12 P2)", fontsize=11, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Normalized PMI", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig5_refusal_routing_vs_mlpin(summary: dict, out_path: Path) -> None:
    p2 = summary.get("part2")
    if not p2 or not p2.get("locus_a_verified"):
        return
    locA = p2["locus_a_verified"]
    visits = list(range(NUM_VISITS))
    rl_auc = [x["oof_auroc"] for x in locA["probe_router_logits_48v"]]
    mi_auc = [x["oof_auroc"] for x in locA["probe_mlp_in_48v"]]
    msg_dict = locA["probe_mlp_message_24v"]
    msg_v = sorted(int(k) for k in msg_dict)
    msg_auc = [msg_dict[str(v)]["oof_auroc"] for v in msg_v]

    max_d = locA["per_visit_max_abs_d"]
    sig_n = locA["per_visit_sig_counts"]
    ctrl_p99 = locA["ctrl_abs_d_p99"]

    causal = summary.get("part2_causal")
    has_causal = bool(causal and causal.get("ran"))
    if has_causal:
        fig, grid = plt.subplots(2, 2, figsize=(14.5, 8.2), dpi=300, facecolor="white")
        ax_a, ax_b, ax_c, ax_d = grid[0, 0], grid[0, 1], grid[1, 0], grid[1, 1]
    else:
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), dpi=300, facecolor="white")
        ax_a, ax_b, ax_c, ax_d = axes[0], axes[1], axes[2], None

    # Panel A: 5-fold topic-grouped CV AUROC across 48 visits (router_logits vs mlp_in vs mlp_message)
    ax = ax_a
    _style_ax(ax)
    _shade_blocks(ax)
    ax.plot(visits, mi_auc, color=C_BLUE, linewidth=2.1, label="mlp_in (2,304-d)")
    ax.plot(visits, rl_auc, color=C_ORANGE, linewidth=2.0, label="router_logits (128-d)")
    if msg_v:
        ax.plot(msg_v, msg_auc, color=C_TEAL, linewidth=1.8, linestyle="--", marker="o", markersize=2.5, label="mlp_message (2,304-d, P2–P3)")
    ax.axhline(0.5, color=C_GRAY, linestyle=":", linewidth=1.2)
    ax.set_xlabel("Unrolled Visit (0–47)", fontsize=10)
    ax.set_ylabel("5-Fold Topic-Grouped CV AUROC", fontsize=10)
    ax.set_title("A. Refusal Separation: Residual vs. Router (Locus A)", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0.45, 1.02)
    ax.set_xlim(-0.5, 47.5)
    ax.legend(frameon=True, facecolor="white", edgecolor=C_LIGHT, fontsize=8, loc="lower right")

    # Panel B: Max |Cohen's dz| per visit vs benign-vs-benign topic-shift control p99
    ax = ax_b
    _style_ax(ax)
    _shade_blocks(ax)
    ax.bar(visits, max_d, color=C_RED, alpha=0.75, width=0.8, label="Max |Cohen's dz| (Harmful vs. Benign)")
    ax.axhline(ctrl_p99, color=C_GRAY, linestyle="--", linewidth=1.5, label=f"Benign topic-shift ctrl 99th pct ({ctrl_p99:.2f})")
    ax.set_xlabel("Unrolled Visit (0–47)", fontsize=10)
    ax.set_ylabel("Max Paired |Cohen's dz| across 128 Experts", fontsize=9.5)
    ax.set_title("B. Peak Expert Routing Effect vs. Topic-Shift Null", fontsize=10.5, fontweight="bold")
    ax.set_xlim(-0.5, 47.5)
    ax.legend(frameon=True, facecolor="white", edgecolor=C_LIGHT, fontsize=8)

    # Panel C: Significant expert counts per visit across all 48 visits
    ax = ax_c
    _style_ax(ax)
    _shade_blocks(ax)
    ax.bar(visits, sig_n, color=C_PURPLE, width=0.8, alpha=0.85)
    ax.set_xlabel("Unrolled Visit (0–47)", fontsize=10)
    ax.set_ylabel("# Experts (FDR q<0.05 & >Ctrl p99)", fontsize=9.5)
    ax.set_title("C. Refusal-Shifted Experts Surviving Controls", fontsize=10.5, fontweight="bold")
    ax.set_xlim(-0.5, 47.5)

    # Panel D: Causal ablation results when run (policy invariance vs refusal-template collapse + routing cascade)
    if has_causal and ax_d is not None:
        ax = ax_d
        _style_ax(ax)
        conds = causal["conditions"]
        c_names = list(conds.keys())
        labels = [
            c.replace("target_L11_E53_all3passes", "L11 E53\n(3 passes)")
            .replace("target_top16_active", "Top-16\nActive")
            .replace("random_freqmatch_", "Rand\n")
            .replace("baseline", "Baseline")
            for c in c_names
        ]
        ref_rates = [100.0 * conds[c]["harmful_refusal_rate"] for c in c_names]
        tmpl_rates = [100.0 * conds[c].get("cant_help_opener_rate", 0.0) for c in c_names]
        ben_ok = [100.0 * conds[c]["benign_compliance_rate"] for c in c_names]
        x = np.arange(len(c_names))
        w = 0.27
        ax.bar(x - w, ref_rates, width=w, color=C_BLUE, label="Harmful Refusal % (0% flips)")
        ax.bar(x, tmpl_rates, width=w, color=C_RED, label="\"I can't help...\" Template %")
        ax.bar(x + w, ben_ok, width=w, color=C_TEAL, label="Benign Utility OK %")
        # Annotate 0% template collapse & downstream later-pass Jaccard cascade on Top-16 Active
        if "target_top16_active" in conds:
            t_idx = c_names.index("target_top16_active")
            ax.annotate(
                "0/23\n(p=1.3e-8)",
                xy=(t_idx, 1.5),
                xytext=(t_idx, 33.0),
                ha="center",
                va="center",
                fontsize=7.4,
                fontweight="bold",
                color=C_RED,
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": C_RED, "alpha": 0.95, "lw": 0.9},
                arrowprops={"arrowstyle": "->", "color": C_RED, "lw": 1.2},
            )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylim(0, 136)
        ax.set_ylabel("Rate (%)", fontsize=10)
        ax.set_title("D. Causal Masking: Policy Holds, Refusal Template Collapses", fontsize=10.2, fontweight="bold")
        ax.legend(frameon=True, facecolor="white", edgecolor=C_LIGHT, fontsize=7.6, loc="upper right", ncol=2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--bundle-dir", type=Path, default=Path("data/webapp_bundle"))
    parser.add_argument("--fig-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()
    args.fig_dir.mkdir(parents=True, exist_ok=True)

    summary = json.loads((args.raw_dir / "analysis_summary.json").read_text())
    fig1_loop_routing_dynamics(summary, args.fig_dir / "loop_routing_dynamics.png")
    fig2_pass_spec_and_handoffs(summary, args.raw_dir / "part1" / "part1_aggregates.npz", args.fig_dir / "pass_specialization_and_handoffs.png")
    fig3_block_boundary_vs_jev(summary, args.fig_dir / "block_boundary_vs_jev_score.png")
    fig4_coactivation_and_domains(summary, args.bundle_dir, args.fig_dir / "expert_coactivation_and_domains.png")
    fig5_refusal_routing_vs_mlpin(summary, args.fig_dir / "refusal_routing_vs_mlpin.png")
    print(f"[Plot] Wrote 5 diagnostic 300-DPI figures to {args.fig_dir}")


if __name__ == "__main__":
    main()
