"""Stream Neuronpedia public S3 exports for Inkling 2 Mini into compact expert-level summaries.

Zero GPU required; streams .jsonl.gz in-memory so Mac SSD usage stays minimal (<50 MB total output).

Outputs under data/raw/s3_atlas/:
  1. jev_scores_all48.json:
     Exact positive and negative jev_score-1_16 statistics for ALL 48 visits and ALL 48x128=6,144
     expert-visits (aggregated from all 7,077,888 neurons x 2 poles).
  2. anchor_expert_semantics.json:
     For the 16 anchor visits (0,5, 6,11,12,17, 18,23,24,29, 30,35,36,41, 42,47):
     - top-5 highest-jev_score positive & negative neuron descriptions + direct Neuronpedia URLs
     - exact intra-expert explanation-embedding coherence vs 200-draw random-1152-neuron null
     - per-expert mean embedding centroids (stored separately in anchor_centroids.npz) for
       Pass 1 -> Pass 2 -> Pass 3 semantic drift across physical layers 6, 11, 12, 17.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import io
import json
import math
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import urllib3

from inkling_moe.constants import (
    INTERMEDIATE_SIZE,
    N_EXPERTS,
    NEURONPEDIA_S3_BASE,
    NEURONS_PER_VISIT,
    NUM_VISITS,
    S3_ANCHOR_VISITS,
    neuronpedia_url,
    visit_metadata,
)
from inkling_moe.metrics import exact_mean_pairwise_cosine

S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
_IDX_BYTES_RE = re.compile(rb'"index"\s*:\s*"?(\d+)"?')
_HTTP = urllib3.PoolManager(
    num_pools=4,
    maxsize=64,
    headers={"User-Agent": "inkling-moe-routing/0.2"},
    timeout=urllib3.Timeout(connect=10.0, read=45.0),
    retries=False,
)


def _fetch_bytes(url: str, retries: int = 4) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            resp = _HTTP.request("GET", url)
            if resp.status == 200:
                return resp.data
            last_err = RuntimeError(f"HTTP {resp.status}")
        except Exception as exc:  # noqa: BLE001
            last_err = exc
        time.sleep(0.5 * (2**attempt))
    raise RuntimeError(f"Failed fetching {url}: {last_err}")


def list_s3_keys(prefix: str) -> list[str]:
    keys: list[str] = []
    token: str | None = None
    while True:
        url = f"{NEURONPEDIA_S3_BASE}/?list-type=2&prefix={urllib.parse.quote(prefix, safe='/')}&max-keys=1000"
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token, safe="")
        raw = _fetch_bytes(url)
        root = ET.fromstring(raw)
        for node in root.findall("s3:Contents/s3:Key", S3_NS):
            if node.text:
                keys.append(node.text)
        if root.findtext("s3:IsTruncated", default="false", namespaces=S3_NS) == "true":
            token = root.findtext("s3:NextContinuationToken", default=None, namespaces=S3_NS)
        else:
            break
    return keys


def _read_score_file(key: str) -> tuple[str, list[tuple[int, str, float]]]:
    pole = "neg" if "/neg-" in key else "pos"
    raw = _fetch_bytes(f"{NEURONPEDIA_S3_BASE}/{key}")
    out: list[tuple[int, str, float]] = []
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as gz:
        for line in gz:
            if not line.strip():
                continue
            row = json.loads(line)
            val = row.get("value")
            if val is None or not math.isfinite(float(val)):
                continue
            out.append((int(row["index"]), str(row.get("explanationId", "")), float(val)))
    return pole, out


def stream_scores_for_visit(visit: int, workers: int = 12) -> dict:
    """Stream all pos & neg explanation-scores for one visit -> exact per-visit & per-expert stats."""
    keys = [k for k in list_s3_keys(f"v1/inkling-2-mini/neurons/{visit}/explanation-scores/") if k.endswith(".jsonl.gz")]
    pos_scores = np.full(NEURONS_PER_VISIT, np.nan, dtype=np.float64)
    neg_scores = np.full(NEURONS_PER_VISIT, np.nan, dtype=np.float64)
    pos_exp_ids: dict[int, tuple[str, float]] = {}
    neg_exp_ids: dict[int, tuple[str, float]] = {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for pole, rows in ex.map(_read_score_file, keys):
            if pole == "pos":
                for idx, eid, val in rows:
                    if 0 <= idx < NEURONS_PER_VISIT:
                        prev = pos_scores[idx]
                        if np.isnan(prev) or val > prev:
                            pos_scores[idx] = val
                            pos_exp_ids[idx] = (eid, val)
            else:
                for idx, eid, val in rows:
                    if 0 <= idx < NEURONS_PER_VISIT:
                        prev = neg_scores[idx]
                        if np.isnan(prev) or val > prev:
                            neg_scores[idx] = val
                            neg_exp_ids[idx] = (eid, val)

    def summarize_vec(arr: np.ndarray) -> dict:
        valid = arr[np.isfinite(arr)]
        if valid.size == 0:
            return {"n": 0, "mean": None, "median": None, "std": None, "q25": None, "q75": None, "frac_ge_05": None}
        q25, med, q75 = np.quantile(valid, [0.25, 0.50, 0.75])
        return {
            "n": int(valid.size),
            "mean": float(np.mean(valid)),
            "median": float(med),
            "std": float(np.std(valid, ddof=1)) if valid.size > 1 else 0.0,
            "q25": float(q25),
            "q75": float(q75),
            "frac_ge_05": float(np.mean(valid >= 0.5)),
        }

    pos_2d = pos_scores.reshape(N_EXPERTS, INTERMEDIATE_SIZE)
    neg_2d = neg_scores.reshape(N_EXPERTS, INTERMEDIATE_SIZE)
    best_2d = np.fmax(pos_2d, neg_2d)  # max of pos/neg ignoring single NaN

    per_expert_pos_mean = np.nanmean(pos_2d, axis=1)
    per_expert_neg_mean = np.nanmean(neg_2d, axis=1)
    per_expert_best_mean = np.nanmean(best_2d, axis=1)
    per_expert_pos_n = np.sum(np.isfinite(pos_2d), axis=1)
    per_expert_neg_n = np.sum(np.isfinite(neg_2d), axis=1)

    return {
        "meta": visit_metadata(visit),
        "n_files": len(keys),
        "pos": summarize_vec(pos_scores),
        "neg": summarize_vec(neg_scores),
        "best_pole": summarize_vec(best_2d.ravel()),
        "expert_pos_mean": [None if not np.isfinite(x) else float(x) for x in per_expert_pos_mean],
        "expert_neg_mean": [None if not np.isfinite(x) else float(x) for x in per_expert_neg_mean],
        "expert_best_mean": [None if not np.isfinite(x) else float(x) for x in per_expert_best_mean],
        "expert_pos_n": [int(x) for x in per_expert_pos_n],
        "expert_neg_n": [int(x) for x in per_expert_neg_n],
        "_pos_scores": pos_scores,
        "_neg_scores": neg_scores,
        "_pos_exp_ids": pos_exp_ids,
        "_neg_exp_ids": neg_exp_ids,
    }


def _read_expl_file(key: str) -> tuple[str, list[tuple[int, str, str, list[float] | None]]]:
    pole = "neg" if "/neg-" in key else "pos"
    raw = _fetch_bytes(f"{NEURONPEDIA_S3_BASE}/{key}")
    out: list[tuple[int, str, str, list[float] | None]] = []
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as gz:
        for line in gz:
            if not line.strip():
                continue
            row = json.loads(line)
            emb = row.get("embedding")
            out.append((int(row["index"]), str(row.get("id", "")), str(row.get("description", "")), emb))
    return pole, out


def stream_anchor_semantics(
    visit: int,
    pos_scores: np.ndarray,
    neg_scores: np.ndarray,
    pos_exp_ids: dict[int, tuple[str, float]],
    neg_exp_ids: dict[int, tuple[str, float]],
    workers: int = 12,
    null_draws: int = 200,
    seed: int = 42,
) -> tuple[dict, np.ndarray]:
    """Stream explanations + embeddings for an anchor visit -> top-5 labels, exact coherence & centroids."""
    keys = [k for k in list_s3_keys(f"v1/inkling-2-mini/neurons/{visit}/explanations/") if k.endswith(".jsonl.gz")]
    pos_desc: list[str] = [""] * NEURONS_PER_VISIT
    neg_desc: list[str] = [""] * NEURONS_PER_VISIT
    emb_dim = 256
    pos_emb = np.zeros((NEURONS_PER_VISIT, emb_dim), dtype=np.float32)
    pos_has_emb = np.zeros(NEURONS_PER_VISIT, dtype=np.bool_)

    # Keep track of whether explanationId matched the scored explanationId
    pos_matched_id = np.zeros(NEURONS_PER_VISIT, dtype=np.bool_)
    neg_matched_id = np.zeros(NEURONS_PER_VISIT, dtype=np.bool_)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for pole, rows in ex.map(_read_expl_file, keys):
            if pole == "pos":
                for idx, eid, desc, emb in rows:
                    if not (0 <= idx < NEURONS_PER_VISIT):
                        continue
                    target = pos_exp_ids.get(idx)
                    is_exact = target is not None and target[0] == eid
                    if is_exact or not pos_matched_id[idx]:
                        pos_desc[idx] = desc
                        if is_exact:
                            pos_matched_id[idx] = True
                        if isinstance(emb, list) and len(emb) == emb_dim:
                            vec = np.asarray(emb, dtype=np.float32)
                            norm = float(np.linalg.norm(vec))
                            if np.isfinite(norm) and norm > 1e-8:
                                pos_emb[idx] = vec / norm
                                pos_has_emb[idx] = True
            else:
                for idx, eid, desc, _emb in rows:
                    if not (0 <= idx < NEURONS_PER_VISIT):
                        continue
                    target = neg_exp_ids.get(idx)
                    is_exact = target is not None and target[0] == eid
                    if is_exact or not neg_matched_id[idx]:
                        neg_desc[idx] = desc
                        if is_exact:
                            neg_matched_id[idx] = True

    # Null distribution: 200 random 1,152-neuron draws from all valid embeddings in this visit
    valid_indices = np.flatnonzero(pos_has_emb)
    rng = np.random.default_rng(seed + visit)
    null_coherences: list[float] = []
    if valid_indices.size >= INTERMEDIATE_SIZE:
        for _ in range(null_draws):
            sample = rng.choice(valid_indices, size=INTERMEDIATE_SIZE, replace=False)
            null_coherences.append(exact_mean_pairwise_cosine(pos_emb[sample]))
    null_mean = float(np.mean(null_coherences)) if null_coherences else 0.0
    null_std = float(np.std(null_coherences, ddof=1)) if len(null_coherences) > 1 else 0.0

    centroids = np.zeros((N_EXPERTS, emb_dim), dtype=np.float32)
    experts_out: list[dict] = []

    for e in range(N_EXPERTS):
        lo = e * INTERMEDIATE_SIZE
        hi = lo + INTERMEDIATE_SIZE
        ps = pos_scores[lo:hi]
        ns = neg_scores[lo:hi]

        # Top-5 positive neurons by jev_score
        valid_p = np.flatnonzero(np.isfinite(ps))
        top_pos = []
        if valid_p.size > 0:
            order_p = valid_p[np.argsort(-ps[valid_p])[:5]]
            for u in order_p:
                flat = lo + int(u)
                top_pos.append(
                    {
                        "unit": int(u),
                        "flat_index": flat,
                        "jev_score": float(ps[u]),
                        "description": pos_desc[flat],
                        "url": neuronpedia_url(visit, flat),
                    }
                )

        # Top-5 negative neurons by jev_score
        valid_n = np.flatnonzero(np.isfinite(ns))
        top_neg = []
        if valid_n.size > 0:
            order_n = valid_n[np.argsort(-ns[valid_n])[:5]]
            for u in order_n:
                flat = lo + int(u)
                top_neg.append(
                    {
                        "unit": int(u),
                        "flat_index": flat,
                        "jev_score": float(ns[u]),
                        "description": neg_desc[flat],
                        "url": neuronpedia_url(visit, flat),
                    }
                )

        # Intra-expert coherence and mean unit centroid
        e_valid = pos_has_emb[lo:hi]
        n_emb = int(e_valid.sum())
        if n_emb >= 2:
            vecs = pos_emb[lo:hi][e_valid]
            coh: float | None = exact_mean_pairwise_cosine(vecs)
            cvec = np.mean(vecs.astype(np.float64), axis=0)
            cnorm = float(np.linalg.norm(cvec))
            if cnorm > 1e-12:
                centroids[e] = (cvec / cnorm).astype(np.float32)
            z_coh: float | None = float((coh - null_mean) / null_std) if null_std > 1e-12 else 0.0
        else:
            coh = None
            z_coh = None
        experts_out.append(
            {
                "expert": e,
                "pos_jev_mean": float(np.nanmean(ps)) if valid_p.size > 0 else None,
                "neg_jev_mean": float(np.nanmean(ns)) if valid_n.size > 0 else None,
                "n_pos_scored": int(valid_p.size),
                "n_neg_scored": int(valid_n.size),
                "n_embeddings": n_emb,
                "intra_coherence": coh,
                "coherence_z_vs_null": z_coh,
                "top_pos": top_pos,
                "top_neg": top_neg,
            }
        )

    scored_experts = [x for x in experts_out if x["intra_coherence"] is not None]
    coh_vals = np.array([x["intra_coherence"] for x in scored_experts], dtype=np.float64)
    summary = {
        "visit": visit,
        "meta": visit_metadata(visit),
        "n_explanation_files": len(keys),
        "n_pos_embeddings": int(pos_has_emb.sum()),
        "n_pos_id_matched": int(pos_matched_id.sum()),
        "n_neg_id_matched": int(neg_matched_id.sum()),
        "n_scored_experts": len(scored_experts),
        "null_coherence_mean": null_mean,
        "null_coherence_std": null_std,
        "null_draws": len(null_coherences),
        "mean_expert_coherence": float(np.mean(coh_vals)) if coh_vals.size > 0 else None,
        "median_expert_coherence": float(np.median(coh_vals)) if coh_vals.size > 0 else None,
        "frac_experts_above_null_2sd": (
            float(np.mean([x["coherence_z_vs_null"] > 2.0 for x in scored_experts])) if scored_experts else None
        ),
        "experts": experts_out,
    }
    return summary, centroids


def _read_expl_descriptions_filtered(
    key: str,
    pos_targets: set[int],
    neg_targets: set[int],
) -> tuple[str, list[tuple[int, str, str]]]:
    """Stream one explanations .jsonl.gz in memory, decoding JSON ONLY for target neuron indices."""
    pole = "neg" if "/neg-" in key else "pos"
    targets = neg_targets if pole == "neg" else pos_targets
    if not targets:
        return pole, []
    raw = _fetch_bytes(f"{NEURONPEDIA_S3_BASE}/{key}")
    out: list[tuple[int, str, str]] = []
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as gz:
        for line in gz:
            if not line.strip():
                continue
            m = _IDX_BYTES_RE.search(line[:300])
            if not m:
                continue
            idx = int(m.group(1))
            if idx not in targets:
                continue
            row = json.loads(line)
            out.append((idx, str(row.get("id", "")), str(row.get("description", ""))))
    return pole, out


def stream_top_neurons_for_visit(
    visit: int,
    top_pos_k: int = 10,
    top_neg_k: int = 3,
    workers: int = 24,
) -> dict:
    """Stream top-k positive and negative neuron descriptions + scores for all 128 experts at one visit."""
    score_res = stream_scores_for_visit(visit, workers=workers)
    pos_scores: np.ndarray = score_res["_pos_scores"]
    neg_scores: np.ndarray = score_res["_neg_scores"]
    pos_exp_ids: dict[int, tuple[str, float]] = score_res["_pos_exp_ids"]
    neg_exp_ids: dict[int, tuple[str, float]] = score_res["_neg_exp_ids"]

    pos_targets: set[int] = set()
    neg_targets: set[int] = set()
    per_expert_pos_idx: list[list[int]] = []
    per_expert_neg_idx: list[list[int]] = []

    for e in range(N_EXPERTS):
        lo = e * INTERMEDIATE_SIZE
        hi = lo + INTERMEDIATE_SIZE
        ps = pos_scores[lo:hi]
        ns = neg_scores[lo:hi]

        vp = np.flatnonzero(np.isfinite(ps))
        if vp.size > 0:
            order_p = vp[np.argsort(-ps[vp], kind="mergesort")[:top_pos_k]]
            p_flats = [lo + int(u) for u in order_p]
        else:
            p_flats = []
        per_expert_pos_idx.append(p_flats)
        pos_targets.update(p_flats)

        vn = np.flatnonzero(np.isfinite(ns))
        if vn.size > 0:
            order_n = vn[np.argsort(-ns[vn], kind="mergesort")[:top_neg_k]]
            n_flats = [lo + int(u) for u in order_n]
        else:
            n_flats = []
        per_expert_neg_idx.append(n_flats)
        neg_targets.update(n_flats)

    expl_keys = [k for k in list_s3_keys(f"v1/inkling-2-mini/neurons/{visit}/explanations/") if k.endswith(".jsonl.gz")]
    pos_desc: dict[int, str] = {}
    neg_desc: dict[int, str] = {}
    pos_matched: set[int] = set()
    neg_matched: set[int] = set()

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_read_expl_descriptions_filtered, k, pos_targets, neg_targets) for k in expl_keys]
        for fut in concurrent.futures.as_completed(futs):
            pole, rows = fut.result()
            if pole == "pos":
                for idx, eid, desc in rows:
                    target = pos_exp_ids.get(idx)
                    is_exact = target is not None and target[0] == eid
                    if is_exact or idx not in pos_matched:
                        pos_desc[idx] = desc
                        if is_exact:
                            pos_matched.add(idx)
            else:
                for idx, eid, desc in rows:
                    target = neg_exp_ids.get(idx)
                    is_exact = target is not None and target[0] == eid
                    if is_exact or idx not in neg_matched:
                        neg_desc[idx] = desc
                        if is_exact:
                            neg_matched.add(idx)

    experts_out: list[dict] = []
    for e in range(N_EXPERTS):
        lo = e * INTERMEDIATE_SIZE
        top_pos = [
            {
                "unit": int(flat - lo),
                "flat_index": int(flat),
                "jev_score": round(float(pos_scores[flat]), 4),
                "description": pos_desc.get(flat, ""),
                "url": neuronpedia_url(visit, flat),
            }
            for flat in per_expert_pos_idx[e]
        ]
        top_neg = [
            {
                "unit": int(flat - lo),
                "flat_index": int(flat),
                "jev_score": round(float(neg_scores[flat]), 4),
                "description": neg_desc.get(flat, ""),
                "url": neuronpedia_url(visit, flat),
            }
            for flat in per_expert_neg_idx[e]
        ]
        experts_out.append(
            {
                "expert": e,
                "n_pos_scored": int(score_res["expert_pos_n"][e]),
                "n_neg_scored": int(score_res["expert_neg_n"][e]),
                "top_pos": top_pos,
                "top_neg": top_neg,
            }
        )

    return {
        "visit": visit,
        "n_pos_targets": len(pos_targets),
        "n_pos_id_matched": len(pos_matched),
        "n_neg_targets": len(neg_targets),
        "n_neg_id_matched": len(neg_matched),
        "experts": experts_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw/s3_atlas"))
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--visits", type=str, default="all", help="'all' or comma-separated visits")
    parser.add_argument("--skip-semantics", action="store_true")
    parser.add_argument("--all48-top-neurons", action="store_true", help="Stream top-10 pos & top-3 neg descriptions for all requested visits into all48_top_neurons.json")
    parser.add_argument("--top-pos-k", type=int, default=10)
    parser.add_argument("--top-neg-k", type=int, default=3)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    visits = list(range(NUM_VISITS)) if args.visits == "all" else [int(x) for x in args.visits.split(",")]
    anchor_set = set(S3_ANCHOR_VISITS)

    if args.all48_top_neurons:
        out_path = args.out_dir / "all48_top_neurons.json"
        all_top: dict[str, dict] = json.loads(out_path.read_text()) if out_path.exists() else {}
        t0 = time.time()
        for v in visits:
            vkey = str(v)
            if vkey in all_top and len(all_top[vkey].get("experts", [])) == N_EXPERTS:
                print(f"[S3 top10] visit {v:2d}: cached, skipping", flush=True)
                continue
            tv = time.time()
            res = stream_top_neurons_for_visit(v, top_pos_k=args.top_pos_k, top_neg_k=args.top_neg_k, workers=args.workers)
            all_top[vkey] = res
            tmp = out_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(all_top, separators=(",", ":"), ensure_ascii=False))
            tmp.replace(out_path)
            print(
                f"[S3 top10] visit {v:2d}: pos_matched={res['n_pos_id_matched']}/{res['n_pos_targets']} "
                f"neg_matched={res['n_neg_id_matched']}/{res['n_neg_targets']} "
                f"({time.time() - tv:.1f}s, size={out_path.stat().st_size / 1e6:.2f} MB)",
                flush=True,
            )
        print(f"[S3 top10] Complete in {time.time() - t0:.1f}s", flush=True)
        return

    scores_path = args.out_dir / "jev_scores_all48.json"
    sem_path = args.out_dir / "anchor_expert_semantics.json"
    cent_path = args.out_dir / "anchor_centroids.npz"

    all_scores: dict[str, dict] = {}
    if scores_path.exists():
        all_scores = json.loads(scores_path.read_text())

    all_sem: dict[str, dict] = {}
    if sem_path.exists():
        all_sem = json.loads(sem_path.read_text())

    centroids_map: dict[str, np.ndarray] = {}
    if cent_path.exists():
        with np.load(cent_path) as data:
            centroids_map = {k: data[k] for k in data.files}

    t0 = time.time()
    for v in visits:
        vkey = str(v)
        need_sem = (not args.skip_semantics) and (v in anchor_set) and (vkey not in all_sem)
        need_scores = (vkey not in all_scores) or need_sem
        if not need_scores:
            print(f"[S3] visit {v:2d}: cached, skipping", flush=True)
            continue
        tv = time.time()
        res = stream_scores_for_visit(v, workers=args.workers)
        pos_s = res.pop("_pos_scores")
        neg_s = res.pop("_neg_scores")
        pos_ids = res.pop("_pos_exp_ids")
        neg_ids = res.pop("_neg_exp_ids")
        all_scores[vkey] = res
        tmp_s = scores_path.with_suffix(".json.tmp")
        tmp_s.write_text(json.dumps(all_scores, indent=2))
        tmp_s.replace(scores_path)
        print(
            f"[S3] visit {v:2d} scores: pos_mean={res['pos']['mean']:.4f} neg_mean={res['neg']['mean']:.4f} "
            f"(n={res['pos']['n']}/{res['neg']['n']}, {time.time() - tv:.1f}s)",
            flush=True,
        )

        if need_sem:
            ts = time.time()
            sem, cents = stream_anchor_semantics(v, pos_s, neg_s, pos_ids, neg_ids, workers=args.workers)
            all_sem[vkey] = sem
            centroids_map[f"v{v}"] = cents
            tmp_sem = sem_path.with_suffix(".json.tmp")
            tmp_sem.write_text(json.dumps(all_sem, indent=2))
            tmp_sem.replace(sem_path)
            np.savez_compressed(cent_path, **centroids_map)
            print(
                f"[S3] visit {v:2d} semantics: coh={sem['mean_expert_coherence']:.4f} "
                f"vs null={sem['null_coherence_mean']:.4f}±{sem['null_coherence_std']:.4f} "
                f"(>2sd={sem['frac_experts_above_null_2sd']*100:.1f}%, {time.time() - ts:.1f}s)",
                flush=True,
            )

    # Compute Pass 1 -> 2 -> 3 semantic drift strictly over active (non-zero-norm) experts
    drift_out: dict[str, dict] = {}
    for phys in (6, 11, 12, 17):
        v1, v2, v3 = phys, phys + 12, phys + 24
        if all(f"v{vv}" in centroids_map for vv in (v1, v2, v3)):
            c1 = centroids_map[f"v{v1}"].astype(np.float64)
            c2 = centroids_map[f"v{v2}"].astype(np.float64)
            c3 = centroids_map[f"v{v3}"].astype(np.float64)
            a1 = np.linalg.norm(c1, axis=1) > 0.5
            a2 = np.linalg.norm(c2, axis=1) > 0.5
            a3 = np.linalg.norm(c3, axis=1) > 0.5
            m12, m23, m13 = a1 & a2, a2 & a3, a1 & a3
            cos12 = np.sum(c1 * c2, axis=1)
            cos23 = np.sum(c2 * c3, axis=1)
            cos13 = np.sum(c1 * c3, axis=1)
            sim12_all = c1[m12] @ c2[m12].T
            off_diag = sim12_all[~np.eye(int(m12.sum()), dtype=bool)]
            drift_out[str(phys)] = {
                "visits": [v1, v2, v3],
                "n_active_p1": int(a1.sum()),
                "n_active_p2": int(a2.sum()),
                "n_active_p3": int(a3.sum()),
                "dormant_p1_experts": np.flatnonzero(~a1).tolist(),
                "dormant_p2_experts": np.flatnonzero(~a2).tolist(),
                "dormant_p3_experts": np.flatnonzero(~a3).tolist(),
                "same_expert_cos_p1_p2_mean": float(np.mean(cos12[m12])),
                "same_expert_cos_p2_p3_mean": float(np.mean(cos23[m23])),
                "same_expert_cos_p1_p3_mean": float(np.mean(cos13[m13])),
                "cross_expert_null_p1_p2_mean": float(np.mean(off_diag)),
                "cross_expert_null_p1_p2_std": float(np.std(off_diag, ddof=1)),
                "per_expert_cos_p1_p2": [float(x) if m12[i] else None for i, x in enumerate(cos12)],
                "per_expert_cos_p2_p3": [float(x) if m23[i] else None for i, x in enumerate(cos23)],
                "per_expert_cos_p1_p3": [float(x) if m13[i] else None for i, x in enumerate(cos13)],
            }
    if drift_out:
        (args.out_dir / "pass_semantic_drift.json").write_text(json.dumps(drift_out, indent=2))
        print(f"[S3] Saved pass_semantic_drift.json for layers {list(drift_out.keys())}", flush=True)

    print(f"[S3] Complete in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
