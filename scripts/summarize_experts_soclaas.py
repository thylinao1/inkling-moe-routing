"""Generate concise, factual 1-line plain-English summaries for all 6,144 Inkling 2 Mini expert-visits.

Uses ONLY free NUS SoCLaaS (`$SOCLAAS_BASE_URL`, default `deepseek-v4.1-flash` with thinking disabled).
NEVER calls NUS IT AI-Know (`ai-know.nus.edu.sg` / `AIKNOW_API_KEY`) or paid Anthropic APIs.

Inputs:
  - data/raw/s3_atlas/all48_top_neurons.json (top-10 positive & top-3 negative Neuronpedia labels)
  - data/raw/part1/part1_aggregates.npz + freq_vocab_decoded.json (dominant topic, activation rate, clean token triggers)

Output:
  - data/raw/s3_atlas/expert_summaries_all48.jsonl (resumable, deterministic key `v{visit}_e{expert}`)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np
import requests

from inkling_moe.constants import DOMAIN_STRATA, N_EXPERTS, NUM_VISITS, TOP_K, visit_metadata
from inkling_moe.metrics import domain_specialization_npmi

SOCLAAS_BASE_URL = os.environ.get("SOCLAAS_BASE_URL", "https://soclaas-api.comp.nus.edu.sg/v1")
DEFAULT_MODEL = os.environ.get("SOCLAAS_DEEPSEEK_MODEL", "deepseek-v4.1-flash")

DOMAIN_SHORT = {
    "prose": "Prose",
    "code": "Code",
    "math_symbolic": "Math",
    "multihop_reasoning": "Multi-hop",
    "multilingual": "Multilingual",
    "conversational_instruction": "Conversation",
}

BANNED_WORDS_RE = re.compile(
    r"\b(sharp|striking|remarkable|high-leverage|compelling|groundbreaking|transformative|"
    r"rigorous|robust|world-class|cutting-edge|unprecedented|state-of-the-art|crucial|vital|"
    r"dramatically|massively|comprehensive|deeply|novel|completely|falsifiable)\b",
    re.IGNORECASE,
)
RAW_JARGON_RE = re.compile(r"\b(jev_score|effD|NPMI|AttnRes|S3|router_logits|mlp_in)\b")
DASH_RE = re.compile(r"[\u2013\u2014]")

SYSTEM_PROMPT = (
    "You summarize Mixture-of-Experts (MoE) experts from Neuronpedia neuron explanations into concise, "
    "neutral, factual labels. For each expert in the input JSON array, write ONE plain-English summary "
    "phrase (4 to 9 words, title-cased first word only, no trailing period).\n"
    "Strict rules:\n"
    "1. Synthesize the recurring theme across ALL top neuron explanations, the topic lean, and triggering tokens — "
    "NEVER copy just one outlier neuron when the other neurons cover broader themes.\n"
    "2. If an expert fires broadly across many unrelated topics (e.g., activation rate >= 40% or diverse unrelated neurons), "
    "describe it honestly as a broad/general or syntax/structural hub (e.g. 'Broad general-purpose hub across grammar and entities').\n"
    "3. Use plain, neutral English. ZERO hype adjectives (never use sharp, striking, remarkable, crucial, vital, "
    "comprehensive, robust, novel, deeply, etc.), ZERO em or en dashes, ZERO exclamation marks, ZERO raw metric names "
    "(never write JEV, NPMI, S3, AttnRes, effD).\n"
    "4. Output ONLY a valid JSON object mapping each exact key (e.g. 'v35_e53') to its 4-9 word summary string. "
    "No markdown code fences, no commentary."
)


def clean_summary(raw: str) -> str:
    s = raw.strip().strip('"').strip("'").strip()
    s = DASH_RE.sub(", ", s)
    s = s.replace("!", "")
    s = re.sub(r"\s+", " ", s)
    s = s.rstrip(".;:")
    if s and s[0].islower():
        s = s[0].upper() + s[1:]
    return s


def validate_summary(text: str, is_dormant: bool) -> list[str]:
    issues: list[str] = []
    if is_dormant:
        return issues
    if not text or len(text) < 8:
        issues.append("too_short")
    words = text.split()
    if len(words) < 3 or len(words) > 13:
        issues.append(f"word_count={len(words)}")
    if BANNED_WORDS_RE.search(text):
        issues.append("banned_word")
    if RAW_JARGON_RE.search(text):
        issues.append("raw_jargon")
    if DASH_RE.search(text):
        issues.append("em_en_dash")
    if "!" in text:
        issues.append("exclamation")
    return issues


def compute_clean_triggers_for_expert(
    v: int,
    e: int,
    top8: np.ndarray,
    total_tokens: int,
    in_e8: np.ndarray,
    in_tot: np.ndarray,
    in_ok: np.ndarray,
    vocab_tokens: list[str],
    top_n: int = 5,
) -> list[str]:
    p_e = float(top8[v, e]) / float(total_tokens)
    if p_e <= 0.0:
        return []
    mat = in_e8[v, :, e]
    rate = np.where(in_tot > 0, mat / np.maximum(in_tot, 1.0), 0.0)
    lift = rate / max(p_e, 1e-12)
    valid = in_ok & (mat >= 5) & (lift >= 1.5) & (rate >= 0.08)
    score = np.where(valid, rate * np.log2(np.maximum(lift, 1.0)), -1.0)
    idxs = [int(i) for i in np.argsort(-score)[:top_n] if score[i] > 0]
    out: list[str] = []
    for i in idxs:
        tok = vocab_tokens[i].replace("\n", "\\n")
        if tok.strip() == "":
            tok = repr(vocab_tokens[i])
        out.append(tok.strip() if tok.strip() else tok)
    return out


class RateLimiter:
    """Thread-safe spacing limiter to stay comfortably under SoCLaaS 30 req/min."""

    def __init__(self, max_per_min: float = 24.0) -> None:
        self.interval = 60.0 / max_per_min
        self.lock = threading.Lock()
        self.next_time = 0.0

    def acquire(self) -> None:
        with self.lock:
            now = time.monotonic()
            wait = self.next_time - now
            if wait > 0:
                self.next_time += self.interval
            else:
                self.next_time = now + self.interval
        if wait > 0:
            time.sleep(wait)


def call_batch(
    session: requests.Session,
    api_key: str,
    model: str,
    batch: list[dict],
    limiter: RateLimiter,
) -> dict[str, str]:
    payload = [
        {
            "key": item["key"],
            "rate_pct": round(item["rate"] * 100.0, 2),
            "topic": item["topic"],
            "eff_topics": item["eff_topics"],
            "triggers": item["triggers"][:5],
            "top_pos": item["top_pos"][:10],
        }
        for item in batch
    ]
    user_msg = (
        "Return a JSON object mapping each 'key' to a 4-9 word plain-English summary.\n"
        + json.dumps(payload, ensure_ascii=False)
    )
    url = SOCLAAS_BASE_URL.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.1,
        "max_tokens": 2048,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    last_err: Exception | None = None
    for attempt in range(6):
        limiter.acquire()
        try:
            resp = session.post(url, headers=headers, json=body, timeout=90)
            if resp.status_code == 429:
                last_err = RuntimeError("HTTP 429 rate limited")
                time.sleep(min(45.0, 4.0 * (2**attempt)))
                continue
            if resp.status_code >= 400:
                last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                time.sleep(2.0 * (attempt + 1))
                continue
            data = resp.json()
            text = (data["choices"][0]["message"].get("content") or "").strip()
            # Strip accidental markdown fence if present
            if text.startswith("```"):
                text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
            # Extract outermost JSON object
            start = text.find("{")
            end = text.rfind("}")
            if start >= 0 and end > start:
                text = text[start : end + 1]
            parsed = json.loads(text)
            if not isinstance(parsed, dict):
                raise TypeError("Response is not a JSON dict")
            out: dict[str, str] = {}
            for item in batch:
                k = item["key"]
                if k in parsed and isinstance(parsed[k], str):
                    cleaned = clean_summary(parsed[k])
                    if not validate_summary(cleaned, is_dormant=False):
                        out[k] = cleaned
            if len(out) >= max(1, len(batch) - 2):
                return out
            last_err = ValueError(f"Only {len(out)}/{len(batch)} valid summaries in batch")
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Batch failed after retries: {last_err}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-jsonl", type=Path, default=Path("data/raw/s3_atlas/expert_summaries_all48.jsonl"))
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--rpm", type=float, default=24.0)
    parser.add_argument("--visits", type=str, default="all", help="'all', 'available', or comma-separated visit ints")
    parser.add_argument("--limit", type=int, default=0, help="0 = all requested experts")
    args = parser.parse_args()

    # Safety guard: NEVER allow AI-Know URLs
    if "ai-know" in SOCLAAS_BASE_URL.lower():
        sys.exit("REFUSED: AI-Know is globally hard-blocked. Use SoCLaaS only.")
    api_key = os.environ.get("SOCLAAS_API_KEY")
    if not api_key:
        sys.exit("SOCLAAS_API_KEY not set. Run `source ~/.config/soclaas/env` first.")

    top_path = args.raw_dir / "s3_atlas" / "all48_top_neurons.json"
    assert top_path.exists(), f"Missing {top_path}; run stream_s3_atlas.py --all48-top-neurons first"
    all_top = json.loads(top_path.read_text())
    if args.visits == "all":
        assert len(all_top) == NUM_VISITS, f"Expected 48 visits in {top_path}, got {len(all_top)}"
        target_visits = list(range(NUM_VISITS))
    elif args.visits == "available":
        target_visits = sorted(int(k) for k in all_top)
    else:
        target_visits = [int(x) for x in args.visits.split(",")]
        for tv in target_visits:
            assert str(tv) in all_top, f"Visit {tv} not yet in {top_path}"

    agg = np.load(args.raw_dir / "part1" / "part1_aggregates.npz")
    vocab_meta = json.loads((args.raw_dir / "part1" / "freq_vocab_decoded.json").read_text())
    vocab_tokens = [t["token"] for t in vocab_meta["tokens"]]
    in_ok = np.array(
        [
            (t["in_total"] >= 10) and (not t["is_pos0_dominated"]) and (not t["is_synthetic_boilerplate"])
            for t in vocab_meta["tokens"]
        ],
        dtype=bool,
    )

    total_tokens = int(agg["total_tokens"][0])
    top8 = agg["visit_expert_top8"].astype(np.int64)
    dom_top8 = agg["domain_expert_top8"].astype(np.int64)
    dom_totals = agg["domain_tokens"].astype(np.int64)
    in_e8 = agg["in_tok_exp_top8"].astype(np.float64)
    in_tot = agg["in_tok_totals"].astype(np.float64)

    # Load existing valid cached summaries
    cached: dict[str, dict] = {}
    if args.out_jsonl.exists():
        for line in args.out_jsonl.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if not validate_summary(row.get("summary", ""), bool(row.get("is_dormant", False))):
                cached[row["key"]] = row

    items_to_run: list[dict] = []
    dormant_to_write: list[dict] = []

    for v in target_visits:
        ds = domain_specialization_npmi(dom_top8[:, v, :], dom_totals, top_k=TOP_K)
        v_exps = all_top[str(v)]["experts"]
        for e in range(N_EXPERTS):
            key = f"v{v}_e{e}"
            if key in cached:
                continue
            se = v_exps[e]
            n_pos = int(se["n_pos_scored"])
            n_neg = int(se["n_neg_scored"])
            if n_pos == 0 and n_neg == 0:
                dormant_to_write.append(
                    {
                        "key": key,
                        "visit": v,
                        "expert": e,
                        "is_dormant": True,
                        "summary": "Dormant on this visit (no scored neurons)",
                        "model": "deterministic",
                    }
                )
                continue
            rate = float(top8[v, e]) / float(total_tokens)
            topic = DOMAIN_SHORT[DOMAIN_STRATA[int(ds["dominant_domain"][e])]] if rate > 0 else "Rare in 600-prompt sample"
            eff_t = round(float(ds["effective_domains"][e]), 1) if rate > 0 else None
            triggers = compute_clean_triggers_for_expert(v, e, top8, total_tokens, in_e8, in_tot, in_ok, vocab_tokens)
            top_pos_descs = [n["description"] for n in se["top_pos"][:10] if n.get("description")]
            items_to_run.append(
                {
                    "key": key,
                    "visit": v,
                    "expert": e,
                    "rate": rate,
                    "topic": topic,
                    "eff_topics": eff_t,
                    "triggers": triggers,
                    "top_pos": top_pos_descs,
                    "stage": visit_metadata(v)["stage"],
                }
            )

    if args.limit > 0:
        items_to_run = items_to_run[: args.limit]

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    write_lock = threading.Lock()

    def append_rows(rows: list[dict]) -> None:
        if not rows:
            return
        with write_lock, args.out_jsonl.open("a", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    if dormant_to_write:
        append_rows(dormant_to_write)
        for r in dormant_to_write:
            cached[r["key"]] = r

    print(
        f"[Summaries] cached={len(cached)}/6144, to_generate={len(items_to_run)} "
        f"(model={args.model}, batch={args.batch_size}, rpm={args.rpm})",
        flush=True,
    )
    if not items_to_run:
        print("[Summaries] All requested summaries already cached!")
        return

    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16)
    session.mount("https://", adapter)
    limiter = RateLimiter(max_per_min=args.rpm)

    batches = [items_to_run[i : i + args.batch_size] for i in range(0, len(items_to_run), args.batch_size)]
    t0 = time.time()
    done_items = 0
    missing_items: list[dict] = []

    def run_one(b_idx: int, batch: list[dict]) -> tuple[int, list[dict], list[dict]]:
        res = call_batch(session, api_key, args.model, batch, limiter)
        ok_rows: list[dict] = []
        miss: list[dict] = []
        for item in batch:
            k = item["key"]
            if k in res:
                ok_rows.append(
                    {
                        "key": k,
                        "visit": item["visit"],
                        "expert": item["expert"],
                        "is_dormant": False,
                        "summary": res[k],
                        "model": args.model,
                    }
                )
            else:
                miss.append(item)
        return b_idx, ok_rows, miss

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one, idx, b) for idx, b in enumerate(batches)]
        for fut in concurrent.futures.as_completed(futs):
            b_idx, ok_rows, miss = fut.result()
            append_rows(ok_rows)
            done_items += len(ok_rows)
            missing_items.extend(miss)
            if (b_idx + 1) % 10 == 0 or done_items == len(items_to_run):
                elapsed = time.time() - t0
                print(
                    f"[Summaries] {done_items}/{len(items_to_run)} done "
                    f"(missing={len(missing_items)}, {elapsed:.1f}s)",
                    flush=True,
                )

    # Second pass for any stragglers (smaller batches of 8)
    for round_i in range(3):
        if not missing_items:
            break
        print(f"[Summaries] Retry round {round_i + 1} for {len(missing_items)} stragglers...", flush=True)
        retry_batches = [missing_items[i : i + 8] for i in range(0, len(missing_items), 8)]
        next_missing: list[dict] = []
        for b in retry_batches:
            res = call_batch(session, api_key, args.model, b, limiter)
            ok_rows = []
            for item in b:
                k = item["key"]
                if k in res:
                    ok_rows.append(
                        {
                            "key": k,
                            "visit": item["visit"],
                            "expert": item["expert"],
                            "is_dormant": False,
                            "summary": res[k],
                            "model": args.model,
                        }
                    )
                else:
                    next_missing.append(item)
            append_rows(ok_rows)
        missing_items = next_missing

    if missing_items:
        sys.exit(f"[Summaries] FAILED: {len(missing_items)} items still missing after retries!")

    # Deduplicate & sort JSONL cleanly by (visit, expert)
    final_map: dict[str, dict] = {}
    for line in args.out_jsonl.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            final_map[row["key"]] = row
    ordered = sorted(final_map.values(), key=lambda r: (r["visit"], r["expert"]))
    tmp = args.out_jsonl.with_suffix(".jsonl.tmp")
    tmp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ordered) + "\n")
    tmp.replace(args.out_jsonl)
    print(f"[Summaries] COMPLETE: {len(ordered)} unique summaries saved to {args.out_jsonl} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
