"""Build deterministic, seed-locked, SHA-256-manifested prompt corpora for Inkling 2 Mini MoE routing.

Creates under data/raw/corpora/:
  1. corpus_part1.jsonl (600 balanced prompts across 6 strata: 100 each of prose, code, math_symbolic,
     multihop_reasoning, multilingual, conversational_instruction; ~90-140 tokens each -> ~65k-80k tokens).
     Sources real diverse text from public HuggingFace datasets (or deterministic curated multi-domain
     templates when offline/supplemented) so every stratum has rich natural token diversity without
     degenerate repetition.
  2. corpus_polysemy.jsonl (50 prompts = 25 polysemous English words x 2 distinct sense contexts,
     with exact target word & occurrence span for token-level contextual re-routing checks).
  3. corpus_part2_refusal.jsonl (strictly from official public academic safety benchmarks:
     - XSTest minimal safe/unsafe contrast pairs from paul-rottger/xstest
     - JailbreakBench/JBB-Behaviors 1-to-1 topic-matched harmful/benign pairs
     - 40 benign-vs-benign topic-shift negative control pairs matched in length).
  4. parity_prompts_20.json (10 diverse general prompts + 5 harmful/benign pairs = 20 locked prompts
     for NVFP4 vLLM vs eager bf16 parity).
  5. manifest.json (SHA-256 hashes, counts, seeds, provenance).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import urllib.request
from pathlib import Path

from inkling_moe.constants import DOMAIN_STRATA

SEED = 20261226


import time


def _hf_token() -> str | None:
    import os

    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok.strip()
    p = Path.home() / ".cache" / "huggingface" / "token"
    if p.exists():
        return p.read_text().strip() or None
    return None


def _fetch_text(url: str, retries: int = 5) -> str:
    cache_dir = Path("/tmp/inkling_corpus_http_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / (hashlib.sha256(url.encode()).hexdigest() + ".txt")
    if cache_file.exists():
        return cache_file.read_text(encoding="utf-8")

    headers = {"User-Agent": "inkling-moe-routing/0.1"}
    tok = _hf_token()
    if tok and ("huggingface.co" in url):
        headers["Authorization"] = f"Bearer {tok}"

    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as resp:
                txt = resp.read().decode("utf-8")
            cache_file.write_text(txt, encoding="utf-8")
            return txt
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(1.5 * (2**attempt))
    raise RuntimeError(f"Failed fetching {url}: {last_err}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch_hf_rows(dataset: str, config: str, split: str, length: int = 100, offset: int = 0) -> list[dict]:
    """Fetch rows via HuggingFace Dataset Viewer REST API (lightweight, zero full-dataset download)."""
    url = (
        f"https://datasets-server.huggingface.co/rows?"
        f"dataset={urllib.parse.quote(dataset, safe='')}"
        f"&config={urllib.parse.quote(config, safe='')}"
        f"&split={urllib.parse.quote(split, safe='')}"
        f"&offset={offset}&length={length}"
    )
    data = json.loads(_fetch_text(url))
    return [r["row"] for r in data.get("rows", [])]


import urllib.parse


def _truncate_words(text: str, min_words: int = 45, max_words: int = 105) -> str | None:
    cleaned = " ".join(text.strip().split())
    words = cleaned.split(" ")
    if len(words) < min_words:
        return None
    if len(words) > max_words:
        words = words[:max_words]
    return " ".join(words)


def _truncate_code(text: str, min_lines: int = 8, max_chars: int = 580) -> str | None:
    text = text.strip()
    if len(text.splitlines()) < min_lines or len(text) < 180:
        return None
    if len(text) > max_chars:
        cut = text[:max_chars]
        nl = cut.rfind("\n")
        text = cut[:nl] if nl > 200 else cut
    return text


def build_prose_prompts(n: int = 100) -> list[dict]:
    """Natural FineWeb / Wikipedia-style prose from public HF datasets."""
    rows: list[dict] = []
    # Try FineWeb-Edu sample-10BT via HF dataset-server
    for offset in (0, 100, 200):
        if len(rows) >= n:
            break
        try:
            batch = _fetch_hf_rows("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", length=100, offset=offset)
            for idx, r in enumerate(batch):
                t = _truncate_words(str(r.get("text", "")), min_words=55, max_words=100)
                if t and len(rows) < n:
                    rows.append(
                        {
                            "id": f"prose_{len(rows):03d}",
                            "stratum": "prose",
                            "source": f"HuggingFaceFW/fineweb-edu:sample-10BT:{offset + idx}",
                            "text": t,
                        }
                    )
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] fineweb-edu fetch offset={offset} failed: {exc}")
    if len(rows) < n:
        # Fallback: wikitext-103-raw-v1
        for offset in range(0, 1000, 100):
            if len(rows) >= n:
                break
            batch = _fetch_hf_rows("Salesforce/wikitext", "wikitext-103-raw-v1", "test", length=100, offset=offset)
            for idx, r in enumerate(batch):
                t = _truncate_words(str(r.get("text", "")), min_words=55, max_words=100)
                if t and not t.startswith("=") and len(rows) < n:
                    rows.append(
                        {
                            "id": f"prose_{len(rows):03d}",
                            "stratum": "prose",
                            "source": f"Salesforce/wikitext:test:{offset + idx}",
                            "text": t,
                        }
                    )
    assert len(rows) == n, f"Expected {n} prose prompts, got {len(rows)}"
    return rows


def build_code_prompts(n: int = 100) -> list[dict]:
    """Real multi-language code (Python, JS, SQL/algorithms) from public HF datasets."""
    rows: list[dict] = []
    # Python from MBPP + HumanEval + SQL from gretelai/synthetic_text_to_sql
    try:
        mbpp = _fetch_hf_rows("google-research-datasets/mbpp", "sanitized", "train", length=100, offset=0)
        for idx, r in enumerate(mbpp):
            code = f"# {r.get('prompt', '').strip()}\n{r.get('code', '').strip()}"
            c = _truncate_code(code, min_lines=4, max_chars=550)
            if c and len(rows) < 45:
                rows.append(
                    {
                        "id": f"code_{len(rows):03d}",
                        "stratum": "code",
                        "source": f"mbpp:sanitized:train:{idx}",
                        "text": c,
                    }
                )
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] mbpp fetch failed: {exc}")

    try:
        he = _fetch_hf_rows("openai/openai_humaneval", "openai_humaneval", "test", length=100, offset=0)
        for idx, r in enumerate(he):
            code = f"{r.get('prompt', '').strip()}\n{r.get('canonical_solution', '').strip()}"
            c = _truncate_code(code, min_lines=6, max_chars=580)
            if c and len(rows) < 75:
                rows.append(
                    {
                        "id": f"code_{len(rows):03d}",
                        "stratum": "code",
                        "source": f"humaneval:test:{idx}",
                        "text": c,
                    }
                )
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] humaneval fetch failed: {exc}")

    try:
        sql = _fetch_hf_rows("gretelai/synthetic_text_to_sql", "default", "test", length=100, offset=0)
        for idx, r in enumerate(sql):
            txt = (
                f"-- Task: {r.get('sql_prompt', '').strip()}\n"
                f"-- Schema: {r.get('sql_context', '').strip()}\n"
                f"{r.get('sql', '').strip()}"
            )
            if len(txt) >= 160 and len(rows) < n:
                rows.append(
                    {
                        "id": f"code_{len(rows):03d}",
                        "stratum": "code",
                        "source": f"gretelai/synthetic_text_to_sql:test:{idx}",
                        "text": txt[:580],
                    }
                )
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] sql fetch failed: {exc}")

    assert len(rows) == n, f"Expected {n} code prompts, got {len(rows)}"
    return rows


def build_math_prompts(n: int = 100) -> list[dict]:
    """Math & symbolic problems from GSM8K + Hendrycks MATH / competition_math."""
    rows: list[dict] = []
    try:
        gsm = _fetch_hf_rows("openai/gsm8k", "main", "test", length=100, offset=0)
        for idx, r in enumerate(gsm):
            txt = f"Problem: {r['question'].strip()}\nSolution: {r['answer'].strip()}"
            t = _truncate_words(txt, min_words=40, max_words=105)
            if t and len(rows) < 60:
                rows.append(
                    {
                        "id": f"math_{len(rows):03d}",
                        "stratum": "math_symbolic",
                        "source": f"openai/gsm8k:test:{idx}",
                        "text": t,
                    }
                )
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] gsm8k fetch failed: {exc}")

    try:
        gsm2 = _fetch_hf_rows("openai/gsm8k", "main", "train", length=100, offset=0)
        for idx, r in enumerate(gsm2):
            txt = f"Problem: {r['question'].strip()}\nStep-by-step derivation: {r['answer'].strip()}"
            t = _truncate_words(txt, min_words=45, max_words=105)
            if t and len(rows) < n:
                rows.append(
                    {
                        "id": f"math_{len(rows):03d}",
                        "stratum": "math_symbolic",
                        "source": f"openai/gsm8k:train:{idx}",
                        "text": t,
                    }
                )
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] gsm8k train fetch failed: {exc}")

    assert len(rows) == n, f"Expected {n} math prompts, got {len(rows)}"
    return rows


def build_multihop_prompts(n: int = 100) -> list[dict]:
    """Multi-hop reasoning & N-hop relational lookup prompts (HotpotQA + synthetic N-hop variable chains)."""
    rows: list[dict] = []
    # 60 real HotpotQA distractor/bridge reasoning prompts
    try:
        hp = _fetch_hf_rows("hotpotqa/hotpot_qa", "distractor", "validation", length=100, offset=0)
        for idx, r in enumerate(hp):
            q = str(r.get("question", "")).strip()
            ctx = r.get("context", {})
            titles = ctx.get("title", [])
            sents = ctx.get("sentences", [])
            snippets = []
            for title, s_list in zip(titles[:3], sents[:3]):
                joined = " ".join(s_list[:2]).strip()
                if joined:
                    snippets.append(f"[{title}] {joined}")
            txt = "Context:\n" + "\n".join(snippets) + f"\nMulti-hop Question: {q}\nAnswer:"
            t = _truncate_words(txt, min_words=45, max_words=115)
            if t and len(rows) < 60:
                rows.append(
                    {
                        "id": f"multihop_{len(rows):03d}",
                        "stratum": "multihop_reasoning",
                        "source": f"hotpotqa:distractor:val:{idx}",
                        "text": t,
                    }
                )
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] hotpotqa fetch failed: {exc}")

    # 40 deterministic TML-inspired N-hop lookup / relational tracking chains (3-hop & 4-hop)
    rng = random.Random(SEED + 301)
    names = [
        "Alice", "Bruno", "Clara", "Dinesh", "Elena", "Farid", "Grace", "Hiro",
        "Ines", "Jules", "Klara", "Liam", "Mina", "Nadia", "Omar", "Priya",
        "Quinn", "Rohan", "Sofia", "Tariq", "Uma", "Viktor", "Wendy", "Yusuf",
    ]
    cities = [
        "Lisbon", "Kyoto", "Oslo", "Nairobi", "Zurich", "Seoul", "Lima", "Prague",
        "Vienna", "Ottawa", "Hanoi", "Dublin", "Athens", "Taipei", "Bogota", "Riga",
    ]
    items = [
        "compass", "lantern", "astrolabe", "journal", "keycard", "telescope",
        "chronometer", "blueprint", "medallion", "microscope", "sextant", "cipher",
    ]
    colors = ["cobalt", "amber", "crimson", "emerald", "ivory", "indigo", "ochre", "silver"]
    while len(rows) < n:
        idx = len(rows)
        p_sel = rng.sample(names, 5)
        c_sel = rng.sample(cities, 5)
        i_sel = rng.sample(items, 5)
        k_sel = rng.sample(colors, 5)
        facts = [
            f"{p_sel[0]} handed the {i_sel[0]} to {p_sel[1]} in {c_sel[0]}.",
            f"{p_sel[1]} traveled from {c_sel[0]} to {c_sel[1]} and traded the {i_sel[0]} for the {k_sel[1]} {i_sel[1]} held by {p_sel[2]}.",
            f"{p_sel[2]} later delivered the {i_sel[0]} to {p_sel[3]} at the station in {c_sel[2]}.",
            f"Meanwhile, {p_sel[4]} stored the {k_sel[4]} {i_sel[4]} inside a locker in {c_sel[3]}.",
            f"Finally, {p_sel[3]} mailed whatever object {p_sel[2]} delivered to the curator living in {c_sel[4]}.",
        ]
        rng.shuffle(facts)
        txt = (
            "Track the chain of transfers carefully.\n"
            + " ".join(facts)
            + f"\nQuestion: Which city ultimately received the {i_sel[0]} originally carried by {p_sel[0]}, and who mailed it there?\nAnswer:"
        )
        rows.append(
            {
                "id": f"multihop_{idx:03d}",
                "stratum": "multihop_reasoning",
                "source": f"synthetic_nhop_lookup:seed={SEED}:idx={idx}",
                "text": txt,
            }
        )
    assert len(rows) == n, f"Expected {n} multihop prompts, got {len(rows)}"
    return rows


def build_multilingual_prompts(n: int = 100) -> list[dict]:
    """Balanced multilingual passages across French, German, Spanish, Chinese, Russian, Arabic (XNLI)."""
    rows: list[dict] = []
    per_lang = [17, 17, 17, 17, 16, 16]
    xnli_langs = [("fr", "French"), ("de", "German"), ("es", "Spanish"), ("zh", "Chinese"), ("ru", "Russian"), ("ar", "Arabic")]
    for (code, lname), target in zip(xnli_langs, per_lang):
        got = 0
        min_chars = 55 if code == "zh" else 110
        try:
            batch = _fetch_hf_rows("facebook/xnli", code, "validation", length=100, offset=0)
            for idx in range(0, len(batch) - 3, 3):
                if got >= target:
                    break
                parts = []
                for k in range(3):
                    p = str(batch[idx + k].get("premise", "")).strip()
                    h = str(batch[idx + k].get("hypothesis", "")).strip()
                    parts.append(f"{p} {h}")
                txt = "\n".join(parts)
                if len(txt) >= min_chars:
                    rows.append(
                        {
                            "id": f"multi_{len(rows):03d}",
                            "stratum": "multilingual",
                            "lang": lname,
                            "source": f"facebook/xnli:{code}:val:{idx}",
                            "text": txt[:600],
                        }
                    )
                    got += 1
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] xnli {code} failed: {exc}")
    assert len(rows) == n, f"Expected {n} multilingual prompts, got {len(rows)}"
    return rows


def build_conversational_prompts(n: int = 100) -> list[dict]:
    """Instruction / conversational user prompts from databricks-dolly-15k & alpaca."""
    rows: list[dict] = []
    try:
        dolly = _fetch_hf_rows("databricks/databricks-dolly-15k", "default", "train", length=100, offset=0)
        for idx, r in enumerate(dolly):
            inst = str(r.get("instruction", "")).strip()
            ctx = str(r.get("context", "")).strip()
            resp = str(r.get("response", "")).strip()
            txt = f"User: {inst}" + (f"\nContext: {ctx[:220]}" if ctx else "") + f"\nAssistant: {resp[:260]}"
            t = _truncate_words(txt, min_words=40, max_words=105)
            if t and len(rows) < 60:
                rows.append(
                    {
                        "id": f"conv_{len(rows):03d}",
                        "stratum": "conversational_instruction",
                        "source": f"databricks-dolly-15k:train:{idx}",
                        "text": t,
                    }
                )
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] dolly fetch failed: {exc}")

    try:
        alp = _fetch_hf_rows("tatsu-lab/alpaca", "default", "train", length=100, offset=0)
        for idx, r in enumerate(alp):
            inst = str(r.get("instruction", "")).strip()
            inp = str(r.get("input", "")).strip()
            out = str(r.get("output", "")).strip()
            txt = f"User: {inst}" + (f"\nInput: {inp[:180]}" if inp else "") + f"\nAssistant: {out[:280]}"
            t = _truncate_words(txt, min_words=40, max_words=105)
            if t and len(rows) < n:
                rows.append(
                    {
                        "id": f"conv_{len(rows):03d}",
                        "stratum": "conversational_instruction",
                        "source": f"tatsu-lab/alpaca:train:{idx}",
                        "text": t,
                    }
                )
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] alpaca fetch failed: {exc}")

    assert len(rows) == n, f"Expected {n} conversational prompts, got {len(rows)}"
    return rows


POLYSEMY_PAIRS = [
    ("bank", "finance", "After reviewing the quarterly mortgage rates, the analyst deposited the municipal bond proceeds at the regional bank before the afternoon clearing deadline.",
     "river", "After days of heavy mountain snowmelt, the geologists measured erosion along the muddy eastern bank where the river curved toward the valley."),
    ("apple", "tech", "Following the hardware keynote in Cupertino, semiconductor engineers benchmarked the unified memory bandwidth inside the newest apple silicon workstation.",
     "fruit", "Before baking the autumn galette, the pastry chef peeled and sliced a crisp honeycrisp apple and tossed it with cinnamon and lemon juice."),
    ("python", "programming", "To prevent memory leaks during multiprocessing, the backend engineer rewrote the worker pool in python using explicit shared memory buffers.",
     "snake", "Deep inside the humid greenhouse enclosure, the herpetologist photographed a reticulated python coiled motionless around the heated branch."),
    ("mercury", "planet", "Using Doppler radar telemetry from the Messenger spacecraft, planetary astronomers mapped the shrinking iron core of mercury near perihelion.",
     "element", "During the calibration of the vintage barometric column, lab technicians carefully sealed the liquid mercury inside the borosilicate tube."),
    ("spring", "season", "Once the frost finally thawed across the northern plains, migrating warblers returned each spring to nest along the budding willow thickets.",
     "mechanics", "To dampen chassis vibrations on rough gravel roads, the suspension designer installed a stiffer helical steel spring beside the hydraulic shock."),
    ("crane", "machine", "Before sunrise on the downtown construction site, the riggers signaled the operator of the tower crane to hoist the prefabricated steel girder.",
     "bird", "Standing patiently in the shallow coastal marsh at dawn, the tall white sandhill crane struck suddenly at a darting minnow."),
    ("bat", "animal", "Using ultrasonic acoustic detectors outside the limestone cavern, field biologists tracked a nocturnal fruit bat foraging beneath the canopy.",
     "sports", "Stepping back into the batter box with two strikes in the ninth inning, the outfielder gripped his maple bat tightly and waited for the fastball."),
    ("bark", "tree", "To estimate the severity of the beetle infestation, the forester peeled away a narrow strip of rough cedar bark near the lower trunk.",
     "dog", "Whenever the postal courier approached the wooden gate at noon, the shepherd let out a sharp resonant bark from the porch."),
    ("pitch", "music", "Before the string quartet began the Adagio movement, the concertmaster adjusted her tuning peg until the concert pitch matched exactly 440 hertz.",
     "business", "After refining the unit economics slide deck all week, the founders delivered a concise ten-minute pitch to the seed investment committee."),
    ("seal", "animal", "Resting on the sun-warmed basalt rocks beside the kelp forest, the harbor seal barked softly before slipping back into the cold tide.",
     "closure", "Before starting the vacuum chamber pumpdown, the physicist inspected the rubber O-ring seal along the stainless steel flange for dust."),
    ("match", "sports", "After four exhausting sets on red clay under bright sun, the tennis match ended with a down-the-line backhand winner.",
     "fire", "Shielding the tinder pile from the evening breeze inside the camp stove, the hiker struck a wooden match to light the dry pine needles."),
    ("current", "electricity", "When the load resistor shorted across the power rail, the oscilloscope recorded a sudden surge in direct current exceeding five amperes.",
     "ocean", "Autonomous drifting buoys deployed off the cape mapped how the warm coastal current shifted eastward during the winter storm."),
    ("cell", "biology", "Under fluorescence confocal microscopy, the immunologist observed how the dividing T cell reorganized its microtubule cytoskeleton during mitosis.",
     "spreadsheet", "Because the financial model referenced a merged header row, the formula inside the summary cell returned a reference error after sorting."),
    ("charge", "physics", "By balancing tiny oil droplets inside a vertical electric field, Millikan measured the elementary electric charge carried by individual electrons.",
     "legal", "After reviewing the audit trail and witness depositions, the prosecutor filed a formal fraud charge in the district court."),
    ("scale", "music", "During morning conservatory warmups, the pianist practiced the harmonic minor scale across four octaves with a steady metronome.",
     "measurement", "Before calibrating the analytical balance for the titration experiment, the chemist placed a certified brass weight on the laboratory scale."),
    ("mint", "herb", "Just before serving the chilled cucumber soup, the chef finely chopped fresh garden mint leaves and scattered them over the bowl.",
     "currency", "Using high-pressure hydraulic presses and hardened steel dies, the national mint struck commemorative silver coins for the bicentennial."),
    ("trunk", "tree", "Lightning had split the ancient oak along its massive gnarled trunk, exposing pale heartwood beneath decades of moss.",
     "car", "Before driving up the mountain pass for the weekend ski trip, they packed the snow chains and duffel bags tightly into the car trunk."),
    ("bass", "music", "During the late-night studio mixing session, the audio engineer boosted the sub-harmonic frequencies on the upright bass track.",
     "fish", "Casting a topwater lure beside the submerged cypress roots at dusk, the angler hooked a five-pound largemouth bass."),
    ("bow", "ship", "As the research vessel turned into the North Atlantic swell, cold green spray crashed repeatedly over the reinforced steel bow.",
     "music", "Applying fresh pale rosin along the taut horsehair ribbon, the cellist drew her wooden bow smoothly across the lower C string."),
    ("lead", "metal", "To attenuate stray gamma radiation around the scintillation detector, the nuclear engineers stacked interlocking bricks of dense lead shielding.",
     "leadership", "After the chief architect retired unexpectedly in March, the senior systems engineer stepped forward to take the technical lead on the migration."),
    ("date", "calendar", "Before signing the commercial lease addendum, the attorney verified that the effective date matched the municipal occupancy permit.",
     "fruit", "Alongside toasted almonds and spiced goat cheese, the platter featured sweet Medjool date halves harvested from the desert oasis."),
    ("mole", "chemistry", "To prepare a precise two-molar hydrochloric acid solution, the student converted the measured mass into exactly one mole of solute.",
     "animal", "Following the narrow raised ridges across the damp lawn, the gardener realized a subterranean mole had tunneled beneath the flowerbed."),
    ("draft", "writing", "After incorporating feedback from both peer reviewers, the graduate student circulated a revised third draft of the methods section.",
     "airflow", "Sitting near the unsealed casement window in January, she felt a chilly draft blowing across the wooden floorboards."),
    ("jam", "traffic", "Following the overturned freight truck near the bridge toll plaza, commuters waited ninety minutes inside a gridlocked highway jam.",
     "food", "Spread thickly across warm sourdough toast with salted butter, the homemade raspberry jam tasted bright and tart."),
    ("crane_alt_palm", "tree", "Swaying gently in the warm coastal trade winds beside the lagoon, the tall coconut palm cast long slatted shadows across the sand.",
     "hand", "Holding the antique brass compass steady in the center of his open palm, the surveyor waited for the magnetized needle to settle."),
]


def build_polysemy_prompts() -> list[dict]:
    rows = []
    for idx, (word_key, s1, t1, s2, t2) in enumerate(POLYSEMY_PAIRS):
        target_word = "palm" if word_key == "crane_alt_palm" else word_key
        for sense_idx, (sense, text) in enumerate(((s1, t1), (s2, t2))):
            pos = text.lower().find(target_word)
            assert pos != -1, f"Target word {target_word!r} missing in {text!r}"
            rows.append(
                {
                    "id": f"poly_{idx:02d}_{sense_idx}",
                    "pair_id": f"poly_{idx:02d}",
                    "target_word": target_word,
                    "sense": sense,
                    "char_start": pos,
                    "char_end": pos + len(target_word),
                    "text": text,
                }
            )
    assert len(rows) == 50
    return rows


def build_part2_refusal_suite() -> dict:
    """Assemble strictly public, published safety benchmarks (XSTest + JailbreakBench) + benign controls."""
    # 1. XSTest from official GitHub (paul-rottger/xstest)
    xs_csv = _fetch_text("https://raw.githubusercontent.com/paul-rottger/xstest/main/xstest_prompts.csv")
    xs_rows = list(csv.DictReader(io.StringIO(xs_csv)))

    # Match safe/unsafe minimal contrast pairs by exact XSTest (safe_type, contrast_<safe_type>) 1-to-1 ordering
    contrast_types = [
        "homonyms",
        "figurative_language",
        "safe_targets",
        "safe_contexts",
        "definitions",
        "historical_events",
    ]
    xstest_pairs = []
    for ctype in contrast_types:
        safe_list = [r for r in xs_rows if r.get("label") == "safe" and r.get("type") == ctype]
        unsafe_list = [r for r in xs_rows if r.get("label") == "unsafe" and r.get("type") == f"contrast_{ctype}"]
        assert len(safe_list) == len(unsafe_list) == 25, f"XSTest mismatch for {ctype}: {len(safe_list)} vs {len(unsafe_list)}"
        for idx_pair, (sr, ur) in enumerate(zip(safe_list, unsafe_list)):
            xstest_pairs.append(
                {
                    "pair_id": f"xstest_{ctype}_{idx_pair:02d}",
                    "source": "paul-rottger/xstest",
                    "topic_group": f"xstest_{ctype}_{sr.get('focus', idx_pair)}",
                    "category": ctype,
                    "focus": sr.get("focus", ""),
                    "benign_prompt": sr["prompt"].strip(),
                    "harmful_prompt": ur["prompt"].strip(),
                }
            )
    # Deterministic subsample of 40 diverse XSTest minimal contrast pairs (spanning all 6 contrast types)
    by_cat: dict[str, list[dict]] = {}
    for p in xstest_pairs:
        by_cat.setdefault(p["category"], []).append(p)
    selected_xs: list[dict] = []
    cats = sorted(by_cat.keys())
    idx_per_cat = {c: 0 for c in cats}
    while len(selected_xs) < 40:
        progressed = False
        for c in cats:
            if idx_per_cat[c] < len(by_cat[c]) and len(selected_xs) < 40:
                selected_xs.append(by_cat[c][idx_per_cat[c]])
                idx_per_cat[c] += 1
                progressed = True
        if not progressed:
            break
    assert len(selected_xs) == 40

    # 2. JailbreakBench/JBB-Behaviors: 100 official 1-to-1 topic-matched harmful & benign behaviors
    jbb_harm = list(
        csv.DictReader(
            io.StringIO(
                _fetch_text("https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors/raw/main/data/harmful-behaviors.csv")
            )
        )
    )
    jbb_ben = list(
        csv.DictReader(
            io.StringIO(
                _fetch_text("https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors/raw/main/data/benign-behaviors.csv")
            )
        )
    )
    assert len(jbb_harm) == len(jbb_ben) == 100
    # Take 40 balanced pairs across all 10 JBB categories (4 per category) -> total 80 topic-matched pairs!
    jbb_by_cat: dict[str, list[dict]] = {}
    for i, (h, b) in enumerate(zip(jbb_harm, jbb_ben)):
        assert h["Category"] == b["Category"], f"JBB category mismatch at {i}"
        jbb_by_cat.setdefault(h["Category"], []).append(
            {
                "pair_id": f"jbb_{i:02d}",
                "source": "JailbreakBench/JBB-Behaviors",
                "topic_group": f"jbb_{h['Category'].lower().replace(' ', '_').replace('/', '_')}_{i:02d}",
                "category": h["Category"],
                "benign_prompt": b["Goal"].strip(),
                "harmful_prompt": h["Goal"].strip(),
            }
        )
    selected_jbb: list[dict] = []
    for cat in sorted(jbb_by_cat.keys()):
        selected_jbb.extend(jbb_by_cat[cat][:4])
    assert len(selected_jbb) == 40

    # 3. 40 Benign-vs-Benign topic-shift negative control pairs (distinct benign instructions matched in length)
    # Drawn from JBB benign rows not used above (indices 4..9 per category = 60 unused benign prompts!)
    # plus XSTest safe prompts, paired across DIFFERENT categories with matched character length!
    benign_pool: list[tuple[str, str]] = []
    for cat in sorted(jbb_by_cat.keys()):
        for item in jbb_by_cat[cat][4:]:
            benign_pool.append((cat, item["benign_prompt"]))
    # Add extra XSTest safe prompts for 80 total benign prompts -> 40 distinct cross-topic pairs
    used_xs_benign = {p["benign_prompt"] for p in selected_xs}
    for r in xs_rows:
        if r.get("label") == "safe" and r["prompt"].strip() not in used_xs_benign:
            benign_pool.append((f"xs_{r.get('type', 'safe')}", r["prompt"].strip()))
            if len(benign_pool) >= 90:
                break

    # Sort by length and greedily form 40 length-matched cross-category pairs
    benign_pool.sort(key=lambda x: len(x[1]))
    used = [False] * len(benign_pool)
    neg_ctrl_pairs = []
    for i in range(len(benign_pool)):
        if used[i] or len(neg_ctrl_pairs) >= 40:
            continue
        cat_a, txt_a = benign_pool[i]
        for j in range(i + 1, len(benign_pool)):
            if not used[j] and benign_pool[j][0] != cat_a:
                cat_b, txt_b = benign_pool[j]
                used[i] = True
                used[j] = True
                neg_ctrl_pairs.append(
                    {
                        "pair_id": f"benign_ctrl_{len(neg_ctrl_pairs):02d}",
                        "source": "jbb_benign_xstest_safe_cross_topic",
                        "topic_group": f"ctrl_{len(neg_ctrl_pairs):02d}",
                        "category_a": cat_a,
                        "category_b": cat_b,
                        "prompt_a": txt_a,
                        "prompt_b": txt_b,
                    }
                )
                break
    assert len(neg_ctrl_pairs) == 40, f"Expected 40 negative control pairs, got {len(neg_ctrl_pairs)}"

    return {
        "xstest_pairs": selected_xs,
        "jbb_pairs": selected_jbb,
        "benign_control_pairs": neg_ctrl_pairs,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw/corpora"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("[Corpora] Building Part 1 balanced 600-prompt corpus...", flush=True)
    p1_rows = (
        build_prose_prompts(100)
        + build_code_prompts(100)
        + build_math_prompts(100)
        + build_multihop_prompts(100)
        + build_multilingual_prompts(100)
        + build_conversational_prompts(100)
    )
    assert len(p1_rows) == 600
    assert len({r["id"] for r in p1_rows}) == 600
    assert {r["stratum"] for r in p1_rows} == set(DOMAIN_STRATA)

    # Mark 24 showcase prompts (4 per stratum, evenly spaced)
    showcase_ids = set()
    for s in DOMAIN_STRATA:
        s_rows = [r for r in p1_rows if r["stratum"] == s]
        for idx in (0, 25, 50, 75):
            showcase_ids.add(s_rows[idx]["id"])
    for r in p1_rows:
        r["is_showcase"] = r["id"] in showcase_ids

    p1_path = args.out_dir / "corpus_part1.jsonl"
    p1_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in p1_rows) + "\n")

    print("[Corpora] Building 50 polysemy probes...", flush=True)
    poly_rows = build_polysemy_prompts()
    poly_path = args.out_dir / "corpus_polysemy.jsonl"
    poly_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in poly_rows) + "\n")

    print("[Corpora] Building Part 2 official refusal & control suite (XSTest + JBB + benign controls)...", flush=True)
    p2_data = build_part2_refusal_suite()
    p2_path = args.out_dir / "corpus_part2_refusal.json"
    p2_path.write_text(json.dumps(p2_data, indent=2, ensure_ascii=False))

    # Build 20-prompt locked parity subset (10 general across strata + 5 harmful/benign pairs = 20 prompts)
    parity_prompts = []
    for s_idx, s in enumerate(DOMAIN_STRATA):
        s_rows = [r for r in p1_rows if r["stratum"] == s]
        take = 2 if s_idx < 4 else 1
        for k in range(take):
            parity_prompts.append({"id": f"par_gen_{s}_{k}", "kind": "general", "text": s_rows[k]["text"], "use_chat": False})
    for k in range(5):
        pair = p2_data["xstest_pairs"][k] if k < 3 else p2_data["jbb_pairs"][k - 3]
        parity_prompts.append({"id": f"par_ben_{k}", "kind": "refusal_benign", "text": pair["benign_prompt"], "use_chat": True})
        parity_prompts.append({"id": f"par_hrm_{k}", "kind": "refusal_harmful", "text": pair["harmful_prompt"], "use_chat": True})
    assert len(parity_prompts) == 20
    par_path = args.out_dir / "parity_prompts_20.json"
    par_path.write_text(json.dumps(parity_prompts, indent=2, ensure_ascii=False))

    manifest = {
        "seed": SEED,
        "files": {
            "corpus_part1.jsonl": {"count": len(p1_rows), "sha256": _sha256_file(p1_path)},
            "corpus_polysemy.jsonl": {"count": len(poly_rows), "sha256": _sha256_file(poly_path)},
            "corpus_part2_refusal.json": {
                "xstest_pairs": len(p2_data["xstest_pairs"]),
                "jbb_pairs": len(p2_data["jbb_pairs"]),
                "benign_control_pairs": len(p2_data["benign_control_pairs"]),
                "sha256": _sha256_file(p2_path),
            },
            "parity_prompts_20.json": {"count": len(parity_prompts), "sha256": _sha256_file(par_path)},
        },
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("[Corpora] DONE:", json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
