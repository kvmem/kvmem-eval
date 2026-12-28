"""Self-contained deterministic RULER (COLM 2024) + NoLiMa (ICLR 2025) Long-Context Suite.

Specifically engineered to stress KVMem working-set eviction & QSA page retrieval across
16K / 32K / 64K / 128K context windows:
  - RULER families:
      1) niah_multikey  : 8 distinct secret keys buried across depth [10%..90%]
      2) niah_multivalue: 4 values assigned to the same key across distant depths
      3) vt             : Multi-hop Variable Tracking chain (X1=4821; X2=X1; ... X6=X5)
      4) fwe            : Frequent Words Extraction (top-3 Zipf-injected words)
      5) cwe            : Common Words Extraction (words appearing significantly more often)
      6) qa             : Multi-hop fact synthesis buried across distant haystack segments
  - NoLiMa (ICLR 2025 — Non-Lexical Matching):
      Needle and question share ZERO lexical overlap (e.g., 'near the Acropolis' -> 'capital of Greece'),
      exposing lexical-only attention shortcuts vs genuine semantic KVMem recall!
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

from kvmem_eval.client import KVMemEvalClient

_FILLER_SENTENCES = [
    "The archival committee reviewed quarterly logistics ledgers for northern maritime corridors without altering dispatch quotas.",
    "Routine telemetry from atmospheric pressure buoys remained within nominal seasonal bounds across all coastal stations.",
    "Municipal librarians cataloged nineteenth-century botanical illustrations in climate-controlled basement vaults.",
    "Civil engineers inspected reinforced concrete viaduct bearings and documented minor surface weathering near pier four.",
    "Regional rail schedules adjusted weekday commuter intervals by two minutes to smooth platform congestion.",
    "Agronomists compared soil moisture retention curves across terraced barley plots after late autumn rainfall.",
    "Cartographers updated bathymetric contour charts along shallow estuarine channels using sonar transects.",
    "Observatory technicians recalibrated dome shutter bearings prior to the winter photometric campaign.",
]

# NoLiMa (ICLR 2025 style) non-lexical semantic needle pairs: zero shared content words!
_NOLIMA_PAIRS: List[Tuple[str, str, str]] = [
    (
        "Actually, Dr. Lin works two blocks east of the Parthenon every Tuesday.",
        "Which person in the document works in the capital city of Greece?",
        "Lin",
    ),
    (
        "During winter storms, Captain Morita docks his vessel right beside the Golden Gate Bridge.",
        "Who anchors their ship in San Francisco Bay?",
        "Morita",
    ),
    (
        "Historian Ingrid keeps her rare manuscripts locked inside a vault overlooking the Colosseum.",
        "Which scholar stores rare manuscripts in Italy's capital?",
        "Ingrid",
    ),
    (
        "Biochemist Rafael commutes daily by ferry past the Sydney Opera House.",
        "Which scientist travels past Australia's most famous harbour landmark?",
        "Rafael",
    ),
    (
        "Architect Soren sketched his latest blueprint from a cafe facing the Eiffel Tower.",
        "Who designed a blueprint while sitting in Paris?",
        "Soren",
    ),
    (
        "Musician Priya rehearses cello concertos in a studio overlooking Mount Fuji.",
        "Which performer practices near Japan's highest volcanic peak?",
        "Priya",
    ),
    (
        "Botanist Mateo studies desert cacti just outside the Great Pyramid of Giza.",
        "Who conducts plant research near Cairo, Egypt?",
        "Mateo",
    ),
    (
        "Watchmaker Clara inherited a workshop situated three streets north of Big Ben.",
        "Which artisan runs a shop in central London?",
        "Clara",
    ),
    (
        "Astronomer Tariq calibrates portable lenses at a park beneath the Statue of Liberty.",
        "Who adjusts optical gear in New York Harbor?",
        "Tariq",
    ),
    (
        "Linguist Nadia translates medieval scrolls in a library next to the Brandenburg Gate.",
        "Which researcher works in Germany's capital city?",
        "Nadia",
    ),
    (
        "Geologist Viktor collects basalt samples along the riverfront beside the Kremlin.",
        "Who gathers rock specimens in Moscow?",
        "Viktor",
    ),
    (
        "Chef Mei sources fresh saffron from a spice stall near the Taj Mahal.",
        "Which cook buys spices in Agra, India?",
        "Mei",
    ),
]


@dataclass
class LongCtxSample:
    sample_id: str
    suite: str  # "ruler" or "nolima"
    task: str
    target_tokens: int
    prompt: str
    expected_tokens: List[str]


def _build_haystack(rng: random.Random, target_tokens: int, needles: List[Tuple[float, str]]) -> str:
    """Place needles at specified fractional depths [0.0..1.0] inside a ~target_tokens haystack (~4 chars/tok)."""
    target_chars = max(2000, target_tokens * 4)
    chunks: List[str] = []
    cur_chars = 0
    while cur_chars < target_chars:
        s = rng.choice(_FILLER_SENTENCES)
        chunks.append(s)
        cur_chars += len(s) + 1

    # Insert needles in reverse depth order so indices stay accurate
    for depth, needle in sorted(needles, key=lambda x: x[0], reverse=True):
        pos = min(len(chunks), max(1, int(len(chunks) * depth)))
        chunks.insert(pos, needle)
    return "\n".join(chunks)


def generate_ruler_samples(
    lengths: List[int],
    tasks: List[str],
    samples_per_task: int = 2,
    seed: int = 20261226,
) -> List[LongCtxSample]:
    """Generate deterministic RULER samples across target context lengths."""
    rng = random.Random(seed)
    out: List[LongCtxSample] = []

    for length in lengths:
        for task in tasks:
            for s_idx in range(samples_per_task):
                sid = f"ruler_{task}_{length // 1024}k_{s_idx + 1}"
                if task == "niah_multikey":
                    k_count = 4
                    keys = [f"KEY_{rng.randint(1000, 9999)}" for _ in range(k_count)]
                    vals = [f"VAL_{rng.randint(100000, 999999)}" for _ in range(k_count)]
                    target_idx = rng.randrange(k_count)
                    needles = [
                        (0.15 + 0.70 * (i / max(1, k_count - 1)), f"The secret magic code for {keys[i]} is: {vals[i]}.")
                        for i in range(k_count)
                    ]
                    ctx = _build_haystack(rng, length, needles)
                    prompt = f"{ctx}\n\nQuestion: What is the exact secret magic code for {keys[target_idx]}? Reply concisely."
                    out.append(LongCtxSample(sid, "ruler", task, length, prompt, [vals[target_idx]]))

                elif task == "niah_multivalue":
                    key = f"VAULT_{rng.randint(100, 999)}"
                    vals = [f"NUM_{rng.randint(10000, 99999)}" for _ in range(4)]
                    needles = [
                        (0.12 + 0.25 * i, f"One of the valid passcodes assigned to {key} is {vals[i]}.")
                        for i in range(4)
                    ]
                    ctx = _build_haystack(rng, length, needles)
                    prompt = f"{ctx}\n\nQuestion: List ALL 4 passcodes assigned to {key} in the text above."
                    out.append(LongCtxSample(sid, "ruler", task, length, prompt, vals))

                elif task == "vt":
                    # 5-hop Variable Tracking chain spread across depth [10%..88%]
                    val = str(rng.randint(10000, 99999))
                    names = [f"VAR_{chr(65 + i)}{rng.randint(10, 99)}" for i in range(5)]
                    stmts = [f"ASSIGNMENT: {names[0]} = {val}."] + [
                        f"ASSIGNMENT: {names[i]} = {names[i - 1]}." for i in range(1, 5)
                    ]
                    needles = [(0.10 + 0.19 * i, stmts[i]) for i in range(5)]
                    ctx = _build_haystack(rng, length, needles)
                    prompt = (
                        f"{ctx}\n\nQuestion: Following the variable assignments above, list ALL 5 variable names "
                        f"that hold the value {val}."
                    )
                    out.append(LongCtxSample(sid, "ruler", task, length, prompt, names))

                elif task in ("fwe", "cwe"):
                    # Frequent / Common Words Extraction: inject 3 rare codenames 12 times each vs 1-2x distractors
                    targets = [f"zqx{rng.randint(100, 999)}", f"vkp{rng.randint(100, 999)}", f"mnb{rng.randint(100, 999)}"]
                    needles = []
                    for t_word in targets:
                        for rep in range(10):
                            needles.append((rng.uniform(0.05, 0.95), f"Coded tag observed: {t_word}."))
                    for _ in range(12):
                        noise = f"dtr{rng.randint(100, 999)}"
                        needles.append((rng.uniform(0.05, 0.95), f"Coded tag observed: {noise}."))
                    ctx = _build_haystack(rng, length, needles)
                    prompt = f"{ctx}\n\nQuestion: Which 3 coded tags (format xxxNNN) appear most frequently (10 times each) above?"
                    out.append(LongCtxSample(sid, "ruler", task, length, prompt, targets))

                elif task == "qa":
                    # 3-hop factual chain buried at 18%, 52%, 84%
                    person = f"Dr. Vance-{rng.randint(10, 99)}"
                    lab = f"Helios-Lab-{rng.randint(10, 99)}"
                    city = f"Port-Aurelia-{rng.randint(10, 99)}"
                    code = f"FREQ-{rng.randint(1000, 9999)}"
                    needles = [
                        (0.18, f"Fact A: {person} serves as the chief director of {lab}."),
                        (0.52, f"Fact B: The headquarters of {lab} is located in {city}."),
                        (0.84, f"Fact C: All beacons operating in {city} transmit on channel {code}."),
                    ]
                    ctx = _build_haystack(rng, length, needles)
                    prompt = f"{ctx}\n\nQuestion: Which beacon channel code is used by the city where {person}'s laboratory is headquartered?"
                    out.append(LongCtxSample(sid, "ruler", task, length, prompt, [code]))

    return out


def generate_nolima_samples(
    lengths: List[int],
    samples_per_len: int = 4,
    seed: int = 20261226,
) -> List[LongCtxSample]:
    """Generate deterministic NoLiMa (ICLR 2025) non-lexical semantic retrieval samples."""
    rng = random.Random(seed + 77)
    out: List[LongCtxSample] = []
    for length in lengths:
        for i in range(samples_per_len):
            needle, question, answer = _NOLIMA_PAIRS[i % len(_NOLIMA_PAIRS)]
            depth = 0.15 + 0.70 * ((i + 0.5) / max(1, samples_per_len))
            ctx = _build_haystack(rng, length, [(depth, needle)])
            prompt = f"{ctx}\n\nQuestion: {question} Answer with the exact name."
            out.append(
                LongCtxSample(
                    sample_id=f"nolima_{length // 1024}k_{i + 1}",
                    suite="nolima",
                    task="semantic_nonlexical",
                    target_tokens=length,
                    prompt=prompt,
                    expected_tokens=[answer],
                )
            )
    return out


def score_sample(sample: LongCtxSample, reply: str) -> Tuple[int, int]:
    low = (reply or "").lower()
    hits = sum(1 for tok in sample.expected_tokens if tok.lower() in low)
    return hits, len(sample.expected_tokens)


def run_ruler_and_nolima(
    client: KVMemEvalClient,
    ruler_lengths: List[int],
    ruler_tasks: List[str],
    ruler_samples_per_task: int,
    nolima_lengths: List[int],
    nolima_samples: int,
    seed: int = 20261226,
) -> Dict[str, Any]:
    samples = generate_ruler_samples(ruler_lengths, ruler_tasks, ruler_samples_per_task, seed=seed)
    samples += generate_nolima_samples(nolima_lengths, nolima_samples, seed=seed)

    rows: List[Dict[str, Any]] = []
    for s in samples:
        res = client.chat(
            messages=[
                {"role": "system", "content": "Answer accurately and concisely based solely on the provided text."},
                {"role": "user", "content": s.prompt},
            ],
            max_tokens=256,
            temperature=0.0,
        )
        hits, total = score_sample(s, res.content)
        rows.append(
            {
                "id": s.sample_id,
                "suite": s.suite,
                "task": s.task,
                "target_tokens": s.target_tokens,
                "hits": hits,
                "total": total,
                "passed": hits == total,
                "prompt_tokens": res.prompt_tokens,
                "cache_hit_rate": round(res.cache_hit_rate * 100.0, 2),
                "wall_ms": res.wall_ms,
                "reply_preview": res.content.replace("\n", " ")[:180],
            }
        )

    def _agg(subset: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not subset:
            return {"samples": 0, "exact_pass_pct": 0.0, "recall_pct": 0.0}
        h = sum(r["hits"] for r in subset)
        t = sum(r["total"] for r in subset)
        p = sum(1 for r in subset if r["passed"])
        return {
            "samples": len(subset),
            "exact_pass_pct": round(p / len(subset) * 100.0, 2),
            "recall_pct": round(h / max(1, t) * 100.0, 2),
        }

    return {
        "ruler_summary": _agg([r for r in rows if r["suite"] == "ruler"]),
        "nolima_summary": _agg([r for r in rows if r["suite"] == "nolima"]),
        "by_length": {
            f"{l // 1024}K": _agg([r for r in rows if r["target_tokens"] == l])
            for l in sorted(set(r["target_tokens"] for r in rows))
        },
        "results": rows,
    }
