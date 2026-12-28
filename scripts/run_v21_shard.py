#!/usr/bin/env python3
"""Lightweight v2.1 Shard Executor for Multi-GPU Parallel Fan-Out (Zero Straggler Bottleneck).

Supported shards:
  - `ctx128_rt20` : 128K RULER (niah_multikey, vt, qa) + 128K NoLiMa (4 samples) + RT-20 Adversarial Agent
  - `think_acad`  : Expanded Academic (AIME24 full 30 + GPQA 25 + MATH-500 60) with thinking enabled/aligned
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List

from kvmem_eval.client import KVMemEvalClient
from kvmem_eval.layer2_benchmarks.ruler_nolima import generate_nolima_samples, generate_ruler_samples
from kvmem_eval.layer2_benchmarks.rt20_agent import run_rt20_suite


def _run_128k_ruler_nolima(client: KVMemEvalClient) -> Dict[str, Any]:
    ruler_samples = generate_ruler_samples(lengths=[131072], tasks=["niah_multikey", "vt", "qa"], samples_per_task=2, seed=20261227)
    nolima_samples = generate_nolima_samples(lengths=[131072], samples_per_len=4, seed=20261227)

    def _eval(samples):
        rows = []
        for s in samples:
            t0 = time.monotonic()
            resp = client.chat([{"role": "user", "content": s.prompt}], max_tokens=192, temperature=0.0)
            txt = (resp.content or "").strip()
            hits = sum(1 for tok in s.expected_tokens if tok.lower() in txt.lower())
            rec = hits / max(1, len(s.expected_tokens))
            rows.append({
                "id": s.sample_id,
                "task": s.task,
                "exact_pass": rec >= 1.0,
                "recall": round(rec, 4),
                "wall_s": round(time.monotonic() - t0, 1),
                "reply_preview": txt[:120],
            })
        n = max(1, len(rows))
        return {
            "samples": len(rows),
            "exact_pass_pct": round(sum(1 for r in rows if r["exact_pass"]) / n * 100.0, 2),
            "recall_pct": round(sum(r["recall"] for r in rows) / n * 100.0, 2),
            "avg_wall_s": round(sum(r["wall_s"] for r in rows) / n, 1),
            "details": rows,
        }

    return {
        "ruler_128k": _eval(ruler_samples),
        "nolima_128k": _eval(nolima_samples),
    }


def _extract_boxed_or_last(text: str) -> str:
    m = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if m:
        return m[-1].strip()
    nums = re.findall(r"-?\d+(?:\.\d+)?", text)
    return nums[-1].strip() if nums else text.strip()[-24:]


def _norm_ans(s: str) -> str:
    s = s.strip().replace("$", "").replace(",", "").replace(" ", "")
    s = re.sub(r"^0+(\d)", r"\1", s)
    return s.lower()


def _run_expanded_academic(client: KVMemEvalClient, datasets_dir: Path, max_tokens: int = 2048) -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    # 1. Full AIME 2024 (30 problems)
    aime_path = datasets_dir / "aime_full30.jsonl"
    if aime_path.exists():
        rows = [json.loads(l) for l in aime_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        ok = 0
        for r in rows:
            prompt = f"Solve this competition math problem carefully. Put your final integer answer inside \\boxed{{}}.\n\n{r['problem']}"
            resp = client.chat([{"role": "user", "content": prompt}], max_tokens=max_tokens, temperature=0.0)
            pred = _extract_boxed_or_last(resp.content or "")
            if _norm_ans(pred) == _norm_ans(str(r["answer"])):
                ok += 1
        out["aime_full30"] = {"passed": ok, "total": len(rows), "accuracy_pct": round(ok / max(1, len(rows)) * 100.0, 2)}

    # 2. GPQA-Diamond (25 problems)
    gpqa_path = datasets_dir.parent / "datasets" / "gpqa_diamond.jsonl"
    if gpqa_path.exists():
        rows = [json.loads(l) for l in gpqa_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        ok = 0
        for r in rows:
            prompt = f"{r['prompt']}\n\nReason carefully and end with `Answer: X` where X is A, B, C, or D."
            resp = client.chat([{"role": "user", "content": prompt}], max_tokens=max_tokens, temperature=0.0)
            txt = resp.content or ""
            m = re.findall(r"(?:Answer|Final Answer)\s*[:：]\s*\**([A-D])\b", txt, re.IGNORECASE)
            pred = m[-1].upper() if m else (re.findall(r"\b([A-D])\b", txt[-80:]) or [""])[-1].upper()
            if pred == str(r["answer"]).strip().upper():
                ok += 1
        out["gpqa_25"] = {"passed": ok, "total": len(rows), "accuracy_pct": round(ok / max(1, len(rows)) * 100.0, 2)}

    # 3. Expanded MATH-500 (60 problems)
    math_path = datasets_dir / "math500_60.jsonl"
    if math_path.exists():
        rows = [json.loads(l) for l in math_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        ok = 0
        for r in rows:
            prompt = f"Solve this math problem and put your final simplified answer inside \\boxed{{}}.\n\n{r['problem']}"
            resp = client.chat([{"role": "user", "content": prompt}], max_tokens=max_tokens, temperature=0.0)
            pred = _extract_boxed_or_last(resp.content or "")
            if _norm_ans(pred) == _norm_ans(str(r["answer"])):
                ok += 1
        out["math500_60"] = {"passed": ok, "total": len(rows), "accuracy_pct": round(ok / max(1, len(rows)) * 100.0, 2)}

    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--shard", choices=["ctx128_rt20", "think_acad"], required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--datasets-dir", type=Path, default=Path(__file__).resolve().parents[1] / "artifacts" / "datasets_v21")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    client = KVMemEvalClient(base_url=args.base_url, model=args.model, timeout_s=420)
    t0 = time.monotonic()
    payload: Dict[str, Any] = {"tag": args.tag, "shard": args.shard, "model": args.model}

    if args.shard == "ctx128_rt20":
        payload["long_ctx_128k"] = _run_128k_ruler_nolima(client)
        payload["rt20_agent"] = run_rt20_suite(client, max_tokens=512)
    else:
        payload["expanded_academic"] = _run_expanded_academic(client, args.datasets_dir, max_tokens=args.max_tokens)

    payload["elapsed_s"] = round(time.monotonic() - t0, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{args.tag}/{args.shard}] DONE in {payload['elapsed_s']}s -> {args.out}")


if __name__ == "__main__":
    main()
