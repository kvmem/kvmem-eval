#!/usr/bin/env python3
"""Build a strictly balanced 5-subject MMLU-Pro STEM-80 dataset (v2.3 fix for Bug #2).

v2.2's `mmlu_pro_stem_80.jsonl` took the first 80 matching rows from the stream and inadvertently
contained 48 chemistry + 32 math (0 physics, 0 computer science, 0 engineering).
This builder enforces exact stratified sampling: 16 questions per subject across all 5 STEM domains
(`physics`, `chemistry`, `computer science`, `engineering`, `math`) = 80 total, verified with an
explicit balance assertion.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

TARGET_SUBJECTS = ("physics", "chemistry", "computer science", "engineering", "math")


def build_stratified_stem(
    out_path: Path,
    per_subject: int = 16,
    seed: int = 20261227,
) -> Dict[str, Any]:
    from datasets import load_dataset

    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    buckets: Dict[str, List[Dict[str, Any]]] = {s: [] for s in TARGET_SUBJECTS}
    for row in ds:
        cat = str(row.get("category") or "").strip().lower()
        if cat in buckets and len(row.get("options") or []) >= 8:
            buckets[cat].append(
                {
                    "question_id": row.get("question_id"),
                    "category": cat,
                    "question": row["question"],
                    "options": list(row["options"]),
                    "answer": str(row["answer"]).strip().upper(),
                }
            )

    rng = random.Random(seed)
    selected: List[Dict[str, Any]] = []
    for subj in TARGET_SUBJECTS:
        pool = buckets[subj]
        if len(pool) < per_subject:
            raise RuntimeError(f"Insufficient MMLU-Pro rows for {subj}: {len(pool)} < {per_subject}")
        rng.shuffle(pool)
        selected.extend(pool[:per_subject])

    rng.shuffle(selected)
    counts = Counter(r["category"] for r in selected)
    assert len(selected) == per_subject * len(TARGET_SUBJECTS), f"Unexpected total: {len(selected)}"
    assert all(counts[s] == per_subject for s in TARGET_SUBJECTS), f"Imbalanced subjects: {counts}"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in selected:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {"out": str(out_path), "total": len(selected), "counts": dict(counts)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "artifacts" / "datasets_v22_hard" / "mmlu_pro_stem_v23_stratified_80.jsonl",
    )
    ap.add_argument("--per-subject", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261227)
    args = ap.parse_args()
    summary = build_stratified_stem(args.out, per_subject=args.per_subject, seed=args.seed)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
