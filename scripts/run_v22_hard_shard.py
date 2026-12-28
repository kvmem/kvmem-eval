#!/usr/bin/env python3
"""Lightweight v2.2 Hard Anti-Ceiling Shard Runner.

Shards (each ~3–6 min on 1x A100 — zero single-GPU straggler bottleneck!):
  - `if_code_rt` : IFBench-Hard-40 + BigCodeBench-Hard-40 + RT-40 Agent (~5 min)
  - `math_stem`  : Math-Olympiad-90 (AIME 30 + MATH-L5 60) + MMLU-Pro-STEM-80 (~6 min)
  - `ctx128_hard`: LongCtx-Hard-128K (20 samples @ 118K ctx: 12-key Q4 + 10-hop VT + Hard NoLiMa) (~5 min)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict

from kvmem_eval.client import KVMemEvalClient
from kvmem_eval.layer2_benchmarks.hard_v22_suite import (
    run_code_hard_40,
    run_ifbench_hard_40,
    run_longctx_hard_128k,
    run_math_olympiad_90,
    run_rt40_agent,
    run_stem_phd_80,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--shard", choices=["if_code_rt", "math_stem", "math_only", "stem_only", "ctx128_hard", "ifbench_only"], required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--ds-dir", type=Path, default=Path(__file__).resolve().parents[1] / "artifacts" / "datasets_v22_hard")
    ap.add_argument("--max-math-tokens", type=int, default=4096)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    client = KVMemEvalClient(base_url=args.base_url, model=args.model, timeout_sec=420.0)
    t0 = time.monotonic()
    res: Dict[str, Any] = {"tag": args.tag, "shard": args.shard, "model": args.model}

    if args.shard == "if_code_rt":
        res["ifbench_hard_40"] = run_ifbench_hard_40(client)
        res["code_hard_40"] = run_code_hard_40(client, args.ds_dir)
        res["rt40_agent"] = run_rt40_agent(client)
    elif args.shard == "math_stem":
        res["math_olympiad_90"] = run_math_olympiad_90(client, args.ds_dir, max_tokens=args.max_math_tokens)
        res["stem_phd_80"] = run_stem_phd_80(client, args.ds_dir)
    elif args.shard == "math_only":
        res["math_olympiad_90"] = run_math_olympiad_90(client, args.ds_dir, max_tokens=args.max_math_tokens)
    elif args.shard == "stem_only":
        res["stem_phd_80"] = run_stem_phd_80(client, args.ds_dir)
    elif args.shard == "ifbench_only":
        res["ifbench_hard_40"] = run_ifbench_hard_40(client)
    else:
        res["longctx_hard_128k"] = run_longctx_hard_128k(client)

    res["elapsed_s"] = round(time.monotonic() - t0, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{args.tag}/{args.shard}] DONE in {res['elapsed_s']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
