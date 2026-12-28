#!/usr/bin/env python3
"""KVMem-Eval Unified CLI Orchestrator.

Subcommands:
  list-benchmarks  Show full 4-layer catalog (venues, quantization sensitivity & tier budgets)
  build-corpus     Build and SHA-256 lock the 8-domain Layer 1 fidelity corpus
  dump-ref         Dump BF16 reference logits once (llama-perplexity / hf-torch / openai-echo)
  run              Execute smoke / standard / deep tier against a target model/engine
  compare          Compare 2+ run directories -> Radar Chart + Pareto Plot + Canary Wall + EVAL_REPORT.md
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import yaml

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kvmem_eval.client import KVMemEvalClient
from kvmem_eval.layer1_fidelity.corpus_builder import build_corpus
from kvmem_eval.layer1_fidelity.dump_bf16_ref import dump_via_hf_torch, dump_via_llama_perplexity, dump_via_openai_echo
from kvmem_eval.layer1_fidelity.eval_kld_top1 import eval_via_llama_perplexity, eval_via_openai_echo
from kvmem_eval.layer2_benchmarks.academic_adapters import BENCHMARK_REGISTRY, run_academic_benchmark
from kvmem_eval.layer2_benchmarks.agent_redteam import run_builtin_tool_chain, run_rt100_bridge
from kvmem_eval.layer2_benchmarks.ifeval_strict import run_ifeval
from kvmem_eval.layer2_benchmarks.ruler_nolima import run_ruler_and_nolima
from kvmem_eval.layer3_canaries.run_canaries import PROMPTS_MANIFEST, run_canaries
from kvmem_eval.layer4_telemetry.telemetry_gate import run_telemetry_gate

SUITES_YAML = ROOT / "configs" / "suites.yaml"


def cmd_list_benchmarks(_args: argparse.Namespace) -> None:
    cfg = yaml.safe_load(SUITES_YAML.read_text(encoding="utf-8"))
    print("=== KVMem-Eval Standardized 4-Layer Catalog (v1.0) ===\n")
    print("[Layer 1: 8-Domain Distribution Fidelity (KLD + Top-1/Top-5 + P99 KLD + QBI)]")
    for d in cfg["layer1_domains"]:
        print(f"  - {d['id']:18s} | {d['name']:38s} | {d['bias_signal']}")

    print("\n[Layer 2: Top-Conference & Community Objective Benchmarks]")
    print("  - ruler_nolima       | RULER (COLM 2024) + NoLiMa (ICLR 2025)  | Built-in deterministic 16K–128K generator")
    print("  - ifeval_strict      | IFEval (Google) 25 programmatic tasks   | Built-in zero-judge constraint verifier")
    for k, sp in BENCHMARK_REGISTRY.items():
        print(f"  - {k:18s} | {sp.name:28s} ({sp.venue}) | {sp.quant_sensitivity}")
    print("  - agent_rt100        | Multi-turn Tool Chain + RT-Core-20/100  | Real tool loops & Layer 1 stress bridge")

    print("\n[Layer 3: Frozen Golden Canaries (C1–C8, with Headless Chrome CDP & Hidden Tests)]")
    canaries = json.loads(PROMPTS_MANIFEST.read_text(encoding="utf-8"))["canaries"]
    for cid, c in canaries.items():
        print(f"  - {cid:22s} | {c['kind']:20s} | {c['title']}")

    print("\n[Efficiency Tiers]")
    for tname, tcfg in cfg["tiers"].items():
        print(f"  - --tier {tname:8s} (~{tcfg['est_minutes_1xa100']:2d} min on 1x A100) : {tcfg['description']}")


def cmd_build_corpus(args: argparse.Namespace) -> None:
    manifest = build_corpus(Path(args.out_dir), SUITES_YAML, profile=args.profile, source=args.source)
    print(f"Built {len(manifest['domains'])} locked domains -> {args.out_dir}/corpus_manifest.json")


def cmd_dump_ref(args: argparse.Namespace) -> None:
    corpus_dir = Path(args.corpus_dir)
    manifest = json.loads((corpus_dir / "corpus_manifest.json").read_text(encoding="utf-8"))
    domains = list(manifest["domains"].keys())
    if args.backend == "llama-perplexity":
        res = dump_via_llama_perplexity(args.perplexity_bin, args.model, corpus_dir, Path(args.ref_dir), domains)
    elif args.backend == "openai-echo":
        res = dump_via_openai_echo(args.base_url, args.model, corpus_dir, Path(args.ref_dir), domains)
    else:
        res = dump_via_hf_torch(args.model, corpus_dir, Path(args.ref_dir), domains)
    print(json.dumps(res, indent=2, ensure_ascii=False))


def cmd_run(args: argparse.Namespace) -> None:
    cfg = yaml.safe_load(SUITES_YAML.read_text(encoding="utf-8"))
    tier_cfg = cfg["tiers"][args.tier]
    seed = int(cfg.get("seed", 20261226))
    selected_layers = set(int(x) for x in args.layers.split(",") if x.strip())

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: Dict[str, Any] = {
        "tag": args.tag,
        "model": args.model,
        "tier": args.tier,
        "base_url": args.base_url,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    if args.dry_run:
        summary["dry_run"] = True
        summary["planned_layers"] = sorted(selected_layers)
        summary["tier_config"] = tier_cfg
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[DRY-RUN] Validated tier '{args.tier}' for tag '{args.tag}' -> {out_dir}/summary.json")
        return

    client = KVMemEvalClient(
        base_url=args.base_url,
        model=args.model,
        reasoning_effort=args.reasoning_effort or None,
    )

    # Layer 1: 8-Domain KLD & Top-1 Agreement
    if 1 in selected_layers and tier_cfg["layer1"]["enabled"] and args.ref_dir and args.corpus_dir:
        doms = tier_cfg["layer1"]["domains"]
        if args.l1_backend == "llama-perplexity":
            summary["layer1"] = eval_via_llama_perplexity(
                args.perplexity_bin, args.gguf_path or args.model, Path(args.corpus_dir), Path(args.ref_dir), doms
            )
        else:
            summary["layer1"] = eval_via_openai_echo(args.base_url, args.model, Path(args.corpus_dir), Path(args.ref_dir), doms)

    # Layer 2: Authoritative Capability Benchmarks
    if 2 in selected_layers:
        l2_cfg = tier_cfg["layer2"]
        l2_out: Dict[str, Any] = {}
        l2_out["ruler_nolima"] = run_ruler_and_nolima(
            client,
            ruler_lengths=l2_cfg["ruler_lengths"],
            ruler_tasks=l2_cfg["ruler_tasks"],
            ruler_samples_per_task=l2_cfg["ruler_samples_per_task"],
            nolima_lengths=l2_cfg["nolima_lengths"],
            nolima_samples=l2_cfg["nolima_samples"],
            seed=seed,
        )
        l2_out["ifeval"] = run_ifeval(client, count=l2_cfg["ifeval_count"])
        l2_out["builtin_tool_chain"] = run_builtin_tool_chain(client)
        l2_out["academic"] = {}
        data_root = Path(args.data_root) if args.data_root else None
        for bkey, limit in l2_cfg["academic_tasks"].items():
            l2_out["academic"][bkey] = run_academic_benchmark(
                client, bkey, limit=limit, data_root=data_root, seed=seed, allow_hf_download=args.allow_hf_download
            )
        if args.run_rt100:
            l2_out["rt_bridge"] = run_rt100_bridge(args.base_url, out_dir / "rt100", rt_core_count=l2_cfg["rt_core_count"])
        summary["layer2"] = l2_out

    # Layer 3: Golden Canaries (C1–C8)
    if 3 in selected_layers:
        l3_cfg = tier_cfg["layer3"]
        summary["layer3"] = run_canaries(
            client,
            canary_ids=l3_cfg["canaries"],
            out_dir=out_dir / "layer3_canaries",
            run_cdp_verify=l3_cfg["run_cdp_verify"] and not args.no_cdp,
            run_multimodal=l3_cfg["run_multimodal"] and not args.no_multimodal,
        )

    # Layer 4: Telemetry Gate
    if 4 in selected_layers and tier_cfg["layer4"]["enabled"]:
        l4_cfg = tier_cfg["layer4"]
        summary["layer4"] = run_telemetry_gate(
            client,
            prefill_lengths=l4_cfg["prefill_lengths"],
            decode_tokens=l4_cfg["decode_tokens"],
            vram_pressure_len=l4_cfg["vram_pressure_len"],
        )

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Completed tier '{args.tier}' for '{args.tag}' -> {out_dir}/summary.json")


def cmd_compare(args: argparse.Namespace) -> None:
    from kvmem_eval.report.generate_report import generate_comparison_report

    report = generate_comparison_report([Path(p) for p in args.run_dirs], Path(args.out_dir))
    print(f"Generated multi-model comparison report -> {report}")


def main() -> None:
    ap = argparse.ArgumentParser(prog="kvmem-eval", description="KVMem-Eval Standardized Cross-Model & Quantization Suite")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list-benchmarks", help="Print the complete 4-layer catalog")
    p_list.set_defaults(func=cmd_list_benchmarks)

    p_corp = sub.add_parser("build-corpus", help="Build 8-domain SHA-256 locked Layer 1 corpus")
    p_corp.add_argument("--out-dir", required=True)
    p_corp.add_argument("--profile", choices=["smoke_chars", "standard_chars"], default="standard_chars")
    p_corp.add_argument("--source", choices=["auto", "hf", "builtin"], default="auto")
    p_corp.set_defaults(func=cmd_build_corpus)

    p_ref = sub.add_parser("dump-ref", help="Dump BF16 reference logits once per base model")
    p_ref.add_argument("--backend", choices=["llama-perplexity", "openai-echo", "hf-torch"], required=True)
    p_ref.add_argument("--corpus-dir", required=True)
    p_ref.add_argument("--ref-dir", required=True)
    p_ref.add_argument("--model", required=True)
    p_ref.add_argument("--base-url", default="http://127.0.0.1:18088")
    p_ref.add_argument("--perplexity-bin", default="llama-perplexity")
    p_ref.set_defaults(func=cmd_dump_ref)

    p_run = sub.add_parser("run", help="Run smoke / standard / deep tier evaluation")
    p_run.add_argument("--tier", choices=["smoke", "standard", "deep"], default="standard")
    p_run.add_argument("--layers", default="1,2,3,4", help="Comma-separated layers to run, e.g. 1,2,3,4")
    p_run.add_argument("--tag", required=True, help="Human-readable run tag, e.g. exl3_3.5bpw")
    p_run.add_argument("--model", default="default")
    p_run.add_argument("--base-url", default="http://127.0.0.1:18088")
    p_run.add_argument("--out-dir", required=True)
    p_run.add_argument("--corpus-dir", default="")
    p_run.add_argument("--ref-dir", default="")
    p_run.add_argument("--l1-backend", choices=["llama-perplexity", "openai-echo"], default="llama-perplexity")
    p_run.add_argument("--perplexity-bin", default="llama-perplexity")
    p_run.add_argument("--gguf-path", default="")
    p_run.add_argument("--data-root", default="")
    p_run.add_argument("--reasoning-effort", default="low")
    p_run.add_argument("--allow-hf-download", action="store_true")
    p_run.add_argument("--run-rt100", action="store_true")
    p_run.add_argument("--no-cdp", action="store_true")
    p_run.add_argument("--no-multimodal", action="store_true")
    p_run.add_argument("--dry-run", action="store_true")
    p_run.set_defaults(func=cmd_run)

    p_cmp = sub.add_parser("compare", help="Generate Radar Chart, Pareto Plot, Canary Wall & EVAL_REPORT.md")
    p_cmp.add_argument("run_dirs", nargs="+")
    p_cmp.add_argument("--out-dir", required=True)
    p_cmp.set_defaults(func=cmd_compare)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
