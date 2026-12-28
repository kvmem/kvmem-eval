"""Layer 1 Evaluator: Multi-Domain KLD, P95/P99 KLD, Top-1 & Top-5 Agreement, ΔPPL & Quantization Bias Index (QBI).

Supports 3 backends under a single unified output schema:
  1) `llama-perplexity`: Native exact full-vocab KLD + Top-1/Top-5 Agreement (`llama-perplexity --kl-divergence`)
  2) `openai-echo`: Cross-engine evaluation against ANY OpenAI server (llama.cpp, ninfer, vLLM, TabbyAPI)
  3) `hf-torch`: Direct PyTorch evaluation against `.ref_topk.npz` BF16 cache
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from kvmem_eval.client import KVMemEvalClient


def compute_distribution_metrics(
    ref_top_logprobs: np.ndarray,
    cand_top_logprobs_on_ref_ids: np.ndarray,
    ref_top1_ids: np.ndarray,
    cand_top1_ids: np.ndarray,
    cand_top5_ids: Optional[np.ndarray],
    ref_target_logprobs: np.ndarray,
    cand_target_logprobs: np.ndarray,
    eps: float = 1e-12,
) -> Dict[str, float]:
    """Compute exact/truncated KL(P_ref || P_cand), percentile KLD, Top-1/Top-5 Agreement, and ΔPPL.

    Parameters
    ----------
    ref_top_logprobs : [N, K] float array of log P_ref(v) on top-K support
    cand_top_logprobs_on_ref_ids : [N, K] float array of log P_cand(v) evaluated at those same token IDs
    ref_top1_ids : [N] argmax token IDs under BF16 reference
    cand_top1_ids : [N] argmax token IDs under quantized/candidate model
    cand_top5_ids : optional [N, 5] top-5 token IDs under candidate model
    ref_target_logprobs : [N] log P_ref(y_t) on ground-truth next tokens
    cand_target_logprobs : [N] log P_cand(y_t) on ground-truth next tokens
    """
    p_ref = np.exp(ref_top_logprobs.astype(np.float64))
    p_cand = np.exp(cand_top_logprobs_on_ref_ids.astype(np.float64))

    # Account for residual tail probability mass outside top-K support so KL stays non-negative & calibrated
    tail_ref = np.clip(1.0 - np.sum(p_ref, axis=-1), 0.0, 1.0)
    tail_cand = np.clip(1.0 - np.sum(p_cand, axis=-1), eps, 1.0)

    kl_head = np.sum(p_ref * (np.log(np.clip(p_ref, eps, 1.0)) - np.log(np.clip(p_cand, eps, 1.0))), axis=-1)
    kl_tail = np.where(tail_ref > eps, tail_ref * (np.log(np.clip(tail_ref, eps, 1.0)) - np.log(tail_cand)), 0.0)
    kl_per_pos = np.maximum(0.0, kl_head + kl_tail)

    top1_agree = float(np.mean(ref_top1_ids == cand_top1_ids)) * 100.0
    if cand_top5_ids is not None and cand_top5_ids.ndim == 2:
        top5_agree = float(np.mean(np.any(cand_top5_ids == ref_top1_ids[:, None], axis=-1))) * 100.0
    else:
        top5_agree = float("nan")

    ref_ppl = float(np.exp(-np.mean(ref_target_logprobs.astype(np.float64))))
    cand_ppl = float(np.exp(-np.mean(cand_target_logprobs.astype(np.float64))))
    delta_ppl_pct = ((cand_ppl - ref_ppl) / max(ref_ppl, eps)) * 100.0

    return {
        "positions": int(ref_top1_ids.shape[0]),
        "mean_kld": round(float(np.mean(kl_per_pos)), 6),
        "median_kld": round(float(np.median(kl_per_pos)), 6),
        "p95_kld": round(float(np.percentile(kl_per_pos, 95)), 6),
        "p99_kld": round(float(np.percentile(kl_per_pos, 99)), 6),
        "top1_agreement_pct": round(top1_agree, 3),
        "top5_agreement_pct": round(top5_agree, 3) if not math.isnan(top5_agree) else None,
        "ref_ppl": round(ref_ppl, 4),
        "cand_ppl": round(cand_ppl, 4),
        "delta_ppl_pct": round(delta_ppl_pct, 3),
    }


ANCHOR_DOMAINS = {"en_wiki", "self_cot_trace"}


def compute_qbi_summary(per_domain: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Compute cross-domain aggregates + Quantization Bias Index (QBI) + Calibration Overfit Gap (COG).

    - QBI = max_d(mean_kld_d) / min_d(mean_kld_d): measures cross-domain unevenness.
    - COG = mean(KLD on unseen held-out domains) / KLD(en_wiki): directly exposes whether
      a quantizer overfit English WikiText-2 calibration data while degrading unseen domains!
    """
    valid = {d: v for d, v in per_domain.items() if isinstance(v, dict) and v.get("mean_kld") is not None}
    if not valid:
        return {}
    klds = {d: float(v["mean_kld"]) for d, v in valid.items()}
    top1s = {d: float(v["top1_agreement_pct"]) for d, v in valid.items() if v.get("top1_agreement_pct") is not None}

    worst_dom = max(klds, key=lambda d: klds[d])
    best_dom = min(klds, key=lambda d: klds[d])
    min_kld = max(klds[best_dom], 1e-6)
    qbi = klds[worst_dom] / min_kld

    mean_kld_macro = sum(klds.values()) / len(klds)
    mean_top1_macro = (sum(top1s.values()) / len(top1s)) if top1s else None

    heldout_klds = [k for d, k in klds.items() if d not in ANCHOR_DOMAINS]
    heldout_top1s = [t for d, t in top1s.items() if d not in ANCHOR_DOMAINS]
    heldout_macro_kld = (sum(heldout_klds) / len(heldout_klds)) if heldout_klds else mean_kld_macro
    heldout_macro_top1 = (sum(heldout_top1s) / len(heldout_top1s)) if heldout_top1s else mean_top1_macro
    wiki_kld = klds.get("en_wiki")
    cog_reliable = bool(wiki_kld is not None and wiki_kld >= 0.005)
    cog = (heldout_macro_kld / max(wiki_kld, 1e-6)) if wiki_kld is not None else None
    delta_gap = (heldout_macro_kld - wiki_kld) if wiki_kld is not None else None

    bias_ratios = {d: round(k / max(mean_kld_macro, 1e-6), 3) for d, k in klds.items()}
    return {
        "domains_evaluated": len(valid),
        "heldout_domains_evaluated": len(heldout_klds),
        "macro_mean_kld": round(mean_kld_macro, 6),
        "macro_top1_agreement_pct": round(mean_top1_macro, 3) if mean_top1_macro is not None else None,
        "anchor_wiki_kld": round(wiki_kld, 6) if wiki_kld is not None else None,
        "heldout_macro_kld": round(heldout_macro_kld, 6),
        "heldout_macro_top1_pct": round(heldout_macro_top1, 3) if heldout_macro_top1 is not None else None,
        "heldout_minus_wiki_gap": round(delta_gap, 6) if delta_gap is not None else None,
        "calibration_overfit_gap_cog": round(cog, 3) if cog is not None else None,
        "cog_reliable": cog_reliable,
        "worst_domain": worst_dom,
        "worst_domain_kld": round(klds[worst_dom], 6),
        "best_domain": best_dom,
        "best_domain_kld": round(klds[best_dom], 6),
        "quantization_bias_index_qbi": round(qbi, 3),
        "domain_bias_ratio_vs_macro": bias_ratios,
    }


def compute_calibration_shift(
    cand_per_domain: Dict[str, Dict[str, Any]],
    baseline_per_domain: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Compare a calibrated quant against an uncalibrated/diverse same-bitrate baseline.

    Positive % on a domain means candidate has HIGHER KLD (worse) than baseline.
    """
    shifts: Dict[str, float] = {}
    for d, v in cand_per_domain.items():
        if d in baseline_per_domain and v.get("mean_kld") is not None and baseline_per_domain[d].get("mean_kld") is not None:
            kc = float(v["mean_kld"])
            kb = max(float(baseline_per_domain[d]["mean_kld"]), 1e-6)
            shifts[d] = round(((kc - kb) / kb) * 100.0, 2)
    heldout_vals = [v for d, v in shifts.items() if d not in ANCHOR_DOMAINS]
    wiki_shift = shifts.get("en_wiki")
    worst_shift_dom = max(shifts, key=lambda d: shifts[d]) if shifts else None
    return {
        "per_domain_shift_pct": shifts,
        "wiki_shift_pct": wiki_shift,
        "heldout_mean_shift_pct": round(sum(heldout_vals) / max(1, len(heldout_vals)), 2) if heldout_vals else None,
        "worst_regressed_domain": worst_shift_dom,
        "worst_regressed_pct": shifts[worst_shift_dom] if worst_shift_dom else None,
    }


def parse_llama_perplexity_kld_output(output_text: str) -> Dict[str, Any]:
    """Parse exact metrics emitted by `llama-perplexity --kl-divergence`."""
    def _find(pattern: str) -> Optional[float]:
        m = re.search(pattern, output_text, re.IGNORECASE)
        return float(m.group(1)) if m else None

    mean_kld = _find(r"Mean\s+KLD:\s*([0-9.]+)")
    median_kld = _find(r"Median\s+KLD:\s*([0-9.]+)")
    p99_kld = _find(r"99(?:\.0)?%\s+KLD:\s*([0-9.]+)")
    p95_kld = _find(r"95(?:\.0)?%\s+KLD:\s*([0-9.]+)")
    max_kld = _find(r"Maximum\s+KLD:\s*([0-9.]+)")
    rms_dp = _find(r"RMS\s+Δp\s*:\s*([0-9.]+)")
    top1 = _find(r"Same\s+top\s+p:\s*([0-9.]+)")
    ref_ppl = _find(r"(?:Mean\s+PPL\(base\)|Base\s+PPL)\s*:\s*([0-9.]+)")
    cand_ppl = _find(r"(?:Mean\s+PPL\(Q\)|Quant\s+PPL|Model\s+PPL|Final\s+PPL)\s*:\s*([0-9.]+)")
    ppl_ratio = _find(r"Mean\s+PPL\(Q\)/PPL\(base\)\s*:\s*([0-9.]+)")
    delta_ppl = _find(r"Delta\s+PPL:\s*([+-]?[0-9.]+)%")
    if delta_ppl is None and ppl_ratio is not None:
        delta_ppl = (ppl_ratio - 1.0) * 100.0
    elif delta_ppl is None and ref_ppl and cand_ppl:
        delta_ppl = ((cand_ppl - ref_ppl) / ref_ppl) * 100.0

    return {
        "mean_kld": round(mean_kld, 6) if mean_kld is not None else None,
        "median_kld": round(median_kld, 6) if median_kld is not None else None,
        "p95_kld": round(p95_kld, 6) if p95_kld is not None else None,
        "p99_kld": round(p99_kld, 6) if p99_kld is not None else None,
        "max_kld": round(max_kld, 6) if max_kld is not None else None,
        "rms_delta_p_pct": round(rms_dp, 3) if rms_dp is not None else None,
        "top1_agreement_pct": round(top1, 3) if top1 is not None else None,
        "ref_ppl": round(ref_ppl, 4) if ref_ppl is not None else None,
        "cand_ppl": round(cand_ppl, 4) if cand_ppl is not None else None,
        "delta_ppl_pct": round(delta_ppl, 3) if delta_ppl is not None else None,
    }


def eval_via_llama_perplexity(
    perplexity_bin: str,
    cand_gguf: str,
    corpus_dir: Path,
    ref_dir: Path,
    domains: List[str],
    ctx_size: int = 512,
    n_gpu_layers: int = 99,
    chunks: int = 12,
) -> Dict[str, Any]:
    per_domain: Dict[str, Any] = {}
    for dom_id in domains:
        txt_path = corpus_dir / f"{dom_id}.txt"
        ref_bin = ref_dir / f"{dom_id}.kld.bin"
        if not ref_bin.exists():
            raise FileNotFoundError(f"Missing BF16 KLD reference: {ref_bin} (run dump_bf16_ref.py first)")
        cmd = [
            perplexity_bin,
            "-m",
            cand_gguf,
            "-f",
            str(txt_path),
            "-c",
            str(ctx_size),
            "--chunks",
            str(chunks),
            "-ngl",
            str(n_gpu_layers),
            "--kl-divergence-base",
            str(ref_bin),
            "--kl-divergence",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        combined = proc.stdout + "\n" + proc.stderr
        per_domain[dom_id] = parse_llama_perplexity_kld_output(combined)
    return {
        "backend": "llama-perplexity",
        "candidate_model": cand_gguf,
        "per_domain": per_domain,
        "summary": compute_qbi_summary(per_domain),
    }


def eval_via_openai_echo(
    base_url: str,
    model: str,
    corpus_dir: Path,
    ref_dir: Path,
    domains: List[str],
    top_k: int = 20,
) -> Dict[str, Any]:
    """Cross-engine KLD + Top-1 Agreement evaluation using /v1/completions echo=True logprobs."""
    client = KVMemEvalClient(base_url=base_url, model=model)
    ref_meta = json.loads((ref_dir / "ref_manifest.json").read_text(encoding="utf-8"))
    chunk_chars = int(ref_meta.get("chunk_chars", 6000))

    per_domain: Dict[str, Any] = {}
    for dom_id in domains:
        text = (corpus_dir / f"{dom_id}.txt").read_text(encoding="utf-8")
        ref_records = json.loads((ref_dir / f"{dom_id}.ref_echo.json").read_text(encoding="utf-8"))
        chunks = [text[i : i + chunk_chars] for i in range(0, len(text), chunk_chars)]

        kl_vals: List[float] = []
        top1_hits = 0
        top5_hits = 0
        total_pos = 0
        ref_nlls: List[float] = []
        cand_nlls: List[float] = []

        for c_idx, (chunk, ref_rec) in enumerate(zip(chunks, ref_records)):
            resp = client.completions_echo_logprobs(chunk, top_logprobs=top_k)
            lp = (resp.get("choices") or [{}])[0].get("logprobs") or {}
            cand_token_lps = lp.get("token_logprobs") or []
            cand_top_lps = lp.get("top_logprobs") or []
            ref_token_lps = ref_rec.get("token_logprobs") or []
            ref_top_lps = ref_rec.get("top_logprobs") or []

            n = min(len(ref_top_lps), len(cand_top_lps))
            for i in range(1, n):  # skip BOS position 0
                rt = ref_top_lps[i]
                ct = cand_top_lps[i]
                if not isinstance(rt, dict) or not isinstance(ct, dict) or not rt or not ct:
                    continue
                ref_sorted = sorted(rt.items(), key=lambda kv: kv[1], reverse=True)
                cand_sorted = sorted(ct.items(), key=lambda kv: kv[1], reverse=True)
                ref_top1 = ref_sorted[0][0]
                cand_top1 = cand_sorted[0][0]
                cand_top5 = {k for k, _ in cand_sorted[:5]}
                if ref_top1 == cand_top1:
                    top1_hits += 1
                if ref_top1 in cand_top5:
                    top5_hits += 1
                total_pos += 1

                # Conservative floor for tokens falling outside candidate top-K
                cand_min_lp = min(ct.values()) - 2.0
                kl_i = 0.0
                p_ref_sum = 0.0
                p_cand_sum = 0.0
                for tok, rlp in ref_sorted:
                    pr = math.exp(rlp)
                    clp = ct.get(tok, cand_min_lp)
                    pc = math.exp(clp)
                    p_ref_sum += pr
                    p_cand_sum += pc
                    kl_i += pr * (rlp - clp)
                tail_r = max(0.0, 1.0 - p_ref_sum)
                tail_c = max(1e-12, 1.0 - min(p_cand_sum, 1.0 - 1e-12))
                if tail_r > 1e-12:
                    kl_i += tail_r * (math.log(tail_r) - math.log(tail_c))
                kl_vals.append(max(0.0, kl_i))

                if i < len(ref_token_lps) and i < len(cand_token_lps):
                    if ref_token_lps[i] is not None and cand_token_lps[i] is not None:
                        ref_nlls.append(-float(ref_token_lps[i]))
                        cand_nlls.append(-float(cand_token_lps[i]))

        arr = np.array(kl_vals, dtype=np.float64) if kl_vals else np.array([0.0])
        ref_ppl = float(np.exp(np.mean(ref_nlls))) if ref_nlls else 0.0
        cand_ppl = float(np.exp(np.mean(cand_nlls))) if cand_nlls else 0.0
        per_domain[dom_id] = {
            "positions": total_pos,
            "mean_kld": round(float(np.mean(arr)), 6),
            "median_kld": round(float(np.median(arr)), 6),
            "p95_kld": round(float(np.percentile(arr, 95)), 6),
            "p99_kld": round(float(np.percentile(arr, 99)), 6),
            "top1_agreement_pct": round((top1_hits / max(1, total_pos)) * 100.0, 3),
            "top5_agreement_pct": round((top5_hits / max(1, total_pos)) * 100.0, 3),
            "ref_ppl": round(ref_ppl, 4),
            "cand_ppl": round(cand_ppl, 4),
            "delta_ppl_pct": round(((cand_ppl - ref_ppl) / max(ref_ppl, 1e-9)) * 100.0, 3),
        }

    return {
        "backend": "openai-echo",
        "candidate_model": model,
        "per_domain": per_domain,
        "summary": compute_qbi_summary(per_domain),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate Layer 1 KLD / Top-1 Agreement / Domain Quantization Bias")
    ap.add_argument("--backend", choices=["llama-perplexity", "openai-echo"], required=True)
    ap.add_argument("--corpus-dir", type=Path, required=True)
    ap.add_argument("--ref-dir", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--perplexity-bin", default="llama-perplexity")
    ap.add_argument("--ctx-size", type=int, default=512)
    ap.add_argument("--chunks", type=int, default=12)
    ap.add_argument("--domains", default="", help="Comma-separated subset of domains (default: all)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    manifest = json.loads((args.corpus_dir / "corpus_manifest.json").read_text(encoding="utf-8"))
    domains = [d.strip() for d in args.domains.split(",") if d.strip()] if args.domains else list(manifest["domains"].keys())

    if args.backend == "llama-perplexity":
        res = eval_via_llama_perplexity(
            args.perplexity_bin,
            args.model,
            args.corpus_dir,
            args.ref_dir,
            domains,
            ctx_size=args.ctx_size,
            chunks=args.chunks,
        )
    else:
        res = eval_via_openai_echo(args.base_url, args.model, args.corpus_dir, args.ref_dir, domains)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved Layer 1 fidelity report to {args.out}")
    print(json.dumps(res["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
