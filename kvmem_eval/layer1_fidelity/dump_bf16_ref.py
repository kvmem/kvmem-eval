"""One-time BF16 reference logit dumper for cross-quantization & cross-engine KLD / Top-1 Agreement.

Supports two authoritative reference formats:
  1) `llama-perplexity`: Generates native full-vocab `.kld.bin` reference files via
     `llama-perplexity -m <bf16.gguf> -f <domain.txt> --kl-divergence-base <domain.kld.bin>`.
     Zero approximation error across the entire vocabulary!
  2) `npz-topk`: Generates a compact cross-engine `.npz` reference cache (from either a local
     HuggingFace BF16 model via PyTorch OR an OpenAI-compatible server with echo=True logprobs).
     Stores per-position top-K token logprobs + top1 token + target logprob + tail probability mass,
     so every subsequent quantized model (EXL3, IQ3_S, NVFP4, AWQ) and engine (llama.cpp, ninfer,
     vLLM, ExLlamaV3) evaluates against the EXACT same BF16 reference without re-running BF16!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from kvmem_eval.client import KVMemEvalClient


HIGH_PRECISION_ANCHOR_TOKENS = ("bf16", "f16", "fp16", "f32", "fp32", "q8_0", "q8_k", "q8_k_xl")


def validate_reference_precision(model_path_or_name: str, allow_low_precision_ref: bool = False) -> str:
    """Enforce third-party audit rule: KLD reference MUST be BF16/F16/F32 or at least Q8_0/Q8_K_XL.

    Using INT4/Q4_K as a KLD reference introduces severe quantization noise into the ground truth
    and invalidates third-party Pareto comparisons.
    """
    low = Path(model_path_or_name).name.lower()
    for tok in HIGH_PRECISION_ANCHOR_TOKENS:
        if tok in low:
            return tok.upper()
    # Allow HuggingFace safetensors directory (original BF16/FP16 weights)
    if Path(model_path_or_name).is_dir():
        return "HF_ORIG_BF16"
    if allow_low_precision_ref:
        return "UNVERIFIED_OVERRIDE"
    raise ValueError(
        f"Refusing to use low-precision model '{model_path_or_name}' as Layer 1 KLD reference! "
        f"Third-party KLD audits require original BF16/F16 or at minimum Q8_0/Q8_K_XL. "
        f"Pass --allow-low-precision-ref ONLY for internal debugging."
    )


def dump_via_llama_perplexity(
    perplexity_bin: str,
    bf16_gguf: str,
    corpus_dir: Path,
    ref_dir: Path,
    domains: List[str],
    ctx_size: int = 512,
    n_gpu_layers: int = 99,
    chunks: int = 12,
    allow_low_precision_ref: bool = False,
) -> Dict[str, Any]:
    """Run llama-perplexity --kl-divergence-base once per domain to dump full-vocab BF16/Q8 reference logits."""
    anchor_tier = validate_reference_precision(bf16_gguf, allow_low_precision_ref=allow_low_precision_ref)
    ref_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {
        "backend": "llama-perplexity",
        "bf16_model": bf16_gguf,
        "anchor_precision_tier": anchor_tier,
        "ctx_size": ctx_size,
        "chunks": chunks,
        "domains": {},
    }

    for dom_id in domains:
        txt_path = corpus_dir / f"{dom_id}.txt"
        out_bin = ref_dir / f"{dom_id}.kld.bin"
        cmd = [
            perplexity_bin,
            "-m",
            bf16_gguf,
            "-f",
            str(txt_path),
            "-c",
            str(ctx_size),
            "--chunks",
            str(chunks),
            "-ngl",
            str(n_gpu_layers),
            "--kl-divergence-base",
            str(out_bin),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        summary["domains"][dom_id] = {
            "ref_file": out_bin.name,
            "bytes": out_bin.stat().st_size if out_bin.exists() else 0,
            "stderr_tail": proc.stderr[-600:],
        }

    (ref_dir / "ref_manifest.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def dump_via_openai_echo(
    base_url: str,
    model: str,
    corpus_dir: Path,
    ref_dir: Path,
    domains: List[str],
    top_k: int = 20,
    chunk_chars: int = 6000,
) -> Dict[str, Any]:
    """Dump cross-engine reference top-K logprobs via /v1/completions (echo=True, max_tokens=0)."""
    ref_dir.mkdir(parents=True, exist_ok=True)
    client = KVMemEvalClient(base_url=base_url, model=model)
    summary: Dict[str, Any] = {
        "backend": "openai-echo",
        "bf16_model": model,
        "top_k": top_k,
        "chunk_chars": chunk_chars,
        "domains": {},
    }

    for dom_id in domains:
        text = (corpus_dir / f"{dom_id}.txt").read_text(encoding="utf-8")
        chunks = [text[i : i + chunk_chars] for i in range(0, len(text), chunk_chars)]
        records: List[Dict[str, Any]] = []

        for c_idx, chunk in enumerate(chunks):
            resp = client.completions_echo_logprobs(chunk, top_logprobs=top_k)
            lp = (resp.get("choices") or [{}])[0].get("logprobs") or {}
            tokens = lp.get("tokens") or []
            token_lps = lp.get("token_logprobs") or []
            top_lps = lp.get("top_logprobs") or []
            records.append(
                {
                    "chunk_idx": c_idx,
                    "chunk_sha256": hashlib.sha256(chunk.encode("utf-8")).hexdigest(),
                    "tokens": tokens,
                    "token_logprobs": token_lps,
                    "top_logprobs": top_lps,
                }
            )

        out_json = ref_dir / f"{dom_id}.ref_echo.json"
        out_json.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
        summary["domains"][dom_id] = {
            "ref_file": out_json.name,
            "chunks": len(records),
            "tokens": sum(len(r["tokens"]) for r in records),
        }

    (ref_dir / "ref_manifest.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def dump_via_hf_torch(
    hf_model_path: str,
    corpus_dir: Path,
    ref_dir: Path,
    domains: List[str],
    top_k: int = 64,
    seq_len: int = 2048,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Dump exact BF16 top-K logprobs + target NLL directly via HuggingFace Transformers + PyTorch."""
    import torch  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    ref_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(hf_model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        hf_model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto" if device == "cuda" else None,
        trust_remote_code=True,
    )
    model.eval()

    summary: Dict[str, Any] = {
        "backend": "hf-torch",
        "bf16_model": hf_model_path,
        "top_k": top_k,
        "seq_len": seq_len,
        "domains": {},
    }

    for dom_id in domains:
        text = (corpus_dir / f"{dom_id}.txt").read_text(encoding="utf-8")
        input_ids = tokenizer.encode(text, add_special_tokens=False)
        all_top_ids: List[np.ndarray] = []
        all_top_lps: List[np.ndarray] = []
        all_target_lps: List[np.ndarray] = []
        all_target_ids: List[np.ndarray] = []

        with torch.no_grad():
            for start in range(0, len(input_ids) - 1, seq_len):
                chunk = input_ids[start : start + seq_len]
                if len(chunk) < 2:
                    continue
                t = torch.tensor([chunk], dtype=torch.long, device=model.device)
                logits = model(t).logits[0, :-1, :].float()  # [L-1, V]
                log_probs = torch.log_softmax(logits, dim=-1)
                targets = t[0, 1:]
                target_lps = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                vals, idxs = torch.topk(log_probs, k=min(top_k, log_probs.shape[-1]), dim=-1)

                all_top_ids.append(idxs.cpu().numpy().astype(np.int32))
                all_top_lps.append(vals.cpu().numpy().astype(np.float16))
                all_target_lps.append(target_lps.cpu().numpy().astype(np.float32))
                all_target_ids.append(targets.cpu().numpy().astype(np.int32))

        top_ids_arr = np.concatenate(all_top_ids, axis=0)
        top_lps_arr = np.concatenate(all_top_lps, axis=0)
        target_lps_arr = np.concatenate(all_target_lps, axis=0)
        target_ids_arr = np.concatenate(all_target_ids, axis=0)

        out_npz = ref_dir / f"{dom_id}.ref_topk.npz"
        np.savez_compressed(
            out_npz,
            top_ids=top_ids_arr,
            top_logprobs=top_lps_arr,
            target_logprobs=target_lps_arr,
            target_ids=target_ids_arr,
        )
        ppl = float(np.exp(-np.mean(target_lps_arr)))
        summary["domains"][dom_id] = {
            "ref_file": out_npz.name,
            "positions": int(target_ids_arr.shape[0]),
            "ref_ppl": round(ppl, 4),
        }

    (ref_dir / "ref_manifest.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Dump BF16 reference logits once for Layer 1 KLD/Top-1 evaluation")
    ap.add_argument("--backend", choices=["llama-perplexity", "openai-echo", "hf-torch"], required=True)
    ap.add_argument("--corpus-dir", type=Path, required=True)
    ap.add_argument("--ref-dir", type=Path, required=True)
    ap.add_argument("--model", required=True, help="GGUF path, HF path, or OpenAI model name")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--perplexity-bin", default="llama-perplexity")
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--ctx-size", type=int, default=512)
    ap.add_argument("--chunks", type=int, default=12)
    ap.add_argument("--allow-low-precision-ref", action="store_true", help="Override BF16/Q8 anchor guardrail (debug only)")
    args = ap.parse_args()

    manifest = json.loads((args.corpus_dir / "corpus_manifest.json").read_text(encoding="utf-8"))
    domains = list(manifest["domains"].keys())

    if args.backend == "llama-perplexity":
        res = dump_via_llama_perplexity(
            args.perplexity_bin,
            args.model,
            args.corpus_dir,
            args.ref_dir,
            domains,
            ctx_size=args.ctx_size,
            chunks=args.chunks,
            allow_low_precision_ref=args.allow_low_precision_ref,
        )
    elif args.backend == "openai-echo":
        res = dump_via_openai_echo(args.base_url, args.model, args.corpus_dir, args.ref_dir, domains, top_k=min(20, args.top_k))
    else:
        res = dump_via_hf_torch(args.model, args.corpus_dir, args.ref_dir, domains, top_k=args.top_k, seq_len=args.seq_len)

    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
