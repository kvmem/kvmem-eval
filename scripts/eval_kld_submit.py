#!/usr/bin/env python3
"""
KVMem-Eval Community KLD/Top-1 Runner & PR Submission Generator.

Zero KVMem dependency: works with any local llama.cpp (`llama-perplexity`),
ik_llama.cpp, or Basalt (`basalt-bench --kld --kld-base`) binary.

Example:
  python3 scripts/eval_kld_submit.py \
    --family Qwen4-35B-A3B \
    --id q4_my_quant \
    --name "Qwen4-35B-A3B MyQuant 3.0bpw" \
    --format "MyQuant 3.0bpw" \
    --quant-method "MyQuant v1" \
    --url "https://huggingface.co/org/repo" \
    --inference-engine "PolyStrata" \
    --eval-engine llama.cpp \
    --bin /path/to/llama-perplexity \
    --model /path/to/model-00001-of-00002.gguf \
    --ref-dir ./refs/Qwen4-35B-A3B-BF16
"""
import argparse
import datetime
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FAMILIES_PATH = ROOT / "schema" / "families.json"


def sha256_file_prefix(path: Path, max_bytes: int = 16 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    rem = max_bytes
    with path.open("rb") as f:
        while rem > 0:
            chunk = f.read(min(1024 * 1024, rem))
            if not chunk:
                break
            h.update(chunk)
            rem -= len(chunk)
    return h.hexdigest()


def verify_corpus(corpus_dir: Path, expected_bundle_sha: str, all_domains: list[str]) -> str:
    h_all = hashlib.sha256()
    for d in all_domains:
        fp = corpus_dir / f"{d}.txt"
        if not fp.exists():
            raise FileNotFoundError(f"Missing corpus domain file: {fp}")
        dh = hashlib.sha256(fp.read_bytes()).hexdigest()
        h_all.update(f"{d}:{dh}\n".encode())
    got = h_all.hexdigest()
    if got != expected_bundle_sha:
        raise ValueError(
            f"Corpus bundle SHA256 mismatch! got={got}, expected={expected_bundle_sha}. "
            "Please use the unmodified official artifacts/corpus_v2_12dom/."
        )
    return got


def detect_gpu_name() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10,
        ).strip()
        return out.splitlines()[0] if out else "unknown"
    except Exception:
        return "unknown"


def download_refs_from_modelscope(ref_repo: str, subdir: str, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "modelscope", "download", "--dataset", ref_repo,
        "--include", f"{subdir}/*",
        "--local_dir", str(dest_dir.parent),
    ]
    print(f"[ModelScope] Running: {' '.join(cmd)}", flush=True)
    rc = subprocess.run(cmd).returncode
    if rc != 0:
        raise RuntimeError(
            f"modelscope download failed (rc={rc}). Install with `pip install modelscope` "
            f"or manually download `{subdir}` from https://modelscope.cn/datasets/{ref_repo}."
        )


def parse_kld_output(stdout_text: str, stderr_text: str) -> dict:
    txt = stdout_text + "\n" + stderr_text
    m_kld = re.search(r"Mean\s+KLD:\s*([0-9.]+)\s*(?:±|\+/-)\s*([0-9.]+)", txt)
    m_top1 = re.search(r"Same\s+top\s+p:\s*([0-9.]+)\s*(?:±|\+/-)\s*([0-9.]+)\s*%", txt)
    m_ratio = re.search(r"Mean\s+PPL\(Q\)/PPL\(base\):\s*([0-9.]+)", txt)
    if not m_kld:
        # Fallback for basalt-bench compact KLD summary format
        m_kld = re.search(r"mean[_\s]?kld\s*[:=]\s*([0-9.]+)", txt, re.I)
        m_top1 = re.search(r"top[-_]?1\s*[:=]\s*([0-9.]+)\s*%?", txt, re.I)
    if not m_kld:
        raise RuntimeError(f"Could not parse KLD from output tail:\n{txt[-800:]}")
    rec = {
        "kld": round(float(m_kld.group(1)), 5),
        "top1": round(float(m_top1.group(1)), 2) if m_top1 else None,
        "raw_stdout_excerpt": (stdout_text.strip() or stderr_text.strip())[-1200:],
    }
    if m_kld.lastindex and m_kld.lastindex >= 2:
        rec["kld_err"] = round(float(m_kld.group(2)), 5)
    if m_top1 and m_top1.lastindex and m_top1.lastindex >= 2:
        rec["top1_err"] = round(float(m_top1.group(2)), 2)
    if m_ratio:
        rec["ppl_ratio"] = round(float(m_ratio.group(1)), 4)
    return rec


def main() -> None:
    fams = json.loads(FAMILIES_PATH.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description="Run 12-domain native-BF16 KLD/Top-1 eval and generate a PR submission JSON.")
    parser.add_argument("--family", required=True, choices=list(fams["families"].keys()))
    parser.add_argument("--id", required=True, help="Unique submission ID (e.g. q4_stq_3.0bpw)")
    parser.add_argument("--name", required=True, help="Display name (e.g. 'Qwen4-35B-A3B STQ 3.0bpw')")
    parser.add_argument("--format", required=True, help="Quant format label (e.g. 'STQ PAIR1 v8')")
    parser.add_argument("--quant-method", required=True, help="Exact calibration/quant version (e.g. 'STQ v3 (12-26)')")
    parser.add_argument("--url", required=True, help="Public HuggingFace or ModelScope model URL")
    parser.add_argument("--inference-engine", default=None, help="Consumer inference engine (e.g. PolyStrata, llama.cpp, Basalt)")
    parser.add_argument("--eval-engine", default="llama.cpp", choices=["llama.cpp", "basalt"])
    parser.add_argument("--bin", required=True, help="Path to llama-perplexity or basalt-bench binary")
    parser.add_argument("--model", required=True, help="Path to quantized model file (.gguf or .basalt)")
    parser.add_argument("--ref-dir", required=True, help="Directory containing the 12 official BF16 <domain>.kld reference files")
    parser.add_argument("--corpus-dir", default=str(ROOT / "artifacts" / "corpus_v2_12dom"))
    parser.add_argument("--download-ref", action="store_true", help="Auto-download BF16 .kld references from ModelScope if missing")
    parser.add_argument("--extra-args", default="", help="Extra CLI flags passed to the eval binary")
    parser.add_argument("--hf-commit", default="", help="Optional HuggingFace commit SHA for strict provenance")
    parser.add_argument("--repo-id", default="", help="Optional repo_id (e.g. unsloth/Qwen4-35B-A3B-GGUF)")
    parser.add_argument("--submitter", default=os.environ.get("GITHUB_USER", "community"))
    parser.add_argument("--vram-solo-gib", type=float, default=None, help="Optional REAL measured Solo GPU peak VRAM (GiB); omit if unmeasured")
    parser.add_argument("--color", default="#2563eb", help="Hex color for scatter/radar plot")
    parser.add_argument("--out", default=None, help="Output JSON path (default: submissions/<family>/<id>.json)")
    args = parser.parse_args()

    fcfg = fams["families"][args.family]
    anchor_doms = fams["corpus"]["anchor_domains"]
    held_doms = fams["corpus"]["heldout_domains"]
    all_doms = anchor_doms + held_doms

    corpus_dir = Path(args.corpus_dir)
    bundle_sha = verify_corpus(corpus_dir, fams["corpus"]["bundle_sha256"], all_doms)
    print(f"[OK] Verified 12-domain corpus_v2_12dom SHA256={bundle_sha[:16]}...", flush=True)

    ref_dir = Path(args.ref_dir)
    if args.download_ref and not (ref_dir / "en_wiki.kld").exists():
        download_refs_from_modelscope(fams["modelscope_ref_repo"], fcfg["modelscope_subdir"], ref_dir)

    missing_refs = [d for d in all_doms if not (ref_dir / f"{d}.kld").exists()]
    if missing_refs:
        sys.exit(
            f"[ERROR] Missing BF16 reference .kld files in {ref_dir}: {missing_refs}\n"
            f"Download them from ModelScope (`{fams['modelscope_ref_repo']}/{fcfg['modelscope_subdir']}`) or pass --download-ref."
        )

    model_path = Path(args.model).resolve()
    if not model_path.exists():
        sys.exit(f"[ERROR] Model file not found: {model_path}")
    file_size_bytes = model_path.stat().st_size
    disk_gb = round(file_size_bytes / 1e9, 2)
    header_sha = sha256_file_prefix(model_path)
    gpu_name = detect_gpu_name()
    extra = shlex.split(args.extra_args) if args.extra_args else []

    domains_out = {}
    t_start = time.time()
    sample_cmd_str = ""
    for dom in all_doms:
        fpath = str(corpus_dir / f"{dom}.txt")
        kld_path = str(ref_dir / f"{dom}.kld")
        if args.eval_engine == "llama.cpp":
            cmd = [
                args.bin, "-m", str(model_path), "-f", fpath,
                *fcfg.get("extra_llama_args", ["-c", "2048", "--chunks", "12", "-ngl", "99", "-fa", "on"]),
                "--kl-divergence-base", kld_path, "--kl-divergence",
                *extra,
            ]
        else:
            cmd = [
                args.bin, "--model", str(model_path),
                "--kld", "12", "--kld-base", kld_path,
                *extra,
            ]
        if not sample_cmd_str:
            sample_cmd_str = " ".join(cmd)
        td = time.time()
        print(f"[RUN] {dom:26s} ...", flush=True)
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=1800)
        if p.returncode != 0:
            sys.exit(f"[ERROR] Failed on domain `{dom}` (rc={p.returncode}):\n{p.stderr[-800:]}")
        rec = parse_kld_output(p.stdout, p.stderr)
        domains_out[dom] = rec
        print(f"[OK]  {dom:26s} KLD={rec['kld']:.5f} Top-1={rec['top1']}% ({time.time()-td:.1f}s)", flush=True)

    vals_k = [domains_out[d]["kld"] for d in all_doms]
    vals_t = [domains_out[d]["top1"] for d in all_doms]
    held_k = [domains_out[d]["kld"] for d in held_doms]
    held_t = [domains_out[d]["top1"] for d in held_doms]
    anc_k = [domains_out[d]["kld"] for d in anchor_doms]

    ref_manifest = ref_dir / "manifest.json"
    ref_manifest_sha = hashlib.sha256(ref_manifest.read_bytes()).hexdigest() if ref_manifest.exists() else ""

    submission = {
        "schema_version": "1.0",
        "id": args.id,
        "family": args.family,
        "name": args.name,
        "format": args.format,
        "quant_method": args.quant_method,
        "url": args.url,
        "color": args.color,
        "disk_gb": disk_gb,
        "vram_solo_gib": round(args.vram_solo_gib, 2) if args.vram_solo_gib is not None else None,
        "vram_df2_gib": None,
        "df2_measured": False,
        "df2_label": fcfg["vram_df2_default_label"],
        "mmproj_gib": fcfg["mmproj_default_gib"],
        "mmproj_label": fcfg["mmproj_default_label"],
        "dec_solo": None,
        "dec_df2": None,
        "inference_engine": args.inference_engine or fcfg["default_inference_engine"],
        "eval_engine": {
            "name": "llama.cpp (llama-perplexity)" if args.eval_engine == "llama.cpp" else "Basalt (basalt-bench)",
            "cli_cmd": sample_cmd_str,
            "gpu": gpu_name,
            "evaluated_at": datetime.date.today().isoformat(),
        },
        "provenance": {
            "repo_id": args.repo_id,
            "filename": model_path.name,
            "hf_commit_sha": args.hf_commit,
            "file_size_bytes": file_size_bytes,
            "header_sha256": header_sha,
            "submitter": args.submitter,
        },
        "anchor": {
            "model": fcfg["anchor_model"],
            "label": fcfg["anchor_label"],
            "verified_bf16": True,
            **({"ref_manifest_sha256": ref_manifest_sha} if ref_manifest_sha else {}),
        },
        "corpus": {
            "version": "corpus_v2_12dom",
            "bundle_sha256": bundle_sha,
        },
        "summary": {
            "macro_kld": round(sum(vals_k) / len(vals_k), 5),
            "macro_top1": round(sum(vals_t) / len(vals_t), 2),
            "heldout_kld": round(sum(held_k) / len(held_k), 5),
            "heldout_top1": round(sum(held_t) / len(held_t), 2),
            "worst_kld": round(max(vals_k), 5),
            "worst_top1": round(min(vals_t), 2),
            "delta_gap": round((sum(held_k) / len(held_k)) - (sum(anc_k) / len(anc_k)), 5),
        },
        "domains": domains_out,
    }

    out_path = Path(args.out) if args.out else (ROOT / "submissions" / args.family / f"{args.id}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(submission, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[DONE] Saved submission ({time.time()-t_start:.1f}s) -> {out_path}")
    print(f"       Macro KLD = {submission['summary']['macro_kld']:.5f} | Top-1 = {submission['summary']['macro_top1']:.2f}% | Worst KLD = {submission['summary']['worst_kld']:.5f}")
    print("Next step: run `python3 scripts/validate_submissions.py` and open a GitHub PR!")


if __name__ == "__main__":
    main()
