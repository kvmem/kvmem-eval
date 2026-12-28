"""Builds and SHA-256 locks the 8-Domain Stratified Evaluation Corpus for Layer 1 KLD/Top-1 profiling.

Why 8 domains instead of WikiText-2 alone?
Modern quantization algorithms (IMatrix, AWQ, EXL3-SC, GSQ-RCO) can overfit English prose
(WikiText-2) while silently degrading Chinese tokens, strict code syntax, competition math
digits, JSON tool-call schemas, long-context RoPE spans, or non-English tail vocabularies.
Evaluating KLD & Top-1 Agreement across 8 fixed, version-locked domains directly exposes
every quantizer's Domain Quantization Bias Profile.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _try_load_hf_text(hf_dataset: str, hf_config: Optional[str], split: str, max_chars: int) -> Optional[str]:
    """Attempt to fetch authoritative HuggingFace text slice if `datasets` is installed and online."""
    try:
        from datasets import load_dataset  # type: ignore
    except Exception:
        return None
    try:
        ds = load_dataset(hf_dataset, hf_config, split=split, streaming=True)
        chunks: List[str] = []
        total = 0
        for row in ds:
            text = ""
            if isinstance(row, dict):
                for key in ("text", "context", "problem", "prompt", "question", "solution", "canonical_solution"):
                    if key in row and row[key]:
                        text += str(row[key]).strip() + "\n"
                if not text:
                    text = json.dumps(row, ensure_ascii=False)
            else:
                text = str(row)
            text = text.strip()
            if len(text) < 40:
                continue
            chunks.append(text)
            total += len(text) + 2
            if total >= max_chars:
                break
        joined = "\n\n".join(chunks)[:max_chars]
        return joined if len(joined) >= max(2000, max_chars // 4) else None
    except Exception:
        return None


def _builtin_domain_text(domain_id: str, target_chars: int, seed: int) -> str:
    """Deterministic, linguistically rich fallback corpus for offline/air-gapped reproducibility."""
    rng = random.Random(seed ^ int(hashlib.md5(domain_id.encode()).hexdigest()[:8], 16))
    parts: List[str] = []
    idx = 0

    while sum(len(p) for p in parts) < target_chars:
        idx += 1
        if domain_id == "en_wiki":
            topic = rng.choice(
                [
                    "Relativistic astrophysics",
                    "Distributed consensus protocols",
                    "Quantum error correction",
                    "Compiler register allocation",
                    "Non-equilibrium statistical mechanics",
                    "Submarine fiber-optic cable engineering",
                ]
            )
            parts.append(
                f"== {topic} (Section {idx}) ==\n"
                f"In modern studies of {topic.lower()}, researchers analyze how finite-precision approximations "
                f"propagate across hierarchical state spaces. Empirical observations recorded between {1985 + (idx % 38)} "
                f"and {2020 + (idx % 6)} demonstrate that structural invariants preserve fidelity even when local "
                f"bandwidth is constrained to {16 + (idx % 48)} channels, whereas abrupt boundary transitions amplify "
                f"tail variance by a factor of {1.15 + (idx % 9) * 0.12:.2f}. Consequently, standard validation suites "
                f"pair global divergence metrics with worst-case percentile bounds."
            )
        elif domain_id in ("zh_long", "zh_tech_docs"):
            area = rng.choice(["显存分页调度", "稀疏注意力机制", "分布式一致性协议", "量化校准矩阵", "异构算力集群运维"])
            parts.append(
                f"### 第{idx}节：{area}的系统架构分析\n"
                f"在大规模推理系统的工程实践中，{area}直接决定了长上下文场景下的显存利用率与端到端延迟。"
                f"当工作集预算锁定在 32,768 个词元、生成预留窗口为 4,096 个词元时，冷热页替换策略需要同时兼顾"
                f"前缀缓存命中率（通常要求高于 {82 + (idx % 15)}%）与跨层注意力召回精度。实验表明，仅在英文维基语料"
                f"上做敏感度校准往往低估中文长文档与多字节标点的权重误差，因此必须在中文技术长文本上独立评估 "
                f"KL 散度与 Top-1 一致率（批次编号 CN-{1000 + idx}）。"
            )
        elif domain_id in ("code_multi", "code_python_cpp"):
            lang_mod = idx % 3
            if lang_mod == 0:
                parts.append(
                    f"# Python module kv_page_{idx}.py\n"
                    f"from dataclasses import dataclass\n"
                    f"@dataclass\nclass PageEntry{idx}:\n"
                    f"    page_id: int\n    score: float = {0.1 + (idx % 9) * 0.09:.3f}\n"
                    f"    pinned: bool = False\n\n"
                    f"def select_eviction_{idx}(pages: list[PageEntry{idx}], budget: int) -> list[int]:\n"
                    f"    ranked = sorted((p for p in pages if not p.pinned), key=lambda x: (x.score, x.page_id))\n"
                    f"    return [p.page_id for p in ranked[:max(0, len(pages) - budget)]]\n"
                )
            elif lang_mod == 1:
                parts.append(
                    f"// C++ CUDA kernel snippet trellis_tile_{idx}.cu\n"
                    f"template <int BITS>\n"
                    f"__device__ __forceinline__ float decode_tile_{idx}(uint32_t packed, float scale) {{\n"
                    f"    uint32_t idx_bits = (packed >> {(idx % 4) * 8}) & ((1u << BITS) - 1u);\n"
                    f"    return __int2float_rn(static_cast<int>(idx_bits) - (1 << (BITS - 1))) * scale;\n"
                    f"}}\n"
                )
            else:
                parts.append(
                    f"// TypeScript async pipeline handler_{idx}.ts\n"
                    f"export async function reconcileBatch{idx}(items: ReadonlyArray<{{ id: string; delta: number }}>) {{\n"
                    f"  const total = items.reduce((acc, it) => acc + (Number.isFinite(it.delta) ? it.delta : 0), 0);\n"
                    f"  return {{ batch: {idx}, count: items.length, netDelta: Number(total.toFixed(4)) }};\n"
                    f"}}\n"
                )
        elif domain_id == "code_frontend_glsl":
            parts.append(
                f"// WebGL2 GLSL + Three.js shader module_{idx}\n"
                f"precision highp float;\n"
                f"uniform float uSpin{idx}; uniform vec2 uResolution{idx};\n"
                f"vec3 kerrDoppler{idx}(vec3 baseColor, float beta, float cosTheta) {{\n"
                f"    float lorentz = inversesqrt(max(1e-4, 1.0 - beta * beta));\n"
                f"    float gFactor = 1.0 / (lorentz * (1.0 - beta * cosTheta));\n"
                f"    return clamp(baseColor * pow(gFactor, 3.0), 0.0, 4.0);\n"
                f"}}\n"
            )
        elif domain_id in ("math_cot", "math_competition"):
            a = 3 + (idx % 17)
            b = 5 + ((idx * 7) % 23)
            c = a * a + b * b
            parts.append(
                f"Problem {idx}: Let $x, y \\in \\mathbb{{Z}}_{{>0}}$ satisfy $x^2 + y^2 = {c}$ and $\\gcd(x, y) = 1$. "
                f"Find the sum of all distinct prime divisors of $({a}x + {b}y)^2 + ({b}x - {a}y)^2$.\n"
                f"Solution:\n"
                f"By Brahmagupta-Fibonacci identity, $({a}x + {b}y)^2 + ({b}x - {a}y)^2 = ({a}^2 + {b}^2)(x^2 + y^2) = {c}^2$.\n"
                f"Since the distinct prime divisors of ${c}^2$ are identical to those of ${c}$, we factor ${c}$ directly. "
                f"Final answer: \\boxed{{{c}}}."
            )
        elif domain_id == "science_phd_stem":
            parts.append(
                f"STEM Problem {idx}: Consider a non-relativistic spin-1/2 fermion confined in a 3D isotropic harmonic "
                f"oscillator potential with angular frequency omega_{idx} = {1.2 + (idx % 9) * 0.3:.1f} rad/s under weak "
                f"spin-orbit coupling H_so = alpha L·S. Compute the first-order energy splitting between the j = l + 1/2 "
                f"and j = l - 1/2 doublets for principal shell N = {2 + (idx % 5)}."
            )
        elif domain_id in ("tool_json", "tool_call_json"):
            call_id = f"call_eval_{idx:04d}"
            parts.append(
                json.dumps(
                    {
                        "turn": idx,
                        "assistant_tool_call": {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": rng.choice(["live_compact_context", "query_metrics", "apply_patch", "run_tests"]),
                                "arguments": {
                                    "action": "grep_all",
                                    "query": f"ERR_SHARD_{100 + (idx % 90)}",
                                    "limit": 20,
                                    "strict_schema": True,
                                },
                            },
                        },
                        "tool_response": {
                            "tool_call_id": call_id,
                            "status": "ok",
                            "matched_lines": [f"L{42 + idx}: shard_{idx % 8} p99_ms={18 + (idx % 300)} status=200"],
                        },
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        elif domain_id == "structured_tables_sql":
            parts.append(
                f"-- Migration batch {idx}\n"
                f"ALTER TABLE telemetry_shard_{idx % 16} ADD COLUMN IF NOT EXISTS p99_ms DOUBLE PRECISION DEFAULT 0.0;\n"
                f"EXPLAIN ANALYZE SELECT region, COUNT(*), SUM(amount) FROM orders_2026 WHERE status = 'SETTLED' "
                f"AND shard_id = {idx % 32} GROUP BY region ORDER BY 3 DESC;\n"
                f"resource \"aws_security_group_rule\" \"ingress_{idx}\" {{ from_port = {8000 + idx % 100}; to_port = {8000 + idx % 100}; protocol = \"tcp\"; cidr_blocks = [\"10.0.{idx % 255}.0/24\"]; }}\n"
            )
        elif domain_id in ("long_ctx_needle", "long_ctx_retrieval"):
            parts.append(
                f"[DOC_SEGMENT_{idx:04d}] Regional telemetry archive for cluster-node-{idx % 64:02d}. "
                f"Checkpoint digest=0x{(idx * 2654435761) & 0xFFFFFFFF:08x}. "
                f"Reference pointer: ENTITY_{idx:04d} inherits routing policy from GROUP_{(idx // 5):03d} "
                f"with KVMem window B=32768, reserve R=4096, and retention_groups=4. "
                f"Observed cross-segment latency={14.2 + (idx % 30) * 0.4:.1f}ms, zero dropped frames."
            )
        elif domain_id in ("reasoning_trace", "self_cot_trace"):
            parts.append(
                f"<think>\nStep {idx}: Let us double-check whether the boundary condition holds for n={idx + 10}.\n"
                f"First candidate assumes uniform quantization step Delta = 2^-{(idx % 5) + 2}. Wait — if the Hessian "
                f"diagonal has an outlier channel with curvature {12.5 + idx % 20:.1f}x median, uniform rounding "
                f"increases output KL divergence sharply. Instead, trellis encoding (EXL3) or activation-aware scaling "
                f"redistributes bits across the sensitive projection layers. Confirmed consistent.\n</think>\n"
                f"Conclusion {idx}: Sensitivity-aware bit allocation prevents tail-logit collapse."
            )
        elif domain_id == "adversarial_minified_logs":
            parts.append(
                f"<frame id=\"F-{idx}\" status=\"{'ERR_CRC' if idx % 7 == 0 else 'OK'}\" crc=\"0x{(idx*9973)&0xFFFF:04x}\"/>"
                f" | HTTP/1.1 {429 if idx % 9 == 0 else 200} trace=tr_{idx:05d} "
                f"stack=kvmem_evict_cold_page@kvmem_store.cpp:{600 + idx % 90}"
            )
        else:  # multilingual_i18n / multilingual_cjk_eu
            parts.append(
                f"[I18N-{idx:04d}]\n"
                f"JA: 東京第{(idx % 4) + 1}データセンター ノードJP-{idx} 稼働率=99.98% 応答={18 + (idx % 12)}ms\n"
                f"KO: 서울 리전 캐시 클러스터 KR-{idx} 복제 지연={11 + (idx % 15)}ms 상태=정상\n"
                f"DE: Werk-Sensor TURBINE_{idx} Betriebszustand=Stabil Druck={210 + (idx % 40)}bar\n"
                f"ES: Lote bancario BCN-{idx} liquidación verificada importe={120 + (idx % 90)}.50EUR\n"
                f"RU: Узел кластера MSK-{idx} статус=НОРМА загрузка=0.{25 + (idx % 50)}"
            )

    return "\n\n".join(parts)[:target_chars]


def build_corpus(
    out_dir: Path,
    suites_yaml: Path,
    profile: str = "standard_chars",
    source: str = "auto",
) -> Dict[str, Any]:
    """Build all 8 domain corpus files and write a SHA-256 locked corpus_manifest.json."""
    cfg = yaml.safe_load(suites_yaml.read_text(encoding="utf-8"))
    seed = int(cfg.get("seed", 20261226))
    domains = cfg["layer1_domains"]

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: Dict[str, Any] = {
        "version": cfg.get("version", "1.0.0"),
        "profile": profile,
        "seed": seed,
        "domains": {},
    }

    for dom in domains:
        dom_id = dom["id"]
        target_chars = int(dom.get(profile, dom["standard_chars"]))
        text: Optional[str] = None
        actual_source = "builtin_deterministic"

        if source in ("hf", "auto") and dom.get("hf_dataset"):
            text = _try_load_hf_text(dom["hf_dataset"], dom.get("hf_config"), dom.get("split", "test"), target_chars)
            if text is not None:
                actual_source = f"hf:{dom['hf_dataset']}" + (f"/{dom['hf_config']}" if dom.get("hf_config") else "")

        if text is None:
            if source == "hf" and dom.get("hf_dataset"):
                raise RuntimeError(f"Failed to fetch HF dataset {dom['hf_dataset']} for domain {dom_id}")
            text = _builtin_domain_text(dom_id, target_chars, seed)

        file_path = out_dir / f"{dom_id}.txt"
        file_path.write_text(text, encoding="utf-8")
        manifest["domains"][dom_id] = {
            "name": dom["name"],
            "file": str(file_path.name),
            "source": actual_source,
            "chars": len(text),
            "utf8_bytes": len(text.encode("utf-8")),
            "est_tokens": max(1, len(text.encode("utf-8")) // 3),
            "sha256": _sha256_text(text),
            "bias_signal": dom.get("bias_signal", ""),
        }

    manifest_path = out_dir / "corpus_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Build 8-domain SHA-256 locked Layer 1 evaluation corpus")
    ap.add_argument("--suites", type=Path, default=Path(__file__).resolve().parents[2] / "configs/suites.yaml")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--profile", choices=["smoke_chars", "standard_chars"], default="standard_chars")
    ap.add_argument("--source", choices=["auto", "hf", "builtin"], default="auto")
    args = ap.parse_args()

    manifest = build_corpus(args.out_dir, args.suites, profile=args.profile, source=args.source)
    print(f"Built {len(manifest['domains'])} domain corpora in {args.out_dir}:")
    for dom_id, info in manifest["domains"].items():
        print(f"  - {dom_id:18s} | {info['chars']:6d} chars | ~{info['est_tokens']:5d} tok | {info['source']} | sha256={info['sha256'][:12]}")


if __name__ == "__main__":
    main()
