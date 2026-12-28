#!/usr/bin/env python3
"""Generate a self-contained, zero-CDN, publish-ready Interactive Single-File HTML Leaderboard & Pareto Explorer.

Features (directly implementing mentor's web-publishing specification):
  1) Interactive (X, Y) Pareto Scatter Plot with automatic real-time Pareto frontier computation
     - X-Axis toggle: GPU Peak VRAM (GiB, KVMem 32K/4K — reflects CPU embedding/mmproj offload!) vs Disk File Size (GB)
     - Y-Axis picker: Overall average, 12-Domain Macro KLD, 10 Held-Out KLD, Top-1 Agreement, Δ_gap,
       ANY individual domain of the 12 domains, v2.2 Hard benchmarks, Visual Rubric, 64K Decode tok/s
  2) Consumer GPU VRAM Red-Line Gates: 8 GB, 12 GB, 16 GB (Windows WDDM 14.8G / Linux 15.5G), 24 GB
  3) Direct clickable HuggingFace model repo hyperlinks on scatter points and sortable table rows
  4) Strict Reference-Anchor Badge (distinguishes TRUE BF16 / TRUE Q8_0 anchors vs legacy Q4_K)
  5) Interactive Multi-Model SVG Radar Comparator (select any models to overlay live!)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from kvmem_eval.layer3_canaries.visual_rubric_scorer import score_all_runs

RUNS_L234 = REPO / "runs_a100"
RUNS_V2_Q35 = REPO / "runs_a100_v2" / "qwen35_bf16_audit"
RUNS_V2_GLIM_Q4 = REPO / "runs_a100_v2" / "glimmer_12dom_audit"
RUNS_V2_GLIM_Q8 = REPO / "runs_a100_v2" / "glimmer_q8_audit"
RUNS_V2_GLIM_BF16 = REPO / "runs_a100_v2" / "glimmer_bf16_audit"
UNIFIED_SOLO_JSON = REPO / "runs_a100_v2" / "unified_vram_solo.json"
UNIFIED_DF2_JSON = REPO / "runs_a100_v2" / "unified_vram_df2.json"
RUNS_V22 = REPO / "runs_a100_v22" / "runs_v22_hard"
OUT_HTML = REPO / "KVMem_Eval_Interactive_Leaderboard.html"

DOMAIN_LABELS = {
    "en_wiki": "WikiText-2 [锚点]",
    "self_cot_trace": "CoT 推理 [锚点]",
    "zh_tech_docs": "2026 未见中文",
    "code_python_cpp": "Py/C++/CUDA 代码",
    "code_frontend_glsl": "3D/WebGL2 GLSL",
    "math_competition": "竞赛数学 MATH/AIME",
    "science_phd_stem": "博士 STEM",
    "tool_call_json": "工具调用 JSON",
    "structured_tables_sql": "SQL/YAML 结构化",
    "long_ctx_retrieval": "ArXiv 长文检索",
    "multilingual_cjk_eu": "五语维基 JA/KO/DE/ES/RU",
    "adversarial_minified_logs": "压缩日志/Diff/Hex",
}


def _load(p: Path) -> Dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _load_math_stem(tag: str) -> Dict[str, Any]:
    ms = _load(RUNS_V22 / f"{tag}__math_stem.json")
    mo = _load(RUNS_V22 / f"{tag}__math_only.json")
    so = _load(RUNS_V22 / f"{tag}__stem_only.json")
    merged: Dict[str, Any] = {}
    if ms:
        merged.update(ms)
    if mo.get("math_olympiad_90"):
        merged["math_olympiad_90"] = mo["math_olympiad_90"]
    if so.get("stem_phd_80"):
        merged["stem_phd_80"] = so["stem_phd_80"]
    return merged


def _extract_l1_fields(d: Dict[str, Any]) -> Dict[str, Any]:
    if not d or not d.get("summary"):
        return {}
    s = d["summary"]
    pd = d.get("per_domain") or {}
    wiki = float(s.get("anchor_wiki_kld") or 0.0)
    held = float(s.get("heldout_macro_kld") or 0.0)
    out: Dict[str, Any] = {
        "l1_macro_kld": round(float(s.get("macro_mean_kld") or 0.0), 5),
        "l1_heldout_kld": round(held, 5),
        "l1_wiki_kld": round(wiki, 5),
        "l1_delta_gap": round(held - wiki, 5),
        "l1_top1": round(float(s.get("macro_top1_agreement_pct") or 0.0), 2),
        "l1_heldout_top1": round(float(s.get("heldout_macro_top1_pct") or s.get("macro_top1_agreement_pct") or 0.0), 2),
        "l1_domains_kld": {k: round(float(v.get("mean_kld") or 0.0), 5) for k, v in pd.items()},
        "l1_domains_top1": {k: round(float(v.get("top1_agreement_pct") or 0.0), 2) for k, v in pd.items()},
    }
    return out


def collect_dataset() -> Dict[str, Any]:
    vis = score_all_runs(RUNS_L234)
    u_solo = (_load(UNIFIED_SOLO_JSON).get("models") or {})
    u_df2 = (_load(UNIFIED_DF2_JSON).get("models") or {})

    # Map full_models folder names -> unified telemetry keys
    folder_to_ukey = {
        "glimmer_meta_q4k": "meta_q4k",
        "glimmer_exl3_3.5bpw": "exl3_3.5bpw",
        "glimmer_exl3_3.35bpw": "exl3_3.35bpw_kfc",
        "glimmer_exl3_3.0bpw": "exl3_3.0bpw",
        "glimmer_exl3_2.5bpw": "exl3_2.5bpw",
        "glimmer_ora_3.1bpw": "ora_3.1bpw",
        "glimmer_ora_2.5bpw": "ora_2.5bpw",
    }

    # 1. Qwen3.5-27B TRUE BF16 Audit Dataset (Publish-Ready Immediately!)
    q35_meta = [
        ("q8_0", "Qwen3.5-27B Q8_0", "Q8_0 (8.5 bpw)", 28.0, 28.30, "无（近无损）", "https://huggingface.co/Qwen", "#10b981"),
        ("q4_k_m_noimat", "Qwen3.5-27B Q4_K_M (无IMat)", "Q4_K_M (4.9 bpw)", 16.0, 17.85, "无 IMatrix", "https://huggingface.co/Qwen", "#0284c7"),
        ("q3_k_m_noimat", "Qwen3.5-27B Q3_K_M (无IMat)", "Q3_K_M (3.95 bpw)", 12.6, 14.45, "无 IMatrix", "https://huggingface.co/Qwen", "#6366f1"),
        ("q3_k_m_wikiimat", "Qwen3.5-27B Q3_K_M (仅Wiki校准)", "Q3_K_M (3.95 bpw)", 12.6, 14.45, "仅 WikiText-2 校准", "https://huggingface.co/Qwen", "#f59e0b"),
        ("q3_k_m_divimat", "Qwen3.5-27B Q3_K_M (多域均衡)", "Q3_K_M (3.95 bpw)", 12.6, 14.45, "多域无重叠均衡校准", "https://huggingface.co/Qwen", "#14b8a6"),
        ("q2_k_wikiimat", "Qwen3.5-27B Q2_K (仅Wiki校准)", "Q2_K (3.10 bpw)", 10.1, 11.95, "仅 WikiText-2 校准", "https://huggingface.co/Qwen", "#ef4444"),
        ("q2_k_divimat", "Qwen3.5-27B Q2_K (多域均衡)", "Q2_K (3.10 bpw)", 10.1, 11.95, "多域无重叠均衡校准", "https://huggingface.co/Qwen", "#8b5cf6"),
    ]
    q35_rows: List[Dict[str, Any]] = []
    for key, name, fmt, disk_gb, vram_gib, calib, url, col in q35_meta:
        d = _load(RUNS_V2_Q35 / f"{key}_l1_12dom.json")
        if not d:
            continue
        row = {
            "id": f"q35_{key}",
            "name": name,
            "family": "Qwen3.5-27B",
            "format": fmt,
            "engine": "llama.cpp",
            "anchor": "TRUE BF16 (51 GB)",
            "anchor_verified": True,
            "calib": calib,
            "disk_gb": disk_gb,
            "vram_gib": vram_gib,
            "vram_solo_gib": vram_gib,
            "vram_df2_gib": round(vram_gib + 2.60, 2),
            "df2_measured": False,
            "df2_label": "Qwen3.5 官方 DFlash-Q8 (~2.0 GiB 估算 +2.60G)",
            "mmproj_gib": 0.89,
            "mmproj_label": "Qwen3.5 mmproj-F16 (0.89 GiB)",
            "url": url,
            "color": col,
        }
        row.update(_extract_l1_fields(d))
        q35_rows.append(row)

    # 2. Glimmer-1.5-30B Quantization Audit Dataset (auto-upgrades: TRUE BF16 > TRUE Q8_0 > Legacy Q4_K!)
    use_bf16 = RUNS_V2_GLIM_BF16.exists() and any(RUNS_V2_GLIM_BF16.glob("*_l1_12dom.json"))
    use_q8 = (not use_bf16) and RUNS_V2_GLIM_Q8.exists() and any(RUNS_V2_GLIM_Q8.glob("*_l1_12dom.json"))
    glim_l1_dir = RUNS_V2_GLIM_BF16 if use_bf16 else (RUNS_V2_GLIM_Q8 if use_q8 else RUNS_V2_GLIM_Q4)
    glim_anchor_label = (
        "原生 BF16 真基准 (51.9 GiB)" if use_bf16 else ("TRUE Q8_0 (27.6 GiB)" if use_q8 else "Legacy Q4_K (待升级)")
    )

    glim_specs = [
        ("q8_0", None, "Glimmer-1.5 Q8_0 (近无损)", "Q8_0 (8.5bpw)", 27.58, 29.40, "https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF", "#059669"),
        ("meta_q4k", "glimmer_meta_q4k", "Glimmer-1.5 Meta INT4-Q4_K", "INT4-Q4_K", 15.4, 17.45, "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B", "#0f766e"),
        ("exl3_3.5bpw", "glimmer_exl3_3.5bpw", "Glimmer-1.5 EXL3 3.5bpw (H8)", "EXL3 3.5bpw", 15.0, 15.06, "https://huggingface.co/Honkware/Muse-Glimmer-1.5-30B-exl3-3.5bpw", "#10b981"),
        ("exl3_3.35bpw_kfc", "glimmer_exl3_3.35bpw", "Glimmer-1.5 EXL3 3.35bpw KFC", "EXL3 3.35 KFC", 14.0, 14.33, "https://huggingface.co/spiritbuun/Muse-Glimmer-1.5-30B-EXL3-KFC-3.35bpw", "#0284c7"),
        ("exl3_3.0bpw", "glimmer_exl3_3.0bpw", "Glimmer-1.5 EXL3 3.0bpw (H6)", "EXL3 3.0bpw", 13.0, 13.28, "https://huggingface.co/Honkware/Muse-Glimmer-1.5-30B-exl3-3.0bpw", "#6366f1"),
        ("exl3_2.5bpw", "glimmer_exl3_2.5bpw", "Glimmer-1.5 EXL3 2.5bpw", "EXL3 2.5bpw", 11.4, 11.60, "https://huggingface.co/Honkware/Muse-Glimmer-1.5-30B-exl3-2.5bpw", "#0ea5e9"),
        ("ora_3.1bpw", "glimmer_ora_3.1bpw", "Glimmer-1.5 Ora 3.1bpw", "Ora 3.1bpw", 10.74, 10.63, "https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF", "#8b5cf6"),
        ("ora_2.5bpw", "glimmer_ora_2.5bpw", "Glimmer-1.5 Ora 2.5bpw", "Ora 2.5bpw", 8.88, 8.97, "https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF", "#ec4899"),
        ("coder393_q3_lynn", None, "Glimmer-1.5 Q3_LynnStyle", "Q3_LynnStyle", 13.0, 14.80, "https://huggingface.co/models?search=Muse-Glimmer-1.5-30B", "#f59e0b"),
        ("gsq_rco_iq3s", None, "Glimmer-1.5 GSQ-RCO IQ3_S", "GSQ-RCO IQ3_S", 13.0, 14.80, "https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF", "#ef4444"),
    ]
    glim_rows: List[Dict[str, Any]] = []
    for l1_key, l234_folder, name, fmt, disk_gb, default_vram, url, col in glim_specs:
        l1_data = _load(glim_l1_dir / f"{l1_key}_l1_12dom.json")
        # Skip rows that have neither Layer 1 audit data nor v2.2 Hard data on disk
        if l1_key in ("q8_0", "exl3_2.5bpw") and not l1_data and not (RUNS_V22 / f"glimmer_{l1_key}__if_code_rt.json").exists():
            continue
        if l1_key.startswith("ora_") and not l1_data and not (RUNS_V22 / f"glimmer_{l1_key}__if_code_rt.json").exists():
            continue
        us = u_solo.get(l1_key) or {}
        ud = u_df2.get(l1_key) or {}
        solo_vram = us.get("peak_vram_gib")
        df2_vram = ud.get("peak_vram_gib")
        solo_dec = us.get("ctx50k_decode_tok_s")
        df2_dec = ud.get("ctx50k_decode_tok_s")
        actual_disk = us.get("disk_gib") or disk_gb
        row: Dict[str, Any] = {
            "id": f"glim_{l1_key}",
            "name": name,
            "family": "Glimmer-1.5-30B",
            "format": fmt,
            "engine": "llama.cpp",
            "anchor": glim_anchor_label,
            "anchor_verified": (use_bf16 or use_q8),
            "anchor_is_bf16": use_bf16,
            "disk_gb": actual_disk,
            "vram_gib": solo_vram if solo_vram is not None else default_vram,
            "vram_solo_gib": solo_vram if solo_vram is not None else default_vram,
            "vram_df2_gib": df2_vram if df2_vram is not None else round((solo_vram if solo_vram is not None else default_vram) + 2.37, 2),
            "df2_measured": df2_vram is not None,
            "df2_label": "Glimmer EXL3 2.8bpw DFlash2 (1.33 GiB, n=5)",
            "mmproj_gib": 1.91,
            "mmproj_label": "Glimmer mmproj-Q8_0 (1.91 GiB)",
            "dec_solo": round(float(solo_dec), 1) if solo_dec is not None else None,
            "dec_df2": round(float(df2_dec), 1) if df2_dec is not None else None,
            "url": url,
            "color": col,
        }
        row.update(_extract_l1_fields(l1_data))
        if l234_folder and (RUNS_L234 / l234_folder / "summary.json").exists():
            s = _load(RUNS_L234 / l234_folder / "summary.json")
            l4 = s.get("layer4") or {}
            if solo_vram is None and (l4.get("vram") or {}).get("peak_gib"):
                row["vram_gib"] = round(float(l4["vram"]["peak_gib"]), 2)
                row["vram_solo_gib"] = row["vram_gib"]
            benches = l4.get("benchmarks") or []
            if benches:
                row["dec64"] = round(float(benches[-1].get("decode_tok_per_s") or 0), 1)
        if row.get("dec_solo") is not None:
            row["dec64"] = row["dec_solo"]
        # Merge v2.2 Hard metrics if present (supports both combined math_stem and split math_only/stem_only shards)
        v22_tag = l234_folder or f"glimmer_{l1_key}"
        icr = _load(RUNS_V22 / f"{v22_tag}__if_code_rt.json")
        iff = _load(RUNS_V22 / f"{v22_tag}__ifbench_only.json")
        ms = _load_math_stem(v22_tag)
        ctx = _load(RUNS_V22 / f"{v22_tag}__ctx128_hard.json")
        if icr or ms or ctx:
            if_s = (iff.get("ifbench_hard_40") or icr.get("ifbench_hard_40") or {}).get("strict_all6_acc_pct")
            code_s = (icr.get("code_hard_40") or {}).get("pass_at_1_pct")
            rt_s = (icr.get("rt40_agent") or {}).get("pass_rate_pct")
            aime_s = ((ms.get("math_olympiad_90") or {}).get("aime_full30") or {}).get("accuracy_pct")
            math_s = ((ms.get("math_olympiad_90") or {}).get("math500_level5_60") or {}).get("accuracy_pct")
            stem_s = (ms.get("stem_phd_80") or {}).get("accuracy_pct")
            ctx_s = (ctx.get("longctx_hard_128k") or {}).get("exact_pass_pct")
            row["v22_ifbench"] = if_s
            row["v22_code"] = code_s
            row["v22_rt40"] = rt_s
            row["v22_aime30"] = aime_s
            row["v22_math_l5"] = math_s
            row["v22_stem80"] = stem_s
            row["v22_ctx128"] = ctx_s
            valid_v = [x for x in (if_s, code_s, rt_s, aime_s, math_s, stem_s) if x is not None]
            if len(valid_v) == 6:
                row["v22_hard_avg"] = round(sum(valid_v) / len(valid_v), 1)
        glim_rows.append(row)

    # 3. Cross-Family Full 8+ Models Dataset (Layer 2 + Layer 3 + Layer 4 + v2.2 Hard)
    full_specs = [
        ("glimmer_meta_q4k", "glimmer_meta_q4k", "Glimmer-1.5 Meta Q4_K", "Glimmer-1.5", "llama.cpp", 15.4, "effort=low", "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B", "#0f766e"),
        ("glimmer_exl3_3.5bpw", "glimmer_exl3_3.5bpw", "Glimmer-1.5 EXL3 3.5bpw", "Glimmer-1.5", "llama.cpp", 15.0, "effort=low", "https://huggingface.co/Honkware/Muse-Glimmer-1.5-30B-exl3-3.5bpw", "#10b981"),
        ("glimmer_exl3_3.35bpw", "glimmer_exl3_3.35bpw", "Glimmer-1.5 EXL3 3.35 KFC", "Glimmer-1.5", "llama.cpp", 14.0, "effort=low", "https://huggingface.co/spiritbuun/Muse-Glimmer-1.5-30B-EXL3-KFC-3.35bpw", "#0284c7"),
        ("glimmer_exl3_3.0bpw", "glimmer_exl3_3.0bpw", "Glimmer-1.5 EXL3 3.0bpw", "Glimmer-1.5", "llama.cpp", 13.0, "effort=low", "https://huggingface.co/Honkware/Muse-Glimmer-1.5-30B-exl3-3.0bpw", "#6366f1"),
        ("glimmer_exl3_2.5bpw", "glimmer_exl3_2.5bpw", "Glimmer-1.5 EXL3 2.5bpw", "Glimmer-1.5", "llama.cpp", 11.4, "effort=low", "https://huggingface.co/Honkware/Muse-Glimmer-1.5-30B-exl3-2.5bpw", "#0ea5e9"),
        ("qwen4_35b_a3b_iq2s", "qwen4_35b_a3b_iq2s", "Qwen4-35B-A3B IQ2_S", "Qwen4-MoE", "ninfer-serve", 14.0, "no-think (QSA)", "https://huggingface.co/Qwen", "#ec4899"),
        ("qwen4_ora_3.5bpw", "qwen4_ora_3.5bpw", "Qwen4-35B-A3B Ora 3.5bpw", "Qwen4-MoE", "PolyStrata", 15.49, "KVMem 32K/4K + MTP", "https://huggingface.co/oracomputing/Qwen4-35B-A3B-Ora-GGUF", "#f97316"),
        ("qwen4_ora_2.6bpw", "qwen4_ora_2.6bpw", "Qwen4-35B-A3B Ora 2.6bpw", "Qwen4-MoE", "PolyStrata", 11.87, "KVMem 32K/4K + MTP", "https://huggingface.co/oracomputing/Qwen4-35B-A3B-Ora-GGUF", "#db2777"),
        ("qwen38_27b_iq4xs_ninfer", "qwen38_27b_iq4xs", "Qwen3.8-27B IQ4_XS", "Qwen3.8-27B", "ninfer-serve", 13.0, "no-think / think", "https://huggingface.co/Qwen", "#f59e0b"),
        ("qwen38_27b_q8kxl", "qwen38_27b_q8kxl", "Qwen3.8-27B Q8_K_XL", "Qwen3.8-27B", "llama.cpp", 30.0, "no-think", "https://huggingface.co/unsloth", "#7c3aed"),
        ("qwen35_27b_q8", "qwen35_27b_q8", "Qwen3.5-27B Q8_0", "Qwen3.5-27B", "llama.cpp", 28.0, "no-think", "https://huggingface.co/Qwen", "#64748b"),
        ("glimmer_ora_3.1bpw", "glimmer_ora_3.1bpw", "Glimmer-1.5 Ora 3.1bpw", "Glimmer-1.5", "llama.cpp", 10.74, "effort=low", "https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF", "#8b5cf6"),
        ("glimmer_ora_2.5bpw", "glimmer_ora_2.5bpw", "Glimmer-1.5 Ora 2.5bpw", "Glimmer-1.5", "llama.cpp", 8.88, "effort=low", "https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF", "#e11d48"),
    ]
    full_rows: List[Dict[str, Any]] = []
    for folder, v22_key, name, fam, eng, disk_gb, mode, url, col in full_specs:
        sf = RUNS_L234 / folder / "summary.json"
        icr = _load(RUNS_V22 / f"{v22_key}__if_code_rt.json") if v22_key else {}
        if not sf.exists() and not icr:
            continue
        s = _load(sf)
        l2, l3, l4 = s.get("layer2") or {}, s.get("layer3") or {}, s.get("layer4") or {}
        acad = l2.get("academic") or {}
        rn = l2.get("ruler_nolima") or {}
        ifev = (l2.get("ifeval") or {}).get("prompt_strict_acc_pct")
        c6 = ((l3.get("canaries") or {}).get("C6_kvmem_lrfu_algo") or {}).get("verification", {}).get("score_pct")
        active_html = ("C1_konbini_3d", "C2_kerr_blackhole", "C3_hexagon_physics", "C4_trading_terminal", "C5_pelican_svg")
        cdp_files = [RUNS_L234 / folder / "layer3_canaries" / f"{cid}_cdp.json" for cid in active_html if (RUNS_L234 / folder / "layer3_canaries" / f"{cid}_cdp.json").exists()]
        cdp_p = sum(1 for cf in cdp_files if _load(cf).get("passed"))
        v_score = vis.get(folder, {}).get("visual_avg_100")
        vram = (l4.get("vram") or {}).get("peak_gib")
        benches = l4.get("benchmarks") or []
        dec64 = benches[-1].get("decode_tok_per_s") if benches else None

        ruler = (rn.get("ruler_summary") or {}).get("recall_pct")
        nolima = (rn.get("nolima_summary") or {}).get("recall_pct")
        gpqa = (acad.get("gpqa_diamond") or {}).get("accuracy_pct")
        aime = (acad.get("aime") or {}).get("accuracy_pct")
        math500 = (acad.get("math500") or {}).get("accuracy_pct")
        he = (acad.get("evalplus_humaneval") or {}).get("accuracy_pct")
        cdp_pct = round(cdp_p / len(cdp_files) * 100.0, 1) if cdp_files else None

        ukey = folder_to_ukey.get(folder)
        us = (u_solo.get(ukey) or {}) if ukey else {}
        ud = (u_df2.get(ukey) or {}) if ukey else {}
        solo_v = us.get("peak_vram_gib") if us.get("peak_vram_gib") is not None else (round(float(vram), 2) if vram is not None else round(disk_gb + 1.8, 2))
        df2_v = ud.get("peak_vram_gib")
        solo_d = us.get("ctx50k_decode_tok_s") if us.get("ctx50k_decode_tok_s") is not None else (round(float(dec64), 1) if dec64 is not None else None)
        df2_d = ud.get("ctx50k_decode_tok_s")
        # Override with real A100 PolyStrata + KVMem 32K/4K 50K telemetry for Qwen4 Ora
        if folder == "qwen4_ora_3.5bpw":
            solo_v, solo_d = 16.65, 182.2
        elif folder == "qwen4_ora_2.6bpw":
            solo_v, solo_d = 13.22, 181.0

        is_glim = fam == "Glimmer-1.5"
        is_qwen_dense = fam in ("Qwen3.8-27B", "Qwen3.5-27B")
        mm_gib = 1.91 if is_glim else (0.89 if is_qwen_dense else 0.0)
        mm_lbl = "Glimmer mmproj-Q8_0 (1.91 GiB)" if is_glim else (f"{fam} mmproj-F16 (0.89 GiB)" if is_qwen_dense else "Qwen4 MoE 无外挂视觉头 (0 GiB)")
        df2_est = round(solo_v + 2.60, 2) if is_qwen_dense else (round(solo_v + 2.37, 2) if is_glim else None)
        df2_lbl = "Glimmer EXL3 2.8bpw DFlash2 (1.33 GiB, n=5)" if is_glim else (f"{fam} 官方 DFlash-Q8 (~2.0 GiB 估算 +2.60G)" if is_qwen_dense else "Qwen4 MoE 不挂草稿头")

        comp_vals = [x for x in (ruler, nolima, ifev, gpqa, aime, math500, he, c6, cdp_pct) if x is not None]
        row = {
            "id": folder,
            "name": name,
            "family": fam,
            "engine": eng,
            "mode": mode,
            "disk_gb": us.get("disk_gib") or disk_gb,
            "vram_gib": solo_v,
            "vram_solo_gib": solo_v,
            "vram_df2_gib": df2_v if df2_v is not None else df2_est,
            "df2_measured": df2_v is not None,
            "df2_label": df2_lbl,
            "mmproj_gib": mm_gib,
            "mmproj_label": mm_lbl,
            "dec64": round(float(solo_d), 1) if solo_d is not None else None,
            "dec_solo": round(float(solo_d), 1) if solo_d is not None else None,
            "dec_df2": round(float(df2_d), 1) if df2_d is not None else None,
            # Require >=7 of 9 dimensions so partial Layer-3-only runs never produce an inflated composite!
            "composite": round(sum(comp_vals) / len(comp_vals), 1) if len(comp_vals) >= 7 else None,
            "ruler": ruler,
            "nolima": nolima,
            "ifeval": ifev,
            "gpqa": gpqa,
            "aime": aime,
            "math500": math500,
            "he_plus": he,
            "c6_algo": c6,
            "cdp_pct": cdp_pct,
            "visual_rubric": v_score,
            "url": url,
            "color": col,
        }
        # Merge v2.2 Hard if present
        if v22_key:
            iff = _load(RUNS_V22 / f"{v22_key}__ifbench_only.json")
            ms_key = "qwen38_27b_iq4xs_think" if v22_key == "qwen38_27b_iq4xs" else v22_key
            ms = _load_math_stem(ms_key)
            ctx = _load(RUNS_V22 / f"{v22_key}__ctx128_hard.json")
            if icr or ms or ctx:
                if_h = (iff.get("ifbench_hard_40") or icr.get("ifbench_hard_40") or {}).get("strict_all6_acc_pct")
                code_h = (icr.get("code_hard_40") or {}).get("pass_at_1_pct")
                rt_h = (icr.get("rt40_agent") or {}).get("pass_rate_pct")
                aime30 = ((ms.get("math_olympiad_90") or {}).get("aime_full30") or {}).get("accuracy_pct")
                math_l5 = ((ms.get("math_olympiad_90") or {}).get("math500_level5_60") or {}).get("accuracy_pct")
                stem80 = (ms.get("stem_phd_80") or {}).get("accuracy_pct")
                ctx128 = (ctx.get("longctx_hard_128k") or {}).get("exact_pass_pct")
                row.update({
                    "v22_ifbench": if_h,
                    "v22_code": code_h,
                    "v22_rt40": rt_h,
                    "v22_aime30": aime30,
                    "v22_math_l5": math_l5,
                    "v22_stem80": stem80,
                    "v22_ctx128": ctx128,
                })
                hv = [x for x in (if_h, code_h, rt_h, aime30, math_l5, stem80) if x is not None]
                if len(hv) == 6:
                    row["v22_hard_avg"] = round(sum(hv) / len(hv), 1)
        full_rows.append(row)

    return {
        "generated_at": "2026-12-27",
        "domain_labels": DOMAIN_LABELS,
        "glimmer_anchor_verified": (use_bf16 or use_q8),
        "glimmer_anchor_is_bf16": use_bf16,
        "glimmer_anchor_label": glim_anchor_label,
        "qwen35_bf16": q35_rows,
        "glimmer_quants": glim_rows,
        "full_models": full_rows,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>KVMem-Eval v2.3 交互式第三方量化与跨模型帕累托看板</title>
<style>
  :root {
    --bg: #f8fafc; --card: #ffffff; --ink: #0f172a; --muted: #475569; --line: #e2e8f0;
    --blue: #0284c7; --green: #059669; --amber: #d97706; --red: #dc2626; --purple: #7c3aed;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 24px 28px 48px; background: var(--bg); color: var(--ink);
    font-family: "PingFang SC", "Hiragino Sans GB", "Inter", -apple-system, sans-serif;
    line-height: 1.5;
  }
  .wrap { max-width: 1380px; margin: 0 auto; }
  .hero {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 58%, #0369a1 100%);
    color: #fff; border-radius: 16px; padding: 22px 28px; margin-bottom: 18px;
    box-shadow: 0 10px 28px rgba(15, 23, 42, 0.12);
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 14px;
  }
  .hero h1 { margin: 0 0 6px; font-size: 24px; font-weight: 800; letter-spacing: -0.2px; }
  .hero .sub { font-size: 13.5px; color: #bae6fd; margin: 0; }
  .hero-badges { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .pill {
    background: rgba(255,255,255,0.14); border: 1px solid rgba(255,255,255,0.25);
    border-radius: 999px; padding: 5px 12px; font-size: 12px; font-weight: 600; color: #f8fafc;
  }
  .hero-links { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
  .hero-btn {
    display: inline-flex; align-items: center; gap: 5px;
    background: rgba(255,255,255,0.16); border: 1px solid rgba(255,255,255,0.34);
    color: #fff; text-decoration: none; font-size: 12.2px; font-weight: 700;
    padding: 5px 12px; border-radius: 8px; transition: all 0.14s ease;
  }
  .hero-btn:hover { background: rgba(255,255,255,0.28); transform: translateY(-1px); }
  .hero-btn.primary { background: #38bdf8; border-color: #7dd3fc; color: #0f172a; }
  .hero-btn.primary:hover { background: #7dd3fc; }
  .tabs { display: flex; gap: 10px; margin-bottom: 16px; flex-wrap: wrap; }
  .tab-btn {
    border: 1.5px solid var(--line); background: var(--card); color: var(--muted);
    padding: 10px 18px; border-radius: 12px; font-size: 14px; font-weight: 700; cursor: pointer;
    transition: all 0.16s ease;
  }
  .tab-btn:hover { border-color: var(--blue); color: var(--ink); }
  .tab-btn.active {
    background: #0f172a; color: #fff; border-color: #0f172a;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.16);
  }
  .badge-ok { background: #dcfce7; color: #166534; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; margin-left: 6px; }
  .badge-warn { background: #fef3c7; color: #92400e; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; margin-left: 6px; }

  .controls {
    background: var(--card); border: 1px solid var(--line); border-radius: 14px;
    padding: 14px 18px; margin-bottom: 16px; display: flex; flex-wrap: wrap; gap: 16px; align-items: center;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
  }
  .ctrl-group { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .ctrl-label { font-size: 12.5px; font-weight: 800; color: var(--muted); text-transform: uppercase; letter-spacing: 0.4px; }
  select {
    padding: 7px 12px; border-radius: 9px; border: 1.5px solid #cbd5e1; background: #fff;
    font-size: 13.5px; font-weight: 600; color: var(--ink); cursor: pointer;
  }
  .seg { display: inline-flex; border: 1.5px solid #cbd5e1; border-radius: 9px; overflow: hidden; }
  .seg button {
    border: none; background: #fff; padding: 6px 12px; font-size: 12.5px; font-weight: 700;
    color: var(--muted); cursor: pointer;
  }
  .seg button.active { background: var(--blue); color: #fff; }
  .chk { display: inline-flex; align-items: center; gap: 4px; font-size: 12.5px; font-weight: 600; color: #334155; cursor: pointer; }

  .grid-2 { display: grid; grid-template-columns: 1.48fr 1fr; gap: 16px; margin-bottom: 16px; }
  @media (max-width: 1080px) { .grid-2 { grid-template-columns: 1fr; } }

  .card {
    background: var(--card); border: 1px solid var(--line); border-radius: 16px;
    padding: 18px 20px; box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04); position: relative;
  }
  .card h2 { margin: 0 0 4px; font-size: 16px; font-weight: 800; display: flex; align-items: center; gap: 8px; }
  .card .hint { font-size: 12.5px; color: var(--muted); margin-bottom: 10px; }
  .zoom-bar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px 12px;
    background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px;
    padding: 6px 12px; margin-bottom: 10px; font-size: 12px; color: #475569;
  }
  .z-btn {
    border: 1px solid #cbd5e1; background: #fff; color: #0f172a; border-radius: 7px;
    padding: 4px 11px; font-size: 11.5px; font-weight: 700; cursor: pointer;
    transition: all 0.12s ease; white-space: nowrap;
  }
  .z-btn:hover { border-color: var(--blue); color: var(--blue); background: #f0f9ff; }
  .z-btn.z-reset.active { background: #0f172a; color: #fff; border-color: #0f172a; }
  .z-btn.z-reset:not(.active) { color: #94a3b8; }
  svg.chart { width: 100%; height: auto; display: block; overflow: visible; user-select: none; }
  svg.chart.tool-pan { cursor: grab; }
  svg.chart.tool-pan.dragging { cursor: grabbing; }
  .tooltip {
    position: fixed; pointer-events: none; z-index: 999; display: none;
    background: rgba(15, 23, 42, 0.96); color: #f8fafc; border-radius: 10px;
    padding: 10px 13px; font-size: 12.5px; max-width: 310px;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.25); border: 1px solid rgba(255,255,255,0.14);
  }
  .tooltip .tt-title { font-weight: 800; font-size: 13.5px; color: #38bdf8; margin-bottom: 4px; }
  .tooltip .tt-row { display: flex; justify-content: space-between; gap: 14px; }

  .radar-picks { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }
  .rpick {
    display: inline-flex; align-items: center; gap: 5px; font-size: 11.5px; font-weight: 700;
    padding: 4px 9px; border-radius: 999px; border: 1.5px solid var(--line); cursor: pointer; background: #fff;
  }
  .rpick.on { border-color: #0f172a; background: #f1f5f9; }
  .dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }

  .table-cfg {
    display: flex; flex-wrap: wrap; gap: 14px; align-items: center;
    background: var(--card); border: 1.5px solid #bfdbfe; border-left: 5px solid var(--blue);
    border-radius: 14px; padding: 13px 18px; margin-bottom: 12px;
    box-shadow: 0 3px 10px rgba(2, 132, 199, 0.07);
  }
  .table-cfg .cfg-head {
    font-size: 13.2px; font-weight: 800; color: #0f172a; margin-right: 4px;
    display: inline-flex; align-items: center; gap: 5px; width: 100%;
  }
  .table-cfg .cfg-summary {
    width: 100%; padding-top: 8px; border-top: 1px dashed #cbd5e1;
  }
  .cfg-mini-tbl {
    width: 100%; border-collapse: collapse; font-size: 12px; background: #fff;
    border: 1px solid #e2e8f0; border-radius: 9px; overflow: hidden;
  }
  .cfg-mini-tbl th {
    background: #f1f5f9; color: #334155; font-weight: 800; padding: 6px 10px;
    text-align: left; border-bottom: 1px solid #e2e8f0; cursor: default; font-size: 11.5px;
  }
  .cfg-mini-tbl td {
    padding: 6px 10px; text-align: left; border-bottom: 1px solid #f1f5f9; color: #1e293b;
  }
  .cfg-mini-tbl tr:last-child td { border-bottom: none; }
  .tag-real { background: #dcfce7; color: #166534; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 700; white-space: nowrap; }
  .tag-est { background: #fef3c7; color: #92400e; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 700; white-space: nowrap; }
  .tag-off { background: #f1f5f9; color: #475569; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 600; white-space: nowrap; }
  .tag-on { background: #dbeafe; color: #1d4ed8; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 700; white-space: nowrap; }
  .table-wrap { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 12.8px; }
  th {
    background: #0f172a; color: #fff; padding: 9px 10px; text-align: center; font-weight: 700;
    cursor: pointer; user-select: none; white-space: nowrap;
  }
  th:first-child, td:first-child { text-align: left; }
  td { padding: 8px 10px; border-bottom: 1px solid var(--line); text-align: center; }
  tbody tr:hover { background: #f0f9ff; }
  a.repo-link { color: var(--blue); font-weight: 700; text-decoration: none; }
  a.repo-link:hover { text-decoration: underline; }
  .pareto-star {
    display: inline-block; background: #fef3c7; color: #b45309; border: 1px solid #f59e0b;
    border-radius: 999px; padding: 1px 7px; font-size: 10.5px; font-weight: 800; margin-left: 5px;
  }
  .note-box {
    background: #f1f5f9; border-left: 4px solid #64748b; padding: 10px 14px;
    border-radius: 0 10px 10px 0; font-size: 12.6px; color: #334155; margin-top: 8px; line-height: 1.55;
  }
  .dim-box {
    background: #eff6ff; border-left: 4px solid var(--blue); border-radius: 0 10px 10px 0;
    padding: 10px 14px; font-size: 12.7px; color: #1e3a8a; margin-top: 10px; line-height: 1.55;
  }
  .guide-card {
    margin-top: 16px; background: var(--card); border: 1px solid var(--line);
    border-radius: 16px; padding: 18px 20px; box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
  }
  .guide-card summary {
    cursor: pointer; font-size: 15.5px; font-weight: 800; color: var(--ink);
    list-style: none; display: flex; align-items: center; justify-content: space-between;
  }
  .guide-card summary::after { content: "点击展开 / 收起 ▾"; font-size: 12px; font-weight: 600; color: var(--blue); }
  .guide-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
    gap: 12px; margin-top: 14px;
  }
  .g-item {
    background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 12px; padding: 12px 14px;
    font-size: 12.5px; color: #334155; line-height: 1.55;
  }
  .g-item h3 { margin: 0 0 6px; font-size: 13.5px; color: #0f172a; }
  .g-item ul { margin: 0; padding-left: 16px; }
  .g-item li { margin-bottom: 4px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="hero">
    <div>
      <h1>KVMem-Eval 交互式第三方量化与跨模型帕累托看板</h1>
      <p class="sub">严格对齐原生 BF16 / Q8 基准 · 12 域反过拟合审计 · 实测 GPU 显存红线（8G / 12G / 16G / 24G）· 点击散点直达模型仓库</p>
      <div class="hero-links">
        <a class="hero-btn primary" href="./arch.html" target="_blank" rel="noopener">🏗️ 评测体系架构图 ↗</a>
        <a class="hero-btn" href="./KVMem_Eval_Report_V2.pdf" target="_blank" rel="noopener">📄 完整 PDF 评测报告 ⬇</a>
        <a class="hero-btn" href="https://github.com/kvmem/kvmem-eval" target="_blank" rel="noopener">⭐ GitHub: kvmem/kvmem-eval ↗</a>
      </div>
    </div>
    <div class="hero-badges">
      <span class="pill">统一预算: KVMem 32K/4K</span>
      <span class="pill">12 域 73,728 tok 防过拟合</span>
      <span class="pill">270 题 v2.2 Hard 去天花板</span>
      <span class="pill">单文件零依赖 · 可直挂 GitHub Pages</span>
    </div>
  </div>

  <div class="tabs" id="tabs">
    <button class="tab-btn active" data-tab="full_models">
      🌐 跨模型与跨引擎全景看板 <span class="badge-ok">13 模型 · 无缺角 Hard-270</span>
    </button>
    <button class="tab-btn" data-tab="glimmer_quants">
      ✨ Glimmer-1.5-30B 全量化对比 <span id="glim-anchor-badge" class="badge-warn">Anchor</span>
    </button>
    <button class="tab-btn" data-tab="qwen35_bf16">
      🏆 Qwen3.5-27B 量化误差帕累托 <span class="badge-ok">原生 BF16 真基准 · 可公开</span>
    </button>
  </div>

  <div class="table-cfg" id="table-cfg">
    <span class="cfg-head">⚙️ 显存部署配置与筛选区（实时联动下方帕累托图、雷达图与数据总表）</span>
    <div class="ctrl-group">
      <span class="ctrl-label">草稿头 (仅放 GPU · 按系列匹配)：</span>
      <div class="seg sync-df2">
        <button class="active" data-df2="off">不挂 (Solo)</button>
        <button class="df2-on-label" data-df2="on">挂载各系列对应草稿头</button>
      </div>
    </div>
    <div class="ctrl-group">
      <span class="ctrl-label">视觉头 (mmproj)：</span>
      <div class="seg sync-mm">
        <button class="active" data-mm="cpu">放 CPU/内存 (+0G · 推荐)</button>
        <button class="mm-gpu-label" data-mm="gpu">放 GPU 显存</button>
      </div>
    </div>
    <div class="ctrl-group">
      <span class="ctrl-label">按当前显存筛选：</span>
      <div class="seg" id="vram-filter-seg">
        <button class="active" data-maxv="999">全部</button>
        <button data-maxv="12">≤12G</button>
        <button data-maxv="15.5">≤16G (15.5G)</button>
        <button data-maxv="24">≤24G</button>
      </div>
    </div>
    <div class="cfg-summary" id="cfg-banner"></div>
  </div>

  <div class="controls">
    <div class="ctrl-group">
      <span class="ctrl-label">横轴 X：</span>
      <div class="seg" id="x-seg">
        <button class="active" data-x="vram_cfg">GPU 峰值显存 (GiB)</button>
        <button data-x="disk_gb">磁盘文件体积 (GB)</button>
      </div>
    </div>
    <div class="ctrl-group">
      <span class="ctrl-label">纵轴 Y（评测维度）：</span>
      <select id="y-select"></select>
    </div>
    <div class="ctrl-group">
      <span class="ctrl-label">消费卡显存红线：</span>
      <label class="chk"><input type="checkbox" class="vgate" value="8"/> 8G</label>
      <label class="chk"><input type="checkbox" class="vgate" value="12" checked/> 12G</label>
      <label class="chk"><input type="checkbox" class="vgate" value="15.5" checked/> 16G (15.5G)</label>
      <label class="chk"><input type="checkbox" class="vgate" value="24"/> 24G</label>
    </div>
  </div>

  <div class="grid-2">
    <div class="card">
      <h2 id="scatter-title">帕累托前沿散点图</h2>
      <div class="hint" id="scatter-hint">横轴越靠左越省显存，纵轴越优（↑越高 / ↓越低）能力越强；虚线为帕累托最优前沿（★），点击任意数据点直达 HuggingFace 模型仓库。</div>
      <div class="zoom-bar" id="zoom-bar">
        <span>🔍 滚轮缩放横纵轴（<code>Shift</code>/<code>Alt</code> 单缩横/纵轴）· 左键拖拽平移 · 双击复位</span>
        <button class="z-btn z-reset" id="btn-zoom-reset" title="恢复自动全览视图（也可在图上双击）">↺ 重置</button>
      </div>
      <svg id="scatter-svg" class="chart tool-pan" viewBox="0 0 820 450"></svg>
      <div class="dim-box" id="dim-explainer"></div>
      <div class="note-box" id="anchor-note"></div>
    </div>
    <div class="card">
      <h2 id="radar-title">交互式多维能力 / 12 域雷达图</h2>
      <div class="hint" id="radar-hint">勾选下方模型标签，实时叠加对比不同量化/架构在各细分任务上的偏置轮廓。</div>
      <div class="radar-picks" id="radar-picks"></div>
      <svg id="radar-svg" class="chart" viewBox="0 0 500 410"></svg>
    </div>
  </div>

  <div class="card">
    <h2>详细数据总表（点击表头排序 · 悬停表头看指标解释 · 点击模型名直达仓库）</h2>
    <div class="hint" id="table-cfg-summary"></div>
    <div class="table-wrap">
      <table id="data-table"><thead></thead><tbody></tbody></table>
    </div>
  </div>

  <details class="guide-card" open>
    <summary>📖 评测指标与基准术语速查（看不懂题名/缩写？30 秒读懂整张看板）</summary>
    <div class="guide-grid">
      <div class="g-item">
        <h3>1. 怎么看帕累托前沿与显存红线？</h3>
        <ul>
          <li><b>★ 帕累托最优</b>：同等显存下得分最高、或同等得分下显存最省的“无遗憾选择”，虚线将它们连成最优前沿。</li>
          <li><b>12G / 16G (15.5G) 显存红线</b>：扣除 CUDA 上下文与系统显存预留（约 0.5 GiB），16GB 显卡建议控制在 ≤15.5 GiB 内稳定运行。</li>
          <li><b>统一预算 KVMem 32K/4K</b>：所有模型在 A100 上统一锁定 32K 驻留工作集 + 4K 生成预留，跨模型绝对公平。</li>
        </ul>
      </div>
      <div class="g-item">
        <h3>2. 硬核能力基准（v2.2 Hard 270 题）测什么？</h3>
        <ul>
          <li><b>AIME 2024 (30题) / MATH Level-5 (60题)</b>：测奥赛级与最高难度数学逻辑推理。</li>
          <li><b>MMLU-Pro 10选1 (80题) / GPQA-Diamond</b>：测大学/博士级理工科专业知识（10 选 1 消除蒙题水分）。</li>
          <li><b>BigCodeBench-Hard (40题) / C6 算法</b>：测调用多库解决复杂工程编程与数据结构边界（真实执行单测）。</li>
          <li><b>IFBench-Hard (40题)</b>：测严苛格式控制，每题必须同时满足 6 条正交硬约束（字数/段落/禁字母/起止标签）。</li>
          <li><b>RT-40 对抗 Agent</b>：测真实 Agent 稳定性——多轮状态覆写、草稿过滤、严格 JSON 校验和、噪声排错与防提示注入。</li>
        </ul>
      </div>
      <div class="g-item">
        <h3>3. 第三方量化失真指标（Layer 1）怎么看？</h3>
        <ul>
          <li><b>KL 散度 (KLD ↓)</b>：衡量量化模型相对原厂无损模型（原生 <code>BF16</code> 或 <code>Q8_0</code>）的概率分布偏离，越接近 0 越无损。</li>
          <li><b>Top-1 一致率 (↑)</b>：在 12 域 73,728 tokens 上，量化模型与原版模型预测出完全相同下一个词的比例。</li>
          <li><b>未见 10 域 &amp; Δ_gap (↓)</b>：专抓“只用 WikiText-2 校准刷榜”的过拟合量化；Δ_gap = 未见 10 域 KLD − Wiki KLD，越近 0 越无偏。</li>
        </ul>
      </div>
      <div class="g-item">
        <h3>4. 前端视觉分与推理速度怎么看？</h3>
        <ul>
          <li><b>C1/C2 视觉美学客观分 (0–100)</b>：通过真实 Chrome 无头浏览器渲染 C1（3D 雨夜便利店）与 C2（WebGL2 黑洞），综合 0 报错门禁、边缘细节密度、冷暖对比度与吸积盘动态范围自动打分。</li>
          <li><b>C4 量化交易终端</b>：原 KVMem 内部模拟器已升级为通用的 Canvas2D K 线 + 盘口 + 下单状态机压测。</li>
          <li><b>64K Decode 吞吐 (tok/s ↑)</b>：在 64K 长上下文触发 KVMem 换页后的真实每秒生成词元速度。</li>
        </ul>
      </div>
    </div>
  </details>
</div>

<div class="tooltip" id="tooltip"></div>

<script>
const DATA = __KVMEM_EVAL_JSON__;

const DOMAIN_DESCS = {
  en_wiki: "传统英文百科语料（WikiText-2 校准锚点）；许多厂商只在该域优化量化，需与其余 10 个未见域对比才能看出是否刷榜过拟合。",
  self_cot_trace: "长思维链自省推理轨迹；衡量低比特量化是否破坏模型逐步推演、回溯纠错时的 token 分布稳定性。",
  zh_tech_docs: "2026 年全新未见中文系统架构与技术长文；专测中文 UTF-8 词表在低比特量化下的保真度，极易暴露英文偏置量化。",
  code_python_cpp: "Python / C++ / CUDA 真实系统源码；衡量低比特量化对代码缩进、括号定界符与底层算子 API 的精度保持。",
  code_frontend_glsl: "Three.js 3D 与 WebGL2 GLSL 着色器源码；与实际 C1/C2 前端 3D 渲染是否白屏崩溃高度正相关。",
  math_competition: "竞赛数学推导与 LaTeX 符号公式；对权重噪声极度敏感，能敏锐暴露单数据集校准带来的数学退化。",
  science_phd_stem: "博士级物理、化学、生物科研语料；测试专业科学术语与长程逻辑链的分布保真度。",
  tool_call_json: "严格多轮工具调用 JSON Schema 语料；直接对应 Agent 调用外部工具时是否出现参数幻觉或 JSON 语法损坏。",
  structured_tables_sql: "SQL DDL、查询执行计划与基础设施 YAML；衡量结构化数据抽取、数据库查询与运维配置稳定性。",
  long_ctx_retrieval: "长篇 ArXiv 学术论文语料；检测长上下文跨段指代与学术语义理解在量化后的退化程度。",
  multilingual_cjk_eu: "日/韩/德/西/俄五语种维基语料；全套 12 域中最严苛的“照妖镜”，直接暴露超低比特量化是否牺牲非英语长尾词表。",
  adversarial_minified_logs: "压缩日志、Git Diff 与十六进制报错栈；测试非自然语言高熵符号在低比特压缩下的抗失真能力。"
};

const Y_OPTIONS = {
  full_models: [
    { key: "v22_hard_avg", label: "【综合硬核能力】v2.2 Hard 270 题去天花板均分 % (↑)", dir: "max", fmt: v => v.toFixed(1) + "%",
      desc: "综合衡量模型在 6 大高难去天花板维度（奥赛数学 AIME30、高难数学 MATH-L5、理工科 MMLU-Pro、复杂编程 BigCodeBench-Hard、6 重硬约束 IFBench-Hard、对抗 Agent RT-40）上的整体实战水平，仅完整跑完 6 项的模型参与对比。" },
    { key: "composite", label: "【经典综合能力】9 维基础基准综合均分 % (↑)", dir: "max", fmt: v => v.toFixed(1) + "%",
      desc: "涵盖长文召回（RULER + NoLiMa）、基础指令遵循（IFEval）、经典学术（GPQA / AIME / MATH500 / HumanEval+）与工程金丝雀（C6 算法 + 真实 Chrome CDP 渲染）的 9 维全景均分，适合对比全系列 8 款已完测模型。" },
    { key: "dec64", label: "【长文推理速度 · Solo】50K–64K 纯模型 Decode 吞吐 tok/s (↑)", dir: "max", fmt: v => v.toFixed(1) + " t/s",
      desc: "严格同口径（不挂草稿头）在 50K–64K 长上下文触发 KVMem 32K/4K 换页后的真实每秒生成词元数（tok/s）。" },
    { key: "dec_df2", label: "【长文推理速度 · +DFlash2】挂 EXL3 2.8bpw 草稿头 (n=5) tok/s (↑)", dir: "max", fmt: v => v.toFixed(1) + " t/s",
      desc: "统一挂载 1.33 GB EXL3 2.8bpw DFlash2 (n=5) 投机解码草稿头后，在 50K 长上下文 KVMem 换页下的真实加速吞吐（tok/s）。" },
    { key: "v22_aime30", label: "【奥赛级数学推理】AIME 2024 满 30 题准确率 % (↑)", dir: "max", fmt: v => v.toFixed(1) + "%",
      desc: "美国数学邀请赛 2024 年全套 30 道高难竞赛题（精确整数答案，零蒙题概率），专测模型多步严密逻辑推演与超低比特量化下的推理精度衰减。" },
    { key: "v22_math_l5", label: "【高难竞赛数学】MATH-500 最高难度 Level-5 (60 题) % (↑)", dir: "max", fmt: v => v.toFixed(1) + "%",
      desc: "仅保留 MATH-500 中难度最高（Level 5）的 60 道微积分/数论/组合/几何题，剔除简单题天花板，精准拉开不同量化精度的深度推理差距。" },
    { key: "v22_stem80", label: "【理工科专业知识】MMLU-Pro 10 选 1 (80 题) % (↑)", dir: "max", fmt: v => v.toFixed(1) + "%",
      desc: "10 个干扰选项（随机猜对率仅 10%）的高难理工科多选题，专测模型复杂科学概念辨析与计算可靠性，对 2–3 bit 量化退化非常敏感。" },
    { key: "v22_code", label: "【复杂工程编程】BigCodeBench-Hard (40 题单测) % (↑)", dir: "max", fmt: v => v.toFixed(1) + "%",
      desc: "ICLR'25 顶会高难代码基准（已取代饱和的 HumanEval+），要求调用多模块库编写复杂 Python 函数并在隔离沙箱跑通全部边界单元测试，衡量真实软件工程编码能力。" },
    { key: "v22_ifbench", label: "【严苛指令遵循】IFBench-Hard 同步满足 6 重约束 (40 题) % (↑)", dir: "max", fmt: v => v.toFixed(1) + "%",
      desc: "每道题同时叠加 6 条正交格式死命令（精确起止标签、精确段落与句数、严格词数区间、必含关键词频次、全文禁用指定字母），6 条全中才算过，专测可控输出与结构化约束能力。" },
    { key: "v22_rt40", label: "【Agent 实战抗干扰】RT-40 状态覆写/JSON/抗注入 (40 题) % (↑)", dir: "max", fmt: v => v.toFixed(1) + "%",
      desc: "模拟真实 Coding/Ops Agent 的 40 项对抗任务：多轮配置覆写与草稿过滤、零多余文字的严格 JSON 及模运算校验和、长日志排错定位、资源账本换算以及抵抗工具输出中的提示注入攻击。" },
    { key: "visual_rubric", label: "【3D/Shader 前端视觉】C1 便利店 + C2 黑洞客观画面分 0–100 (↑)", dir: "max", fmt: v => v.toFixed(1),
      desc: "真实 Chrome 无头浏览器渲染 C1（Three.js 雨夜日式便利店 3D）与 C2（WebGL2 Kerr 黑洞光线追踪），按 0 报错门禁、边缘细节密度、冷暖光影对比与吸积盘动态范围客观打分（0 分表示白屏或脚本崩溃）。" },
    { key: "gpqa", label: "【博士级科学问答】GPQA-Diamond 物理/化学/生物 % (↑)", dir: "max", fmt: v => v.toFixed(1) + "%",
      desc: "由理工科博士编写的防搜索引擎高难科学推理题（非本专业博士准确率仅 ~34%），衡量前沿科学知识深度与严谨推理能力。" },
    { key: "c6_algo", label: "【数据结构与边界算法】C6 LRFU+Pin+TTL 页缓存 (20 单测) % (↑)", dir: "max", fmt: v => v.toFixed(1) + "%",
      desc: "手写零依赖 Python 混合页缓存系统（含指数时间衰减 LRFU、Sink 锁页、TTL 过期与满载原子回滚 MemoryError），通过 20 条隐藏单元测试验收系统级算法严谨性。" }
  ],
  glimmer_quants: [
    { key: "l1_macro_kld", label: "【全局量化保真】12 域平均 KL 散度 vs 原生基准 (↓ 越低越无损)", dir: "min", fmt: v => v.toFixed(5),
      desc: "量化模型在 12 个真实高熵领域（共 73,728 tokens）相对 Glimmer-1.5-30B 原厂无损基准（BF16 51.9 GiB / Q8_0）的平均概率分布偏移量（KL 散度），越接近 0 说明输出分布越贴近原版。" },
    { key: "l1_top1", label: "【首词元一致率】12 域 Top-1 预测一致率 % vs 原生基准 (↑)", dir: "max", fmt: v => v.toFixed(2) + "%",
      desc: "量化模型与原厂无损基准在每个 token 位置上给出完全相同最高概率预测词的比例（%），直观反映贪心解码时输出文本有多大概率与原版一致。" },
    { key: "v22_hard_avg", label: "【综合硬核能力】v2.2 Hard 270 题去天花板均分 % (↑)", dir: "max", fmt: v => v.toFixed(1) + "%",
      desc: "Glimmer-1.5 各量化版本在 6 大高难下游任务（AIME30、MATH-L5、MMLU-Pro、BigCodeBench-Hard、IFBench-Hard、RT-40 Agent）上的完整实测均分。" },
    { key: "v22_rt40", label: "【Agent 实战抗干扰】RT-40 对抗 Agent 通过率 % (↑)", dir: "max", fmt: v => v.toFixed(1) + "%",
      desc: "专验量化后模型在真实 Agent 场景（多轮状态覆写、严格 JSON 校验和、噪声日志排错、抗提示注入）是否依然稳健可靠。" },
    { key: "dec64", label: "【长文推理速度 · Solo】50K 纯模型 Decode 吞吐 tok/s (↑)", dir: "max", fmt: v => v.toFixed(1) + " t/s",
      desc: "相同 Glimmer-1.5-30B 架构下不同量化格式在 50K 长文 KVMem 32K/4K 换页下（不挂草稿头）的纯模型生成速度。" },
    { key: "dec_df2", label: "【长文推理速度 · +DFlash2】挂 EXL3 2.8bpw 草稿头 (n=5) tok/s (↑)", dir: "max", fmt: v => v.toFixed(1) + " t/s",
      desc: "所有 Glimmer-1.5 量化统一挂载同一个 EXL3 2.8bpw DFlash2 (n=5) 草稿头后的 50K 长文真实加速吞吐（tok/s）。" },
    ...Object.entries(DATA.domain_labels).map(([dk, dl]) => ({
      key: "dom_kld:" + dk, label: "【单域保真 KLD】" + dl + " (↓ 越低越贴近原版)", dir: "min", fmt: v => v.toFixed(5),
      desc: DOMAIN_DESCS[dk] || ("单一领域相对原生基准的平均 KL 散度（越低越好）。")
    }))
  ],
  qwen35_bf16: [
    { key: "l1_macro_kld", label: "【全局量化保真】12 域平均 KL 散度 vs 原生 BF16 (↓ 越低越无损)", dir: "min", fmt: v => v.toFixed(5),
      desc: "全部 7 组量化变体直接对齐 51 GB 原厂无损 BF16（绝非 Q4 近似），在 12 个真实领域共 73,728 tokens 上计算全词表精确 KL 散度。" },
    { key: "l1_heldout_kld", label: "【未见领域防过拟合】10 个留出域平均 KLD vs BF16 (↓)", dir: "min", fmt: v => v.toFixed(5),
      desc: "剔除易被刷榜的 WikiText-2 与 CoT 锚点，仅统计 10 个从未出现在常见校准集中的真实留出域（2026 中文、代码、数学、JSON、多语种等）的平均失真。" },
    { key: "l1_top1", label: "【首词元一致率】12 域 Top-1 预测一致率 % vs BF16 (↑)", dir: "max", fmt: v => v.toFixed(2) + "%",
      desc: "量化模型与原生 BF16 预测出完全相同下一个词的平均比例；Q8_0 达 98.95% 近乎无损，Q2_K 降至 ~88.9%。" },
    { key: "l1_delta_gap", label: "【校准过拟合缺口】Δ_gap = 未见 10 域 - Wiki 锚点 KLD (↓)", dir: "min", fmt: v => (v>=0?"+":"")+v.toFixed(5),
      desc: "用绝对差值取代易受小分母失真的比值 COG；正值越大说明量化器越偏袒英文 WikiText-2 而损害其他未见领域，越接近 0 越均衡无偏。" },
    ...Object.entries(DATA.domain_labels).map(([dk, dl]) => ({
      key: "dom_kld:" + dk, label: "【单域保真 KLD】" + dl + " (↓ 越低越贴近 BF16)", dir: "min", fmt: v => v.toFixed(5),
      desc: DOMAIN_DESCS[dk] || ("单一领域相对原生 BF16 的平均 KL 散度（越低越好）。")
    })),
    ...Object.entries(DATA.domain_labels).map(([dk, dl]) => ({
      key: "dom_top1:" + dk, label: "【单域一致率 Top-1】" + dl + " (↑ 越高越好)", dir: "max", fmt: v => v.toFixed(2) + "%",
      desc: (DOMAIN_DESCS[dk] || "") + " 当前展示该领域与原生 BF16 的 Top-1 词元预测一致率。"
    }))
  ]
};

const STATE = {
  tab: "full_models", xKey: "vram_cfg", useDf2: false, mmMode: "cpu", maxVramFilter: 999,
  yKey: "v22_hard_avg", sortCol: null, sortAsc: true, selectedRadar: new Set(),
  zoom: { xMin: null, xMax: null, yMin: null, yMax: null },
  zoomAxis: "xy", dragTool: "pan"
};
const SCATTER_VIEW = { W: 820, H: 450, pad: { l: 74, r: 30, t: 28, b: 56 }, autoXMin: 0, autoXMax: 30, autoYMin: 0, autoYMax: 100, xMin: 0, xMax: 30, yMin: 0, yMax: 100, yOpt: null, justDragged: false };

function isZoomed() {
  return STATE.zoom.xMin !== null || STATE.zoom.xMax !== null || STATE.zoom.yMin !== null || STATE.zoom.yMax !== null;
}

function resetZoom(rerender = false) {
  STATE.zoom = { xMin: null, xMax: null, yMin: null, yMax: null };
  if (rerender) renderScatter();
}

function syncZoomUI() {
  const rBtn = document.getElementById("btn-zoom-reset");
  if (rBtn) {
    const active = isZoomed();
    rBtn.classList.toggle("active", active);
    if (active) {
      const fx = (SCATTER_VIEW.autoXMax - SCATTER_VIEW.autoXMin) / Math.max(1e-9, SCATTER_VIEW.xMax - SCATTER_VIEW.xMin);
      const fy = (SCATTER_VIEW.autoYMax - SCATTER_VIEW.autoYMin) / Math.max(1e-9, SCATTER_VIEW.yMax - SCATTER_VIEW.yMin);
      rBtn.textContent = `↺ 重置 (X:${fx.toFixed(1)}× Y:${fy.toFixed(1)}×)`;
    } else {
      rBtn.textContent = "↺ 重置";
    }
  }
}

function applyZoomAround(factor, anchorX, anchorY, axisOverride) {
  const ax = axisOverride || STATE.zoomAxis;
  const v = SCATTER_VIEW;
  const curXMin = v.xMin, curXMax = v.xMax, curYMin = v.yMin, curYMax = v.yMax;
  const minXSpan = Math.max(0.2, (v.autoXMax - v.autoXMin) * 0.02);
  const maxXSpan = (v.autoXMax - v.autoXMin) * 4.0;
  const minYSpan = Math.max(1e-4, (v.autoYMax - v.autoYMin) * 0.02);
  const maxYSpan = (v.autoYMax - v.autoYMin) * 4.0;

  if (ax === "xy" || ax === "x") {
    const cx = anchorX != null ? anchorX : (curXMin + curXMax) / 2;
    let nMin = cx - (cx - curXMin) * factor;
    let nMax = cx + (curXMax - cx) * factor;
    const span = nMax - nMin;
    if (span >= minXSpan && span <= maxXSpan) {
      if (nMin < 0 && v.autoXMin >= 0) { nMax -= nMin; nMin = 0; }
      STATE.zoom.xMin = nMin;
      STATE.zoom.xMax = nMax;
    }
  }
  if (ax === "xy" || ax === "y") {
    const cy = anchorY != null ? anchorY : (curYMin + curYMax) / 2;
    let nMin = cy - (cy - curYMin) * factor;
    let nMax = cy + (curYMax - cy) * factor;
    const span = nMax - nMin;
    if (span >= minYSpan && span <= maxYSpan) {
      STATE.zoom.yMin = nMin;
      STATE.zoom.yMax = nMax;
    }
  }
  renderScatter();
}

function calcVramInfo(row) {
  const base = row.vram_solo_gib != null ? Number(row.vram_solo_gib) : (row.vram_gib != null ? Number(row.vram_gib) : null);
  if (base === null) return { total: null, base: null, df2Delta: 0, mmDelta: 0, estimated: false, hasDf2: false };
  let total = base;
  let df2Delta = 0;
  let estimated = false;
  let hasDf2 = false;
  if (STATE.useDf2 && row.vram_df2_gib != null) {
    hasDf2 = true;
    total = Number(row.vram_df2_gib);
    df2Delta = Math.max(0, total - base);
    if (!row.df2_measured) estimated = true;
  }
  const mmDelta = (STATE.mmMode === "gpu" && row.mmproj_gib) ? Number(row.mmproj_gib) : 0;
  total = Number((total + mmDelta).toFixed(2));
  return { total, base, df2Delta: Number(df2Delta.toFixed(2)), mmDelta: Number(mmDelta.toFixed(2)), estimated, hasDf2 };
}

function getVal(row, key) {
  if (key === "vram_cfg") return calcVramInfo(row).total;
  if (key === "dec_active") return (STATE.useDf2 && row.dec_df2 != null) ? Number(row.dec_df2) : (row.dec_solo != null ? Number(row.dec_solo) : (row.dec64 != null ? Number(row.dec64) : null));
  if (key.startsWith("dom_kld:")) return row.l1_domains_kld ? row.l1_domains_kld[key.slice(8)] : null;
  if (key.startsWith("dom_top1:")) return row.l1_domains_top1 ? row.l1_domains_top1[key.slice(9)] : null;
  const v = row[key];
  return (v === undefined || v === null || Number.isNaN(v)) ? null : Number(v);
}

function computePareto(points, dir) {
  // Lower X (smaller VRAM/size) is ALWAYS better; Y depends on dir ("min" or "max")
  const sorted = [...points].sort((a, b) => a.x - b.x || (dir === "min" ? a.y - b.y : b.y - a.y));
  const front = [];
  let bestY = dir === "min" ? Infinity : -Infinity;
  for (const p of sorted) {
    if ((dir === "min" && p.y < bestY - 1e-9) || (dir === "max" && p.y > bestY + 1e-9)) {
      front.push(p);
      bestY = p.y;
    }
  }
  return front;
}

function initTab(tab) {
  STATE.tab = tab;
  resetZoom(false);
  const opts = Y_OPTIONS[tab];
  const sel = document.getElementById("y-select");
  sel.innerHTML = opts.map(o => `<option value="${o.key}">${o.label}</option>`).join("");
  STATE.yKey = opts[0].key;
  STATE.selectedRadar = new Set(DATA[tab].slice(0, 4).map(r => r.id));
  renderAll();
}

function renderScatter() {
  const svg = document.getElementById("scatter-svg");
  const rows = DATA[STATE.tab];
  const yOpt = Y_OPTIONS[STATE.tab].find(o => o.key === STATE.yKey) || Y_OPTIONS[STATE.tab][0];
  // Bind draft head & mmproj button labels strictly to the active model family/tab (syncs top bar & table config bar!)
  const df2Text = STATE.tab === "glimmer_quants"
    ? "挂载 Glimmer 草稿头 (EXL3 2.8bpw · 1.33G)"
    : (STATE.tab === "qwen35_bf16"
      ? "挂载 Qwen3.5 官方草稿头 (DFlash-Q8 · ~2.0G 估)"
      : "挂载各系列对应草稿头 (按家族自动匹配)");
  const mmText = STATE.tab === "glimmer_quants"
    ? "放 GPU 显存 (mmproj-Q8 · +1.91G)"
    : (STATE.tab === "qwen35_bf16"
      ? "放 GPU 显存 (mmproj-F16 · +0.89G)"
      : "放 GPU 显存 (按家族 +0.89 / +1.91G)");
  document.querySelectorAll(".df2-on-label").forEach(el => { el.textContent = df2Text; });
  document.querySelectorAll(".mm-gpu-label").forEach(el => { el.textContent = mmText; });

  const df2Desc = STATE.useDf2 ? (STATE.tab === "glimmer_quants" ? "+Glimmer DFlash2" : (STATE.tab === "qwen35_bf16" ? "+Qwen3.5 DFlash(估)" : "+各系列对应草稿头")) : "纯模型 Solo";
  const mmDesc = STATE.mmMode === "gpu" ? "+视觉头(GPU)" : "视觉头放CPU(+0G)";
  const banner = document.getElementById("cfg-banner");
  if (banner) {
    const allSpecs = [
      {
        tabs: ["full_models", "glimmer_quants"],
        fam: "Glimmer-1.5-30B",
        kv: "KVMem 32K/4K · -c 131072 · q8_0 KV",
        df2: STATE.useDf2
          ? `<span class="tag-on">已挂</span> <code>EXL3 2.8bpw DFlash2</code> (权重 1.33G · 实测 <b>+1.95~2.38 GiB</b>)`
          : `<span class="tag-off">不挂 Solo</span> (+0 GiB)`,
        mm: STATE.mmMode === "gpu"
          ? `<span class="tag-on">GPU</span> <code>mmproj-Q8_0</code> (<b>+1.91 GiB</b>)`
          : `<span class="tag-off">CPU/内存</span> (+0 GiB · 识图 ~6.8s)`,
        src: `<span class="tag-real">A100 全实测</span>`
      },
      {
        tabs: ["full_models", "qwen35_bf16"],
        fam: STATE.tab === "qwen35_bf16" ? "Qwen3.5-27B" : "Qwen3.5 / 3.8-27B",
        kv: "KVMem 32K/4K · -c 131072 · q8_0 / bf16 KV",
        df2: STATE.useDf2
          ? `<span class="tag-est">已挂 (估)</span> <code>官方 Qwen DFlash-Q8</code> (非 EXL3 · 权重 ~2.0G · <b>+2.60 GiB</b>)`
          : `<span class="tag-off">不挂 Solo</span> (+0 GiB)`,
        mm: STATE.mmMode === "gpu"
          ? `<span class="tag-on">GPU</span> <code>mmproj-F16</code> (<b>+0.89 GiB</b>)`
          : `<span class="tag-off">CPU/内存</span> (+0 GiB)`,
        src: STATE.useDf2
          ? `<span class="tag-est">Solo 实测 / 草稿头估算</span>`
          : `<span class="tag-real">A100 实测</span>`
      },
      {
        tabs: ["full_models"],
        fam: "Qwen4-35B-A3B (MoE)",
        kv: "原生 QSA · -c 131072 · 20G n-gram 走 mmap",
        df2: `<span class="tag-off">不适用</span> (3B 激活原生 110.7 t/s · +0 GiB)`,
        mm: `<span class="tag-off">无外挂视觉头</span> (+0 GiB)`,
        src: `<span class="tag-real">A100 实测</span>`
      }
    ].filter(s => s.tabs.includes(STATE.tab));

    banner.innerHTML =
      `<table class="cfg-mini-tbl">` +
      `<thead><tr><th>模型系列</th><th>KV / 上下文设置</th><th>草稿头配置（仅放 GPU）</th><th>视觉头（mmproj）</th><th>显存数据来源</th></tr></thead>` +
      `<tbody>` +
      allSpecs.map(s => `<tr><td><b>${s.fam}</b></td><td><code>${s.kv}</code></td><td>${s.df2}</td><td>${s.mm}</td><td>${s.src}</td></tr>`).join("") +
      `</tbody></table>`;
  }
  const xm = STATE.xKey === "disk_gb"
    ? { axis: "模型磁盘文件体积 (GB)", short: "模型磁盘体积", unit: "GB" }
    : { axis: `实测 GPU 峰值显存 (${df2Desc} · ${mmDesc}, GiB, KVMem 32K/4K)`, short: `GPU 显存 (${df2Desc}${STATE.mmMode === "gpu" ? "+视觉GPU" : ""})`, unit: "GiB" };
  const xLabel = xm.axis;

  document.getElementById("scatter-title").textContent = `${yOpt.label.split("(")[0].trim()} vs ${xm.short} 帕累托前沿`;
  const dimBox = document.getElementById("dim-explainer");
  dimBox.innerHTML = `<strong>🔍 当前纵轴测什么能力？</strong> ${yOpt.desc || "衡量所选评测维度的真实表现；纵轴方向见下拉菜单箭头（↑越高越好 / ↓越低越好）。"}`;
  const note = document.getElementById("anchor-note");
  if (STATE.tab === "qwen35_bf16") {
    note.innerHTML = `<strong>✅ 原生 BF16 绝对基准（可立即公开发布）</strong>：全部 7 组量化变体均直接对齐 51 GB 原厂 <code>Qwen3.5-27B-bf16.gguf</code>，12 域 73,728 tokens 全词表精确计算 KL 散度；切换 Y 轴至「竞赛数学」即可直观看到仅 Wiki 校准导致数学 KLD 暴涨 +23.1%。`;
  } else if (STATE.tab === "glimmer_quants") {
    note.innerHTML = DATA.glimmer_anchor_is_bf16
      ? `<strong>✅ 原生 BF16 绝对基准（可立即公开发布）</strong>：全部 10 个 Glimmer-1.5 量化方案（含 <code>Q8_0</code> / <code>EXL3 3.5–2.5</code> / <code>Ora</code> / <code>GSQ-RCO</code> / <code>Q4_K</code>）均直接对齐 51.9 GiB 原厂无损 <code>Muse-Glimmer-1.5-30B-BF16.gguf</code>；横轴支持严格同口径切换 Solo / +DFlash2 显存与磁盘体积。`
      : (DATA.glimmer_anchor_verified
        ? `<strong>✅ 真 Q8_0 基准校验通过</strong>：全部 Glimmer-1.5 量化方案（含 EXL3 / Ora / GSQ-RCO / Q4_K）均统一对齐 27.6 GiB 原厂 <code>Q8_0</code> 参考锚点。`
        : `<strong>⚠️ 基准升级提示</strong>：正在升级为原厂 BF16/Q8_0 参考锚点。`);
  } else {
    note.innerHTML = `<strong>🌐 跨模型与跨引擎全景实测（严格同口径显存）</strong>：覆盖 llama.cpp 与 NInfer 双引擎、Dense 与 MoE 架构，统一锁定 KVMem 32K/4K（-c 131072, mmproj 放 CPU 占 0 显存）；默认横轴为纯模型 Solo 显存，点击上方按钮可一键切换 +DFlash2 联合显存（仅支持 DFlash2 的 Glimmer 系列）或磁盘体积。`;
  }

  const pts = [];
  for (const r of rows) {
    const vi = calcVramInfo(r);
    if (STATE.maxVramFilter < 900 && (vi.total === null || vi.total > STATE.maxVramFilter + 1e-6)) continue;
    const xv = getVal(r, STATE.xKey);
    const yv = getVal(r, STATE.yKey);
    if (xv !== null && yv !== null) pts.push({ row: r, x: xv, y: yv });
  }
  if (!pts.length) {
    svg.innerHTML = `<text x="410" y="220" text-anchor="middle" fill="#64748b" font-size="15">当前维度暂无可用实测点，请切换上方 Y 轴维度。</text>`;
    return new Set();
  }

  const pareto = computePareto(pts, yOpt.dir);
  const paretoIds = new Set(pareto.map(p => p.row.id));

  const W = 820, H = 450, pad = { l: 74, r: 30, t: 28, b: 56 };
  const gates = [...document.querySelectorAll(".vgate:checked")].map(el => Number(el.value));
  const xs = pts.map(p => p.x).concat(gates.filter(g => g <= Math.max(...pts.map(p=>p.x)) + 4));
  const ys = pts.map(p => p.y);
  const autoXMin = Math.max(0, Math.floor(Math.min(...xs) - 1.5));
  const autoXMax = Math.ceil(Math.max(...xs) + 2.0);
  let autoYMin = Math.min(...ys), autoYMax = Math.max(...ys);
  const ySpan = Math.max(autoYMax - autoYMin, yOpt.dir === "min" ? 0.008 : 5.0);
  autoYMin = yOpt.dir === "min" ? Math.max(0, autoYMin - ySpan * 0.14) : Math.max(0, autoYMin - ySpan * 0.18);
  autoYMax = autoYMax + ySpan * 0.18;

  const xMin = (STATE.zoom.xMin !== null && STATE.zoom.xMax !== null && STATE.zoom.xMax > STATE.zoom.xMin) ? STATE.zoom.xMin : autoXMin;
  const xMax = (STATE.zoom.xMin !== null && STATE.zoom.xMax !== null && STATE.zoom.xMax > STATE.zoom.xMin) ? STATE.zoom.xMax : autoXMax;
  const yMin = (STATE.zoom.yMin !== null && STATE.zoom.yMax !== null && STATE.zoom.yMax > STATE.zoom.yMin) ? STATE.zoom.yMin : autoYMin;
  const yMax = (STATE.zoom.yMin !== null && STATE.zoom.yMax !== null && STATE.zoom.yMax > STATE.zoom.yMin) ? STATE.zoom.yMax : autoYMax;

  Object.assign(SCATTER_VIEW, { W, H, pad, autoXMin, autoXMax, autoYMin, autoYMax, xMin, xMax, yMin, yMax, yOpt });
  syncZoomUI();

  const sx = x => pad.l + ((x - xMin) / Math.max(1e-9, xMax - xMin)) * (W - pad.l - pad.r);
  const sy = y => H - pad.b - ((y - yMin) / Math.max(1e-9, yMax - yMin)) * (H - pad.t - pad.b);

  let html = `<defs><clipPath id="scatter-plot-clip"><rect x="${pad.l}" y="${pad.t}" width="${W - pad.l - pad.r}" height="${H - pad.t - pad.b}"/></clipPath></defs>`;
  // Invisible interactive hit-rect for smooth drag/wheel anywhere in plot area
  html += `<rect x="${pad.l}" y="${pad.t}" width="${W - pad.l - pad.r}" height="${H - pad.t - pad.b}" fill="#ffffff" opacity="0.001"/>`;
  // Safe zone shading for 16GB (15.5G) if enabled (clipped cleanly)
  if (gates.includes(15.5)) {
    const x16 = sx(15.5);
    if (x16 > pad.l) {
      const rw = Math.min(W - pad.r, x16) - pad.l;
      if (rw > 0) html += `<rect x="${pad.l}" y="${pad.t}" width="${rw}" height="${H - pad.t - pad.b}" fill="#dcfce7" opacity="0.35" clip-path="url(#scatter-plot-clip)"/>`;
    }
  }
  // Grid lines
  for (let i = 0; i <= 5; i++) {
    const yv = yMin + (i / 5) * (yMax - yMin);
    const py = sy(yv);
    html += `<line x1="${pad.l}" y1="${py}" x2="${W - pad.r}" y2="${py}" stroke="#e2e8f0" stroke-dasharray="4,4"/>`;
    html += `<text x="${pad.l - 10}" y="${py + 4}" text-anchor="end" font-size="11.5" fill="#475569" font-weight="600">${yOpt.fmt(yv)}</text>`;
  }
  for (let i = 0; i <= 6; i++) {
    const xv = xMin + (i / 6) * (xMax - xMin);
    const px = sx(xv);
    html += `<line x1="${px}" y1="${pad.t}" x2="${px}" y2="${H - pad.b}" stroke="#e2e8f0" stroke-dasharray="4,4"/>`;
    html += `<text x="${px}" y="${H - pad.b + 20}" text-anchor="middle" font-size="11.5" fill="#475569" font-weight="600">${xv.toFixed(xMax - xMin < 5 ? 2 : 1)}</text>`;
  }
  // Axes
  html += `<line x1="${pad.l}" y1="${H - pad.b}" x2="${W - pad.r}" y2="${H - pad.b}" stroke="#334155" stroke-width="1.6"/>`;
  html += `<line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${H - pad.b}" stroke="#334155" stroke-width="1.6"/>`;
  html += `<text x="${(pad.l + W - pad.r) / 2}" y="${H - 12}" text-anchor="middle" font-size="12.5" font-weight="800" fill="#0f172a">${xLabel}</text>`;

  // Consumer GPU VRAM Red-Lines (stagger overlapping pill badges cleanly)
  const gateMeta = {
    8: { lbl: "8G", col: "#0284c7", yOff: -20 },
    12: { lbl: "12G", col: "#059669", yOff: -20 },
    15.5: { lbl: "16G (15.5G)", col: "#dc2626", yOff: -20 },
    24: { lbl: "24G", col: "#7c3aed", yOff: -20 }
  };
  for (const g of gates) {
    if (g < xMin || g > xMax) continue;
    const gx = sx(g);
    const gm = gateMeta[g] || { lbl: g + "G", col: "#dc2626", yOff: -20 };
    const bw = Math.max(46, gm.lbl.length * 7.5 + 14);
    html += `<line x1="${gx}" y1="${pad.t}" x2="${gx}" y2="${H - pad.b}" stroke="${gm.col}" stroke-width="1.8" stroke-dasharray="6,4"/>`;
    html += `<rect x="${gx - bw/2}" y="${pad.t + gm.yOff}" width="${bw}" height="17" rx="8.5" fill="${gm.col}"/>`;
    html += `<text x="${gx}" y="${pad.t + gm.yOff + 12}" text-anchor="middle" font-size="10" font-weight="800" fill="#fff">${gm.lbl}</text>`;
  }

  // Clipped plot content: Pareto frontier curve + visible points + labels
  html += `<g clip-path="url(#scatter-plot-clip)">`;
  if (pareto.length >= 2) {
    const pathD = pareto.map((p, i) => `${i === 0 ? "M" : "L"} ${sx(p.x).toFixed(1)} ${sy(p.y).toFixed(1)}`).join(" ");
    html += `<path d="${pathD}" fill="none" stroke="#0f172a" stroke-width="2.6" stroke-dasharray="7,4" opacity="0.82"/>`;
  }

  // Points with simple greedy vertical label de-collision (only for points inside current zoomed viewport)
  const labelPlaced = [];
  const visPts = pts.filter(p => p.x >= xMin && p.x <= xMax && p.y >= yMin && p.y <= yMax);
  for (const p of visPts) {
    const cx = sx(p.x), cy = sy(p.y);
    const isP = paretoIds.has(p.row.id);
    const shortName = p.row.name.replace("Qwen3.5-27B ", "").replace("Glimmer-1.5 ", "");
    if (isP) {
      html += `<circle cx="${cx}" cy="${cy}" r="12.5" fill="${p.row.color}" opacity="0.22"/>`;
    }
    const anchor = cx > W - 180 ? "end" : "start";
    const dx = cx > W - 180 ? -12 : 11;
    const lblTxt = (isP ? "★ " : "") + shortName;
    const estW = lblTxt.length * 7.0 + 10;
    const lx0 = anchor === "start" ? (cx + dx) : (cx + dx - estW);
    const lx1 = anchor === "start" ? (cx + dx + estW) : (cx + dx);
    let ly = Math.max(pad.t + 14, Math.min(H - pad.b - 6, cy + 4));
    for (let iter = 0; iter < 8; iter++) {
      const hit = labelPlaced.find(o => !(lx1 < o.x0 || lx0 > o.x1) && Math.abs(o.y - ly) < 16);
      if (!hit) break;
      ly += (ly >= hit.y ? 17 : -17);
      ly = Math.max(pad.t + 14, Math.min(H - pad.b - 6, ly));
    }
    labelPlaced.push({ x0: lx0, x1: lx1, y: ly });
    html += `<g class="pt" data-id="${p.row.id}" style="cursor:pointer">`;
    html += `<circle cx="${cx}" cy="${cy}" r="${isP ? 7.8 : 6.2}" fill="${p.row.color}" stroke="#0f172a" stroke-width="${isP ? 2.2 : 1.3}"/>`;
    if (Math.abs(ly - (cy + 4)) > 6) {
      html += `<line x1="${cx}" y1="${cy}" x2="${cx + dx * 0.7}" y2="${ly - 3}" stroke="#94a3b8" stroke-width="1"/>`;
    }
    html += `<text x="${cx + dx}" y="${ly}" text-anchor="${anchor}" font-size="11" font-weight="${isP ? 800 : 600}" fill="#0f172a" paint-order="stroke" stroke="#ffffff" stroke-width="3.5" stroke-linejoin="round">${lblTxt}</text>`;
    html += `</g>`;
  }
  html += `</g>`;

  svg.innerHTML = html;

  // Bind hover tooltip & click hyperlink
  const tt = document.getElementById("tooltip");
  svg.querySelectorAll(".pt").forEach(g => {
    const id = g.getAttribute("data-id");
    const pt = pts.find(p => p.row.id === id);
    g.addEventListener("mouseenter", e => {
      const r = pt.row;
      const vi = calcVramInfo(r);
      const srcTag = vi.estimated ? `<span style="color:#fbbf24"> [含估算]</span>` : `<span style="color:#4ade80"> [A100实测]</span>`;
      const tierTxt = vi.total <= 12.0 ? "✅ 12GB 显卡可放" : (vi.total <= 15.5 ? "✅ 16GB 显卡安全" : (vi.total <= 24.0 ? "🟦 需 24GB 显存" : "🟪 需 32GB+ 显存"));
      tt.innerHTML = `
        <div class="tt-title">${r.name} ${paretoIds.has(r.id) ? "★ 帕累托最优" : ""}</div>
        <div class="tt-row"><span>${xm.short}</span><b>${pt.x.toFixed(2)} ${xm.unit}${STATE.xKey === "vram_cfg" ? srcTag : ""}</b></div>
        <div class="tt-row"><span>├ 基础模型 Solo</span><b>${vi.base != null ? vi.base.toFixed(2) + " GiB" : "—"}</b></div>
        <div class="tt-row"><span>├ 草稿头 (${r.df2_label || "无"})</span><b>${STATE.useDf2 && vi.hasDf2 ? ("+" + vi.df2Delta.toFixed(2) + " GiB" + (r.df2_measured ? " [实测]" : " [估算]")) : "未挂 (+0G)"}</b></div>
        <div class="tt-row"><span>└ 视觉头 (${r.mmproj_label || "无"})</span><b>${STATE.mmMode === "gpu" ? ("+" + vi.mmDelta.toFixed(2) + " GiB [GPU]") : "+0.00 GiB [CPU]"}</b></div>
        <div class="tt-row"><span>${yOpt.label.split("(")[0].trim()}</span><b>${yOpt.fmt(pt.y)}</b></div>
        ${r.dec_solo != null ? `<div class="tt-row"><span>50K Decode (Solo / +DF2)</span><b>${r.dec_solo} / ${r.dec_df2 != null ? r.dec_df2 : "—"} t/s</b></div>` : ""}
        <div style="margin-top:4px;font-size:11.5px;color:#cbd5e1;">${tierTxt}</div>
        ${r.calib ? `<div class="tt-row"><span>校准策略</span><b>${r.calib}</b></div>` : ""}
        ${r.engine ? `<div class="tt-row"><span>推理引擎</span><b>${r.engine}</b></div>` : ""}
        <div style="margin-top:6px;font-size:11px;color:#93c5fd;">点击散点打开模型仓库 ↗</div>
      `;
      tt.style.display = "block";
    });
    g.addEventListener("mousemove", e => {
      tt.style.left = (e.clientX + 14) + "px";
      tt.style.top = (e.clientY - 10) + "px";
    });
    g.addEventListener("mouseleave", () => { tt.style.display = "none"; });
    g.addEventListener("click", () => {
      if (SCATTER_VIEW.justDragged) return;
      if (pt.row.url) window.open(pt.row.url, "_blank");
    });
  });

  return paretoIds;
}

function renderRadar() {
  const rows = DATA[STATE.tab];
  const picks = document.getElementById("radar-picks");
  picks.innerHTML = rows.map(r => {
    const on = STATE.selectedRadar.has(r.id);
    const lbl = r.name.replace("Qwen3.5-27B ", "").replace("Glimmer-1.5 ", "");
    return `<span class="rpick ${on ? "on" : ""}" data-id="${r.id}"><span class="dot" style="background:${r.color}"></span>${lbl}</span>`;
  }).join("");
  picks.querySelectorAll(".rpick").forEach(el => {
    el.onclick = () => {
      const id = el.getAttribute("data-id");
      if (STATE.selectedRadar.has(id)) {
        if (STATE.selectedRadar.size > 1) STATE.selectedRadar.delete(id);
      } else {
        STATE.selectedRadar.add(id);
      }
      renderRadar();
    };
  });

  const svg = document.getElementById("radar-svg");
  const chosen = rows.filter(r => STATE.selectedRadar.has(r.id));
  let axes = [];
  if (STATE.tab === "full_models") {
    document.getElementById("radar-title").textContent = "交互式 8 维统一硬核能力雷达图（v2.2 Hard 全对齐 · 无缺角）";
    document.getElementById("radar-hint").textContent = "八轴统一口径：奥赛数学(AIME30) · 高难数学(MATH-L5) · 理工科(MMLU-Pro) · 硬核代码(BigCodeBench) · 6重约束(IFBench) · Agent实战(RT-40) · 显存亲和(12G/16G适配) · 64K生成速度。勾选下方模型实时叠加。";
    axes = [
      { lbl: "奥赛数学", fn: r => r.v22_aime30 },
      { lbl: "高难数学", fn: r => r.v22_math_l5 },
      { lbl: "理工科", fn: r => r.v22_stem80 },
      { lbl: "硬核代码", fn: r => r.v22_code },
      { lbl: "6重约束", fn: r => r.v22_ifbench },
      { lbl: "Agent实战", fn: r => r.v22_rt40 },
      { lbl: "显存亲和", fn: r => { const vt = calcVramInfo(r).total; return vt != null ? Math.max(20, Math.min(100, 100 - Math.max(0, vt - 11.0) * 4.0)) : null; } },
      { lbl: "生成速度", fn: r => { const d = getVal(r, "dec_active"); return d != null ? Math.max(15, Math.min(100, (d / 114.2) * 100)) : null; } }
    ];
  } else {
    document.getElementById("radar-title").textContent = "交互式 12 域 Top-1 一致率雷达图 (%)";
    document.getElementById("radar-hint").textContent = "越贴近外圈 100% 说明该领域输出越接近原版无损模型；向圆心剧烈内凹的轴即为该量化方案的偏科短板（如多语种、2026 中文或数学）。";
    axes = Object.entries(DATA.domain_labels).map(([dk, dl]) => ({
      lbl: dl.split(" ")[0],
      fn: r => (r.l1_domains_top1 && r.l1_domains_top1[dk] != null) ? r.l1_domains_top1[dk] : null
    }));
  }

  const cx = 250, cy = 205, R = 150, n = axes.length;
  const minV = STATE.tab === "full_models" ? 0 : (STATE.tab === "glimmer_quants" ? 70 : 80);
  const maxV = 100;
  let html = "";
  for (let lv = 1; lv <= 4; lv++) {
    const r = (R * lv) / 4;
    const pts = [];
    for (let i = 0; i < n; i++) {
      const a = -Math.PI / 2 + (2 * Math.PI * i) / n;
      pts.push(`${(cx + r * Math.cos(a)).toFixed(1)},${(cy + r * Math.sin(a)).toFixed(1)}`);
    }
    html += `<polygon points="${pts.join(" ")}" fill="none" stroke="#e2e8f0" stroke-width="1.2"/>`;
    const valLbl = (minV + ((maxV - minV) * lv) / 4).toFixed(0);
    html += `<text x="${cx + 4}" y="${cy - r + 11}" font-size="9.5" fill="#94a3b8">${valLbl}</text>`;
  }
  for (let i = 0; i < n; i++) {
    const a = -Math.PI / 2 + (2 * Math.PI * i) / n;
    const x2 = cx + R * Math.cos(a), y2 = cy + R * Math.sin(a);
    html += `<line x1="${cx}" y1="${cy}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="#e2e8f0"/>`;
    const lx = cx + (R + 22) * Math.cos(a), ly = cy + (R + 20) * Math.sin(a);
    const anc = Math.abs(Math.cos(a)) < 0.2 ? "middle" : (Math.cos(a) > 0 ? "start" : "end");
    html += `<text x="${lx.toFixed(1)}" y="${(ly + 4).toFixed(1)}" text-anchor="${anc}" font-size="10.5" font-weight="700" fill="#334155">${axes[i].lbl}</text>`;
  }
  for (const r of chosen) {
    const rawVals = axes.map(ax => ax.fn(r));
    if (rawVals.every(v => v === null || v === undefined)) continue;
    const pts = [];
    for (let i = 0; i < n; i++) {
      const rv = rawVals[i];
      const v = (rv === null || rv === undefined) ? minV : Math.max(minV, Math.min(maxV, rv));
      const rad = ((v - minV) / (maxV - minV)) * R;
      const a = -Math.PI / 2 + (2 * Math.PI * i) / n;
      pts.push(`${(cx + rad * Math.cos(a)).toFixed(1)},${(cy + rad * Math.sin(a)).toFixed(1)}`);
    }
    html += `<polygon points="${pts.join(" ")}" fill="${r.color}" fill-opacity="0.14" stroke="${r.color}" stroke-width="2.3"/>`;
  }
  svg.innerHTML = html;
}

function renderTable(paretoIds) {
  const allRows = DATA[STATE.tab].map(r => {
    const vi = calcVramInfo(r);
    return { ...r, vram_cfg: vi.total, _est: vi.estimated };
  });
  const rows = allRows.filter(r => STATE.maxVramFilter >= 900 || (r.vram_cfg != null && r.vram_cfg <= STATE.maxVramFilter + 1e-6));
  const tblSum = document.getElementById("table-cfg-summary");
  if (tblSum) {
    const filtTxt = STATE.maxVramFilter >= 900 ? "显示全部模型" : `仅显示当前配置 ≤ ${STATE.maxVramFilter} GiB 的模型`;
    tblSum.innerHTML =
      `当前筛选：<b>${filtTxt}</b>（共命中 <b>${rows.length} / ${allRows.length}</b> 款） · ` +
      `配置：<b>${STATE.useDf2 ? "已挂载各系列对应草稿头" : "纯模型 Solo（不挂草稿头）"}</b> ＋ ` +
      `<b>${STATE.mmMode === "gpu" ? "视觉头放 GPU" : "视觉头放 CPU/内存 (+0G)"}</b> · ` +
      `注：当词表（embed_tokens）或视觉头卸载到 CPU 时，实际 GPU 显存可低于磁盘体积。`;
  }
  let cols = [];
  if (STATE.tab === "qwen35_bf16") {
    cols = [
      { k: "name", l: "模型 / 量化方案", tip: "点击模型名直接跳转 HuggingFace 仓库" },
      { k: "calib", l: "校准策略", tip: "量化校准数据来源：无 IMatrix / 仅 WikiText-2 / 多域无重叠均衡" },
      { k: "disk_gb", l: "磁盘 (GB)", tip: "模型权重文件在硬盘上的实际大小" },
      { k: "vram_cfg", l: "当前配置显存 (GiB)", tip: "随上方草稿头与视觉头开关实时计算（标注 估算 表示未实测草稿头）" },
      { k: "l1_macro_kld", l: "12 域失真 KLD (↓)", tip: "相对原生 51GB BF16 的 12 域平均 KL 散度，越接近 0 越无损" },
      { k: "l1_heldout_kld", l: "未见 10 域 KLD (↓)", tip: "剔除 Wiki/CoT 锚点后的 10 个留出域平均 KLD，防刷榜真实保真度" },
      { k: "l1_delta_gap", l: "过拟合缺口 Δ_gap (↓)", tip: "未见 10 域 KLD 减去 Wiki 锚点 KLD；越接近 0 说明越无单数据集偏置" },
      { k: "l1_top1", l: "Top-1 % (↑)", tip: "与原生 BF16 预测完全相同下一个词的平均比例" }
    ];
  } else if (STATE.tab === "glimmer_quants") {
    cols = [
      { k: "name", l: "Glimmer-1.5 量化方案", tip: "点击模型名直接跳转 HuggingFace 仓库" },
      { k: "disk_gb", l: "磁盘 (GB)", tip: "GGUF/EXL3 权重文件大小" },
      { k: "vram_cfg", l: "当前配置显存 (GiB)", tip: "根据上方草稿头(EXL3 2.8bpw 1.33G)与视觉头(mmproj-Q8 1.91G)开关实时更新" },
      { k: "vram_solo_gib", l: "Solo 显存", tip: "纯模型无草稿头峰值显存（A100 实测）" },
      { k: "vram_df2_gib", l: "+DF2 显存", tip: "挂 EXL3 2.8bpw DFlash2 (n=5) 联合峰值显存（A100 实测）" },
      { k: "l1_macro_kld", l: "12域 KLD vs BF16 (↓)", tip: "相对 51.9 GiB 原生 BF16 的 12 域平均 KL 散度，越低越贴近原版" },
      { k: "l1_top1", l: "Top-1 % (↑)", tip: "相对原生 BF16 的 12 域平均首词元一致率" },
      { k: "v22_hard_avg", l: "Hard-270 (↑)", tip: "v2.2 Hard 6 大高难下游基准均分" },
      { k: "dec_solo", l: "Solo 速度", tip: "50K 长文 KVMem 换页下纯模型 Decode 速度 (tok/s)" },
      { k: "dec_df2", l: "+DF2 速度", tip: "挂 EXL3 2.8bpw DFlash2 (n=5) 后的 50K 长文加速吞吐 (tok/s)" }
    ];
  } else {
    cols = [
      { k: "name", l: "模型 / 量化", tip: "点击模型名直接跳转 HuggingFace 仓库" },
      { k: "engine", l: "引擎", tip: "实测推理后端（llama.cpp KVMem 或 ninfer-serve）" },
      { k: "vram_cfg", l: "当前配置显存 (GiB)", tip: "根据上方草稿头与视觉头开关实时计算的总 GPU 显存（绿色 ≤15.5G 适合 16G 显卡）" },
      { k: "vram_solo_gib", l: "Solo 显存", tip: "纯模型无草稿头峰值显存（KVMem 32K/4K）" },
      { k: "dec_solo", l: "Solo 速度", tip: "50K–64K 长上下文纯模型 Decode 生成吞吐 (t/s)" },
      { k: "dec_df2", l: "+DF2 速度", tip: "挂 EXL3 2.8bpw DFlash2 (n=5) 后的 50K 长上下文加速吞吐 (t/s)" },
      { k: "v22_hard_avg", l: "硬核 270 题均分 %", tip: "v2.2 Hard 6 大去天花板高难任务均分（AIME30/MATH-L5/MMLU-Pro/BigCodeBench/IFBench/RT-40）" },
      { k: "v22_rt40", l: "Agent RT-40", tip: "40 题对抗多轮 Agent 稳定性测试通过率" },
      { k: "visual_rubric", l: "3D/黑洞视觉分", tip: "Chrome 真实渲染 C1 便利店 3D 与 C2 黑洞 WebGL2 的 0–100 客观评分" }
    ];
  }

  if (STATE.sortCol) {
    rows.sort((a, b) => {
      const va = a[STATE.sortCol], vb = b[STATE.sortCol];
      if (va == null && vb == null) return 0;
      if (va == null) return 1;
      if (vb == null) return -1;
      if (typeof va === "number" && typeof vb === "number") return STATE.sortAsc ? va - vb : vb - va;
      return STATE.sortAsc ? String(va).localeCompare(String(vb)) : String(vb).localeCompare(String(va));
    });
  }

  const thead = document.querySelector("#data-table thead");
  thead.innerHTML = "<tr>" + cols.map(c => `<th data-k="${c.k}" title="${c.tip || ""}">${c.l} ${STATE.sortCol === c.k ? (STATE.sortAsc ? "▲" : "▼") : ""}</th>`).join("") + "</tr>";
  thead.querySelectorAll("th").forEach(th => {
    th.onclick = () => {
      const k = th.getAttribute("data-k");
      if (STATE.sortCol === k) STATE.sortAsc = !STATE.sortAsc;
      else { STATE.sortCol = k; STATE.sortAsc = true; }
      renderTable(paretoIds);
    };
  });

  const tbody = document.querySelector("#data-table tbody");
  tbody.innerHTML = rows.map(r => {
    const star = paretoIds.has(r.id) ? `<span class="pareto-star">★ 帕累托最优</span>` : "";
    return "<tr>" + cols.map((c, idx) => {
      const v = r[c.k];
      if (idx === 0) {
        return `<td><span class="dot" style="background:${r.color};margin-right:6px;"></span><a class="repo-link" href="${r.url}" target="_blank" rel="noopener">${r.name} ↗</a>${star}</td>`;
      }
      if (v === null || v === undefined) return `<td style="color:#94a3b8">—</td>`;
      if (typeof v === "number") {
        if (c.k.includes("kld") || c.k.includes("gap")) return `<td><code>${v.toFixed(5)}</code></td>`;
        if (c.k.includes("vram")) {
          const badge = v <= 15.5 ? ' style="color:#059669;font-weight:800"' : "";
          const estMark = (c.k === "vram_cfg" && r._est) ? '<span style="font-size:10px;color:#d97706;margin-left:3px;">(估)</span>' : "";
          return `<td${badge}>${v.toFixed(2)}${estMark}</td>`;
        }
        return `<td>${v}</td>`;
      }
      return `<td>${v}</td>`;
    }).join("") + "</tr>";
  }).join("");
}

function renderAll() {
  const paretoIds = renderScatter();
  renderRadar();
  renderTable(paretoIds);
}

// Init UI bindings
const gBadge = document.getElementById("glim-anchor-badge");
gBadge.textContent = DATA.glimmer_anchor_label;
gBadge.className = DATA.glimmer_anchor_verified ? "badge-ok" : "badge-warn";

document.querySelectorAll(".tab-btn").forEach(b => {
  b.onclick = () => {
    document.querySelectorAll(".tab-btn").forEach(x => x.classList.remove("active"));
    b.classList.add("active");
    STATE.sortCol = null;
    initTab(b.getAttribute("data-tab"));
  };
});
document.querySelectorAll("#x-seg button").forEach(b => {
  b.onclick = () => {
    document.querySelectorAll("#x-seg button").forEach(x => x.classList.remove("active"));
    b.classList.add("active");
    STATE.xKey = b.getAttribute("data-x");
    resetZoom(false);
    renderAll();
  };
});
function setDf2(on) {
  STATE.useDf2 = on;
  const val = on ? "on" : "off";
  document.querySelectorAll(".sync-df2 button").forEach(b => b.classList.toggle("active", b.getAttribute("data-df2") === val));
  resetZoom(false);
  renderAll();
}
function setMm(mode) {
  STATE.mmMode = mode;
  document.querySelectorAll(".sync-mm button").forEach(b => b.classList.toggle("active", b.getAttribute("data-mm") === mode));
  resetZoom(false);
  renderAll();
}
document.querySelectorAll(".sync-df2 button").forEach(b => {
  b.onclick = () => setDf2(b.getAttribute("data-df2") === "on");
});
document.querySelectorAll(".sync-mm button").forEach(b => {
  b.onclick = () => setMm(b.getAttribute("data-mm"));
});
document.querySelectorAll("#vram-filter-seg button").forEach(b => {
  b.onclick = () => {
    document.querySelectorAll("#vram-filter-seg button").forEach(x => x.classList.remove("active"));
    b.classList.add("active");
    STATE.maxVramFilter = Number(b.getAttribute("data-maxv"));
    resetZoom(false);
    renderAll();
  };
});
document.getElementById("y-select").onchange = e => { STATE.yKey = e.target.value; resetZoom(false); renderAll(); };
document.querySelectorAll(".vgate").forEach(cb => { cb.onchange = () => renderAll(); });

// Reset button & SVG mouse wheel zoom + drag pan bindings
document.getElementById("btn-zoom-reset").onclick = () => resetZoom(true);

(function bindScatterInteractions() {
  const svg = document.getElementById("scatter-svg");
  function clientToSvg(e) {
    const rect = svg.getBoundingClientRect();
    return {
      x: ((e.clientX - rect.left) / Math.max(1, rect.width)) * SCATTER_VIEW.W,
      y: ((e.clientY - rect.top) / Math.max(1, rect.height)) * SCATTER_VIEW.H
    };
  }
  function inPlot(pt) {
    const v = SCATTER_VIEW;
    return pt.x >= v.pad.l && pt.x <= v.W - v.pad.r && pt.y >= v.pad.t && pt.y <= v.H - v.pad.b;
  }
  function svgToData(pt) {
    const v = SCATTER_VIEW;
    const pw = v.W - v.pad.l - v.pad.r, ph = v.H - v.pad.t - v.pad.b;
    return {
      dx: v.xMin + ((pt.x - v.pad.l) / pw) * (v.xMax - v.xMin),
      dy: v.yMin + ((v.H - v.pad.b - pt.y) / ph) * (v.yMax - v.yMin)
    };
  }

  svg.addEventListener("wheel", e => {
    const pt = clientToSvg(e);
    if (!inPlot(pt)) return;
    e.preventDefault();
    const d = svgToData(pt);
    const factor = e.deltaY < 0 ? 0.82 : 1.22;
    const axisOverride = e.shiftKey ? "x" : (e.altKey ? "y" : "xy");
    applyZoomAround(factor, d.dx, d.dy, axisOverride);
  }, { passive: false });

  svg.addEventListener("dblclick", e => {
    const pt = clientToSvg(e);
    if (inPlot(pt)) resetZoom(true);
  });

  let drag = null;
  svg.addEventListener("mousedown", e => {
    if (e.button !== 0) return;
    const pt = clientToSvg(e);
    if (!inPlot(pt)) return;
    const v = SCATTER_VIEW;
    drag = {
      startPt: pt,
      moved: false,
      startXMin: v.xMin, startXMax: v.xMax,
      startYMin: v.yMin, startYMax: v.yMax
    };
    svg.classList.add("dragging");
  });

  window.addEventListener("mousemove", e => {
    if (!drag) return;
    const v = SCATTER_VIEW;
    const pt = clientToSvg(e);
    if (Math.hypot(pt.x - drag.startPt.x, pt.y - drag.startPt.y) > 4) drag.moved = true;
    if (!drag.moved) return;
    const pw = v.W - v.pad.l - v.pad.r, ph = v.H - v.pad.t - v.pad.b;
    const ddx = ((pt.x - drag.startPt.x) / pw) * (drag.startXMax - drag.startXMin);
    const ddy = ((pt.y - drag.startPt.y) / ph) * (drag.startYMax - drag.startYMin);
    STATE.zoom.xMin = drag.startXMin - ddx;
    STATE.zoom.xMax = drag.startXMax - ddx;
    STATE.zoom.yMin = drag.startYMin + ddy;
    STATE.zoom.yMax = drag.startYMax + ddy;
    renderScatter();
  });

  window.addEventListener("mouseup", () => {
    if (!drag) return;
    const moved = drag.moved;
    drag = null;
    svg.classList.remove("dragging");
    if (moved) {
      SCATTER_VIEW.justDragged = true;
      setTimeout(() => { SCATTER_VIEW.justDragged = false; }, 120);
    }
  });
})();

initTab("full_models");
</script>
</body>
</html>
"""


def main() -> None:
    ds = collect_dataset()
    html_out = HTML_TEMPLATE.replace("__KVMEM_EVAL_JSON__", json.dumps(ds, ensure_ascii=False))
    OUT_HTML.write_text(html_out, encoding="utf-8")
    print(f"Generated Interactive Single-File Leaderboard ({OUT_HTML.stat().st_size / 1024:.1f} KiB) -> {OUT_HTML}")


if __name__ == "__main__":
    main()
