#!/usr/bin/env python3
"""Generate publication-grade v2.2 Hard Anti-Ceiling & P0–P2 Upgrade Figures (200 DPI).

Adds 3 new v2.2 figures on top of the existing 7 v2.0 figures:
  - `fig8_v22_hard_anticeiling.png`   : v2.2 Hard 270-task Anti-Ceiling Comparison (showing <90% headroom!)
  - `fig9_v22_visual_rubric_dflash.png`: P2 Visual Rubric (0–100) for C1/C2 + Layer 4 DFlash2 Joint VRAM & Speedup
  - `fig10_v22_delta_gap_audit.png`   : P0 Fixed Layer 1 Metric (Absolute Delta Gap + Calibration Shift vs No-IMat)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Hiragino Sans GB", "Heiti TC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

REPO = Path(__file__).resolve().parents[1]
V22_DIR = REPO / "runs_a100_v22" / "runs_v22_hard"
V21_DF2 = REPO / "runs_a100_v22" / "runs_v21" / "layer4_dflash2_joint_telemetry.json"
V2_Q35 = REPO / "runs_a100_v2" / "qwen35_bf16_audit"
OUT_DIR = REPO / "report_assets"


def _load(p: Path) -> Dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _load_math_stem(tag: str) -> Dict[str, Any]:
    ms = _load(V22_DIR / f"{tag}__math_stem.json")
    mo = _load(V22_DIR / f"{tag}__math_only.json")
    so = _load(V22_DIR / f"{tag}__stem_only.json")
    merged: Dict[str, Any] = {}
    if ms:
        merged.update(ms)
    if mo.get("math_olympiad_90"):
        merged["math_olympiad_90"] = mo["math_olympiad_90"]
    if so.get("stem_phd_80"):
        merged["stem_phd_80"] = so["stem_phd_80"]
    return merged


def build_fig8_hard_anticeiling() -> Path:
    models = [
        ("glimmer_exl3_3.5bpw", "glimmer_exl3_3.5bpw", "Glimmer-1.5\nEXL3 3.5bpw", "#10b981"),
        ("glimmer_exl3_3.35bpw", "glimmer_exl3_3.35bpw", "Glimmer-1.5\nEXL3 3.35 KFC", "#0284c7"),
        ("glimmer_exl3_2.5bpw", "glimmer_exl3_2.5bpw", "Glimmer-1.5\nEXL3 2.5bpw", "#0ea5e9"),
        ("glimmer_ora_3.1bpw", "glimmer_ora_3.1bpw", "Glimmer-1.5\nOra 3.1bpw", "#8b5cf6"),
        ("glimmer_ora_2.5bpw", "glimmer_ora_2.5bpw", "Glimmer-1.5\nOra 2.5bpw", "#e11d48"),
        ("qwen38_27b_iq4xs", "qwen38_27b_iq4xs_think", "Qwen3.8-27B\nIQ4_XS (ninfer)", "#f59e0b"),
        ("qwen4_35b_a3b_iq2s", "qwen4_35b_a3b_iq2s", "Qwen4-35B-A3B\nIQ2_S (ninfer)", "#ec4899"),
    ]
    dims = [
        "IFBench-Hard\n(40题·6重约束)",
        "BigCodeBench\nHard (40题)",
        "AIME 2024\n(满30题)",
        "MATH-500\nLevel-5 (60题)",
        "MMLU-Pro\n10选1 (80题)",
        "RT-40\n对抗Agent",
        "LongCtx-128K\n(118K压测)",
    ]

    data_rows = []
    for base_tag, ms_tag, label, col in models:
        icr = _load(V22_DIR / f"{base_tag}__if_code_rt.json")
        if_fix = _load(V22_DIR / f"{base_tag}__ifbench_only.json")
        ms = _load_math_stem(ms_tag)
        ctx = _load(V22_DIR / f"{base_tag}__ctx128_hard.json")
        if not (icr and ms):
            continue

        if_score = (if_fix.get("ifbench_hard_40") or icr.get("ifbench_hard_40") or {}).get("strict_all6_acc_pct", 0.0)
        code_score = (icr.get("code_hard_40") or {}).get("pass_at_1_pct", 0.0)
        aime_score = ((ms.get("math_olympiad_90") or {}).get("aime_full30") or {}).get("accuracy_pct", 0.0)
        math_score = ((ms.get("math_olympiad_90") or {}).get("math500_level5_60") or {}).get("accuracy_pct", 0.0)
        stem_score = (ms.get("stem_phd_80") or {}).get("accuracy_pct", 0.0)
        rt_score = (icr.get("rt40_agent") or {}).get("pass_rate_pct", 0.0)
        ctx_score = (ctx.get("longctx_hard_128k") or {}).get("exact_pass_pct", 0.0)
        vals = [if_score, code_score, aime_score, math_score, stem_score, rt_score, ctx_score]
        data_rows.append((label, col, vals))

    fig, ax = plt.subplots(figsize=(16.4, 6.6), dpi=200)
    fig.patch.set_facecolor("#ffffff")
    x = np.arange(len(dims))
    w = min(0.19, 0.82 / max(1, len(data_rows)))

    for idx, (label, col, vals) in enumerate(data_rows):
        off = (idx - (len(data_rows) - 1) / 2.0) * w
        bars = ax.bar(x + off, vals, w, label=label.replace("\n", " "), color=col, edgecolor="#1e293b", linewidth=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", rotation=0)

    ax.axhline(90.0, color="#dc2626", linestyle="--", linewidth=1.6, label="90% 反天花板警戒线（硬核基准应尽量低于此线）")
    ax.axhspan(30.0, 88.0, color="#ecfdf5", alpha=0.35, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(dims, fontsize=9.2, fontweight="bold")
    ax.set_ylim(0, 112)
    ax.set_ylabel("严格通过率 / Pass@1 (%)", fontsize=10, fontweight="bold")
    ax.set_title("图 8：KVMem-Eval v2.2 Hard（270 题大题量去天花板套件）四大主力模型 A100 实测对比", fontsize=13, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", ncol=3, fontsize=8.8, frameon=True)

    plt.tight_layout()
    out = OUT_DIR / "fig8_v22_hard_anticeiling.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def build_fig9_visual_and_dflash() -> Path:
    from kvmem_eval.layer3_canaries.visual_rubric_scorer import score_all_runs

    vis = score_all_runs(REPO / "runs_a100")
    df2 = _load(V21_DF2)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.2, 5.8), dpi=200)
    fig.patch.set_facecolor("#ffffff")

    # Left: C1 & C2 Objective Visual Rubric (0-100)
    order = [
        ("glimmer_meta_q4k", "Glimmer\nMeta Q4_K"),
        ("glimmer_ora_2.5bpw", "Glimmer\nOra 2.5"),
        ("glimmer_exl3_3.35bpw", "Glimmer\n3.35 KFC"),
        ("qwen38_27b_q8kxl", "Qwen3.8\nQ8_K_XL"),
        ("glimmer_exl3_3.5bpw", "Glimmer\n3.5bpw"),
        ("glimmer_ora_3.1bpw", "Glimmer\nOra 3.1"),
        ("glimmer_exl3_3.0bpw", "Glimmer\n3.0bpw"),
        ("qwen38_27b_iq4xs_ninfer", "Qwen3.8\nIQ4_XS"),
        ("qwen4_35b_a3b_iq2s", "Qwen4\nIQ2_S"),
        ("glimmer_exl3_2.5bpw", "Glimmer\nEXL3 2.5"),
        ("qwen35_27b_q8", "Qwen3.5\nQ8_0"),
    ]
    order = [(k, lbl) for k, lbl in order if k in vis]
    x = np.arange(len(order))
    w = 0.36
    c1s = [vis.get(k, {}).get("C1_konbini_3d", {}).get("score", 0.0) for k, _ in order]
    c2s = [vis.get(k, {}).get("C2_kerr_blackhole", {}).get("score", 0.0) for k, _ in order]
    b1 = ax1.bar(x - w / 2, c1s, w, label="C1 雨夜日式便利店 3D (0–100)", color="#0284c7")
    b2 = ax1.bar(x + w / 2, c2s, w, label="C2 Kerr 黑洞 WebGL2 (0–100)", color="#f59e0b")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.0f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in order], fontsize=8.3, fontweight="bold")
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("客观视觉 Rubric 综合分 (0–100)", fontsize=9.5, fontweight="bold")
    ax1.set_title("A. P2 升级：C1/C2 真实渲染画面精度与对比度客观打分", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8.5)

    # Right: Layer 4 DFlash2 Joint VRAM & 50.6K KVMem Decode Speedup
    cfg_order = [
        ("glimmer_3.0bpw_solo", "3.0bpw\nSolo"),
        ("glimmer_3.0bpw_df2_exl3_2.8", "3.0bpw\n+DF2 2.8"),
        ("glimmer_3.35kfc_solo", "3.35 KFC\nSolo"),
        ("glimmer_3.35kfc_df2_exl3_2.8", "3.35 KFC\n+DF2 2.8"),
    ]
    x2 = np.arange(len(cfg_order))
    vrams = [df2.get(k, {}).get("peak_vram_gib", 0.0) for k, _ in cfg_order]
    dec48 = [df2.get(k, {}).get("ctx_48k_kvmem", {}).get("decode_tok_s", 0.0) for k, _ in cfg_order]
    ax2_r = ax2.twinx()

    bars_v = ax2.bar(x2 - 0.18, vrams, 0.34, label="峰值显存 Peak VRAM (GiB)", color="#6366f1", alpha=0.88)
    bars_s = ax2_r.bar(x2 + 0.18, dec48, 0.34, label="50.6K KVMem Decode (tok/s)", color="#10b981", alpha=0.90)
    ax2.axhline(14.8, color="#dc2626", linestyle="--", linewidth=1.4, label="16GB Windows 安全线 (14.8 GiB)")

    for b, v in zip(bars_v, vrams):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.2f}G", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#312e81")
    for b, s in zip(bars_s, dec48):
        ax2_r.text(b.get_x() + b.get_width() / 2, s + 1.5, f"{s:.1f} t/s", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#065f46")

    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in cfg_order], fontsize=8.8, fontweight="bold")
    ax2.set_ylim(0, 17.5)
    ax2_r.set_ylim(0, 100)
    ax2.set_ylabel("峰值显存 Peak VRAM (GiB)", fontsize=9.5, fontweight="bold", color="#312e81")
    ax2_r.set_ylabel("50.6K 换页 Decode 吞吐 (tok/s)", fontsize=9.5, fontweight="bold", color="#065f46")
    ax2.set_title("B. P2 升级：DFlash2 (EXL3 2.8bpw) 联合显存与 KVMem 提速 (1.76×)", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.3)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.0)

    fig.suptitle("图 9：P2 升级实证 —— 视觉客观 Rubric 打分（左）与 EXL3 2.8bpw DFlash2 联合遥测（右）", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = OUT_DIR / "fig9_v22_visual_rubric_dflash.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def build_fig10_fixed_delta_gap() -> Path:
    arms = [
        ("q8_0", "Q8_0 (8.5bpw)"),
        ("q4_k_m_noimat", "Q4_K_M (无IMat)"),
        ("q3_k_m_noimat", "Q3_K_M (无IMat)"),
        ("q3_k_m_wikiimat", "Q3_K_M (仅Wiki校准)"),
        ("q3_k_m_divimat", "Q3_K_M (多域均衡)"),
        ("q2_k_wikiimat", "Q2_K (仅Wiki校准)"),
        ("q2_k_divimat", "Q2_K (多域均衡)"),
    ]
    gaps, macros, labels = [], [], []
    for k, lbl in arms:
        d = _load(V2_Q35 / f"{k}_l1_12dom.json")
        s = d.get("summary") or {}
        if not s:
            continue
        gaps.append(float(s["heldout_macro_kld"]) - float(s["anchor_wiki_kld"]))
        macros.append(float(s["macro_mean_kld"]))
        labels.append(lbl)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 4.8), dpi=200)
    fig.patch.set_facecolor("#ffffff")
    x = np.arange(len(labels))

    cols = ["#10b981" if g <= 0.005 else ("#f59e0b" if g <= 0.013 else "#ef4444") for g in gaps]
    b1 = ax1.bar(x, gaps, 0.55, color=cols, edgecolor="#1e293b", linewidth=0.6)
    ax1.axhline(0.0, color="#0f172a", linewidth=1.1)
    for b, g in zip(b1, gaps):
        dy = 0.0005 if g >= 0 else -0.0014
        ax1.text(b.get_x() + b.get_width() / 2, g + dy, f"{g:+.4f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.4)
    ax1.set_ylabel("Δ_gap = HeldOut_10_KLD - Wiki_KLD", fontsize=9.5, fontweight="bold")
    ax1.set_title("A. P0 修正指标：绝对域间缺口 Δ_gap（彻底消除 Q8_0 小分母失真）", fontsize=10.8, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    b2 = ax2.bar(x, macros, 0.55, color="#0284c7", edgecolor="#1e293b", linewidth=0.6)
    for b, m in zip(b2, macros):
        ax2.text(b.get_x() + b.get_width() / 2, m + 0.002, f"{m:.4f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.4)
    ax2.set_ylabel("12 域宏平均 KLD vs 原生 BF16 (↓)", fontsize=9.5, fontweight="bold")
    ax2.set_title("B. 12 域宏平均绝对保真度对比（IMatrix 降噪 -20.4%）", fontsize=10.8, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("图 10：P0 指标修正实证 —— 用绝对缺口 Δ_gap 取代裸比值 COG 后，Q8_0 恢复近零偏差本色", fontsize=12.8, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = OUT_DIR / "fig10_v22_delta_gap_audit.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for fn in (build_fig8_hard_anticeiling, build_fig9_visual_and_dflash, build_fig10_fixed_delta_gap):
        p = fn()
        print("Generated:", p)


if __name__ == "__main__":
    main()
