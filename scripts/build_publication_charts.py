#!/usr/bin/env python3
"""Generate all 7 publication-grade figures (200 DPI) for KVMem-Eval v2.0 Comparison Report.

Reads verified A100 evaluation runs from:
  - `runs_a100/`    : Full 4-layer model evaluations + Chrome CDP screenshots & reports
  - `runs_a100_v2/` : 12-Domain Anti-Overfitting Third-Party Layer 1 Audits (Qwen3.5 TRUE BF16 + Glimmer 12-dom)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from PIL import Image, ImageDraw, ImageFont

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Hiragino Sans GB", "Heiti TC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_L234 = REPO_ROOT / "runs_a100"
RUNS_V2 = REPO_ROOT / "runs_a100_v2"
OUT_DIR = REPO_ROOT / "report_assets"

DOMAIN_ORDER_12 = [
    "en_wiki",
    "self_cot_trace",
    "zh_tech_docs",
    "code_python_cpp",
    "code_frontend_glsl",
    "math_competition",
    "science_phd_stem",
    "tool_call_json",
    "structured_tables_sql",
    "long_ctx_retrieval",
    "multilingual_cjk_eu",
    "adversarial_minified_logs",
]

DOMAIN_SHORT_ZH = {
    "en_wiki": "WikiText-2\n[锚点]",
    "self_cot_trace": "CoT推理\n[锚点]",
    "zh_tech_docs": "中文技术\n(2026未见)",
    "code_python_cpp": "Py/C++/CUDA\n(2026未见)",
    "code_frontend_glsl": "3D/GLSL\n(2026未见)",
    "math_competition": "竞赛数学\n(MATH/AIME)",
    "science_phd_stem": "博士STEM\n(GPQA/MMLU)",
    "tool_call_json": "工具调用\n(JSON)",
    "structured_tables_sql": "SQL/YAML\n结构化",
    "long_ctx_retrieval": "长文ArXiv\n学术检索",
    "multilingual_cjk_eu": "多语种\nJA/KO/DE/ES/RU",
    "adversarial_minified_logs": "压缩日志\n/Diff/Hex",
}

Q35_ARM_SPECS = [
    ("q8_0", "Q8_0 (8.5bpw)", "#10b981"),
    ("q4_k_m_noimat", "Q4_K_M (无IMat)", "#0284c7"),
    ("q3_k_m_noimat", "Q3_K_M (无IMat)", "#6366f1"),
    ("q3_k_m_wikiimat", "Q3_K_M (仅Wiki校准)", "#f59e0b"),
    ("q3_k_m_divimat", "Q3_K_M (多域均衡校准)", "#14b8a6"),
    ("q2_k_wikiimat", "Q2_K (仅Wiki校准)", "#ef4444"),
    ("q2_k_divimat", "Q2_K (多域均衡校准)", "#8b5cf6"),
]

GLIM_ARM_SPECS = [
    ("q8_0", "Q8_0 (8.5bpw · 27.6G)", "#059669"),
    ("meta_q4k", "Meta INT4-Q4_K (4.3b)", "#0f766e"),
    ("exl3_3.5bpw", "EXL3 3.5bpw (H8)", "#10b981"),
    ("exl3_3.35bpw_kfc", "EXL3 3.35bpw KFC", "#0284c7"),
    ("exl3_3.0bpw", "EXL3 3.0bpw (H6)", "#6366f1"),
    ("exl3_2.5bpw", "EXL3 2.5bpw (11.4G)", "#0ea5e9"),
    ("ora_3.1bpw", "Ora 3.1bpw (10.7G)", "#8b5cf6"),
    ("ora_2.5bpw", "Ora 2.5bpw (8.9G)", "#ec4899"),
    ("coder393_q3_lynn", "Q3_LynnStyle", "#f59e0b"),
    ("gsq_rco_iq3s", "GSQ-RCO IQ3_S", "#ef4444"),
]

MODEL_ORDER_FULL = [
    ("glimmer_meta_q4k", "Glimmer-1.5\nMeta Q4_K", "Glimmer (effort=low)"),
    ("glimmer_exl3_3.5bpw", "Glimmer-1.5\nEXL3 3.5bpw", "Glimmer (effort=low)"),
    ("glimmer_exl3_3.35bpw", "Glimmer-1.5\nEXL3 3.35 KFC", "Glimmer (effort=low)"),
    ("glimmer_exl3_3.0bpw", "Glimmer-1.5\nEXL3 3.0bpw", "Glimmer (effort=low)"),
    ("qwen38_27b_q8kxl", "Qwen3.8-27B\nQ8_K_XL", "Qwen (no-think)"),
    ("qwen38_27b_iq4xs_ninfer", "Qwen3.8-27B\nIQ4_XS (ninfer)", "Qwen (no-think)"),
    ("qwen35_27b_q8", "Qwen3.5-27B\nQ8_0", "Qwen (no-think)"),
    ("qwen4_35b_a3b_iq2s", "Qwen4-35B-A3B\nIQ2_S (ninfer)", "Qwen4 (native QSA)"),
]


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def plot_fig1_q35_bf16_radar() -> Optional[Path]:
    base = RUNS_V2 / "qwen35_bf16_audit"
    arms = []
    for key, label, col in Q35_ARM_SPECS:
        data = _load_json(base / f"{key}_l1_12dom.json")
        if data and data.get("per_domain"):
            arms.append((key, label, col, data))
    if not arms:
        return None

    domains = [d for d in DOMAIN_ORDER_12 if d in arms[0][3]["per_domain"]]
    labels = [DOMAIN_SHORT_ZH.get(d, d) for d in domains]
    angles = np.linspace(0, 2 * np.pi, len(domains), endpoint=False).tolist()
    angles += angles[:1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 7.6), subplot_kw={"polar": True}, dpi=200)
    fig.patch.set_facecolor("#ffffff")

    for key, label, col, data in arms:
        pd = data["per_domain"]
        klds = [float(pd[d].get("mean_kld") or 0.0) for d in domains]
        klds += klds[:1]
        lw = 2.6 if "q2_k" in key or "q8" in key else 1.9
        ls = "--" if "wikiimat" in key else "-"
        ax1.plot(angles, klds, color=col, linewidth=lw, linestyle=ls, label=label, marker="o", markersize=3.5)
        ax1.fill(angles, klds, color=col, alpha=0.07)

        t1 = [float(pd[d].get("top1_agreement_pct") or 0.0) for d in domains]
        t1 += t1[:1]
        ax2.plot(angles, t1, color=col, linewidth=lw, linestyle=ls, label=label, marker="o", markersize=3.5)
        ax2.fill(angles, t1, color=col, alpha=0.06)

    for ax in (ax1, ax2):
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(labels, fontsize=8.3)
        ax.grid(True, linestyle="--", alpha=0.4)

    min_t1 = min(
        float(data["per_domain"][d].get("top1_agreement_pct") or 100.0)
        for _, _, _, data in arms
        for d in domains
    )
    ax2.set_ylim(max(75.0, np.floor((min_t1 - 2.0) / 2.0) * 2.0), 100.2)

    ax1.set_title("A. 12 域平均 KL 散度 vs 原生 BF16（越靠近圆心越好）", fontsize=11.5, fontweight="bold", pad=22)
    ax2.set_title("B. 12 域 Top-1 一致率 vs 原生 BF16（越靠近外圈越好）", fontsize=11.5, fontweight="bold", pad=22)
    handles, leg_labels = ax1.get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="lower center", ncol=4, fontsize=9.2, frameon=True, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(
        "图 1：Qwen3.5-27B 相对原生 BF16 的 12 域反过拟合第三方量化保真度画像（73,728 tokens/模型）",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0.06, 1, 0.94])
    out = OUT_DIR / "fig1_q35_bf16_12dom_radar.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig2_cog_overfit_proof() -> Optional[Path]:
    base = RUNS_V2 / "qwen35_bf16_audit"
    rows = []
    arm_map: Dict[str, Dict[str, Any]] = {}
    for key, label, col in Q35_ARM_SPECS:
        data = _load_json(base / f"{key}_l1_12dom.json")
        if data and data.get("summary"):
            s = data["summary"]
            arm_map[key] = data
            rows.append({
                "key": key,
                "label": label,
                "col": col,
                "wiki": float(s.get("anchor_wiki_kld") or 0.0),
                "heldout": float(s.get("heldout_macro_kld") or 0.0),
                "cog": float(s.get("calibration_overfit_gap_cog") or 0.0),
                "qbi": float(s.get("quantization_bias_index_qbi") or 0.0),
            })
    if not rows:
        return None

    fig = plt.figure(figsize=(16.2, 10.2), dpi=200)
    fig.patch.set_facecolor("#ffffff")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], hspace=0.38, wspace=0.22)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, :])

    x = np.arange(len(rows))
    w = 0.36
    b1 = ax1.bar(x - w / 2, [r["wiki"] for r in rows], w, label="WikiText-2 锚点 KLD（易被过拟合）", color="#3b82f6")
    b2 = ax1.bar(x + w / 2, [r["heldout"] for r in rows], w, label="10 个未见留出域宏平均 KLD", color="#ef4444")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 0.002, f"{h:.3f}", ha="center", va="bottom", fontsize=7.4, rotation=45)
    ax1.set_xticks(x)
    ax1.set_xticklabels([r["label"] for r in rows], rotation=22, ha="right", fontsize=8.4)
    ax1.set_ylabel("Mean KLD vs 原生 BF16（↓ 越低越好）", fontsize=9.5, fontweight="bold")
    ax1.set_title("A. 锚点 WikiText-2 vs 10 个未见域平均 KLD 对比", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8.5, loc="upper left")

    dgap_vals = [r["heldout"] - r["wiki"] for r in rows]
    dgap_cols = ["#10b981" if g <= 0.005 else ("#f59e0b" if g <= 0.013 else "#ef4444") for g in dgap_vals]
    bars = ax2.bar(x, dgap_vals, 0.52, color=dgap_cols, edgecolor="#1e293b", linewidth=0.6)
    ax2.axhline(0.0, color="#475569", linestyle="--", linewidth=1.2, label="无偏理想线 (Δ_gap = 0.000)")
    for b, g, r in zip(bars, dgap_vals, rows):
        cog_txt = f"COG {r['cog']:.2f}×" if r["wiki"] >= 0.005 else "近零基线"
        va = "bottom" if g >= 0 else "top"
        dy = 0.0006 if g >= 0 else -0.0006
        ax2.text(
            b.get_x() + b.get_width() / 2,
            g + dy,
            f"{g:+.4f}\n({cog_txt})",
            ha="center",
            va=va,
            fontsize=7.6,
            fontweight="bold",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels([r["label"] for r in rows], rotation=22, ha="right", fontsize=8.4)
    ax2.set_ylabel("Δ_gap = HeldOut_10_KLD - Wiki_KLD（↓ 越近 0 越无偏）", fontsize=9.2, fontweight="bold")
    ax2.set_title("B. 绝对校准过拟合缺口 Δ_gap（规避 Q8_0 小分母失真）", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ymin = min(min(dgap_vals) - 0.004, -0.003)
    ymax = max(max(dgap_vals) * 1.35, 0.012)
    ax2.set_ylim(ymin, ymax)
    ax2.legend(fontsize=8.5, loc="upper left")

    # Panel C: Direct ablation delta: (Wiki-Only IMatrix - Diverse-Disjoint IMatrix) / Diverse-Disjoint IMatrix %
    pairs = []
    if "q2_k_wikiimat" in arm_map and "q2_k_divimat" in arm_map:
        pairs.append(("Q2_K (3.1bpw)：仅Wiki校准 vs 多域均衡校准", arm_map["q2_k_wikiimat"], arm_map["q2_k_divimat"], "#ef4444"))
    if "q3_k_m_wikiimat" in arm_map and "q3_k_m_divimat" in arm_map:
        pairs.append(("Q3_K_M (3.9bpw)：仅Wiki校准 vs 多域均衡校准", arm_map["q3_k_m_wikiimat"], arm_map["q3_k_m_divimat"], "#f59e0b"))

    if pairs:
        xd = np.arange(len(DOMAIN_ORDER_12))
        bw = 0.36
        for idx, (plabel, d_wiki, d_div, pcol) in enumerate(pairs):
            pcts = []
            for dom in DOMAIN_ORDER_12:
                kw = float(d_wiki["per_domain"][dom]["mean_kld"])
                kd = float(d_div["per_domain"][dom]["mean_kld"])
                pcts.append(((kw - kd) / max(kd, 1e-6)) * 100.0)
            offset = (idx - (len(pairs) - 1) / 2) * bw
            pb = ax3.bar(xd + offset, pcts, bw, label=plabel, color=pcol, alpha=0.88, edgecolor="#1e293b", linewidth=0.5)
            for b, v in zip(pb, pcts):
                va = "bottom" if v >= 0 else "top"
                dy = 0.6 if v >= 0 else -0.6
                ax3.text(b.get_x() + b.get_width() / 2, v + dy, f"{v:+.1f}%", ha="center", va=va, fontsize=7.6, fontweight="bold")
        ax3.axhline(0.0, color="#0f172a", linewidth=1.1)
        ax3.axvline(1.5, color="#64748b", linestyle=":", linewidth=1.4)
        ax3.text(0.5, ax3.get_ylim()[1] * 0.88, "← 校准锚点域", ha="center", fontsize=8.5, color="#334155", fontweight="bold")
        ax3.text(6.5, ax3.get_ylim()[1] * 0.88, "10 个未见留出域（正值 = 仅Wiki校准相对多域校准更差/KLD更高）→", ha="center", fontsize=8.5, color="#b91c1c", fontweight="bold")
        ax3.set_xticks(xd)
        ax3.set_xticklabels([DOMAIN_SHORT_ZH[d] for d in DOMAIN_ORDER_12], fontsize=8.2)
        ax3.set_ylabel("KLD 相对变化 % (仅Wiki vs 多域均衡)", fontsize=9.5, fontweight="bold")
        ax3.set_title("C. 受控校准过拟合实证：仅用 WikiText-2 校准在各未见领域付出的真实 KLD 代价", fontsize=11, fontweight="bold")
        ax3.grid(axis="y", linestyle="--", alpha=0.35)
        ax3.legend(fontsize=9.0, loc="lower right")

    fig.suptitle(
        "图 2：原生 BF16 受控消融实验 —— 证实单数据集校准的「WikiText-2 过拟合陷阱」与多域第三方审计必要性",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    out = OUT_DIR / "fig2_cog_overfitting_proof.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig3_glimmer_12dom_heatmap() -> Optional[Path]:
    bf16_base = RUNS_V2 / "glimmer_bf16_audit"
    q8_base = RUNS_V2 / "glimmer_q8_audit"
    use_bf16 = bf16_base.exists() and any(bf16_base.glob("*_l1_12dom.json"))
    use_q8 = (not use_bf16) and q8_base.exists() and any(q8_base.glob("*_l1_12dom.json"))
    use_high = use_bf16 or use_q8
    base = bf16_base if use_bf16 else (q8_base if use_q8 else (RUNS_V2 / "glimmer_12dom_audit"))
    anchor_name = "原生 BF16 (51.9 GiB)" if use_bf16 else ("原生 Q8_0 (27.6 GiB)" if use_q8 else "Legacy Meta INT4-Q4_K")
    arms = []
    for key, label, col in GLIM_ARM_SPECS:
        data = _load_json(base / f"{key}_l1_12dom.json")
        if data and data.get("per_domain"):
            arms.append((key, label, data))
    if not arms:
        return None

    domains = [d for d in DOMAIN_ORDER_12 if d in arms[0][2]["per_domain"]]
    mat_kld = np.zeros((len(arms), len(domains)))
    mat_dppl = np.zeros((len(arms), len(domains)))
    for i, (_, _, data) in enumerate(arms):
        for j, d in enumerate(domains):
            mat_kld[i, j] = float(data["per_domain"][d].get("mean_kld") or 0.0)
            mat_dppl[i, j] = float(data["per_domain"][d].get("delta_ppl_pct") or 0.0)

    fig_h = max(8.8, 5.2 + 0.65 * len(arms))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15.8, fig_h), dpi=200)
    fig.patch.set_facecolor("#ffffff")

    kld_vmax = min(float(mat_kld.max()), 0.25) if use_high else float(mat_kld.max())
    im1 = ax1.imshow(mat_kld, cmap="YlOrRd", vmin=0.0, vmax=max(kld_vmax, 0.05), aspect="auto")
    ax1.set_yticks(np.arange(len(arms)))
    ax1.set_yticklabels([lbl for _, lbl, _ in arms], fontsize=9.2, fontweight="bold")
    ax1.set_xticks(np.arange(len(domains)))
    ax1.set_xticklabels([DOMAIN_SHORT_ZH[d] for d in domains], fontsize=8.3)
    ax1.axvline(1.5, color="#0f172a", linestyle="--", linewidth=1.8)
    for i in range(len(arms)):
        for j in range(len(domains)):
            val = mat_kld[i, j]
            txt_col = "#ffffff" if val > (kld_vmax * 0.62) else "#0f172a"
            ax1.text(j, i, f"{val:.3f}", ha="center", va="center", color=txt_col, fontsize=8.3, fontweight="bold")
    ax1.set_title(
        f"A. Glimmer-1.5-30B {len(arms)} 大主流量化方案 12 域 Mean KLD（相对 {anchor_name} 锚点，越低越贴近无损基准）",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    fig.colorbar(im1, ax=ax1, fraction=0.02, pad=0.015, label="Mean KLD (clamped @ 0.25)")

    vmax = min(max(abs(mat_dppl.min()), abs(mat_dppl.max()), 3.0), 20.0) if use_high else max(abs(mat_dppl.min()), abs(mat_dppl.max()), 3.0)
    im2 = ax2.imshow(mat_dppl, cmap="RdYlGn_r", vmin=-vmax if not use_high else -1.0, vmax=vmax, aspect="auto")
    ax2.set_yticks(np.arange(len(arms)))
    ax2.set_yticklabels([lbl for _, lbl, _ in arms], fontsize=9.2, fontweight="bold")
    ax2.set_xticks(np.arange(len(domains)))
    ax2.set_xticklabels([DOMAIN_SHORT_ZH[d] for d in domains], fontsize=8.3)
    ax2.axvline(1.5, color="#0f172a", linestyle="--", linewidth=1.8)
    for i in range(len(arms)):
        for j in range(len(domains)):
            val = mat_dppl[i, j]
            thresh = vmax * 0.58 if not use_high else vmax * 0.70
            txt_col = "#ffffff" if abs(val) > thresh else "#0f172a"
            ax2.text(j, i, f"{val:+.1f}%", ha="center", va="center", color=txt_col, fontsize=8.2, fontweight="bold")
    dppl_hint = f"越低越接近无损 {anchor_name}；色标封顶 +20% 保留细粒度区分" if use_high else "绿色负值 = 比 Meta INT4-Q4_K 困惑度更低"
    ax2.set_title(
        f"B. Glimmer-1.5-30B 12 域相对困惑度变化 ΔPPL% vs {anchor_name}（{dppl_hint}）",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    fig.colorbar(im2, ax=ax2, fraction=0.02, pad=0.015, label="ΔPPL %")

    fig.suptitle(
        f"图 3：Glimmer-1.5-30B 跨量化算法 12 域高熵真实语料偏差热力图（锚点：{anchor_name}）",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out = OUT_DIR / "fig3_glimmer_12dom_heatmap.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def _collect_full_models() -> List[Dict[str, Any]]:
    models = []
    for folder, short_name, group in MODEL_ORDER_FULL:
        mdir = RUNS_L234 / folder
        sf = mdir / "summary.json"
        if not sf.exists():
            continue
        s = json.loads(sf.read_text(encoding="utf-8"))
        l2 = s.get("layer2") or {}
        l3 = s.get("layer3") or {}
        l4 = s.get("layer4") or {}
        acad = l2.get("academic") or {}
        rn = l2.get("ruler_nolima") or {}
        ifeval = l2.get("ifeval") or {}
        c6 = ((l3.get("canaries") or {}).get("C6_kvmem_lrfu_algo") or {}).get("verification") or {}
        c7 = ((l3.get("canaries") or {}).get("C7_zh_multi_constraint") or {}).get("verification") or {}

        # Real Chrome CDP pass count (evaluates active C1-C5 HTML canaries present on disk)
        cdp_pass, cdp_tot = 0, 0
        cdp_details: Dict[str, Dict[str, Any]] = {}
        for cid in ("C1_konbini_3d", "C2_kerr_blackhole", "C3_hexagon_physics", "C4_trading_terminal", "C5_pelican_svg"):
            cf = mdir / "layer3_canaries" / f"{cid}_cdp.json"
            if cf.exists():
                cd = json.loads(cf.read_text(encoding="utf-8"))
                cdp_tot += 1
                if cd.get("passed"):
                    cdp_pass += 1
                cdp_details[cid] = cd

        # C8 multimodal
        c8_score = None
        c8f = mdir / "c8_multimodal.json"
        if c8f.exists():
            c8d = json.loads(c8f.read_text(encoding="utf-8"))
            sc = ((c8d.get("canaries") or {}).get("C8_multimodal_5img") or {}).get("score")
            if isinstance(sc, str) and "/" in sc:
                a, b = sc.split("/")
                c8_score = (float(a) / float(b)) * 100.0

        benches = l4.get("benchmarks") or []
        dec64 = benches[-1].get("decode_tok_per_s") if benches else None
        pref64 = benches[-1].get("prefill_tok_per_s") if benches else None
        peak_vram = (l4.get("vram") or {}).get("peak_gib")

        metrics = {
            "RULER": float((rn.get("ruler_summary") or {}).get("recall_pct") or 0.0),
            "NoLiMa": float((rn.get("nolima_summary") or {}).get("recall_pct") or 0.0),
            "IFEval": float(ifeval.get("prompt_strict_acc_pct") or 0.0),
            "GPQA": float((acad.get("gpqa_diamond") or {}).get("accuracy_pct") or 0.0),
            "AIME24": float((acad.get("aime") or {}).get("accuracy_pct") or 0.0),
            "MATH500": float((acad.get("math500") or {}).get("accuracy_pct") or 0.0),
            "HE+": float((acad.get("evalplus_humaneval") or {}).get("accuracy_pct") or 0.0),
            "C6算法": float(c6.get("score_pct") or 0.0),
            "CDP前端": (cdp_pass / max(1, cdp_tot)) * 100.0 if cdp_tot else 0.0,
        }
        # Composite score across all 9 dimensions
        comp = float(np.mean(list(metrics.values())))
        # Non-thinking-sensitive composite (RULER, NoLiMa, IFEval, HE+, C6, CDP)
        eng_comp = float(np.mean([metrics["RULER"], metrics["NoLiMa"], metrics["IFEval"], metrics["HE+"], metrics["C6算法"], metrics["CDP前端"]]))

        models.append({
            "id": folder,
            "name": short_name,
            "flat_name": short_name.replace("\n", " "),
            "group": group,
            "dir": mdir,
            "metrics": metrics,
            "c7_pct": (float(c7.get("checks_passed") or 0) / max(1, float(c7.get("checks_total") or 6))) * 100.0,
            "c8_pct": c8_score,
            "cdp_pass": cdp_pass,
            "cdp_tot": cdp_tot,
            "cdp_details": cdp_details,
            "peak_vram": float(peak_vram) if peak_vram is not None else None,
            "dec64": float(dec64) if dec64 is not None else None,
            "pref64": float(pref64) if pref64 is not None else None,
            "composite": comp,
            "eng_composite": eng_comp,
        })
    return models


def plot_fig4_capability_matrix(models: List[Dict[str, Any]]) -> Optional[Path]:
    if not models:
        return None
    cols = ["RULER", "NoLiMa", "IFEval", "GPQA", "AIME24", "MATH500", "HE+", "C6算法", "CDP前端"]
    mat = np.array([[m["metrics"][c] for c in cols] for m in models])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.2), gridspec_kw={"width_ratios": [1.65, 1.0]}, dpi=200)
    fig.patch.set_facecolor("#ffffff")

    im = ax1.imshow(mat, cmap="YlGn", vmin=25, vmax=100, aspect="auto")
    ax1.set_yticks(np.arange(len(models)))
    ax1.set_yticklabels([f"{m['flat_name']}" for m in models], fontsize=9.2, fontweight="bold")
    ax1.set_xticks(np.arange(len(cols)))
    ax1.set_xticklabels(cols, fontsize=9.2, fontweight="bold")
    for i in range(len(models)):
        for j in range(len(cols)):
            v = mat[i, j]
            tc = "#ffffff" if v >= 78 else "#0f172a"
            ax1.text(j, i, f"{v:.1f}%" if v < 100 else "100%", ha="center", va="center", color=tc, fontsize=8.4, fontweight="bold")
    ax1.set_title("A. 全模型 9 维标准化基准与金丝雀实测得分矩阵（A100 · KVMem 32K/4K）", fontsize=10.8, fontweight="bold", pad=10)
    fig.colorbar(im, ax=ax1, fraction=0.025, pad=0.02, label="Score (%)")

    y = np.arange(len(models))
    h = 0.36
    b1 = ax2.barh(y - h / 2, [m["composite"] for m in models], h, label="9 维综合均分（含深度推理）", color="#0284c7")
    b2 = ax2.barh(y + h / 2, [m["eng_composite"] for m in models], h, label="6 维工程/长文均分（剔除推理模式差异）", color="#10b981")
    for bars in (b1, b2):
        for b in bars:
            w = b.get_width()
            ax2.text(w + 0.8, b.get_y() + b.get_height() / 2, f"{w:.1f}%", va="center", fontsize=8.0, fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels(["" for _ in models])
    ax2.invert_yaxis()
    ax2.set_xlim(55, 108)
    ax2.set_xlabel("综合得分 (%)", fontsize=9.5, fontweight="bold")
    ax2.set_title("B. 综合能力对比（注：Qwen 为无思考直答模式）", fontsize=10.8, fontweight="bold", pad=10)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8.2, loc="lower right")

    fig.suptitle("图 4：跨模型家族与跨推理引擎 Layer 2 权威学术基准 + Layer 3 金丝雀全景能力矩阵", fontsize=13.2, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = OUT_DIR / "fig4_layer2_capability_matrix.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig5_pareto(models: List[Dict[str, Any]]) -> Optional[Path]:
    pts = [m for m in models if m["peak_vram"] is not None and m["dec64"] is not None]
    if not pts:
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.8, 6.0), dpi=200)
    fig.patch.set_facecolor("#ffffff")

    color_map = {
        "glimmer_meta_q4k": "#0f766e",
        "glimmer_exl3_3.5bpw": "#10b981",
        "glimmer_exl3_3.35bpw": "#0284c7",
        "glimmer_exl3_3.0bpw": "#6366f1",
        "qwen38_27b_q8kxl": "#7c3aed",
        "qwen38_27b_iq4xs_ninfer": "#f59e0b",
        "qwen35_27b_q8": "#64748b",
        "qwen4_35b_a3b_iq2s": "#ec4899",
    }

    offsets_a = {
        "glimmer_meta_q4k": (10, 4),
        "glimmer_exl3_3.5bpw": (10, -14),
        "glimmer_exl3_3.35bpw": (-62, -26),
        "glimmer_exl3_3.0bpw": (-22, 12),
        "qwen38_27b_q8kxl": (-62, 12),
        "qwen38_27b_iq4xs_ninfer": (10, -8),
        "qwen35_27b_q8": (-70, -24),
        "qwen4_35b_a3b_iq2s": (10, 4),
    }
    offsets_b = {
        "glimmer_meta_q4k": (10, -4),
        "glimmer_exl3_3.5bpw": (10, 10),
        "glimmer_exl3_3.35bpw": (-34, 12),
        "glimmer_exl3_3.0bpw": (-30, -24),
        "qwen38_27b_q8kxl": (-70, -24),
        "qwen38_27b_iq4xs_ninfer": (-56, -26),
        "qwen35_27b_q8": (-68, 12),
        "qwen4_35b_a3b_iq2s": (12, -2),
    }

    for ax in (ax1, ax2):
        ax.axvspan(10, 14.8, color="#dcfce7", alpha=0.35, label="16GB Windows WDDM 安全区 (≤14.8 GiB)")
        ax.axvspan(14.8, 15.5, color="#fef3c7", alpha=0.42, label="16GB Linux 独占安全区 (14.8–15.5 GiB)")
        ax.axvline(14.8, color="#d97706", linestyle="--", linewidth=1.4)
        ax.axvline(15.5, color="#dc2626", linestyle=":", linewidth=1.5)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.set_xlabel("峰值显存 Peak VRAM（GiB，标准 KVMem 32K/4K 预算）", fontsize=9.8, fontweight="bold")

    for m in pts:
        col = color_map.get(m["id"], "#334155")
        dx, dy = offsets_a.get(m["id"], (8, 6))
        ax1.scatter(m["peak_vram"], m["dec64"], s=175, color=col, edgecolors="#0f172a", linewidth=1.2, zorder=5)
        ax1.annotate(
            f"{m['flat_name']}\n({m['peak_vram']:.2f}G, {m['dec64']:.1f} t/s)",
            (m["peak_vram"], m["dec64"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.0,
            fontweight="bold",
            color="#0f172a",
        )
        dx_b, dy_b = offsets_b.get(m["id"], (8, 6))
        ax2.scatter(m["peak_vram"], m["composite"], s=175, color=col, edgecolors="#0f172a", linewidth=1.2, zorder=5)
        ax2.annotate(
            f"{m['flat_name']}\n({m['peak_vram']:.2f}G, {m['composite']:.1f}%)",
            (m["peak_vram"], m["composite"]),
            xytext=(dx_b, dy_b),
            textcoords="offset points",
            fontsize=8.0,
            fontweight="bold",
            color="#0f172a",
        )

    ax1.set_xlim(11.0, max(33.5, max(m["peak_vram"] for m in pts) + 3.0))
    ax1.set_ylim(20, max(124, max(m["dec64"] for m in pts) + 14))
    ax1.set_ylabel("64K 长上下文 Decode 吞吐（tok/s，↑ 越高越好）", fontsize=9.8, fontweight="bold")
    ax1.set_title("A. 显存-吞吐帕累托前沿（Peak VRAM vs 64K Decode tok/s）", fontsize=11, fontweight="bold")
    ax1.legend(fontsize=8.0, loc="upper right")

    ax2.set_xlim(11.0, max(33.5, max(m["peak_vram"] for m in pts) + 3.0))
    ax2.set_ylim(64, 103)
    ax2.set_ylabel("9 维综合能力得分（%，↑ 越高越好）", fontsize=9.8, fontweight="bold")
    ax2.set_title("B. 显存-质量帕累托前沿（Peak VRAM vs 9 维综合得分）", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=8.0, loc="lower left")

    fig.suptitle("图 5：KVMem 32K/4K 标准预算下跨模型显存 / 速度 / 能力三难帕累托前沿（含 16GB 消费级红线）", fontsize=13.2, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = OUT_DIR / "fig5_pareto_vram_speed_quality.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def _get_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
    ):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return ImageFont.load_default()


def build_cdp_wall(models: List[Dict[str, Any]], cids: List[Tuple[str, str]], out_name: str, title: str) -> Optional[Path]:
    valid_models = [m for m in models if any((m["dir"] / "layer3_canaries" / f"{cid}.png").exists() for cid, _ in cids)]
    if not valid_models:
        return None

    cell_w, cell_h = 340, 212
    header_h = 34
    left_w = 188
    title_h = 46
    pad = 10

    n_rows = len(cids)
    n_cols = len(valid_models)
    total_w = left_w + n_cols * (cell_w + pad) + pad
    total_h = title_h + 44 + n_rows * (cell_h + header_h + pad) + pad

    canvas = Image.new("RGB", (total_w, total_h), "#f8fafc")
    draw = ImageDraw.Draw(canvas)
    f_title = _get_font(22)
    f_col = _get_font(15)
    f_row = _get_font(15)
    f_badge = _get_font(13)

    # Top dark banner
    draw.rectangle([0, 0, total_w, title_h], fill="#0f172a")
    draw.text((16, 11), title, fill="#ffffff", font=f_title)

    # Column model headers
    for c_idx, m in enumerate(valid_models):
        x0 = left_w + c_idx * (cell_w + pad)
        draw.rectangle([x0, title_h + 4, x0 + cell_w, title_h + 40], fill="#e2e8f0", outline="#cbd5e1")
        draw.text((x0 + 10, title_h + 12), f"{m['flat_name']}  (CDP {m['cdp_pass']}/{m['cdp_tot']})", fill="#0f172a", font=f_col)

    for r_idx, (cid, clabel) in enumerate(cids):
        y0 = title_h + 44 + r_idx * (cell_h + header_h + pad)
        draw.rectangle([pad, y0, left_w - pad, y0 + cell_h + header_h], fill="#1e293b")
        draw.text((pad + 12, y0 + (cell_h + header_h) // 2 - 24), clabel, fill="#f8fafc", font=f_row)

        for c_idx, m in enumerate(valid_models):
            x0 = left_w + c_idx * (cell_w + pad)
            shot = m["dir"] / "layer3_canaries" / f"{cid}.png"
            cd = m["cdp_details"].get(cid) or {}
            passed = bool(cd.get("passed"))
            errs = len(cd.get("console_errors") or []) + len(cd.get("page_errors") or [])
            kb = (shot.stat().st_size / 1024.0) if shot.exists() else 0.0

            bar_col = "#059669" if passed else "#dc2626"
            status_txt = f"{'PASS' if passed else 'FAIL'} | err={errs} | {kb:.0f}KB"
            draw.rectangle([x0, y0, x0 + cell_w, y0 + header_h], fill=bar_col)
            draw.text((x0 + 10, y0 + 8), status_txt, fill="#ffffff", font=f_badge)

            if shot.exists():
                im = Image.open(shot).convert("RGB").resize((cell_w, cell_h), Image.Resampling.LANCZOS)
                canvas.paste(im, (x0, y0 + header_h))
                draw.rectangle([x0, y0, x0 + cell_w, y0 + header_h + cell_h], outline="#94a3b8", width=1)
            else:
                draw.rectangle([x0, y0 + header_h, x0 + cell_w, y0 + header_h + cell_h], fill="#e2e8f0", outline="#94a3b8")
                draw.text((x0 + 110, y0 + header_h + 95), "N/A", fill="#64748b", font=f_col)

    out = OUT_DIR / out_name
    canvas.save(out, optimize=True)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    models = _collect_full_models()
    print(f"Loaded {len(models)} full A100 model runs: {[m['id'] for m in models]}")

    created = []
    for fn in (plot_fig1_q35_bf16_radar, plot_fig2_cog_overfit_proof, plot_fig3_glimmer_12dom_heatmap):
        p = fn()
        if p:
            created.append(p.name)
            print("  Generated:", p)
    for p in (plot_fig4_capability_matrix(models), plot_fig5_pareto(models)):
        if p:
            created.append(p.name)
            print("  Generated:", p)

    p6 = build_cdp_wall(
        models,
        [("C1_konbini_3d", "C1 雨夜日式\n便利店 3D\n(Three.js)"), ("C2_kerr_blackhole", "C2 Kerr 黑洞\n引力透镜\n(WebGL2)")],
        "fig6_cdp_visual_wall_c1_c2.png",
        "图 6：真实 Chrome CDP 渲染金丝雀对比墙（上：C1 雨夜日式便利店 3D ｜ 下：C2 Kerr 黑洞相对论吸积盘 WebGL2）",
    )
    if p6:
        created.append(p6.name)
        print("  Generated:", p6)

    p7_cids = [("C3_hexagon_physics", "C3 旋转六边形\n多球重力\n(Canvas2D)")]
    if any((m["dir"] / "layer3_canaries" / "C4_trading_terminal.png").exists() for m in models):
        p7_cids.append(("C4_trading_terminal", "C4 量化交易终端\nK线+盘口+下单\n(Canvas+DOM)"))
    p7_cids.append(("C5_pelican_svg", "C5 骑自行车\n鹈鹕构图\n(SVG)"))
    p7_title = (
        "图 7：真实 Chrome CDP 渲染金丝雀对比墙（C3 物理模拟 ｜ C4 实时量化交易终端 ｜ C5 骑车鹈鹕 SVG）"
        if len(p7_cids) == 3
        else "图 7：真实 Chrome CDP 渲染金丝雀对比墙（C3 旋转六边形物理 ｜ C5 骑车鹈鹕 SVG；C4 已升级为量化交易终端）"
    )
    p7 = build_cdp_wall(models, p7_cids, "fig7_cdp_visual_wall_c3_c5.png", p7_title)
    if p7:
        created.append(p7.name)
        print("  Generated:", p7)

    print(f"Total figures generated: {len(created)} -> {created}")


if __name__ == "__main__":
    main()
