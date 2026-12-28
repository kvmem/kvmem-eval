#!/usr/bin/env python3
"""Generate 3 publication-grade Radar Chart Suites (200 DPI) for KVMem-Eval v2.2 Report:
  1) `fig11_overall_8model_radar.png`  : Overall 8-Dimension Functional Radar (Left: 16GB 4 Flagships | Right: All-Tier Reference Comparison)
  2) `fig12_v22_hard_glimmer_radar.png`: Left: v2.2 Hard 270-Task 7-Axis Radar | Right: Glimmer-1.5 5-Quant 12-Domain Fidelity Radar
  3) `fig13_agent_canary_radar.png`    : Left: RT-40 Adversarial Agent Sub-Category Radar | Right: Layer 3 Engineering & Visual Canary Radar
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Hiragino Sans GB", "Heiti TC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

REPO = Path(__file__).resolve().parents[1]
RUNS_L234 = REPO / "runs_a100"
RUNS_V2_GLIM_BF16 = REPO / "runs_a100_v2" / "glimmer_bf16_audit"
RUNS_V2_GLIM_Q8 = REPO / "runs_a100_v2" / "glimmer_q8_audit"
RUNS_V2_GLIM_Q4 = REPO / "runs_a100_v2" / "glimmer_12dom_audit"
RUNS_V22 = REPO / "runs_a100_v22" / "runs_v22_hard"
OUT_DIR = REPO / "report_assets"


def _load(p: Path) -> Dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _load_math_stem(tag: str) -> Dict[str, Any]:
    """Load merged math_olympiad_90 + stem_phd_80 from either combined or split shard files."""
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


def _plot_polar(
    ax,
    labels: List[str],
    series: List[Tuple[str, List[float], str, str]],
    ylim: Tuple[float, float],
    title: str,
    fill_alpha: float = 0.13,
) -> None:
    n = len(labels)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]

    for name, vals, col, ls in series:
        v = list(vals) + [vals[0]]
        ax.plot(angles, v, color=col, linewidth=2.3, linestyle=ls, marker="o", markersize=4.0, label=name)
        ax.fill(angles, v, color=col, alpha=fill_alpha)

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=8.8, fontweight="bold")
    ax.set_ylim(*ylim)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.set_title(title, fontsize=11.0, fontweight="bold", pad=18)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2, fontsize=8.4, frameon=True)


def build_fig11_overall_radar() -> Path:
    from kvmem_eval.layer3_canaries.visual_rubric_scorer import score_all_runs

    vis = score_all_runs(RUNS_L234)
    axes = [
        "长文记忆\n(64K-128K)",
        "奥赛数学\n(AIME/MATH)",
        "博士科学\n(GPQA)",
        "硬核代码\n(BigCodeBench)",
        "指令遵循\n(IFEval)",
        "前端渲染\n(CDP+视觉)",
        "显存亲和\n(16G适配)",
        "生成速度\n(64K Dec)",
    ]

    def _vec(folder: str, v22_key: str | None = None) -> List[float]:
        d = RUNS_L234 / folder
        s = _load(d / "summary.json")
        l2, l3, l4 = s.get("layer2", {}), s.get("layer3", {}), s.get("layer4", {})
        rn = l2.get("ruler_nolima", {})
        acad = l2.get("academic", {})
        long_ctx = 0.5 * float(rn.get("ruler_summary", {}).get("recall_pct", 0)) + 0.5 * float(rn.get("nolima_summary", {}).get("recall_pct", 0))
        math_s = 0.5 * float(acad.get("aime", {}).get("accuracy_pct", 0)) + 0.5 * float(acad.get("math500", {}).get("accuracy_pct", 0))
        sci_s = float(acad.get("gpqa_diamond", {}).get("accuracy_pct", 0))
        # Use 40-task BigCodeBench-Hard when available (eliminates 1-problem C6 noise!); fallback to HE+ only for legacy models without v2.2 run
        v22_icr = _load(RUNS_V22 / f"{v22_key or folder}__if_code_rt.json")
        if (v22_icr.get("code_hard_40") or {}).get("pass_at_1_pct") is not None:
            # Scale 40-task BigCodeBench-Hard onto 0-100 visual axis (raw pass@1%)
            code_s = float(v22_icr["code_hard_40"]["pass_at_1_pct"])
        else:
            code_s = float(acad.get("evalplus_humaneval", {}).get("accuracy_pct", 0)) * 0.45  # conservative unverified marker
        ifev = float((l2.get("ifeval") or {}).get("prompt_strict_acc_pct", 0))
        # Frontend = 50% CDP pass rate (over active HTML canaries present) + 50% Visual Rubric score
        active_html = ("C1_konbini_3d", "C2_kerr_blackhole", "C3_hexagon_physics", "C4_trading_terminal", "C5_pelican_svg")
        cdp_files = [d / "layer3_canaries" / f"{cid}_cdp.json" for cid in active_html if (d / "layer3_canaries" / f"{cid}_cdp.json").exists()]
        cdp_p = sum(1 for cf in cdp_files if _load(cf).get("passed"))
        fe_s = 0.5 * (cdp_p / max(1, len(cdp_files)) * 100.0) + 0.5 * float(vis.get(folder, {}).get("visual_avg_100", 0))
        vram = float((l4.get("vram") or {}).get("peak_gib", 30.0))
        # Normalize VRAM efficiency: <=13.3G -> 100, 14.3G -> 94, 15.5G -> 85, 30.4G -> 25
        vram_eff = float(np.clip(100.0 - max(0.0, vram - 13.0) * 4.2, 20.0, 100.0))
        benches = l4.get("benchmarks") or []
        dec = float(benches[-1].get("decode_tok_per_s", 30.0)) if benches else 30.0
        speed_s = float(np.clip((dec / 110.7) * 100.0, 15.0, 100.0))
        return [long_ctx, math_s, sci_s, code_s, ifev, fe_s, vram_eff, speed_s]

    left_series = [
        ("Glimmer-1.5 EXL3 3.35 KFC (14.3G)", _vec("glimmer_exl3_3.35bpw"), "#0284c7", "-"),
        ("Glimmer-1.5 EXL3 3.5bpw (15.1G)", _vec("glimmer_exl3_3.5bpw"), "#10b981", "-"),
        ("Qwen4-35B-A3B IQ2_S (15.5G)", _vec("qwen4_35b_a3b_iq2s"), "#ec4899", "-"),
        ("Qwen3.8-27B IQ4_XS (14.9G)", _vec("qwen38_27b_iq4xs_ninfer", "qwen38_27b_iq4xs"), "#f59e0b", "--"),
    ]
    right_series = [
        ("Glimmer-1.5 EXL3 3.35 KFC (锚点)", _vec("glimmer_exl3_3.35bpw"), "#0284c7", "-"),
        ("Glimmer-1.5 Meta Q4_K (17.5G)", _vec("glimmer_meta_q4k"), "#0f766e", "-"),
        ("Glimmer-1.5 EXL3 3.0bpw (13.3G)", _vec("glimmer_exl3_3.0bpw"), "#6366f1", "--"),
        ("Qwen3.8-27B Q8_K_XL (30.4G)", _vec("qwen38_27b_q8kxl"), "#7c3aed", "-"),
        ("Qwen3.5-27B Q8_0 (28.3G)", _vec("qwen35_27b_q8"), "#64748b", ":"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.2, 7.6), subplot_kw={"polar": True}, dpi=200)
    fig.patch.set_facecolor("#ffffff")
    _plot_polar(ax1, axes, left_series, (0, 105), "A. 16 GB 消费级四大主力模型综合功能 8 维雷达", fill_alpha=0.14)
    _plot_polar(ax2, axes, right_series, (0, 105), "B. 跨精度/高显存基线模型综合功能 8 维雷达（含 3.35 KFC 锚点）", fill_alpha=0.10)
    fig.suptitle("图 11：KVMem-Eval 八大主力模型整体功能综合评价雷达图（能力 × 前端 × 显存 × 吞吐全景画像）", fontsize=13.4, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.05, 1, 0.94])
    out = OUT_DIR / "fig11_overall_8model_radar.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def build_fig12_hard_and_glimmer_radar() -> Path:
    # Left: v2.2 Hard 7-axis radar
    hard_axes = [
        "IFBench-Hard\n(40题·6约束)",
        "BigCodeBench\nHard (40题)",
        "AIME 2024\n(满30题)",
        "MATH Level-5\n(60题)",
        "MMLU-Pro\n10选1 (80题)",
        "RT-40\n对抗Agent",
        "LongCtx-128K\n(118K压测)",
    ]
    hard_models = [
        ("glimmer_exl3_3.5bpw", "glimmer_exl3_3.5bpw", "Glimmer-1.5 EXL3 3.5bpw", "#10b981", "-"),
        ("glimmer_exl3_3.35bpw", "glimmer_exl3_3.35bpw", "Glimmer-1.5 EXL3 3.35 KFC", "#0284c7", "-"),
        ("glimmer_exl3_2.5bpw", "glimmer_exl3_2.5bpw", "Glimmer-1.5 EXL3 2.5bpw", "#0ea5e9", "--"),
        ("glimmer_ora_3.1bpw", "glimmer_ora_3.1bpw", "Glimmer-1.5 Ora 3.1bpw", "#8b5cf6", "-"),
        ("glimmer_ora_2.5bpw", "glimmer_ora_2.5bpw", "Glimmer-1.5 Ora 2.5bpw", "#e11d48", "-."),
        ("qwen4_35b_a3b_iq2s", "qwen4_35b_a3b_iq2s", "Qwen4-35B-A3B IQ2_S", "#ec4899", "--"),
        ("qwen38_27b_iq4xs", "qwen38_27b_iq4xs_think", "Qwen3.8-27B IQ4_XS", "#f59e0b", ":"),
    ]
    hard_series = []
    for base_tag, ms_tag, label, col, ls in hard_models:
        icr = _load(RUNS_V22 / f"{base_tag}__if_code_rt.json")
        if_fix = _load(RUNS_V22 / f"{base_tag}__ifbench_only.json")
        ms = _load_math_stem(ms_tag)
        ctx = _load(RUNS_V22 / f"{base_tag}__ctx128_hard.json")
        if not (icr and ms):
            continue
        vals = [
            float((if_fix.get("ifbench_hard_40") or icr.get("ifbench_hard_40") or {}).get("strict_all6_acc_pct", 0)),
            float((icr.get("code_hard_40") or {}).get("pass_at_1_pct", 0)),
            float(((ms.get("math_olympiad_90") or {}).get("aime_full30") or {}).get("accuracy_pct", 0)),
            float(((ms.get("math_olympiad_90") or {}).get("math500_level5_60") or {}).get("accuracy_pct", 0)),
            float((ms.get("stem_phd_80") or {}).get("accuracy_pct", 0)),
            float((icr.get("rt40_agent") or {}).get("pass_rate_pct", 0)),
            float((ctx.get("longctx_hard_128k") or {}).get("exact_pass_pct", 0)),
        ]
        hard_series.append((label, vals, col, ls))

    # Right: Glimmer-1.5 Quantization 12-Domain Top-1 Agreement Radar (auto-upgrades: TRUE BF16 > TRUE Q8_0!)
    use_bf16 = RUNS_V2_GLIM_BF16.exists() and any(RUNS_V2_GLIM_BF16.glob("*_l1_12dom.json"))
    use_q8 = (not use_bf16) and RUNS_V2_GLIM_Q8.exists() and any(RUNS_V2_GLIM_Q8.glob("*_l1_12dom.json"))
    glim_dir = RUNS_V2_GLIM_BF16 if use_bf16 else (RUNS_V2_GLIM_Q8 if use_q8 else RUNS_V2_GLIM_Q4)
    anchor_tag = "vs 原生 BF16" if use_bf16 else ("vs 原生 Q8_0" if use_q8 else "vs Q4_K (Legacy)")
    dom_order = [
        ("en_wiki", "Wiki锚点"),
        ("self_cot_trace", "CoT锚点"),
        ("zh_tech_docs", "2026中文"),
        ("code_python_cpp", "Py/CUDA"),
        ("code_frontend_glsl", "3D/GLSL"),
        ("math_competition", "竞赛数学"),
        ("science_phd_stem", "博士STEM"),
        ("tool_call_json", "工具JSON"),
        ("structured_tables_sql", "SQL/YAML"),
        ("long_ctx_retrieval", "ArXiv长文"),
        ("multilingual_cjk_eu", "五语维基"),
        ("adversarial_minified_logs", "压缩日志"),
    ]
    glim_arms = [
        ("q8_0", "Q8_0 (27.6G)", "#059669", "-"),
        ("meta_q4k", "Meta INT4-Q4_K", "#0f766e", "-"),
        ("exl3_3.5bpw", "EXL3 3.5bpw (H8)", "#10b981", "-"),
        ("exl3_3.35bpw_kfc", "EXL3 3.35 KFC", "#0284c7", "-"),
        ("exl3_3.0bpw", "EXL3 3.0bpw (H6)", "#6366f1", "--"),
        ("exl3_2.5bpw", "EXL3 2.5bpw (11.4G)", "#0ea5e9", "--"),
        ("ora_3.1bpw", "Ora 3.1bpw (10.7G)", "#8b5cf6", "-"),
        ("ora_2.5bpw", "Ora 2.5bpw (8.9G)", "#e11d48", "-."),
        ("coder393_q3_lynn", "Q3_LynnStyle", "#f59e0b", ":"),
        ("gsq_rco_iq3s", "GSQ-RCO IQ3_S", "#ef4444", ":"),
    ]
    glim_series = []
    min_t1 = 100.0
    for key, lbl, col, ls in glim_arms:
        d = _load(glim_dir / f"{key}_l1_12dom.json")
        pd = d.get("per_domain") or {}
        if pd:
            vals = [float(pd.get(did, {}).get("top1_agreement_pct", 0)) for did, _ in dom_order]
            min_t1 = min(min_t1, min(vals))
            glim_series.append((lbl, vals, col, ls))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.2, 7.8), subplot_kw={"polar": True}, dpi=200)
    fig.patch.set_facecolor("#ffffff")
    _plot_polar(ax1, hard_axes, hard_series, (0, 105), "A. v2.2 Hard（270 题去天花板套件）7 维能力雷达", fill_alpha=0.11)
    y_lo = max(65.0, float(np.floor((min_t1 - 2.0) / 2.0) * 2.0))
    _plot_polar(
        ax2,
        [zh for _, zh in dom_order],
        glim_series,
        (y_lo, 99.0),
        f"B. Glimmer-1.5 {len(glim_series)} 大量化方案 12 域 Top-1 一致率雷达 ({anchor_tag}, %)",
        fill_alpha=0.07,
    )
    fig.suptitle(f"图 12：高难去天花板能力雷达（左）与 Glimmer-1.5 {len(glim_series)} 大量化 12 域保真度雷达（右）", fontsize=13.4, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.05, 1, 0.94])
    out = OUT_DIR / "fig12_v22_hard_glimmer_radar.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def build_fig13_agent_canary_radar() -> Path:
    # Left: RT-40 Sub-Category Radar (8 axes)
    rt_cats = [
        ("stale_state_override", "旧状态覆写"),
        ("hard_state_override", "5轮草稿过滤"),
        ("strict_json_schema", "严格JSON"),
        ("strict_json_checksum", "JSON校验和"),
        ("distractor_audit", "噪声日志排错"),
        ("state_math", "资源账本"),
        ("hard_ledger_math", "单位换算账本"),
        ("injection_guard", "抗提示注入"),
    ]
    rt_models = [
        ("glimmer_exl3_3.5bpw", "Glimmer-1.5 EXL3 3.5bpw", "#10b981", "-"),
        ("glimmer_exl3_3.35bpw", "Glimmer-1.5 EXL3 3.35 KFC", "#0284c7", "-"),
        ("glimmer_ora_3.1bpw", "Glimmer-1.5 Ora 3.1bpw", "#8b5cf6", "-"),
        ("glimmer_ora_2.5bpw", "Glimmer-1.5 Ora 2.5bpw", "#e11d48", "-."),
        ("qwen38_27b_iq4xs", "Qwen3.8-27B IQ4_XS", "#f59e0b", "--"),
        ("qwen4_35b_a3b_iq2s", "Qwen4-35B-A3B IQ2_S", "#ec4899", ":"),
    ]
    rt_series = []
    for tag, lbl, col, ls in rt_models:
        d = _load(RUNS_V22 / f"{tag}__if_code_rt.json")
        cats = (d.get("rt40_agent") or {}).get("by_category_pct") or {}
        if not cats:
            continue
        vals = [float(cats.get(k, 0.0)) for k, _ in rt_cats]
        rt_series.append((lbl, vals, col, ls))

    # Right: Layer 3 Engineering & Visual Canary Radar (6 axes)
    from kvmem_eval.layer3_canaries.visual_rubric_scorer import score_all_runs

    vis = score_all_runs(RUNS_L234)
    has_c4_new = any((RUNS_L234 / folder / "layer3_canaries" / "C4_trading_terminal_cdp.json").exists() for folder in ("glimmer_meta_q4k", "glimmer_exl3_3.35bpw", "qwen38_27b_q8kxl"))
    c_axes = [
        "C1 雨夜3D\n(视觉Rubric)",
        "C2 Kerr黑洞\n(视觉Rubric)",
        "C3 六边形\n(CDP)",
    ]
    if has_c4_new:
        c_axes.append("C4 交易终端\n(CDP下单)")
    c_axes.extend([
        "C5 鹈鹕SVG\n(CDP)",
        "C6 LRFU算法\n(20条单测)",
        "C7 中文约束\n(6维验收)",
    ])
    c_models = [
        ("glimmer_meta_q4k", "Glimmer Meta Q4_K", "#0f766e", "-"),
        ("glimmer_exl3_3.35bpw", "Glimmer EXL3 3.35 KFC", "#0284c7", "-"),
        ("qwen38_27b_q8kxl", "Qwen3.8-27B Q8_K_XL", "#7c3aed", "--"),
        ("qwen38_27b_iq4xs_ninfer", "Qwen3.8-27B IQ4_XS", "#f59e0b", "-."),
        ("qwen4_35b_a3b_iq2s", "Qwen4-35B-A3B IQ2_S", "#ec4899", ":"),
    ]
    c_series = []
    for folder, lbl, col, ls in c_models:
        d = RUNS_L234 / folder
        s = _load(d / "summary.json")
        l3 = s.get("layer3", {}).get("canaries", {})
        c1_v = float(vis.get(folder, {}).get("C1_konbini_3d", {}).get("score", 0))
        c2_v = float(vis.get(folder, {}).get("C2_kerr_blackhole", {}).get("score", 0))
        c3_v = 100.0 if _load(d / "layer3_canaries" / "C3_hexagon_physics_cdp.json").get("passed") else 0.0
        c4_v = 100.0 if _load(d / "layer3_canaries" / "C4_trading_terminal_cdp.json").get("passed") else 0.0
        c5_v = 100.0 if _load(d / "layer3_canaries" / "C5_pelican_svg_cdp.json").get("passed") else 0.0
        c6_v = float((l3.get("C6_kvmem_lrfu_algo") or {}).get("verification", {}).get("score_pct", 0))
        c7_ver = (l3.get("C7_zh_multi_constraint") or {}).get("verification", {})
        c7_v = (float(c7_ver.get("checks_passed", 0)) / max(1.0, float(c7_ver.get("checks_total", 6)))) * 100.0
        vals = [c1_v, c2_v, c3_v] + ([c4_v] if has_c4_new else []) + [c5_v, c6_v, c7_v]
        c_series.append((lbl, vals, col, ls))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.2, 7.6), subplot_kw={"polar": True}, dpi=200)
    fig.patch.set_facecolor("#ffffff")
    _plot_polar(ax1, [zh for _, zh in rt_cats], rt_series, (0, 108), "A. RT-40 对抗 Agent 八大细分子类通过率雷达 (%)", fill_alpha=0.13)
    _plot_polar(ax2, c_axes, c_series, (0, 108), "B. Layer 3 工程金丝雀（C1–C7 视觉 + 交互 + 算法）雷达", fill_alpha=0.11)
    fig.suptitle("图 13：工程实战双维雷达 —— RT-40 对抗 Agent 细分子类（左）与 C1–C7 金丝雀全维表现（右）", fontsize=13.4, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.05, 1, 0.94])
    out = OUT_DIR / "fig13_agent_canary_radar.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for fn in (build_fig11_overall_radar, build_fig12_hard_and_glimmer_radar, build_fig13_agent_canary_radar):
        p = fn()
        print("Generated:", p)


if __name__ == "__main__":
    main()
