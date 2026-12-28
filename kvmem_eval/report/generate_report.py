"""Generate publication-grade multi-model / multi-quantization comparison artifacts:
  1) `radar_quant_bias.png`     : 12-Domain Quantization Bias Radar Chart (KLD & Top-1 Agreement)
  2) `cog_overfit_gap.png`      : Calibration Overfit Gap (COG = HeldOut_10_KLD / Anchor_Wiki_KLD)
  3) `pareto_kld_vram_speed.png`: Peak VRAM (with 16GB Windows/Linux red lines) vs Macro KLD & Decode tok/s
  4) `contact_sheet_<cid>.png`  : Side-by-side Golden Canary screenshot wall across models
  5) `EVAL_REPORT.md`           : Standardized 4-layer executive comparison report
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti TC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PALETTE = ["#10b981", "#3b82f6", "#f59e0b", "#ef4444", "#8b5cf6", "#06b6d4"]


def plot_quant_bias_radar(runs: List[Dict[str, Any]], out_png: Path) -> bool:
    """Plot 2-panel 8-Domain Radar Chart: (Left) Mean KLD per domain, (Right) Top-1 Agreement %."""
    valid = [r for r in runs if isinstance(r.get("layer1"), dict) and r["layer1"].get("per_domain")]
    if not valid:
        return False

    domains = list(valid[0]["layer1"]["per_domain"].keys())
    if len(domains) < 3:
        return False

    angles = np.linspace(0, 2 * np.pi, len(domains), endpoint=False).tolist()
    angles += angles[:1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.4), subplot_kw={"polar": True}, dpi=180)
    fig.patch.set_facecolor("#ffffff")

    for idx, run in enumerate(valid):
        col = PALETTE[idx % len(PALETTE)]
        tag = run.get("tag", f"model_{idx}")
        pd = run["layer1"]["per_domain"]

        klds = [float(pd.get(d, {}).get("mean_kld") or 0.0) for d in domains]
        klds += klds[:1]
        ax1.plot(angles, klds, color=col, linewidth=2.2, label=tag)
        ax1.fill(angles, klds, color=col, alpha=0.14)

        top1s = [float(pd.get(d, {}).get("top1_agreement_pct") or 0.0) for d in domains]
        top1s += top1s[:1]
        ax2.plot(angles, top1s, color=col, linewidth=2.2, label=tag)
        ax2.fill(angles, top1s, color=col, alpha=0.12)

    ax1.set_xticks(angles[:-1])
    ax1.set_xticklabels(domains, fontsize=8.5)
    ax1.set_title(f"A. {len(domains)}-Domain Mean KLD (Lower = Better / Closer to Center)", fontsize=11, fontweight="bold", pad=18)
    ax1.legend(loc="upper right", bbox_to_anchor=(1.32, 1.12), fontsize=8.5)

    ax2.set_xticks(angles[:-1])
    ax2.set_xticklabels(domains, fontsize=8.5)
    ax2.set_ylim(80, 100)
    ax2.set_title(f"B. {len(domains)}-Domain Top-1 Agreement % (Higher = Better)", fontsize=11, fontweight="bold", pad=18)
    ax2.legend(loc="upper right", bbox_to_anchor=(1.32, 1.12), fontsize=8.5)

    fig.suptitle("KVMem-Eval Layer 1: Anti-Overfitting Cross-Domain Quantization Bias Profile", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_cog_overfit_gap(runs: List[Dict[str, Any]], out_png: Path) -> bool:
    """Plot Anchor WikiText-2 KLD vs Held-Out Unseen Domains Macro KLD & COG ratio."""
    rows = []
    for r in runs:
        s = (r.get("layer1") or {}).get("summary") or {}
        if s.get("anchor_wiki_kld") is not None and s.get("heldout_macro_kld") is not None:
            rows.append({
                "tag": r.get("tag", "?"),
                "wiki": float(s["anchor_wiki_kld"]),
                "heldout": float(s["heldout_macro_kld"]),
                "cog": float(s.get("calibration_overfit_gap_cog") or 0.0),
            })
    if not rows:
        return False

    x = np.arange(len(rows))
    w = 0.36
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=180)
    fig.patch.set_facecolor("#ffffff")

    ax1.bar(x - w / 2, [r["wiki"] for r in rows], w, label="Anchor: WikiText-2 KLD", color="#3b82f6")
    ax1.bar(x + w / 2, [r["heldout"] for r in rows], w, label="Unseen 10 Held-Out Macro KLD", color="#ef4444")
    ax1.set_xticks(x)
    ax1.set_xticklabels([r["tag"] for r in rows], rotation=18, ha="right", fontsize=8.5)
    ax1.set_ylabel("Mean KLD vs Reference (Lower = Better)", fontsize=9.5, fontweight="bold")
    ax1.set_title("A. WikiText-2 Anchor vs Unseen 10-Domain KLD", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8.5)

    cols = ["#10b981" if r["cog"] <= 1.25 else ("#f59e0b" if r["cog"] <= 1.6 else "#ef4444") for r in rows]
    bars = ax2.bar(x, [r["cog"] for r in rows], 0.52, color=cols)
    ax2.axhline(1.0, color="#64748b", linestyle="--", linewidth=1.2, label="Unbiased Ideal (COG = 1.0x)")
    for b, r in zip(bars, rows):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.03, f"{r['cog']:.2f}x", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([r["tag"] for r in rows], rotation=18, ha="right", fontsize=8.5)
    ax2.set_ylabel("COG = HeldOut_10_KLD / Wiki_KLD", fontsize=9.5, fontweight="bold")
    ax2.set_title("B. Calibration Overfit Gap (COG, Lower = Less Overfit)", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8.5)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_pareto_frontier(runs: List[Dict[str, Any]], out_png: Path) -> bool:
    """Plot Peak VRAM vs Macro KLD & Decode Speed with 16 GB consumer GPU vertical gates."""
    pts = []
    for r in runs:
        vram = (r.get("layer4") or {}).get("vram", {}).get("peak_gib")
        kld = (r.get("layer1") or {}).get("summary", {}).get("macro_mean_kld")
        benches = (r.get("layer4") or {}).get("benchmarks") or []
        dec = benches[-1].get("decode_tok_per_s") if benches else None
        if vram is not None and (kld is not None or dec is not None):
            pts.append({"tag": r.get("tag", "?"), "vram": float(vram), "kld": kld, "dec": dec})
    if not pts:
        return False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=180)
    fig.patch.set_facecolor("#ffffff")

    for i, p in enumerate(pts):
        col = PALETTE[i % len(PALETTE)]
        if p["kld"] is not None:
            ax1.scatter(p["vram"], p["kld"], s=130, color=col, edgecolors="#0f172a", zorder=4)
            ax1.annotate(p["tag"], (p["vram"], p["kld"]), xytext=(6, 5), textcoords="offset points", fontsize=8.5, fontweight="bold")
        if p["dec"] is not None:
            ax2.scatter(p["vram"], p["dec"], s=130, color=col, edgecolors="#0f172a", zorder=4)
            ax2.annotate(p["tag"], (p["vram"], p["dec"]), xytext=(6, 5), textcoords="offset points", fontsize=8.5, fontweight="bold")

    for ax in (ax1, ax2):
        ax.axvline(14.8, color="#f59e0b", linestyle="--", linewidth=1.4, label="16GB Windows Safe (14.8 GiB)")
        ax.axvline(15.5, color="#ef4444", linestyle=":", linewidth=1.4, label="16GB Linux Ceiling (15.5 GiB)")
        ax.set_xlabel("Peak VRAM (GiB, KVMem 32K/4K)", fontsize=10, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8, loc="best")

    ax1.set_ylabel("Macro Mean KLD (Lower = Better)", fontsize=10, fontweight="bold")
    ax1.set_title("A. Fidelity-Memory Pareto (Peak VRAM vs KLD)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Decode Throughput (tok/s, Higher = Better)", fontsize=10, fontweight="bold")
    ax2.set_title("B. Speed-Memory Pareto (Peak VRAM vs Decode tok/s)", fontsize=11, fontweight="bold")

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return True


def build_canary_contact_sheets(run_dirs: List[Path], runs: List[Dict[str, Any]], out_dir: Path) -> List[str]:
    """Stitch side-by-side comparison screenshots for each visual canary C1..C5."""
    created: List[str] = []
    visual_cids = ["C1_konbini_3d", "C2_kerr_blackhole", "C3_hexagon_physics", "C4_trading_terminal", "C5_pelican_svg"]
    for cid in visual_cids:
        imgs = []
        labels = []
        for rdir, rdata in zip(run_dirs, runs):
            shot = rdir / "layer3_canaries" / f"{cid}.png"
            if shot.exists():
                imgs.append(Image.open(shot).convert("RGB"))
                labels.append(rdata.get("tag", rdir.name))
        if len(imgs) < 2:
            continue
        w, h = 640, 400
        banner = 36
        canvas = Image.new("RGB", (w * len(imgs), h + banner), "#0f172a")
        draw = ImageDraw.Draw(canvas)
        for i, (im, lbl) in enumerate(zip(imgs, labels)):
            resized = im.resize((w, h), Image.Resampling.LANCZOS)
            canvas.paste(resized, (i * w, banner))
            draw.text((i * w + 14, 10), f"{lbl} — {cid}", fill="#f8fafc")
        out_path = out_dir / f"contact_sheet_{cid}.png"
        canvas.save(out_path)
        created.append(out_path.name)
    return created


def generate_comparison_report(run_dirs: List[Path], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    runs: List[Dict[str, Any]] = []
    for rd in run_dirs:
        sf = rd / "summary.json"
        if sf.exists():
            runs.append(json.loads(sf.read_text(encoding="utf-8")))

    has_radar = plot_quant_bias_radar(runs, out_dir / "radar_quant_bias.png")
    has_cog = plot_cog_overfit_gap(runs, out_dir / "cog_overfit_gap.png")
    has_pareto = plot_pareto_frontier(runs, out_dir / "pareto_kld_vram_speed.png")
    sheets = build_canary_contact_sheets(run_dirs, runs, out_dir)

    lines: List[str] = [
        "# KVMem-Eval Standardized Cross-Model & Quantization Report",
        "",
        f"- **Compared Runs**: {', '.join(r.get('tag', '?') for r in runs)}",
        "- **Standard Budget**: KVMem `32768 / 4096` (Quality Preset)",
        "",
        "## 1. Executive Summary Table",
        "",
        "| Model / Quant Tag | Macro KLD (↓) | HeldOut-10 KLD (↓) | COG (↓) | Top-1 Agree (↑) | QBI Bias (↓) | RULER Recall | NoLiMa | IFEval Strict | Canaries | Peak VRAM | Hardware Tier |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in runs:
        l1s = (r.get("layer1") or {}).get("summary") or {}
        l2 = r.get("layer2") or {}
        l3 = r.get("layer3") or {}
        l4 = r.get("layer4") or {}
        ruler_rec = (l2.get("ruler_nolima") or {}).get("ruler_summary", {}).get("recall_pct", "-")
        nolima_rec = (l2.get("ruler_nolima") or {}).get("nolima_summary", {}).get("recall_pct", "-")
        ifeval_acc = (l2.get("ifeval") or {}).get("prompt_strict_acc_pct", "-")
        c_str = f"{l3.get('passed', '-')}/{l3.get('evaluated', '-')}" if l3 else "-"
        vram_g = (l4.get("vram") or {}).get("peak_gib")
        vram_str = f"{vram_g:.2f} GiB" if isinstance(vram_g, (int, float)) else "-"
        lines.append(
            f"| **{r.get('tag', '?')}** | `{l1s.get('macro_mean_kld', '-')}` | `{l1s.get('heldout_macro_kld', '-')}` | "
            f"`{l1s.get('calibration_overfit_gap_cog', '-')}x` | `{l1s.get('macro_top1_agreement_pct', '-')}%` | "
            f"`{l1s.get('quantization_bias_index_qbi', '-')}` | `{ruler_rec}%` | `{nolima_rec}%` | `{ifeval_acc}%` | "
            f"`{c_str}` | `{vram_str}` | `{l4.get('hardware_tier', '-')}` |"
        )

    if has_radar:
        lines += ["", "## 2. Layer 1: Cross-Domain Quantization Bias Radar", "", "![Quantization Bias Radar](radar_quant_bias.png)"]
    if has_cog:
        lines += ["", "## 2B. Anti-Overfitting Audit: Calibration Overfit Gap (COG)", "", "![Calibration Overfit Gap](cog_overfit_gap.png)"]
    if has_pareto:
        lines += ["", "## 3. Layer 4: Fidelity / Speed vs Peak VRAM Pareto", "", "![Pareto Frontier](pareto_kld_vram_speed.png)"]
    if sheets:
        lines += ["", "## 4. Layer 3: Golden Canary Visual Comparison Sheets", ""]
        for sh in sheets:
            lines.append(f"![{sh}]({sh})")

    report_md = out_dir / "EVAL_REPORT.md"
    report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_md
