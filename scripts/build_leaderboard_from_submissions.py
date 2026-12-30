#!/usr/bin/env python3
"""
Rebuild KVMem_Eval_Interactive_Leaderboard.html (and optional index.html)
directly from canonical `submissions/**/*.json` files.

Used both locally and by `.github/workflows/deploy-pages.yml` on every merge to `main`.
"""
import argparse
import datetime
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FAMILIES_PATH = ROOT / "schema" / "families.json"
SUBMISSIONS_DIR = ROOT / "submissions"
HTML_PATH = ROOT / "KVMem_Eval_Interactive_Leaderboard.html"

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


def sub_to_row(sub: dict) -> dict:
    doms = sub["domains"]
    s = sub["summary"]
    row = {
        "id": sub["id"],
        "name": sub["name"],
        "family": sub["family"],
        "format": sub["format"],
        "engine": sub["inference_engine"],
        "anchor": sub["anchor"].get("label", sub["anchor"]["model"]),
        "anchor_verified": bool(sub["anchor"].get("verified_bf16", True)),
        "anchor_is_bf16": bool(sub["anchor"].get("verified_bf16", True)),
        "calib": sub["quant_method"],
        "disk_gb": sub["disk_gb"],
        "vram_gib": sub.get("vram_solo_gib"),
        "vram_solo_gib": sub.get("vram_solo_gib"),
        "vram_df2_gib": sub.get("vram_df2_gib"),
        "df2_measured": bool(sub.get("df2_measured", False)),
        "df2_label": sub.get("df2_label", ""),
        "mmproj_gib": sub.get("mmproj_gib", 0.0),
        "mmproj_label": sub.get("mmproj_label", ""),
        "dec_solo": sub.get("dec_solo"),
        "dec_df2": sub.get("dec_df2"),
        "url": sub["url"],
        "color": sub.get("color", "#2563eb"),
        "l1_macro_kld": s["macro_kld"],
        "l1_heldout_kld": s["heldout_kld"],
        "l1_wiki_kld": doms["en_wiki"]["kld"],
        "l1_delta_gap": s.get("delta_gap", 0.0),
        "l1_top1": s["macro_top1"],
        "l1_heldout_top1": s["heldout_top1"],
        "l1_worst_kld": s["worst_kld"],
        "l1_worst_top1": s["worst_top1"],
        "l1_domains_kld": {k: v["kld"] for k, v in doms.items()},
        "l1_domains_top1": {k: v["top1"] for k, v in doms.items()},
    }
    for opt_k in ("v22_hard_avg", "v22_rt40", "v22_aime30", "v22_math_l5", "v22_stem80", "v22_code", "v22_if"):
        if opt_k in sub and sub[opt_k] is not None:
            row[opt_k] = sub[opt_k]
    return row


def load_family_rows(family: str) -> list[dict]:
    fdir = SUBMISSIONS_DIR / family
    rows = []
    for fp in sorted(fdir.glob("*.json")):
        sub = json.loads(fp.read_text(encoding="utf-8"))
        rows.append(sub_to_row(sub))
    rows.sort(key=lambda r: float(r["disk_gb"]), reverse=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild interactive leaderboard HTML from submissions/.")
    parser.add_argument("--out", default=str(HTML_PATH), help="Output HTML path")
    args = parser.parse_args()

    fams = json.loads(FAMILIES_PATH.read_text(encoding="utf-8"))
    glim_rows = load_family_rows("Glimmer-1.5-30B")
    q4_rows = load_family_rows("Qwen4-35B-A3B")
    cross_rows = json.loads((SUBMISSIONS_DIR / "cross_model_ref.json").read_text(encoding="utf-8"))

    data_obj = {
        "generated_at": datetime.date.today().isoformat(),
        "domain_labels": DOMAIN_LABELS,
        "glimmer_anchor_verified": True,
        "glimmer_anchor_is_bf16": True,
        "glimmer_anchor_label": fams["families"]["Glimmer-1.5-30B"]["anchor_label"],
        "glimmer_quants": glim_rows,
        "qwen4_bf16": q4_rows,
        "full_models": cross_rows,
    }

    txt = HTML_PATH.read_text(encoding="utf-8")
    m = re.search(r"(const DATA = )(\{.*?\})(;\n)", txt)
    if not m:
        raise RuntimeError("Could not locate `const DATA = {...};` in leaderboard HTML")

    txt = txt[:m.start()] + m.group(1) + json.dumps(data_obj, ensure_ascii=False) + m.group(3) + txt[m.end():]
    txt = re.sub(r"全部 <b>\d+ 款</b> Qwen4-35B-A3B 热门量化", f"全部 <b>{len(q4_rows)} 款</b> Qwen4-35B-A3B 热门量化", txt)
    txt = re.sub(r"全部 \d+ 个 Glimmer-1\.5 量化方案", f"全部 {len(glim_rows)} 个 Glimmer-1.5 量化方案", txt)

    out_path = Path(args.out)
    out_path.write_text(txt, encoding="utf-8")
    print(f"[OK] Built {out_path} ({len(glim_rows)} Glimmer-1.5 + {len(q4_rows)} Qwen4-35B-A3B + {len(cross_rows)} cross-model)")


if __name__ == "__main__":
    main()
