"""End-to-end runner for Layer 3 Golden Canaries (C1–C8)."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List

from kvmem_eval.client import KVMemEvalClient
from kvmem_eval.layer3_canaries.verify_c6_algo import verify_c6_solution

PROMPTS_MANIFEST = Path(__file__).resolve().parent / "prompts" / "manifest.json"
DEFAULT_MM_DIR = Path(__file__).resolve().parents[2] / "artifacts" / "c8_mm_images"
CDP_SCRIPT = Path(__file__).resolve().parent / "verify_cdp.mjs"


def extract_html(reply: str) -> str:
    blocks = re.findall(r"```(?:html)?\s*\n([\s\S]*?)```", reply, re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    idx = reply.lower().find("<!doctype")
    if idx < 0:
        idx = reply.lower().find("<html")
    return reply[idx:].strip() if idx >= 0 else reply.strip()


def grade_c7_zh_spec(reply: str) -> Dict[str, Any]:
    """Programmatic verifier for C7 multi-constraint Chinese technical specification."""
    h2s = [ln.strip() for ln in reply.splitlines() if ln.strip().startswith("## ")]
    expected_h2 = ["## 一、评估目标", "## 二、核心指标", "## 三、硬件门禁", "## 四、发布流程"]
    table_data_rows = [
        ln
        for ln in reply.splitlines()
        if ln.strip().startswith("|") and not re.match(r"^\|\s*[-:]+", ln.strip())
    ]
    char_len = len(re.sub(r"\s+", "", reply))
    checks = {
        "exact_4_h2": h2s == expected_h2,
        "table_3_data_rows": len(table_data_rows) == 4 and all(k in reply for k in ("KLD", "Top-1", "RULER")),
        "has_latex_kl": ("\\sum" in reply and "\\log" in reply),
        "has_32768_and_4096": ("32768" in reply and "4096" in reply),
        "no_forbidden_words": ("approximate" not in reply.lower() and "大概" not in reply),
        "char_len_350_750": (350 <= char_len <= 750),
    }
    passed_n = sum(1 for v in checks.values() if v)
    return {
        "passed": passed_n == len(checks),
        "checks_passed": passed_n,
        "checks_total": len(checks),
        "char_len": char_len,
        "details": checks,
    }


def run_canaries(
    client: KVMemEvalClient,
    canary_ids: List[str],
    out_dir: Path,
    run_cdp_verify: bool = True,
    run_multimodal: bool = True,
) -> Dict[str, Any]:
    spec_all = json.loads(PROMPTS_MANIFEST.read_text(encoding="utf-8"))["canaries"]
    out_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Any] = {}

    for cid in canary_ids:
        if cid not in spec_all:
            continue
        meta = spec_all[cid]
        kind = meta["kind"]

        if kind == "multimodal_5img":
            if not run_multimodal:
                results[cid] = {"title": meta["title"], "status": "skipped"}
                continue
            if DEFAULT_MM_DIR.exists() and (DEFAULT_MM_DIR / "mm_ground_truth.json").exists():
                mm_dir = DEFAULT_MM_DIR
                cases = json.loads((mm_dir / "mm_ground_truth.json").read_text(encoding="utf-8"))
            else:
                from kvmem_eval.layer3_canaries.generate_mm_images import generate_mm_suite

                mm_dir = out_dir / "mm_images"
                cases = generate_mm_suite(mm_dir)
            mm_rows = []
            for case in cases:
                data_url = client.encode_image_data_url(mm_dir / case["image"])
                res = client.chat(
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": data_url}},
                                {"type": "text", "text": case["prompt"]},
                            ],
                        }
                    ],
                    max_tokens=meta["max_tokens"],
                    temperature=0.0,
                )
                low = res.content.lower()
                hits = sum(1 for tok in case["expected"] if tok.lower() in low)
                mm_rows.append(
                    {
                        "id": case["id"],
                        "hits": hits,
                        "total": len(case["expected"]),
                        "passed": hits == len(case["expected"]),
                        "wall_ms": res.wall_ms,
                        "reply_preview": res.content.replace("\n", " ")[:180],
                    }
                )
            p_n = sum(1 for r in mm_rows if r["passed"])
            results[cid] = {
                "title": meta["title"],
                "passed": p_n == len(mm_rows),
                "score": f"{p_n}/{len(mm_rows)}",
                "cases": mm_rows,
            }
            continue

        res = client.chat(
            messages=[
                {"role": "system", "content": "You are an elite software, graphics, and systems engineer. Deliver complete, bug-free output."},
                {"role": "user", "content": meta["prompt"]},
            ],
            max_tokens=int(meta["max_tokens"]),
            temperature=0.0,
        )

        if kind.startswith("html_"):
            html_code = extract_html(res.content)
            html_file = out_dir / f"{cid}.html"
            html_file.write_text(html_code, encoding="utf-8")
            entry: Dict[str, Any] = {
                "title": meta["title"],
                "kind": kind,
                "html_bytes": len(html_code.encode("utf-8")),
                "wall_ms": res.wall_ms,
                "completion_tokens": res.completion_tokens,
                "html_file": str(html_file.name),
            }
            if run_cdp_verify:
                shot_file = out_dir / f"{cid}.png"
                cdp_json = out_dir / f"{cid}_cdp.json"
                proc = subprocess.run(
                    [
                        "node",
                        str(CDP_SCRIPT),
                        "--html",
                        str(html_file),
                        "--kind",
                        kind,
                        "--screenshot",
                        str(shot_file),
                        "--out",
                        str(cdp_json),
                    ],
                    capture_output=True,
                    text=True,
                )
                if cdp_json.exists():
                    cdp_data = json.loads(cdp_json.read_text(encoding="utf-8"))
                    entry["cdp"] = cdp_data
                    entry["passed"] = bool(cdp_data.get("passed"))
                else:
                    entry["passed"] = False
                    entry["cdp_error"] = (proc.stderr or proc.stdout)[-300:]
            else:
                entry["passed"] = None
                entry["cdp_status"] = "pending_cdp"
            results[cid] = entry

        elif kind == "python_hidden_tests":
            ver = verify_c6_solution(res.content)
            results[cid] = {
                "title": meta["title"],
                "passed": ver.get("passed", 0) == ver.get("total", 20),
                "wall_ms": res.wall_ms,
                "verification": ver,
            }

        elif kind == "zh_programmatic_spec":
            ver = grade_c7_zh_spec(res.content)
            results[cid] = {
                "title": meta["title"],
                "passed": ver["passed"],
                "wall_ms": res.wall_ms,
                "verification": ver,
            }

    passed_all = sum(1 for v in results.values() if v.get("passed") is True)
    pending_cdp = sum(1 for v in results.values() if v.get("cdp_status") == "pending_cdp")
    evaluated = sum(
        1 for v in results.values() if v.get("status") != "skipped" and v.get("cdp_status") != "pending_cdp"
    )
    return {
        "passed": passed_all,
        "evaluated": evaluated,
        "pending_cdp": pending_cdp,
        "pass_rate_pct": round(passed_all / max(1, evaluated) * 100.0, 2) if evaluated else None,
        "canaries": results,
    }
