"""Layer 3 P2 Visual Rubric Scorer (0–100 Objective Aesthetic & Completeness Score for C1 & C2).

Solves the limitation where Chrome CDP only reports binary PASS/FAIL (0 errors + non-blank),
unable to distinguish rich anime 3D / luminous relativistic accretion disks from dim or sparse renders.

Computes deterministic, reproducible pixel + DOM + interactive metrics (0–100):
  - For C1 (Rainy Japanese Konbini 3D, Three.js):
      1) CDP Hard Gate (0 JS errors, non-blank, zero-UI, orbit interaction changed): 35 pts
      2) Visual Complexity & Detail Density (PNG entropy / edge gradient density): 25 pts
      3) Warm-Interior vs Cool-Night-Neon Contrast (warm orange/yellow + cool cyan/blue pixels): 25 pts
      4) Scene Coverage & Non-Black Frame Utilization (balanced dark night + lit structures): 15 pts
  - For C2 (Kerr Black Hole WebGL2 / GLSL):
      1) CDP Hard Gate (0 JS errors, non-blank, interactive controls work): 35 pts
      2) Relativistic Accretion Glow & Dynamic Range (luminous gold/orange/white disk + dark shadow): 30 pts
      3) Spatial Detail & Lensing Gradient Entropy: 20 pts
      4) UI Controls & Shader Richness (sliders/buttons + HTML size): 15 pts
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image


def _edge_density(arr: np.ndarray) -> float:
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    return float(np.mean(gx > 10.0) + np.mean(gy > 10.0)) * 0.5


def score_c1_konbini(png_path: Path, cdp_json: Path, html_path: Optional[Path] = None) -> Dict[str, Any]:
    cdp = json.loads(cdp_json.read_text(encoding="utf-8")) if cdp_json.exists() else {}
    passed = bool(cdp.get("passed"))
    if not png_path.exists() or png_path.stat().st_size < 10_000:
        return {"score": 0.0, "grade": "F (Blank/Crash)", "passed_cdp": passed, "breakdown": {}}

    im = Image.open(png_path).convert("RGB")
    arr = np.asarray(im, dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b

    # 1. Hard gate (35 pts)
    gate_pts = 0.0
    if int(cdp.get("totalErrors", 1)) == 0:
        gate_pts += 15.0
    if cdp.get("zeroUI", False):
        gate_pts += 10.0
    if cdp.get("interactionChanged", False):
        gate_pts += 10.0

    # 2. Detail & edge complexity (25 pts)
    ed = _edge_density(arr)
    kb = png_path.stat().st_size / 1024.0
    detail_pts = min(15.0, (ed / 0.12) * 15.0) + min(10.0, (kb / 260.0) * 10.0)

    # 3. Warm-interior vs cool-neon contrast (25 pts)
    warm_mask = (r > 140) & (r > b + 30) & (g > 85)
    cool_mask = (b > 90) & (b > r + 15)
    warm_pct = float(np.mean(warm_mask)) * 100.0
    cool_pct = float(np.mean(cool_mask)) * 100.0
    contrast_pts = min(14.0, (warm_pct / 4.5) * 14.0) + min(11.0, (cool_pct / 12.0) * 11.0)

    # 4. Balanced night-scene luminance utilization (15 pts)
    lit_ratio = float(np.mean(lum > 28.0))
    bright_ratio = float(np.mean(lum > 150.0))
    cov_pts = min(10.0, (lit_ratio / 0.35) * 10.0) + min(5.0, (bright_ratio / 0.04) * 5.0)

    total = round(gate_pts + detail_pts + contrast_pts + cov_pts, 1)
    if not passed:
        total = min(total, 39.0)
    grade = "S" if total >= 88 else ("A" if total >= 76 else ("B" if total >= 62 else ("C" if total >= 45 else "F")))
    return {
        "score": total,
        "grade": grade,
        "passed_cdp": passed,
        "breakdown": {
            "cdp_gate_35": round(gate_pts, 1),
            "detail_density_25": round(detail_pts, 1),
            "warm_cool_contrast_25": round(contrast_pts, 1),
            "night_coverage_15": round(cov_pts, 1),
            "edge_density": round(ed, 4),
            "warm_pct": round(warm_pct, 2),
            "cool_pct": round(cool_pct, 2),
            "png_kb": round(kb, 1),
        },
    }


def score_c2_blackhole(png_path: Path, cdp_json: Path, html_path: Optional[Path] = None) -> Dict[str, Any]:
    cdp = json.loads(cdp_json.read_text(encoding="utf-8")) if cdp_json.exists() else {}
    passed = bool(cdp.get("passed"))
    if not png_path.exists() or png_path.stat().st_size < 10_000:
        return {"score": 0.0, "grade": "F (Blank/Timeout)", "passed_cdp": passed, "breakdown": {}}

    im = Image.open(png_path).convert("RGB")
    arr = np.asarray(im, dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b

    # 1. Hard gate (35 pts)
    gate_pts = 0.0
    if int(cdp.get("totalErrors", 1)) == 0:
        gate_pts += 20.0
    if cdp.get("interactionChanged", False):
        gate_pts += 15.0

    # 2. Relativistic accretion glow + event horizon shadow (30 pts)
    glow_pct = float(np.mean((r > 165) & (g > 85))) * 100.0
    hot_core_pct = float(np.mean(lum > 215.0)) * 100.0
    # Center crop shadow check
    h, w = lum.shape
    center = lum[int(h * 0.40) : int(h * 0.60), int(w * 0.40) : int(w * 0.60)]
    shadow_ratio = float(np.mean(center < 35.0))
    glow_pts = min(12.0, (glow_pct / 8.0) * 12.0) + min(8.0, (hot_core_pct / 2.5) * 8.0) + min(10.0, (shadow_ratio / 0.25) * 10.0)

    # 3. Spatial detail & PNG complexity (20 pts)
    ed = _edge_density(arr)
    kb = png_path.stat().st_size / 1024.0
    detail_pts = min(10.0, (ed / 0.09) * 10.0) + min(10.0, (kb / 320.0) * 10.0)

    # 4. Controls & shader richness (15 pts)
    dom = cdp.get("domAudit") or {}
    sliders = int(dom.get("sliders", 0))
    buttons = int(dom.get("buttons", 0))
    ctrl_pts = min(10.0, sliders * 2.5) + min(5.0, buttons * 2.5)

    total = round(gate_pts + glow_pts + detail_pts + ctrl_pts, 1)
    if not passed:
        total = min(total, 39.0)
    grade = "S" if total >= 88 else ("A" if total >= 76 else ("B" if total >= 62 else ("C" if total >= 45 else "F")))
    return {
        "score": total,
        "grade": grade,
        "passed_cdp": passed,
        "breakdown": {
            "cdp_gate_35": round(gate_pts, 1),
            "accretion_shadow_30": round(glow_pts, 1),
            "detail_density_20": round(detail_pts, 1),
            "controls_15": round(ctrl_pts, 1),
            "glow_pct": round(glow_pct, 2),
            "shadow_ratio": round(shadow_ratio, 3),
            "png_kb": round(kb, 1),
        },
    }


def score_all_runs(runs_root: Path) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for mdir in sorted(runs_root.iterdir()):
        cdir = mdir / "layer3_canaries"
        if not cdir.exists():
            continue
        c1 = score_c1_konbini(cdir / "C1_konbini_3d.png", cdir / "C1_konbini_3d_cdp.json", cdir / "C1_konbini_3d.html")
        c2 = score_c2_blackhole(cdir / "C2_kerr_blackhole.png", cdir / "C2_kerr_blackhole_cdp.json", cdir / "C2_kerr_blackhole.html")
        out[mdir.name] = {
            "C1_konbini_3d": c1,
            "C2_kerr_blackhole": c2,
            "visual_avg_100": round((c1["score"] + c2["score"]) / 2.0, 1),
        }
    return out


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2] / "runs_a100"
    res = score_all_runs(root)
    print(json.dumps(res, indent=2, ensure_ascii=False))
