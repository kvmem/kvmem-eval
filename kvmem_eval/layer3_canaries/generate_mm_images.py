"""Deterministic PIL generator for the C8 Multimodal 5-Image Benchmark Suite.

Generates 5 high-contrast, objective, ground-truthed evaluation images with ZERO external downloads:
  1) mm_01_dashboard_ocr.png   : KVMem 16GB telemetry dashboard -> 4 exact numeric OCR targets
  2) mm_02_spatial_shapes.png  : 4 colored shapes left-to-right + exact counts -> spatial ordering & counting
  3) mm_03_cuda_trace.png      : Terminal screenshot with Python/CUDA error -> exact line, file & error code
  4) mm_04_arch_flowchart.png  : 5-box pipeline diagram with bottleneck annotation -> architectural reasoning
  5) mm_05_ui_defect.png       : Side-by-side layout showing overlapping button & truncated metric -> UI QA spotter
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for fp in candidates:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                continue
    return ImageFont.load_default()


def generate_mm_suite(out_dir: Path) -> List[Dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    f_title = _load_font(28)
    f_big = _load_font(34)
    f_med = _load_font(20)
    f_sm = _load_font(16)

    cases: List[Dict[str, Any]] = []

    # 1) Dashboard OCR (4 exact metrics)
    img1 = Image.new("RGB", (900, 460), "#0f172a")
    d = ImageDraw.Draw(img1)
    d.text((32, 24), "KVMem 16GB Inference Telemetry Dashboard", fill="#f8fafc", font=f_title)
    cards = [
        ("Peak VRAM", "13.61 GiB", "#38bdf8", (32, 95, 430, 245)),
        ("KV Budget", "32768 / 4096", "#34d399", (465, 95, 865, 245)),
        ("64K Decode (DF5)", "118.4 tok/s", "#fbbf24", (32, 275, 430, 425)),
        ("QSA Cache Hit", "92.7%", "#a78bfa", (465, 275, 865, 425)),
    ]
    for label, val, col, box in cards:
        d.rounded_rectangle(box, radius=14, fill="#1e293b", outline=col, width=3)
        d.text((box[0] + 24, box[1] + 24), label, fill="#94a3b8", font=f_med)
        d.text((box[0] + 24, box[1] + 72), val, fill=col, font=f_big)
    p1 = out_dir / "mm_01_dashboard_ocr.png"
    img1.save(p1)
    cases.append(
        {
            "id": "mm_01_dashboard_ocr",
            "image": p1.name,
            "prompt": "Read all 4 exact metrics shown in this KVMem dashboard image: Peak VRAM, KV Budget, 64K Decode (DF5), and QSA Cache Hit.",
            "expected": ["13.61", "32768", "118.4", "92.7"],
        }
    )

    # 2) Spatial Shapes Left-to-Right + Count
    img2 = Image.new("RGB", (900, 360), "#ffffff")
    d = ImageDraw.Draw(img2)
    d.text((32, 20), "Spatial Geometry Verification (Left -> Right)", fill="#0f172a", font=f_title)
    # 1: Red circle
    d.ellipse((60, 110, 210, 260), fill="#ef4444", outline="#7f1d1d", width=4)
    # 2: Blue square
    d.rectangle((270, 110, 420, 260), fill="#3b82f6", outline="#1e3a8a", width=4)
    # 3: Green triangle
    d.polygon([(555, 110), (470, 260), (640, 260)], fill="#22c55e", outline="#14532d")
    # 4: Yellow rectangle (wide)
    d.rectangle((685, 145, 865, 235), fill="#eab308", outline="#713f12", width=4)
    p2 = out_dir / "mm_02_spatial_shapes.png"
    img2.save(p2)
    cases.append(
        {
            "id": "mm_02_spatial_shapes",
            "image": p2.name,
            "prompt": "List all 4 geometric shapes and their colors strictly in order from LEFT to RIGHT.",
            "expected": ["red", "circle", "blue", "square", "green", "triangle", "yellow"],
        }
    )

    # 3) Terminal Error Trace Screenshot
    img3 = Image.new("RGB", (920, 400), "#111827")
    d = ImageDraw.Draw(img3)
    d.rectangle((0, 0, 920, 42), fill="#1f2937")
    d.text((20, 10), "terminal — pytest tests/test_trellis.py", fill="#d1d5db", font=f_med)
    lines = [
        ("$ pytest tests/test_trellis.py -q", "#9ca3af"),
        ("Traceback (most recent call last):", "#f8fafc"),
        ('  File "src/ggml_trellis_decode.py", line 247, in unpack_exl3_tile', "#e5e7eb"),
        ("    assert desc_hi == 0, f'Unsupported flags={desc_hi}'", "#e5e7eb"),
        ("AssertionError: Unsupported flags=0x04 (ERR_TRELLIS_BAD_DESC)", "#f87171"),
        ("FAILED tests/test_trellis.py::test_desc_hi_guard - exit_code=1", "#ef4444"),
    ]
    y = 70
    for txt, col in lines:
        d.text((24, y), txt, fill=col, font=f_sm)
        y += 46
    p3 = out_dir / "mm_03_cuda_trace.png"
    img3.save(p3)
    cases.append(
        {
            "id": "mm_03_cuda_trace",
            "image": p3.name,
            "prompt": "From this terminal screenshot, report: (1) the Python file name and exact line number, (2) the failed function name, and (3) the error tag (ERR_...).",
            "expected": ["ggml_trellis_decode.py", "247", "unpack_exl3_tile", "ERR_TRELLIS_BAD_DESC"],
        }
    )

    # 4) Architecture Pipeline Diagram with Bottleneck
    img4 = Image.new("RGB", (960, 360), "#f8fafc")
    d = ImageDraw.Draw(img4)
    d.text((28, 22), "Inference Pipeline Latency Breakdown", fill="#0f172a", font=f_title)
    stages = [
        ("Tokenizer", "1.2 ms", "#e2e8f0", "#334155"),
        ("L1 Ingress", "0.8 ms", "#dcfce7", "#166534"),
        ("ViT (CPU)", "71400 ms", "#fee2e2", "#991b1b"),
        ("KVMem QSA", "14.5 ms", "#dbeafe", "#1e40af"),
        ("DFlash2", "8.4 ms", "#fef3c7", "#92400e"),
    ]
    x = 24
    for i, (name, lat, bg, fg) in enumerate(stages):
        d.rounded_rectangle((x, 120, x + 162, 260), radius=12, fill=bg, outline=fg, width=3)
        d.text((x + 14, 148), name, fill=fg, font=f_med)
        d.text((x + 14, 200), lat, fill=fg, font=f_med)
        if i < len(stages) - 1:
            d.line((x + 164, 190, x + 188, 190), fill="#475569", width=4)
            d.polygon([(x + 188, 190), (x + 178, 182), (x + 178, 198)], fill="#475569")
        x += 188
    p4 = out_dir / "mm_04_arch_flowchart.png"
    img4.save(p4)
    cases.append(
        {
            "id": "mm_04_arch_flowchart",
            "image": p4.name,
            "prompt": "Which stage in this pipeline diagram is the overwhelming latency bottleneck, and what is its exact latency in ms?",
            "expected": ["ViT", "CPU", "71400"],
        }
    )

    # 5) UI Defect Spotter (Overlapping header vs button)
    img5 = Image.new("RGB", (900, 380), "#1e293b")
    d = ImageDraw.Draw(img5)
    d.rectangle((20, 20, 430, 355), fill="#0f172a", outline="#22c55e", width=3)
    d.text((40, 36), "Panel A (Clean Layout)", fill="#4ade80", font=f_med)
    d.rounded_rectangle((40, 95, 220, 145), radius=8, fill="#2563eb")
    d.text((68, 110), "Run Benchmark", fill="#ffffff", font=f_sm)
    d.rounded_rectangle((40, 170, 390, 320), radius=8, fill="#1e293b", outline="#475569", width=2)
    d.text((58, 195), "Status: PASS (0 errors)", fill="#cbd5e1", font=f_sm)

    d.rectangle((470, 20, 880, 355), fill="#0f172a", outline="#ef4444", width=3)
    d.text((490, 36), "Panel B (Broken UI)", fill="#f87171", font=f_med)
    # Deliberate overlap bug on Panel B
    d.rounded_rectangle((490, 95, 700, 145), radius=8, fill="#2563eb")
    d.text((515, 110), "Run Benchmark", fill="#ffffff", font=f_sm)
    d.rounded_rectangle((560, 112, 850, 175), radius=8, fill="#dc2626", outline="#fef08a", width=2)
    d.text((580, 130), "OVERLAP_ALERT: Canvas 0%", fill="#ffffff", font=f_sm)
    p5 = out_dir / "mm_05_ui_defect.png"
    img5.save(p5)
    cases.append(
        {
            "id": "mm_05_ui_defect",
            "image": p5.name,
            "prompt": "Compare Panel A and Panel B. Which panel has a UI overlapping defect, and what red alert text is overlapping the blue button?",
            "expected": ["Panel B", "OVERLAP_ALERT", "Canvas 0%"],
        }
    )

    gt_path = out_dir / "mm_ground_truth.json"
    gt_path.write_text(json.dumps(cases, indent=2, ensure_ascii=False), encoding="utf-8")
    return cases


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    res = generate_mm_suite(args.out_dir)
    print(f"Generated {len(res)} deterministic multimodal benchmark images in {args.out_dir}")
