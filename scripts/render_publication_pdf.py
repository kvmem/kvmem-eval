#!/usr/bin/env python3
"""Render KVMem-Eval Markdown Report with embedded high-DPI figures into a crisp publication-grade PDF via Chrome Headless."""

from __future__ import annotations

import argparse
import base64
import html
import re
import subprocess
import tempfile
from pathlib import Path

CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

CSS = """
@page {
  size: A4;
  margin: 11mm 12mm 13mm 12mm;
  @bottom-right {
    content: "KVMem-Eval v2.2 第三方量化与跨模型对比评测报告  |  第 " counter(page) " 页";
    font-size: 8.2pt;
    color: #64748b;
  }
}
* { box-sizing: border-box; }
body {
  font-family: "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", -apple-system, sans-serif;
  font-size: 9.6pt;
  line-height: 1.62;
  color: #1e293b;
  margin: 0;
  padding: 0;
}
.cover-banner {
  background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 60%, #0369a1 100%);
  color: #ffffff;
  padding: 13px 18px 11px 18px;
  border-radius: 9px;
  margin-bottom: 10px;
}
.cover-banner h1 {
  margin: 0 0 5px 0;
  font-size: 16.5pt;
  font-weight: 700;
  letter-spacing: 0.2px;
  color: #ffffff;
  border: none;
  padding: 0;
}
.cover-banner .subtitle {
  font-size: 9.2pt;
  color: #bae6fd;
  margin-bottom: 6px;
}
.cover-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 8px;
}
.meta-pill {
  background: rgba(255,255,255,0.14);
  border: 1px solid rgba(255,255,255,0.25);
  border-radius: 999px;
  padding: 3px 10px;
  font-size: 8.3pt;
  color: #f8fafc;
}
h1 {
  font-size: 16pt;
  color: #0f172a;
  border-bottom: 2.5px solid #0284c7;
  padding-bottom: 5px;
  margin: 18px 0 10px 0;
}
h2 {
  font-size: 12.6pt;
  color: #0f172a;
  border-left: 4px solid #0284c7;
  padding-left: 9px;
  margin: 18px 0 8px 0;
  page-break-after: avoid;
}
h3 {
  font-size: 10.6pt;
  color: #0369a1;
  margin: 12px 0 6px 0;
  page-break-after: avoid;
}
p { margin: 5px 0 7px 0; text-align: justify; }
ul, ol { margin: 4px 0 8px 0; padding-left: 20px; }
li { margin: 3px 0; }
blockquote {
  background: #f0f9ff;
  border-left: 4px solid #0284c7;
  padding: 8px 12px;
  margin: 10px 0;
  border-radius: 0 6px 6px 0;
  color: #0c4a6e;
  page-break-inside: avoid;
}
code {
  font-family: "SF Mono", "Menlo", "Monaco", monospace;
  font-size: 8.4pt;
  background: #f1f5f9;
  color: #0369a1;
  padding: 1px 4px;
  border-radius: 3px;
}
pre {
  background: #0f172a;
  color: #e2e8f0;
  padding: 9px 12px;
  border-radius: 6px;
  font-size: 8.0pt;
  line-height: 1.45;
  overflow-x: auto;
  page-break-inside: avoid;
}
pre code {
  background: transparent;
  color: inherit;
  padding: 0;
}
table {
  width: 100%;
  border-collapse: collapse;
  margin: 6px 0 9px 0;
  font-size: 7.4pt;
  line-height: 1.38;
  page-break-inside: auto;
}
thead { display: table-header-group; }
tr { page-break-inside: avoid; }
th {
  background: #0f172a;
  color: #ffffff;
  font-weight: 600;
  padding: 4.5px 5px;
  border: 1px solid #334155;
  text-align: center;
}
td {
  padding: 3.8px 5px;
  border: 1px solid #cbd5e1;
  text-align: center;
  vertical-align: middle;
}
td:first-child, th:first-child { text-align: left; }
tbody tr:nth-child(even) { background: #f8fafc; }
.figure-box {
  margin: 10px 0 14px 0;
  padding: 8px;
  border: 1px solid #e2e8f0;
  border-radius: 8px;
  background: #ffffff;
  text-align: center;
  page-break-inside: avoid;
}
.figure-box img {
  max-width: 100%;
  max-height: 235mm;
  height: auto;
  border-radius: 4px;
}
.figure-cap {
  font-size: 8.4pt;
  color: #475569;
  margin-top: 5px;
  font-weight: 500;
}
.page-break { page-break-before: always; }
"""


def _inline(text: str) -> str:
    tokens = re.split(r"(`[^`]+`|\*\*[^*]+\*\*|\[[^\]]+\]\([^)]+\))", text)
    out = []
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("`") and tok.endswith("`"):
            out.append(f"<code>{html.escape(tok[1:-1])}</code>")
        elif tok.startswith("**") and tok.endswith("**"):
            inner = re.sub(r"`([^`]+)`", lambda m: f"<code>{html.escape(m.group(1))}</code>", html.escape(tok[2:-2]))
            out.append(f"<strong>{inner}</strong>")
        else:
            m = re.fullmatch(r"\[([^\]]+)\]\(([^)]+)\)", tok)
            if m:
                out.append(f'<a href="{html.escape(m.group(2), quote=True)}">{html.escape(m.group(1))}</a>')
            else:
                out.append(html.escape(tok))
    return "".join(out)


def _embed_img(src: str, base_dir: Path) -> str:
    p = Path(src)
    if not p.is_absolute():
        p = (base_dir / src).resolve()
    if p.exists():
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        ext = p.suffix.lower().lstrip(".") or "png"
        if ext == "jpg":
            ext = "jpeg"
        return f"data:image/{ext};base64,{b64}"
    return src


def md_to_html(md_text: str, base_dir: Path) -> str:
    lines = md_text.splitlines()
    body: list[str] = []
    i = 0
    in_code = False
    code_buf: list[str] = []
    first_h1 = True

    while i < len(lines):
        line = lines[i]
        if line.strip().startswith("```"):
            if not in_code:
                in_code = True
                code_buf = []
            else:
                in_code = False
                body.append(f"<pre><code>{html.escape(chr(10).join(code_buf))}</code></pre>")
            i += 1
            continue
        if in_code:
            code_buf.append(line)
            i += 1
            continue

        stripped = line.strip()
        if not stripped:
            i += 1
            continue
        if stripped == "---":
            body.append('<hr style="border:none;border-top:1px solid #cbd5e1;margin:12px 0;">')
            i += 1
            continue
        if stripped == "<!-- PAGEBREAK -->":
            body.append('<div class="page-break"></div>')
            i += 1
            continue

        # Image on its own line
        img_m = re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", stripped)
        if img_m:
            alt, src = img_m.group(1), img_m.group(2)
            data_uri = _embed_img(src, base_dir)
            body.append(
                f'<div class="figure-box"><img src="{data_uri}" alt="{html.escape(alt)}">'
                f'<div class="figure-cap">{html.escape(alt)}</div></div>'
            )
            i += 1
            continue

        # Table block
        if stripped.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            if rows:
                th = "".join(f"<th>{_inline(c)}</th>" for c in rows[0])
                trs = []
                for row in rows[1:]:
                    tds = "".join(f"<td>{_inline(c)}</td>" for c in row)
                    trs.append(f"<tr>{tds}</tr>")
                body.append(f"<table><thead><tr>{th}</tr></thead><tbody>{''.join(trs)}</tbody></table>")
            continue

        # Blockquote
        if stripped.startswith(">"):
            q_lines = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            body.append(f"<blockquote>{'<br>'.join(_inline(q) for q in q_lines)}</blockquote>")
            continue

        # Lists
        if re.match(r"^[-*]\s+", stripped):
            items = []
            while i < len(lines) and re.match(r"^\s*[-*]\s+", lines[i]):
                items.append(re.sub(r"^\s*[-*]\s+", "", lines[i]))
                i += 1
            body.append("<ul>" + "".join(f"<li>{_inline(it)}</li>" for it in items) + "</ul>")
            continue
        if re.match(r"^\d+\.\s+", stripped):
            items = []
            while i < len(lines) and re.match(r"^\s*\d+\.\s+", lines[i]):
                items.append(re.sub(r"^\s*\d+\.\s+", "", lines[i]))
                i += 1
            body.append("<ol>" + "".join(f"<li>{_inline(it)}</li>" for it in items) + "</ol>")
            continue

        # Headings
        if stripped.startswith("# ") and first_h1:
            first_h1 = False
            title = stripped[2:].strip()
            body.append(
                f'<div class="cover-banner"><h1>{html.escape(title)}</h1>'
                f'<div class="subtitle">基于 KVMem-Eval v2.0 第三方反过拟合 12 域审计体系 · 严格锁定 KVMem 32K/4K 预算 · NVIDIA A100 实测</div>'
                f'<div class="cover-meta">'
                f'<span class="meta-pill">Layer 1: 12域真实语料 KLD / Top-1 / COG</span>'
                f'<span class="meta-pill">Layer 2: RULER / NoLiMa / IFEval / GPQA / AIME / MATH / HE+</span>'
                f'<span class="meta-pill">Layer 3: C1–C8 真实 Chrome CDP 视觉/代码验收</span>'
                f'<span class="meta-pill">Layer 4: 16GB 显存红线 & 64K 吞吐帕累托</span>'
                f"</div></div>"
            )
            i += 1
            continue
        if stripped.startswith("### "):
            body.append(f"<h3>{_inline(stripped[4:])}</h3>")
        elif stripped.startswith("## "):
            body.append(f"<h2>{_inline(stripped[3:])}</h2>")
        elif stripped.startswith("# "):
            body.append(f"<h1>{_inline(stripped[2:])}</h1>")
        else:
            body.append(f"<p>{_inline(stripped)}</p>")
        i += 1

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>KVMem-Eval v2.0 评测报告</title>
<style>{CSS}</style>
</head>
<body>
{''.join(body)}
</body>
</html>"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source_md", type=Path)
    ap.add_argument("target_pdf", type=Path)
    args = ap.parse_args()

    html_str = md_to_html(args.source_md.read_text(encoding="utf-8"), args.source_md.parent)
    with tempfile.NamedTemporaryFile(suffix=".html", delete=False, mode="w", encoding="utf-8") as tf:
        tf.write(html_str)
        html_path = Path(tf.name)

    try:
        cmd = [
            CHROME_BIN,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--print-to-pdf-no-header",
            f"--print-to-pdf={args.target_pdf.resolve()}",
            f"file://{html_path.resolve()}",
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(f"Exported publication PDF ({args.target_pdf.stat().st_size / 1024:.1f} KiB) -> {args.target_pdf}")
    finally:
        html_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
