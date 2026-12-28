#!/usr/bin/env bash
set -euo pipefail

REPO_OWNER="kvmem"
REPO_NAME="kvmem-eval"
BRANCH="gh-pages"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EVAL_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ARCH_SRC="${EVAL_DIR}/docs/KVMem_Eval_评测体系架构图_V2.html"
if [ ! -f "${ARCH_SRC}" ]; then
  ARCH_SRC="${EVAL_DIR}/../KVMem_Eval_评测体系架构图_V2.html"
fi
PDF_SRC="${EVAL_DIR}/KVMem_Eval_跨模型与量化对比评测报告_V2.pdf"
HTML_SRC="${EVAL_DIR}/KVMem_Eval_Interactive_Leaderboard.html"

echo "[1/5] Rebuilding interactive leaderboard HTML..."
python3 "${SCRIPT_DIR}/build_interactive_html.py"

STAGE="$(mktemp -d /tmp/kvmem_gh_pages_XXXXXX)"
trap 'rm -rf "${STAGE}"' EXIT

echo "[2/5] Staging static site into ${STAGE}..."
cp "${HTML_SRC}" "${STAGE}/index.html"
cp "${PDF_SRC}" "${STAGE}/KVMem_Eval_Report_V2.pdf"
touch "${STAGE}/.nojekyll"

# Build responsive web-friendly arch.html from the 1920x1100 poster HTML
python3 - "${ARCH_SRC}" "${STAGE}/arch.html" <<'PY'
import sys
from pathlib import Path

src = Path(sys.argv[1]).read_text(encoding="utf-8")
dst = Path(sys.argv[2])

inject_css = """
  html, body { margin: 0; padding: 0; background: #f8fafc; overflow: auto !important; }
  .web-nav {
    position: sticky; top: 0; z-index: 99; width: 100%;
    background: #0f172a; color: #f8fafc; padding: 10px 24px;
    display: flex; align-items: center; justify-content: space-between; gap: 12px;
    font-family: "PingFang SC", -apple-system, sans-serif; font-size: 13px;
    box-shadow: 0 4px 12px rgba(15,23,42,0.16);
  }
  .web-nav a {
    color: #fff; text-decoration: none; font-weight: 700;
    background: rgba(255,255,255,0.14); border: 1px solid rgba(255,255,255,0.28);
    padding: 5px 12px; border-radius: 8px;
  }
  .web-nav a.primary { background: #38bdf8; color: #0f172a; border-color: #7dd3fc; }
  .web-nav a:hover { opacity: 0.9; }
  .poster-outer { display: flex; justify-content: center; padding: 14px 16px 32px; overflow-x: auto; }
  .poster-canvas {
    width: 1920px; min-height: 1100px; padding: 28px 42px; background: #f8fafc;
    transform-origin: top center;
  }
"""

nav_html = """<div class="web-nav">
  <div><b>KVMem-Eval</b> · 评测体系全景架构图</div>
  <div style="display:flex;gap:10px;align-items:center;">
    <a class="primary" href="./index.html">← 返回交互式帕累托看板</a>
    <a href="./KVMem_Eval_Report_V2.pdf" target="_blank" rel="noopener">📄 下载完整 PDF 报告</a>
    <a href="https://github.com/kvmem/kvmem-eval" target="_blank" rel="noopener">⭐ GitHub: kvmem/kvmem-eval</a>
  </div>
</div>
<div class="poster-outer"><div class="poster-canvas" id="poster-canvas">"""

fit_js = """</div></div>
<script>
(function fitPoster() {
  function resize() {
    var el = document.getElementById("poster-canvas");
    if (!el) return;
    var avail = Math.max(360, window.innerWidth - 32);
    var scale = Math.min(1, avail / 1920);
    el.style.transform = scale < 1 ? ("scale(" + scale.toFixed(4) + ")") : "none";
    el.parentElement.style.height = Math.ceil(1120 * scale + 36) + "px";
  }
  window.addEventListener("resize", resize);
  resize();
})();
</script>
</body>"""

out = src.replace("width: 1920px;\n    height: 1100px;", "width: 100%;\n    min-height: 100vh;")
out = out.replace("padding: 28px 42px;\n    overflow: hidden;", "padding: 0;\n    overflow: auto;")
out = out.replace("</style>", inject_css + "\n</style>", 1)
out = out.replace("<body>", "<body>\n" + nav_html, 1)
out = out.replace("</body>", fit_js, 1)
dst.write_text(out, encoding="utf-8")
print(f"Prepared responsive arch.html ({dst.stat().st_size / 1024:.1f} KiB)")
PY

ls -lh "${STAGE}"

echo "[3/5] Committing to orphan branch '${BRANCH}'..."
cd "${STAGE}"
git init -q -b "${BRANCH}"
git config user.name "Colawz"
git config user.email "Colawz@users.noreply.github.com"
git add .
git commit -q -m "deploy: update KVMem-Eval interactive leaderboard, arch diagram, and PDF report"

echo "[4/5] Pushing '${BRANCH}' to github.com/${REPO_OWNER}/${REPO_NAME} (leaving main untouched)..."
GH_TOKEN="$(gh auth token)"
git remote add origin "https://x-access-token:${GH_TOKEN}@github.com/${REPO_OWNER}/${REPO_NAME}.git"
git -c http.version=HTTP/1.1 -c http.postBuffer=524288000 push --force origin "${BRANCH}:${BRANCH}"

echo "[5/5] Ensuring GitHub Pages is enabled on branch '${BRANCH}' (/ root)..."
if gh api "repos/${REPO_OWNER}/${REPO_NAME}/pages" >/dev/null 2>&1; then
  gh api -X PUT "repos/${REPO_OWNER}/${REPO_NAME}/pages" \
    -f "source[branch]=${BRANCH}" -f "source[path]=/" >/dev/null || true
else
  gh api -X POST "repos/${REPO_OWNER}/${REPO_NAME}/pages" \
    -f "source[branch]=${BRANCH}" -f "source[path]=/" >/dev/null
fi

gh api "repos/${REPO_OWNER}/${REPO_NAME}/pages" --jq '{html_url, status, source}'
echo "DONE!"
