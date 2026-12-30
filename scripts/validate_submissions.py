#!/usr/bin/env python3
"""
Strict PR validator for KVMem-Eval community KLD/Top-1 submissions.
Zero external dependencies (Python 3.10+ stdlib only) so CI runs in <2 seconds.

Checks:
  1. JSON structure & required fields against schema/families.json
  2. Official 12-domain corpus_v2_12dom bundle SHA256 lock
  3. Exact mathematical recomputation of macro_kld, macro_top1, heldout_kld,
     heldout_top1, worst_kld, worst_top1 from all 12 domain entries
  4. Anti-tampering cross-check against raw_stdout_excerpt (when provided)
  5. Optional Markdown PR summary report comparing new submissions vs Pareto frontier
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FAMILIES_PATH = ROOT / "schema" / "families.json"
SUBMISSIONS_DIR = ROOT / "submissions"


def compute_pareto_ids(rows: list[dict], x_key: str = "disk_gb", y_key: str = "macro_kld") -> set[str]:
    pts = [(r["id"], float(r[x_key]), float(r["summary"][y_key])) for r in rows]
    pts.sort(key=lambda t: (t[1], t[2]))
    pareto = set()
    best_y = float("inf")
    for rid, _, y in pts:
        if y < best_y - 1e-9:
            pareto.add(rid)
            best_y = y
    return pareto


def validate_one(path: Path, fams: dict) -> list[str]:
    errs = []
    try:
        sub = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        return [f"{path}: invalid JSON ({e})"]

    req_top = [
        "schema_version", "id", "family", "name", "format", "quant_method",
        "url", "disk_gb", "inference_engine", "eval_engine", "anchor", "corpus",
        "summary", "domains",
    ]
    for k in req_top:
        if k not in sub:
            errs.append(f"{path}: missing required key `{k}`")
    if errs:
        return errs

    if sub["schema_version"] != "1.0":
        errs.append(f"{path}: unsupported schema_version `{sub['schema_version']}` (expected `1.0`)")

    expected_family = path.parent.name
    if sub["family"] not in fams["families"]:
        errs.append(f"{path}: unknown family `{sub['family']}`")
    elif sub["family"] != expected_family:
        errs.append(f"{path}: family `{sub['family']}` does not match folder `{expected_family}`")

    if path.stem != sub["id"]:
        errs.append(f"{path}: filename stem `{path.stem}` must match id `{sub['id']}`")

    if not re.match(r"^[a-z0-9][a-z0-9_.-]{2,64}$", str(sub["id"])):
        errs.append(f"{path}: invalid id `{sub['id']}`")

    if not re.match(r"^https://(huggingface\.co|modelscope\.cn)/.+", str(sub["url"])):
        errs.append(f"{path}: url must point to huggingface.co or modelscope.cn (`{sub['url']}`)")

    if not isinstance(sub["disk_gb"], (int, float)) or not (0.1 < sub["disk_gb"] < 200):
        errs.append(f"{path}: implausible disk_gb={sub['disk_gb']}")

    # Strict corpus lock
    corpus = sub["corpus"]
    if corpus.get("version") != "corpus_v2_12dom":
        errs.append(f"{path}: corpus.version must be `corpus_v2_12dom`")
    if corpus.get("bundle_sha256") != fams["corpus"]["bundle_sha256"]:
        errs.append(f"{path}: corpus.bundle_sha256 mismatch (must use official unmodified 12-domain corpus)")

    if not sub["anchor"].get("verified_bf16"):
        errs.append(f"{path}: anchor.verified_bf16 must be true (INT4/Q4 anchors are not accepted)")

    # 12-domain completeness & bounds
    anchor_doms = fams["corpus"]["anchor_domains"]
    held_doms = fams["corpus"]["heldout_domains"]
    all_doms = anchor_doms + held_doms
    doms = sub["domains"]
    missing = [d for d in all_doms if d not in doms]
    extra = [d for d in doms if d not in all_doms]
    if missing:
        errs.append(f"{path}: missing domains {missing}")
    if extra:
        errs.append(f"{path}: unexpected extra domains {extra}")
    if missing:
        return errs

    for d in all_doms:
        entry = doms[d]
        kld = entry.get("kld")
        t1 = entry.get("top1")
        if not isinstance(kld, (int, float)) or not (0.0 <= kld <= 10.0):
            errs.append(f"{path}: domain `{d}` has invalid kld={kld}")
        if not isinstance(t1, (int, float)) or not (0.0 < t1 <= 100.0):
            errs.append(f"{path}: domain `{d}` has invalid top1={t1}")
        # Anti-tampering cross-check against raw stdout excerpt if provided
        raw = entry.get("raw_stdout_excerpt")
        if raw:
            mk = re.search(r"Mean\s+KLD:\s*([0-9.]+)", raw)
            mt = re.search(r"Same\s+top\s+p:\s*([0-9.]+)", raw)
            if mk and abs(float(mk.group(1)) - float(kld)) > 1e-4:
                errs.append(f"{path}: domain `{d}` kld={kld} disagrees with raw_stdout_excerpt ({mk.group(1)})")
            if mt and abs(float(mt.group(1)) - float(t1)) > 0.02:
                errs.append(f"{path}: domain `{d}` top1={t1} disagrees with raw_stdout_excerpt ({mt.group(1)})")

    if errs:
        return errs

    # Exact mathematical recomputation of summary stats
    vals_k = [float(doms[d]["kld"]) for d in all_doms]
    vals_t = [float(doms[d]["top1"]) for d in all_doms]
    held_k = [float(doms[d]["kld"]) for d in held_doms]
    held_t = [float(doms[d]["top1"]) for d in held_doms]

    s = sub["summary"]
    checks = [
        ("macro_kld", sum(vals_k) / len(vals_k), 2e-4),
        ("macro_top1", sum(vals_t) / len(vals_t), 0.03),
        ("heldout_kld", sum(held_k) / len(held_k), 2e-4),
        ("heldout_top1", sum(held_t) / len(held_t), 0.03),
        ("worst_kld", max(vals_k), 1e-4),
        ("worst_top1", min(vals_t), 0.02),
    ]
    for key, exp, tol in checks:
        got = s.get(key)
        if not isinstance(got, (int, float)) or abs(got - exp) > tol:
            errs.append(f"{path}: summary.{key}={got} does not match recomputed {exp:.5f} (tol={tol})")

    # Community submissions (non-official) must include provenance file_size_bytes & header_sha256
    submitter = (sub.get("provenance") or {}).get("submitter", "")
    if submitter != "kvmem-official":
        prov = sub.get("provenance") or {}
        if not prov.get("file_size_bytes") or not prov.get("header_sha256"):
            errs.append(f"{path}: community submissions must include provenance.file_size_bytes and provenance.header_sha256 (auto-filled by scripts/eval_kld_submit.py)")
        if not any(doms[d].get("raw_stdout_excerpt") for d in all_doms):
            errs.append(f"{path}: community submissions must include raw_stdout_excerpt in domains for auditability")

    return errs


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate all KVMem-Eval submission JSON files.")
    parser.add_argument("--files", nargs="*", help="Optional subset of changed submission files to highlight in PR summary")
    parser.add_argument("--pr-comment-out", default=None, help="Optional path to write Markdown PR summary report")
    args = parser.parse_args()

    fams = json.loads(FAMILIES_PATH.read_text(encoding="utf-8"))
    all_errors = []
    by_family: dict[str, list[dict]] = {}
    seen_ids: set[str] = set()

    for fam in fams["families"]:
        fdir = SUBMISSIONS_DIR / fam
        if not fdir.exists():
            continue
        rows = []
        for fp in sorted(fdir.glob("*.json")):
            errs = validate_one(fp, fams)
            all_errors.extend(errs)
            if not errs:
                sub = json.loads(fp.read_text(encoding="utf-8"))
                if sub["id"] in seen_ids:
                    all_errors.append(f"{fp}: duplicate id `{sub['id']}`")
                seen_ids.add(sub["id"])
                rows.append(sub)
        by_family[fam] = rows

    if all_errors:
        print(f"[FAIL] Found {len(all_errors)} validation error(s):", file=sys.stderr)
        for e in all_errors:
            print(f"  - {e}", file=sys.stderr)
        sys.exit(1)

    total = sum(len(v) for v in by_family.values())
    print(f"[PASS] Validated {total} submissions across {len(by_family)} families with 0 errors.")

    if args.pr_comment_out:
        changed = set(Path(f).resolve() for f in (args.files or []))
        lines = [
            "### KVMem-Eval Automated Submission Verification: PASSED",
            "",
            f"- Validated **{total}** total submissions against `corpus_v2_12dom` (`{fams['corpus']['bundle_sha256'][:12]}...`).",
            "- All 12-domain mathematical invariants (`macro_kld`, `heldout_kld`, `worst_kld`, `top1`) verified.",
            "",
        ]
        for fam, rows in by_family.items():
            pareto = compute_pareto_ids(rows)
            fam_changed = [r for r in rows if (SUBMISSIONS_DIR / fam / f"{r['id']}.json").resolve() in changed]
            show = fam_changed if changed else sorted(rows, key=lambda r: r["summary"]["macro_kld"])[:5]
            if not show:
                continue
            lines.append(f"#### {fam} ({'New/Updated' if changed else 'Top 5'})")
            lines.append("| Model | Quant Method | Disk (GB) | 12-Dom KLD (↓) | Top-1 % (↑) | Max KLD (↓) | Pareto |")
            lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | :---: |")
            for r in show:
                s = r["summary"]
                p_mark = "Pareto Optimal" if r["id"] in pareto else "—"
                lines.append(
                    f"| `{r['name']}` | {r['quant_method']} | {r['disk_gb']:.2f} | "
                    f"`{s['macro_kld']:.5f}` | {s['macro_top1']:.2f}% | `{s['worst_kld']:.5f}` | {p_mark} |"
                )
            lines.append("")
        Path(args.pr_comment_out).write_text("\n".join(lines), encoding="utf-8")
        print(f"[OK] Wrote PR summary -> {args.pr_comment_out}")


if __name__ == "__main__":
    main()
