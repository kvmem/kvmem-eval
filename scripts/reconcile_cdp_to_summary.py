#!/usr/bin/env python3
"""Reconcile real Chrome CDP verification results (`*_cdp.json`) back into each run's `summary.json`.

Fixes the stale `passed: True` artifact left behind when `run_canaries.py` ran headless (`--no-cdp`)
on GPU servers before local Chrome CDP verification completed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HTML_CIDS = (
    "C1_konbini_3d",
    "C2_kerr_blackhole",
    "C3_hexagon_physics",
    "C4_trading_terminal",
    "C5_pelican_svg",
)


def reconcile_dir(runs_root: Path) -> int:
    updated = 0
    if not runs_root.exists():
        return 0
    for mdir in sorted(runs_root.iterdir()):
        sf = mdir / "summary.json"
        if not sf.exists():
            continue
        data = json.loads(sf.read_text(encoding="utf-8"))
        l3 = data.get("layer3")
        if not isinstance(l3, dict) or not isinstance(l3.get("canaries"), dict):
            continue
        canaries = l3["canaries"]
        changed = False
        if "C4_kvmem_qsa_sim" in canaries and (mdir / "layer3_canaries" / "C4_trading_terminal_cdp.json").exists():
            del canaries["C4_kvmem_qsa_sim"]
            changed = True
        for cid in HTML_CIDS:
            cdp_file = mdir / "layer3_canaries" / f"{cid}_cdp.json"
            if cid not in canaries:
                if cdp_file.exists():
                    canaries[cid] = {"title": cid, "kind": "html_dashboard_sim"}
                    changed = True
                else:
                    continue
            if cdp_file.exists():
                cdp = json.loads(cdp_file.read_text(encoding="utf-8"))
                real_passed = bool(cdp.get("passed"))
                if canaries[cid].get("passed") != real_passed or "cdp" not in canaries[cid]:
                    canaries[cid]["passed"] = real_passed
                    canaries[cid]["cdp_status"] = "verified"
                    canaries[cid]["cdp"] = {
                        "passed": real_passed,
                        "console_errors": len(cdp.get("consoleErrors") or cdp.get("console_errors") or []),
                        "page_errors": len(cdp.get("pageErrors") or cdp.get("page_errors") or []),
                    }
                    changed = True
            elif canaries[cid].get("cdp_status") != "verified":
                if canaries[cid].get("passed") is not None:
                    canaries[cid]["passed"] = None
                    canaries[cid]["cdp_status"] = "pending_cdp"
                    changed = True

        passed_all = sum(1 for v in canaries.values() if v.get("passed") is True)
        pending_cdp = sum(1 for v in canaries.values() if v.get("cdp_status") == "pending_cdp")
        evaluated = sum(
            1 for v in canaries.values() if v.get("status") != "skipped" and v.get("cdp_status") != "pending_cdp"
        )
        new_rate = round(passed_all / max(1, evaluated) * 100.0, 2) if evaluated else None
        if (
            changed
            or l3.get("passed") != passed_all
            or l3.get("evaluated") != evaluated
            or l3.get("pass_rate_pct") != new_rate
        ):
            l3["passed"] = passed_all
            l3["evaluated"] = evaluated
            l3["pending_cdp"] = pending_cdp
            l3["pass_rate_pct"] = new_rate
            sf.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
            updated += 1
            print(f"[reconciled] {mdir.name}: layer3 passed={passed_all}/{evaluated} ({new_rate}%), pending_cdp={pending_cdp}")
    return updated


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else (repo / "runs_a100")
    n = reconcile_dir(target)
    print(f"Reconciled {n} summary.json files under {target}.")


if __name__ == "__main__":
    main()
