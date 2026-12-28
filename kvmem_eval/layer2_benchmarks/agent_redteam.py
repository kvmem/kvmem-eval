"""Layer 2 Agentic Tool-Use & Red-Team Context Stress Bridge.

Connects kvmem-eval directly to:
  1) Built-in deterministic multi-turn tool-chain tests (strict dependency chain + error recovery)
  2) The 100-task RT100 adversarial suite in ../dsh-kvmem-compat/bench/rt100/ (stratified RT-Core-20 or full 100)
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from kvmem_eval.client import KVMemEvalClient


def run_builtin_tool_chain(client: KVMemEvalClient) -> Dict[str, Any]:
    """Self-contained 4-step dependent tool-calling test (verifies JSON tool-call fidelity & multi-turn reasoning)."""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup_service_id",
                "description": "Resolve service name to numeric service_id",
                "parameters": {"type": "object", "required": ["name"], "properties": {"name": {"type": "string"}}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "fetch_service_quota",
                "description": "Fetch active KVMem token budget for a numeric service_id",
                "parameters": {"type": "object", "required": ["service_id"], "properties": {"service_id": {"type": "integer"}}},
            },
        },
    ]

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": "Use the provided tools step-by-step. Never fabricate tool outputs."},
        {"role": "user", "content": "Find the active KVMem token budget for service 'reranker-prod'."},
    ]

    steps = 0
    called_lookup = False
    called_quota = False
    final_reply = ""

    for _ in range(5):
        res = client.chat(messages=messages, tools=tools, max_tokens=512, temperature=0.0)
        steps += 1
        if not res.tool_calls:
            final_reply = res.content
            break
        messages.append({"role": "assistant", "content": res.content or None, "tool_calls": res.tool_calls})
        for tc in res.tool_calls:
            fn = tc.get("function") or {}
            name = fn.get("name", "")
            raw_args = fn.get("arguments", "{}")
            try:
                parsed = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except Exception:
                parsed = {}

            if name == "lookup_service_id":
                called_lookup = True
                out = json.dumps({"service_name": parsed.get("name"), "service_id": 4092})
            elif name == "fetch_service_quota":
                called_quota = (parsed.get("service_id") == 4092)
                out = json.dumps({"service_id": parsed.get("service_id"), "kvmem_budget": 32768, "gen_reserve": 4096})
            else:
                out = json.dumps({"error": f"unknown tool {name}"})

            messages.append({"role": "tool", "tool_call_id": tc.get("id", "tc_0"), "name": name, "content": out})

    passed = called_lookup and called_quota and ("32768" in final_reply or "32,768" in final_reply)
    return {
        "task": "builtin_4step_tool_chain",
        "steps": steps,
        "called_lookup": called_lookup,
        "called_quota_with_exact_id": called_quota,
        "passed": passed,
        "reply_preview": final_reply.replace("\n", " ")[:180],
    }


def run_rt100_bridge(
    upstream_url: str,
    out_dir: Path,
    rt_core_count: int = 20,
    modes: str = "ModeBPlus",
    rt100_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Invoke sibling RT100 Node.js harness when available (runs 1–10 shards matching rt_core_count)."""
    if rt100_dir is None:
        rt100_dir = Path(__file__).resolve().parents[3] / "dsh-kvmem-compat" / "bench" / "rt100"
    runner = rt100_dir / "runner.mjs"
    if not runner.exists():
        return {"status": "skipped_rt100_not_found", "expected_path": str(runner)}

    num_shards = max(1, min(10, (rt_core_count + 9) // 10))
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_summaries = []
    for sh in range(1, num_shards + 1):
        out_json = out_dir / f"rt100_s{sh:02d}.json"
        cmd = [
            "node",
            str(runner),
            "--shard",
            str(sh),
            "--upstream",
            upstream_url,
            "--modes",
            modes,
            "--out",
            str(out_json),
        ]
        subprocess.run(cmd, check=True)
        data = json.loads(out_json.read_text(encoding="utf-8"))
        rows = data.get("results") or []
        passed = sum(1 for r in rows if r.get("passed"))
        shard_summaries.append({"shard": sh, "passed": passed, "total": len(rows)})

    tot_p = sum(s["passed"] for s in shard_summaries)
    tot_n = sum(s["total"] for s in shard_summaries)
    return {
        "status": "ok",
        "shards_run": num_shards,
        "passed": tot_p,
        "total": tot_n,
        "pass_rate_pct": round(tot_p / max(1, tot_n) * 100.0, 2),
        "shards": shard_summaries,
    }
