"""Sandboxed 20-edge-case hidden unit test harness for Golden Canary C6 (`KVMemPageCache`)."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict

HIDDEN_TESTS_CODE = r'''
import math

passed = 0
failed = []

def check(name, fn):
    global passed
    try:
        fn()
        passed += 1
    except Exception as e:
        failed.append(f"{name}: {type(e).__name__}: {e}")

# 1. Basic put + get + stats
def t01():
    c = KVMemPageCache(capacity=3)
    assert c.put("p1", 1, now=0.0) == []
    assert c.get("p1", now=1.0) is True
    assert c.get("missing", now=1.0) is False
    st = c.stats(now=1.0)
    assert st["count"] == 1 and st["used_size"] == 1 and st["capacity"] == 3
check("t01_basic", t01)

# 2. Capacity eviction by lowest score
def t02():
    c = KVMemPageCache(capacity=2, decay_lambda=0.5)
    c.put("a", 1, now=0.0)
    c.put("b", 1, now=0.0)
    c.get("a", now=0.0)  # a score=2, b score=1
    ev = c.put("c", 1, now=0.0)
    assert ev == ["b"], f"expected ['b'], got {ev}"
check("t02_evict_lowest_score", t02)

# 3. LRFU decay prefers recent item over stale high-frequency item
def t03():
    c = KVMemPageCache(capacity=2, decay_lambda=0.5)
    c.put("old", 1, now=0.0)
    c.get("old", now=0.0)  # score=2 at t=0 -> at t=10 effective=2*2^-10 << 1
    c.put("new", 1, now=10.0)  # score=1 at t=10
    ev = c.put("c", 1, now=10.0)
    assert ev == ["old"], f"expected ['old'], got {ev}"
check("t03_lrfu_decay", t03)

# 4. Pinned page protected from eviction
def t04():
    c = KVMemPageCache(capacity=2, decay_lambda=0.5)
    c.put("pin1", 1, pinned=True, now=0.0)
    c.put("norm", 1, pinned=False, now=10.0)
    c.get("norm", now=10.0)
    ev = c.put("c", 1, now=10.0)
    assert ev == ["norm"]
    assert c.get("pin1", now=10.0) is True
check("t04_pin_protection", t04)

# 5. pin() and unpin() dynamic transitions + KeyError on missing
def t05():
    c = KVMemPageCache(capacity=2)
    c.put("p1", 1, now=0.0)
    c.pin("p1")
    c.put("p2", 1, now=5.0)
    c.unpin("p1")
    ev = c.put("p3", 1, now=5.0)
    assert ev == ["p1"]
    try:
        c.pin("nope")
        assert False
    except KeyError:
        pass
check("t05_pin_unpin_keyerror", t05)

# 6. Sink limit protects first sink_limit inserted resident pages
def t06():
    c = KVMemPageCache(capacity=3, decay_lambda=0.5, sink_limit=1)
    c.put("sink0", 1, now=0.0)
    c.put("mid", 1, now=10.0)
    c.put("hot", 1, now=10.0)
    c.get("hot", now=10.0)
    ev = c.put("new", 1, now=10.0)
    assert ev == ["mid"], f"sink0 must be protected, got {ev}"
    assert c.get("sink0", now=10.0) is True
check("t06_sink_protection", t06)

# 7. Multi-unit size eviction (evict 2 pages to fit size=2)
def t07():
    c = KVMemPageCache(capacity=3)
    c.put("a", 1, now=0.0)
    c.put("b", 1, now=1.0)
    c.put("c", 1, now=2.0)
    ev = c.put("big", 2, now=2.0)
    assert ev == ["a", "b"], f"got {ev}"
    assert c.stats(now=2.0)["used_size"] == 3
check("t07_multi_evict", t07)

# 8. Atomic rollback on oversize put (> capacity)
def t08():
    c = KVMemPageCache(capacity=3)
    c.put("a", 2, now=0.0)
    try:
        c.put("huge", 4, now=1.0)
        assert False, "must raise MemoryError"
    except MemoryError:
        pass
    assert c.stats(now=1.0)["resident_ids"] == ["a"]
check("t08_atomic_oversize", t08)

# 9. Atomic rollback when pinned pages prevent fitting new page
def t09():
    c = KVMemPageCache(capacity=3)
    c.put("p1", 2, pinned=True, now=0.0)
    c.put("norm", 1, now=0.0)
    try:
        c.put("need2", 2, now=1.0)
        assert False, "must raise MemoryError"
    except MemoryError:
        pass
    st = c.stats(now=1.0)
    assert set(st["resident_ids"]) == {"p1", "norm"}, f"rollback failed: {st}"
check("t09_atomic_pinned_rollback", t09)

# 10. TTL expiration on get()
def t10():
    c = KVMemPageCache(capacity=3)
    c.put("temp", 1, ttl=5.0, now=10.0)
    assert c.get("temp", now=14.9) is True
    assert c.get("temp", now=15.0) is False
check("t10_ttl_get", t10)

# 11. TTL expiration frees space before eviction on put()
def t11():
    c = KVMemPageCache(capacity=2)
    c.put("exp", 1, ttl=2.0, now=0.0)
    c.put("keep", 1, now=0.0)
    ev = c.put("fresh", 1, now=3.0)
    assert "keep" not in ev
    assert set(c.stats(now=3.0)["resident_ids"]) == {"keep", "fresh"}
check("t11_ttl_frees_capacity", t11)

# 12. Update-in-place refreshes score & resizes cleanly
def t12():
    c = KVMemPageCache(capacity=4)
    c.put("a", 1, now=0.0)
    c.put("b", 2, now=0.0)
    ev = c.put("a", 3, now=1.0)  # now need 3+2=5 > 4 -> evict b
    assert ev == ["b"]
    assert c.stats(now=1.0)["used_size"] == 3
check("t12_update_resize", t12)

# 13. Tie-break by oldest last_ts then insert_order
def t13():
    c = KVMemPageCache(capacity=2, decay_lambda=1.0)
    c.put("first", 1, now=1.0)
    c.put("second", 1, now=1.0)
    ev = c.put("third", 1, now=1.0)
    assert ev == ["first"], f"tie-break expected first, got {ev}"
check("t13_tiebreak_insert_order", t13)

# 14. Pinned page does NOT expire via unpinned purge
def t14():
    c = KVMemPageCache(capacity=2)
    c.put("pin_ttl", 1, pinned=True, ttl=1.0, now=0.0)
    assert c.get("pin_ttl", now=10.0) is True
check("t14_pinned_no_ttl_purge", t14)

# 15. Decay lambda = 1.0 behaves as pure LFU
def t15():
    c = KVMemPageCache(capacity=2, decay_lambda=1.0)
    c.put("freq", 1, now=0.0)
    c.get("freq", now=1.0)
    c.get("freq", now=2.0)  # score=3
    c.put("recent", 1, now=100.0)  # score=1
    ev = c.put("x", 1, now=100.0)
    assert ev == ["recent"]
check("t15_pure_lfu", t15)

# 16. Very small decay behaves as pure LRU
def t16():
    c = KVMemPageCache(capacity=2, decay_lambda=0.01)
    c.put("old_hot", 1, now=0.0)
    for _ in range(5):
        c.get("old_hot", now=0.0)
    c.put("recent", 1, now=5.0)
    ev = c.put("x", 1, now=5.0)
    assert ev == ["old_hot"]
check("t16_pure_lru", t16)

# 17. stats() counts pinned accurately including sink pages
def t17():
    c = KVMemPageCache(capacity=4, sink_limit=1)
    c.put("s0", 1, now=0.0)
    c.put("p1", 1, pinned=True, now=0.0)
    c.put("n1", 1, now=0.0)
    st = c.stats(now=0.0)
    assert st["count"] == 3 and st["pinned_count"] >= 1
check("t17_stats_pinned", t17)

# 18. Exact capacity fill without unnecessary eviction
def t18():
    c = KVMemPageCache(capacity=5)
    assert c.put("a", 2, now=0.0) == []
    assert c.put("b", 3, now=0.0) == []
    assert c.stats(now=0.0)["used_size"] == 5
check("t18_exact_capacity", t18)

# 19. Update-in-place atomic rollback if oversized
def t19():
    c = KVMemPageCache(capacity=3)
    c.put("pin", 2, pinned=True, now=0.0)
    c.put("a", 1, now=0.0)
    try:
        c.put("a", 2, now=1.0)  # pin(2)+a(2)=4 > 3
        assert False, "must raise MemoryError"
    except MemoryError:
        pass
    assert c.stats(now=1.0)["used_size"] == 3
check("t19_update_rollback", t19)

# 20. Stress 200 operations maintaining invariant used_size <= capacity
def t20():
    c = KVMemPageCache(capacity=16, decay_lambda=0.8, sink_limit=2)
    for i in range(200):
        c.put(f"pg_{i % 35}", size=(i % 3) + 1, now=float(i) * 0.5)
        if i % 4 == 0:
            c.get(f"pg_{(i // 2) % 35}", now=float(i) * 0.5)
        st = c.stats(now=float(i) * 0.5)
        assert st["used_size"] <= 16
check("t20_stress_invariant", t20)

import json
print(json.dumps({"passed": passed, "total": 20, "failed": failed}))
'''


def extract_python_block(reply: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n([\s\S]*?)```", reply, re.IGNORECASE)
    return blocks[-1] if blocks else reply


def verify_c6_solution(reply: str, timeout_sec: float = 10.0) -> Dict[str, Any]:
    code = extract_python_block(reply)
    full = f"{code}\n\n{HIDDEN_TESTS_CODE}\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=True, encoding="utf-8") as tf:
        tf.write(full)
        tf.flush()
        try:
            proc = subprocess.run([sys.executable, tf.name], capture_output=True, text=True, timeout=timeout_sec)
            if proc.returncode != 0:
                return {"passed": 0, "total": 20, "score_pct": 0.0, "error": (proc.stderr or proc.stdout)[-400:]}
            last_line = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()][-1]
            res = json.loads(last_line)
            res["score_pct"] = round(res["passed"] / max(1, res["total"]) * 100.0, 2)
            return res
        except Exception as exc:
            return {"passed": 0, "total": 20, "score_pct": 0.0, "error": str(exc)}
