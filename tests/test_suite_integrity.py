"""Comprehensive local integrity & math unit tests for kvmem-eval (zero GPU / zero network required)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kvmem_eval.client import extract_cache_hit_tokens
from kvmem_eval.layer1_fidelity.corpus_builder import build_corpus
from kvmem_eval.layer1_fidelity.eval_kld_top1 import (
    compute_distribution_metrics,
    compute_qbi_summary,
    parse_llama_perplexity_kld_output,
)
from kvmem_eval.layer2_benchmarks.academic_adapters import (
    grade_aime_int,
    grade_bfcl_ast,
    grade_math_boxed,
    grade_mcq,
    grade_python_exec,
)
from kvmem_eval.layer2_benchmarks.ifeval_strict import build_ifeval_items, grade_ifeval_item
from kvmem_eval.layer2_benchmarks.ruler_nolima import (
    generate_nolima_samples,
    generate_ruler_samples,
    score_sample,
)
from kvmem_eval.layer3_canaries.generate_mm_images import generate_mm_suite
from kvmem_eval.layer3_canaries.run_canaries import grade_c7_zh_spec
from kvmem_eval.layer3_canaries.verify_c6_algo import verify_c6_solution
from kvmem_eval.layer4_telemetry.telemetry_gate import classify_vram_tier
from kvmem_eval.report.generate_report import generate_comparison_report


REFERENCE_C6_SOLUTION = '''
```python
class KVMemPageCache:
    def __init__(self, capacity: int, decay_lambda: float = 0.5, sink_limit: int = 0):
        self.capacity = capacity
        self.decay_lambda = decay_lambda
        self.sink_limit = sink_limit
        self._seq = 0
        self._entries = {}  # page_id -> dict

    def _purge_expired(self, now: float) -> None:
        expired = [
            pid for pid, e in self._entries.items()
            if (not e["pinned"]) and e["expiry"] is not None and now >= e["expiry"]
        ]
        for pid in expired:
            del self._entries[pid]

    def _sink_ids(self) -> set[str]:
        if self.sink_limit <= 0:
            return set()
        ordered = sorted(self._entries.items(), key=lambda kv: kv[1]["order"])
        return {pid for pid, _ in ordered[: self.sink_limit]}

    def _eff_score(self, e: dict, now: float) -> float:
        dt = max(0.0, now - e["last_ts"])
        return e["score"] * (self.decay_lambda ** dt)

    def put(self, page_id: str, size: int = 1, pinned: bool = False, ttl: float | None = None, now: float = 0.0) -> list[str]:
        self._purge_expired(now)
        if size > self.capacity:
            raise MemoryError("Page exceeds total capacity")

        snapshot = {k: dict(v) for k, v in self._entries.items()}
        seq_snap = self._seq
        try:
            expiry = (now + ttl) if ttl is not None else None
            if page_id in self._entries:
                e = self._entries[page_id]
                new_score = self._eff_score(e, now) + 1.0
                e["size"] = size
                e["pinned"] = pinned
                e["expiry"] = expiry
                e["score"] = new_score
                e["last_ts"] = now
            else:
                self._seq += 1
                self._entries[page_id] = {
                    "size": size,
                    "pinned": pinned,
                    "expiry": expiry,
                    "score": 1.0,
                    "last_ts": now,
                    "order": self._seq,
                }

            evicted = []
            while sum(x["size"] for x in self._entries.values()) > self.capacity:
                sinks = self._sink_ids()
                candidates = [
                    (self._eff_score(e, now), e["last_ts"], e["order"], pid)
                    for pid, e in self._entries.items()
                    if pid != page_id and not e["pinned"] and pid not in sinks
                ]
                if not candidates:
                    raise MemoryError("Insufficient evictable capacity")
                candidates.sort()
                victim = candidates[0][3]
                del self._entries[victim]
                evicted.append(victim)
            return evicted
        except MemoryError:
            self._entries = snapshot
            self._seq = seq_snap
            raise

    def get(self, page_id: str, now: float = 0.0) -> bool:
        self._purge_expired(now)
        if page_id not in self._entries:
            return False
        e = self._entries[page_id]
        e["score"] = self._eff_score(e, now) + 1.0
        e["last_ts"] = now
        return True

    def pin(self, page_id: str) -> None:
        if page_id not in self._entries:
            raise KeyError(page_id)
        self._entries[page_id]["pinned"] = True

    def unpin(self, page_id: str) -> None:
        if page_id not in self._entries:
            raise KeyError(page_id)
        self._entries[page_id]["pinned"] = False

    def stats(self, now: float = 0.0) -> dict:
        self._purge_expired(now)
        sinks = self._sink_ids()
        pinned_cnt = sum(1 for pid, e in self._entries.items() if e["pinned"] or pid in sinks)
        return {
            "count": len(self._entries),
            "used_size": sum(e["size"] for e in self._entries.values()),
            "capacity": self.capacity,
            "pinned_count": pinned_cnt,
            "resident_ids": list(self._entries.keys()),
        }
```
'''


class TestKVMemEvalSuite(unittest.TestCase):
    def test_01_usage_normalization(self):
        self.assertEqual(extract_cache_hit_tokens({"prompt_cache_hit_tokens": 12000}), 12000)
        self.assertEqual(extract_cache_hit_tokens({"prompt_tokens_details": {"cached_tokens": 8192}}), 8192)
        self.assertEqual(extract_cache_hit_tokens({}), 0)

    def test_02_layer1_corpus_builder_all_12_domains(self):
        with tempfile.TemporaryDirectory() as td:
            manifest = build_corpus(Path(td), ROOT / "configs" / "suites.yaml", profile="smoke_chars", source="builtin")
            self.assertEqual(len(manifest["domains"]), 12)
            for dom_id, info in manifest["domains"].items():
                self.assertTrue((Path(td) / f"{dom_id}.txt").exists())
                self.assertEqual(len(info["sha256"]), 64)
                self.assertGreater(info["chars"], 10000)

    def test_03_layer1_kld_top1_and_qbi_math(self):
        # Identical distributions -> KLD == 0.0, Top-1 == 100%, delta_ppl == 0%
        ref_lp = np.log(np.array([[0.7, 0.2, 0.05, 0.03, 0.01], [0.5, 0.3, 0.1, 0.05, 0.02]]))
        top1 = np.array([10, 20])
        top5 = np.array([[10, 11, 12, 13, 14], [20, 21, 22, 23, 24]])
        tgt = np.log(np.array([0.7, 0.3]))
        m_same = compute_distribution_metrics(ref_lp, ref_lp, top1, top1, top5, tgt, tgt)
        self.assertAlmostEqual(m_same["mean_kld"], 0.0, places=5)
        self.assertAlmostEqual(m_same["top1_agreement_pct"], 100.0, places=2)
        self.assertAlmostEqual(m_same["delta_ppl_pct"], 0.0, places=2)

        # Perturbed distribution -> positive KLD & 50% Top-1
        cand_lp = np.log(np.array([[0.4, 0.45, 0.05, 0.03, 0.01], [0.5, 0.3, 0.1, 0.05, 0.02]]))
        m_diff = compute_distribution_metrics(ref_lp, cand_lp, top1, np.array([11, 20]), top5, tgt, np.log(np.array([0.4, 0.3])))
        self.assertGreater(m_diff["mean_kld"], 0.05)
        self.assertAlmostEqual(m_diff["top1_agreement_pct"], 50.0, places=2)
        self.assertAlmostEqual(m_diff["top5_agreement_pct"], 100.0, places=2)

        # QBI & COG flag lopsided domain bias & WikiText-2 calibration overfitting
        qbi = compute_qbi_summary(
            {
                "en_wiki": {"mean_kld": 0.015, "top1_agreement_pct": 97.5},
                "code_python_cpp": {"mean_kld": 0.060, "top1_agreement_pct": 93.1},
                "zh_tech_docs": {"mean_kld": 0.030, "top1_agreement_pct": 95.8},
            }
        )
        self.assertAlmostEqual(qbi["quantization_bias_index_qbi"], 4.0, places=2)
        self.assertAlmostEqual(qbi["calibration_overfit_gap_cog"], 3.0, places=2)
        self.assertEqual(qbi["worst_domain"], "code_python_cpp")

        # llama-perplexity parser
        parsed = parse_llama_perplexity_kld_output(
            "Base PPL: 6.5600\nFinal PPL: 6.6500\nMean KLD: 0.018720\nMedian KLD: 0.004100\n99% KLD: 0.214000\nSame top p: 97.42%"
        )
        self.assertAlmostEqual(parsed["mean_kld"], 0.01872, places=5)
        self.assertAlmostEqual(parsed["top1_agreement_pct"], 97.42, places=2)

    def test_04_layer2_ruler_nolima_and_ifeval(self):
        r_samples = generate_ruler_samples([4096], ["niah_multikey", "niah_multivalue", "vt", "fwe", "qa"], samples_per_task=1)
        self.assertEqual(len(r_samples), 5)
        for s in r_samples:
            hits, tot = score_sample(s, " ".join(s.expected_tokens))
            self.assertEqual(hits, tot)

        nl_samples = generate_nolima_samples([4096], samples_per_len=4)
        self.assertEqual(len(nl_samples), 4)
        self.assertEqual(score_sample(nl_samples[0], "The answer is Dr. Lin."), (1, 1))

        if_items = build_ifeval_items()
        self.assertEqual(len(if_items), 25)
        g_ok = grade_ifeval_item(if_items[0], '{"engine": "kvmem", "budget": 32768, "valid": true}')
        self.assertTrue(g_ok["strict_pass"])
        g_bad = grade_ifeval_item(if_items[0], '```json\n{"engine":"x"}\n```')
        self.assertFalse(g_bad["strict_pass"])

    def test_05_layer2_academic_graders(self):
        self.assertTrue(grade_mcq("After careful reasoning, the final answer is \\boxed{C}.", "C"))
        self.assertTrue(grade_aime_int("Therefore the remainder is \\boxed{042}.", "42"))
        self.assertTrue(grade_math_boxed("Simplifying gives \\boxed{1/2}.", "0.5"))
        ok, _ = grade_python_exec("```python\ndef add(a,b): return a+b\n```", "assert add(2,3)==5")
        self.assertTrue(ok)
        self.assertTrue(grade_bfcl_ast('get_weather(city="Tokyo", unit="celsius")', {"name": "get_weather", "arguments": {"city": "Tokyo"}}))

    def test_06_layer3_c6_c7_c8_and_layer4(self):
        c6 = verify_c6_solution(REFERENCE_C6_SOLUTION)
        self.assertEqual(c6["passed"], 20, f"C6 reference failed: {c6}")

        good_c7 = (
            "## 一、评估目标\n"
            "为保障 KVMem 推理引擎在长上下文与低比特量化场景下的一致性与稳定性，建立跨模型与跨引擎统一准入标准，杜绝仅凭单一英文指标掩盖中文、代码或工具调用退化。\n\n"
            "## 二、核心指标\n"
            "采用多领域分布保真度公式 $D_{\\mathrm{KL}}(P\\|Q)=\\sum_v P(v)\\log\\frac{P(v)}{Q(v)}$ 结合任务能力综合判定：\n\n"
            "| 指标 | 阈值 | 说明 |\n"
            "| --- | --- | --- |\n"
            "| KLD | <=0.035 | 八域均值 |\n"
            "| Top-1 Agreement | >=95.0% | 词元一致率 |\n"
            "| RULER 64K | >=95.0% | 长文召回 |\n\n"
            "## 三、硬件门禁\n"
            "所有模型统一锁定工作集预算 32768 词元、生成预留 4096 词元，并以零点五秒高频采样核验消费级显卡峰值显存。十六吉字节显存环境要求低于安全上限，确保桌面与浏览器并行运行时稳定无溢出。\n\n"
            "## 四、发布流程\n"
            "版本发布前依次完成冒烟门禁、全量标准套件、无头浏览器实时交互渲染校验与人工抽检，输出八维量化偏向雷达图、帕累托前沿图与标准化对比报告后方可归档上线。"
        )
        c7 = grade_c7_zh_spec(good_c7)
        self.assertTrue(c7["passed"], f"C7 check failed: {c7}")

        with tempfile.TemporaryDirectory() as td:
            mm_cases = generate_mm_suite(Path(td))
            self.assertEqual(len(mm_cases), 5)
            for c in mm_cases:
                self.assertTrue((Path(td) / c["image"]).exists())

        self.assertEqual(classify_vram_tier(13.6), "16GB_WINDOWS_SAFE")
        self.assertEqual(classify_vram_tier(15.2), "16GB_LINUX_SAFE_WIN_TIGHT")
        self.assertEqual(classify_vram_tier(19.2), "24GB_SAFE")

    def test_07_report_radar_pareto_and_cli_dry_run(self):
        with tempfile.TemporaryDirectory() as td:
            tpath = Path(td)
            for tag, kld_scale, vram, dec in [("exl3_3.5bpw", 1.0, 14.2, 112.0), ("iq3_s", 1.6, 13.6, 98.0)]:
                rdir = tpath / tag
                rdir.mkdir()
                per_dom = {
                    d: {"mean_kld": round(0.015 * kld_scale * (1 + 0.12 * i), 5), "top1_agreement_pct": round(97.5 - 0.6 * kld_scale - 0.2 * i, 2)}
                    for i, d in enumerate(["en_wiki", "zh_long", "code_multi", "math_cot", "tool_json", "long_ctx_needle", "reasoning_trace", "multilingual_i18n"])
                }
                summary = {
                    "tag": tag,
                    "layer1": {"per_domain": per_dom, "summary": compute_qbi_summary(per_dom)},
                    "layer2": {"ruler_nolima": {"ruler_summary": {"recall_pct": 98.0}, "nolima_summary": {"recall_pct": 92.0}}, "ifeval": {"prompt_strict_acc_pct": 92.0}},
                    "layer3": {"passed": 8, "evaluated": 8},
                    "layer4": {"vram": {"peak_gib": vram}, "hardware_tier": classify_vram_tier(vram), "benchmarks": [{"decode_tok_per_s": dec}]},
                }
                (rdir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

            rep_dir = tpath / "report"
            md = generate_comparison_report([tpath / "exl3_3.5bpw", tpath / "iq3_s"], rep_dir)
            self.assertTrue(md.exists())
            self.assertTrue((rep_dir / "radar_quant_bias.png").exists())
            self.assertTrue((rep_dir / "pareto_kld_vram_speed.png").exists())

            # Test CLI list-benchmarks & run --dry-run
            p1 = subprocess.run([sys.executable, str(ROOT / "run_eval.py"), "list-benchmarks"], capture_output=True, text=True, check=True)
            self.assertIn("RULER", p1.stdout)
            p2 = subprocess.run(
                [sys.executable, str(ROOT / "run_eval.py"), "run", "--tier", "standard", "--tag", "dry", "--out-dir", str(tpath / "dry"), "--dry-run"],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("DRY-RUN", p2.stdout)

    def test_08_v23_bugfix_guards(self):
        import importlib.util
        from kvmem_eval.layer1_fidelity.dump_bf16_ref import validate_reference_precision

        spec = importlib.util.spec_from_file_location("reconcile_cdp_to_summary", ROOT / "scripts" / "reconcile_cdp_to_summary.py")
        mod = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        spec.loader.exec_module(mod)
        reconcile_dir = mod.reconcile_dir

        # Guard 1: Reject INT4/Q4_K as Layer 1 reference anchor, allow BF16 & Q8_0
        with self.assertRaises(ValueError):
            validate_reference_precision("/models/Muse-Glimmer-1.5-30B-Q4_K_M.gguf")
        with self.assertRaises(ValueError):
            validate_reference_precision("/models/model-exl3-3.5bpw.gguf")
        self.assertEqual(validate_reference_precision("/models/Muse-Glimmer-1.5-30B-Q8_0.gguf"), "Q8_0")
        self.assertEqual(validate_reference_precision("/models/Qwen3.5-27B-BF16.gguf"), "BF16")

        # Guard 2: Near-zero Q8_0 anchor marks cog_reliable=False and exposes exact delta_gap
        q8_qbi = compute_qbi_summary(
            {
                "en_wiki": {"mean_kld": 0.00044, "top1_agreement_pct": 99.3},
                "zh_tech_docs": {"mean_kld": 0.00364, "top1_agreement_pct": 98.9},
            }
        )
        self.assertFalse(q8_qbi["cog_reliable"])
        self.assertAlmostEqual(q8_qbi["heldout_minus_wiki_gap"], 0.0032, places=4)

        # Guard 3: CDP reconciliation overwrites stale headless passed=True in summary.json
        with tempfile.TemporaryDirectory() as td:
            mdir = Path(td) / "demo_model"
            cdir = mdir / "layer3_canaries"
            cdir.mkdir(parents=True)
            (mdir / "summary.json").write_text(
                json.dumps(
                    {
                        "layer3": {
                            "passed": 2,
                            "evaluated": 2,
                            "canaries": {
                                "C1_konbini_3d": {"passed": True},
                                "C6_kvmem_lrfu_algo": {"passed": True},
                            },
                        }
                    }
                ),
                encoding="utf-8",
            )
            (cdir / "C1_konbini_3d_cdp.json").write_text(
                json.dumps({"passed": False, "console_errors": ["WebGL fail"], "page_errors": []}),
                encoding="utf-8",
            )
            reconcile_dir(Path(td))
            fixed = json.loads((mdir / "summary.json").read_text(encoding="utf-8"))
            self.assertFalse(fixed["layer3"]["canaries"]["C1_konbini_3d"]["passed"])
            self.assertEqual(fixed["layer3"]["passed"], 1)
            self.assertEqual(fixed["layer3"]["evaluated"], 2)


if __name__ == "__main__":
    unittest.main()
