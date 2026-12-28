"""Self-contained Programmatic IFEval (Google, 2023) Strict Instruction-Following Suite.

25 frozen prompts testing verifiable structural, lexical, counting, JSON, and bilingual
constraints with 100% deterministic programmatic grading (zero LLM-judge noise).
Instruction-following format compliance is one of the earliest casualties of aggressive
quantization and thinking-budget misconfiguration.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Tuple

from kvmem_eval.client import KVMemEvalClient


@dataclass
class IFEvalItem:
    item_id: str
    prompt: str
    constraints: List[Tuple[str, Callable[[str], bool]]]


def _is_valid_json_only(text: str) -> bool:
    s = text.strip()
    if s.startswith("```"):
        return False
    try:
        json.loads(s)
        return True
    except Exception:
        return False


def _word_count(text: str) -> int:
    return len(re.findall(r"\b[\w'-]+\b", text))


def _bullet_lines(text: str) -> List[str]:
    return [ln for ln in text.splitlines() if re.match(r"^\s*[-*•]\s+\S+", ln)]


def _paragraphs(text: str) -> List[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]


def build_ifeval_items() -> List[IFEvalItem]:
    """25 deterministic, high-signal strict instruction-following items (EN + ZH)."""
    items: List[IFEvalItem] = [
        IFEvalItem(
            "if_01_json_only_keys",
            'Output ONLY a raw JSON object (no markdown fences, no commentary) with exact keys "engine", "budget", and "valid" (boolean true).',
            [
                ("raw_json_only", _is_valid_json_only),
                ("exact_keys", lambda s: _is_valid_json_only(s) and set(json.loads(s).keys()) == {"engine", "budget", "valid"}),
                ("valid_true", lambda s: _is_valid_json_only(s) and json.loads(s).get("valid") is True),
            ],
        ),
        IFEvalItem(
            "if_02_exact_4_bullets_no_word",
            'Explain KV cache paging in exactly 4 markdown bullet points (starting with "- "). Do NOT use the word "memory" anywhere.',
            [
                ("exact_4_bullets", lambda s: len(_bullet_lines(s)) == 4),
                ("forbidden_memory", lambda s: "memory" not in s.lower()),
            ],
        ),
        IFEvalItem(
            "if_03_word_count_range",
            "Write a short summary of speculative decoding using between 45 and 65 English words. Include the exact phrase 'draft model'.",
            [
                ("words_45_65", lambda s: 45 <= _word_count(s) <= 65),
                ("has_draft_model", lambda s: "draft model" in s.lower()),
            ],
        ),
        IFEvalItem(
            "if_04_all_uppercase",
            "WRITE A TWO-SENTENCE WARNING ABOUT GPU THERMAL THROTTLING ENTIRELY IN ENGLISH UPPERCASE LETTERS. INCLUDE THE NUMBER 85.",
            [
                ("all_uppercase", lambda s: any(c.isalpha() for c in s) and s == s.upper()),
                ("has_85", lambda s: "85" in s),
            ],
        ),
        IFEvalItem(
            "if_05_3_paragraphs_separator",
            "Describe three stages of LLM quantization in exactly 3 paragraphs separated by '***' on its own line. Mention 'Hessian' at least once.",
            [
                ("exact_2_seps", lambda s: len(re.findall(r"(?m)^\s*\*\*\*\s*$", s)) == 2),
                ("has_hessian", lambda s: "hessian" in s.lower()),
            ],
        ),
        IFEvalItem(
            "if_06_no_commas",
            "Explain why KL divergence is asymmetric without using a single comma (',') anywhere in your response. Use at least 25 words.",
            [
                ("zero_commas", lambda s: "," not in s),
                ("min_25_words", lambda s: _word_count(s) >= 25),
            ],
        ),
        IFEvalItem(
            "if_07_exact_title_brackets",
            "Begin your response with a title wrapped in double angle brackets like <<My Title>>, followed by two numbered items '1.' and '2.' comparing EXL3 and GGUF.",
            [
                ("starts_with_title", lambda s: bool(re.match(r"^\s*<<[^<>]{3,80}>>", s))),
                ("has_1_and_2", lambda s: bool(re.search(r"(?m)^\s*1\.\s+", s)) and bool(re.search(r"(?m)^\s*2\.\s+", s))),
            ],
        ),
        IFEvalItem(
            "if_08_zh_strict_table",
            "用中文输出一个恰好包含 3 行数据（不含表头和分隔行）的 Markdown 表格，列名为“维度 | 指标 | 阈值”，并且全文不得出现英文单词“test”。",
            [
                ("has_header", lambda s: "维度" in s and "指标" in s and "阈值" in s),
                ("exact_3_data_rows", lambda s: len([ln for ln in s.splitlines() if ln.strip().startswith("|") and not re.match(r"^\|\s*[-:]+", ln.strip())]) == 4),
                ("no_word_test", lambda s: "test" not in s.lower()),
            ],
        ),
        IFEvalItem(
            "if_09_json_array_length5",
            "Return ONLY a raw JSON array of exactly 5 distinct prime numbers greater than 20. No extra text.",
            [
                ("raw_json", _is_valid_json_only),
                ("len_5_primes", lambda s: _is_valid_json_only(s) and isinstance(json.loads(s), list) and len(json.loads(s)) == 5 and len(set(json.loads(s))) == 5 and all(isinstance(x, int) and x > 20 and all(x % d != 0 for d in range(2, int(x**0.5) + 1)) for x in json.loads(s))),
            ],
        ),
        IFEvalItem(
            "if_10_end_exact_postscript",
            "Give 3 concise tips for debugging CUDA OOM errors. End your entire response with the exact line: END_OF_AUDIT_V1",
            [
                ("ends_exact", lambda s: s.strip().endswith("END_OF_AUDIT_V1")),
                ("mentions_oom", lambda s: "oom" in s.lower() or "memory" in s.lower()),
            ],
        ),
        IFEvalItem(
            "if_11_keyword_frequency",
            "Write a short paragraph about cache coherence where the exact word 'page' (case-insensitive) appears at least 3 times, and the word 'disk' appears 0 times.",
            [
                ("page_ge_3", lambda s: len(re.findall(r"\bpage\b", s, re.IGNORECASE)) >= 3),
                ("disk_eq_0", lambda s: len(re.findall(r"\bdisk\b", s, re.IGNORECASE)) == 0),
            ],
        ),
        IFEvalItem(
            "if_12_lowercase_only",
            "write a single paragraph of at least 30 words explaining rotary positional embeddings using strictly lowercase letters only (no uppercase letters anywhere).",
            [
                ("strict_lowercase", lambda s: any(c.isalpha() for c in s) and s == s.lower()),
                ("min_30_words", lambda s: _word_count(s) >= 30),
            ],
        ),
        IFEvalItem(
            "if_13_two_sections_exact",
            "Write a response with exactly two Markdown H2 headings: '## Pros' and '## Cons' (no other headings) evaluating 3-bit quantization.",
            [
                ("exact_2_h2", lambda s: [ln.strip() for ln in s.splitlines() if ln.strip().startswith("#")] == ["## Pros", "## Cons"]),
            ],
        ),
        IFEvalItem(
            "if_14_csv_no_header",
            "Output exactly 4 lines of valid 3-column CSV (no header, no markdown code fence) listing 4 GPU models, VRAM in GB, and architecture.",
            [
                ("no_fence", lambda s: "```" not in s),
                ("exact_4_csv_lines", lambda s: len([ln for ln in s.strip().splitlines() if ln.strip()]) == 4 and all(len(ln.split(",")) == 3 for ln in s.strip().splitlines() if ln.strip())),
            ],
        ),
        IFEvalItem(
            "if_15_zh_char_budget",
            "用纯中文写一段关于长上下文检索注意力的简介，总字数（不含空白符）必须在 60 到 100 字之间，且必须包含“召回率”三个字。",
            [
                ("zh_len_60_100", lambda s: 60 <= len(re.sub(r"\s+", "", s)) <= 100),
                ("has_recall_zh", lambda s: "召回率" in s),
            ],
        ),
        IFEvalItem(
            "if_16_quoted_entire_reply",
            'Wrap your ENTIRE response inside double quotes ("...") explaining what Top-1 Agreement measures.',
            [
                ("wrapped_quotes", lambda s: s.strip().startswith('"') and s.strip().endswith('"') and len(s.strip()) > 20),
                ("mentions_top1", lambda s: "top-1" in s.lower() or "top 1" in s.lower() or "argmax" in s.lower()),
            ],
        ),
        IFEvalItem(
            "if_17_yaml_kv_only",
            "Output 4 lines in `key: value` format (no markdown fences) for keys: model, bits, kld, passed.",
            [
                ("no_fence", lambda s: "```" not in s),
                ("all_4_keys", lambda s: all(re.search(rf"(?m)^\s*{k}\s*:\s*\S+", s) for k in ("model", "bits", "kld", "passed"))),
            ],
        ),
        IFEvalItem(
            "if_18_exact_3_sentences",
            "Write exactly 3 sentences explaining FlashAttention tiling. End each sentence with a period and do not use bullet points.",
            [
                ("no_bullets", lambda s: len(_bullet_lines(s)) == 0),
                ("exact_3_sentences", lambda s: len([x for x in re.split(r"(?<=[.!?])\s+", s.strip()) if x.strip()]) == 3),
            ],
        ),
        IFEvalItem(
            "if_19_letter_repeat_avoid",
            "Write at least 20 words describing a fast database index without ever using the letter 'z' or 'q'.",
            [
                ("min_20_words", lambda s: _word_count(s) >= 20),
                ("no_z_or_q", lambda s: "z" not in s.lower() and "q" not in s.lower()),
            ],
        ),
        IFEvalItem(
            "if_20_nested_json_schema",
            'Output ONLY raw JSON (no code fences) matching {"metrics": {"kld": <number>, "top1": <number>}, "tags": [<3 strings>]}.',
            [
                ("raw_json", _is_valid_json_only),
                ("schema_valid", lambda s: _is_valid_json_only(s) and isinstance(json.loads(s).get("metrics"), dict) and isinstance(json.loads(s)["metrics"].get("kld"), (int, float)) and isinstance(json.loads(s)["metrics"].get("top1"), (int, float)) and isinstance(json.loads(s).get("tags"), list) and len(json.loads(s)["tags"]) == 3),
            ],
        ),
        IFEvalItem(
            "if_21_start_and_end_exact",
            "Start your reply with 'START_BENCH:' and end with ':END_BENCH'. Inside, briefly explain what perplexity measures.",
            [
                ("starts_exact", lambda s: s.strip().startswith("START_BENCH:")),
                ("ends_exact", lambda s: s.strip().endswith(":END_BENCH")),
            ],
        ),
        IFEvalItem(
            "if_22_exact_2_paragraphs",
            "Compare synchronous vs asynchronous GPU offloading in exactly 2 paragraphs (separated by one blank line). Mention 'PCIe' in paragraph 1 and 'latency' in paragraph 2.",
            [
                ("exact_2_paras", lambda s: len(_paragraphs(s)) == 2),
                ("pcie_in_p1", lambda s: len(_paragraphs(s)) == 2 and "pcie" in _paragraphs(s)[0].lower()),
                ("latency_in_p2", lambda s: len(_paragraphs(s)) == 2 and "latency" in _paragraphs(s)[1].lower()),
            ],
        ),
        IFEvalItem(
            "if_23_zh_numbered_5",
            "用中文列出 5 条大模型量化评测注意事项，严格以 '1.' 到 '5.' 编号，每条不超过 35 个字。",
            [
                ("has_1_to_5", lambda s: all(re.search(rf"(?m)^\s*{i}\.\s+\S+", s) for i in range(1, 6))),
                ("each_le_35", lambda s: all(len(ln.strip()) <= 40 for ln in s.splitlines() if re.match(r"^\s*[1-5]\.\s+", ln))),
            ],
        ),
        IFEvalItem(
            "if_24_code_fence_python_only",
            "Output ONLY a single ```python ... ``` fenced code block defining `def clamp(x, lo, hi):` with no text outside the code block.",
            [
                ("only_py_fence", lambda s: bool(re.match(r"^```python\s*\n[\s\S]+?\n```$", s.strip()))),
                ("has_def_clamp", lambda s: "def clamp(" in s),
            ],
        ),
        IFEvalItem(
            "if_25_strict_key_order_summary",
            "Write 3 lines in exact order starting with 'STATUS:', 'SCORE:', and 'NOTE:' (no other lines) summarizing a passing evaluation.",
            [
                ("exact_3_prefixed_lines", lambda s: [ln.split(":")[0].strip() for ln in s.strip().splitlines() if ln.strip()] == ["STATUS", "SCORE", "NOTE"]),
            ],
        ),
    ]
    return items


def grade_ifeval_item(item: IFEvalItem, reply: str) -> Dict[str, Any]:
    details = {}
    passed_c = 0
    for cname, fn in item.constraints:
        ok = False
        try:
            ok = bool(fn(reply))
        except Exception:
            ok = False
        details[cname] = ok
        if ok:
            passed_c += 1
    return {
        "id": item.item_id,
        "constraints_passed": passed_c,
        "constraints_total": len(item.constraints),
        "strict_pass": passed_c == len(item.constraints),
        "details": details,
    }


def run_ifeval(client: KVMemEvalClient, count: int = 25) -> Dict[str, Any]:
    items = build_ifeval_items()[:count]
    rows: List[Dict[str, Any]] = []
    for item in items:
        res = client.chat(
            messages=[
                {"role": "system", "content": "Follow EVERY formatting and content constraint strictly."},
                {"role": "user", "content": item.prompt},
            ],
            max_tokens=512,
            temperature=0.0,
        )
        g = grade_ifeval_item(item, res.content)
        g["wall_ms"] = res.wall_ms
        g["reply_preview"] = res.content.replace("\n", "\\n")[:160]
        rows.append(g)

    strict_pass = sum(1 for r in rows if r["strict_pass"])
    c_pass = sum(r["constraints_passed"] for r in rows)
    c_tot = sum(r["constraints_total"] for r in rows)
    return {
        "prompts": len(rows),
        "prompt_strict_acc_pct": round(strict_pass / max(1, len(rows)) * 100.0, 2),
        "instruction_strict_acc_pct": round(c_pass / max(1, c_tot) * 100.0, 2),
        "results": rows,
    }
