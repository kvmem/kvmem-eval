"""Unified OpenAI-compatible + KVMem llama.cpp / NInfer / vLLM / TabbyAPI HTTP client.

Normalizes cache-hit telemetry across engines:
- llama-kvmem-server: usage.prompt_cache_hit_tokens
- NInfer / PolyStrata / OpenAI / vLLM: usage.prompt_tokens_details.cached_tokens
"""

from __future__ import annotations

import base64
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class ChatResult:
    content: str
    reasoning_content: str = ""
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_hit_tokens: int = 0
    wall_ms: float = 0.0
    timings: Dict[str, Any] = field(default_factory=dict)
    raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def cache_hit_rate(self) -> float:
        return (self.cache_hit_tokens / self.prompt_tokens) if self.prompt_tokens > 0 else 0.0


def extract_cache_hit_tokens(usage: Dict[str, Any]) -> int:
    if not isinstance(usage, dict):
        return 0
    if "prompt_cache_hit_tokens" in usage and usage["prompt_cache_hit_tokens"] is not None:
        return int(usage["prompt_cache_hit_tokens"])
    details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
    if isinstance(details, dict) and details.get("cached_tokens") is not None:
        return int(details["cached_tokens"])
    return 0


class KVMemEvalClient:
    """Thin, deterministic HTTP client with retry & cross-engine telemetry normalization."""

    def __init__(
        self,
        base_url: str,
        model: str = "default",
        api_key: str = "sk-local",
        timeout_sec: float = 300.0,
        max_retries: int = 2,
        reasoning_effort: Optional[str] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.reasoning_effort = reasoning_effort
        self._headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

    def _http_json(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
        extra_headers: Optional[Dict[str, str]] = None,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        hdrs = dict(self._headers)
        if extra_headers:
            hdrs.update(extra_headers)
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(f"{self.base_url}{path}", data=data, headers=hdrs, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout_sec) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")[:400]
            raise RuntimeError(f"HTTP {e.code}: {body}") from e

    def health(self) -> bool:
        for ep in ("/health", "/v1/models"):
            try:
                req = urllib.request.Request(f"{self.base_url}{ep}", headers=self._headers, method="GET")
                with urllib.request.urlopen(req, timeout=5) as resp:
                    if resp.status == 200:
                        return True
            except Exception:
                continue
        return False

    def props(self) -> Dict[str, Any]:
        """Query llama.cpp /props if available (template caps, n_ctx, model path)."""
        try:
            return self._http_json("GET", "/props", timeout=10)
        except Exception:
            return {}

    def chat(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int = 2048,
        temperature: float = 0.0,
        tools: Optional[List[Dict[str, Any]]] = None,
        session_id: Optional[str] = None,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> ChatResult:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if tools:
            payload["tools"] = tools
        if self.reasoning_effort is not None:
            payload["reasoning_effort"] = self.reasoning_effort
        if extra_body:
            payload.update(extra_body)

        headers = {}
        if session_id:
            headers["X-Session-Id"] = session_id

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                data = self._http_json("POST", "/v1/chat/completions", payload=payload, extra_headers=headers)
                wall_ms = (time.perf_counter() - t0) * 1000.0
                choice = (data.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                usage = data.get("usage") or {}
                return ChatResult(
                    content=str(msg.get("content") or ""),
                    reasoning_content=str(msg.get("reasoning_content") or ""),
                    tool_calls=list(msg.get("tool_calls") or []),
                    prompt_tokens=int(usage.get("prompt_tokens") or 0),
                    completion_tokens=int(usage.get("completion_tokens") or 0),
                    cache_hit_tokens=extract_cache_hit_tokens(usage),
                    wall_ms=round(wall_ms, 1),
                    timings=dict(data.get("timings") or {}),
                    raw=data,
                )
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"Chat request failed after {self.max_retries + 1} attempts: {last_err}")

    def completions_echo_logprobs(
        self,
        prompt: str,
        top_logprobs: int = 20,
    ) -> Dict[str, Any]:
        """Query /v1/completions with echo=True, max_tokens=0, logprobs=K for cross-engine KLD/Top-1."""
        payload = {
            "model": self.model,
            "prompt": prompt,
            "max_tokens": 0,
            "temperature": 0.0,
            "echo": True,
            "logprobs": top_logprobs,
        }
        return self._http_json("POST", "/v1/completions", payload=payload)

    @staticmethod
    def encode_image_data_url(image_path: Path) -> str:
        raw = Path(image_path).read_bytes()
        ext = Path(image_path).suffix.lstrip(".").lower() or "png"
        if ext == "jpg":
            ext = "jpeg"
        b64 = base64.b64encode(raw).decode("ascii")
        return f"data:image/{ext};base64,{b64}"
