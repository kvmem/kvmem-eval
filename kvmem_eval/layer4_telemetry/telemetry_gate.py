"""Layer 4 Telemetry Gate: Standardized KVMem 32K/4K VRAM, Prefill/Decode Speed & Cache-Hit Profiler.

Samples `nvidia-smi` at 0.5s intervals (when running on CUDA hosts) to capture true peak VRAM
and classifies hardware compatibility against consumer GPU ceilings (16 GB Windows / 16 GB Linux / 24 GB).
"""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional

from kvmem_eval.client import KVMemEvalClient


def query_gpu_vram_mib(gpu_index: int = 0) -> Optional[int]:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={gpu_index}",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return None


class VRAMMonitor:
    """Background 0.5s VRAM sampler recording baseline and peak MiB."""

    def __init__(self, gpu_index: int = 0, interval_sec: float = 0.5) -> None:
        self.gpu_index = gpu_index
        self.interval_sec = interval_sec
        self.samples_mib: List[int] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        v = query_gpu_vram_mib(self.gpu_index)
        if v is not None:
            self.samples_mib.append(v)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            v = query_gpu_vram_mib(self.gpu_index)
            if v is not None:
                self.samples_mib.append(v)
            self._stop.wait(self.interval_sec)

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        if not self.samples_mib:
            return {"available": False, "baseline_gib": None, "peak_gib": None, "peak_mib": None}
        base_mib = self.samples_mib[0]
        peak_mib = max(self.samples_mib)
        return {
            "available": True,
            "baseline_mib": base_mib,
            "baseline_gib": round(base_mib / 1024.0, 2),
            "peak_mib": peak_mib,
            "peak_gib": round(peak_mib / 1024.0, 2),
            "samples": len(self.samples_mib),
        }


def classify_vram_tier(peak_gib: Optional[float]) -> str:
    if peak_gib is None:
        return "UNKNOWN_NO_NVIDIA_SMI"
    if peak_gib <= 14.8:
        return "16GB_WINDOWS_SAFE"
    if peak_gib <= 15.5:
        return "16GB_LINUX_SAFE_WIN_TIGHT"
    if peak_gib <= 22.8:
        return "24GB_SAFE"
    return "GT_24GB_DATACENTER"


def _make_filler_tokens(target_tokens: int) -> str:
    unit = "The distributed KV cache page scheduler tracks attention scores across cold and hot memory tiers. "
    reps = max(1, (target_tokens * 4) // len(unit))
    return unit * reps


def run_telemetry_gate(
    client: KVMemEvalClient,
    prefill_lengths: List[int],
    decode_tokens: int = 256,
    vram_pressure_len: int = 57344,
    gpu_index: int = 0,
) -> Dict[str, Any]:
    monitor = VRAMMonitor(gpu_index=gpu_index)
    monitor.start()

    benchmarks: List[Dict[str, Any]] = []
    try:
        for plen in prefill_lengths:
            prompt = _make_filler_tokens(plen) + "\nSummarize the core concept in 150 words."
            r1 = client.chat(
                messages=[{"role": "user", "content": prompt}],
                max_tokens=decode_tokens,
                temperature=0.0,
                session_id=f"tele-{plen}",
            )
            timings = r1.timings or {}
            prefill_tps = timings.get("prompt_per_second") or (
                round(r1.prompt_tokens / max(0.05, r1.wall_ms / 1000.0), 1)
            )
            decode_tps = timings.get("predicted_per_second") or (
                round(r1.completion_tokens / max(0.05, r1.wall_ms / 1000.0), 1)
            )

            # Second turn reusing prefix to verify KV prefix cache hit rate
            r2 = client.chat(
                messages=[
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": r1.content},
                    {"role": "user", "content": "State the single most important takeaway in one sentence."},
                ],
                max_tokens=64,
                temperature=0.0,
                session_id=f"tele-{plen}",
            )
            benchmarks.append(
                {
                    "target_prefill_tokens": plen,
                    "actual_prompt_tokens": r1.prompt_tokens,
                    "completion_tokens": r1.completion_tokens,
                    "prefill_tok_per_s": round(float(prefill_tps), 2),
                    "decode_tok_per_s": round(float(decode_tps), 2),
                    "turn2_cache_hit_pct": round(r2.cache_hit_rate * 100.0, 2),
                    "wall_ms": r1.wall_ms,
                }
            )

        # Peak VRAM pressure probe (e.g. 56K or 64K) if not already tested
        if vram_pressure_len > max(prefill_lengths, default=0):
            p_press = _make_filler_tokens(vram_pressure_len) + "\nReply with OK."
            client.chat(messages=[{"role": "user", "content": p_press}], max_tokens=32, temperature=0.0)
    finally:
        vram = monitor.stop()

    return {
        "vram": vram,
        "hardware_tier": classify_vram_tier(vram.get("peak_gib")),
        "benchmarks": benchmarks,
        "server_props": client.props(),
    }
