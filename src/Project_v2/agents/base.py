"""Lớp cơ sở cho mọi agent: một trách nhiệm, giao diện tường minh, không ném lỗi ra ngoài, có giới hạn thời gian.

Lớp con chỉ cần cài `process(**inputs) -> (status, payload, evidence)`. `run()` bọc quanh: đo độ trễ, bắt exception
thành status = "error", cắt khi quá AGENT_TIMEOUT_S giây, và luôn trả về một AgentMessage.
"""

from __future__ import annotations

import inspect
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from functools import lru_cache

from agents.messages import AgentMessage, Evidence
from config import AGENT_TIMEOUT_S

_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="agent")


class BaseAgent:
    name: str = "BaseAgent"
    version: str = "1.0"
    input_contract: str = ""          # mô tả đầu vào (tài liệu kiến trúc, bảng 2)
    output_contract: str = ""         # mô tả đầu ra

    def __init__(self, timeout_s: float | None = None):
        self.timeout_s = timeout_s or AGENT_TIMEOUT_S

    def process(self, **inputs) -> tuple[str, dict, list[Evidence]]:
        raise NotImplementedError

    # [MỌI AGENT] Coordinator gọi agent.run(), hàm này gọi process() của agent: đo thời gian, cắt khi quá hạn,
    # đổi lỗi thành status='error' (không làm sập hệ), luôn trả về một AgentMessage.
    def run(self, request_id: str, **inputs) -> AgentMessage:
        start = time.perf_counter()
        if "request_id" in inspect.signature(self.process).parameters:
            inputs["request_id"] = request_id          # agent cần mã yêu cầu (vd. Monitoring Agent ghi trace)
        try:
            status, payload, evidence = _POOL.submit(self.process, **inputs).result(timeout=self.timeout_s)
            payload = payload if isinstance(payload, dict) else {}
            error = payload.pop("_error", None)
            version = payload.pop("_version", None)
        except FutureTimeout:
            status, payload, evidence, error, version = "error", {}, [], f"quá thời gian {self.timeout_s:.0f}s", None
        except Exception as exc:                              # lỗi được trả ra, không làm sập cả hệ
            status, payload, evidence, error, version = "error", {}, [], f"{type(exc).__name__}: {exc}"[:500], None
        return AgentMessage(request_id=request_id, agent=self.name, status=status, payload=payload or {},
                            evidence=evidence or [], version=version or self.current_version(), error=error,
                            latency_ms=round((time.perf_counter() - start) * 1000, 1))

    def current_version(self) -> str:
        return f"{self.name}/{self.version}"


@lru_cache
def default_llm():
    from agents.llm import LLM

    return LLM()


def percent(p: float) -> str:
    return f"{p * 100:.1f}%".replace(".", ",")
