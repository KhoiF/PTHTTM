"""Hợp đồng message giữa các agent (tài liệu kiến trúc §6.1): m = (id, agent, status, payload, evidence, version).

Mọi agent nhận đầu vào có cấu trúc và trả về đúng một AgentMessage. Lỗi không bị ném ra ngoài mà nằm trong
status = "error" kèm trường error (nguyên tắc failure awareness).
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

Status = Literal["ok", "error", "skipped", "needs_review"]


class Evidence(BaseModel):
    """Một bằng chứng truy xuất được, đủ để trích dẫn và truy ngược về nguồn."""

    n: int | None = Field(default=None, description="Số thứ tự để trích dẫn [n]")
    text: str = Field(description="Mệnh đề ngắn, ví dụ 'Đái tháo đường tuýp 2 có triệu chứng Khát nước'")
    quote: str = Field(default="", description="Câu trích nguyên văn từ nguồn")
    url: str | None = None
    title: str | None = None
    kind: str = Field(default="graph", description="graph | chunk | threshold | rule | model")
    node_ids: list[str] = Field(default_factory=list)
    triple: list[str] | None = Field(default=None, description="(thực thể đầu, quan hệ, thực thể đuôi) nếu lấy từ đồ thị")
    score: float = 0.0


class AgentMessage(BaseModel):
    request_id: str
    agent: str
    status: Status
    payload: dict[str, Any] = Field(default_factory=dict)
    evidence: list[Evidence] = Field(default_factory=list)
    version: str
    latency_ms: float = 0.0
    error: str | None = None
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="milliseconds"))

    @property
    def ok(self) -> bool:
        return self.status in ("ok", "needs_review")


class UserRequest(BaseModel):
    """Yêu cầu của người dùng gửi vào hệ thống (qua API hoặc giao diện)."""

    patient: dict[str, Any] | None = Field(default=None, description="Đặc trưng thô của bệnh nhân (có thể thiếu xét nghiệm)")
    question: str | None = Field(default=None, description="Câu hỏi tự nhiên (tùy chọn)")
    request_id: str | None = None


def new_request_id() -> str:
    return f"req_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}"
