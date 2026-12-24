"""Monitoring Agent: ghi vết thực thi của mọi agent (audit) và tổng hợp metric vận hành.

Mỗi yêu cầu ghi một dòng JSON vào runs/trace.jsonl: request_id, đường đi qua các agent, status/latency/version/lỗi của
từng agent, trạng thái cuối, số bằng chứng, có dùng template dự phòng không. metrics() đọc file này để vẽ tab giám sát.
"""

from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path

import pandas as pd

import config
from agents.base import BaseAgent
from agents.messages import AgentMessage, Evidence

_LOCK = threading.Lock()


class MonitoringAgent(BaseAgent):
    name = "MonitoringAgent"
    version = "2.0"
    input_contract = "metadata thực thi của các agent (AgentMessage) + đường đi + kết quả cuối"
    output_contract = "bản ghi audit (đã ghi vào runs/trace.jsonl)"

    def __init__(self, path: Path | None = None, **kwargs):
        super().__init__(**kwargs)
        self.path = Path(path or config.TRACE_PATH)

    # [LUỒNG 10] Monitoring Agent: ghi một dòng JSON vào runs/trace.jsonl (đường đi, trạng thái, độ trễ, phiên bản, lỗi).
    def process(self, request_id: str, messages: list[AgentMessage], route: list[str], final_status: str,
                kind: str, extra: dict | None = None) -> tuple[str, dict, list[Evidence]]:
        agents = [{"agent": m.agent, "status": m.status, "latency_ms": m.latency_ms, "version": m.version,
                   "error": m.error, "n_evidence": len(m.evidence)} for m in messages]
        record = {"request_id": request_id, "timestamp": datetime.now().isoformat(timespec="seconds"), "kind": kind,
                  "route": route, "final_status": final_status, "agents": agents,
                  "total_latency_ms": round(sum(a["latency_ms"] for a in agents), 1),
                  "errors": [a for a in agents if a["status"] == "error"], **(extra or {})}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _LOCK, open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        return "ok", {"audit": record, "trace_path": str(self.path)}, []


def load_trace(path: Path | None = None, last: int | None = None) -> list[dict]:
    path = Path(path or config.TRACE_PATH)
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows[-last:] if last else rows


# [SAU LUỒNG] Tổng hợp metric từ trace cho tab Giám sát và /api/metrics.
def metrics(path: Path | None = None, last: int | None = 200) -> dict:
    """Tổng hợp từ trace: số yêu cầu, tỉ lệ cần xem lại / lỗi, độ trễ trung bình theo agent."""
    rows = load_trace(path, last)
    if not rows:
        return {"requests": 0, "per_agent": pd.DataFrame(), "recent": pd.DataFrame()}
    per_agent = pd.DataFrame([a for r in rows for a in r["agents"]])
    summary = per_agent.groupby("agent").agg(calls=("status", "count"), avg_latency_ms=("latency_ms", "mean"),
                                             p95_latency_ms=("latency_ms", lambda s: s.quantile(0.95)),
                                             errors=("status", lambda s: int((s == "error").sum())),
                                             needs_review=("status", lambda s: int((s == "needs_review").sum())),
                                             version=("version", "last")).round(1).reset_index()
    recent = pd.DataFrame([{"request_id": r["request_id"], "thời điểm": r["timestamp"], "loại": r["kind"],
                            "trạng thái": r["final_status"], "tổng ms": r["total_latency_ms"],
                            "đường đi": " → ".join(r["route"])} for r in rows[-20:]][::-1])
    return {"requests": len(rows),
            "needs_review_rate": round(sum(r["final_status"] == "needs_review" for r in rows) / len(rows), 3),
            "error_rate": round(sum(r["final_status"] == "error" for r in rows) / len(rows), 3),
            "template_fallback_rate": round(sum(bool(r.get("template_fallback")) for r in rows) / len(rows), 3),
            "avg_total_latency_ms": round(sum(r["total_latency_ms"] for r in rows) / len(rows), 1),
            "per_agent": summary, "recent": recent}
