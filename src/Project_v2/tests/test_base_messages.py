"""Hợp đồng message và BaseAgent: lỗi và quá thời gian trả về status=error, không ném ra ngoài."""

import time

from agents.base import BaseAgent
from agents.messages import AgentMessage


class Boom(BaseAgent):
    name = "Boom"

    def process(self, **_):
        raise ValueError("hỏng")


class Slow(BaseAgent):
    name = "Slow"

    def process(self, **_):
        time.sleep(2)
        return "ok", {}, []


class Fine(BaseAgent):
    name = "Fine"

    def process(self, x):
        return "ok", {"y": x * 2, "_version": "fine-v9"}, []


def test_exception_becomes_error_message():
    m = Boom().run("r1")
    assert isinstance(m, AgentMessage) and m.status == "error" and "hỏng" in m.error and not m.ok


def test_timeout_becomes_error_message():
    m = Slow(timeout_s=0.3).run("r1")
    assert m.status == "error" and "quá thời gian" in m.error


def test_message_fields_match_contract():
    m = Fine().run("r1", x=2)
    data = m.model_dump()
    for key in ("request_id", "agent", "status", "payload", "evidence", "version"):
        assert key in data
    assert m.payload == {"y": 4} and m.version == "fine-v9" and m.latency_ms >= 0
