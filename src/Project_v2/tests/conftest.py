"""Cấu hình pytest: thêm src/Project_v2 vào sys.path, bỏ qua test cần Neo4j/Ollama khi dịch vụ không chạy."""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@lru_cache
def neo4j_ready() -> bool:
    try:
        from kb.init_db import counts
        from kb.load_neo4j import get_driver
        with get_driver() as driver:
            return counts(driver)["nodes"] > 0
    except Exception:
        return False


@lru_cache
def ollama_ready() -> bool:
    try:
        import ollama

        import config
        return config.LLM_MODEL in [m.model for m in ollama.Client(host=config.OLLAMA_HOST).list().models]
    except Exception:
        return False


@lru_cache
def model_ready() -> bool:
    from dl import predictor
    return predictor.available()


def pytest_collection_modifyitems(config, items):
    for item in items:
        if "neo4j" in item.keywords and not neo4j_ready():
            item.add_marker(pytest.mark.skip(reason="Neo4j chưa chạy hoặc KG chưa nạp"))
        if "ollama" in item.keywords and not ollama_ready():
            item.add_marker(pytest.mark.skip(reason="Ollama chưa chạy"))
        if "model" in item.keywords and not model_ready():
            item.add_marker(pytest.mark.skip(reason="chưa có dl/models/best_*.sav"))


@pytest.fixture
def full_patient():
    return {"gender": "Female", "age": 52, "hypertension": 1, "heart_disease": 0, "smoking_history": "current",
            "bmi": 31.2, "HbA1c_level": 6.8, "blood_glucose_level": 153}
