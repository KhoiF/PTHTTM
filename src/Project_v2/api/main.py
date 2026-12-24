"""API Gateway (tầng API and Data Processing): nhận yêu cầu, chuyển cho Coordinator Agent, trả kết quả có cấu trúc.

    python -m api.main          →  API: http://127.0.0.1:8020/docs    Giao diện: http://127.0.0.1:8020/ui

| Phương thức | Đường dẫn               | Việc                                                             |
|-------------|-------------------------|------------------------------------------------------------------|
| POST        | /api/assess             | hồ sơ bệnh nhân (+ câu hỏi tùy chọn) → báo cáo hỗ trợ quyết định |
| POST        | /api/ask                | câu hỏi kiến thức → câu trả lời có nguồn                         |
| GET         | /api/trace/{request_id} | bản ghi audit của một yêu cầu (Monitoring Agent)                 |
| GET         | /api/metrics            | metric vận hành tổng hợp từ trace                                |
| GET         | /api/health             | tình trạng Neo4j, Ollama, mô hình DL                             |
| GET         | /api/model-card         | model card của mô hình DL                                        |
| GET         | /api/agents             | danh sách agent và hợp đồng vào/ra                               |
| POST        | /api/simulate           | RL Agent (chỉ môi trường mô phỏng)                               |
"""

from __future__ import annotations

import json
from functools import lru_cache

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

import config
from agents.messages import UserRequest

app = FastAPI(title="Diabetes Decision Support MAS", version="2.0",
              description="Hệ đa agent lai hỗ trợ quyết định bệnh tiểu đường (học tập/nghiên cứu, không phải chẩn đoán).")


@lru_cache
def coordinator():
    from agents.coordinator import Coordinator

    return Coordinator()


class AssessRequest(BaseModel):
    patient: dict = Field(description="Đặc trưng bệnh nhân: gender, age, hypertension, heart_disease, smoking_history, "
                                      "bmi (hoặc weight_kg + height_cm), HbA1c_level, blood_glucose_level, glucose_unit")
    question: str | None = None
    include_messages: bool = Field(default=False, description="Trả kèm toàn bộ AgentMessage")


class AskRequest(BaseModel):
    question: str
    include_messages: bool = False


class SimulateRequest(BaseModel):
    state: dict = Field(default_factory=lambda: {"risk": "high", "adherence": "low", "hba1c_band": "high"})


def _public(result: dict, include_messages: bool) -> dict:
    return result if include_messages else {k: v for k, v in result.items() if k != "messages"}


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/ui")


# [LUỒNG 1c] ĐIỂM VÀO qua API: POST /api/assess {patient, question?} → Coordinator.run() → trả kết quả JSON.
@app.post("/api/assess")
def assess(body: AssessRequest) -> dict:
    return _public(coordinator().run(UserRequest(patient=body.patient, question=body.question)), body.include_messages)


# [LUỒNG 1d] ĐIỂM VÀO qua API: POST /api/ask {question} → Coordinator.run() (không có hồ sơ).
@app.post("/api/ask")
def ask(body: AskRequest) -> dict:
    if not body.question.strip():
        raise HTTPException(400, "question rỗng")
    return _public(coordinator().run(UserRequest(question=body.question)), body.include_messages)


# [SAU LUỒNG] Đọc lại bản ghi audit mà Monitoring Agent đã ghi ở LUỒNG 10.
@app.get("/api/trace/{request_id}")
def trace(request_id: str) -> dict:
    from agents.monitoring_agent import load_trace

    for record in reversed(load_trace()):
        if record["request_id"] == request_id:
            return record
    raise HTTPException(404, f"không có trace của {request_id}")


@app.get("/api/metrics")
def metrics() -> dict:
    from agents.monitoring_agent import metrics as compute

    m = compute()
    return {k: (v.to_dict(orient="records") if hasattr(v, "to_dict") else v) for k, v in m.items()}


@app.get("/api/health")
def health() -> dict:
    status = {}
    try:
        from kb.init_db import counts
        from kb.load_neo4j import get_driver
        with get_driver() as driver:
            status["neo4j"] = {"ok": True, "label": config.KG_LABEL, **counts(driver)}
    except Exception as exc:
        status["neo4j"] = {"ok": False, "error": str(exc)[:200]}
    try:
        import ollama
        models = [m.model for m in ollama.Client(host=config.OLLAMA_HOST).list().models]
        status["ollama"] = {"ok": config.LLM_MODEL in models, "models": models}
    except Exception as exc:
        status["ollama"] = {"ok": False, "error": str(exc)[:200]}
    from dl import predictor
    status["dl_model"] = {"ok": predictor.available()}
    if status["dl_model"]["ok"]:
        status["dl_model"]["versions"] = {fs: predictor.load_bundle(fs)["version"] for fs in ("full", "screening")}
    status["ok"] = all(v["ok"] for v in status.values() if isinstance(v, dict))
    return status


@app.get("/api/model-card")
def model_card() -> dict:
    path = config.MODELS_DIR / "model_card.json"
    if not path.exists():
        raise HTTPException(404, "chưa có model_card.json (chạy dl/train_dl.ipynb)")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/agents")
def agents() -> list[dict]:
    c = coordinator()
    items = [c.data_agent, c.dl_agent, c.rule_agent, c.kg_agent, c.treatment_agent, c.explanation_agent, c.monitoring_agent]
    out = [{"agent": a.name, "version": a.current_version(), "input": a.input_contract, "output": a.output_contract}
           for a in items]
    out.append({"agent": c.name, "version": c.version, "input": "yêu cầu người dùng", "output": "kết quả tổng hợp y_system"})
    return out


@app.post("/api/simulate")
def simulate(body: SimulateRequest) -> dict:
    from agents.rl_agent import RLAgent

    message = RLAgent().run("sim", state=body.state)
    return message.model_dump()


# [KHỞI ĐỘNG] Chạy một lần khi bật server, trước mọi yêu cầu: tạo Coordinator, nạp mô hình, chỉ mục BM25, LLM.
def warm_up() -> None:
    """Khởi tạo Coordinator và nạp sẵn mô hình dự đoán, chỉ mục BM25, LLM ngay ở luồng chính khi server khởi động.
    Nạp lười trong luồng worker của server làm yêu cầu đầu tiên kẹt rất lâu (đã gặp: thư viện ML được import lần đầu
    trong luồng phụ). Giao diện Gradio dùng chung đối tượng Coordinator này."""
    import threading

    from app import app as ui
    from dl import predictor
    from retrieval import hybrid

    ui._COORDINATOR = coordinator()
    if predictor.available():
        for feature_set in ("full", "screening"):
            predictor.load_bundle(feature_set)
            predictor._explainer(feature_set)
    try:
        hybrid._bm25_index()
    except Exception as exc:                 # Neo4j chưa chạy: vẫn khởi động, agent sẽ báo lỗi khi được gọi
        print("Bỏ qua nạp BM25:", exc)

    def warm_llm():
        try:
            from agents.base import default_llm
            default_llm().chat([{"role": "user", "content": "ok"}])
        except Exception:
            pass

    threading.Thread(target=warm_llm, daemon=True).start()


def create_app() -> FastAPI:
    import gradio as gr

    from app.app import CSS, THEME, build_ui

    warm_up()
    return gr.mount_gradio_app(app, build_ui(), path="/ui", theme=THEME, css=CSS)


if __name__ == "__main__":
    uvicorn.run(create_app(), host=config.API_HOST, port=config.API_PORT)
