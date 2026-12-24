"""RL Agent (mô phỏng) và API Gateway."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from rl.env import N_ACTIONS, N_STATES, SimulatedPatientEnv, State
from rl.qlearning import evaluate, train


def test_state_index_roundtrip():
    assert all(State.from_index(i).index == i for i in range(N_STATES))


def test_env_episode_has_horizon_and_valid_states():
    env = SimulatedPatientEnv(seed=1)
    s, done, steps = env.reset(), False, 0
    while not done:
        s, r, done = env.step(steps % N_ACTIONS)
        assert 0 <= s < N_STATES and np.isfinite(r)
        steps += 1
    assert steps == env.horizon


def test_q_learning_beats_random_policy():
    q, _ = train(episodes=5000)
    rng = np.random.default_rng(0)
    assert evaluate(lambda s: int(np.argmax(q[s])), 500) > evaluate(lambda s: int(rng.integers(N_ACTIONS)), 500)


@pytest.fixture(scope="module")
def client():
    from api.main import app
    return TestClient(app)


def test_api_lists_agents_with_contracts(client):
    agents = client.get("/api/agents").json()
    names = {a["agent"] for a in agents}
    assert {"PatientDataAgent", "DLPredictionAgent", "RuleBasedAgent", "KGRAGAgent", "ExplanationAgent",
            "MonitoringAgent", "CoordinatorAgent"} <= names
    assert all(a["input"] and a["output"] for a in agents)


@pytest.mark.model
def test_api_invalid_patient_returns_validation_error(client):
    body = client.post("/api/assess", json={"patient": {"gender": "Male", "age": -1}}).json()
    assert body["status"] == "error" and "messages" not in body
    trace = client.get(f"/api/trace/{body['request_id']}").json()
    assert trace["final_status"] == "error"


def test_api_simulate_is_simulation_only(client):
    body = client.post("/api/simulate", json={"state": {"hba1c_band": "high", "adherence": "low", "risk": "high"}}).json()
    assert body["status"] == "ok" and body["payload"]["simulation_only"]


def test_ui_assess_button_matches_form_inputs():
    """Nút "Đánh giá hồ sơ" nhận đúng số ô của form (lỗi cũ: thiếu một tham số nên nút luôn hỏng)."""
    import inspect
    from app.app import build_patient, build_ui, on_assess
    assert len(inspect.signature(on_assess).parameters) == 12
    patient = build_patient("Nữ", "52", "Có", "Không", "current", "", "84", "160", "6,1", "8,0", "mmol/L")
    assert patient == {"gender": "Nữ", "age": "52", "hypertension": "Có", "heart_disease": "Không",
                       "smoking_history": "current", "weight_kg": "84", "height_cm": "160", "HbA1c_level": "6,1",
                       "blood_glucose_level": "8,0", "glucose_unit": "mmol/L"}
    from agents.data_agent import PatientDataAgent
    m = PatientDataAgent().run("t", patient=patient)
    assert m.status == "ok" and m.payload["features"]["blood_glucose_level"] == 144.0
    build_ui()
