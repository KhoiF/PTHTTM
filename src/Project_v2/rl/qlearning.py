"""Q-learning dạng bảng: π* = argmax_π E_π[Σ γ^t r_t], cập nhật Q(s,a) ← Q(s,a) + α[r + γ max_a' Q(s',a') − Q(s,a)].

    python -m rl.qlearning      # huấn luyện và ghi rl/q_table.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rl.env import ACTIONS, N_ACTIONS, N_STATES, SimulatedPatientEnv, State

Q_PATH = Path(__file__).resolve().parent / "q_table.json"


def train(episodes: int = 20000, alpha: float = 0.1, gamma: float = 0.9, eps_start: float = 1.0, eps_end: float = 0.05,
          seed: int = 42) -> tuple[np.ndarray, list[float]]:
    env, rng = SimulatedPatientEnv(seed=seed), np.random.default_rng(seed)
    q = np.zeros((N_STATES, N_ACTIONS))
    returns = []
    for ep in range(episodes):
        eps = eps_end + (eps_start - eps_end) * max(0.0, 1 - ep / (0.7 * episodes))
        s, done, total = env.reset(), False, 0.0
        while not done:
            a = int(rng.integers(N_ACTIONS)) if rng.random() < eps else int(np.argmax(q[s]))
            s2, r, done = env.step(a)
            target = r + (0.0 if done else gamma * q[s2].max())
            q[s, a] += alpha * (target - q[s, a])
            s, total = s2, total + r
        returns.append(total)
    return q, returns


def evaluate(policy, episodes: int = 2000, seed: int = 7) -> float:
    """Tổng phần thưởng trung bình của một chính sách policy(state_index) -> action trên các episode mới."""
    env, total = SimulatedPatientEnv(seed=seed), 0.0
    for _ in range(episodes):
        s, done = env.reset(), False
        while not done:
            s, r, done = env.step(policy(s))
            total += r
    return total / episodes


def save(q: np.ndarray, path: Path = Q_PATH, meta: dict | None = None) -> None:
    path.write_text(json.dumps({"actions": ACTIONS, "q": q.round(4).tolist(), "meta": meta or {}}, ensure_ascii=False),
                    encoding="utf-8")


def load(path: Path = Q_PATH) -> np.ndarray:
    return np.array(json.loads(path.read_text(encoding="utf-8"))["q"])


def policy_table(q: np.ndarray) -> list[dict]:
    """Chính sách tham lam theo Q. Trạng thái có mọi Q = 0 là trạng thái chưa từng gặp trong mô phỏng → không có hành động."""
    return [{**State.from_index(s).__dict__,
             "action": None if np.allclose(q[s], 0) else ACTIONS[int(np.argmax(q[s]))], "q_max": round(float(q[s].max()), 3)}
            for s in range(N_STATES)]


if __name__ == "__main__":
    q, returns = train()
    rng = np.random.default_rng(0)
    scores = {"q_learning": evaluate(lambda s: int(np.argmax(q[s]))),
              "random": evaluate(lambda s: int(rng.integers(N_ACTIONS))),
              "always_followup_3m": evaluate(lambda s: ACTIONS.index("followup_3m"))}
    save(q, meta={"episodes": len(returns), "eval_return": scores})
    print(scores)
