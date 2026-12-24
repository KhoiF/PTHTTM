"""RL Agent (mở rộng tùy chọn, tài liệu kiến trúc §8): chọn hành động trong môi trường MÔ PHỎNG theo chính sách học bằng
Q-learning. Không tham gia luồng chính của Coordinator, không kê thuốc, không thay đổi điều trị, không dùng cho bệnh nhân thật.
"""

from __future__ import annotations

import numpy as np

from agents.base import BaseAgent
from agents.messages import Evidence
from rl import qlearning
from rl.env import ACTION_VI, ACTIONS, State

DISCLAIMER = "Chỉ là hành động trong môi trường mô phỏng phục vụ học tập; không phải khuyến nghị cho bệnh nhân thật."


class RLAgent(BaseAgent):
    name = "RLAgent"
    version = "1.0-sim"                                                                                                                    
    input_contract = "trạng thái mô phỏng {hba1c_band, adherence, risk}"
    output_contract = "hành động mô phỏng (module giáo dục / khoảng tái khám) + Q-values"

    def process(self, state: dict) -> tuple[str, dict, list[Evidence]]:
        if not qlearning.Q_PATH.exists():
            q, _ = qlearning.train()
            qlearning.save(q)
        q = qlearning.load()
        s = State.from_dict(state)
        values = q[s.index]
        if np.allclose(values, 0):             # trạng thái chưa từng gặp khi huấn luyện: không có chính sách đã học
            return "ok", {"state": s.__dict__, "action": None, "action_vi": "Chưa có chính sách cho trạng thái này",
                          "q_values": {}, "simulation_only": True, "disclaimer": DISCLAIMER}, []
        best = int(np.argmax(values))
        payload = {"state": s.__dict__, "action": ACTIONS[best], "action_vi": ACTION_VI[ACTIONS[best]],
                   "q_values": {a: round(float(v), 3) for a, v in zip(ACTIONS, values)},
                   "simulation_only": True, "disclaimer": DISCLAIMER}
        return "ok", payload, []
