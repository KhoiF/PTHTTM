"""Môi trường MÔ PHỎNG cho RL Agent (tài liệu kiến trúc §8): M_RL = (S, A, P, R, γ).

Đây là mô phỏng tổng hợp phục vụ học tập, KHÔNG dựa trên dữ liệu lâm sàng và KHÔNG dùng cho bệnh nhân thật.
- S: (mức HbA1c mô phỏng: bình thường / tiền ĐTĐ / cao) × (mức tuân thủ: thấp / cao) × (mức nguy cơ: thấp / TB / cao)
  → 18 trạng thái rời rạc.
- A: chọn module giáo dục (ăn uống, vận động, tự theo dõi) hoặc khoảng tái khám mô phỏng (1, 3, 6 tháng).
  Không có hành động nào về thuốc hay điều trị.
- P(s'|s,a): xác suất chuyển trạng thái do người viết đặt ra (bảng bên dưới), mỗi bước là một tháng.
- R(s,a,s'): +1 khi HbA1c mô phỏng cải thiện, −1 khi xấu đi, −0,2 mỗi tháng ở mức cao, trừ chi phí hành động.
- γ: hệ số chiết khấu (mặc định 0,9); một episode dài 12 bước (12 tháng).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HBA1C = ["normal", "pre", "high"]
ADHERENCE = ["low", "high"]
RISK = ["low", "medium", "high"]
ACTIONS = ["edu_diet", "edu_exercise", "edu_monitoring", "followup_1m", "followup_3m", "followup_6m"]
ACTION_VI = {"edu_diet": "Module giáo dục: chế độ ăn", "edu_exercise": "Module giáo dục: vận động",
             "edu_monitoring": "Module giáo dục: tự theo dõi đường huyết", "followup_1m": "Tái khám mô phỏng sau 1 tháng",
             "followup_3m": "Tái khám mô phỏng sau 3 tháng", "followup_6m": "Tái khám mô phỏng sau 6 tháng"}
COST = {"edu_diet": 0.05, "edu_exercise": 0.05, "edu_monitoring": 0.05, "followup_1m": 0.35, "followup_3m": 0.15,
        "followup_6m": 0.05}
# Xác suất hành động nâng mức tuân thủ lên "cao" (tùy mức HbA1c: module phù hợp hiệu quả hơn)
ADHERENCE_GAIN = {"edu_diet": {"normal": 0.15, "pre": 0.35, "high": 0.30},
                  "edu_exercise": {"normal": 0.25, "pre": 0.30, "high": 0.20},
                  "edu_monitoring": {"normal": 0.05, "pre": 0.20, "high": 0.40},
                  "followup_1m": {"normal": 0.10, "pre": 0.40, "high": 0.60},
                  "followup_3m": {"normal": 0.10, "pre": 0.30, "high": 0.40},
                  "followup_6m": {"normal": 0.05, "pre": 0.15, "high": 0.20}}
ADHERENCE_DECAY = 0.15                         # tuân thủ cao tự giảm về thấp
IMPROVE = {"high": 0.35, "low": 0.05}          # xác suất HbA1c giảm một mức theo mức tuân thủ
WORSEN = {"high": 0.05, "low": 0.25}           # xác suất HbA1c tăng một mức


@dataclass(frozen=True)
class State:
    hba1c: str
    adherence: str
    risk: str

    @property
    def index(self) -> int:
        return (HBA1C.index(self.hba1c) * len(ADHERENCE) + ADHERENCE.index(self.adherence)) * len(RISK) + RISK.index(self.risk)

    @staticmethod
    def from_index(i: int) -> "State":
        r, rest = i % len(RISK), i // len(RISK)
        a, h = rest % len(ADHERENCE), rest // len(ADHERENCE)
        return State(HBA1C[h], ADHERENCE[a], RISK[r])

    @staticmethod
    def from_dict(d: dict) -> "State":
        band = {"hba1c_band": d.get("hba1c_band", d.get("hba1c", "pre"))}
        return State(band["hba1c_band"] if band["hba1c_band"] in HBA1C else "pre",
                     d.get("adherence") if d.get("adherence") in ADHERENCE else "low",
                     d.get("risk") if d.get("risk") in RISK else "medium")


N_STATES = len(HBA1C) * len(ADHERENCE) * len(RISK)
N_ACTIONS = len(ACTIONS)


class SimulatedPatientEnv:
    """Môi trường kiểu Gym tối giản: reset() → s, step(a) → (s', r, done)."""

    def __init__(self, horizon: int = 12, seed: int | None = None):
        self.horizon = horizon
        self.rng = np.random.default_rng(seed)
        self.state: State | None = None
        self.t = 0

    def reset(self, state: State | None = None) -> int:
        self.state = state or State(self.rng.choice(HBA1C, p=[0.3, 0.4, 0.3]), "low", self.rng.choice(RISK))
        self.t = 0
        return self.state.index

    def step(self, action: int) -> tuple[int, float, bool]:
        name, s = ACTIONS[action], self.state
        adherence = s.adherence
        if adherence == "low" and self.rng.random() < ADHERENCE_GAIN[name][s.hba1c]:
            adherence = "high"
        elif adherence == "high" and self.rng.random() < ADHERENCE_DECAY:
            adherence = "low"
        level = HBA1C.index(s.hba1c)
        roll = self.rng.random()
        if roll < IMPROVE[adherence] and level > 0:
            level -= 1
        elif roll > 1 - WORSEN[adherence] and level < 2:
            level += 1
        new_hba1c = HBA1C[level]
        risk = RISK[min(2, max(0, level + (0 if adherence == "high" else 1) - 1 + (1 if s.risk == "high" else 0)))]
        reward = (HBA1C.index(s.hba1c) - level) * 1.0 - (0.2 if new_hba1c == "high" else 0.0) - COST[name]
        self.state = State(new_hba1c, adherence, risk)
        self.t += 1
        return self.state.index, reward, self.t >= self.horizon
