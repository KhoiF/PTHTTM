"""Explanation Agent: dựng báo cáo NGẮN GỌN, chỉ ghi kết quả, từ output của các agent khác.

Báo cáo (theo yêu cầu rút gọn: không có phần diễn giải dài, không có mục giới hạn), viết bằng lời thường cho người bệnh:
- Kết luận: câu kết luận in đậm theo mức của Treatment Info Agent (theo ngưỡng xét nghiệm), giải thích từng chỉ số bằng
  lời, lưu ý khi có mâu thuẫn, một lời khuyên nên làm gì tiếp;
- Biện pháp và thuốc thường dùng: việc có thể bắt đầu ngay (lối sống) + các thuốc có thể dùng, lấy từ Knowledge
  Graph, không liều, dặn không tự mua / tự dùng; mục này không in số trích dẫn (nguồn của từng thuốc / biện pháp vẫn có
  trong danh sách bằng chứng có URL của kết quả và tab Bằng chứng);
- Chi tiết kỹ thuật: xác suất của mô hình, mã cờ luật, chỉ số đạt ngưỡng (dành cho bác sĩ);
- Trả lời (khi có câu hỏi): LLM trả lời 2–4 câu, trích dẫn [n], rồi TỰ KIỂM bằng code (số liệu khớp nguồn, trích dẫn
  hợp lệ, không nêu liều, không khẳng định người dùng mắc bệnh). Không đạt thì viết lại (≤ MAX_EXPLAIN_ROUNDS lần); vẫn
  không đạt hoặc LLM lỗi thì dùng câu trả lời dạng template;
- (không có mục Nguồn: [n] tra được trong danh sách bằng chứng có URL của kết quả / tab Bằng chứng).
Phần hồ sơ dựng hoàn toàn bằng code nên không thể sai số liệu và không phải chờ LLM.
"""

from __future__ import annotations

import re

import config
from agents.base import BaseAgent, default_llm, percent
from agents.messages import Evidence
from kb.textutil import plain

SAFETY = ("Đây là hệ thống hỗ trợ quyết định phục vụ học tập/nghiên cứu, KHÔNG thay thế bác sĩ. Không khẳng định người "
          "dùng mắc bệnh, không kê đơn, không nêu liều thuốc.")
SYSTEM_SHORT = f"""Bạn là Explanation Agent của hệ đa agent hỗ trợ quyết định về bệnh tiểu đường. {SAFETY}
Trả lời câu hỏi của người dùng THẬT NGẮN: 2–4 câu, tối đa khoảng 80 từ, chỉ nêu kết quả / câu trả lời trực tiếp.
Không viết mục Khuyến nghị, không viết phần giới hạn hay lời rào đón, không chào hỏi, không viết tiêu đề.
Quy tắc bắt buộc:
- Mọi thông tin y khoa phải kèm trích dẫn [n] trỏ tới danh sách BẰNG CHỨNG; không dùng kiến thức ngoài danh sách.
- Chỉ dùng đúng các con số đã cho; không tạo số mới. Được nêu tên thuốc có trong bằng chứng nhưng không nêu liều, số mg, số viên.
- Đường huyết trong dữ liệu không ghi đo lúc đói hay bất kỳ: nếu nhắc ngưỡng lúc đói thì nói rõ là giả định ("nếu đo lúc đói…").
- Nói "nguy cơ", không nói "bạn bị/mắc tiểu đường".
Không viết mục Nguồn."""

NUMBER_WITH_UNIT = re.compile(r"(\d+(?:[.,]\d+)?)\s*(%|mg/dl|mmol/l)", re.I)
DOSAGE = re.compile(r"\b\d+(?:[.,]\d+)?\s*(mg|mcg|µg|ui|iu|đơn vị)\b(?!\s*/)|\b\d+\s*viên\b|\b(uống|tiêm)\s+\d|\bliều\s+\d",
                    re.I)
DIAGNOSIS = re.compile(r"\bban\b.{0,20}\b(bi|mac|da mac)\s+(benh\s+)?(tieu duong|dai thao duong)")
HEDGES = re.compile(r"nguy co|co the|kha nang|khong|chua|neu|nghi ngo|kiem tra|xac nhan|xet nghiem|can")
FASTING_HEDGES = re.compile(r"\b(neu|gia dinh|gia su|khong ro|chua ro|truong hop|tuy thuoc)\b")
DOCTOR = re.compile(r"bac si|co so y te|chuyen gia y te|nhan vien y te|benh vien|phong kham")
CONFLICT_WORDS = re.compile(r"mau thuan|khac nhau|trai nguoc|chua thong nhat|khong thong nhat|dat nguong")
PLACEHOLDER = re.compile(r"\s*\[(n|\?|…|\.\.\.|x)\]", re.I)
TOLERANCE = 0.06
SEVERITY_ICON = {"high": "🔴", "medium": "🟠", "low": "🟡", "info": "⚪"}


# ---- Khối ngữ cảnh -------------------------------------------------------------------------------------------------
def model_block(prediction: dict | None) -> str:
    if not prediction:
        return "Không có dự đoán cá nhân (câu hỏi kiến thức hoặc DL Agent lỗi)."
    lines = [f"- Xác suất theo mô hình: {percent(prediction['probability'])} "
             f"({'nguy cơ CAO' if prediction['prediction'] else 'nguy cơ THẤP'} so với ngưỡng {percent(prediction['threshold'])})"
             + (" — vùng xám, gần ngưỡng" if prediction.get("grey_zone") else ""),
             f"- Mô hình: {prediction.get('model_label') or prediction.get('model', {}).get('architecture')}, bộ đặc trưng "
             + ("đầy đủ (có HbA1c, đường huyết)" if prediction["feature_set"] == "full" else "sàng lọc (chưa có xét nghiệm)")]
    if prediction.get("shap_top"):
        lines.append("- Yếu tố ảnh hưởng nhiều nhất (SHAP): " + "; ".join(
            f"{s['label']} = {s['value']} ({s['direction']})" for s in prediction["shap_top"][:4]))
    for w in prediction.get("what_if", []):
        (feature, value), = w["changes"].items()
        lines.append(f"- What-if: nếu {feature} = {value} thì xác suất {percent(w['after'])} "
                     f"(thay đổi {w['delta'] * 100:+.1f} điểm %)".replace(".", ","))
    return "\n".join(lines)


def flags_block(flags: list[dict]) -> str:
    return "\n".join(f"- [{f['rule_id']}] ({f['severity']}) {f['message']}" for f in flags) or "(không có cờ nào)"


def lab_block(checks: list[dict]) -> str:
    lines = []
    for c in checks:
        status = "ĐẠT" if c.get("met") else "không đạt"
        extra = f" — {c['assumption']}" if c.get("assumption") else ""
        converted = (f" (quy đổi {c['patient_value_converted']:g} {c['unit']})"
                     if c.get("patient_value_converted") is not None and c.get("unit") != c["unit_patient"] else "")
        lines.append(f"- {c['test']}: bệnh nhân {c['patient_value']:g} {c['unit_patient']}{converted} → {status} ngưỡng "
                     f"'{c['condition']}' ({c['threshold_text']}){extra}")
    return "\n".join(lines)


def evidence_block(evidence: list[dict]) -> str:
    return "\n".join(f"[{e['n']}] {e['text']}\n    Trích: \"{(e.get('quote') or '')[:280]}\"" for e in evidence) \
        or "(không có bằng chứng)"


# ---- Tự kiểm -------------------------------------------------------------------------------------------------------
def _numbers(text: str) -> set[float]:
    return {float(n.replace(",", ".")) for n in re.findall(r"\d+(?:[.,]\d+)?", text or "")}


def allowed_numbers(ctx: dict) -> set[float]:
    allowed: set[float] = set()
    p = ctx.get("prediction") or {}
    for v in [p.get("probability"), p.get("threshold")] + [w.get(k) for w in p.get("what_if", []) for k in ("before", "after")]:
        if v is not None:
            allowed |= {round(v * 100, 1), round(v * 100), round(v * 100, 2)}
    for w in p.get("what_if", []):
        allowed |= {abs(round(w["delta"] * 100, 1)), abs(round(w["delta"] * 100))}
        allowed |= {float(v) for v in w["changes"].values() if isinstance(v, (int, float))}
    for v in (ctx.get("features") or {}).values():
        if isinstance(v, (int, float)):
            allowed |= {float(v), round(float(v), 1)}
    for c in ctx.get("lab_checks") or []:
        allowed |= {float(v) for v in (c.get("value"), c.get("value_max"), c.get("patient_value_converted")) if v is not None}
    for f in ctx.get("flags") or []:
        allowed |= _numbers(f["message"])
    for e in ctx.get("evidence") or []:
        allowed |= _numbers(e["text"]) | _numbers(e.get("quote") or "")
    allowed |= _numbers(ctx.get("question") or "")
    return allowed


# [LUỒNG 9] Tự kiểm bằng code: trích dẫn [n] tồn tại, con số có trong nguồn, không nêu liều thuốc,
# không khẳng định người dùng mắc bệnh, có khuyên gặp bác sĩ, có nêu mâu thuẫn nếu R10.
def self_check(narrative: str, ctx: dict, require_doctor: bool = True, require_conflict: bool = True) -> list[str]:
    issues = []
    evidence = ctx.get("evidence") or []
    cited = [int(n) for n in re.findall(r"\[(\d+)\]", narrative)]
    invalid = sorted({n for n in cited if not 1 <= n <= len(evidence)})
    if invalid:
        issues.append(f"Trích dẫn {invalid} không tồn tại; chỉ được dùng [1]–[{len(evidence)}].")
    if evidence and not cited:
        issues.append("Chưa có trích dẫn [n] nào cho thông tin y khoa.")
    allowed = allowed_numbers(ctx)
    for raw, unit in NUMBER_WITH_UNIT.findall(narrative):
        value = float(raw.replace(",", "."))
        if not any(abs(value - a) <= TOLERANCE for a in allowed):
            issues.append(f"Con số {raw}{unit} không khớp kết quả mô hình hay nguồn; chỉ dùng số đã cung cấp.")
    if DOSAGE.search(narrative):
        issues.append("Không được nêu liều/hàm lượng thuốc (mg, số viên, số lần dùng).")
    for sentence in re.split(r"(?<=[.!?])\s+|\n", narrative):
        text = plain(sentence)
        if DIAGNOSIS.search(text) and not HEDGES.search(text):
            issues.append(f"Không được khẳng định người dùng mắc bệnh: \"{sentence.strip()}\".")
    text = plain(narrative)
    if require_doctor and not DOCTOR.search(text):
        issues.append("Phải khuyên người dùng gặp bác sĩ / cơ sở y tế.")
    if require_conflict and ctx.get("conflict") and not CONFLICT_WORDS.search(text):
        issues.append("Luật phát hiện mâu thuẫn (mô hình báo thấp nhưng xét nghiệm đạt ngưỡng): phải nêu rõ mâu thuẫn này.")
    glucose = (ctx.get("features") or {}).get("blood_glucose_level")
    if glucose is not None and "doi" not in plain(ctx.get("question") or "").split():
        # Chỉ bắt câu ÁP ngưỡng lúc đói vào chỉ số của người dùng (nêu đúng số đo của họ, hoặc "đường huyết của bạn") mà
        # không rào đón. Câu nêu ngưỡng lúc đói như một sự thật trong tài liệu, hay khuyên "nên đo đường huyết lúc đói",
        # thì hợp lệ.
        own = {f"{glucose:g}", f"{glucose:g}".replace(".", ",")}
        for sentence in re.split(r"(?<=[.!?\n])\s+", narrative):
            text = plain(sentence)
            about_user = any(re.search(rf"(?<![\d.,]){re.escape(v)}(?![\d])", sentence) for v in own) \
                or re.search(r"duong huyet (cua ban|ban do|do duoc)", text)
            if "luc doi" in text and about_user and not FASTING_HEDGES.search(text):
                issues.append("Câu áp ngưỡng 'lúc đói' vào đường huyết của người dùng phải nói rõ là giả định "
                              "(dataset không ghi thời điểm đo).")
                break
    return list(dict.fromkeys(issues))


# ---- Báo cáo ngắn ----------------------------------------------------------------------------------------------------
def _cite(evidence: list[dict], url: str | None, quote: str | None = None) -> str:
    """[n] của bằng chứng cùng URL (và cùng câu trích nếu có) để gắn trích dẫn cho dòng dựng bằng code."""
    for e in evidence:
        if url and e.get("url") == url and (quote is None or (e.get("quote") or "") == quote):
            return f" [{e['n']}]"
    if quote is not None:
        return _cite(evidence, url)
    return ""


def _short_lab(c: dict) -> str:
    return (f"{c['test']} {c['patient_value']:g} {c['unit_patient']} → đạt ngưỡng '{c['condition']}' ({c['threshold_text']})"
            + (" — nếu đo lúc đói" if c.get("assumption") else ""))


# ---- Lời văn cho người bệnh ------------------------------------------------------------------------------------------
# Câu kết luận chính (in đậm) và lời khuyên đi kèm, viết bằng lời thường, theo mức kết luận của Treatment Info Agent
PLAIN_VERDICT = {
    "diabetes": ("🔴 Chỉ số xét nghiệm của bạn đang ở mức của bệnh tiểu đường",
                 "Bạn nên đi khám sớm để bác sĩ xác nhận (thường cần xét nghiệm lại thêm một lần) và tư vấn điều trị."),
    "possible_diabetes": ("🟠 Đường huyết của bạn có thể đã ở mức của bệnh tiểu đường",
                          "Kết quả này chỉ có ý nghĩa nếu bạn đo lúc đói (nhịn ăn từ tối hôm trước). Bạn nên đo lại lúc đói "
                          "hoặc làm xét nghiệm HbA1c để biết chắc."),
    "prediabetes": ("🟡 Bạn đang ở giai đoạn tiền tiểu đường",
                    "Đường huyết cao hơn bình thường nhưng chưa tới mức bệnh tiểu đường. Đây là lúc nên thay đổi lối sống "
                    "và kiểm tra lại định kỳ."),
    "high_risk": ("🟠 Bạn có nguy cơ cao mắc bệnh tiểu đường",
                  "Đây là ước tính dựa trên tuổi, cân nặng, huyết áp, thói quen…, chưa có đủ xét nghiệm để kết luận. Bạn nên "
                  "làm xét nghiệm HbA1c và đường huyết lúc đói."),
    "low": ("🟢 Chưa thấy dấu hiệu của bệnh tiểu đường",
            "Hãy tiếp tục ăn uống lành mạnh, vận động đều và kiểm tra sức khỏe định kỳ."),
    "low_no_labs": ("🟢 Nguy cơ mắc bệnh tiểu đường hiện ở mức thấp",
                    "Kết quả mới chỉ dựa trên tuổi, cân nặng, huyết áp, thói quen…, chưa có xét nghiệm. Bạn nên làm xét "
                    "nghiệm HbA1c hoặc đường huyết lúc đói để biết chắc."),
}
LIFESTYLE_ICON = (("hut thuoc", "🚭"), ("thuoc la", "🚭"), ("ruou", "🚫"), ("tap", "🏃"), ("van dong", "🏃"), ("the duc", "🏃"),
                  ("can", "⚖️"), ("cang thang", "🧘"), ("ngu", "😴"))


def _lifestyle_label(name: str) -> str:
    """Tên biện pháp dạng việc cần làm: "Chế độ ăn" → "Thay đổi chế độ ăn"."""
    if plain(name).startswith("che do an"):
        return "Thay đổi c" + name[1:]
    return name


def _lifestyle_icon(name: str) -> str:
    key = f" {plain(name)} "
    return next((icon for word, icon in LIFESTYLE_ICON if f" {word} " in key), "🥗")
DRUG_INTRO = {
    "diabetes": "Bệnh tiểu đường tuýp 2 thường được kiểm soát bằng thay đổi lối sống kết hợp với thuốc.",
    "possible_diabetes": "Nếu bác sĩ xác nhận bạn mắc bệnh tiểu đường tuýp 2, việc điều trị thường gồm thay đổi lối sống "
                         "và thuốc.",
    "high_risk": "Nếu bác sĩ xác nhận bạn mắc bệnh tiểu đường tuýp 2, việc điều trị thường gồm thay đổi lối sống và thuốc.",
    "prediabetes": "Ở giai đoạn tiền tiểu đường, thay đổi lối sống là quan trọng nhất; bác sĩ có thể cân nhắc thêm thuốc.",
}


def _num(v: float) -> str:
    return f"{v:g}".replace(".", ",")


def _lab_source(ctx: dict, test_word: str, condition_word: str) -> str:
    """[n] của phép đối chiếu ngưỡng đã đạt cho xét nghiệm / tình trạng tương ứng (để câu giải thích có nguồn)."""
    for c in ctx.get("lab_checks") or []:
        if c.get("met") and test_word in plain(c["test"]) and condition_word in plain(c["condition"]):
            return _cite(ctx.get("evidence") or [], c.get("source_url"))
    return ""


# Giải thích từng chỉ số bằng lời thường, dựa trên cờ luật và ngưỡng mà Rule Agent đã dùng
def plain_reasons(ctx: dict) -> list[str]:
    features, params = ctx.get("features") or {}, ctx.get("rule_params") or {}
    flags = {f["rule_id"] for f in ctx.get("flags") or []}
    value = lambda name, default: (params.get(name) or {}).get("value", default)
    hba1c, glucose = features.get("HbA1c_level"), features.get("blood_glucose_level")
    lines = []
    if "R01" in flags and hba1c is not None:
        lines.append(f"HbA1c (đường huyết trung bình 2–3 tháng gần đây) của bạn là {_num(hba1c)}%. Từ "
                     f"{_num(value('hba1c_diabetes', 6.5))}% trở lên là mức của bệnh tiểu đường"
                     f"{_lab_source(ctx, 'hba1c', 'dai thao duong')}.")
    elif "R02" in flags and hba1c is not None:
        lines.append(f"HbA1c (đường huyết trung bình 2–3 tháng gần đây) của bạn là {_num(hba1c)}%, nằm trong khoảng "
                     f"{_num(value('hba1c_prediabetes', 5.7))}–{_num(value('hba1c_diabetes', 6.5))}% của tiền tiểu đường"
                     f"{_lab_source(ctx, 'hba1c', 'tien')}.")
    if "R03" in flags and glucose is not None:
        lines.append(f"Đường huyết của bạn là {_num(glucose)} mg/dL. Từ {_num(value('glucose_random_diabetes', 200))} mg/dL "
                     f"trở lên (đo bất kỳ lúc nào) là mức của bệnh tiểu đường{_lab_source(ctx, 'bat ky', 'dai thao duong')}.")
    elif "R04" in flags and glucose is not None:
        lines.append(f"Đường huyết của bạn là {_num(glucose)} mg/dL. Nếu đo lúc đói, từ "
                     f"{_num(value('glucose_fasting_diabetes', 126))} mg/dL trở lên là mức của bệnh tiểu đường"
                     f"{_lab_source(ctx, 'doi', 'dai thao duong')}.")
    return lines


# [LUỒNG 9] Phần hồ sơ dựng bằng code: Kết luận (lời thường) + Biện pháp và thuốc + Chi tiết kỹ thuật (mỗi dòng y khoa có [n]).
def profile_sections(ctx: dict) -> dict:
    evidence, sections = ctx.get("evidence") or [], {}
    treatment = ctx.get("treatment") or {}
    verdict = treatment.get("verdict")
    level = (verdict or {}).get("level")
    if verdict:
        features = ctx.get("features") or {}
        no_labs = features.get("HbA1c_level") is None and features.get("blood_glucose_level") is None
        headline, advice = PLAIN_VERDICT["low_no_labs" if level == "low" and no_labs else level]
        lines = [f"**{headline}**", ""] + [f"- {r}" for r in plain_reasons(ctx)]
        if ctx.get("conflict"):
            p = ctx.get("prediction") or {}
            lines.append(f"- ⚠️ Lưu ý: phần ước tính nguy cơ của hệ thống (dựa trên dữ liệu chung) cho kết quả thấp "
                         f"({percent(p.get('probability', 0))}), khác với xét nghiệm của bạn. Bác sĩ cần xem lại.")
        lines.append(f"- 👉 {advice}")
        sections["Kết luận"] = "\n".join(lines)

    drugs, lifestyle = treatment.get("drugs") or [], treatment.get("lifestyle") or []
    if drugs or lifestyle:
        lines = [DRUG_INTRO.get(level, ""), ""]
        if lifestyle:
            lines.append("**Những việc bạn có thể bắt đầu ngay:**")
            lines += [f"- {_lifestyle_icon(l['name'])} {_lifestyle_label(l['name'])}" for l in lifestyle]
        if drugs:
            lines += ["", "**Các thuốc có thể dùng:**"]
            for d in drugs:
                cls = f" (nhóm {', '.join(d['classes'])})" if d.get("classes") else ""
                lines.append(f"- 💊 {d['name']}{cls}")
            lines += ["", "⚠️ *Không tự mua hay tự dùng các thuốc này. Bác sĩ sẽ chọn thuốc và liều phù hợp sau khi khám.*"]
        sections["Biện pháp và thuốc thường dùng"] = "\n".join(lines).strip()

    detail = []
    p = ctx.get("prediction")
    if p:
        detail.append(f"- Mô hình {p.get('model_label') or ''}: {percent(p['probability'])} — nguy cơ "
                      f"{'cao' if p['prediction'] else 'thấp'} (ngưỡng {percent(p['threshold'])})")
    if ctx.get("flags"):
        detail.append("- Cờ luật: " + "; ".join(f"{SEVERITY_ICON[f['severity']]} {f['rule_id']} {f['name']}"
                                               for f in ctx["flags"]))
    seen = set()
    for c in [c for c in ctx.get("lab_checks") or [] if c.get("met")]:
        if c["test"] in seen or len(seen) >= 3:       # một dòng cho mỗi xét nghiệm (ngưỡng đạt đầu tiên)
            continue
        seen.add(c["test"])
        detail.append(f"- {_short_lab(c)}{_cite(evidence, c.get('source_url'))}")
    body = "\n".join(sections.values()) + "\n".join(detail)
    if evidence and "[" not in body:
        detail += [f"- {e['text']} [{e['n']}]" for e in evidence[:2]]     # mọi báo cáo có bằng chứng đều có trích dẫn
    for note in ctx.get("degraded") or []:
        detail.append(f"- ⚠️ {note}")
    if detail:
        sections["Chi tiết kỹ thuật"] = "\n".join(detail)
    return sections


# [LUỒNG 9 - dự phòng] Câu trả lời dạng template khi LLM lỗi / không qua tự kiểm / không có bằng chứng.
def template_answer(ctx: dict) -> str:
    evidence = ctx.get("evidence") or []
    if not evidence:
        return ("Không truy xuất được bằng chứng từ tài liệu nguồn (Long Châu, Vinmec, Bộ Y tế), nên hệ thống không trả lời "
                "câu hỏi này.")
    return "\n".join(f"- {e['text']} [{e['n']}]" for e in evidence[:4])


def build_sections(ctx: dict, answer: str | None) -> dict:
    sections = profile_sections(ctx) if ctx.get("prediction") or ctx.get("treatment") or ctx.get("flags") else {}
    if answer:
        sections["Trả lời"] = answer
    # Không còn mục Nguồn trong câu trả lời (theo yêu cầu rút gọn): trích dẫn [n] trỏ tới danh sách bằng chứng có URL ở
    # kết quả trả về (knowledge.evidence) và tab "Bằng chứng & ngưỡng" của giao diện, nên vẫn truy được nguồn.
    return sections


def to_markdown(sections: dict, needs_review: bool) -> str:
    # Trạng thái "cần xem lại" đã có ở status của kết quả (thanh trạng thái trên giao diện) nên không lặp trong báo cáo
    return "\n\n".join(f"### {title}\n\n{body}" for title, body in sections.items())


class ExplanationAgent(BaseAgent):
    name = "ExplanationAgent"
    version = "3.0"
    input_contract = "prediction, flags (luật), evidence + lab_checks (KG), kết luận + thuốc (Treatment Info), câu hỏi"
    output_contract = "báo cáo ngắn (sections + markdown): kết luận, kết quả, thuốc thường dùng, trả lời"

    def __init__(self, llm=None, use_llm: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.llm, self.use_llm = llm, use_llm

    def _write(self, ctx: dict, issues: list[str], previous: str | None, on_text=None) -> str:
        llm = self.llm or default_llm()
        parts = [f"Câu hỏi của người dùng: {ctx['question']}"]
        if ctx.get("prediction") or ctx.get("flags"):
            parts += ["KẾT QUẢ MÔ HÌNH:\n" + model_block(ctx.get("prediction")),
                      "CỜ CẢNH BÁO CỦA LUẬT:\n" + flags_block(ctx.get("flags") or [])]
        if ctx.get("lab_checks"):
            parts.append("ĐỐI CHIẾU CHỈ SỐ VỚI NGƯỠNG:\n" + lab_block(ctx["lab_checks"]))
        parts.append("BẰNG CHỨNG (chỉ được dùng các mục này, trích dẫn [n]):\n" + evidence_block(ctx.get("evidence") or []))
        if previous and issues:
            parts.append("BẢN TRƯỚC:\n" + previous + "\n\nBản trước chưa đạt, hãy viết lại toàn bộ và sửa các lỗi:\n"
                         + "\n".join(f"- {i}" for i in issues))
        messages = [{"role": "system", "content": SYSTEM_SHORT}, {"role": "user", "content": "\n\n".join(parts)}]
        if on_text is not None and hasattr(llm, "stream"):
            response = llm.stream(messages, think=config.THINK, temperature=0.2, on_text=on_text)
        else:
            response = llm.chat(messages, think=config.THINK, temperature=0.2)
        text = re.split(r"\n\s*(\*\*|#+\s*)?(Nguồn|Tài liệu tham khảo)\b", response.message.content or "", maxsplit=1)[0]
        return PLACEHOLDER.sub("", text).strip()

    # [LUỒNG 9] Explanation Agent: hồ sơ → các mục ngắn dựng bằng code; câu hỏi → LLM trả lời 2–4 câu → self_check()
    # → sai thì viết lại (≤ 2 lần) → vẫn sai thì template → ghép thành báo cáo Markdown ngắn.
    def process(self, question: str | None = None, features: dict | None = None, prediction: dict | None = None,
                flags: list | None = None, needs_review: bool = False, evidence: list | None = None,
                lab_checks: list | None = None, data_issues: list | None = None, degraded: list | None = None,
                treatment: dict | None = None, rule_params: dict | None = None,
                on_text=None) -> tuple[str, dict, list[Evidence]]:
        ctx = {"question": question, "features": features, "prediction": prediction, "flags": flags or [],
               "evidence": evidence or [], "lab_checks": lab_checks or [], "data_issues": data_issues or [],
               "degraded": degraded or [], "treatment": treatment, "rule_params": rule_params or {},
               "conflict": any(f["rule_id"] == "R10" for f in flags or [])}
        answer, issues, rounds, llm_error = None, [], 0, None
        generator = "code"
        if question:
            generator = "llm"
            # Không có bằng chứng nào thì không cho LLM viết (dễ dùng kiến thức ngoài nguồn): dùng template
            if self.use_llm and ctx["evidence"]:
                try:
                    for rounds in range(1, config.MAX_EXPLAIN_ROUNDS + 2):
                        answer = self._write(ctx, issues, answer, on_text)
                        issues = self_check(answer, ctx, require_doctor=False, require_conflict=False)
                        if not issues or rounds > config.MAX_EXPLAIN_ROUNDS:
                            break
                except Exception as exc:          # LLM tắt / lỗi → template
                    llm_error = f"{type(exc).__name__}: {exc}"[:200]
            if answer is None or issues:
                generator = "template"
                answer = template_answer(ctx)
        sections = build_sections(ctx, answer)
        narrative = "\n\n".join(sections.values())
        remaining = self_check(narrative, ctx, require_doctor=False)
        payload = {"sections": sections, "markdown": to_markdown(sections, needs_review), "narrative": narrative,
                   "generator": generator, "needs_review": needs_review,
                   "self_check": {"passed": not remaining, "rounds": rounds, "llm_issues": issues,
                                  "remaining_issues": remaining, "llm_error": llm_error}}
        return ("needs_review" if needs_review else "ok"), payload, []
