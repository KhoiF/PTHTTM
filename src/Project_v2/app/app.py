"""Giao diện Gradio (tầng User Interaction): form hồ sơ + câu hỏi, báo cáo hỗ trợ quyết định, và "bên trong hệ thống".

Mỗi agent xong là giao diện cập nhật ngay (Coordinator.stream); phần diễn giải của Explanation Agent hiện dần.
Giao diện được gắn vào ứng dụng FastAPI trong api/main.py (đường dẫn /ui):
    python -m api.main        →  http://127.0.0.1:8020/ui
"""

from __future__ import annotations

import html
import json
from functools import lru_cache

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from agents.base import percent
from agents.monitoring_agent import metrics as monitoring_metrics

DISCLAIMER = ("⚠️ Hệ thống phục vụ học tập và nghiên cứu, không phải công cụ chẩn đoán. Kết quả không thay thế ý kiến bác sĩ; "
              "không dùng để kê đơn hay quyết định điều trị. Luật cảnh báo chưa được chuyên gia y tế duyệt.")
SMOKING = [("Không rõ", "No Info"), ("Chưa từng hút", "never"), ("Đã bỏ", "former"), ("Đang hút", "current"),
           ("Từng hút", "ever"), ("Hiện không hút", "not current")]
AGENT_STYLE = {"Coordinator": ("🧭", "#6366f1", "Coordinator"), "PatientDataAgent": ("📝", "#0ea5e9", "Patient Data"),
               "DLPredictionAgent": ("📈", "#f43f5e", "DL Prediction"), "RuleBasedAgent": ("🚩", "#f59e0b", "Rule-Based"),
               "KGRAGAgent": ("📚", "#10b981", "KG/RAG"), "TreatmentInfoAgent": ("💊", "#db2777", "Treatment Info"),
               "ExplanationAgent": ("💬", "#8b5cf6", "Explanation"),
               "MonitoringAgent": ("🛰️", "#14b8a6", "Monitoring")}
SEVERITY = {"high": ("#f43f5e", "Cao"), "medium": ("#f59e0b", "Trung bình"), "low": ("#0ea5e9", "Thấp"),
            "info": ("#64748b", "Thông tin")}
REL_VI = {"HAS_SYMPTOM": "triệu chứng", "HAS_RISK_FACTOR": "yếu tố nguy cơ", "HAS_COMPLICATION": "biến chứng",
          "DIAGNOSED_BY": "chẩn đoán bằng", "TREATED_BY": "điều trị bằng", "PREVENTED_BY": "phòng ngừa bằng",
          "BELONGS_TO": "thuộc nhóm", "HAS_SIDE_EFFECT": "tác dụng phụ", "CONTRAINDICATED_IN": "chống chỉ định"}
REL_COLORS = {"HAS_SYMPTOM": "#f59e0b", "HAS_RISK_FACTOR": "#8b5cf6", "HAS_COMPLICATION": "#f43f5e",
              "DIAGNOSED_BY": "#0ea5e9", "TREATED_BY": "#10b981", "PREVENTED_BY": "#14b8a6", "BELONGS_TO": "#64748b",
              "HAS_SIDE_EFFECT": "#ec4899", "CONTRAINDICATED_IN": "#ef4444"}

THEME = gr.themes.Soft(
    primary_hue=gr.themes.colors.teal, secondary_hue=gr.themes.colors.sky, neutral_hue=gr.themes.colors.slate,
    radius_size=gr.themes.sizes.radius_lg,
    font=[gr.themes.GoogleFont("Be Vietnam Pro"), "ui-sans-serif", "system-ui", "sans-serif"],
).set(
    body_background_fill="#f3f6fa", body_background_fill_dark="#0b1220",
    block_background_fill="#ffffff", block_background_fill_dark="#111a2e",
    block_border_width="1px", block_border_color="#e2e8f0", block_border_color_dark="#1e293b",
    block_shadow="0 1px 2px rgba(15,23,42,.04), 0 6px 20px rgba(15,23,42,.05)", block_shadow_dark="none",
    block_label_text_color="#475569", block_label_text_color_dark="#94a3b8", block_title_text_weight="600",
    input_background_fill="#f8fafc", input_background_fill_dark="#0f172a",
    input_border_color="#e2e8f0", input_border_color_dark="#1e293b", input_border_color_focus="#14b8a6",
    button_primary_background_fill="linear-gradient(135deg, #0d9488, #0891b2)",
    button_primary_background_fill_hover="linear-gradient(135deg, #0f766e, #0e7490)",
    button_primary_background_fill_dark="linear-gradient(135deg, #0d9488, #0891b2)",
    button_primary_text_color="#ffffff", button_primary_text_color_dark="#ffffff",
    checkbox_label_background_fill_selected="#ccfbf1", checkbox_label_background_fill_selected_dark="#134e4a",
    checkbox_label_text_color_selected="#0f766e", checkbox_label_text_color_selected_dark="#5eead4",
    block_title_background_fill="transparent", block_title_background_fill_dark="transparent",
    block_title_text_color="#334155", block_title_text_color_dark="#cbd5e1", block_title_padding="0",
    block_title_radius="0", block_title_text_size="*text_sm",
)

CSS = """
:root { --ink:#0f172a; --muted:#64748b; --soft:#f8fafc; --line:#e2e8f0; --teal:#0d9488; }
.dark { --ink:#e2e8f0; --muted:#94a3b8; --soft:#0f172a; --line:#1e293b; --teal:#2dd4bf; }
.gradio-container { max-width: 1360px !important; margin: 0 auto !important; }
footer { display: none !important; }
.card { border-radius: 18px !important; }

/* Banner */
.hero { background: radial-gradient(1200px 300px at 85% -40%, rgba(45,212,191,.35), transparent 60%),
        linear-gradient(120deg, #0b1f3a 0%, #0f3d4c 55%, #0d6e6e 100%);
        border-radius: 20px; padding: 26px 32px; color: #fff; box-shadow: 0 10px 30px rgba(11,31,58,.25); }
.hero .eyebrow { text-transform: uppercase; letter-spacing: .12em; font-size: .72rem; font-weight: 600; color: #5eead4; }
.hero h1 { margin: 6px 0 8px; font-size: 1.8rem; font-weight: 700; line-height: 1.25; color: #fff; }
.hero p { margin: 0; max-width: 900px; color: #cbd5e1; font-size: .93rem; }
.chips { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 16px; }
.chip { background: rgba(255,255,255,.08); border: 1px solid rgba(255,255,255,.16); border-radius: 999px;
        padding: 6px 14px; font-size: .82rem; color: #e2e8f0; }
.chip b { color: #fff; font-weight: 600; }

/* Tiêu đề thẻ */
.card-title { display: flex; align-items: center; gap: 10px; font-weight: 650; font-size: 1.02rem; color: var(--ink); }
.card-title .icon { width: 30px; height: 30px; border-radius: 9px; display: grid; place-items: center;
                    background: linear-gradient(135deg, #ccfbf1, #e0f2fe); font-size: 1rem; }
.dark .card-title .icon { background: linear-gradient(135deg, #134e4a, #0c4a6e); }
.card-sub { color: var(--muted); font-size: .82rem; margin: 2px 0 0 40px; }
.group-label { font-size: .72rem; font-weight: 600; text-transform: uppercase; letter-spacing: .08em;
               color: var(--teal); margin: 8px 0 -6px; }

/* Trạng thái */
.status { display: flex; align-items: center; gap: 10px; padding: 11px 16px; border-radius: 14px; font-weight: 600;
          font-size: .9rem; color: var(--c); background: color-mix(in srgb, var(--c) 10%, transparent);
          border: 1px solid color-mix(in srgb, var(--c) 30%, transparent); }
.status small { font-weight: 500; color: var(--muted); margin-left: auto; }
.pulse { animation: pulse 1.2s ease-in-out infinite; }
@keyframes pulse { 50% { opacity: .35; } }
#report { min-height: 420px; }
#report h3 { font-size: 1rem; margin: 18px 0 6px; padding-bottom: 4px; border-bottom: 1px solid var(--line); color: var(--ink); }
#report blockquote { border-left: 4px solid #f59e0b; background: color-mix(in srgb, #f59e0b 8%, transparent);
                     padding: 8px 14px; border-radius: 8px; }
.placeholder { color: var(--muted); text-align: center; padding: 70px 30px; font-size: .95rem; }
.placeholder b { color: var(--ink); display: block; font-size: 1.05rem; margin-bottom: 6px; }

/* Dòng thời gian agent */
.route { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin-bottom: 6px; }
.pill { display: inline-flex; align-items: center; gap: 6px; padding: 5px 12px; border-radius: 999px; font-size: .8rem;
        font-weight: 600; color: var(--c); background: color-mix(in srgb, var(--c) 12%, transparent);
        border: 1px solid color-mix(in srgb, var(--c) 35%, transparent); }
.arrow { color: var(--muted); font-size: .8rem; }
.meta { color: var(--muted); font-size: .82rem; margin: 4px 0 14px; }
.timeline { list-style: none; margin: 0; padding: 0; }
.timeline li { position: relative; display: flex; gap: 14px; padding: 0 0 12px 0; }
.timeline li::before { content: ""; position: absolute; left: 17px; top: 36px; bottom: 0; width: 2px; background: var(--line); }
.timeline li:last-child::before { display: none; }
.timeline .dot { flex: 0 0 36px; height: 36px; border-radius: 12px; display: grid; place-items: center; font-size: 1rem;
                 background: color-mix(in srgb, var(--c) 14%, transparent); border: 1px solid color-mix(in srgb, var(--c) 40%, transparent); }
.timeline .body { flex: 1; background: var(--soft); border: 1px solid var(--line); border-radius: 12px; padding: 9px 14px; }
.timeline .head { display: flex; justify-content: space-between; gap: 10px; font-size: .88rem; }
.timeline .head b { color: var(--c); }
.timeline .head span { color: var(--muted); font-size: .76rem; white-space: nowrap; }
.timeline .body p { margin: 3px 0 0; color: var(--ink); font-size: .85rem; }
.tag { display: inline-block; padding: 1px 8px; border-radius: 999px; font-size: .72rem; font-weight: 600; margin-left: 6px;
       color: var(--c); background: color-mix(in srgb, var(--c) 14%, transparent); }

/* Thẻ nguy cơ */
.risk-card { display: grid; grid-template-columns: auto 1fr; gap: 24px; align-items: center; padding: 6px 4px 12px; }
.risk-value { font-size: 2.6rem; font-weight: 700; line-height: 1; color: var(--c); }
.risk-value small { display: block; font-size: .78rem; font-weight: 500; color: var(--muted); margin-top: 6px; }
.badge { display: inline-block; padding: 4px 12px; border-radius: 999px; font-size: .8rem; font-weight: 600;
         color: var(--c); background: color-mix(in srgb, var(--c) 13%, transparent); }
.risk-info { color: var(--ink); font-size: .88rem; }
.risk-info div { margin-top: 6px; color: var(--muted); }
.bar { position: relative; height: 10px; border-radius: 999px; background: var(--line); margin-top: 12px; }
.bar .fill { position: absolute; inset: 0 auto 0 0; border-radius: 999px; background: var(--c); }
.bar .mark { position: absolute; top: -5px; width: 2px; height: 20px; background: var(--ink); border-radius: 2px; }
.bar-legend { display: flex; justify-content: space-between; font-size: .74rem; color: var(--muted); margin-top: 6px; }

/* Bảng nhỏ */
.tbl { width: 100%; border-collapse: separate; border-spacing: 0; font-size: .85rem; margin-top: 6px; }
.tbl th { text-align: left; color: var(--muted); font-weight: 600; font-size: .74rem; text-transform: uppercase;
          letter-spacing: .05em; padding: 6px 10px; border-bottom: 1px solid var(--line); }
.tbl td { padding: 8px 10px; border-bottom: 1px solid var(--line); color: var(--ink); vertical-align: top; }
.ok { color: #059669; font-weight: 600; } .no { color: var(--muted); }
.section-h { font-weight: 650; color: var(--ink); margin: 16px 0 8px; font-size: .95rem; }

/* Cờ luật */
.flag { display: grid; grid-template-columns: 54px 1fr; gap: 12px; padding: 11px 14px; margin-bottom: 9px; border-radius: 14px;
        background: color-mix(in srgb, var(--c) 6%, var(--soft)); border: 1px solid color-mix(in srgb, var(--c) 30%, transparent); }
.flag .id { font-weight: 700; color: var(--c); font-size: .95rem; }
.flag .id small { display: block; font-weight: 600; font-size: .7rem; }
.flag .name { font-weight: 650; color: var(--ink); font-size: .9rem; }
.flag p { margin: 3px 0 0; font-size: .85rem; color: var(--ink); }
.flag .src { font-size: .76rem; color: var(--muted); margin-top: 4px; }

/* Bằng chứng */
.ev { display: grid; grid-template-columns: 34px 1fr; gap: 12px; padding: 11px 14px; margin-bottom: 9px;
      background: var(--soft); border: 1px solid var(--line); border-radius: 14px; }
.ev .n { width: 30px; height: 30px; border-radius: 9px; display: grid; place-items: center; font-weight: 700;
         font-size: .82rem; color: #fff; background: linear-gradient(135deg, #0d9488, #0891b2); }
.ev .fact { font-weight: 600; color: var(--ink); font-size: .88rem; }
.ev blockquote { margin: 6px 0; padding: 2px 0 2px 12px; border-left: 3px solid var(--teal); color: var(--muted); font-size: .84rem; }
.ev a { font-size: .78rem; color: var(--teal); text-decoration: none; }
.ev a:hover { text-decoration: underline; }

/* Thẻ số liệu */
.stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin-bottom: 12px; }
.stat { background: var(--soft); border: 1px solid var(--line); border-radius: 14px; padding: 12px 14px; }
.stat b { display: block; font-size: 1.45rem; color: var(--ink); }
.stat span { font-size: .78rem; color: var(--muted); }

.kg-frame { width: 100%; height: 480px; border: 1px solid var(--line); border-radius: 14px; background: #fff; }
.legend { display: flex; flex-wrap: wrap; gap: 14px; margin-top: 10px; font-size: .8rem; color: var(--muted); }
.legend span::before { content: ""; display: inline-block; width: 10px; height: 10px; border-radius: 50%;
                       background: var(--c); margin-right: 6px; vertical-align: -1px; }
.empty { color: var(--muted); font-size: .9rem; padding: 18px 4px; }
.disclaimer { background: color-mix(in srgb, #f59e0b 10%, transparent); border: 1px solid color-mix(in srgb, #f59e0b 35%, transparent);
              border-radius: 14px; padding: 12px 16px; color: var(--ink); font-size: .85rem; }
"""

_COORDINATOR = None


def coordinator():
    global _COORDINATOR
    if _COORDINATOR is None:
        from agents.coordinator import Coordinator
        _COORDINATOR = Coordinator()
    return _COORDINATOR


def _esc(value) -> str:
    return html.escape(str(value))


def _empty(text: str) -> str:
    return f'<div class="empty">{_esc(text)}</div>'


def card_title(icon: str, title: str, sub: str = "") -> str:
    return (f'<div class="card-title"><span class="icon">{icon}</span>{_esc(title)}</div>'
            + (f'<div class="card-sub">{_esc(sub)}</div>' if sub else ""))


# ---- Banner ----------------------------------------------------------------------------------------------------------
@lru_cache
def _system_facts() -> dict:
    facts = {}
    try:
        from dl import predictor
        card = predictor.model_card("full")
        facts["model"] = f"{card['architecture']['name']} · PR-AUC {card['metrics']['test']['PR-AUC']:.3f}"
    except Exception:
        facts["model"] = "chưa có mô hình"
    try:
        from kb.load_neo4j import get_driver, stats
        with get_driver() as driver:
            nodes, rels = stats(driver)
        entities = int(nodes[~nodes["type"].isin(["Chunk", "Source"])]["count"].sum())
        relations = int(rels[~rels["relation"].isin(["MENTIONS", "FROM"])]["count"].sum())
        facts["kg"] = f"{entities} thực thể · {relations} quan hệ"
    except Exception:
        facts["kg"] = "Neo4j chưa kết nối"
    from config import LLM_MODEL
    facts["llm"] = LLM_MODEL
    return facts


def hero_html() -> str:
    f = _system_facts()
    chips = [("🧭", "Coordinator", "+ 7 agent chuyên biệt"), ("📈", "Mô hình", f["model"]),
             ("🕸️", "Knowledge Graph", f"{f['kg']} (Long Châu, Vinmec, Bộ Y tế)"), ("💬", "LLM local", f["llm"])]
    chip_html = "".join(f'<span class="chip">{i} <b>{_esc(a)}</b> {_esc(b)}</span>' for i, a, b in chips)
    return ('<div class="hero"><div class="eyebrow">Hybrid Multi-Agent System · Diabetes Decision Support</div>'
            '<h1>Hệ đa agent hỗ trợ quyết định bệnh tiểu đường</h1>'
            '<p>Nhập hồ sơ để đánh giá nguy cơ, hoặc đặt câu hỏi kiến thức. Coordinator điều phối Patient Data, DL Prediction, '
            'Rule-Based, KG/RAG, Treatment Info, Explanation và Monitoring Agent; mọi thông tin y khoa đều kèm nguồn (Nhà thuốc Long Châu, Vinmec, hướng dẫn của Bộ Y tế).</p>'
            f'<div class="chips">{chip_html}</div></div>')


# ---- Trạng thái ------------------------------------------------------------------------------------------------------
def status_html(status: str, text: str = "", extra: str = "") -> str:
    color, label = {"ok": ("#059669", "✅ Hoàn tất"), "needs_review": ("#d97706", "⚠️ Cần người có chuyên môn xem lại"),
                    "error": ("#dc2626", "⛔ Không xử lý được"), "running": ("#0891b2", "⏳ Đang xử lý"),
                    "idle": ("#64748b", "Sẵn sàng")}[status]
    pulse = " pulse" if status == "running" else ""
    return (f'<div class="status{pulse}" style="--c:{color}">{label}'
            f'{" — " + _esc(text) if text else ""}<small>{_esc(extra)}</small></div>')


PLACEHOLDER = ('<div class="placeholder"><b>Báo cáo hỗ trợ quyết định sẽ hiện ở đây</b>'
               'Điền hồ sơ rồi bấm <i>Đánh giá hồ sơ</i> (câu hỏi là tùy chọn), hoặc chỉ nhập câu hỏi rồi bấm '
               '<i>Hỏi kiến thức</i>. Có thể bấm một ví dụ bên dưới form.</div>')


# ---- Dòng thời gian agent --------------------------------------------------------------------------------------------
def _summary(m: dict) -> str:
    p, agent = m.get("payload") or {}, m["agent"]
    if m["status"] == "error":
        return f"Lỗi: {m.get('error') or ''}"
    if agent == "PatientDataAgent":
        derived = "; ".join(p.get("derived", {}).values())
        warns = sum(1 for i in p.get("issues", []) if i["level"] == "warning")
        return (f"Hồ sơ hợp lệ → bộ đặc trưng <b>{_esc(p.get('feature_set'))}</b>"
                + (f" · {_esc(derived)}" if derived else "") + (f" · {warns} cảnh báo" if warns else ""))
    if agent == "DLPredictionAgent":
        return (f"{_esc(p.get('model_label'))}: xác suất <b>{percent(p['probability'])}</b> "
                f"(ngưỡng {percent(p['threshold'])}){' · vùng xám' if p.get('grey_zone') else ''}")
    if agent == "RuleBasedAgent":
        flags = p.get("flags", [])
        return (f"{len(flags)} cờ: {_esc(', '.join(f['rule_id'] for f in flags)) or 'không có'}"
                + (" · <b>MÂU THUẪN mô hình–ngưỡng</b>" if p.get("conflict") else ""))
    if agent == "KGRAGAgent":
        focus = " (tra thêm ngưỡng theo yêu cầu Coordinator)" if p.get("focus") == "thresholds" else ""
        return (f"{p.get('n_evidence', 0)} bằng chứng có nguồn · {len(p.get('lab_checks', []))} phép đối chiếu ngưỡng{focus}"
                + (f" · tự lặp {p['self_loops']} lần" if p.get("self_loops") else ""))
    if agent == "TreatmentInfoAgent":
        v = p.get("verdict") or {}
        names = ", ".join(d["name"] for d in p.get("drugs", [])) or "không gợi ý thuốc"
        return f"Kết luận: <b>{_esc(v.get('text', ''))}</b> · {_esc(names)}"
    if agent == "ExplanationAgent":
        sc = p.get("self_check") or {}
        gen = {"llm": "báo cáo ngắn, câu trả lời do LLM viết", "code": "báo cáo ngắn dựng bằng code"}.get(
            p.get("generator"), "báo cáo ngắn, câu trả lời dạng template dự phòng")
        return f"{gen.capitalize()} · tự kiểm {'đạt' if sc.get('passed') else 'chưa đạt'}"
    if agent == "MonitoringAgent":
        return "Đã ghi bản ghi audit vào runs/trace.jsonl"
    return ""


def _pill(agent: str, extra_cls: str = "") -> str:
    icon, color, name = AGENT_STYLE.get(agent, ("•", "#64748b", agent))
    return f'<span class="pill{extra_cls}" style="--c:{color}">{icon} {_esc(name)}</span>'


def timeline_html(messages: list, running: bool = False, total_s: float | None = None) -> str:
    msgs = [m if isinstance(m, dict) else m.model_dump() for m in messages]
    if not msgs:
        return _empty("⏳ Coordinator đang khởi động các agent…" if running else
                      "Chưa có lượt chạy nào. Gửi hồ sơ hoặc câu hỏi để xem các agent phối hợp.")
    pills = '<span class="arrow">→</span>'.join([_pill("Coordinator")] + [_pill(m["agent"]) for m in msgs])
    if running:
        pills += '<span class="arrow">→</span><span class="pill pulse" style="--c:#64748b">⏳ đang xử lý</span>'
    meta = (f"Đang chạy · {len(msgs)} agent đã xong" if running else
            f"Hoàn tất trong <b>{total_s:.1f}s</b> · {len(msgs)} lượt gọi agent")
    items = []
    for m in msgs:
        icon, color, name = AGENT_STYLE.get(m["agent"], ("•", "#64748b", m["agent"]))
        st_color = {"ok": "#059669", "needs_review": "#d97706", "error": "#dc2626"}.get(m["status"], "#64748b")
        items.append(f'<li style="--c:{color}"><span class="dot">{icon}</span><div class="body"><div class="head">'
                     f'<b>{_esc(name)}<span class="tag" style="--c:{st_color}">{_esc(m["status"])}</span></b>'
                     f'<span>{m["latency_ms"] / 1000:.2f}s · {_esc(m["version"])}</span></div>'
                     f'<p>{_summary(m)}</p></div></li>')
    return f'<div class="route">{pills}</div><div class="meta">{meta}</div><ol class="timeline">{"".join(items)}</ol>'


# ---- Dự đoán ---------------------------------------------------------------------------------------------------------
def risk_html(prediction: dict | None, data: dict | None = None) -> str:
    if not prediction:
        return _empty("Câu hỏi kiến thức: không cần chạy mô hình dự đoán." if data is None else
                      "Chưa có dự đoán (mô hình lỗi hoặc dữ liệu không hợp lệ).")
    p, t = prediction["probability"], prediction["threshold"]
    if prediction.get("grey_zone"):
        color, status = "#f59e0b", "Vùng xám (gần ngưỡng)"
    elif prediction["prediction"]:
        color, status = "#f43f5e", "Nguy cơ cao"
    else:
        color, status = "#10b981", "Nguy cơ thấp"
    model = ("bộ đặc trưng đầy đủ (có HbA1c, đường huyết)" if prediction["feature_set"] == "full"
             else "mô hình sàng lọc (chưa có xét nghiệm)")
    card = (f'<div class="risk-card" style="--c:{color}"><div class="risk-value">{percent(p)}'
            f'<small>xác suất theo mô hình</small></div><div class="risk-info"><span class="badge">{status}</span>'
            f'<div>{_esc(prediction.get("model_label"))} · {model} · ngưỡng {percent(t)}</div>'
            f'<div class="bar"><div class="fill" style="width:{p * 100:.1f}%"></div>'
            f'<div class="mark" style="left:calc({t * 100:.1f}% - 1px)"></div></div>'
            f'<div class="bar-legend"><span>0%</span><span>▲ ngưỡng {percent(t)}</span><span>100%</span></div></div></div>')
    whatif = prediction.get("what_if") or []
    if whatif:
        rows = "".join(f'<tr><td>{_esc(", ".join(f"{k} = {v}" for k, v in w["changes"].items()))}</td>'
                       f'<td>{percent(w["before"])}</td><td>{percent(w["after"])}</td>'
                       f'<td class="{"ok" if w["delta"] < 0 else "no"}">{w["delta"] * 100:+.1f} điểm %</td></tr>' for w in whatif)
        card += ('<div class="section-h">Nếu thay đổi lối sống (what-if)</div><table class="tbl"><tr><th>thay đổi</th>'
                 f'<th>trước</th><th>sau</th><th>chênh lệch</th></tr>{rows}</table>')
    return card


def shap_figure(prediction: dict | None):
    if not prediction or not prediction.get("shap_top"):
        return None
    items = prediction["shap_top"][::-1]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.barh([f"{s['label']} = {s['value']}" for s in items], [s["shap"] for s in items],
            color=["#f43f5e" if s["shap"] > 0 else "#10b981" for s in items], height=0.6)
    ax.axvline(0, color="#94a3b8", lw=1)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.tick_params(colors="#334155", labelsize=9, length=0)
    ax.grid(axis="x", color="#e2e8f0", lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Yếu tố ảnh hưởng nhiều nhất (SHAP)", loc="left", fontsize=11, color="#0f172a", fontweight="bold")
    ax.set_xlabel("đỏ: làm tăng nguy cơ · xanh: làm giảm nguy cơ (thang log-odds)", fontsize=8.5, color="#64748b")
    fig.tight_layout()
    return fig


# ---- Cờ luật ---------------------------------------------------------------------------------------------------------
def flags_html(rules: dict | None) -> str:
    if rules is None:
        return _empty("Câu hỏi kiến thức: Rule-Based Agent không chạy.")
    flags = rules.get("flags", [])
    if not flags:
        return _empty("Không có luật nào kích hoạt.")
    cards = []
    for f in flags:
        color, level = SEVERITY.get(f["severity"], SEVERITY["info"])
        review = ' · <b>cần người có chuyên môn xem lại</b>' if f["needs_review"] else ""
        src = "; ".join(f["sources"]) or "luật trong rules.yaml"
        cards.append(f'<div class="flag" style="--c:{color}"><div class="id">{_esc(f["rule_id"])}<small>{level}</small></div>'
                     f'<div><div class="name">{_esc(f["name"])}</div><p>{_esc(f["message"])}</p>'
                     f'<div class="src">Nguồn ngưỡng: {_esc(src)}{review}</div></div></div>')
    note = f'<div class="meta">{_esc(rules.get("version") or "")} · {_esc(rules.get("review_status") or "")}</div>'
    return note + "".join(cards)


# ---- Bằng chứng ------------------------------------------------------------------------------------------------------
def evidence_html(knowledge: dict | None) -> str:
    knowledge = knowledge or {}
    parts = []
    checks = knowledge.get("lab_checks") or []
    if checks:
        rows = "".join(f'<tr><td>{_esc(c["test"])}</td><td>{c["patient_value"]:g} {_esc(c["unit_patient"])}</td>'
                       f'<td>{_esc(c["threshold_text"])}</td><td>{_esc(c["condition"])}</td>'
                       f'<td class="{"ok" if c.get("met") else "no"}">{"ĐẠT" if c.get("met") else "không"}</td>'
                       f'<td>{_esc(c.get("assumption", ""))}</td></tr>' for c in checks)
        parts.append('<div class="section-h">Đối chiếu chỉ số với ngưỡng trong Knowledge Graph</div><table class="tbl">'
                     '<tr><th>xét nghiệm</th><th>bệnh nhân</th><th>ngưỡng</th><th>tình trạng</th><th>đạt</th>'
                     f'<th>giả định</th></tr>{rows}</table>')
    evidence = knowledge.get("evidence") or []
    if evidence:
        kind_vi = {"graph": "quan hệ KG", "chunk": "đoạn văn", "threshold": "ngưỡng"}
        cards = "".join(
            f'<div class="ev"><span class="n">{e["n"]}</span><div><div class="fact">{_esc(e["text"])} '
            f'<span class="tag" style="--c:#0d9488">{kind_vi.get(e["kind"], e["kind"])}</span></div>'
            + (f'<blockquote>{_esc((e.get("quote") or "")[:320])}</blockquote>' if e.get("quote") else "")
            + (f'<a href="{_esc(e["url"])}" target="_blank">🔗 {_esc(e.get("title") or e["url"])}</a>' if e.get("url") else "")
            + '</div></div>' for e in evidence)
        parts.append(f'<div class="section-h">Bằng chứng đã xếp hạng ({len(evidence)}), trích dẫn [n] trong báo cáo</div>{cards}')
    return "".join(parts) or _empty("Chưa có bằng chứng.")


def kg_html(evidence: list[dict] | None) -> str:
    triples = [e["triple"] for e in evidence or [] if e.get("triple")]
    if not triples:
        return _empty("Chưa có quan hệ nào từ Knowledge Graph cho yêu cầu này.")
    from pyvis.network import Network

    net = Network(height="460px", width="100%", directed=True, cdn_resources="in_line", bgcolor="#ffffff")
    net.set_options("""{"physics": {"solver": "forceAtlas2Based",
                                    "forceAtlas2Based": {"gravitationalConstant": -110, "centralGravity": 0.012,
                                                         "springLength": 150, "springConstant": 0.06, "avoidOverlap": 0.6},
                                    "stabilization": {"iterations": 300, "fit": true}},
                        "edges": {"smooth": {"type": "continuous"}}, "interaction": {"hover": true}}""")
    heads = {h for h, _, _ in triples}
    font = {"face": "Arial, Helvetica, sans-serif", "size": 13, "color": "#0f172a", "strokeWidth": 4, "strokeColor": "#ffffff"}
    for head, rel, tail in triples:
        net.add_node(head, label=head, color="#0b3b5c", shape="dot", size=16, font=font)
        if tail not in heads:
            net.add_node(tail, label=tail, color=REL_COLORS.get(rel, "#64748b"), shape="dot", size=11, font=font)
        net.add_edge(head, tail, label=REL_VI.get(rel, rel), arrows="to", color="#cbd5e1",
                     font={"size": 10, "color": "#64748b", "strokeWidth": 0})
    legend = "".join(f'<span style="--c:{REL_COLORS.get(r, "#64748b")}">{_esc(REL_VI.get(r, r))}</span>'
                     for r in dict.fromkeys(r for _, r, _ in triples))
    return (f'<iframe class="kg-frame" srcdoc="{html.escape(net.generate_html())}"></iframe>'
            f'<div class="legend"><span style="--c:#0b3b5c">thực thể nguồn</span>{legend}</div>')


# ---- Giám sát và model card -------------------------------------------------------------------------------------------
def monitoring_html() -> str:
    m = monitoring_metrics()
    if not m["requests"]:
        return _empty("Chưa có yêu cầu nào được ghi trace.")
    stats = [(m["requests"], "yêu cầu gần nhất"), (f"{m['needs_review_rate']:.0%}", "cần xem lại"),
             (f"{m['error_rate']:.0%}", "dữ liệu sai / lỗi"), (f"{m['template_fallback_rate']:.0%}", "dùng template"),
             (f"{m['avg_total_latency_ms'] / 1000:.1f}s", "độ trễ TB / yêu cầu")]
    cards = "".join(f'<div class="stat"><b>{v}</b><span>{_esc(k)}</span></div>' for v, k in stats)
    agents = "".join(
        f'<tr><td>{_pill(r["agent"])}</td><td>{int(r["calls"])}</td><td>{r["avg_latency_ms"] / 1000:.2f}s</td>'
        f'<td>{r["p95_latency_ms"] / 1000:.2f}s</td><td>{int(r["errors"])}</td><td>{int(r["needs_review"])}</td>'
        f'<td>{_esc(r["version"])}</td></tr>' for _, r in m["per_agent"].iterrows())
    recent = "".join(f'<tr><td>{_esc(r["thời điểm"][11:])}</td><td>{_esc(r["loại"])}</td><td>{_esc(r["trạng thái"])}</td>'
                     f'<td>{r["tổng ms"] / 1000:.1f}s</td><td><code>{_esc(r["request_id"])}</code></td></tr>'
                     for _, r in m["recent"].head(10).iterrows())
    return (f'<div class="stats">{cards}</div><div class="section-h">Theo agent</div><table class="tbl"><tr><th>agent</th>'
            '<th>lượt</th><th>TB</th><th>p95</th><th>lỗi</th><th>cần xem lại</th><th>phiên bản</th></tr>'
            f'{agents}</table><div class="section-h">Yêu cầu gần đây</div><table class="tbl"><tr><th>giờ</th><th>loại</th>'
            f'<th>trạng thái</th><th>thời gian</th><th>request_id (xem /api/trace/…)</th></tr>{recent}</table>')


def model_card_html() -> str:
    from config import MODELS_DIR

    path = MODELS_DIR / "model_card.json"
    if not path.exists():
        return _empty("Chưa có model_card.json (chạy dl/train_dl.ipynb).")
    out = []
    for fs, c in json.loads(path.read_text(encoding="utf-8"))["models"].items():
        t = c["metrics"]["test"]
        stats = [(c["architecture"]["name"], "mô hình phục vụ"), (f"{t['PR-AUC']:.3f}", "test PR-AUC"),
                 (f"{t['ROC-AUC']:.3f}", "test ROC-AUC"), (f"{t['F1']:.3f}", "test F1"),
                 (f"{t['Recall']:.3f}", "test Recall"), (c["output"]["calibration"], "hiệu chỉnh xác suất")]
        cards = "".join(f'<div class="stat"><b>{_esc(v)}</b><span>{_esc(k)}</span></div>' for v, k in stats)
        title = "Bộ đầy đủ (8 đặc trưng)" if fs == "full" else "Bộ sàng lọc (6 đặc trưng, không xét nghiệm)"
        out.append(f'<div class="section-h">{title} · {_esc(c["version"])}</div><div class="stats">{cards}</div>'
                   f'<div class="meta">Đặc trưng: {_esc(", ".join(c["features"]["order"]))}</div>')
    return "".join(out) + '<div class="meta">Chi tiết đầy đủ 7 mục (PDF §7.1): GET /api/model-card</div>'


# ---- Xử lý -----------------------------------------------------------------------------------------------------------
# [LUỒNG 1a] Gom các ô của form thành hồ sơ thô (chưa kiểm tra gì; việc đó là của Patient Data Agent, LUỒNG 4).
def build_patient(gender, age, hypertension, heart_disease, smoking, bmi, weight, height, hba1c, glucose, unit) -> dict:
    """Gom form thành hồ sơ thô; Patient Data Agent lo chuẩn hóa ('24,5' → 24.5, 'Có' → 1, mmol/L → mg/dL...)."""
    patient = {"gender": gender, "age": age, "hypertension": hypertension, "heart_disease": heart_disease,
               "smoking_history": smoking, "bmi": bmi, "weight_kg": weight, "height_cm": height, "HbA1c_level": hba1c,
               "blood_glucose_level": glucose, "glucose_unit": unit if str(glucose or "").strip() else None}
    return {k: (v.strip() if isinstance(v, str) else v) for k, v in patient.items() if v not in (None, "")}


OUTPUT_COUNT = 8


# [LUỒNG 2 → 11] Gọi Coordinator.stream(): mỗi khi một agent xong, Explanation Agent viết thêm chữ, hoặc có kết quả
# cuối, hàm này vẽ lại giao diện (trạng thái, báo cáo, dòng thời gian, SHAP, cờ luật, bằng chứng, đồ thị).
def run(patient: dict | None, question: str | None):
    """Generator: phát trạng thái mới mỗi khi một agent xong."""
    messages, draft = [], ""
    yield (status_html("running", "Coordinator đang điều phối các agent"), PLACEHOLDER, timeline_html([], running=True),
           gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip())
    for event in coordinator().stream({"patient": patient, "question": question}):
        if event["type"] == "agent":
            messages.append(event["message"])
            name = AGENT_STYLE.get(event["message"].agent, ("", "", event["message"].agent))[2]
            yield (status_html("running", f"{name} Agent xong"), draft or PLACEHOLDER, timeline_html(messages, running=True),
                   gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip())
        elif event["type"] == "draft":
            draft = "### Trả lời (Explanation Agent đang viết…)\n\n" + event["text"]
            yield (status_html("running", "Explanation Agent đang viết báo cáo"), draft,
                   timeline_html(messages, running=True), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip())
        elif event["type"] == "error":
            yield (status_html("error", event["error"]), "", timeline_html(messages), gr.skip(), gr.skip(), gr.skip(),
                   gr.skip(), gr.skip())
        elif event["type"] == "result":
            r = event["result"]
            knowledge = r.get("knowledge") or {}
            data = r.get("data") if r.get("kind") != "ask" else None
            yield (status_html(r["status"], extra=f"{r['request_id']} · {r['wall_ms'] / 1000:.1f}s"),
                   r["report"].get("markdown", ""), timeline_html(r["messages"], total_s=r["wall_ms"] / 1000),
                   risk_html(r.get("prediction"), data), shap_figure(r.get("prediction")), flags_html(r.get("rules")),
                   evidence_html(knowledge), kg_html(knowledge.get("evidence")))


# [LUỒNG 1a] ĐIỂM VÀO từ giao diện: người dùng bấm 'Đánh giá hồ sơ' → build_patient() → run(). Câu hỏi là tùy chọn.
def on_assess(gender, age, hypertension, heart_disease, smoking, bmi, weight, height, hba1c, glucose, unit, question):
    patient = build_patient(gender, age, hypertension, heart_disease, smoking, bmi, weight, height, hba1c, glucose, unit)
    yield from run(patient, (question or "").strip() or None)


# [LUỒNG 1b] ĐIỂM VÀO từ giao diện: người dùng bấm 'Hỏi kiến thức' → run() chỉ với câu hỏi, không có hồ sơ.
def on_ask(question):
    if not (question or "").strip():
        yield (status_html("error", "Hãy nhập câu hỏi vào ô Câu hỏi"), PLACEHOLDER, *[gr.skip()] * (OUTPUT_COUNT - 2))
        return
    yield from run(None, question.strip())


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Hỗ trợ quyết định tiểu đường") as demo:
        gr.HTML(hero_html())
        with gr.Row(equal_height=False):
            with gr.Column(scale=4, min_width=330):
                with gr.Group(elem_classes="card"):
                    gr.HTML(card_title("🧾", "Hồ sơ bệnh nhân", "Ô số nhận cả dấu phẩy, ví dụ 24,5"))
                    gr.HTML('<div class="group-label">Thông tin chung</div>')
                    with gr.Row():
                        gender = gr.Radio(["Nữ", "Nam"], label="Giới tính")
                        age = gr.Textbox(label="Tuổi", placeholder="ví dụ 52")
                    with gr.Row():
                        hypertension = gr.Radio(["Không", "Có"], label="Tăng huyết áp", value="Không")
                        heart = gr.Radio(["Không", "Có"], label="Bệnh tim", value="Không")
                    smoking = gr.Dropdown(SMOKING, label="Tiền sử hút thuốc", value="No Info")
                    with gr.Row():
                        bmi = gr.Textbox(label="BMI", placeholder="ví dụ 24,5", min_width=90)
                        weight = gr.Textbox(label="hoặc cân nặng (kg)", min_width=90)
                        height = gr.Textbox(label="chiều cao (cm)", min_width=90)
                    gr.HTML('<div class="group-label">Xét nghiệm (nếu có, thiếu thì dùng mô hình sàng lọc)</div>')
                    with gr.Row():
                        hba1c = gr.Textbox(label="HbA1c (%)", placeholder="ví dụ 6,1", min_width=90)
                        glucose = gr.Textbox(label="Đường huyết", placeholder="ví dụ 140", min_width=90)
                        unit = gr.Dropdown(["mg/dL", "mmol/L"], value="mg/dL", label="Đơn vị", min_width=90)
                with gr.Group(elem_classes="card"):
                    gr.HTML(card_title("💬", "Câu hỏi", "Không bắt buộc khi đánh giá hồ sơ"))
                    question = gr.Textbox(show_label=False, lines=2,
                                          placeholder="Ví dụ: Tôi nên ăn uống thế nào? / Metformin có tác dụng phụ gì?")
                with gr.Row():
                    assess_btn = gr.Button("🩺 Đánh giá hồ sơ", variant="primary", scale=5, min_width=60)
                    ask_btn = gr.Button("📚 Hỏi kiến thức", scale=4, min_width=60)
                    clear_btn = gr.Button("Xóa", scale=1, min_width=50)
                inputs = [gender, age, hypertension, heart, smoking, bmi, weight, height, hba1c, glucose, unit, question]
                gr.Examples(
                    [["Nam", "30", "Không", "Không", "never", "22", "", "", "6,6", "100", "mg/dL", ""],
                     ["Nữ", "52", "Có", "Không", "current", "", "84", "160", "6,1", "8,0", "mmol/L", "Tôi nên ăn uống thế nào?"],
                     ["Nữ", "60", "Có", "Không", "No Info", "29", "", "", "", "", "mg/dL", ""],
                     ["Nam", "58", "Có", "Không", "former", "33,5", "", "", "7,5", "220", "mg/dL", ""]],
                    inputs, label="Ví dụ có sẵn (bấm để điền form)",
                    example_labels=["⚖️ Mâu thuẫn mô hình – ngưỡng", "🔁 Đổi đơn vị + câu hỏi", "🧪 Thiếu xét nghiệm",
                                    "🔴 Nguy cơ cao"])
            with gr.Column(scale=7):
                with gr.Group(elem_classes="card"):
                    gr.HTML(card_title("📋", "Báo cáo hỗ trợ quyết định",
                                       "Kết luận · biện pháp và thuốc · chi tiết kỹ thuật (nguồn [n] ở tab Bằng chứng)"))
                    status = gr.HTML(status_html("idle"))
                    report = gr.Markdown(PLACEHOLDER, elem_id="report")
        with gr.Group(elem_classes="card"):
            gr.HTML(card_title("🔍", "Bên trong hệ thống", "Cách các agent đi đến báo cáo gần nhất"))
            with gr.Tabs():
                with gr.Tab("🧭 Đường đi của agent"):
                    timeline = gr.HTML(timeline_html([]))
                with gr.Tab("📈 Dự đoán & SHAP"):
                    risk = gr.HTML(_empty("Gửi một hồ sơ để xem dự đoán."))
                    shap_plot = gr.Plot(show_label=False)
                with gr.Tab("🚩 Cờ luật"):
                    flags = gr.HTML(_empty("Gửi một hồ sơ để xem các luật kích hoạt."))
                with gr.Tab("📚 Bằng chứng & ngưỡng"):
                    evidence = gr.HTML(_empty("Câu trích từ tài liệu nguồn và phần đối chiếu ngưỡng sẽ hiện ở đây."))
                with gr.Tab("🕸️ Đồ thị tri thức"):
                    kg_view = gr.HTML(_empty("Đồ thị con của Knowledge Graph sẽ hiện ở đây."))
                with gr.Tab("🛰️ Giám sát"):
                    refresh = gr.Button("Làm mới", size="sm")
                    monitor = gr.HTML()
                with gr.Tab("🧾 Model card"):
                    gr.HTML(model_card_html())
        gr.HTML(f'<div class="disclaimer">{_esc(DISCLAIMER)}</div>')

        outputs = [status, report, timeline, risk, shap_plot, flags, evidence, kg_view]
        assess_btn.click(on_assess, inputs, outputs).then(monitoring_html, None, monitor)
        ask_btn.click(on_ask, [question], outputs).then(monitoring_html, None, monitor)
        clear_btn.click(lambda: [None, "", "Không", "Không", "No Info", "", "", "", "", "", "mg/dL", ""], None, inputs)
        refresh.click(monitoring_html, None, monitor)
        demo.load(monitoring_html, None, monitor)
    return demo
