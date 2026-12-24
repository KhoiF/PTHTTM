"""Treatment Info Agent (mở rộng ngoài 8 agent của tài liệu kiến trúc): kết luận ngắn gọn + thuốc thường dùng.

Agent làm hai việc, hoàn toàn bằng code (không LLM):
1. KẾT LUẬN theo cờ của Rule-Based Agent (ngưỡng xét nghiệm lấy từ Knowledge Graph) và dự đoán của mô hình:
   - "diabetes": HbA1c hoặc đường huyết bất kỳ đạt ngưỡng chẩn đoán (R01, R03) → "Đạt tiêu chuẩn chẩn đoán đái tháo đường";
   - "possible_diabetes": đường huyết đạt ngưỡng chẩn đoán NẾU đo lúc đói (R04; dataset không ghi thời điểm đo);
   - "prediabetes": HbA1c vùng tiền đái tháo đường (R02);
   - "high_risk": chỉ mô hình báo nguy cơ cao, xét nghiệm chưa đủ để kết luận;
   - "low": còn lại.
   Kết luận dựa trên NGƯỠNG XÉT NGHIỆM trong tài liệu, không dựa trên xác suất của mô hình, nên không trình bày đầu ra
   của mô hình như một chẩn đoán xác nhận (tài liệu kiến trúc §10).
2. THUỐC / BIỆN PHÁP THƯỜNG DÙNG cho kết luận đó, tra trong Knowledge Graph (quan hệ TREATED_BY), xếp theo số nguồn ghi
   nhận. Mỗi mục kèm câu trích + URL. KHÔNG có liều (KG không chứa liều; câu trích có liều bị loại) và luôn ghi rõ thuốc
   do bác sĩ kê đơn: hệ thống cung cấp thông tin, không kê đơn (§10).
"""

from __future__ import annotations

from agents.base import BaseAgent
from agents.messages import Evidence
from kb.textutil import plain

DRUG_TYPES = ("Drug", "DrugClass")
MAX_DRUGS, MAX_LIFESTYLE = 5, 3
# Bệnh dùng để tra thuốc theo kết luận (dataset không phân biệt tuýp; người trưởng thành có yếu tố nguy cơ → tuýp 2)
DIABETES = ["dai thao duong tuyp 2", "dai thao duong"]
DISEASES = {"diabetes": DIABETES, "possible_diabetes": DIABETES, "high_risk": DIABETES, "prediabetes": ["tien dai thao duong"]}
VERDICT_TEXT = {
    "diabetes": "Đạt tiêu chuẩn chẩn đoán đái tháo đường theo ngưỡng xét nghiệm",
    "possible_diabetes": "Đạt ngưỡng chẩn đoán đái tháo đường nếu đường huyết đo lúc đói (cần xét nghiệm lại để khẳng định)",
    "prediabetes": "Tiền đái tháo đường theo ngưỡng xét nghiệm",
    "high_risk": "Nguy cơ cao mắc đái tháo đường theo mô hình (chưa đủ xét nghiệm để kết luận)",
    "low": "Nguy cơ thấp, chưa có dấu hiệu đái tháo đường",
}
# Tên không phải một thuốc/nhóm thuốc cụ thể (thuốc phối hợp ghi kèm "/", liệu pháp đang nghiên cứu...)
SKIP_NAME = ("/", "te bao", "cay ghep")
# Biện pháp quá chung (không nói cụ thể phải làm gì) thì không đưa vào danh sách cho người bệnh
VAGUE_LIFESTYLE = {"thay doi loi song", "loi song", "duy tri loi song lanh manh", "che do sinh hoat"}


def _lifestyle_group(name: str) -> str:
    """Nhóm biện pháp gần nghĩa theo hai từ đầu ("Chế độ ăn" ~ "Chế độ ăn phù hợp", "Tập thể dục…" ~ "Tập luyện…")."""
    key = plain(name)
    for word, group in (("an", "an uong"), ("dinh duong", "an uong"), ("tap", "van dong"), ("van dong", "van dong"),
                        ("the duc", "van dong"), ("hut thuoc", "thuoc la"), ("thuoc la", "thuoc la"), ("can nang", "can nang"),
                        ("giam can", "can nang"), ("ruou", "ruou bia"), ("cang thang", "cang thang"), ("stress", "cang thang")):
        if f" {word} " in f" {key} ":
            return group
    return key


def pick_lifestyle(items: list[dict], k: int = MAX_LIFESTYLE) -> list[dict]:
    """Mỗi nhóm một biện pháp (ưu tiên nhiều nguồn, rồi tên cụ thể hơn), bỏ biện pháp quá chung."""
    groups: dict[str, list[dict]] = {}
    for i in items:
        if plain(i["name"]) not in VAGUE_LIFESTYLE:
            groups.setdefault(_lifestyle_group(i["name"]), []).append(i)
    best = [max(g, key=lambda i: (len(i["urls"]), len(i["name"]))) for g in groups.values()]
    return sorted(best, key=lambda i: (-sum(len(x["urls"]) for x in groups[_lifestyle_group(i["name"])]), i["name"]))[:k]


def _dosage_free(text: str) -> bool:
    from agents.explanation_agent import DOSAGE

    return not DOSAGE.search(text or "")


def decide(flags: list[dict], prediction: dict | None) -> tuple[str, list[str]]:
    """Kết luận + lý do (thông điệp của các cờ luật làm căn cứ)."""
    by_id = {f["rule_id"]: f for f in flags or []}
    if "R01" in by_id or "R03" in by_id:
        return "diabetes", [by_id[r]["message"] for r in ("R01", "R03") if r in by_id]
    if "R04" in by_id:
        return "possible_diabetes", [by_id[r]["message"] for r in ("R04", "R02") if r in by_id]
    if "R02" in by_id:
        return "prediabetes", [by_id["R02"]["message"]]
    if prediction and prediction.get("prediction") == 1:
        return "high_risk", []
    return "low", []


def treatment_options(level: str) -> tuple[list[dict], list[dict]]:
    """(thuốc/nhóm thuốc, biện pháp lối sống) cho kết luận, gộp nhiều tên bệnh và cộng số nguồn."""
    from retrieval.kg_tools import _q, _title_map

    keys = DISEASES.get(level)
    if not keys:
        return [], []
    rows = _q("""MATCH (d:$LABEL:Disease)-[r:TREATED_BY]->(x:$LABEL) WHERE d.name_key IN $keys
                   AND (x:Drug OR x:DrugClass OR x:Lifestyle)
                 OPTIONAL MATCH (x)-[:BELONGS_TO]->(c:$LABEL:DrugClass)
                 RETURN x.id AS id, x.name AS name, [l IN labels(x) WHERE l IN ['Drug','DrugClass','Lifestyle']][0] AS type,
                        r.source_urls AS urls, r.evidence AS evidence, d.name AS disease, collect(DISTINCT c.name) AS classes""",
              keys=keys)
    merged: dict[str, dict] = {}
    for r in rows:
        if any(s in plain(r["name"]) for s in SKIP_NAME):
            continue
        item = merged.setdefault(r["id"], {"name": r["name"], "type": r["type"], "classes": r["classes"], "urls": [],
                                           "quote": None, "url": None, "disease": r["disease"]})
        item["urls"] = list(dict.fromkeys(item["urls"] + (r["urls"] or [])))
        if item["quote"] is None:
            for quote, url in zip(r["evidence"] or [], r["urls"] or []):
                if _dosage_free(quote):
                    item["quote"], item["url"] = quote, url
                    break
    items = sorted((i for i in merged.values() if i["quote"]), key=lambda i: (-len(i["urls"]), i["name"]))
    drugs = [i for i in items if i["type"] in DRUG_TYPES]
    if level == "prediabetes":
        # Chỉ giữ thuốc cũng là thuốc điều trị đái tháo đường (vd. Metformin); bỏ thuốc hạ áp... bị trích lẫn từ cùng đoạn
        antidiabetic = {r["name"] for r in _all_diabetes_drugs()}
        drugs = [i for i in drugs if i["name"] in antidiabetic]
    drugs = drugs[:MAX_DRUGS]
    lifestyle = pick_lifestyle([i for i in items if i["type"] == "Lifestyle"])
    for d in drugs:                       # tên nhóm thuốc viết hoa toàn bộ thường là tên biệt dược bị trích lẫn
        d["classes"] = [c for c in d["classes"] if not c.isupper() or len(c) <= 6]
    titles = _title_map({i["url"] for i in drugs + lifestyle})
    for i in drugs + lifestyle:
        i["title"] = titles.get(i["url"])
    return drugs, lifestyle


def _all_diabetes_drugs() -> list[dict]:
    from retrieval.kg_tools import _q

    return _q("""MATCH (d:$LABEL:Disease)-[:TREATED_BY]->(x:$LABEL) WHERE d.name_key IN $keys AND (x:Drug OR x:DrugClass)
                 RETURN DISTINCT x.name AS name""", keys=DIABETES)


class TreatmentInfoAgent(BaseAgent):
    name = "TreatmentInfoAgent"
    version = "1.0"
    input_contract = "flags (Rule Agent) + prediction (DL Agent)"
    output_contract = "verdict {level, text, reasons}, drugs[], lifestyle[] (từ KG, có nguồn, không liều)"

    # [LUỒNG 8c] Kết luận theo ngưỡng xét nghiệm + tra thuốc / biện pháp thường dùng trong KG.
    def process(self, flags: list | None = None, prediction: dict | None = None) -> tuple[str, dict, list[Evidence]]:
        level, reasons = decide(flags or [], prediction)
        drugs, lifestyle, error = [], [], None
        if level in DISEASES:
            try:
                drugs, lifestyle = treatment_options(level)
            except Exception as exc:                 # Neo4j lỗi: vẫn trả kết luận, chỉ thiếu phần thuốc
                error = f"{type(exc).__name__}: {exc}"[:160]
        evidence = [Evidence(n=k, text=f"{i['disease']} điều trị bằng {i['name']}", quote=i["quote"], url=i["url"],
                             title=i.get("title"), kind="graph", triple=[i["disease"], "TREATED_BY", i["name"]])
                    for k, i in enumerate(drugs + lifestyle, start=1)]
        payload = {"verdict": {"level": level, "text": VERDICT_TEXT[level], "reasons": reasons},
                   "drugs": drugs, "lifestyle": lifestyle, "kg_error": error}
        return "ok", payload, evidence
