"""Truy xuất lai (Knowledge Graph + RAG) theo đúng 6 bước của tài liệu kiến trúc §7.2.

1. Hiểu câu hỏi       interpret(): ý định (triệu chứng, chẩn đoán, điều trị, thuốc...) và cụm thực thể. Có LLM thì nhờ LLM
                      tách, không có (hoặc LLM lỗi) thì dùng luật từ khóa.
2. Nhận diện thực thể link(): fulltext + vector trên node Entity → id node trong KG.
3. Truy xuất đồ thị   graph_facts(): duyệt 1–2 bước theo quan hệ hợp với ý định, tra thuốc, đối chiếu chỉ số với ngưỡng.
4. Truy xuất tài liệu document_hits(): vector search trên Chunk + BM25 (từ khóa), gộp bằng Reciprocal Rank Fusion.
5. Xếp hạng bằng chứng rank(): RRF có trọng số trên các danh sách; quan hệ đồ thị được đoạn văn xác nhận (hai nguồn
                      cùng nói một điều) được đẩy lên ngay sau đoạn văn đó; bỏ trùng.
6. Ghi nguồn          mỗi bằng chứng có {text, quote, url, title, node_ids, kind, score} để trích dẫn [n].

`mode` dùng để so sánh trong đánh giá truy xuất: "keyword" (chỉ BM25), "vector" (chỉ vector), "graph" (chỉ KG),
"hybrid" (đầy đủ).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, Field

import config
from kb.textutil import plain, source_title
from retrieval import kg_tools

Mode = Literal["keyword", "vector", "graph", "hybrid"]
RRF_K = 60
DOC_WEIGHT, GRAPH_WEIGHT = 1.0, 0.6   # đoạn văn khớp câu hỏi trực tiếp hơn; quan hệ đồ thị bổ sung mệnh đề ngắn gọn
# Quan hệ đồ thị được đoạn văn xác nhận thì nhận một phần điểm của chính đoạn văn đó (đứng ngay sau nó):
BOTH_SOURCES_SHARE = 0.95         # câu trích của quan hệ nằm trong đoạn văn tìm được (hai nguồn xác nhận nhau)
SAME_PAGE_SHARE = 0.7             # quan hệ đến từ cùng trang với một đoạn văn tìm được

# Ý định → (quan hệ trong KG, từ khóa nhận diện trên văn bản không dấu)
INTENTS: dict[str, tuple[list[str], str]] = {
    "symptom": (["HAS_SYMPTOM"], r"trieu chung|dau hieu|bieu hien|nhan biet"),
    "complication": (["HAS_COMPLICATION"], r"bien chung|nguy hiem|hau qua|anh huong"),
    "risk_factor": (["HAS_RISK_FACTOR"], r"nguyen nhan|yeu to|nguy co|ai de|doi tuong|vi sao|tai sao|do dau"),
    "diagnosis": (["DIAGNOSED_BY"], r"chan doan|xet nghiem|chi so|nguong|hba1c|duong huyet|glucose|bao nhieu"),
    "treatment": (["TREATED_BY"], r"dieu tri|chua|kiem soat|insulin|thuoc nao|dung thuoc"),
    "prevention": (["PREVENTED_BY", "TREATED_BY"], r"phong ngua|phong tranh|an uong|che do an|nen an|van dong|tap luyen|loi song"),
    "drug": (["BELONGS_TO", "HAS_SIDE_EFFECT", "CONTRAINDICATED_IN", "TREATED_BY"],
             r"tac dung phu|chong chi dinh|nhom thuoc|metformin|gliclazide|glimepiride|sitagliptin|dapagliflozin"
             r"|empagliflozin|acarbose|linagliptin|vildagliptin|insulin"),
    "definition": ([], r"la gi|la benh gi|khai niem|phan loai|co may loai|co nhung loai"),
}
DEFAULT_DISEASE = "Đái tháo đường"


class QueryPlan(BaseModel):
    """Phân tích câu hỏi để tra cứu Knowledge Graph."""

    intents: list[Literal["symptom", "complication", "risk_factor", "diagnosis", "treatment", "prevention", "drug",
                          "definition"]] = Field(default_factory=list, description="Các ý định của câu hỏi (1–3)")
    entities: list[str] = Field(default_factory=list,
                                description="Tên bệnh / thuốc / xét nghiệm / triệu chứng được nhắc trong câu hỏi, đúng chữ")
    rewritten: str = Field(default="", description="Câu truy vấn ngắn gọn để tìm đoạn văn")


@dataclass
class Evidence:
    text: str                       # mệnh đề ngắn ("Đái tháo đường tuýp 2 có triệu chứng Khát nước")
    quote: str                      # câu trích nguyên văn từ tài liệu nguồn
    url: str | None
    title: str | None
    kind: str                       # graph | chunk | threshold
    node_ids: list[str] = field(default_factory=list)
    score: float = 0.0
    triple: list[str] | None = None

    def as_dict(self) -> dict:
        return {"text": self.text, "quote": self.quote, "url": self.url, "title": self.title, "kind": self.kind,
                "node_ids": self.node_ids, "score": round(self.score, 4), "triple": self.triple}


# ---- Bước 1: hiểu câu hỏi ------------------------------------------------------------------------------------------
INTERPRET_PROMPT = ("Bạn phân tích câu hỏi về bệnh tiểu đường để tra cứu một Knowledge Graph y khoa tiếng Việt. "
                    "Chọn 1–3 ý định phù hợp nhất. entities: chỉ những tên bệnh, thuốc, xét nghiệm, triệu chứng, yếu tố "
                    "nguy cơ được NHẮC TRONG câu hỏi (chép đúng chữ), không thêm. rewritten: câu truy vấn ngắn để tìm đoạn văn.")


def rule_plan(question: str) -> QueryPlan:
    text = plain(question)
    intents = [name for name, (_, pattern) in INTENTS.items() if re.search(pattern, text)]
    return QueryPlan(intents=intents[:3] or ["definition"], entities=[], rewritten=question)


# [LUỒNG 8 - bước 1/6] Hiểu câu hỏi: ý định (triệu chứng, chẩn đoán, thuốc…) + tên thực thể. LLM, lỗi thì dùng luật.
def interpret(question: str, llm=None) -> tuple[QueryPlan, str]:
    """Trả về (kế hoạch truy vấn, nguồn phân tích: llm | rule)."""
    if llm is not None:
        try:
            plan = llm.structured(QueryPlan, INTERPRET_PROMPT, question, think=config.THINK)
            rules = rule_plan(question)
            plan.intents = list(dict.fromkeys(plan.intents + rules.intents))[:4] or rules.intents
            plan.rewritten = plan.rewritten or question
            return plan, "llm"
        except Exception:               # LLM tắt hoặc trả sai schema → luật dự phòng
            pass
    return rule_plan(question), "rule"


# ---- Bước 2: nhận diện thực thể -----------------------------------------------------------------------------------
# [LUỒNG 8 - bước 2/6] Nhận diện thực thể: tìm node khớp trong KG bằng fulltext (tên) + vector (nghĩa).
def link(plan: QueryPlan, question: str, k: int = 3, min_score: float = 0.55) -> list[dict]:
    mentions = plan.entities or [question]
    found: dict[str, dict] = {}
    for mention in mentions[:4]:
        for entity in kg_tools.link_entities(mention, k=k)["entities"]:
            if entity["score"] >= min_score and entity["type"] != "Feature":
                found.setdefault(entity["id"], {**entity, "mention": mention})
    if not any(e["type"] == "Disease" for e in found.values()) and "drug" not in plan.intents:
        for entity in kg_tools.link_entities(DEFAULT_DISEASE, k=1)["entities"]:
            found.setdefault(entity["id"], {**entity, "mention": DEFAULT_DISEASE, "default": True})
    return sorted(found.values(), key=lambda e: -e["score"])[:5]


# ---- Bước 3: truy xuất đồ thị -------------------------------------------------------------------------------------
# [LUỒNG 8 - bước 3/6] Truy xuất đồ thị: duyệt quan hệ của thực thể theo ý định (Cypher trong kg_tools.py).
def graph_facts(plan: QueryPlan, entities: list[dict], limit: int = 12) -> list[dict]:
    relations = sorted({r for intent in plan.intents for r in INTENTS[intent][0]})
    facts: list[dict] = []
    for entity in entities[:3]:
        if entity["type"] in {"Drug", "DrugClass"}:
            facts += kg_tools.drug_info(entity["id"]).get("facts", [])
        elif relations:
            facts += kg_tools.neighbors(entity["id"], relations=relations, hops=1, limit=limit).get("facts", [])
        else:                            # câu hỏi định nghĩa: lấy quan hệ phổ biến nhất của thực thể
            facts += kg_tools.neighbors(entity["id"], hops=1, limit=limit // 2).get("facts", [])
    if "diagnosis" in plan.intents:
        text = plain(" ".join(plan.entities) + " " + plan.rewritten)
        for feature, words in (("HbA1c_level", ("hba1c", "a1c")), ("blood_glucose_level", ("duong huyet", "glucose", "duong mau"))):
            if any(w in text for w in words):
                facts += kg_tools.explain_feature(feature).get("facts", [])
    return facts


def feature_facts(feature: str, value=None) -> dict:
    """Đối chiếu một chỉ số của bệnh nhân với ngưỡng trong KG (dùng cho câu hỏi sinh từ hồ sơ)."""
    return kg_tools.explain_feature(feature, value)


# ---- Bước 4: truy xuất tài liệu -----------------------------------------------------------------------------------
@lru_cache
def _bm25_index():
    from rank_bm25 import BM25Okapi

    rows = kg_tools._q("MATCH (c:$LABEL:Chunk) RETURN c.id AS id, c.heading AS heading, c.title AS title, c.url AS url, "
                       "c.text AS text ORDER BY c.id")
    docs = [dict(r) for r in rows]
    tokens = [plain(f"{d['title']} {d['heading']} {d['text']}").split() for d in docs]
    return BM25Okapi(tokens), docs


def _chunk_fact(doc: dict, score: float) -> dict:
    return {"fact": f"{source_title(doc['title'])} — mục \"{doc['heading']}\"", "quote": doc["text"][:700],
            "source_url": doc["url"], "title": source_title(doc["title"]), "score": round(score, 3),
            "node_ids": [doc["id"]], "kind": "chunk"}


def keyword_hits(query: str, k: int = 6) -> list[dict]:
    bm25, docs = _bm25_index()
    scores = bm25.get_scores(plain(query).split())
    order = sorted(range(len(docs)), key=lambda i: -scores[i])[:k]
    return [_chunk_fact(docs[i], float(scores[i])) for i in order if scores[i] > 0]


def vector_hits(query: str, k: int = 6) -> list[dict]:
    return kg_tools.search_chunks(query, k=min(k, 6))["facts"]


# [LUỒNG 8 - bước 4/6] Truy xuất tài liệu: tìm đoạn văn gốc bằng vector + BM25, gộp bằng RRF.
def document_hits(query: str, k: int = 6, mode: Mode = "hybrid") -> list[dict]:
    if mode == "keyword":
        return keyword_hits(query, k)
    if mode == "vector":
        return vector_hits(query, k)
    return rrf([vector_hits(query, k), keyword_hits(query, k)], key=lambda f: f["node_ids"][0])[:k]


# ---- Bước 5: xếp hạng ----------------------------------------------------------------------------------------------
def rrf(lists: list[list[dict]], key, weights: list[float] | None = None) -> list[dict]:
    """Reciprocal Rank Fusion: điểm = Σ w / (RRF_K + hạng). Phần tử xuất hiện ở nhiều danh sách được cộng dồn."""
    scores, items = {}, {}
    for i, ranked in enumerate(lists):
        w = (weights or [1.0] * len(lists))[i]
        for rank, item in enumerate(ranked, start=1):
            k = key(item)
            scores[k] = scores.get(k, 0.0) + w / (RRF_K + rank)
            items.setdefault(k, item)
    for k in items:
        items[k] = {**items[k], "rrf": scores[k]}
    return sorted(items.values(), key=lambda it: -it["rrf"])


# [LUỒNG 8 - bước 5/6] Xếp hạng bằng chứng: RRF có trọng số, đẩy quan hệ được đoạn văn xác nhận lên, bỏ trùng.
# [LUỒNG 8 - bước 6/6] Ghi nguồn: mỗi bằng chứng giữ url, title, câu trích để báo cáo trích dẫn [n].
def rank(graph: list[dict], docs: list[dict], top_k: int = 8) -> list[Evidence]:
    """Gộp bằng chứng đồ thị và đoạn văn bằng RRF có trọng số (đoạn văn 1,0, đồ thị 0,6). Quan hệ đồ thị được đoạn văn
    xác nhận (câu trích nằm trong đoạn văn, hoặc cùng trang) nhận một phần điểm của đoạn văn đó; bỏ trùng câu trích."""
    graph_sorted = sorted(graph, key=lambda f: -(f.get("confidence") or 0.5))
    fused = rrf([docs, graph_sorted], key=lambda f: (f["kind"], f["fact"], (f.get("quote") or "")[:80]),
                weights=[DOC_WEIGHT, GRAPH_WEIGHT])
    doc_scores = [(plain(d["quote"]), d.get("source_url"), d["rrf"] * (RRF_K + 1)) for d in fused if d["kind"] == "chunk"]
    out, seen = [], set()
    for item in fused:
        quote = item.get("quote") or ""
        dedupe = plain(quote)[:120] or plain(item["fact"])
        if dedupe in seen:
            continue
        seen.add(dedupe)
        score = item["rrf"] * (RRF_K + 1)          # đưa về thang ~[0, 2]
        if item["kind"] == "graph":
            key = plain(quote)[:60]
            same_text = [s for text, _, s in doc_scores if key and key in text]
            same_page = [s for _, url, s in doc_scores if url and url == item.get("source_url")]
            if same_text:
                score = max(score, BOTH_SOURCES_SHARE * max(same_text))
            elif same_page:
                score = max(score, SAME_PAGE_SHARE * max(same_page))
        kind = "threshold" if (item.get("triple") or [None, None])[1] == "DIAGNOSED_BY" and "(" in item["fact"] else item["kind"]
        out.append(Evidence(item["fact"], quote, item.get("source_url"), item.get("title"), kind,
                            item.get("node_ids", []), score, item.get("triple")))
    return sorted(out, key=lambda e: -e.score)[:top_k]


# ---- Toàn bộ quy trình ---------------------------------------------------------------------------------------------
# [LUỒNG 8] Chạy đủ 6 bước truy xuất của PDF §7.2; bước nào lỗi (Neo4j/Ollama tắt) thì các bước khác vẫn chạy.
def retrieve(question: str, *, mode: Mode = "hybrid", llm=None, top_k: int = 8, plan: QueryPlan | None = None) -> dict:
    """Chạy 6 bước. Trả về bằng chứng đã xếp hạng kèm vết của từng bước (để giải thích và gỡ lỗi)."""
    source = "given"
    if plan is None:
        plan, source = interpret(question, llm if mode in {"graph", "hybrid"} else None)
    query = plan.rewritten or question
    entities, graph, docs, errors = [], [], [], []
    # Mỗi bước chịu lỗi riêng: Ollama tắt (không có embedding) vẫn còn BM25; một bước lỗi không làm mất bước khác.
    if mode in {"graph", "hybrid"}:
        try:
            entities = link(plan, question)
            graph = graph_facts(plan, entities)
        except Exception as exc:
            errors.append(f"truy xuất đồ thị: {type(exc).__name__}: {exc}"[:200])
    if mode != "graph":
        try:
            docs = document_hits(query, k=6, mode="hybrid" if mode == "hybrid" else mode)
        except Exception as exc:
            errors.append(f"truy xuất đoạn văn ({mode}): {type(exc).__name__}: {exc}"[:200])
            if mode == "hybrid":
                try:
                    docs = keyword_hits(query, 6)
                except Exception as exc2:
                    errors.append(f"BM25: {type(exc2).__name__}"[:200])
    if errors and not graph and not docs:
        raise RuntimeError("; ".join(errors))
    evidence = rank(graph, docs, top_k)
    return {"evidence": [e.as_dict() for e in evidence],
            "steps": {"interpret": {**plan.model_dump(), "source": source},
                      "entities": [{"id": e["id"], "name": e["name"], "type": e["type"], "score": e["score"]}
                                   for e in entities],
                      "graph_facts": len(graph), "document_hits": len(docs), "mode": mode, "errors": errors}}
