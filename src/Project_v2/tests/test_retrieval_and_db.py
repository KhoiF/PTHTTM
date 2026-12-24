"""Truy xuất lai, khởi tạo graph DB từ file Cypher, truy vấn mẫu."""

import pytest

from kb import init_db
from retrieval.hybrid import rank, rrf, rule_plan


def test_rrf_rewards_items_in_both_lists():
    a = [{"id": "x"}, {"id": "y"}]
    b = [{"id": "y"}, {"id": "z"}]
    fused = rrf([a, b], key=lambda i: i["id"])
    assert fused[0]["id"] == "y"


def test_rank_puts_corroborated_graph_fact_right_after_its_chunk():
    docs = [{"fact": "c1", "quote": "Người bệnh khát nước nhiều và đi tiểu nhiều.", "source_url": "u1", "kind": "chunk",
             "node_ids": ["c1"]},
            {"fact": "c2", "quote": "nội dung khác", "source_url": "u2", "kind": "chunk", "node_ids": ["c2"]}]
    graph = [{"fact": "g-lone", "quote": "câu không có trong đoạn văn nào", "source_url": "u9", "kind": "graph"},
             {"fact": "g-ok", "quote": "khát nước nhiều", "source_url": "u1", "kind": "graph"}]
    order = [e.text for e in rank(graph, docs)]
    assert order.index("c1") < order.index("g-ok") < order.index("g-lone")


def test_rule_plan_detects_intents():
    assert "symptom" in rule_plan("Triệu chứng của tiểu đường là gì?").intents
    assert "drug" in rule_plan("Metformin có tác dụng phụ gì?").intents


def test_read_statements_and_label_remap(tmp_path):
    f = tmp_path / "x.cypher"
    f.write_text("// Xuất ngày 01/01/2026: 2 node, 1 quan hệ\nCREATE CONSTRAINT dkg_id IF NOT EXISTS FOR (n:DKG) "
                 "REQUIRE n.id IS UNIQUE;\nUNWIND [\n  {`id`: \"a;b\"}\n] AS row\nMERGE (n:DKG {id: row.id}) "
                 "SET n:DKGEntity;\n", encoding="utf-8")
    statements, expected = init_db.read_statements(f, "DKG", "DKG2")
    assert expected == {"nodes": 2, "relationships": 1} and len(statements) == 2
    assert "dkg2_id" in statements[0] and "(n:DKG2)" in statements[0] and "DKG2Entity" in statements[1]
    assert "a;b" in statements[1]


def test_sample_queries_parse():
    queries = init_db.sample_queries()
    names = {q["name"] for q in queries}
    assert {"symptoms", "hba1c_thresholds", "drug_multihop", "vector_chunks"} <= names
    assert {q["kind"] for q in queries if q["name"] == "create_patient"} == {"write"}


@pytest.mark.neo4j
def test_database_verifies():
    from kb.load_neo4j import get_driver
    import config
    expected = init_db.read_statements(config.CYPHER_PATH)[1]
    with get_driver() as driver:
        checks = init_db.verify(driver, expected)
    assert all(ok for _, ok, _ in checks), [c for c in checks if not c[1]]


@pytest.mark.neo4j
@pytest.mark.ollama
def test_hybrid_retrieval_returns_sourced_evidence():
    from retrieval.hybrid import retrieve
    result = retrieve("Biến chứng của tiểu đường tuýp 2", top_k=6)
    assert result["evidence"] and all(e["url"] for e in result["evidence"])
    assert any("tieu-duong" in e["url"] or "bien-chung" in e["url"] for e in result["evidence"][:3])
    assert result["steps"]["entities"] and result["steps"]["errors"] == []


@pytest.mark.neo4j
def test_feature_threshold_check_marks_met():
    from retrieval import kg_tools
    result = kg_tools.explain_feature("HbA1c_level", 6.8)
    assert any(t["met"] and t["value"] == 6.5 for t in result["thresholds"])
