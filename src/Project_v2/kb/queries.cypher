// =====================================================================================================================
// Truy vấn Cypher mẫu trên Knowledge Graph tiểu đường (nhãn DKG2). Mở Neo4j Browser (http://localhost:7474) rồi dán
// từng khối, hoặc để `python -m kb.init_db --verify` chạy tự động các khối đọc.
// Mỗi khối bắt đầu bằng `// @ten: mô tả`. Khối [write] / [cleanup] chỉ để minh họa lệnh ghi, không chạy khi kiểm tra.
// =====================================================================================================================

// @symptoms: Triệu chứng của đái tháo đường tuýp 2 (1 bước, kèm câu trích và URL nguồn)
MATCH (d:DKG2:Disease {name_key: 'dai thao duong tuyp 2'})-[r:HAS_SYMPTOM]->(s:DKG2:Symptom)
RETURN d.name AS benh, s.name AS trieu_chung, r.evidence[0] AS cau_trich, r.source_urls[0] AS nguon
ORDER BY r.confidence DESC LIMIT 15;

// @hba1c_thresholds: Ngưỡng chẩn đoán dựa trên HbA1c (thuộc tính số trên quan hệ DIAGNOSED_BY)
MATCH (d:DKG2:Disease)-[r:DIAGNOSED_BY]->(t:DKG2:Test)
WHERE t.name_key CONTAINS 'hba1c' AND r.op IS NOT NULL
RETURN d.name AS tinh_trang, t.name AS xet_nghiem, r.op AS phep_so_sanh, r.value AS gia_tri, r.value_max AS gia_tri_max,
       r.unit AS don_vi, r.evidence[0] AS cau_trich
ORDER BY r.value;

// @drug_multihop: Nhiều bước: bệnh → thuốc điều trị → nhóm thuốc, kèm tác dụng phụ của thuốc
MATCH (d:DKG2:Disease)-[:TREATED_BY]->(dr:DKG2:Drug)-[:BELONGS_TO]->(c:DKG2:DrugClass)
OPTIONAL MATCH (dr)-[:HAS_SIDE_EFFECT]->(e:DKG2:SideEffect)
RETURN d.name AS benh, dr.name AS thuoc, c.name AS nhom_thuoc, collect(DISTINCT e.name)[..8] AS tac_dung_phu
LIMIT 10;

// @drug_facts: Thông tin một thuốc (tác dụng phụ, chống chỉ định), không có liều dùng
MATCH (dr:DKG2:Drug)-[r:HAS_SIDE_EFFECT|CONTRAINDICATED_IN]->(x:DKG2)
WHERE dr.name_key CONTAINS 'metformin'
RETURN dr.name AS thuoc, type(r) AS quan_he, x.name AS doi_tuong, r.evidence[0] AS cau_trich
LIMIT 20;

// @feature_bridge: Cầu nối dữ liệu ↔ tri thức: cột bmi của dataset → yếu tố nguy cơ → bệnh có yếu tố nguy cơ đó
MATCH (f:DKG2:Feature {name_key: 'bmi'})-[:MAPS_TO]->(rf:DKG2)<-[r:HAS_RISK_FACTOR]-(d:DKG2:Disease)
RETURN f.name AS dac_trung, rf.name AS yeu_to_nguy_co, d.name AS benh, r.source_urls[0] AS nguon
LIMIT 15;

// @complication_two_hops: 2 bước: biến chứng của đái tháo đường và triệu chứng của chính biến chứng đó
MATCH (d:DKG2:Disease {name_key: 'dai thao duong'})-[:HAS_COMPLICATION]->(c:DKG2:Disease)-[:HAS_SYMPTOM]->(s:DKG2:Symptom)
RETURN c.name AS bien_chung, collect(DISTINCT s.name)[..6] AS trieu_chung_cua_bien_chung
LIMIT 10;

// @fulltext_entity: Tìm thực thể theo tên bằng chỉ mục fulltext (khóa không dấu)
CALL db.index.fulltext.queryNodes('dkg2_entity_names', 'name_key:(tang huyet ap)') YIELD node, score
WHERE node:DKG2
RETURN node.name AS thuc_the, [l IN labels(node) WHERE NOT l IN ['DKG2', 'Entity', 'DKG2Entity']][0] AS loai, score
LIMIT 5;

// @vector_chunks: Tìm kiếm ngữ nghĩa: các đoạn văn gần nhất với một đoạn văn về HbA1c (vector index, cosine)
MATCH (q:DKG2:Chunk) WHERE toLower(q.heading) CONTAINS 'hba1c'
WITH q LIMIT 1
CALL db.index.vector.queryNodes('dkg2_chunk_embedding', 5, q.embedding) YIELD node, score
RETURN node.heading AS muc, node.title AS trang, round(score, 3) AS cosine;

// @provenance: Nguồn gốc: chunk → trang nguồn (Long Châu / Vinmec / PDF Bộ Y tế), và các thực thể chunk đó nhắc tới
MATCH (c:DKG2:Chunk)-[:FROM]->(s:DKG2:Source)
OPTIONAL MATCH (c)-[:MENTIONS]->(e:DKG2)
RETURN s.title AS trang, c.heading AS muc, collect(e.name)[..5] AS thuc_the
LIMIT 5;

// @schema_overview: Thống kê: số quan hệ theo kiểu
MATCH (:DKG2)-[r]->(:DKG2)
RETURN type(r) AS quan_he, count(*) AS so_luong ORDER BY so_luong DESC;

// =====================================================================================================================
// TRUY VẤN ĐỂ TRÌNH BÀY: trả về node/quan hệ để Neo4j Browser VẼ ĐỒ THỊ (bấm nút "Graph" ở khung kết quả)
// =====================================================================================================================

// @viz_schema: Schema thực tế của KG: (loại node) -[quan hệ]-> (loại node) và số lượng (chỉ nhãn DKG2)
MATCH (a:DKG2)-[r]->(b:DKG2)
WITH [l IN labels(a) WHERE NOT l IN ['DKG2', 'Entity', 'DKG2Entity', 'DKG2Chunk']][0] AS tu, type(r) AS quan_he,
     [l IN labels(b) WHERE NOT l IN ['DKG2', 'Entity', 'DKG2Entity', 'DKG2Chunk']][0] AS den
RETURN tu, quan_he, den, count(*) AS so_luong ORDER BY so_luong DESC;

// @viz_relation_types: Vẽ: mỗi kiểu quan hệ một ví dụ thật (đồ thị nhỏ có đủ 9 quan hệ ngữ nghĩa + MAPS_TO, dùng làm "schema")
MATCH (a:DKG2)-[r]->(b:DKG2)
WHERE NOT type(r) IN ['MENTIONS', 'FROM']
WITH type(r) AS loai, collect([a, r, b])[0] AS vd
RETURN vd[0] AS a, vd[1] AS r, vd[2] AS b;

// @viz_all: Vẽ TOÀN BỘ KG: 1.257 thực thể + 1.657 quan hệ giữa chúng (không gồm đoạn văn/trang nguồn).
// Trước khi chạy trong Neo4j Browser: :config initialNodeDisplay: 1500  và  :config maxRows: 5000
MATCH (n:DKG2:Entity)
OPTIONAL MATCH (n)-[r]->(m:DKG2:Entity)
RETURN n, r, m;

// @viz_overview: Vẽ: đái tháo đường tuýp 2 và tối đa 4 quan hệ mỗi loại (triệu chứng, biến chứng, nguy cơ, chẩn đoán, điều trị)
MATCH (d:DKG2:Disease {name_key: 'dai thao duong tuyp 2'})-[r:HAS_SYMPTOM|HAS_COMPLICATION|HAS_RISK_FACTOR|DIAGNOSED_BY|TREATED_BY]->(x:DKG2)
WITH d, type(r) AS t, collect([r, x])[..4] AS xs
UNWIND xs AS p
RETURN d, p[0] AS r, p[1] AS x;

// @viz_feature_bridge: Vẽ: cầu nối dữ liệu ↔ tri thức: cột HbA1c_level, bmi của dataset → xét nghiệm / yếu tố nguy cơ → bệnh
MATCH p = (f:DKG2:Feature)-[:MAPS_TO]->(t:DKG2)<-[:DIAGNOSED_BY|HAS_RISK_FACTOR]-(d:DKG2:Disease)
WHERE f.name_key IN ['HbA1c_level', 'bmi'] AND d.name_key IN ['dai thao duong', 'dai thao duong tuyp 2']
RETURN p LIMIT 15;

// @viz_two_hops: Vẽ: 2 bước: đái tháo đường → biến chứng → triệu chứng của biến chứng
MATCH p = (d:DKG2:Disease {name_key: 'dai thao duong'})-[:HAS_COMPLICATION]->(c:DKG2:Disease)-[:HAS_SYMPTOM]->(s:DKG2:Symptom)
RETURN p LIMIT 20;

// @viz_drug: Vẽ: bệnh → thuốc → nhóm thuốc, và tác dụng phụ / chống chỉ định của Metformin
MATCH p = (d:DKG2:Disease)-[:TREATED_BY]->(dr:DKG2:Drug)-[:BELONGS_TO]->(c:DKG2:DrugClass)
RETURN p
UNION
MATCH p = (m:DKG2:Drug {name_key: 'metformin'})-[:HAS_SIDE_EFFECT|CONTRAINDICATED_IN]->(x:DKG2)
RETURN p LIMIT 12;

// @viz_provenance: Vẽ: nguồn gốc: trang nguồn (Source) ← đoạn văn (Chunk) → thực thể được nhắc tới (Metformin)
MATCH p = (s:DKG2:Source)<-[:FROM]-(c:DKG2:Chunk)-[:MENTIONS]->(e:DKG2:Drug {name_key: 'metformin'})
RETURN p LIMIT 8;

// @create_patient [write]: Minh họa tạo node Patient và quan hệ tới Disease (câu hỏi 22). Dữ liệu giả, không lưu
// bệnh nhân thật; node không mang nhãn DKG2 nên không lẫn vào KG.
MERGE (p:DemoPatient {id: 'demo_001'}) SET p.age = 52, p.bmi = 31.2, p.HbA1c_level = 6.8
WITH p
MATCH (d:DKG2:Disease {name_key: 'dai thao duong tuyp 2'})
MERGE (p)-[:AT_RISK_OF {probability: 0.62, source: 'DL Prediction Agent (ví dụ)'}]->(d)
RETURN p, d;

// @read_patient [write]: Đọc lại bệnh nhân mẫu và các triệu chứng cần theo dõi của bệnh liên quan
MATCH (p:DemoPatient {id: 'demo_001'})-[r:AT_RISK_OF]->(d:DKG2:Disease)-[:HAS_SYMPTOM]->(s:DKG2:Symptom)
RETURN p.id AS benh_nhan, r.probability AS xac_suat, d.name AS benh, collect(s.name)[..5] AS trieu_chung;

// @drop_patient [cleanup]: Xóa bệnh nhân mẫu
MATCH (p:DemoPatient) DETACH DELETE p;
