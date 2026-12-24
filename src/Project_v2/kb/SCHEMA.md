# Schema của cơ sở dữ liệu đồ thị (Neo4j, nhãn `DKG2`)

Graph DB được khởi tạo từ `kb/DB_diabet.cypher` (`python -m kb.init_db --reset`). File đó được sinh từ
`kb/build_kg.ipynb` (`python -m kb.load_neo4j --export kb/DB_diabet.cypher`). Neo4j Community chỉ có một database người dùng,
nên mọi node của v2 mang nhãn `DKG2` để không lẫn với KG của v1 (nhãn `DKG`).

Số liệu dưới đây là của KG dựng từ 34 nguồn (lần xuất 13/11/2026): 20 trang Long Châu, 12 bài Vinmec và 2 văn bản PDF của
Bộ Y tế (QĐ 3319/QĐ-BYT, QĐ 3798/QĐ-BYT); tổng 1.771 node, 4.480 quan hệ. Thêm nguồn rồi chạy lại notebook thì số liệu tăng.

```
(:Feature)-[:MAPS_TO]->(:Test|RiskFactor|Disease)          cầu nối cột dataset ↔ tri thức
(:Disease)-[:HAS_SYMPTOM]->(:Symptom)
(:Disease)-[:HAS_RISK_FACTOR]->(:RiskFactor|Disease)
(:Disease)-[:HAS_COMPLICATION]->(:Disease)
(:Disease)-[:DIAGNOSED_BY {op, value, value_max, unit}]->(:Test)   ngưỡng chẩn đoán dạng số
(:Disease)-[:TREATED_BY]->(:Drug|DrugClass|Lifestyle)
(:Disease)-[:PREVENTED_BY]->(:Lifestyle)
(:Drug)-[:BELONGS_TO]->(:DrugClass)
(:Drug|DrugClass)-[:HAS_SIDE_EFFECT]->(:SideEffect)
(:Drug|DrugClass)-[:CONTRAINDICATED_IN]->(:Disease)
(:Chunk)-[:MENTIONS]->(:Entity)        (:Chunk)-[:FROM]->(:Source)
```

## Node

| Nhãn | Số lượng | Thuộc tính |
|---|---|---|
| `DKG2` (mọi node) | 1.771 | `id` (duy nhất) |
| `Entity` / `DKG2Entity` | 1.257 | `name`, `name_key` (khóa không dấu), `aliases`, `aliases_text`, `mention_count`, `sources` (URL), `embedding` (bge-m3, 1024 chiều) |
| ↳ `Disease` | 299 | |
| ↳ `Symptom` | 232 | |
| ↳ `Lifestyle` | 218 | |
| ↳ `RiskFactor` | 198 | |
| ↳ `SideEffect` | 94 | |
| ↳ `Test` | 84 | |
| ↳ `Drug` | 80 | |
| ↳ `DrugClass` | 44 | |
| ↳ `Feature` | 8 | thêm `column` (tên cột dataset), `unit`, `note` |
| `Chunk` / `DKG2Chunk` | 480 | `heading`, `text`, `title`, `url`, `embedding` |
| `Source` | 34 | `url`, `title`, `page_type` (benh / bai-viet / thuoc / thanh-phan), `topic` |

`id` có dạng `<Loại>:<name_key>` (ví dụ `Disease:dai thao duong tuyp 2`), mã băm 16 ký tự cho Chunk, và URL cho Source.

## Quan hệ

| Kiểu | Số lượng | Thuộc tính |
|---|---|---|
| `MENTIONS` | 2.343 | |
| `FROM` | 480 | |
| `HAS_RISK_FACTOR` | 333 | Mọi quan hệ ngữ nghĩa có: `evidence` (danh sách câu trích nguyên văn), `source_urls`, `confidence`, `tasks` (guided/generic/threshold), `key` |
| `HAS_SYMPTOM` | 279 | |
| `TREATED_BY` | 253 | |
| `PREVENTED_BY` | 167 | |
| `HAS_COMPLICATION` | 203 | |
| `HAS_SIDE_EFFECT` | 98 | |
| `DIAGNOSED_BY` | 210 | thêm (khi là ngưỡng số) `op` (>=, >, <=, <, range), `value`, `value_max`, `max_exclusive`, `unit` (%, mg/dL, mmol/L) |
| `CONTRAINDICATED_IN` | 51 | |
| `MAPS_TO` | 37 | (cầu nối, không có câu trích) |
| `BELONGS_TO` | 26 | |

Không có liều thuốc trong KG: các mục "Liều dùng / Cách dùng / Quá liều / Quên liều / Chỉnh liều" của trang thuốc bị bỏ
ngay ở bước chia chunk (`kb/parse.py: DOSAGE_SECTION`), nên không thành quan hệ cũng không thành đoạn văn cho RAG.
Với nguồn Vinmec và PDF của Bộ Y tế (liều viết lẫn trong đoạn văn), mục "cách dùng / cách sử dụng" và từng dòng có liều thuốc
(số + mg/mcg/UI/đơn vị/viên, hoặc chữ "liều"; giữ mg/dL, mmol/L của xét nghiệm) bị bỏ (`kb/parse.py: DOSAGE_LINE`).

## Ràng buộc và chỉ mục

| Tên | Loại | Trên |
|---|---|---|
| `dkg2_id` | ràng buộc duy nhất | `(:DKG2).id` |
| `dkg2_entity_names` | fulltext | `(:DKG2Entity)` các trường `name`, `aliases_text`, `name_key` |
| `dkg2_chunk_embedding` | vector, cosine, 1024 chiều | `(:DKG2Chunk).embedding` |
| `dkg2_entity_embedding` | vector, cosine, 1024 chiều | `(:DKG2Entity).embedding` |

## Kiểm tra sau khi khởi tạo (`python -m kb.init_db --verify`)

1. Số node/quan hệ khớp phần đầu file `DB_diabet.cypher`.
2. Mọi quan hệ ngữ nghĩa có câu trích và URL nguồn.
3. Ràng buộc và 3 chỉ mục ở trạng thái `ONLINE`.
4. Mọi truy vấn đọc trong `kb/queries.cypher` đều trả kết quả.

Các truy vấn mẫu (để demo và trả lời câu hỏi vấn đáp 22, 24, 46) nằm trong `kb/queries.cypher`: triệu chứng, ngưỡng HbA1c,
truy vấn nhiều bước bệnh → thuốc → nhóm thuốc, cầu nối Feature, biến chứng 2 bước, fulltext, vector, nguồn gốc chunk,
và minh họa tạo/đọc/xóa một node `DemoPatient` (dữ liệu giả, không mang nhãn `DKG2`).
