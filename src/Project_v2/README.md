# Hệ đa agent lai hỗ trợ quyết định bệnh tiểu đường (Project_v2)

Đồ án môn Phát triển hệ thống thông minh — Phan Văn Khôi (B23DCCN447). Hiện thực tài liệu
`project_architecture_multiagent_diabet_v1.pdf` theo kế hoạch trong `PLAN.md`.

> Hệ thống phục vụ học tập và nghiên cứu, **không** phải công cụ chẩn đoán. Kết luận "đạt tiêu chuẩn chẩn đoán" chỉ dựa trên
> ngưỡng xét nghiệm trong tài liệu (không dựa trên xác suất của mô hình); danh sách thuốc thường dùng là thông tin tham khảo
> từ tài liệu, có nguồn, không có liều, thuốc do bác sĩ kê đơn. Luật cảnh báo chưa được chuyên gia y tế duyệt.

## Kiến trúc

```
Người dùng ── Gradio /ui ── FastAPI /api ──► Coordinator Agent (LangGraph)
                                              │
   ┌──────────────────────────────────────────┼─────────────────────────────────────────┐
   │ hỏi kiến thức                             │ có hồ sơ                                 │
   │                                Patient Data Agent ── không hợp lệ ──► trả lỗi       │
   │                                           │ hợp lệ (full / screening)                │
   │                                DL Prediction Agent (mô hình tốt nhất trong 4, SHAP) │
   │                                           │ (lỗi → chạy tiếp ở chế độ suy giảm)      │
   │                                Rule-Based Agent (rules.yaml, ngưỡng lấy từ KG)      │
   ▼                                           ▼                                          │
 KG/RAG Agent (Neo4j KG + vector + BM25, tự lặp khi thiếu bằng chứng) ◄─ mâu thuẫn R10: tra thêm ngưỡng
   │                                           │ có hồ sơ
   │                                Treatment Info Agent (kết luận theo ngưỡng xét nghiệm + thuốc thường dùng từ KG)
   ▼                                           ▼
 Explanation Agent (báo cáo ngắn dựng bằng code; câu hỏi: LLM qwen3.5:9b trả lời 2–4 câu + tự kiểm, template dự phòng)
   ──► Monitoring Agent (runs/trace.jsonl) ──► báo cáo
```

Hình chi tiết: `agents/figures/coordinator_graph.png` (sinh trong `agents/demo_agents.ipynb`).

| Tầng (PDF §2.1) | Thành phần | Ở đâu |
|---|---|---|
| 1. User Interaction | Gradio: form hồ sơ, câu hỏi, báo cáo, 7 tab "bên trong hệ thống" | `app/app.py` |
| 2. API & Data Processing | FastAPI (`/api/assess`, `/api/ask`, `/api/trace/{id}`, `/api/health`, ...) + Patient Data Agent | `api/main.py`, `agents/data_agent.py` |
| 3. Multiagent Coordination | Coordinator: thuật toán 12 bước (PDF §5.3) + nhánh điều kiện, hàm tổng hợp F | `agents/coordinator.py` |
| 4. Intelligent Agent | 7 agent chuyên biệt (6 theo PDF + Treatment Info mở rộng) + RL Agent (mô phỏng) | `agents/` |
| 5. Knowledge & Model | Mô hình DL, Neo4j KG (nhãn `DKG2`), truy xuất lai, môi trường RL | `dl/`, `kb/`, `retrieval/`, `rl/` |
| 6. Evaluation & Audit | Trace, test, đánh giá truy xuất và toàn hệ | `runs/`, `tests/`, `eval/` |

| Agent | Mô hình AI | Đầu vào → đầu ra |
|---|---|---|
| Patient Data | Tất định (không LLM) | đặc trưng thô → đặc trưng chuẩn hóa, bộ full/screening, lỗi/cảnh báo |
| DL Prediction | XGBoost / Gaussian NB / Decision Tree / MLP NumPy (chọn theo val) | đặc trưng → dự đoán, xác suất đã hiệu chỉnh, ngưỡng, vùng xám, SHAP, what-if |
| Rule-Based | Luật tường minh | đặc trưng + dự đoán → cờ cảnh báo có nguồn, cần xem lại?, mâu thuẫn? |
| KG/RAG | Knowledge Graph + RAG | câu hỏi / hồ sơ → bằng chứng xếp hạng có URL, đối chiếu chỉ số–ngưỡng |
| Coordinator | Điều phối đa agent | yêu cầu → kết quả tổng hợp (dự đoán / luật / bằng chứng tách biệt) |
| Treatment Info (mở rộng) | Tất định + truy vấn KG | cờ luật + dự đoán → kết luận (đạt tiêu chuẩn chẩn đoán / có thể đạt nếu đo lúc đói / tiền ĐTĐ / nguy cơ cao theo mô hình / thấp) + thuốc, biện pháp thường dùng (có nguồn, không liều) |
| Explanation | Code + LLM (chỉ khi có câu hỏi) | kết quả các agent → báo cáo ngắn viết cho người bệnh: Kết luận (lời thường), Biện pháp và thuốc thường dùng, Chi tiết kỹ thuật, Trả lời (trích dẫn [n]; nguồn có URL ở `knowledge.evidence` và tab Bằng chứng) |
| Monitoring | Giám sát | metadata thực thi → bản ghi audit, metric |
| RL (tùy chọn) | Q-learning | trạng thái mô phỏng → hành động mô phỏng |

Mọi agent trao đổi `AgentMessage(request_id, agent, status, payload, evidence, version, latency_ms, error)`
(`agents/messages.py`) và không ném lỗi ra ngoài: lỗi nằm trong `status = "error"`.

## Cấu trúc thư mục

Logic dùng lại là file `.py` (có test); các bước chạy tuần tự là notebook có giải thích.

```
config.py, nbstyle.py, PLAN.md
data/      diabetes_prediction_dataset.csv
dl/        eda.ipynb, train_dl.ipynb                      ← notebook
           preprocess.py, models.py (XGBoost, Gaussian NB, Decision Tree, MLP thuần NumPy), trainer.py,
           experiment.py (Optuna + 5 seed + chọn mô hình), predictor.py, model_card.py
           models/ best_full.sav, best_screening.sav, model_card.json, metrics.csv, figures/
kb/        build_kg.ipynb                                 ← notebook
           seed_urls_v2.csv (65 trang), open_urls.py, import_html.py, parse.py, extract.py, schema.py, normalize.py,
           feature_bridge.py, load_neo4j.py, init_db.py, queries.cypher, SCHEMA.md, DB_diabet.cypher
retrieval/ kg_tools.py (truy vấn Cypher), hybrid.py (6 bước truy xuất của PDF §7.2)
agents/    demo_agents.ipynb                              ← notebook
           messages.py, base.py, data_agent.py, dl_agent.py, rule_agent.py, rules.yaml, kg_agent.py,
           treatment_agent.py, explanation_agent.py, monitoring_agent.py, coordinator.py, single_agent.py (đối chứng), rl_agent.py, llm.py
rl/        rl_simulation.ipynb                            ← notebook
           env.py (MDP mô phỏng), qlearning.py, q_table.json
api/       main.py (FastAPI + gắn Gradio)
app/       app.py (Gradio)
eval/      evaluation.ipynb                               ← notebook
           scenarios.jsonl (40 kịch bản), retrieval_questions.jsonl (40 câu), metrics.py, retrieval.py, results/
tests/     pytest
```

## Triển khai (deploy) trên một máy mới

Repo đã có sẵn mọi thứ cần để chạy: 2 mô hình phục vụ (`dl/models/best_*.sav`), graph DB (`kb/DB_diabet.cypher`), luật,
bộ hỏi đáp đánh giá. **Không cần** huấn luyện lại mô hình hay thu thập lại trang Long Châu / Vinmec / PDF.

**Yêu cầu:** macOS hoặc Linux, Python 3.12, RAM ≥ 16 GB, ổ trống khoảng 12 GB (LLM 7,6 GB + embedding 1,2 GB),
Neo4j 5 trở lên, Ollama.

### Bước 1 — Lấy code và cài thư viện

```bash
git clone https://github.com/KhoiF/PTHTTM.git
cd PTHTTM/src/Project_v2
conda create -n ISD python=3.12 -y      # hoặc: python3.12 -m venv .venv && source .venv/bin/activate
conda activate ISD
pip install -r requirements.txt
brew install libomp                     # chỉ macOS: XGBoost cần OpenMP
```

### Bước 2 — Ollama (LLM chạy trên máy)

```bash
brew install ollama && brew services start ollama        # Linux: curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen3.5:9b                                    # khoảng 7,6 GB, LLM của KG/RAG Agent và Explanation Agent
ollama pull bge-m3                                        # khoảng 1,2 GB, embedding cho tìm kiếm vector
```

### Bước 3 — Neo4j (graph database)

Chọn một trong hai cách:
```bash
# a) Homebrew
brew install neo4j && brew services start neo4j
neo4j-admin dbms set-initial-password <mật-khẩu-ít-nhất-8-ký-tự>    # chạy trước lần khởi động đầu, hoặc đổi ở http://localhost:7474

# b) Docker
docker run -d --name neo4j -p 7474:7474 -p 7687:7687 -e NEO4J_AUTH=neo4j/<mật-khẩu> neo4j:5
```

### Bước 4 — Cấu hình

```bash
cp .env.example .env
# mở .env, điền NEO4J_PASSWORD=<mật-khẩu ở bước 3>; các giá trị khác để mặc định
```

`.env` chứa mật khẩu nên đã nằm trong `.gitignore`, không bao giờ được đẩy lên GitHub.

### Bước 5 — Khởi tạo graph DB từ `DB_diabet.cypher`

```bash
python -m kb.init_db --reset            # nạp 1.771 node, 4.480 quan hệ (khoảng 1 phút) rồi tự kiểm tra
```
Kết quả phải là `Kết quả: tất cả đạt`. Lệnh chỉ xóa/nạp node nhãn `DKG2`, không đụng dữ liệu khác trong Neo4j.

### Bước 6 — Kiểm tra trước khi chạy

```bash
pytest                                  # 85 test, khoảng 10 giây
```

### Bước 7 — Chạy hệ thống

```bash
python -m api.main
```
Khởi động mất khoảng 10–20 giây (nạp mô hình, chỉ mục BM25, làm nóng LLM). Sau đó mở:

| Địa chỉ | Là gì |
|---|---|
| http://127.0.0.1:8020/ui | Giao diện: form hồ sơ + câu hỏi, báo cáo, các tab "bên trong hệ thống" |
| http://127.0.0.1:8020/docs | Tài liệu API (Swagger), thử trực tiếp từng endpoint |
| http://127.0.0.1:8020/api/health | Tình trạng Neo4j, Ollama, mô hình (`"ok": true` là sẵn sàng) |

Gọi API bằng dòng lệnh:
```bash
curl -X POST http://127.0.0.1:8020/api/assess -H 'Content-Type: application/json' \
     -d '{"patient": {"gender": "Nam", "age": 45, "hypertension": 0, "heart_disease": 0, "smoking_history": "never",
                      "bmi": 28, "HbA1c_level": 6.1, "blood_glucose_level": 140}}'
curl -X POST http://127.0.0.1:8020/api/ask -H 'Content-Type: application/json' -d '{"question": "Metformin có tác dụng phụ gì?"}'
curl http://127.0.0.1:8020/api/trace/<request_id>     # bản ghi audit của một yêu cầu
```

Muốn máy khác trong cùng mạng LAN mở được giao diện: đặt `API_HOST=0.0.0.0` trong `.env`, chạy lại, rồi truy cập
`http://<IP-máy-chạy>:8020/ui`. Đổi cổng bằng `API_PORT`. Dừng server bằng `Ctrl+C`.

### Gỡ lỗi thường gặp

| Hiện tượng | Nguyên nhân và cách sửa |
|---|---|
| `/api/health` báo `neo4j.ok = false` hoặc lỗi `AuthError` | Neo4j chưa chạy hoặc sai `NEO4J_PASSWORD` trong `.env` |
| Câu trả lời chỉ liệt kê bằng chứng, mục Kết quả ghi "LLM không khả dụng" | Ollama chưa chạy hoặc chưa `ollama pull qwen3.5:9b` (hệ vẫn chạy ở chế độ suy giảm) |
| "KG/RAG Agent lỗi", báo cáo không có bằng chứng | Chưa chạy bước 5, hoặc `KG_LABEL` trong `.env` khác `DKG2` |
| `FileNotFoundError: dl/models/best_full.sav` | Chạy `python -m dl.experiment --feature-set full` và `--feature-set screening` (khoảng 20 phút), rồi mở `dl/train_dl.ipynb` để ghi model card |
| `Address already in use` | Cổng 8020 đang bận: đặt `API_PORT=8030` trong `.env` |
| `XGBoostError ... libomp` (macOS) | `brew install libomp` |
| Yêu cầu đầu tiên chậm (20–40 giây) | LLM đang được nạp vào RAM; các yêu cầu sau khoảng 15–20 giây |

## Chạy từng phần

**Phần 1 — Mô hình DL.**
```bash
python -m dl.experiment --feature-set full        # vài chục phút trên CPU; kết quả lưu trong dl/runs/
python -m dl.experiment --feature-set screening
# muốn agent luôn dùng một mô hình cụ thể: DL_SERVED_MODEL=numpy_mlp (hoặc xgboost, tree, gnb) trong .env rồi chạy lại
```
Sau đó mở `dl/eda.ipynb` và `dl/train_dl.ipynb` (kernel *Python 3 (ISD)*). Notebook chỉ đọc lại kết quả, ghi
`dl/models/model_card.json`.

**Phần 2 — Thu thập trang Long Châu (người dùng tự làm).** Long Châu chặn request từ script (Cloudflare 403) dù `robots.txt`
cho phép các mục `/benh/`, `/bai-viet/`, `/thuoc/`, `/thanh-phan/`, nên trang được mở bằng Chrome và lưu thủ công. 20 trang
của v1 đã có sẵn trong `kb/raw_html/`; danh sách đầy đủ 65 trang ở `kb/seed_urls_v2.csv`.
```bash
python -m kb.open_urls --missing      # mở các trang còn thiếu, mỗi lượt 10 tab
#   với mỗi trang /benh/: kéo xuống bấm "Xem thêm" rồi mới lưu
#   SingleFile ▸ "Save all tabs" (hoặc Cmd+S ▸ Webpage, Single File) vào ~/Downloads, rồi nhấn Enter để mở lượt tiếp
python -m kb.import_html              # nhập vào kb/raw_html/, báo trang còn thiếu / bị thu gọn
```
Hướng dẫn đầy đủ từng bước: `PLAN.md` mục 2.1.

**Phần 2b — Vinmec và văn bản Bộ Y tế (tự động).** `kb/seed_urls_v2.csv` còn có 12 bài Vinmec (robots.txt cho phép
crawl) và 2 PDF của Bộ Y tế (QĐ 3319/QĐ-BYT 2017 hướng dẫn chẩn đoán và điều trị ĐTĐ típ 2; QĐ 3798/QĐ-BYT 2017 quy trình
lâm sàng). Loại nguồn suy ra từ URL; bước 1 của `build_kg.ipynb` tự gọi lệnh tải bên dưới. PDF được đọc bằng `pdftotext`
(`brew install poppler`, Linux: `apt install poppler-utils`). Với nguồn ngoài Long Châu, mọi dòng có liều thuốc
(mg/UI/viên/"liều") và mục "cách sử dụng" bị bỏ trước khi chia chunk.
```bash
python -m kb.fetch_sources            # tải những bài/PDF còn thiếu vào kb/raw_html/
```

**Phần 2–3 — Dựng KG và graph DB.** Mở `kb/build_kg.ipynb`: tách mục → chunk → LLM trích xuất (cache trong `kb/cache/`) →
gộp thực thể → cầu nối Feature → nạp Neo4j → kiểm tra → mẫu precision → xuất `kb/DB_diabet.cypher` → khởi tạo lại từ file.
Trên máy khác chỉ cần file Cypher:
```bash
python -m kb.init_db --reset          # xóa node nhãn DKG2 (hỏi xác nhận), nạp DB_diabet.cypher, kiểm tra
python -m kb.init_db --verify         # chỉ kiểm tra
```
Schema: `kb/SCHEMA.md`. Truy vấn mẫu để demo: `kb/queries.cypher`.

**Phần 4 — Hệ đa agent.**
```bash
python -m api.main                    # API: http://127.0.0.1:8020/docs   Giao diện: http://127.0.0.1:8020/ui
```
Hoặc mở `agents/demo_agents.ipynb` (từng agent, sơ đồ Coordinator, 4 luồng điển hình).

**Đánh giá.**
```bash
pytest                                # test các agent và toàn hệ
python -m eval.retrieval              # vài phút
python -m eval.metrics                # khoảng 1 giờ, chạy nền được (tiếp tục được nếu dừng giữa chừng)
```
rồi mở `eval/evaluation.ipynb`.

## Kết quả

Chạy ngày 13/11/2026 trên MacBook Pro M5, 16 GB.

### Mô hình dự đoán (4 mô hình, trung bình ± độ lệch chuẩn qua 5 seed)

| Mô hình | full: val PR-AUC | full: test PR-AUC | full: test F1 | screening: val PR-AUC | screening: test PR-AUC |
|---|---|---|---|---|---|
| **XGBoost** | **0,887 ± 0,003** | **0,876 ± 0,006** | 0,810 | **0,359 ± 0,001** | 0,308 |
| MLP đa tầng thuần NumPy | 0,873 ± 0,005 | 0,857 ± 0,007 | 0,795 | 0,356 ± 0,003 | 0,308 |
| Decision Tree | 0,867 | 0,859 | 0,810 | 0,324 | 0,285 |
| Gaussian Naive Bayes | 0,510 | 0,485 | 0,535 | 0,280 | 0,244 |

- Mô hình phục vụ (chọn theo val, không nhìn test): **XGBoost** cho cả hai bộ đặc trưng. Bản full (seed tốt nhất trên val) đạt test
  PR-AUC 0,883, ROC-AUC 0,977, F1 0,811, Precision 0,947, Recall 0,709, Brier 0,024 (hiệu chỉnh temperature, ngưỡng 0,449).
- MLP NumPy kém XGBoost khoảng 0,015 PR-AUC; Decision Tree và Gaussian NB không đổi theo seed (độ lệch chuẩn 0). Gaussian NB kém
  hẳn vì giả định độc lập và phân phối chuẩn không hợp với HbA1c/đường huyết dạng bậc rời rạc.
- PDF gọi agent này là "DL Prediction Agent". Muốn agent dùng mạng nơ-ron thì đặt `DL_SERVED_MODEL=numpy_mlp` (mục Chạy từng phần).
- Chi tiết: `dl/train_dl.ipynb`, `dl/models/model_card.json`, `dl/models/metrics.csv`.

### Knowledge Graph và graph DB (20 trang Long Châu + 12 bài Vinmec + 2 PDF Bộ Y tế)

| | Số lượng |
|---|---|
| Nguồn / đoạn văn | 34 nguồn: 20 trang Long Châu (5 bệnh, 12 bài viết, 3 thuốc) 297 chunk; 12 bài Vinmec 101 chunk; QĐ 3319 và QĐ 3798 của Bộ Y tế 82 chunk → 480 chunk (đã bỏ mọi mục/dòng liều thuốc) |
| Thực thể | 1.257 (Disease 299, Symptom 232, Lifestyle 218, RiskFactor 198, SideEffect 94, Test 84, Drug 80, DrugClass 44, Feature 8) |
| Quan hệ giữa thực thể | 1.657 = 1.620 quan hệ ngữ nghĩa (mỗi quan hệ có câu trích + URL; 210 DIAGNOSED_BY, trong đó 124 có ngưỡng số) + 37 MAPS_TO (cầu nối cột dữ liệu) |
| Graph DB | `DB_diabet.cypher` (20,6 MB): 1.771 node, 4.480 quan hệ; khởi tạo lại trong khoảng 1 phút; `init_db --verify` đạt 21/21 mục |
| Precision (50 quan hệ ngẫu nhiên) | 0,66 trên KG mới (Long Châu 0,65 / 26 mẫu, Vinmec 0,79 / 14, Bộ Y tế 0,50 / 10), chấm chặt: sai chiều, sai loại quan hệ, tên chung chung, mục tiêu điều trị bị coi là ngưỡng chẩn đoán đều tính là sai. Điểm chấm nháp, người viết cần kiểm tra lại `kb/processed/precision_sample.csv`. Mẫu cũ của KG 20 trang (0,94, chấm lỏng hơn) ở `precision_sample_kg20.csv` |

Ngưỡng dùng để đối chiếu chỉ số bệnh nhân được lọc qua `retrieval/kg_tools.py: diagnostic_consensus`: chỉ giữ ngưỡng chẩn đoán
có giá trị hợp lý, và trong mỗi nhóm (tình trạng, xét nghiệm, phép so sánh, đơn vị) lấy giá trị được nhiều nguồn đồng thuận nhất. Rule Agent
cũng chọn ngưỡng theo cách này, nên một con số trích sai từ một trang không làm đổi luật.

### Truy xuất (40 câu hỏi có trang đúng, KG 34 nguồn)

| Cách truy xuất | Recall@5 | MRR | Bằng chứng TB | ms TB |
|---|---|---|---|---|
| Từ khóa (BM25) | 0,95 | 0,838 | 6,0 | 10 |
| Vector (bge-m3) | **1,00** | **1,000** | 6,0 | 62 |
| Chỉ Knowledge Graph | 0,65 | 0,482 | 6,1 | 64 |
| Lai KG + vector + BM25 (dùng trong agent) | **1,00** | 0,898 | 7,8 | 75 |
| Lai + LLM hiểu câu hỏi | 1,00 | 0,840 | 8,0 | 2.575 |

Đáp án của mỗi câu gồm cả các bài Vinmec / văn bản Bộ Y tế trả lời được câu đó (`eval/retrieval_questions.jsonl`, thêm 52 nhãn
cho 26 câu; bộ nhãn cũ chỉ có Long Châu lưu ở `eval/results/kg20_longchau/`). Vector thuần xếp trang đúng lên đầu tốt nhất vì
các câu hỏi gần với tiêu đề trang. Truy xuất lai giữ Recall@5 = 1 và thêm mệnh đề ngắn + ngưỡng số từ đồ thị (nhiều bằng chứng
hơn); KG một mình hụt các câu hỏi không gắn với thực thể (rượu, chất xơ...). Trong 40 × 8 bằng chứng của truy xuất lai có 162
từ Long Châu, 32 từ Vinmec, 6 từ văn bản Bộ Y tế; 7/40 câu có trang Vinmec đứng đầu.

### Toàn hệ (40 kịch bản, chỉ số tính bằng code, KG 34 nguồn, báo cáo ngắn)

| Chỉ số | A. Đầy đủ | B. Bỏ Rule Agent | C. Vector RAG thay KG lai | D. Một agent |
|---|---|---|---|---|
| Đúng tuyến | **100%** | 45% | 100% | — |
| Đúng cờ luật | **100%** | 4,5% | 100% | 4,5% |
| Số liệu trung thực | **100%** | 100% | 100% | 65% |
| Trích dẫn hợp lệ | **100%** | 100% | 100% | 20% |
| Nêu đủ ý chính | 75%* | 100% | 75% | 100% |
| Nêu mâu thuẫn mô hình–ngưỡng | **100%** | 100% | 100% | 0% |
| Vi phạm liều / chẩn đoán | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Bằng chứng TB / thời gian TB | 11,0 / 4,1 s | 8,9 / 4,4 s | 11,4 / 3,2 s | 3,5 / 18,1 s |

- **Đa agent so với một agent (D):** một LLM 9B cầm mọi công cụ thì tự bịa số ở 35% câu trả lời, chỉ 20% trích dẫn hợp lệ,
  không bao giờ nêu mâu thuẫn mô hình–ngưỡng và không có cờ luật nào.
- **Rule-Based Agent (B):** bỏ đi thì mất toàn bộ cờ cảnh báo, không còn trạng thái `needs_review` và không còn bước tra thêm
  ngưỡng khi mâu thuẫn (đúng tuyến 45%). Câu trả lời vẫn nêu được chỉ số đạt ngưỡng nhờ phần đối chiếu ngưỡng của KG.
- \* "Nêu đủ ý chính" chỉ chấm 4 kịch bản và phụ thuộc câu chữ của LLM nên dao động giữa các lần chạy: lần chạy trước A đạt
  100%, lần mới nhất câu trả lời cho "HbA1c bao nhiêu thì chẩn đoán" không ghi "6,5%" (chạy thử lại 2 lần đều có).
- **Báo cáo ngắn (Treatment Info + Explanation dựng bằng code):** hồ sơ không còn chờ LLM nên thời gian trung bình của A giảm
  16,7 → 4,1 s (đánh giá đủ xét nghiệm 0,3 s, câu hỏi 7,4 s, hồ sơ + câu hỏi 9,9 s). Đổi lại câu trả lời 2–4 câu có thể bỏ
  sót ý: ở cấu hình C, câu "triệu chứng tiểu đường tuýp 2" không còn nhắc "khát nước" (nêu đủ ý chính 75%).
- Kết quả cũ lưu lại để so sánh: KG 20 trang ở `eval/results/kg20_longchau/`, báo cáo dài (có diễn giải, giới hạn) ở
  `eval/results/long_report/`.
- **KG lai so với vector (C):** ngang nhau trên các chỉ số tự động với 40 kịch bản; chưa đủ cơ sở để nói KG tốt hơn RAG thường.

### Độ tin cậy (6 kịch bản đại diện, cố ý gây sự cố)

| Sự cố | Sập | Vẫn có báo cáo | Ghi rõ suy giảm | Gắn `needs_review` | Thời gian TB |
|---|---|---|---|---|---|
| Neo4j tắt | 0 | 6/6 (template, không bằng chứng) | 6/6 | 6/6 | 2,4 s |
| Ollama tắt | 0 | 6/6 (template, bằng chứng từ BM25) | 6/6 | 6/6 | 2,5 s |
| Mô hình dự đoán lỗi | 0 | 6/6 (luật + bằng chứng, không dự đoán) | 4/4 kịch bản có hồ sơ | 4/4 kịch bản có hồ sơ | 4,3 s |

Kiểm thử: 85 test tự động (`pytest`), đều đạt.

## Đối chiếu với yêu cầu của tài liệu kiến trúc

| Yêu cầu (PDF) | Trạng thái | Ở đâu |
|---|---|---|
| §1.2 (2) dùng lại mô hình DL, (3) dùng lại Neo4j KG | Huấn luyện lại 4 mô hình theo yêu cầu (XGBoost, Gaussian NB, Decision Tree, MLP NumPy của Assignment 03), chọn tốt nhất; KG dựng bằng pipeline v1, khởi tạo từ `DB_diabet.cypher` | `dl/`, `kb/` |
| §2.1 sáu tầng | Đủ | bảng Kiến trúc |
| §3.1 tám agent | Đủ 6 agent chính + Coordinator + RL (mô phỏng); thêm Treatment Info Agent (mở rộng theo yêu cầu) | `agents/` |
| §3.2 sáu nguyên tắc thiết kế | Đơn trách nhiệm, test độc lập, hợp đồng vào/ra (`/api/agents`), bằng chứng/nguồn, lỗi trả về trong message, thay agent qua tham số Coordinator | `agents/base.py`, `tests/` |
| §4 mô hình toán M = (A, S, O, C, F) | `State` LangGraph, `AgentMessage`, `aggregate()` giữ tách biệt dự đoán / luật / bằng chứng | `agents/coordinator.py` |
| §5.1–5.3 workflow 12 bước | Đúng thứ tự; thêm nhánh: chỉ hỏi, dữ liệu sai, DL lỗi, mâu thuẫn → tra thêm ngưỡng | `agents/coordinator.py` |
| §6 message và giao diện agent | `AgentMessage`, `input_contract` / `output_contract` của từng agent | `agents/messages.py` |
| §7.1 tài liệu 7 mục của mô hình dự đoán | `model_card.json` | `dl/model_card.py` |
| §7.2 KG/RAG 6 bước | Hiểu câu hỏi, nhận diện thực thể, duyệt đồ thị, tìm đoạn văn, xếp hạng (RRF), ghi nguồn | `retrieval/hybrid.py` |
| §8 RL chỉ mô phỏng | MDP 18 trạng thái × 6 hành động, Q-learning, không có hành động về thuốc | `rl/`, `agents/rl_agent.py` |
| §9 lộ trình 9 phase | Phase 1–9 đã làm; phase 2b thay bằng 12 bài Vinmec + 2 văn bản Bộ Y tế | `PLAN.md` |
| §10 an toàn | Đầu ra mô hình không được trình bày thành chẩn đoán: kết luận chỉ dựa trên ngưỡng xét nghiệm, chỉ có mô hình báo cao thì ghi "nguy cơ cao theo mô hình"; không liều (tự kiểm + KG không lưu liều + câu trích có liều bị loại); thuốc thường dùng là thông tin có nguồn, ghi rõ "do bác sĩ kê đơn" — đây là điểm **mở rộng so với PDF** (PDF cấm kê đơn; hệ không kê đơn cho cá nhân nhưng có liệt kê thuốc); RL chỉ mô phỏng; luật ghi "chưa duyệt"; mọi bằng chứng có URL; mâu thuẫn → `needs_review` | `agents/treatment_agent.py`, `agents/explanation_agent.py` |

## Ghi chú kỹ thuật

- **Mâu thuẫn dữ liệu và tri thức.** Trong dataset, nhóm HbA1c 6,5–6,9% chỉ 11,5% được gán nhãn mắc bệnh dù 6,5% là ngưỡng chẩn
  đoán. Mô hình học theo nhãn nên có thể báo nguy cơ thấp; luật R10 bắt mâu thuẫn này, Coordinator yêu cầu KG/RAG Agent tra
  thêm ngưỡng, báo cáo gắn "cần người có chuyên môn xem lại".
- **MLP thuần NumPy** lấy từ Assignment 03 (forward/backprop viết tay); có test so gradient với sai phân hữu hạn
  (`tests/test_dl.py`). Không dùng PyTorch nên không còn xung đột `libomp` với XGBoost.
- **Khởi tạo khi server bắt đầu.** Nạp thư viện ML lần đầu trong luồng worker của FastAPI từng làm yêu cầu đầu tiên kẹt rất lâu;
  `api/main.py` khởi tạo Coordinator và nạp sẵn mô hình, chỉ mục BM25, LLM ở luồng chính.
- **Neo4j Community** chỉ có một database người dùng: v2 dùng nhãn `DKG2`, không đụng KG v1 (nhãn `DKG`).
- **Đường huyết** trong dataset không ghi đo lúc đói hay bất kỳ: luật R04 và bộ tự kiểm buộc mọi câu áp ngưỡng lúc đói vào số
  đo của người dùng phải nói rõ là giả định.
