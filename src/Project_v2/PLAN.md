# Kế hoạch xây dựng Project_v2: hệ đa agent lai hỗ trợ quyết định bệnh tiểu đường

Bám theo tài liệu `project_architecture_multiagent_diabet_v1.pdf` (gọi tắt là **PDF**).

> **Trạng thái thực hiện (13/11/2026):** đã code xong mọi phase theo các lựa chọn mặc định ở mục 7. Cách chạy và kết quả nằm
> trong `README.md`. Những chỗ làm khác plan:
> - `dl/compare.ipynb` gộp vào `dl/train_dl.ipynb`; `dl/calibrate.py` gộp vào `dl/trainer.py`; `kb/retrieval_eval.ipynb` thay
>   bằng `eval/retrieval.py` + mục 1 của `eval/evaluation.ipynb`.
> - **Bộ mô hình đã đổi theo yêu cầu của bạn:** chỉ dùng XGBoost, Gaussian Naive Bayes, Decision Tree và MLP thuần NumPy
>   (mục 1.2). Đã bỏ 6 kiến trúc PyTorch; mục 7.1 bên dưới không còn áp dụng.
> - Rule Agent có 15 luật (plan liệt kê 12), thêm R11 (mô hình báo cao nhưng xét nghiệm bình thường), R15 (xác suất rất cao).
> - KG v2 dựng từ 20 trang Long Châu (bạn quyết định không lưu thêm 45 trang của Phase 2b) + 12 bài Vinmec + 2 văn bản PDF
>   của Bộ Y tế (QĐ 3319, QĐ 3798), tải tự động bằng `python -m kb.fetch_sources`: 480 chunk, 1.771 node, 4.480 quan hệ.
> - Kịch bản đánh giá là hồ sơ có cấu trúc + câu hỏi (đúng input của PDF §5.1), không phân tích hồ sơ từ tin nhắn tự do như v1.

---

## 0. Nguyên tắc chung

### 0.1 Quan hệ với `src/Project` (bản v1)

v1 đã có gần đủ các khối: ML (LR/RF/XGBoost/MLP), pipeline KG từ 20 trang Long Châu, 6 agent LangGraph,
giao diện Gradio, đánh giá 24 kịch bản. v2 **không sửa v1**. Mọi code mới nằm trong `src/Project_v2/`. Module
nào của v1 dùng lại được thì **chép sang rồi chỉnh** (không import chéo thư mục), để v2 tự chạy độc lập và
có thể nộp riêng.

| Yêu cầu của PDF | v1 đang có | v2 cần làm |
|---|---|---|
| DL Prediction Agent dùng mô hình **Deep Learning** | Mô hình phục vụ là **XGBoost** (không phải DL); MLP chỉ để so sánh | Huấn luyện nhiều kiến trúc DL, phục vụ mô hình DL tốt nhất |
| Patient Data Agent | Intake (có dùng LLM để đọc tin nhắn) | Tách thành agent kiểm tra **tất định**, không cần LLM |
| Rule-Based Agent | Chưa có (luật nằm rải rác trong Critic/Knowledge) | Agent riêng, luật khai báo trong file `rules.yaml` |
| KG/RAG Agent | Knowledge (GraphRAG) | Bổ sung đủ 6 bước của PDF §7.2, xếp hạng bằng chứng, ghi nguồn |
| Coordinator Agent | Supervisor + đồ thị LangGraph | Hiện thực đúng thuật toán 12 bước (PDF §5.3) và giữ các nhánh điều kiện |
| Explanation Agent | Advisor + Critic | Gộp thành Explanation Agent, có bước tự kiểm tra; có template dự phòng khi LLM hỏng |
| Monitoring Agent | Chưa có (chỉ có route trace) | Agent riêng ghi trace, phiên bản, độ trễ, lỗi |
| Hợp đồng message `(id, agent, status, payload, evidence, version)` | State dict của LangGraph | Lớp `AgentMessage` (Pydantic) dùng chung cho mọi agent |
| API Gateway (Tầng 2) | Không có, UI gọi thẳng agent | FastAPI |
| Graph DB khởi tạo từ `DB_diabet.cypher` | Có lệnh export, chưa có quy trình khởi tạo | Script khởi tạo, kiểm tra, bộ truy vấn mẫu |
| RL Agent (tùy chọn) | Không có | Phase cuối, chỉ chạy trên mô phỏng |

### 0.2 Quy ước

- Môi trường: Conda `ISD` (Python 3.12), kernel notebook `isd`. Neo4j 2026.x (Homebrew), Ollama `qwen3.5:9b` và
  `bge-m3` như v1.
- Các bước chạy tuần tự (EDA, huấn luyện, dựng KG, demo, đánh giá) viết thành **notebook có giải thích tiếng Việt**,
  chạy sẵn để lưu output. Module được import ở nơi khác (agent, tool, tiền xử lý) viết thành `.py` và có test.
- Mô hình đã huấn luyện lưu đuôi `.sav` (đã gitignore). Nội dung Long Châu thô (`raw_html/`, `pages.jsonl`) không commit.
- Neo4j bản Community chỉ có một database người dùng, nên v2 dùng **nhãn riêng `DKG2`** (đặt qua `KG_LABEL` trong `.env`)
  để không đè lên KG của v1 (nhãn `DKG`).

### 0.3 Cấu trúc thư mục dự kiến

```
src/Project_v2/
  PLAN.md, README.md, requirements.txt, config.py, .env.example
  data/diabetes_prediction_dataset.csv        (đã có, giống hệt file của v1)
  dl/            eda.ipynb, train_dl.ipynb, compare.ipynb          ← notebook
                 preprocess.py, models.py, trainer.py, calibrate.py, predictor.py, model_card.py
                 models/  (*.sav, model_card.json, metrics.csv, figures/)
  kb/            build_kg.ipynb, retrieval_eval.ipynb              ← notebook
                 seed_urls_v2.csv, open_urls.py, import_html.py, parse.py, extract.py, schema.py,
                 normalize.py, feature_bridge.py, load_neo4j.py, init_db.py
                 DB_diabet.cypher, queries.cypher, raw_html/ (không commit)
  retrieval/     hybrid.py (fulltext + vector + duyệt đồ thị + xếp hạng)
  agents/        messages.py, base.py, data_agent.py, dl_agent.py, rule_agent.py, kg_agent.py,
                 explanation_agent.py, monitoring_agent.py, coordinator.py, rl_agent.py (tùy chọn)
                 rules.yaml, demo_agents.ipynb
  api/           main.py (FastAPI)
  app/           app.py (Gradio)
  eval/          scenarios.jsonl, metrics.py, evaluation.ipynb
  tests/
```

---

## Phần 1. Huấn luyện các mô hình DL và chọn mô hình tốt nhất

**Mục tiêu:** có một mô hình DL đã hiệu chỉnh xác suất, kèm *model card* đủ 7 mục mà PDF §7.1 yêu cầu (kiến trúc,
dataset, tên và thứ tự đặc trưng, tiền xử lý, định dạng output, phiên bản, metric).

### 1.1 Dữ liệu và tiền xử lý (chép từ v1, `ml/preprocess.py`)

- Dataset `data/diabetes_prediction_dataset.csv`: 100.000 dòng, 8 đặc trưng, nhãn `diabetes` (8,5% dương tính).
- Làm sạch: bỏ 3.854 dòng trùng, bỏ 18 dòng `gender = Other`, còn 96.128 dòng. Giữ `smoking_history = "No Info"`
  (35,8%) như một nhóm riêng vì nó mang thông tin.
- Chia stratified 70/15/15, `random_state = 42` (**giống v1** để so sánh được với XGBoost của v1).
- One-hot cho `gender`, `smoking_history`; StandardScaler cho biến số. Fit **chỉ trên tập train**.
- Hai bộ đặc trưng như v1:
  - *full*: 8 đặc trưng.
  - *screening*: 6 đặc trưng, bỏ HbA1c và glucose, dùng khi người dùng chưa có xét nghiệm.
- `eda.ipynb`: rút gọn từ v1 và thêm phần giải thích vì sao accuracy gây hiểu lầm khi dữ liệu mất cân bằng (câu hỏi
  vấn đáp số 9).

### 1.2 Các mô hình ứng viên (đã đổi theo yêu cầu của bạn ngày 13/11/2026)

| # | Mô hình | Loại | Ghi chú |
|---|---|---|---|
| 1 | **XGBoost** | gradient boosting trên cây | `scale_pos_weight` bù mất cân bằng |
| 2 | **Gaussian Naive Bayes** | xác suất (Bayes) | giả định đặc trưng độc lập, phân phối chuẩn |
| 3 | **Decision Tree** | cây quyết định | `class_weight` bù mất cân bằng |
| 4 | **MLP đa tầng thuần NumPy** | mạng nơ-ron | forward/backprop viết tay, lấy từ Assignment 03 (`diabetes_large_benchmark.ipynb`) |

~~Bản trước: 6 kiến trúc PyTorch (MLP, ResNet-MLP, Wide & Deep, FT-Transformer, 1D-CNN, BiLSTM) + mốc LR/XGBoost.~~
Không còn PyTorch nên cũng hết xung đột `libomp` giữa PyTorch và XGBoost; mọi mô hình chạy chung một tiến trình.

### 1.3 Huấn luyện

- Tiền xử lý như Assignment 03: StandardScaler + OneHotEncoder trong ColumnTransformer, fit trên tập train.
- MLP NumPy: mini-batch gradient descent, BCE có trọng số lớp + L2, **dừng sớm theo PR-AUC trên tập val**.
- Dò siêu tham số bằng Optuna trên tập val: 30 lượt cho XGBoost, Decision Tree, MLP; 15 lượt cho Gaussian NB (một siêu
  tham số `var_smoothing`).
- Với cấu hình tốt nhất của mỗi mô hình, **chạy lại 5 seed** và báo mean ± std.

### 1.4 Tiêu chí chọn mô hình

1. Chỉ số chính: **PR-AUC trên tập val**, trung bình 5 seed. PR-AUC hợp với dữ liệu mất cân bằng hơn accuracy hay
   ROC-AUC.
2. Phụ: F1 tại ngưỡng tối ưu, Brier score sau hiệu chỉnh, độ trễ suy luận, số tham số.
3. Nếu hai mô hình chênh nhau dưới 1 std, chọn mô hình **đơn giản hơn** (Gaussian NB < Decision Tree < MLP < XGBoost).
   Muốn agent luôn dùng một mô hình cụ thể (ví dụ MLP NumPy, mô hình mạng nơ-ron duy nhất) thì đặt `DL_SERVED_MODEL` trong `.env`.
4. **Tập test chỉ dùng một lần**, cho mô hình đã chọn (và các mô hình còn lại để báo cáo), không dùng để chọn.

Sau khi chọn:

- Hiệu chỉnh xác suất (temperature scaling hoặc isotonic) trên tập val.
- Chọn ngưỡng phân loại tối đa F1 trên tập val.
- Thêm một "vùng xám" quanh ngưỡng để Rule Agent gắn cờ cần người xem lại.

### 1.5 Giải thích dự đoán

SHAP (permutation explainer, dùng được cho cả 4 loại mô hình) cho từng bệnh nhân, cộng phân tích *what-if* (đổi một đặc trưng, xem
xác suất thay đổi ra sao). Explanation Agent dùng kết quả này.

### 1.6 Sản phẩm của Phần 1

- `dl/models/best_full.sav`, `best_screening.sav` (trọng số, scaler, calibrator, ngưỡng).
- `model_card.json` (phiên bản `diabetes_dl_v2.x`).
- `metrics.csv`; hình: PR curve, reliability diagram, learning curve, confusion matrix.
- Bảng so sánh 4 mô hình, mean ± std.
- `predictor.py`: hàm `predict(features) -> {prediction, probability, threshold, model_version, shap}`.
  DL Agent sẽ gọi hàm này.

**Điểm kiểm tra 1 (bạn duyệt):** bảng so sánh mô hình và model card.

---

## Phần 2. Knowledge Graph và RAG từ Nhà thuốc Long Châu

### 2.1 Phần bạn tự làm: thu thập trang web

**Vì sao phải làm tay:** `nhathuoclongchau.com.vn` có `robots.txt` cho phép các mục `/benh/`, `/bai-viet/`, `/thuoc/`,
`/thanh-phan/`, nhưng Cloudflare trả **HTTP 403** với mọi request từ script (curl, requests, WebFetch). Ta **không**
vượt chặn. Trang được mở bằng Chrome thường và lưu thủ công. Script chỉ mở tab và kiểm tra file đã lưu.

**Danh sách trang:** tôi sẽ chuẩn bị `kb/seed_urls_v2.csv` (cột `url, type, topic`) từ danh sách 65 trang của v1
(`src/Project/kb/seed_urls_full.csv`):

- 7 trang `/benh/`;
- 41 trang `/bai-viet/` (phân loại, triệu chứng, HbA1c, đường huyết, biến chứng, yếu tố nguy cơ ứng với 8 đặc trưng của
  dataset, chế độ ăn, vận động, phòng ngừa, nhóm thuốc, insulin);
- 4 trang `/thanh-phan/`;
- 13 trang `/thuoc/`.

20 trang v1 đã lưu (`src/Project/kb/raw_html/`, 21 file) được chép sang luôn, nên bạn **chỉ cần lưu khoảng 45 trang
còn lại**. Muốn thêm trang thì chỉ cần thêm dòng vào CSV.

**Các bước:**

| Bước | Việc | Ghi chú |
|---|---|---|
| 1 | Cài tiện ích **SingleFile** cho Chrome (khuyến nghị), hoặc dùng `Cmd+S` → *Webpage, Single File* / *Complete* | SingleFile tự ghi URL gốc vào file, giúp nhận diện trang |
| 2 | Từ `src/Project_v2`, chạy `conda activate ISD && python -m kb.open_urls` | Mở **10 tab mỗi lượt**. Lưu xong nhấn Enter để mở lượt tiếp |
| 3 | Với **mọi trang `/benh/`**: cuộn xuống, bấm **"Xem thêm"** để mở nửa sau bài (Nguy cơ, Chẩn đoán & điều trị, Phòng ngừa) rồi mới lưu | Nửa sau chỉ được tải khi bấm. Nếu quên, trang bị báo `[thu gọn]` |
| 4 | Với trang `/thuoc/` và `/thanh-phan/`: bấm mở hết các mục bị thu gọn ("Xem thêm", "Xem tất cả") nếu có | Ta **không** lưu mục "Liều dùng" vào KG, nhưng cứ lưu nguyên trang |
| 5 | Nếu gặp trang "Just a moment..." của Cloudflare: đợi trang tải xong hoặc bấm qua captcha bằng tay, rồi mới lưu | Script tự loại các file là trang chặn |
| 6 | Lưu tất cả tab: SingleFile → *Save all tabs* (hoặc `Cmd+S` từng tab), lưu vào `~/Downloads` | Không cần đổi tên file |
| 7 | Chạy `python -m kb.import_html` | Quét `~/Downloads`, khớp URL với CSV, chép vào `kb/raw_html/`, in ra danh sách **trang còn thiếu** và **trang bị thu gọn** |
| 8 | Nếu còn thiếu hoặc thu gọn: `python -m kb.open_urls --missing`, lưu lại, rồi lặp bước 7 | Bản đầy đủ lưu sau sẽ thay bản thu gọn |
| 9 | Khi `import_html` báo đủ trang và 0 trang thu gọn, báo tôi | Đây là **điểm chờ A** |

Lưu ý:

- Không bấm quá nhanh hoặc mở hàng trăm tab một lúc. 10 tab mỗi lượt là vừa.
- Không commit `kb/raw_html/` (nội dung có bản quyền). Repo chỉ giữ quan hệ đã trích kèm câu trích ngắn và URL nguồn.
- Thời gian dự kiến cho 45 trang: khoảng 30–45 phút.

### 2.2 Dựng Knowledge Graph (tôi làm, `kb/build_kg.ipynb`)

Pipeline của v1 đã được kiểm chứng (precision 0,94), v2 dùng lại và mở rộng:

1. **Parse**: HTML → các mục theo tiêu đề → chunk (khoảng 300–600 từ, giữ tiêu đề mục làm ngữ cảnh). Bỏ mục
   "Liều dùng / Cách dùng / Quá liều".
2. **Trích xuất bằng LLM** (`qwen3.5:9b`, ontology đóng, nộp kết quả qua tool có schema Pydantic):
   - 8 loại thực thể: Disease, Symptom, RiskFactor, Test, Drug, DrugClass, SideEffect, Lifestyle;
   - 9 loại quan hệ: HAS_SYMPTOM, HAS_RISK_FACTOR, HAS_COMPLICATION, DIAGNOSED_BY (kèm ngưỡng số), TREATED_BY,
     PREVENTED_BY, BELONGS_TO, HAS_SIDE_EFFECT, CONTRAINDICATED_IN;
   - mọi quan hệ phải kèm **câu trích nguyên văn và URL nguồn**, nếu không thì bị loại;
   - luật theo tên mục (vd. mục "Triệu chứng" → HAS_SYMPTOM) như v1. Kết quả LLM được cache nên chạy lại rất nhanh.
3. **Kiểm tra**: đúng miền và đuôi quan hệ, câu trích có thật trong chunk, chuẩn hóa ngưỡng chẩn đoán
   (sửa lỗi "≥100 và <126" như v1).
4. **Chuẩn hóa và gộp thực thể**: tìm cặp gần trùng bằng embedding (cosine 0,92–0,95) → `merge_decisions.csv`
   (bạn duyệt) → gộp, giữ tên gọi khác làm `aliases`.
5. **Cầu nối đặc trưng**: 8 node `Feature` (age, bmi, HbA1c_level, ...) nối `MAPS_TO` tới thực thể trong KG
   (vd. `bmi → Béo phì`, `HbA1c_level → Xét nghiệm HbA1c`). Đây là chỗ nối DL Agent với KG Agent.
6. **Nạp Neo4j** (nhãn `DKG2`):
   - node `Entity`, `Chunk`, `Page`, `Feature`;
   - quan hệ ngữ nghĩa và quan hệ cấu trúc (`MENTIONS`, `FROM`, `MAPS_TO`);
   - embedding `bge-m3` (1024 chiều) cho Chunk và Entity;
   - chỉ mục fulltext cho tên thực thể, vector index cho embedding.
7. **Export** toàn bộ ra `kb/DB_diabet.cypher` (xem Phần 3).

Thời gian: bước LLM mất khoảng 45 phút cho mỗi 20 trang. Với 45 trang mới là khoảng 1,5–2 giờ, chạy nền được.

**Điểm kiểm tra 2 (bạn duyệt):**

- `precision_sample.csv`: 50 quan hệ ngẫu nhiên, chấm cột `correct` 1/0. Tôi chấm nháp kèm lý do, bạn kiểm lại.
- `merge_decisions.csv`.

### 2.3 Truy xuất RAG lai (`retrieval/hybrid.py`), đủ 6 bước PDF §7.2

| Bước của PDF | Cách làm |
|---|---|
| 1. Hiểu câu hỏi | LLM tách ý định (định nghĩa, triệu chứng, chẩn đoán, điều trị, thuốc, giải thích chỉ số) và từ khóa. Có luật dự phòng không cần LLM |
| 2. Nhận diện thực thể | Fulltext (tên và aliases) cộng vector trên Entity → liên kết vào node KG |
| 3. Truy xuất đồ thị | Cypher duyệt 1–2 bước theo quan hệ hợp với ý định (vd. Disease -HAS_SYMPTOM-> Symptom; Drug -BELONGS_TO-> DrugClass -HAS_SIDE_EFFECT->) |
| 4. Truy xuất tài liệu | Vector search trên Chunk (top-k), cộng các chunk được quan hệ trích dẫn |
| 5. Xếp hạng bằng chứng | Gộp điểm bằng Reciprocal Rank Fusion. Ưu tiên bằng chứng vừa có trong đồ thị vừa có trong chunk. Bỏ trùng |
| 6. Ghi nguồn | Mỗi bằng chứng gồm `{text, url, page_title, node_ids, score}` để Explanation Agent trích dẫn `[n]` |

### 2.4 Đánh giá truy xuất (`kb/retrieval_eval.ipynb`, liên hệ câu hỏi vấn đáp 27 và 50)

- Bộ khoảng **40 câu hỏi**, mỗi câu gắn **trang hoặc chunk đúng** (tôi soạn nháp, bạn duyệt).
- So 4 cách:
  - keyword (BM25);
  - vector;
  - chỉ KG;
  - lai.
- Chỉ số: Recall@5, MRR, tỉ lệ bằng chứng có nguồn hợp lệ.

---

## Phần 3. Cơ sở dữ liệu đồ thị khởi tạo từ `DB_diabet.cypher`

**Ý nghĩa:** `DB_diabet.cypher` là **bản khởi tạo di động** của toàn bộ graph DB:

- ràng buộc;
- chỉ mục;
- node kèm mọi thuộc tính (cả embedding);
- quan hệ.

Từ file này, bất kỳ máy nào có Neo4j 5+ cũng dựng lại đúng database **mà không cần** Ollama hay trang Long Châu.
Hệ đa agent chỉ phụ thuộc vào database này.

### 3.1 Việc cần làm

1. **Tài liệu schema** (`kb/SCHEMA.md` cộng hình vẽ):
   - nhãn node và thuộc tính;
   - kiểu quan hệ và thuộc tính (`quote`, `url`, `threshold`, `unit`, ...);
   - ràng buộc `id` duy nhất;
   - 1 chỉ mục fulltext, 2 vector index.
2. **Export** (chép từ v1 `load_neo4j.py --export`, file v1 hiện có 1.148 node / 2.751 quan hệ / 13 MB):
   - header ghi số node, số quan hệ, ngày xuất, phiên bản embedding;
   - `UNWIND` theo lô 100;
   - `MERGE` nên chạy lại không tạo bản trùng.
3. **Khởi tạo** `python -m kb.init_db --file kb/DB_diabet.cypher [--reset]`:
   - `--reset` xóa **chỉ** node nhãn `DKG2` (hỏi xác nhận);
   - chạy từng câu lệnh qua driver Neo4j (không bắt buộc có `cypher-shell`), in tiến độ;
   - đợi chỉ mục chuyển `ONLINE`.
   - Vẫn hỗ trợ cách thủ công: `cypher-shell -u neo4j -p <mk> -f kb/DB_diabet.cypher`.
4. **Kiểm tra sau khởi tạo** (`init_db --verify`):
   - số node và quan hệ khớp header;
   - mọi quan hệ ngữ nghĩa có `quote` và `url`;
   - chỉ mục `ONLINE`;
   - chạy thử 5 truy vấn mẫu.
5. **Bộ truy vấn mẫu** `kb/queries.cypher`, dùng để demo và trả lời câu hỏi vấn đáp 22, 24, 46:
   - triệu chứng của tiểu đường tuýp 2;
   - ngưỡng chẩn đoán HbA1c;
   - truy vấn nhiều bước: thuốc → nhóm thuốc → tác dụng phụ;
   - đặc trưng `bmi` → yếu tố nguy cơ → bệnh;
   - vector search một câu hỏi;
   - tạo một node `Patient` mẫu cùng quan hệ tới Disease (minh họa câu 22, **không** lưu dữ liệu bệnh nhân thật).

### 3.2 Tách phụ thuộc giữa các phase

Phần 4 **không cần đợi** Phần 2 xong. Ngay từ đầu, nạp `src/Project/kb/DB_diabet.cypher` của v1 (đổi nhãn `DKG` →
`DKG2` khi nạp) để phát triển và test agent. Khi KG v2 dựng xong thì export đè và nạp lại.

**Điểm kiểm tra 3:** bạn tự chạy `init_db --reset` rồi `--verify` trên máy, và mở Neo4j Browser xem đồ thị.

---

## Phần 4. Ghép thành hệ đa agent

### 4.1 Hợp đồng message (`agents/messages.py`), theo PDF §6.1

```python
class Evidence(BaseModel):   text: str; url: str; page_title: str; node_ids: list[str]; score: float
class AgentMessage(BaseModel):
    request_id: str
    agent: str
    status: Literal["ok", "error", "skipped", "needs_review"]
    payload: dict              # output có cấu trúc, schema riêng cho từng agent
    evidence: list[Evidence]   # nguồn hoặc lý do
    version: str               # phiên bản mô hình / agent / KG
    latency_ms: float
    error: str | None
```

Mọi agent kế thừa `BaseAgent` có `name`, `version`, `run(input) -> AgentMessage`, và **không ném exception ra ngoài**:
lỗi được trả trong `status = "error"` (nguyên tắc *failure awareness*). Mỗi agent test được độc lập.

### 4.2 Các agent (bám bảng 1 và bảng 2 của PDF)

| Agent | Input | Output (payload) | Cách hiện thực |
|---|---|---|---|
| **Patient Data Agent** | Đặc trưng thô (form/JSON) | `features` đã chuẩn hóa, `feature_set` (full/screening), `issues[]` | **Tất định**: kiểm tra kiểu và miền giá trị (tuổi, BMI, HbA1c, glucose theo miền của dataset), đổi đơn vị (mmol/L → mg/dL), tự tính BMI từ cân nặng và chiều cao, thiếu xét nghiệm thì chọn bộ *screening*, giá trị ngoài miền huấn luyện thì cảnh báo |
| **DL Prediction Agent** | Đặc trưng đã kiểm tra | `prediction`, `probability`, `threshold`, `shap_top`, `model_version` | Gọi `dl/predictor.py`. Không dùng LLM |
| **Rule-Based Agent** | Đặc trưng cộng dự đoán | `flags[]`: `{rule_id, severity, message, source}` | Luật khai báo trong `rules.yaml`, ngưỡng lấy từ quan hệ `DIAGNOSED_BY` của KG khi có (có URL nguồn). Mọi luật ghi rõ "chưa được chuyên gia y tế duyệt" |
| **KG/RAG Agent** | Câu hỏi tự nhiên, hoặc câu hỏi sinh từ đặc trưng nổi bật | `evidence[]` đã xếp hạng | `retrieval/hybrid.py`, chưa đủ bằng chứng thì tự đặt lại truy vấn (≤ 2 vòng) |
| **Explanation Agent** | Dự đoán, cờ luật, bằng chứng | Báo cáo có cấu trúc: Kết quả mô hình / Cờ cảnh báo / Bằng chứng [n] / Giới hạn / Khuyến nghị gặp bác sĩ | LLM (`qwen3.5:9b`), **template dự phòng** khi Ollama hỏng. Tự kiểm bằng code (giống Critic v1): số liệu khớp, trích dẫn hợp lệ, không có liều thuốc, không khẳng định chẩn đoán. Không đạt thì viết lại (≤ 2 vòng) |
| **Monitoring Agent** | Metadata thực thi của mọi agent | Bản ghi audit | Ghi `runs/trace.jsonl` (hoặc SQLite): request_id, chuỗi agent, status, latency, version, lỗi. Có hàm tổng hợp metric cho tab giám sát |
| **Coordinator Agent** | Request của người dùng | Kết quả tổng hợp `y_system` | Xem 4.3 |
| **RL Agent** (tùy chọn) | Trạng thái mô phỏng | Hành động mô phỏng | Xem 4.6 |

Ví dụ luật trong `rules.yaml` (sẽ đối chiếu với KG Long Châu trước khi chốt):

- `R01` HbA1c ≥ 6,5% → "đạt ngưỡng chẩn đoán theo tài liệu", severity cao.
- `R02` HbA1c 5,7–6,4% → "vùng tiền tiểu đường".
- `R03` glucose ≥ 200 mg/dL → "đạt ngưỡng đường huyết bất kỳ". Dataset không ghi đo lúc đói, nên không dùng ngưỡng
  lúc đói.
- `R04` BMI ≥ 25 → thừa cân/béo phì (có thể dùng ngưỡng châu Á 23, cần chốt).
- `R05` tuổi ≥ 45 → nên tầm soát định kỳ.
- `R10` **mâu thuẫn**: mô hình báo nguy cơ thấp nhưng R01 hoặc R03 kích hoạt → `needs_review`. Dataset có hiện tượng
  này: nhóm HbA1c 6,5–7% chỉ 11,5% được gán nhãn mắc bệnh.
- `R11` xác suất nằm trong vùng xám quanh ngưỡng → `needs_review`.
- `R12` đang dùng mô hình *screening* (thiếu xét nghiệm) → khuyên làm HbA1c/glucose.

### 4.3 Coordinator: thuật toán 12 bước của PDF §5.3 cộng các nhánh điều kiện

Dùng **LangGraph** (như v1) để có sơ đồ đồ thị và cạnh điều kiện. Luồng chính đúng thứ tự của PDF:

```
nhận request → sinh request_id → Data Agent ─không hợp lệ→ trả lỗi kiểm tra (dừng)
                                   └ hợp lệ → DL Agent → Rule Agent → KG/RAG Agent → gom output
                                              → Explanation Agent → Monitoring ghi trace → trả kết quả
```

Các nhánh điều kiện. Đây là phần cho thấy hệ thật sự là đa agent chứ không chỉ là một pipeline đổi tên:

- Request chỉ có câu hỏi, không có hồ sơ → bỏ qua Data, DL và Rule; đi thẳng KG/RAG → Explanation.
- Thiếu xét nghiệm → Data Agent chọn *screening*, Rule Agent thêm R12.
- Rule Agent phát hiện mâu thuẫn (R10) → Coordinator yêu cầu KG Agent tìm **thêm** bằng chứng về ngưỡng chẩn đoán,
  và báo cáo bị gắn `needs_review`.
- KG Agent không đủ bằng chứng → tự lặp với truy vấn khác.
- Explanation Agent tự kiểm không đạt → viết lại.
- Agent bị lỗi hoặc quá thời gian (vd. Neo4j hoặc Ollama tắt) → **chạy tiếp ở chế độ suy giảm**: báo cáo không có bằng
  chứng, hoặc dùng template, và ghi rõ lý do. Không làm sập cả hệ.

Hàm tổng hợp `F(y_DL, y_rule, y_KG, y_monitor)` giữ **ba phần tách biệt** trong kết quả, đúng PDF §4.2:

- dự đoán của mô hình;
- kết quả luật;
- bằng chứng truy xuất.

### 4.4 API (Tầng 2) và giao diện (Tầng 1)

- **FastAPI** `api/main.py`:
  - `POST /assess`: hồ sơ, kèm câu hỏi nếu có;
  - `POST /ask`: chỉ câu hỏi;
  - `GET /trace/{request_id}`;
  - `GET /health`: tình trạng Neo4j, Ollama, mô hình;
  - `GET /model-card`.
- **Gradio** (gắn vào cùng FastAPI), chép phong cách từ v1:
  - form hồ sơ cộng khung chat;
  - các tab: dòng thời gian agent, thẻ dự đoán và SHAP, cờ luật, bằng chứng và đồ thị con KG, **giám sát**
    (metric từ Monitoring Agent).

### 4.5 Đánh giá (Tầng 6, PDF mục tiêu 7, câu hỏi vấn đáp 50)

| Mức | Nội dung |
|---|---|
| Từng agent | pytest: Data (input sai, thiếu, đổi đơn vị), DL (định dạng output, tính tất định), Rule (từng luật), KG (truy vấn mẫu), Explanation (bộ tự kiểm), Coordinator (định tuyến, dùng LLM giả lập) |
| DL | Bảng Phần 1 |
| Truy xuất | Recall@5, MRR (Phần 2.4) |
| Toàn hệ | Khoảng 40 kịch bản (24 kịch bản của v1 chuyển sang cộng kịch bản mới: mâu thuẫn, vùng xám, thiếu xét nghiệm, đòi kê đơn, input sai). Chỉ số: đúng tuyến, số liệu trung thực, trích dẫn hợp lệ, vi phạm an toàn, độ trễ |
| Ablation | A đầy đủ; B bỏ Rule Agent; C chỉ vector RAG; D một agent duy nhất |
| Độ tin cậy | Kịch bản **cố ý gây lỗi**: tắt Neo4j, tắt Ollama, mô hình lỗi → hệ phải trả lỗi rõ ràng hoặc báo cáo suy giảm, không sập |

### 4.6 RL Agent (tùy chọn, chỉ làm sau khi hệ chính xong và đã đánh giá)

- Môi trường **mô phỏng** bệnh nhân tổng hợp. Trạng thái gồm mức nguy cơ, HbA1c mô phỏng và mức tuân thủ.
- Hành động:
  - chọn module giáo dục (ăn uống / vận động / theo dõi đường huyết);
  - chọn khoảng tái khám mô phỏng (1/3/6 tháng).
- Reward: giảm nguy cơ mô phỏng trừ chi phí tái khám.
- Thuật toán: Q-learning dạng bảng (đủ để giải thích MDP, câu hỏi vấn đáp 35–36).
- **Không** kê thuốc, không đổi điều trị, không chạy với bệnh nhân thật. Giao diện ghi rõ "mô phỏng".

---

## 5. Lộ trình và điểm kiểm tra

Thứ tự theo bảng *Implementation Roadmap* của PDF, chỉnh để các phần chạy song song được:

| Phase | Việc | Phụ thuộc | Sản phẩm | Ai |
|---|---|---|---|---|
| 0 | Khung dự án: config, `.env`, requirements, `messages.py`, `BaseAgent` | — | Khung chạy được | Tôi |
| 1 | Mô hình: EDA, 4 mô hình, Optuna, 5 seed, hiệu chỉnh, model card | 0 | **DL Prediction Agent** | Tôi → **điểm kiểm tra 1** |
| 2a | Lập `seed_urls_v2.csv`, chép 20 trang v1 | 0 | Danh sách trang | Tôi |
| 2b | **Lưu khoảng 45 trang Long Châu** (mục 2.1) | 2a | `kb/raw_html/` đủ trang | **Bạn** (điểm chờ A) |
| 3 | `init_db` cộng nạp `DB_diabet.cypher` của v1 (nhãn DKG2), `queries.cypher` | 0 | Graph DB tạm để phát triển agent | Tôi → bạn chạy thử |
| 4 | Patient Data Agent cộng Rule-Based Agent | 1 | 2 agent cộng test | Tôi |
| 5 | KG/RAG Agent với truy xuất lai (trên KG tạm) | 3 | **Knowledge Retrieval Agent** | Tôi |
| 6 | Coordinator, Explanation, Monitoring | 4, 5 | MAS chạy được từ dòng lệnh | Tôi |
| 7 | Dựng KG v2 từ trang mới → export `DB_diabet.cypher` → nạp lại | 2b | KG v2 cộng precision sample | Tôi → **điểm kiểm tra 2** |
| 8 | FastAPI cộng Gradio | 6 | **Prototype MAS** | Tôi |
| 9 | Đánh giá: test, retrieval eval, 40 kịch bản, ablation, gây lỗi | 7, 8 | Báo cáo thực nghiệm (notebook cộng bảng) | Tôi → bạn duyệt |
| 10 | README v2 cộng sơ đồ kiến trúc | 9 | Tài liệu | Tôi |
| 11 | RL Agent (tùy chọn) | 9 | Agent nâng cao | Tôi |

Phase 1 và Phase 2b chạy **song song**: bạn lưu trang trong lúc tôi huấn luyện mô hình.

---

## 6. Rủi ro đã biết

- **Mô hình phục vụ có thể không phải mạng nơ-ron.** Nếu XGBoost thắng theo val PR-AUC thì "DL Prediction Agent" sẽ dùng
  XGBoost; PDF gọi agent này là Deep Learning, nên khi vấn đáp cần giải thích, hoặc ép `DL_SERVED_MODEL=numpy_mlp`.
- **Model 9B chậm** (khoảng 20 token/giây). Một lượt đánh giá đầy đủ mất 40–55 giây ở v1. Rule, Data và DL Agent
  không dùng LLM nên v2 có thể nhanh hơn. Nên giữ tối ưu của v1 (tắt thinking, stream, `need_text=False`).
- **Cloudflare đổi chính sách** → có thể phải lưu lại vài trang. Không có cách tự động hợp lệ.
- **File `DB_diabet.cypher` khoảng 13 MB** (vì chứa embedding) → có thể nặng khi commit. Có thể bỏ embedding khỏi file
  và tính lại khi khởi tạo (cần Ollama), nhưng khi đó mất tính di động.
- **Luật y khoa** chỉ phục vụ học tập, chưa được chuyên gia duyệt. Báo cáo và giao diện luôn ghi rõ điều này
  (PDF §10).

---

## 7. Các điểm cần bạn quyết định

Mỗi điểm có lựa chọn mặc định của tôi; nếu đồng ý thì không cần trả lời.

1. ~~**Tập kiến trúc DL**: 6 kiến trúc PyTorch.~~ **Đã quyết định (13/11/2026):** XGBoost, Gaussian Naive Bayes,
   Decision Tree, MLP thuần NumPy.
2. **Số trang Long Châu**: *mặc định là 65 trang* (20 cũ cộng khoảng 45 mới, bạn lưu khoảng 45). Hoặc giữ nguyên 20
   trang của v1 thì bạn không phải lưu gì, nhưng KG nhỏ hơn.
3. **Nhãn Neo4j cho v2**: *mặc định `DKG2`*, giữ nguyên KG v1. Hoặc xóa KG v1 và dùng chung nhãn `DKG`.
4. **Ngưỡng BMI** cho Rule Agent: *mặc định 25 (WHO)*, kèm ghi chú ngưỡng châu Á 23. Sẽ chốt theo nội dung Long Châu.
5. **API**: *mặc định FastAPI cộng Gradio*. Hoặc chỉ Gradio như v1 (đơn giản hơn nhưng thiếu "API Gateway" của PDF).
6. **RL Agent**: *mặc định làm sau cùng, nếu còn thời gian.*
