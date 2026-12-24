"""Cấu hình chung của Project_v2: hệ đa agent lai hỗ trợ quyết định bệnh tiểu đường."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# ---- Dữ liệu và mô hình DL ---------------------------------------------------------------------------------------
DATA_PATH = BASE_DIR / "data" / "diabetes_prediction_dataset.csv"
DL_DIR = BASE_DIR / "dl"
MODELS_DIR = DL_DIR / "models"
FIGURES_DIR = MODELS_DIR / "figures"
RUNS_DIR = Path(os.getenv("DL_RUNS_DIR", DL_DIR / "runs"))               # kết quả từng lượt huấn luyện (Optuna, seed) để notebook đọc lại
RANDOM_STATE = 42                        # giống v1 để so sánh được với XGBoost của v1
SEEDS = [0, 1, 2, 3, 4]
MODEL_VERSION = "diabetes_model_v2.1"
# Mô hình phục vụ: "auto" = mô hình tốt nhất theo val PR-AUC (quy tắc trong dl/experiment.py),
# hoặc ép một mô hình: xgboost | gnb | tree | numpy_mlp
SERVED_MODEL = os.getenv("DL_SERVED_MODEL", "auto")

# ---- Knowledge Base ---------------------------------------------------------------------------------------------
KB_DIR = BASE_DIR / "kb"
RAW_HTML_DIR = Path(os.getenv("KB_RAW_DIR", KB_DIR / "raw_html"))
CACHE_DIR = KB_DIR / "cache"
PROCESSED_DIR = Path(os.getenv("KB_PROCESSED_DIR", KB_DIR / "processed"))
SEED_URLS_PATH = Path(os.getenv("KB_SEED_URLS", KB_DIR / "seed_urls_v2.csv"))
CYPHER_PATH = KB_DIR / "DB_diabet.cypher"
KG_VERSION = os.getenv("KG_VERSION", "kg_v2")

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")
# Neo4j Community chỉ có một database người dùng: mọi node của v2 mang nhãn DKG2 để không đè KG của v1 (nhãn DKG)
KG_LABEL = os.getenv("KG_LABEL", "DKG2")

# ---- LLM local qua Ollama ------------------------------------------------------------------------------------------
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3.5:9b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
EMBED_DIM = 1024
NUM_CTX = int(os.getenv("NUM_CTX", "16384"))
# Thinking tắt mặc định: đo ở v1, bật thinking làm một lượt viết dài gấp ~15 lần mà chất lượng không khác rõ
THINK = os.getenv("LLM_THINK", "0") == "1"

# ---- Hệ đa agent ---------------------------------------------------------------------------------------------------
GREY_MARGIN = 0.10          # |xác suất − ngưỡng| < GREY_MARGIN → vùng xám, Rule Agent gắn cờ cần người xem lại
MAX_KG_ROUNDS = 2           # KG/RAG Agent tự đặt lại truy vấn tối đa 2 vòng khi chưa đủ bằng chứng
MIN_EVIDENCE = 3            # số bằng chứng tối thiểu coi là "đủ"
MAX_EXPLAIN_ROUNDS = 2      # Explanation Agent viết lại tối đa 2 lần khi tự kiểm không đạt
AGENT_TIMEOUT_S = float(os.getenv("AGENT_TIMEOUT_S", "180"))
TRACE_PATH = Path(os.getenv("TRACE_PATH", BASE_DIR / "runs" / "trace.jsonl"))
RULES_PATH = BASE_DIR / "agents" / "rules.yaml"
EVAL_DIR = BASE_DIR / "eval"

# 127.0.0.1: chỉ máy này truy cập được; 0.0.0.0: máy khác trong mạng LAN cũng vào được
API_HOST, API_PORT = os.getenv("API_HOST", "127.0.0.1"), int(os.getenv("API_PORT", "8020"))
