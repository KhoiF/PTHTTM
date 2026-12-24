"""Đọc danh sách nguồn (trang Long Châu, bài Vinmec, tài liệu PDF của Bộ Y tế) và chuẩn hóa URL.

Loại nguồn suy ra từ URL: đuôi .pdf → "pdf"; host vinmec.com → "vinmec"; còn lại → "longchau".
Long Châu chặn script nên phải lưu tay (kb.open_urls + kb.import_html); Vinmec và PDF tải tự động (kb.fetch_sources).
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlsplit

from config import RAW_HTML_DIR, SEED_URLS_PATH
from kb.textutil import strip_accents


@dataclass(frozen=True)
class Seed:
    url: str
    type: str
    topic: str

    @property
    def slug(self) -> str:
        return slug_for(self.url)

    @property
    def source(self) -> str:
        return source_of(self.url)

    @property
    def html_path(self) -> Path:
        """Tệp gốc đã lưu: .html cho trang web, .pdf cho tài liệu PDF (tên giữ lại cho tương thích)."""
        return RAW_HTML_DIR / f"{self.slug}.{'pdf' if self.source == 'pdf' else 'html'}"


def normalize_url(url: str) -> str:
    parts = urlsplit(url.strip())
    host = parts.netloc.lower().removeprefix("www.")
    path = parts.path.rstrip("/") or "/"
    return f"https://{host}{path}"


def source_of(url: str) -> str:
    parts = urlsplit(url.strip())
    if parts.path.lower().endswith(".pdf"):
        return "pdf"
    return "vinmec" if "vinmec.com" in parts.netloc.lower() else "longchau"


def slug_for(url: str) -> str:
    path = strip_accents(unquote(urlsplit(normalize_url(url)).path)).strip("/")
    path = re.sub(r"\.(html?|pdf)$", "", path, flags=re.I)
    return re.sub(r"[^a-z0-9]+", "_", path.lower()).strip("_")


def load_seeds(path: Path = SEED_URLS_PATH) -> list[Seed]:
    with open(path, encoding="utf-8") as f:
        return [Seed(row["url"], row["type"], row["topic"]) for row in csv.DictReader(f)]
