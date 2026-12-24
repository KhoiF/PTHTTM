"""Tải tự động các nguồn không phải Long Châu trong kb/seed_urls_v2.csv: bài Vinmec (robots.txt cho phép) và PDF.

Long Châu chặn script (Cloudflare) nên vẫn lưu tay bằng kb.open_urls + kb.import_html.
Chạy từ thư mục src/Project_v2:
    python -m kb.fetch_sources            # chỉ tải tệp còn thiếu
    python -m kb.fetch_sources --force    # tải lại tất cả
"""

from __future__ import annotations

import argparse
import time

import requests

from config import RAW_HTML_DIR
from kb.seed import load_seeds

HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh) diabetes-kb-student-project"}
DELAY_S = 1.0


def fetch(force: bool = False) -> list[tuple[str, str]]:
    RAW_HTML_DIR.mkdir(parents=True, exist_ok=True)
    report = []
    for seed in load_seeds():
        if seed.source == "longchau":
            continue
        if seed.html_path.exists() and not force:
            report.append((seed.url, "đã có"))
            continue
        try:
            response = requests.get(seed.url, headers=HEADERS, timeout=60)
            response.raise_for_status()
            if seed.source == "pdf" and not response.content.startswith(b"%PDF"):
                raise ValueError("không phải tệp PDF")
            seed.html_path.write_bytes(response.content)
            report.append((seed.url, f"tải {len(response.content) / 1e3:.0f} KB"))
        except Exception as exc:  # một nguồn lỗi không làm dừng các nguồn khác
            report.append((seed.url, f"LỖI: {exc}"))
        time.sleep(DELAY_S)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true")
    for url, status in fetch(parser.parse_args().force):
        print(f"{status:>12}  {url[:110]}")


if __name__ == "__main__":
    main()
