"""Tách nguồn đã lưu (trang Long Châu, bài Vinmec, tài liệu PDF) thành các mục (tiêu đề + nội dung) và chia chunk.

parse_seed() chọn cách đọc theo loại nguồn: HTML (parse_page) hoặc PDF (parse_pdf, văn bản lấy bằng pdftotext).

Duyệt nội dung theo thứ tự tài liệu: mỗi thẻ h2/h3/h4 mở một mục mới, văn bản của p/li/td phía sau
thuộc về mục đó. Trước khi duyệt, các khối không phải nội dung bài bị gỡ khỏi cây HTML: thẻ sản phẩm gợi ý,
bài viết/bệnh liên quan, hỏi đáp, đánh giá, mục lục, khung tác giả, câu hỏi chung lặp lại ở mọi trang thuốc.
"""

from __future__ import annotations

import hashlib
import re
import subprocess

from bs4 import BeautifulSoup, NavigableString, Tag

from kb.schema import MAIN_DISEASE_BY_TOPIC
from kb.seed import Seed
from kb.textutil import display_name, plain, squash, strip_accents

DROP_TAGS = ["script", "style", "noscript", "svg", "iframe", "header", "footer", "nav", "aside", "form", "button"]
HEADING_TAGS = {"h1", "h2", "h3", "h4"}
TEXT_TAGS = {"p", "li", "td", "th", "dd", "blockquote", "figcaption"}
SKIP_SECTION = re.compile(r"bai viet lien quan|san pham lien quan|xem them|cau hoi thuong gap|hoi dap|binh luan|danh gia"
                          r"|tim hieu them|chuyen muc|tin tuc|nguon tham khao|tai lieu tham khao|dang ky|lien he"
                          r"|he thong nha thuoc|ve chung toi|tai ung dung|mien tru|thong tin san pham|xem tat ca")
# Tiêu đề mở đầu một khối không phải nội dung bài: gỡ cả khối chứa nó (xem _drop_boxes)
JUNK_BOX = re.compile(r"^(co the ban quan tam|(cac )?bai viet lien quan|(cac )?benh lien quan|san pham lien quan"
                      r"|hoi dap|danh gia san pham|infographic)")
# Câu hỏi thường gặp chung, giống hệt nhau ở mọi trang /thuoc/ (không nói về thuốc cụ thể nào)
GENERIC_FAQ = re.compile(r"^(duoc luc hoc la gi|duoc dong hoc la gi|tac dung phu cua thuoc la gi|su dung thuoc dung cach"
                         r"|cac dang bao che cua thuoc)")
# Khung tác giả/người duyệt, thanh mục lục bên cạnh bài /benh/, tab điều hướng của trang /thuoc/
DROP_SELECTORS = ["div.approver", "ul.lc-detail-tabs", "div.lc-comment", "div.lc-preview"]
# Dòng chữ của giao diện (ngày đăng, nút cỡ chữ, trình đọc bài...) lọt vào văn bản
NOISE_LINE = re.compile(r"^(\d{1,2}/\d{1,2}/\d{4}|mac dinh|lon hon|nghe bai viet|thoi luong [\d ]+|xem tat ca thong tin"
                        r"|so dang ky|quy cach|thanh phan|xem them|chia se:?)$")
MIN_SECTION_CHARS = 60
# Mục về liều/cách dùng thuốc: KHÔNG đưa vào KG dưới bất kỳ dạng nào (kể cả đoạn văn cho RAG), để hệ thống không bao giờ
# truy xuất ra thông tin liều thuốc (tài liệu kiến trúc §10)
DOSAGE_SECTION = re.compile(r"\b(lieu dung|cach dung|qua lieu|quen (1|mot) lieu|chinh lieu|lieu khoi dau|lieu toi da)\b")
CHUNK_WORDS = 320
# Nguồn ngoài Long Châu (Vinmec, hướng dẫn của Bộ Y tế) không có mục "Liều dùng" riêng mà viết liều lẫn trong đoạn văn:
# bỏ từng dòng có liều thuốc (số + mg/mcg/UI/đơn vị/viên, hoặc chữ "liều"); giữ mg/dL, mmol/L của xét nghiệm.
DOSAGE_LINE = re.compile(r"\d\s*(mg|mcg|ug|ui|iu)\b(?!\s*/\s*(dl|l|mmol|kg))|\d\s*(don vi|vien)\b|\blieu\b")
# Bài Vinmec: nội dung nằm trong div.entry; khung tác giả, mục lục, lời mời đặt lịch, ghi chú nguồn là rác
VINMEC_SKIP = re.compile(r"content not available|hotline|cookie|khong tim thay du lieu")
VINMEC_NOISE = re.compile(r"^(bai viet (boi|duoc)|☰|muc luc|de dat lich kham|khach hang co the truc tiep|nguon tham khao"
                          r"|xem them|dang ky kham|unfortunately)")


def _own_text(tag: Tag) -> str:
    """Văn bản của thẻ, bỏ phần nằm trong các thẻ khối con sẽ được duyệt riêng."""
    parts = []
    for child in tag.children:
        if isinstance(child, NavigableString):
            parts.append(str(child))
        elif isinstance(child, Tag) and child.name not in TEXT_TAGS | HEADING_TAGS | {"ul", "ol", "table"}:
            parts.append(child.get_text(" "))
    return squash(" ".join(parts))


def _is_card_heading(heading: Tag) -> bool:
    """Tiêu đề nằm trong link là tiêu đề của thẻ sản phẩm/bài viết gợi ý, không phải mục của bài."""
    return heading.find_parent("a") is not None


def _content_headings(box: Tag, exclude: Tag) -> list[Tag]:
    return [h for h in box.find_all(list(HEADING_TAGS)) if h is not exclude and not _is_card_heading(h)
            and not JUNK_BOX.search(plain(h.get_text(" ")))]


def _drop_boxes(body: Tag) -> None:
    """Gỡ các khối gợi ý/liên quan/hỏi đáp: từ tiêu đề rác, leo lên tổ tiên lớn nhất chưa chứa mục nội dung nào."""
    for selector in DROP_SELECTORS:
        for tag in body.select(selector):
            tag.decompose()
    # Thanh mục lục của bài /benh/ (cột trái, ẩn trên điện thoại): danh sách tên mục, không có tiêu đề
    for tag in body.select("div.hidden.h-full"):
        if not tag.find(list(HEADING_TAGS)):
            tag.decompose()
    for heading in body.find_all(list(HEADING_TAGS)):
        if heading.parent is None or not JUNK_BOX.search(plain(heading.get_text(" "))):
            continue  # parent None: đã bị gỡ cùng một khối trước đó
        box = heading
        while box.parent is not None and box.parent.name not in {"body", "[document]"} \
                and not _content_headings(box.parent, heading):
            box = box.parent
        box.decompose()
    for heading in body.find_all(list(HEADING_TAGS)):
        if heading.parent is not None and _is_card_heading(heading):
            heading.find_parent("a").decompose()
    for heading in body.find_all(list(HEADING_TAGS)):
        if heading.parent is not None and GENERIC_FAQ.search(plain(heading.get_text(" "))):
            item = heading.find_parent("li") or heading
            item.decompose()


def main_entities(seed: Seed, title: str) -> list[str]:
    if seed.type == "benh":
        return [MAIN_DISEASE_BY_TOPIC.get(seed.topic, display_name(title.split(":")[0].split(" là gì")[0]))]
    if seed.type in {"thuoc", "thanh-phan"}:
        return [display_name(part) for part in seed.topic.split("+")]
    return []


def parse_page(html: str, seed: Seed) -> dict:
    soup = BeautifulSoup(html, "lxml")
    title_tag = soup.find("h1")
    title = squash(title_tag.get_text(" ")) if title_tag else squash(soup.title.get_text(" ")) if soup.title else seed.topic
    for tag in soup(DROP_TAGS):
        tag.decompose()
    body = soup.body or soup
    if seed.source == "vinmec":
        title = re.sub(r"\s*\|\s*Vinmec\s*$", "", title)
        # bài viết: div.entry; trang bệnh /vie/benh/: div.content_detail_sick (cột phải là danh sách câu hỏi liên quan)
        body = soup.select_one("div.entry") or soup.select_one("div.content_detail_sick") or body
        started_default = True   # khung nội dung không chứa h1
        for item in body.find_all("li"):   # mục danh sách chỉ gồm một link: "bài viết liên quan", gói khám
            link = item.find("a")
            if link is not None and squash(link.get_text(" ")) == squash(item.get_text(" ")):
                item.decompose()
    else:
        started_default = False
    _drop_boxes(body)

    sections: list[dict] = []
    current = {"heading": "Giới thiệu", "level": 1, "texts": []}
    started = title_tag is None or started_default
    for element in body.descendants:
        if not isinstance(element, Tag):
            continue
        if element is title_tag:
            started = True
            continue
        if not started:
            continue
        if element.name in HEADING_TAGS:
            sections.append(current)
            current = {"heading": squash(element.get_text(" ")), "level": int(element.name[1]), "texts": []}
        elif element.name in TEXT_TAGS:
            text = _own_text(element)
            if seed.source == "vinmec" and VINMEC_NOISE.match(plain(text) or text.strip()):
                continue
            if len(text) > 2 and not NOISE_LINE.match(plain(text)):
                current["texts"].append(("• " if element.name == "li" else "") + text)
    sections.append(current)

    cleaned, seen = [], set()
    for section in sections:
        text = "\n".join(dict.fromkeys(section["texts"]))  # bỏ đoạn lặp, giữ thứ tự
        if len(text) < MIN_SECTION_CHARS or SKIP_SECTION.search(plain(section["heading"])):
            continue
        if seed.source == "vinmec" and VINMEC_SKIP.search(plain(section["heading"])):
            continue
        if text in seen:
            continue
        seen.add(text)
        cleaned.append({"heading": section["heading"], "level": section["level"], "text": text})

    return {"url": seed.url, "type": seed.type, "topic": seed.topic, "title": title, "source": seed.source,
            "main_entities": main_entities(seed, title), "sections": cleaned}


# ---- PDF (văn bản hướng dẫn của Bộ Y tế) ----------------------------------------------------------------------------
ROMAN_HEADING = re.compile(r"^(I|II|III|IV|V|VI|VII|VIII|IX|X|XI|XII)\.\s*(.*)$")
NUMBER_HEADING = re.compile(r"^(\d{1,2}(\.\d{1,2}){0,2})\.?\s+(\S.*)$")
BULLET = re.compile(r"^[-+•–*]|^[a-zđ]\)")
# Tiêu đề cấp 2 không đánh số La Mã: phụ lục, danh mục tài liệu tham khảo (mục này bị SKIP_SECTION bỏ)
APPENDIX_HEADING = re.compile(r"^(PHỤ LỤC\s*\d*\s*:?.*|Tài liệu tham khảo:?)$")


def pdf_text(path) -> str:
    """Văn bản của PDF theo thứ tự đọc (pdftotext của poppler)."""
    return subprocess.run(["pdftotext", "-enc", "UTF-8", str(path), "-"], capture_output=True, text=True,
                          check=True).stdout


def _pdf_lines(text: str) -> list[str]:
    lines = []
    for raw in text.replace("\f", "\n").splitlines():
        line = squash(raw.replace("\xad", "").replace("\t", " "))
        if not line or re.fullmatch(r"\d{1,3}|_+", line):   # dòng trống, số trang, gạch chân
            continue
        lines.append(line)
    return lines


def _is_heading(line: str) -> tuple[int, str] | None:
    """Dòng là tiêu đề mục? "II. CHẨN ĐOÁN" (cấp 2) hoặc "2.1. Bệnh sử - Lâm sàng:" (cấp 3), ngắn và viết hoa đầu."""
    if APPENDIX_HEADING.match(line) and len(line) < 100:
        return 2, line
    m = ROMAN_HEADING.match(line)
    if m and len(line) < 90:
        return 2, line
    m = NUMBER_HEADING.match(line)
    if m and len(line) < 90 and m.group(3)[0].isupper() and not line.rstrip().endswith((",", ";")) \
            and not re.search(r"\d\s*(mg|mmol|%|g\b)", plain(line)):
        return 3, line
    return None


def parse_pdf(path, seed: Seed) -> dict:
    """PDF → các mục theo tiêu đề La Mã / đánh số; dòng xuống hàng giữa câu được nối lại thành đoạn."""
    lines = _pdf_lines(pdf_text(path))
    head = [l for l in lines[:20] if l.isupper() and len(l) > 15 and not re.match(r"^(CONG HOA|DOC LAP|BO Y TE)",
                                                                                     strip_accents(l))]
    decision = next((m.group(0) for l in lines[:25] for m in [re.search(r"\d+/QĐ-BYT", l)] if m), "")
    title = " ".join(head[:2]).capitalize() + (f" (QĐ {decision})" if decision else "")
    sections, current, parent = [], {"heading": "Giới thiệu", "level": 1, "texts": []}, ""
    i = 0
    while i < len(lines):
        line = lines[i]
        if ROMAN_HEADING.fullmatch(line) and not ROMAN_HEADING.match(line).group(2):
            # "II." và "CHẨN ĐOÁN" bị tách dòng (đôi khi xen giữa là mẩu bảng): lấy dòng viết hoa gần nhất phía sau
            nxt = next((j for j in range(i + 1, min(i + 4, len(lines))) if lines[j].isupper()), None)
            if nxt is not None:
                line = f"{line} {lines[nxt]}"
                lines.pop(nxt)
        heading = _is_heading(line)
        if heading:
            sections.append(current)
            level, text = heading
            if level == 2:
                m = ROMAN_HEADING.match(text)
                prefix, rest = (f"{m.group(1)}. ", m.group(2)) if m else ("", text)
                parent = prefix + (rest.capitalize() if rest.isupper() else rest)
                text = parent
            else:
                text = f"{parent} › {text}" if parent else text   # giữ ngữ cảnh mục cha cho luật tên mục
            current = {"heading": text.rstrip(":"), "level": level, "texts": []}
        elif current["texts"] and not BULLET.match(line) and not current["texts"][-1].endswith((".", ":", ";")):
            current["texts"][-1] += " " + line   # dòng tiếp của cùng một câu/đoạn
        else:
            current["texts"].append(line)
        i += 1
    sections.append(current)
    cleaned = []
    for section in sections:
        text = "\n".join(t for t in section["texts"] if len(t) > 2)
        # SKIP_SECTION là luật cho web ("đánh giá" sản phẩm...) — ở văn bản BYT chỉ bỏ danh mục tài liệu tham khảo
        # phần trước tiêu đề đầu tiên chỉ là quốc hiệu, tên văn bản, số quyết định: bỏ
        if section["heading"] == "Giới thiệu":
            continue
        if len(text) >= MIN_SECTION_CHARS and "tai lieu tham khao" not in plain(section["heading"]):
            cleaned.append({"heading": section["heading"], "level": section["level"], "text": text})
    return {"url": seed.url, "type": seed.type, "topic": seed.topic, "title": title, "source": "pdf",
            "main_entities": main_entities(seed, title), "sections": cleaned}


# [KB] Đọc một nguồn đã lưu theo loại: HTML (Long Châu / Vinmec) hoặc PDF.
def parse_seed(seed: Seed) -> dict:
    if seed.source == "pdf":
        return parse_pdf(seed.html_path, seed)
    return parse_page(seed.html_path.read_text(encoding="utf-8", errors="ignore"), seed)


def chunk_page(page: dict, max_words: int = CHUNK_WORDS) -> list[dict]:
    """Mỗi mục thành một hoặc nhiều chunk (cắt theo đoạn khi mục quá dài)."""
    chunks = []
    for s_index, section in enumerate(page["sections"]):    # giữ s_index để id các chunk khác không đổi
        if page["type"] in {"thuoc", "thanh-phan"} and DOSAGE_SECTION.search(plain(section["heading"])):
            continue
        if page.get("source", "longchau") != "longchau" and (DOSAGE_SECTION.search(plain(section["heading"]))
                                                             or "cach su dung" in plain(section["heading"])):
            continue
        paragraphs = section["text"].split("\n")
        if page.get("source", "longchau") != "longchau":
            paragraphs = [p for p in paragraphs if not DOSAGE_LINE.search(plain(p))]
            if sum(len(p) for p in paragraphs) < MIN_SECTION_CHARS:
                continue
        buffer: list[str] = []
        parts: list[str] = []
        for paragraph in paragraphs:
            if buffer and sum(len(p.split()) for p in buffer) + len(paragraph.split()) > max_words:
                parts.append("\n".join(buffer))
                buffer = []
            buffer.append(paragraph)
        if buffer:
            parts.append("\n".join(buffer))
        for c_index, text in enumerate(parts):
            chunk_id = hashlib.sha1(f"{page['url']}|{s_index}|{c_index}|{text}".encode()).hexdigest()[:16]
            chunks.append({"id": chunk_id, "url": page["url"], "page_type": page["type"], "title": page["title"],
                           "main_entities": page["main_entities"], "heading": section["heading"], "text": text})
    return chunks
