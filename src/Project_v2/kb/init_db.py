"""Khởi tạo cơ sở dữ liệu đồ thị từ kb/DB_diabet.cypher và kiểm tra sau khi nạp.

DB_diabet.cypher là bản khởi tạo di động của toàn bộ graph DB (ràng buộc, chỉ mục, node kèm embedding, quan hệ):
máy nào có Neo4j 5+ cũng dựng lại được mà không cần Ollama hay trang/tài liệu gốc. Script chạy từng câu lệnh qua driver
Neo4j (không bắt buộc có cypher-shell), đợi chỉ mục ONLINE rồi kiểm tra.

Chạy từ thư mục src/Project_v2:
    python -m kb.init_db --reset                 # xóa node nhãn KG_LABEL (hỏi xác nhận), nạp file, kiểm tra
    python -m kb.init_db --verify                # chỉ kiểm tra database hiện có
    python -m kb.init_db --file ../Project/kb/DB_diabet.cypher --from-label DKG --reset
                                                 # nạp file của v1, đổi nhãn DKG → DKG2 khi nạp
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import config
from kb.load_neo4j import _label, get_driver, index_prefix, reset, run
from kb.schema import RELATIONS

HEADER = re.compile(r"(\d+) node, (\d+) quan hệ")
QUERY_BLOCK = re.compile(r"^// @(\w+)(?: \[(write|cleanup)\])?: (.*)$", re.M)


def read_statements(path: Path, from_label: str | None = None, to_label: str | None = None) -> tuple[list[str], dict]:
    """Tách file thành các câu lệnh (kết thúc bằng ';' ở cuối dòng; chuỗi trong file được thoát kiểu JSON nên không có
    xuống dòng thật bên trong). Đọc số node/quan hệ mong đợi từ phần đầu file."""
    text = path.read_text(encoding="utf-8")
    expected = {}
    match = HEADER.search(text[:3000])
    if match:
        expected = {"nodes": int(match.group(1)), "relationships": int(match.group(2))}
    if from_label and to_label and from_label != to_label:
        text = re.sub(rf"\b{from_label}(Entity|Chunk)?\b", lambda m: to_label + (m.group(1) or ""), text)
        text = re.sub(rf"\b{from_label.lower()}_", f"{to_label.lower()}_", text)
    statements, buffer = [], []
    for line in text.splitlines():
        if not buffer and (not line.strip() or line.lstrip().startswith("//")):
            continue
        buffer.append(line)
        if line.rstrip().endswith(";"):
            statements.append("\n".join(buffer).rstrip().rstrip(";"))
            buffer = []
    if buffer:
        statements.append("\n".join(buffer))
    return statements, expected


def load_file(driver, statements: list[str]) -> float:
    start = time.perf_counter()
    for i, statement in enumerate(statements, start=1):
        run(driver, statement)
        if i % 10 == 0 or i == len(statements):
            print(f"  {i}/{len(statements)} câu lệnh, {time.perf_counter() - start:.0f}s", flush=True)
    return time.perf_counter() - start


def counts(driver) -> dict:
    label = _label()
    return {"nodes": run(driver, f"MATCH (n:{label}) RETURN count(n) AS c")[0]["c"],
            "relationships": run(driver, f"MATCH (:{label})-[r]->(:{label}) RETURN count(r) AS c")[0]["c"]}


def sample_queries(path: Path = config.KB_DIR / "queries.cypher") -> list[dict]:
    """Đọc các truy vấn mẫu trong kb/queries.cypher. Mỗi khối bắt đầu bằng `// @ten: mô tả`; khối `[write]`/`[cleanup]`
    là minh họa ghi dữ liệu nên không chạy khi kiểm tra."""
    text = path.read_text(encoding="utf-8")
    blocks = list(QUERY_BLOCK.finditer(text))
    queries = []
    for i, block in enumerate(blocks):
        end = blocks[i + 1].start() if i + 1 < len(blocks) else len(text)
        body = "\n".join(l for l in text[block.end():end].splitlines() if not l.lstrip().startswith("//")).strip()
        queries.append({"name": block.group(1), "kind": block.group(2) or "read", "title": block.group(3),
                        "cypher": body.rstrip(";").replace("DKG2", _label()).replace("dkg2_", index_prefix() + "_")})
    return queries


def verify(driver, expected: dict | None = None) -> list[tuple[str, bool, str]]:
    """Các bước kiểm tra sau khởi tạo. Trả về [(tên, đạt?, chi tiết)]."""
    label, checks = _label(), []
    got = counts(driver)
    if expected:
        ok = got == expected
        checks.append(("Số node/quan hệ khớp phần đầu file", ok, f"có {got}, file ghi {expected}"))
    else:
        checks.append(("Có dữ liệu", got["nodes"] > 0, str(got)))
    missing = run(driver, f"""MATCH (:{label})-[r]->(:{label}) WHERE type(r) IN $semantic
                              AND (r.evidence IS NULL OR size(r.evidence) = 0 OR r.source_urls IS NULL
                                   OR size(r.source_urls) = 0)
                              RETURN count(r) AS c""", semantic=list(RELATIONS))[0]["c"]
    checks.append(("Mọi quan hệ ngữ nghĩa có câu trích và URL nguồn", missing == 0, f"{missing} quan hệ thiếu"))
    prefix = index_prefix()
    indexes = run(driver, "SHOW INDEXES YIELD name, state WHERE name STARTS WITH $p RETURN name, state", p=prefix + "_")
    states = {r["name"]: r["state"] for r in indexes}
    wanted = [f"{prefix}_id", f"{prefix}_entity_names", f"{prefix}_chunk_embedding", f"{prefix}_entity_embedding"]
    ok = all(states.get(n) == "ONLINE" for n in wanted)
    checks.append(("Ràng buộc và 3 chỉ mục ONLINE", ok, ", ".join(f"{n}={states.get(n, 'thiếu')}" for n in wanted)))
    for q in sample_queries():
        if q["kind"] != "read":
            continue
        try:
            rows = run(driver, q["cypher"])
            checks.append((f"Truy vấn mẫu @{q['name']}", len(rows) > 0, f"{len(rows)} dòng"))
        except Exception as error:       # in lỗi thay vì dừng, để thấy hết các mục kiểm tra
            checks.append((f"Truy vấn mẫu @{q['name']}", False, f"{type(error).__name__}: {error}"[:200]))
    return checks


def print_checks(checks) -> bool:
    for name, ok, detail in checks:
        print(f"  [{'ĐẠT' if ok else 'LỖI'}] {name}: {detail}")
    passed = all(ok for _, ok, _ in checks)
    print("Kết quả:", "tất cả đạt" if passed else "có mục chưa đạt")
    return passed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", type=Path, default=config.CYPHER_PATH)
    parser.add_argument("--reset", action="store_true", help=f"xóa node nhãn {config.KG_LABEL} trước khi nạp")
    parser.add_argument("--yes", action="store_true", help="không hỏi xác nhận khi --reset")
    parser.add_argument("--verify", action="store_true", help="chỉ kiểm tra, không nạp")
    parser.add_argument("--from-label", default=None, help="nhãn trong file nếu khác KG_LABEL (vd. DKG của v1)")
    args = parser.parse_args()

    with get_driver() as driver:
        if args.verify:
            expected = read_statements(args.file)[1] if args.file.exists() else None
            sys.exit(0 if print_checks(verify(driver, expected)) else 1)
        statements, expected = read_statements(args.file, args.from_label, _label())
        print(f"{args.file}: {len(statements)} câu lệnh, mong đợi {expected} (nhãn {_label()})")
        if args.reset:
            before = counts(driver)["nodes"]
            if before and not args.yes:
                answer = input(f"Sẽ xóa {before} node nhãn {_label()} (không đụng nhãn khác). Gõ 'yes' để tiếp tục: ")
                if answer.strip().lower() != "yes":
                    print("Đã hủy.")
                    return
            print(f"Đã xóa {reset(driver)} node nhãn {_label()}")
        seconds = load_file(driver, statements)
        print(f"Nạp xong trong {seconds:.0f}s")
        sys.exit(0 if print_checks(verify(driver, expected)) else 1)


if __name__ == "__main__":
    main()
