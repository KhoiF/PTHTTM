"""Rule-Based Agent: áp dụng luật tường minh trong agents/rules.yaml, sinh cờ cảnh báo có thể kiểm toán.

- Ngưỡng của luật ưu tiên lấy từ Knowledge Graph (quan hệ DIAGNOSED_BY trích từ Long Châu / Vinmec / Bộ Y tế, kèm URL; nhiều nguồn thì lấy giá trị đồng thuận); không có thì
  dùng giá trị mặc định ghi trong rules.yaml kèm nguồn.
- Biểu thức `when` được đánh giá bằng một bộ đánh giá AST an toàn (chỉ so sánh, and/or/not, số học cơ bản), không dùng eval.
- Mọi cờ ghi rõ luật nào, ngưỡng nào, nguồn nào, và trạng thái "chưa được chuyên gia y tế duyệt".
"""

from __future__ import annotations

import ast
import operator
import re
from collections import Counter
from functools import lru_cache

import yaml

import config
from agents.base import BaseAgent
from agents.messages import Evidence
from kb.textutil import plain

SEVERITY_ORDER = {"info": 0, "low": 1, "medium": 2, "high": 3}
_CMP = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt,
        ast.GtE: operator.ge}
_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


class MissingValue(Exception):
    """Biến trong biểu thức không có giá trị → luật không áp dụng được."""


# [LUỒNG 7] Đánh giá biểu thức 'when' của luật một cách an toàn (chỉ so sánh, and/or/not; không dùng eval).
def safe_eval(expression: str, context: dict):
    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.BoolOp):
            values = [ev(v) for v in node.values]
            return all(values) if isinstance(node.op, ast.And) else any(values)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return not ev(node.operand)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -ev(node.operand)
        if isinstance(node, ast.Compare):
            left = ev(node.left)
            for op, comparator in zip(node.ops, node.comparators):
                right = ev(comparator)
                if not _CMP[type(op)](left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
            return _BIN[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.Name):
            if node.id not in context or context[node.id] is None:
                raise MissingValue(node.id)
            return context[node.id]
        if isinstance(node, ast.Constant):
            return node.value
        raise ValueError(f"biểu thức không được phép: {ast.dump(node)[:80]}")

    return ev(ast.parse(expression, mode="eval"))


@lru_cache
def load_rules(path: str = str(config.RULES_PATH)) -> dict:
    return yaml.safe_load(open(path, encoding="utf-8"))


def kg_thresholds(feature: str) -> list[dict]:
    from retrieval import kg_tools

    return kg_tools.explain_feature(feature).get("thresholds", [])


def kg_entity_source(pattern: str, relation: str) -> tuple[str, str] | None:
    from retrieval import kg_tools

    rows = kg_tools._q(f"""MATCH (d:$LABEL)-[r:{relation}]->(x:$LABEL) WHERE x.name_key =~ $pattern
                           RETURN x.name AS name, r.source_urls[0] AS url LIMIT 1""", pattern=pattern)
    return (rows[0]["name"], rows[0]["url"]) if rows else None


# [LUỒNG 7] Lấy giá trị ngưỡng cho luật: ưu tiên ngưỡng trong Knowledge Graph (kèm URL nguồn),
# không có thì dùng giá trị mặc định ghi trong rules.yaml.
def resolve_params(spec: dict, use_kg: bool = True) -> dict:
    """Giá trị từng tham số + nguồn. Tìm trong KG trước (nếu được phép và KG trả lời được), không có thì dùng mặc định."""
    cache: dict[str, list[dict]] = {}
    resolved = {}
    for name, p in spec.items():
        value, source, url = p["default"], p.get("default_source", "rules.yaml"), None
        kg = p.get("kg")
        if kg and use_kg:
            try:
                rows = cache.setdefault(kg["feature"], kg_thresholds(kg["feature"]))
            except Exception:
                rows = []
            matched = [row for row in rows
                       if row["op"] in kg["ops"] and re.search(kg["condition"], plain(row["condition"]))
                       and (not kg.get("test") or re.search(kg["test"], plain(row["test"])))
                       and row.get("unit") in (p["unit"], None) and row.get(kg["field"]) is not None]
            if matched:
                # Nhiều nguồn có thể cho cùng một ngưỡng, và LLM đôi khi trích sai một con số: lấy giá trị được nhiều
                # nguồn đồng thuận nhất (hòa thì giữ thứ tự KG trả về), ghi nguồn của dòng đầu tiên mang giá trị đó.
                votes = Counter(float(row[kg["field"]]) for row in matched)
                best = max(votes, key=lambda v: (votes[v], -[float(r[kg["field"]]) for r in matched].index(v)))
                row = next(r for r in matched if float(r[kg["field"]]) == best)
                value, url = best, row.get("source_url")
                source = (f"Knowledge Graph: {row['condition']} — {row['test']} ({row['op']} {row['value']:g} {row['unit']})"
                          + (f"; {votes[best]}/{len(matched)} nguồn đồng thuận" if len(matched) > 1 else ""))
        if p.get("kg_entity") and use_kg:
            try:
                found = kg_entity_source(p["kg_entity"]["pattern"], p["kg_entity"]["relation"])
            except Exception:
                found = None
            if found:
                source, url = f"Knowledge Graph: yếu tố nguy cơ \"{found[0]}\"", found[1]
        resolved[name] = {"value": value, "unit": p.get("unit", ""), "source": source, "url": url,
                          "from_kg": url is not None}
    return resolved


class RuleBasedAgent(BaseAgent):
    name = "RuleBasedAgent"
    version = "2.0"
    input_contract = "features + kết quả dự đoán (có thể thiếu nếu DL Agent lỗi) + cờ ood"
    output_contract = "flags[{rule_id, severity, message, source, needs_review}], needs_review, params_used"

    def __init__(self, use_kg: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.use_kg = use_kg

    def current_version(self) -> str:
        return load_rules()["version"]

    # [LUỒNG 7] Rule-Based Agent: lấy ngưỡng (resolve_params) → đánh giá lần lượt R01…R15 (safe_eval) → danh sách cờ;
    # cờ có needs_review (R10 mâu thuẫn, R12 vùng xám, R14 ngoài miền dữ liệu) → trạng thái 'needs_review'.
    def process(self, features: dict, prediction: dict | None = None, ood: bool = False) -> tuple[str, dict, list[Evidence]]:
        spec = load_rules()
        params = resolve_params(spec["params"], self.use_kg)
        context = {**{k: v["value"] for k, v in params.items()}, **features, "ood": bool(ood)}
        prediction = prediction or {}
        context.update({k: prediction.get(k) for k in ("prediction", "probability", "threshold", "grey_zone")})
        context["feature_set"] = prediction.get("feature_set") or ("full" if features.get("HbA1c_level") is not None
                                                                   and features.get("blood_glucose_level") is not None
                                                                   else "screening")
        flags, skipped, evidence = [], [], []
        for rule in spec["rules"]:
            try:
                fired = bool(safe_eval(rule["when"], context))
            except MissingValue as missing:
                fired = False
                skipped.append({"rule_id": rule["id"], "reason": f"thiếu {missing}"})
            context[rule["id"]] = fired
            if not fired:
                continue
            used = [params[p] for p in rule.get("params", [])]
            sources = [u for u in dict.fromkeys(p["source"] for p in used)]
            message = rule["message"].format(**{k: v for k, v in context.items() if v is not None})
            flag = {"rule_id": rule["id"], "name": rule["name"], "severity": rule["severity"], "message": message,
                    "needs_review": bool(rule.get("needs_review")), "sources": sources,
                    "urls": [p["url"] for p in used if p["url"]], "condition": rule["when"],
                    "review_status": spec["review_status"]}
            flags.append(flag)
            evidence.append(Evidence(text=f"[{rule['id']}] {message}", quote=rule["when"], kind="rule",
                                     url=flag["urls"][0] if flag["urls"] else None,
                                     title=sources[0] if sources else "rules.yaml"))
        flags.sort(key=lambda f: -SEVERITY_ORDER[f["severity"]])
        needs_review = any(f["needs_review"] for f in flags)
        payload = {"flags": flags, "needs_review": needs_review, "conflict": any(f["rule_id"] == "R10" for f in flags),
                   "skipped": skipped, "params_used": params, "rules_version": spec["version"],
                   "review_status": spec["review_status"]}
        return ("needs_review" if needs_review else "ok"), payload, evidence
