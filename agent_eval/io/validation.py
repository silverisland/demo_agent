"""Reject inconsistent evaluator output before publishing any batch."""
from __future__ import annotations

from collections import Counter
import json

from ..core import identifier
from ..trajectory.traces import CATEGORIES


def _check(condition, message):
    if not condition:
        raise ValueError(f"评估结果校验失败，{message}")


def _metrics(summary):
    seen = set()
    for row in summary["metrics"]:
        key = row["module"], row["metric"], json.dumps(row["group"], sort_keys=True)
        _check(key not in seen, f"重复指标 {key}")
        seen.add(key)
        _check((row["batch_id"], row["revision"]) == (summary["batch_id"], summary["revision"]),
               f"指标批次或版本不一致 {key}")
        n, d = row["n"], row["d"]
        if n is not None or d is not None:
            _check(type(n) is int and type(d) is int and 0 <= n <= d, f"指标计数错误 {key}")
            _check(row["value"] == (n / d if d else None), f"比例计算错误 {key}")
        refs = row["evidence"]
        _check(all(identifier(r) for r in refs) and len(set(refs)) == len(refs)
               and len(refs) <= row["evidence_total"]
               and row["evidence_truncated"] == (len(refs) < row["evidence_total"]), f"证据索引错误 {key}")


def _training(kind, stats):
    def total(*names):
        return sum(stats.get(k, 0) for k in names)

    _check(stats["actual"] == total("passed", "failed", "pending"), f"{kind} 训练资格数量不符")
    if stats.get("reason") == "EXPORT_SOURCE_INCOMPLETE":
        return
    _check(stats["expected"] == total("matched", "missing"), f"{kind} 预期数量不符")
    _check(stats["actual"] == total("matched", "extra"), f"{kind} 实际数量不符")
    if kind == "dpo":
        _check(stats["valid"] == stats["passed"] and stats["valid_pending"] == stats["pending"],
               "DPO 可靠偏好对与最终训练资格不符")
    if "positive_requested" in stats:
        _check(stats["positive_requested"] == total("positive_pass", "positive_fail", "positive_pending",
                                                    "positive_missing"), "SFT 指定正例数量不符")


def validate_outputs(results):
    summary = results["summary"]
    _metrics(summary)
    _check(Counter(i["code"] for i in results["issues"]) == summary["issue_counts"], "异常数量不符")
    if summary["scope"] == "replay":
        cases = results["cases"]
        _check(len(cases) == summary["case_count"] and
               sum(not c["passed"] for c in cases) == summary["failed_cases"], "回放用例数量不符")
        for metric in summary["metrics"]:
            for ref in metric["evidence"]:
                line = ref.removeprefix("cases.jsonl:")
                _check(line.isdigit() and 1 <= int(line) <= len(cases), f"回放证据越界 {ref}")
                case = cases[int(line) - 1]
                _check(case["evidence"] == ref and case["metric"] == metric["metric"]
                       and case["module"] == metric["module"]
                       and (not metric["group"] or case["group"] == metric["group"]), f"回放证据错位 {ref}")
        return

    episodes, counts = results["episodes"], summary["counts"]
    _check(len(episodes) == counts.get("tasks", 0), "任务数量不符")
    grades = Counter(t["grade"] for t in episodes)
    _check(not grades.keys() - {"A", "B", "C", "D", "E", "pending"}, "存在未知等级")
    if summary["scope"] == "registered":
        _check(all(summary["grades"].get(k) == grades[k] for k in ("A", "B", "C", "D", "E", "pending")),
               "等级分布与任务明细不符")
    calls = Counter()
    for task in episodes:
        calls.update(task["details"].get("M10", {}).get("counts", {}))
    _check(counts.get("requests", 0) == sum(counts.get(k, 0) for k in CATEGORIES)
           and all(counts.get(k, 0) == calls[k] for k in ("requests", *CATEGORIES)), "工具调用分类数量不符")
    for kind, stats in summary["exports"].items():
        _training(kind, stats)
