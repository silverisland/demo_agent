"""Compute replay metrics from observations, retaining direct links to every case."""
from __future__ import annotations

from collections import Counter, defaultdict

from .. import SPEC_VERSION
from ..core import Report
from .worker import SUITES

SUPPLEMENTAL = {"char_reduction", "outline_extras"}
LABELS = {
    "isolation_violations": "工作区隔离异常", "cache_mismatches": "缓存异常",
    "outline_accuracy": "大纲定位正确率", "outline_extras": "额外大纲条目",
    "context_reduction": "请求 token 缩减率", "char_reduction": "请求字符缩减率",
    "diagnosis_accuracy": "诊断正确率", "probe_accuracy": "输入识别率",
    "ledger_accuracy": "区域台账正确率", "index_mismatches": "索引差异",
    "l1_false_accept": "L1 错误模型放行率", "l1_false_reject": "L1 正确模型拒绝率",
    "selection_mismatches": "树筛选差异",
}


def _measure(report, module, metric, rows, group, error):
    failed = sum(not row["passed"] for row in rows)
    opts = dict(group=group, evidence=[r["evidence"] for r in rows],
                source="replay", pending=int(bool(error)))
    total = len(rows)
    if metric in ("char_reduction", "context_reduction"):
        raw, sent = (sum(r["details"][key] for r in rows) for key in ("raw_length", "sent_length"))
        # Negative reduction means input grew. Do not clip it or average per-turn ratios.
        report.value(module, metric, 1 - sent / raw if raw else None, unit="ratio", **opts)
        report.metrics[-1].update(raw_length=raw, sent_length=sent,
                                  length_unit="char" if metric == "char_reduction" else "token")
    elif metric.endswith("_accuracy"):
        report.ratio(module, metric, total - failed, total, **opts)
    elif metric.startswith("l1_false_"):
        report.ratio(module, metric, failed, total, **opts)
    else:
        count = sum(r["actual"] for r in rows) if metric == "outline_extras" else failed
        report.value(module, metric, count if total else None, **opts)
    status = "fail" if failed else error["status"] if error else "pass"
    report.metrics[-1].update(status=status, cases=total)


def summarize(batch_id, revision, modules, data, *, tokenizer=None):
    report = Report("replay", batch_id, revision)
    cases = data["cases"]
    by_metric = defaultdict(list)
    for number, row in enumerate(cases, 1):
        metric = row["metric"]
        evidence = f"cases.jsonl:{number}"
        row.update(evidence=evidence, status="pass" if row["passed"] else "fail")
        by_metric[metric].append(row)
        if not row["passed"]:
            report.issue(row["module"], "replay_mismatch", metric=metric, case=row["name"],
                         evidence=evidence, expected=row["expected"], actual=row["actual"])
    errors = {}
    for error in data["errors"]:
        for metric in error["metrics"]:
            errors[metric] = error
        report.issue(error["module"], "replay_incomplete", status=error["status"],
                     suite=error["suite"], metrics=error["metrics"], actual=error["reason"])

    coverage = Counter()
    skipped = []
    for module, _, _, metrics in SUITES:
        if module not in modules:
            continue
        for metric in metrics:
            if metric == "context_reduction" and tokenizer is None:
                skipped.append(dict(module=module, metric=metric, reason="未提供本地分词器，改测字符数"))
                coverage["skipped"] += 1
                metric = "char_reduction"
            rows = by_metric[metric]
            error = errors.get(metric)
            if not rows and not error:
                raise ValueError(f"缺少回放记录 {module}.{metric}")
            _measure(report, module, metric, rows, {}, error)
            if metric not in SUPPLEMENTAL:
                coverage[report.metrics[-1]["status"]] += 1
            groups = defaultdict(list)
            for row in rows:
                if row["group"]:
                    groups[tuple(sorted(row["group"].items()))].append(row)
            for key, subset in groups.items():
                _measure(report, module, metric, subset, dict(key), error)
    summary = dict(scope="replay", spec_version=SPEC_VERSION, batch_id=batch_id, revision=revision,
                   fixture_revision="50e98d1", modules=modules, tokenizer=tokenizer,
                   coverage=dict(coverage), skipped=skipped, case_count=len(cases),
                   failed_cases=sum(not row["passed"] for row in cases),
                   issue_counts=dict(Counter(i["code"] for i in report.issues)), metrics=report.metrics)
    return dict(summary=summary, cases=cases, issues=report.issues)


def render_replay(results):
    s = results["summary"]
    statuses = {"pass": "通过", "fail": "失败", "pending": "未完整执行"}
    lines = ["# SolarEvo 组件回放", "",
             f"批次 `{s['batch_id']}` · 代码版本 {s['revision']} · 测试桩来源 {s['fixture_revision']}",
             "", f"执行 {s['case_count']} 条观测，{s['failed_cases']} 条与预期不符。"
                 "本批使用固定脚本和受控数据，不衡量真实模型的科研能力。", "",
             "| 模块 | 检查项 | 结果 | 观测数 | 状态 |",
             "| --- | --- | ---: | ---: | --- |"]
    for row in s["metrics"]:
        if row["group"]:
            continue
        name, value = row["metric"], row["value"]
        text = "—" if value is None else str(value)
        if value is not None and row["unit"] == "ratio":
            text = f"{value:.2%}"
            if row["d"]:
                text += f"（{row['n']}/{row['d']}）"
            elif "raw_length" in row:
                text += f"（{row['raw_length']} → {row['sent_length']}）"
        lines.append(f"| {row['module']} | {LABELS[name]} | {text} | {row['cases']} | {statuses[row['status']]} |")
    for item in s["skipped"]:
        lines.append(f"| {item['module']} | {LABELS[item['metric']]} | — | 0 | {item['reason']} |")
    if "M02" in s["modules"]:
        lines += ["", "请求缩减率按总长度计算。通过表示请求和原始轨迹符合约束，不设节省比例门槛。"]
        if s["tokenizer"]:
            lines.append(f"使用本地分词器 {s['tokenizer']} 及其聊天模板。")
    lines += ["", "分组结果见 [summary.json](summary.json)，逐条预期与实测见 [cases.jsonl](cases.jsonl)。"]
    if results["issues"]:
        lines += ["", "## 异常与未完成项", ""]
        for issue in results["issues"]:
            item = issue.get("case") or issue.get("suite")
            message = issue["evidence"] or issue["actual"]
            lines.append(f"- {issue['module']} {item}（{statuses[issue['status']]}） {message}")
    return "\n".join(lines) + "\n"
