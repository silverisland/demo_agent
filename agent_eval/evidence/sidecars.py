"""Audit pre-existing check-env stdout and the current batch's paper outcome delta."""
from __future__ import annotations

from collections import Counter, defaultdict

from ..core import as_dict, finite, identifier


def audit_checks(lines, report):
    counts = Counter()
    refs = []
    for number, line in enumerate(lines, 1):
        fields = line.split(maxsplit=2)
        if len(fields) < 2 or fields[0] not in ("OK", "PASS", "FAIL", "WARN", "SKIP"):
            continue
        status, name = fields[:2]
        counts[status] += 1
        refs.append(f"check-env:{number}")
        if status in ("FAIL", "WARN"):
            report.issue("M01", "ENV_" + status, status="fail" if status == "FAIL" else "info",
                         actual=name, evidence=f"check-env:{number}")
    report.value("M01", "environment_failures", counts["FAIL"] if counts else None,
                 pending=int(not counts), evidence=refs)
    report.counts.update({"environment_" + k.lower(): n for k, n in counts.items()})


def _expected(t):
    cfg, raw = t["config"], t["raw"]
    split = identifier(raw.get("split_group")) or identifier(cfg.get("split_group"))
    if not raw or not split or t.get("conflict"):
        return None
    if split not in ("train", "held_in") or raw.get("mode") == "inference_funnel":
        return []
    if "paper_outcomes" not in cfg:
        return None
    if cfg["paper_outcomes"] != "write":
        return []
    shown, expected = {}, []
    for u in t["units"]:
        if t["run_kind"] == "tree" and u["key"] not in t["delivery_path"]:
            continue
        segment = u["segment"]
        exp = identifier(segment.get("exp_id"))
        meta = as_dict(segment.get("external_hints_meta"))
        if exp and meta:
            shown.setdefault(exp, meta)
        if not u["new_score"] or u["kind"] == "hpo":
            continue
        hints = shown.get(exp, {})
        if hints.get("source") != "pasa":
            continue
        if u["source_status"] != "pass" or not finite(u.get("significance_delta")):
            return None
        items = hints.get("items")
        if not isinstance(items, list):
            return None
        ids = [str(item["id"]) for item in items if as_dict(item).get("id")]
        gain = u["marginal_gain"] if abs(u["marginal_gain"]) > u["significance_delta"] else 0.0
        for paper in ids:
            expected.append(((exp, paper, split), round(gain / len(ids), 6)))
    return expected


def audit_credits(tasks, outcomes, report):
    by_run = defaultdict(list)
    for row in outcomes:
        by_run[identifier(row.get("episode_id"))].append(row)
    runs = Counter(t["run_id"] for t in tasks)
    totals = Counter()
    for task in tasks:
        run = task["run_id"]
        expected = _expected(task)
        if expected is None or runs[run] != 1 or not run:
            report.issue("M05", "CREDITS_UNVERIFIED", task=task, status="pending")
            totals["pending"] += 1
            continue
        want = defaultdict(Counter)
        got = defaultdict(Counter)
        for key, gain in expected:
            want[key][gain] += 1
        for row in by_run.get(run, []):
            key = tuple(identifier(row.get(k)) for k in ("exp_id", "paper_id", "split_group"))
            gain = row.get("delta_gain")
            got[key][gain if finite(gain) else None] += 1
        counts = Counter(missing=0, extra=0, wrong=0)
        for key in sorted(want.keys() | got.keys(), key=str):
            minus = sum((want[key] - got[key]).values())
            plus = sum((got[key] - want[key]).values())
            if not (minus or plus):
                continue
            wrong = min(minus, plus)
            counts.update(wrong=wrong, missing=minus - wrong, extra=plus - wrong)
            report.issue("M05", "CREDIT_MISMATCH", task=task, expected=list(want[key].elements()),
                         actual=list(got[key].elements()), credit_key=key)
        totals.update(counts)
        task["details"].setdefault("M05", {})["credits"] = dict(counts)
    for run, rows in by_run.items():
        if not run or run not in runs:
            report.issue("M05", "UNMATCHED_CREDITS", actual=len(rows), evidence=rows[0].get("_evidence"))
            totals["extra"] += len(rows)
    diff = sum(totals[k] for k in ("missing", "extra", "wrong"))
    report.value("M05", "credit_mismatches", None if not diff and totals["pending"] else diff,
                 pending=totals["pending"], source="extra", evidence=[t.get("evidence") for t in tasks]
                 + [r.get("_evidence") for items in by_run.values() for r in items])
