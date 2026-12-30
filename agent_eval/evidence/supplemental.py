"""Optional diagnostics, slice, retrieval and cost observations from sidecars."""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from statistics import mean

from ..core import as_dict, finite, identifier

HINTS = re.compile(r"<external_hints>\n(.+?)\n</external_hints>", re.DOTALL)
REGIMES = {"clear": "clear_sky", "ramp": "cloudy_ramp"}


def _nrmse(diagnosis, regime):
    summary = as_dict(as_dict(diagnosis).get("summary"))
    slices = as_dict(summary.get("regime_breakdown"))
    value = as_dict(slices.get(regime)).get("nrmse_pct")
    return value if finite(value) and 0 <= value < 1e100 else None


def _hint_coverage(unit):
    segment = unit["segment"]
    messages = segment.get("messages")
    items = as_dict(segment.get("external_hints_meta")).get("items")
    if not isinstance(messages, list) or len(messages) < 2 or not isinstance(items, list) or not items:
        return False
    prompt = as_dict(messages[1]).get("content")
    if not isinstance(prompt, str) or prompt.count("<external_hints>") != 1 or prompt.count("</external_hints>") != 1:
        return False
    match = HINTS.search(prompt)
    return bool(match and match[1].strip())


def _unit_metrics(task, unit, totals, report):
    cfg, extra = task["config"], unit["extra"]
    def refs(*keys):
        sources = unit.get("event_evidence", {})
        return [unit.get("evidence") or task.get("evidence")] + [r for k in keys for r in sources.get(k, [])]

    if unit["segment"] and (cfg.get("paper_kb") or cfg.get("hints_enabled") is True):
        covered = _hint_coverage(unit)
        meta = as_dict(unit["segment"].get("external_hints_meta"))
        source = identifier(meta.get("source")) or "unknown"
        trigger = identifier(meta.get("trigger")) or "unknown"
        totals["M05", "hint_coverage", ()].append((covered, refs()))
        group = (("source", source), ("trigger", trigger))
        totals["M05", "hint_coverage", group].append((covered, refs()))
    if not unit["new_score"]:
        return
    if cfg.get("diagnosis_enabled") is True or extra.get("diagnosis_enabled") is True:
        readings = {name: _nrmse(extra.get("diagnosis"), regime)
                    for name, regime in (("overall", "overall"), *REGIMES.items())}
        has_data = readings["overall"] is not None
        known = extra.get("diagnosis_state") in ("missing_table", "callback_failed", "invalid")
        state = "ok" if has_data and not known else extra.get("diagnosis_state") if known else "pending"
        totals["M03", "diagnosis_coverage", ()].append(
            (None if state == "pending" else state == "ok", refs("diagnosis_enabled", "diagnosis_state", "diagnosis")))
        task["details"].setdefault("M03", {}).setdefault("diagnoses", []).append(
            {"key": unit["key"], "diagnosis_state": state,
             **{name + "_nrmse_pct": value for name, value in readings.items()}})
        if state == "pending":
            report.issue("M03", "DIAGNOSIS_MISSING", task=task, unit=unit, status="pending")
    if unit["segment"].get("trial_kind") == "hpo":
        return
    if "target_slice" not in extra and cfg.get("slice_evaluation") is not True:
        return
    target = identifier(extra.get("target_slice"))
    regime = REGIMES.get(target, target)
    threshold = extra.get("threshold_pp", as_dict(cfg.get("slice_noise")).get(regime, .2))
    before = _nrmse(extra.get("base_diagnosis"), regime)
    after = _nrmse(extra.get("diagnosis"), regime)
    counter = totals["M04", "target_slice_win", ()]
    evidence = refs("diagnosis", "base_diagnosis", "threshold_pp", "target_slice")
    if (regime not in REGIMES.values() or unit["source_status"] != "pass"
            or before is None or after is None or not finite(threshold) or threshold < 0):
        counter.append((None, evidence))
        report.issue("M04", "SLICE_TARGET_MISSING" if regime not in REGIMES.values() else "SLICE_INPUT_MISSING",
                     task=task, unit=unit, status="pending")
        return
    delta = after - before
    counter.append((delta < -threshold, evidence))
    task["details"].setdefault("M04", {}).setdefault("slices", []).append(
        {"key": unit["key"], "target_slice": regime, "slice_delta_pp": delta, "threshold_pp": threshold})


def _label_metrics(task, rows, totals, report):
    """One independent judgment per case. Conflicting rows remain pending."""
    by_case = defaultdict(list)
    for label in rows:
        label = as_dict(label)
        metric = label.get("metric")
        if metric not in ("symptom_hit_at_3", "retrieval_hit_at_k"):
            continue
        case_id = identifier(label.get("case_id")) or (task and task["task_id"])
        by_case[metric, case_id].append(label)
    for (metric, case_id), labels in by_case.items():
        module = "M04" if metric == "symptom_hit_at_3" else "M05"
        judgments = []
        refs = [r.get("_evidence") or r.get("evidence") for r in labels]
        config = task["config"] if task else {}
        reason = "LABEL_UNRESOLVED"
        for label in labels:
            limit = config.get("per_request", label.get("per_request", 2))
            k = 3 if module == "M04" else label.get("k", limit)
            expected, actual = label.get("expected_ids"), label.get("returned_ids")
            if type(k) is not int or k < 1:
                break
            if module == "M05" and (type(limit) is not int or k > limit
                                    or label.get("per_request", limit) != limit):
                reason = "RETRIEVAL_LIMIT_MISMATCH"
                break
            if expected is None and actual is None and type(label.get("passed")) is bool:
                judgments.append((k, False, label["passed"]))
            elif (isinstance(expected, list) and isinstance(actual, list)
                  and all(identifier(x) for x in expected + actual)):
                hit = bool(set(expected).intersection(actual[:k])) if expected else bool(actual[:k])
                judgments.append((k, not expected, hit))
            else:
                break
        if len(judgments) != len(labels) or len(set(judgments)) != 1:
            report.issue(module, reason, task=task, case_id=case_id, metric=metric, status="pending",
                         evidence=next((r for r in refs if identifier(r)), None))
            totals[module, metric, ()].append((None, refs))
            continue
        k, control, hit = judgments[0]
        if control:
            report.counts[f"{module}_negative_controls"] += 1
            report.counts[f"{module}_false_positives"] += int(hit)
        else:
            totals[module, metric, ()].append((hit, refs))
            if module == "M05":
                totals[module, metric, (("k", k),)].append((hit, refs))


def _auc_at_5(task):
    """Replay the cumulative budget on single-chain calls, including charged failures."""
    if not task["raw"] or task.get("conflict") or task.get("status") in ("failed", "interrupted"):
        return None
    best, curve, observed = 0.0, [], False
    for unit in task["units"]:
        for call in unit.get("calls", ()):
            reply = call.get("response") or {}
            used = as_dict(reply.get("trajectory_budget")).get("used_trials")
            args = call.get("args") or {}
            attempt = call["name"] == "verify_and_run" and args.get("mode") in ("l2", "l2_hpo")
            if type(used) is not int:
                if attempt or call["category"] == "unpaired":
                    return None
                continue
            observed = True
            if used < len(curve):
                return None
            if attempt and call["ok"] and unit.get("new_score"):
                if used == len(curve) or unit["source_status"] != "pass":
                    return None
                # A multi-credit HPO run only yields a result at its last credit.
                curve.extend([best] * (min(5, used - 1) - len(curve)))
                gain, delta = unit["gain"], unit["significance_delta"]
                if not finite(delta):
                    return None
                confirmed = unit["score_result"].get("confirmed_multi_seed",
                                                     unit["segment"].get("confirmed_multi_seed"))
                state = unit["confirmation_state"]
                if unit.get("confirmation_required") and state == "unknown":
                    return None
                missed = state == "not_triggered" and unit.get("confirmation_required")
                if (gain > delta and not unit["guarded"] and confirmed is not False
                        and state not in ("error", "refuted") and not missed):
                    best = max(gain, best)
            curve.extend([best] * (min(5, used) - len(curve)))
            if len(curve) == 5:
                return mean(curve)
    if observed and task["raw"].get("termination_reason") in ("finish", "trial_budget_exhausted"):
        return mean(curve + [best] * (5 - len(curve)))
    return None


def audit_supplemental(tasks, report, *, case_labels=()):
    totals = defaultdict(list)
    _label_metrics(None, case_labels, totals, report)
    for task in tasks:
        for unit in task["units"]:
            _unit_metrics(task, unit, totals, report)
        _label_metrics(task, task.get("labels", []), totals, report)
    for (module, name, group), entries in totals.items():
        counts = Counter(result for result, _ in entries)
        pending = counts[None]
        d = counts[True] + counts[False]
        if name == "diagnosis_coverage" and d:
            d += pending
        source = "label" if name in ("symptom_hit_at_3", "retrieval_hit_at_k") else "extra"
        report.ratio(module, name, counts[True], d, group=dict(group), pending=pending, source=source,
                     evidence=[ref for _, refs in entries for ref in refs])
    if report.scope == "registered" and any("gpu_seconds" in t["config"] for t in tasks):
        costs = [t["config"].get("gpu_seconds") for t in tasks]
        known = [x for x in costs if finite(x) and 0 <= x < 1e100]
        pending = len(tasks) - len(known)
        report.value("E2E", "gpu_seconds_per_task", None if pending else mean(known),
                     unit="seconds", pending=pending, source="extra", evidence=[t.get("evidence") for t in tasks])
    eligible = [t for t in tasks if t.get("run_kind") == "episode"]
    if eligible:
        values = []
        for task in eligible:
            auc = _auc_at_5(task)
            task["details"].setdefault("E2E", {})["auc_at_5"] = auc
            if auc is not None:
                values.append(auc)
        report.value("E2E", "auc_at_5", mean(values) if values else None, unit="ratio",
                     pending=len(eligible) - len(values), evidence=[t.get("evidence") for t in eligible])
