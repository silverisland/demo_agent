"""Batch orchestration. Core extraction is shared; no SolarEvo module is imported."""
from __future__ import annotations

from collections import Counter
from math import isclose

from . import SPEC_VERSION
from .core import Report, as_dict, finite, identifier
from .evidence.calibration import audit_calibration
from .evidence.sidecars import audit_checks, audit_credits
from .evidence.supplemental import audit_supplemental
from .evidence.verification import audit_evidence
from .training.exports import audit_exports
from .trajectory.behavior import audit_behavior
from .trajectory.grading import check_integrity, grade_task
from .trajectory.scoring import audit_scores
from .trajectory.traces import aggregate_calls, count_distinct_candidates, index_tasks


# Only declared facts may cross event namespaces. Free-form metadata (status,
# timestamps, errors, etc.) belongs to the individual event that supplied it.
_FACTS = frozenset("""
    code_digest config_digest base_code_digest files_before files_after failed_patch_turns
    diagnosis_enabled diagnosis_state diagnosis base_diagnosis target_slice threshold_pp
    l2_seed_metrics gain_to_beat first_delta_gain first_guarded confirmation_started confirmation_error
""".split())


def _same_fact(left, right):
    if finite(left) and finite(right):
        return isclose(left, right, rel_tol=1e-9, abs_tol=1e-12)
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_same_fact(left[k], right[k]) for k in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(_same_fact(x, y) for x, y in zip(left, right))
    return left == right


def _attach_event(t, u, event, report):
    at = event.get("_evidence")
    current = u["segment"].get("exp_id") or u["node"].get("exp_id")
    exp = event.get("exp_id", current)
    if "exp_id" in event and (not identifier(exp) or (exp != current and not any(
            c["ok"] and c["name"] == "apply_patch" and
            as_dict(as_dict(c["response"]).get("result")).get("exp_id") == exp for c in u["calls"]))):
        report.issue("M10", "UNMATCHED_EVENT", task=t, unit=u, evidence=at, status="pending")
        return
    for key in ("module", "event"):
        if key in event and not identifier(event[key]):
            report.issue("M10", "BAD_EVENT", task=t, unit=u, evidence=at, field=key)
            return
    scope = (event.get("exp_id"), event.get("module"), event.get("event"))
    u.setdefault("events", {}).setdefault(scope, []).append(event)
    # Earlier repair drafts have their own version. They cannot certify the scored version.
    facts = u.setdefault("facts_by_version", {}).setdefault(exp, {})
    for key, value in event["payload"].items():
        if key not in _FACTS:
            continue
        if key in facts and not _same_fact(facts[key][0], value):
            report.issue("M10", "CONFLICTING_EVENT", task=t, unit=u, evidence=at,
                         field=key, exp_id=exp, previous_evidence=facts[key][1],
                         event_module=scope[1], event=scope[2])
            t["conflict"] = True
            continue
        facts.setdefault(key, (value, at))
        if exp == current:
            u["extra"].setdefault(key, value)
            u.setdefault("event_evidence", {}).setdefault(key, []).append(at)
            if key in ("code_digest", "config_digest"):
                u[key] = identifier(value)


def _attach(tasks, events, labels, report):
    index = {t["task_id"]: t for t in tasks}
    units = {k: {u["key"]: u for u in t["units"]} for k, t in index.items()}
    case_labels = []
    for label in labels:
        if ("task_id" not in label and identifier(label.get("case_id"))
                and label.get("metric") in ("retrieval_hit_at_k", "symptom_hit_at_3")):
            case_labels.append(label)
            continue
        t = index.get(identifier(label.get("task_id")))
        if t is None:
            report.issue("M10", "UNKNOWN_LABEL_TASK", evidence=label.get("_evidence"))
        else:
            t["labels"].append(label)
    for event in events:
        t = index.get(identifier(event.get("task_id")))
        at = event.get("_evidence")
        if t is None or not isinstance(event.get("payload"), dict):
            report.issue("M10", "BAD_EVENT", evidence=at)
            continue
        field = "node_id" if t["run_kind"] == "tree" else "trial_index"
        key = event.get(field)
        u = units[t["task_id"]].get(key) if type(key) in (int, str) else None
        if not u:
            report.issue("M10", "UNMATCHED_EVENT", task=t, evidence=at, status="pending")
            continue
        _attach_event(t, u, event, report)
    return case_labels


def _episode(t):
    keys = ("task_id", "run_id", "run_kind", "status", "grade", "reason_codes", "pending_checks",
            "has_l1_repair", "details", "evidence")
    return {**{k: t[k] for k in keys}, "best_exp_id": t["raw"].get("best_exp_id"),
            "best_node_id": t["raw"].get("best_node_id")}


def _segment(t, u):
    row = {key: u.get(key) for key in ("source_status", "new_score", "marginal_gain",
           "confirmation_state", "confirmation_required", "confirmation_started",
           "seeds_used", "failed_patch_turns", "repair_passed", "evidence")}
    if u.get("events"):
        row["events"] = [dict(exp_id=exp, module=module, event=name, evidence=e.get("_evidence"))
                         for (exp, module, name), entries in u["events"].items() for e in entries]
    row.update(task_id=t["task_id"], exp_id=u["segment"].get("exp_id"),
               fold_reason=u["segment"].get("fold_reason"))
    row["node_id" if t["run_kind"] == "tree" else "trial_index"] = u["key"]
    row["calls"] = [{key: c[key] for key in ("turn", "index", "name", "id", "category", "error")}
                    for c in u["calls"]]
    return row


def evaluate(records, *, configs=None, events=(), labels=(), verdicts=None, products=None, calibration=None,
             checks=None, outcomes=None,
             options=None, batch_id="local", revision="unknown", debug=False, input_files=None):
    """Evaluate rows returned by core.rows. No subprocesses, network, writes or training."""
    products = products or {}
    report = Report("registered" if configs is not None else "observed_only", batch_id, revision)
    if calibration is not None:
        audit_calibration(calibration, report)
    if checks is not None:
        audit_checks(checks, report)
    tasks = index_tasks(records, configs, report) if records is not None else []
    good = [t for t in tasks if t["raw"]]
    case_labels = _attach(tasks, events, labels, report)
    if records is not None:
        aggregate_calls(good, report)
        audit_scores(tasks, report)
    for t in good:
        check_integrity(t, report)
    count_distinct_candidates((t for t in good if t["run_kind"] == "tree"), report)
    if records is not None:
        audit_behavior(good, report)
        audit_evidence(tasks, verdicts, report, case_labels=case_labels)
    elif case_labels:
        audit_supplemental([], report, case_labels=case_labels)
    if outcomes is not None:
        audit_credits(tasks, outcomes, report)
    for t in tasks:
        t["grade"] = grade_task(t, report)
    grades = Counter(t["grade"] for t in tasks)
    if configs is not None:
        task_refs = [t["evidence"] for t in tasks]
        for grade in ("A", "B", "C", "D", "E", "pending"):
            report.ratio("M10", "grade_share", grades[grade], len(tasks), group={"grade": grade},
                         evidence=task_refs)
        if verdicts is not None:
            report.ratio("M10", "golden_yield", grades["A"], len(tasks), source="retrain", evidence=task_refs)
            costs = [t["config"].get("total_cost") for t in tasks]
            cost = sum(costs) / grades["A"] if grades["A"] and all(
                finite(c) and c >= 0 for c in costs) else None
            report.value("M10", "cost_per_golden", cost, unit="cost", source="extra", evidence=task_refs)
    if products:
        audit_exports(good, products, options, report)
    files = input_files or {}
    checks_run = Counter(i["status"] for i in report.issues)
    summary = dict(batch_id=batch_id, revision=revision, spec_version=SPEC_VERSION,
                   scope=report.scope, counts=dict(report.counts), metrics=report.metrics,
                   exports=report.exports, issue_counts=dict(Counter(i["code"] for i in report.issues)),
                   issue_status_counts=dict(checks_run),
                   inputs=dict(trace=records is not None, manifest=configs is not None, l3=verdicts is not None,
                               calibration=calibration is not None, checks=checks is not None,
                               outcomes=outcomes is not None, files=files,
                               summaries="summaries" in files or any("summary" in t["config"] for t in tasks),
                               events=bool(events) or "events" in files, labels=bool(labels) or "labels" in files,
                               options=options is not None, calibration_config="config" in (calibration or {}),
                               products=list(products)))
    if configs is not None:
        summary["grades"] = {key: grades[key] for key in ("A", "B", "C", "D", "E", "pending")}
    results = {"summary": summary, "episodes": [_episode(t) for t in tasks], "issues": report.issues}
    if debug:
        results["segments"] = [_segment(t, u) for t in good for u in t["units"]]
    return results
