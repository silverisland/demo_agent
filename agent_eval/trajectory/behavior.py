"""Read-only M02/M06/M10 behavior checks over normalized calls, never executable trace data."""
from __future__ import annotations

import ast
import json
from collections import Counter, defaultdict
from pathlib import PurePosixPath

from ..core import as_dict as _object, finite as _finite, obj

_L1_FAILURES = ("AST_SYNTAX_ERROR", "L1_CONTRACT_FAILED")


def _text(x):
    return x.strip() if isinstance(x, str) else ""


def _result(call):
    return _object(_object(call.get("response")).get("result"))


def _args(call):
    return _object(call.get("args"))


def _target(call):
    args = _args(call)
    name = call["name"]
    if name in ("read_code", "apply_patch"):
        path = _text(args.get("path" if name == "read_code" else "file_path"))
        return str(PurePosixPath(path)) if path else ""
    return _text(args.get("target_exp_id" if name == "rollback_or_finish" else "exp_id"))


def _matches(failure, call):
    if not call["ok"] or failure["name"] != call["name"]:
        return False
    a, b = _args(failure), _args(call)
    target, other = _target(failure), _target(call)
    tool = call["name"]
    if tool in ("read_code", "apply_patch"):
        if not target or not other:
            return False
        # Accept a corrected path only with an unambiguous tool-provided mapping.
        hints = _object(_object(failure.get("response")).get("error")).get("did_you_mean")
        if target != other and hints != [other]:
            return False
        if tool == "apply_patch":
            intent = _text(a.get("hypothesis"))
            return not intent or intent == _text(b.get("hypothesis"))
        ranges = [p.get(k) for p in (a, b) for k in ("start_line", "end_line")]
        if all(type(x) is int for x in ranges) and 0 < ranges[0] <= ranges[1]:
            return ranges[0] <= ranges[3] and ranges[2] <= ranges[1]
        return True
    if tool == "get_diagnosis":
        return target == other and a.get("section", "summary") == b.get("section", "summary")
    if a.get("mode") != b.get("mode"):
        return False
    if tool == "verify_and_run":
        if failure["error"] == "STALE_WORKSPACE":
            return True  # correcting the argument in the same workspace
        return target == other
    return tool == "rollback_or_finish" and bool(target) and target == other


def _recoveries(unit, children):
    """A retry chain counts once; only the two state errors may cross a fold."""
    records = []
    active = {}
    for call in unit["calls"]:
        if call["category"] in ("unpaired", "skipped"):
            continue
        if call["ok"]:
            for key, (failure, row) in list(active.items()):
                if failure["error"] == "ALREADY_SCORED":
                    restored = (unit["new_score"] and call["name"] == "verify_and_run"
                                and _args(call).get("mode") in ("l2", "l2_hpo"))
                elif failure["error"] in _L1_FAILURES:
                    restored = unit["repair_passed"] and call["evidence"] == unit["repair_at"]
                else:
                    restored = _matches(failure, call)
                if restored:
                    row.update(recovered_at=call["evidence"], status="pass")
                    del active[key]
            continue
        code = _text(call["error"]) or "UNKNOWN"
        args = _args(call)
        intent = tuple(_text(args.get(k)) for k in ("mode", "section", "hypothesis"))
        key = call["name"], code, _target(call), intent
        if key in active:
            continue
        known = bool(args) and (call["name"] not in ("read_code", "apply_patch") or bool(_target(call)))
        row = dict(tool=call["name"], error_code=code, first_error_at=call["evidence"],
                   recovered_at=None, status="fail" if known else "pending")
        active[key] = (call, row)
        records.append(row)
    for failure, row in active.values():
        code = failure["error"]
        if code == "ALREADY_SCORED":
            hit = next((child["evidence"] for child in children if child["new_score"]), None)
        elif code == "STALE_WORKSPACE" and _target(failure):
            target = _target(failure)
            rolled_back = any(c["name"] == "rollback_or_finish" and c["ok"]
                              and _result(c).get("restored_exp_id") == target for c in unit["calls"])
            hit = next((c["evidence"] for child in children if rolled_back for c in child["calls"]
                        if c["name"] == "verify_and_run" and c["ok"]
                        and _args(c).get("mode") == _args(failure).get("mode")
                        and (_target(c) or _result(c).get("exp_id")) == target), None)
        else:
            continue
        if hit:
            row.update(recovered_at=hit, status="pass")
    return records


def _snapshot(extra):
    """Only inline source snapshots are parsed. Never open paths from a log."""
    before, after = _object(extra.get("files_before")), _object(extra.get("files_after"))
    if not before or not after:
        return "missing"
    changed = False
    for path in before.keys() | after.keys():
        if path in before and before[path] == after.get(path):
            continue
        if not isinstance(path, str) or not path.endswith(".py"):
            return "non_python"
        shapes = []
        for files in (before, after):
            if path not in files:
                shapes.append(None)
                continue
            source = files[path]
            if not isinstance(source, str) or len(source) > 1_000_000:
                return "unreadable"
            try:
                shapes.append(ast.dump(ast.parse(source)))
            except (SyntaxError, ValueError, RecursionError, OverflowError, UnicodeError):
                return "unreadable"
        changed |= shapes[0] != shapes[1]
    return "changed" if changed else "same"


def _validation(unit):
    """Track the version actually checked, not just the segment's final exp_id."""
    extra = unit["extra"]
    current = _text(unit["segment"].get("parent_exp_id")) or _text(unit["node"].get("parent_exp_id"))
    first, repair, writes = None, None, []
    pending_turns, failed, ambiguous = set(), set(), set()
    attempted = rejected = broken_chain = False
    first_accepted = first_pass = False
    for c in unit["calls"]:
        result, args = _result(c), _args(c)
        exp = _text(result.get("exp_id"))
        if c["name"] == "apply_patch":
            if not attempted:
                first_accepted = bool(c["ok"] and exp)
            attempted = True
            if not c["ok"] or not exp:
                rejected = True
                continue
            parent = _text(result.get("parent_exp_id"))
            if not parent or exp == parent or (current and current != parent):
                broken_chain = True
            writes.append(c)
            pending_turns.add(c["turn"])
            current = exp
        elif c["name"] == "rollback_or_finish" and c["ok"]:
            break
        elif c["name"] == "verify_and_run" and args.get("mode") == "l1":
            passed = (c["ok"] and result.get("l1_passed") is True and result.get("mode") == "l1"
                      and bool(exp) and (not _target(c) or exp == _target(c)))
            if not passed and c["error"] not in _L1_FAILURES:
                continue
            checked = exp or _target(c) or current
            if first is None:
                first = dict(exp_id=checked or None, passed=passed, at=c["evidence"])
                first_pass = bool(passed and pending_turns and checked == current and not rejected
                                  and not broken_chain)
            if not checked or checked != current or broken_chain:
                continue
            if not passed:
                if len(pending_turns) == 1:
                    failed.update(pending_turns)
                else:
                    ambiguous.update(pending_turns)
            elif not first["passed"] and first["exp_id"] and pending_turns and checked != first["exp_id"]:
                repair = repair or dict(exp_id=checked, at=c["evidence"])
            pending_turns.clear()

    base, digest = _text(extra.get("base_code_digest")), _text(extra.get("code_digest"))
    shape = _snapshot(extra) if writes else "skipped"
    revert = bool(base and digest and base == digest) or (
        shape == "same" and extra["files_before"] == extra["files_after"])
    unit["repair_passed"] = bool(repair and not revert)
    unit["repair_at"] = repair["at"] if unit["repair_passed"] else None
    explicit = extra.get("failed_patch_turns")
    if isinstance(explicit, list):
        failed.update(c["turn"] for c in writes if c["turn"] in explicit)
    unit["failed_patch_turns"] = sorted(failed)
    unit["ambiguous_patch_turns"] = sorted(ambiguous - failed)
    return dict(key=unit["key"], attempted=attempted, first_patch_accepted=first_accepted,
                writes=[dict(at=c["evidence"], exp_id=_result(c).get("exp_id")) for c in writes],
                first_l1=first, first_pass=first_pass, repair=repair, repair_passed=unit["repair_passed"],
                failed_patch_turns=unit["failed_patch_turns"], ambiguous_patch_turns=unit["ambiguous_patch_turns"],
                revert_only=revert, snapshot=shape), writes


def _messages(unit):
    messages = unit["segment"].get("messages")
    return messages if isinstance(messages, list) else []


def _prompt(unit):
    messages = _messages(unit)
    return _text(_object(messages[1]).get("content")) if len(messages) > 1 else ""


def _diagnosis(unit):
    prompt = _prompt(unit)
    header = "Baseline diagnosis (exp_0):\n"
    source = None
    if prompt.startswith(header) and obj(prompt[len(header):].split("\n", 1)[0]):
        source = dict(exp_id="exp_0", at=unit["evidence"], origin="prompt")
    for c in unit["calls"]:
        if c["name"] == "apply_patch" and c["ok"]:
            break
        if c["name"] == "get_diagnosis" and c["ok"]:
            result = _result(c)
            exp = _text(result.get("exp_id"))
            if exp and result.get("diagnosis") and (_target(c) or exp) == exp:
                source = dict(exp_id=exp, at=c["evidence"], origin="tool")
    return source


def _shows_score(unit, exp, score):
    """Look inside the lineage table, not arbitrary model text mentioning this id."""
    if not exp or not _finite(score):
        return False
    for block in _prompt(unit).split("\n\n"):
        if not block.startswith("Lineage table"):
            continue
        lines = block.splitlines()
        if len(lines) < 3:
            continue
        header = [x.strip() for x in lines[1].split("|")]
        if "delta_gain" not in header:
            continue
        i = header.index("delta_gain")
        for row in lines[2:]:
            cells = [x.strip() for x in row.split("|")]
            if i < len(cells) and cells[0] == exp and cells[i].split(" ")[0] == f"{score:+.4f}":
                return True
    return False


def _decision(unit, children):
    decisions = []
    opportunity = "no_opportunity"
    exp = _text(unit["segment"].get("exp_id"))
    for child in children:
        messages = _messages(child)
        if not any(_object(m).get("role") == "assistant" for m in messages):
            if not child["segment"] and not child["node"].get("error") and opportunity != "yes":
                opportunity = "unknown"
            continue
        if not _shows_score(child, exp, unit["segment"].get("delta_gain")):
            if opportunity != "yes":
                opportunity = "unknown"
            continue
        opportunity = "yes"
        for c in child["calls"]:
            if not c["ok"]:
                continue
            result, args = _result(c), _args(c)
            if c["name"] == "rollback_or_finish":
                mode = args.get("mode")
                field = "best_exp_id" if mode == "finish" else "restored_exp_id"
                if (mode in ("rollback", "finish") and _text(args.get("summary"))
                        and _target(c) and result.get(field) == _target(c)):
                    decisions.append(dict(key=child["key"], action=mode, target=_target(c), at=c["evidence"]))
                    break
            elif (c["name"] == "apply_patch" and _text(args.get("hypothesis"))
                  and result.get("parent_exp_id") == exp and _text(result.get("exp_id"))):
                decisions.append(dict(key=child["key"], action="apply_patch",
                                      target=result["exp_id"], at=c["evidence"]))
                break
    return opportunity, decisions


def _label(task, unit, metric, unique, decision=None, branch=False):
    """A label may only identify one experiment and, for closure, one decision path."""
    key = "node_id" if task["run_kind"] == "tree" else "trial_index"
    verdicts = set()
    for label in task.get("labels", []):
        if not isinstance(label, dict) or label.get("metric") != metric:
            continue
        if label.get("task_id", task["task_id"]) != task["task_id"]:
            continue
        if "exp_id" in label and label["exp_id"] != unit["segment"].get("exp_id"):
            continue
        if key in label and label[key] != unit["key"]:
            continue
        if key not in label and not unique:
            continue
        if decision is not None:
            ref = label.get("decision_" + key)
            if (branch or ref is not None) and ref != decision:
                continue
        if type(label.get("passed")) is bool and label.get("evidence"):
            verdicts.add(label["passed"])
            unit.setdefault("label_evidence", {}).setdefault(metric, []).append(
                label.get("_evidence") or label["evidence"])
    return next(iter(verdicts)) if len(verdicts) == 1 else None


def _arch(unit):
    return unit.get("kind", unit["segment"].get("trial_kind", "arch")) == "arch"


def _delivered_scores(task):
    """Single-chain rollbacks leave discarded experiments in the chronology."""
    if task["run_kind"] == "tree" or "delivery_unit" not in task:
        return set(task.get("delivery_path", ()))
    by_key = {u["key"]: u for u in task["units"]}
    cursor = task["delivery_unit"]
    delivered = set()
    while cursor and cursor["key"] not in delivered:
        delivered.add(cursor["key"])
        cursor = by_key.get(cursor.get("ancestor_key"))
    return delivered


def _research(task, unit, writes, children, unique, delivered):
    scored = (unit["new_score"] and unit["source_status"] == "pass" and _arch(unit)
              and bool(writes) and _result(writes[-1]).get("exp_id") == unit["segment"].get("exp_id"))
    diagnosis = _diagnosis(unit)
    hypothesis = bool(writes) and all(_text(_args(c).get("hypothesis")) for c in writes)
    opportunity, decisions = _decision(unit, children) if scored else ("skipped", [])
    stages = dict(diagnosis=bool(diagnosis), hypothesis=hypothesis, verification=scored, decision=bool(decisions))
    missing = [k for k, ok in stages.items() if not ok]
    match = _label(task, unit, "hypothesis_match", unique)
    unit["hypothesis_match"] = match
    verdicts = []
    for decision in decisions:
        label = _label(task, unit, "research_closure", unique, decision["key"], len(decisions) > 1)
        if label is not None:
            closed = label and not missing and match
            verdicts.append(closed)
            if (closed and unit["key"] in delivered
                    and (task["run_kind"] == "episode" or decision["key"] in delivered)):
                task["closure_on_delivery"] = True
    if not decisions and _label(task, unit, "research_closure", unique) is not None:
        verdicts.append(False)
    closure = True if True in verdicts else False if False in verdicts else None
    return dict(key=unit["key"], diagnosis=diagnosis, missing=missing, scored=scored,
                opportunity=opportunity, decisions=decisions, hypothesis_match=match,
                research_closure=closure)


def _repeat_counts(unit, compacted):
    seen = set()
    repeated = total = rereads = 0
    # A model sees the previous two successful reads at the start of each turn.
    reads, read_positions = 0, {}
    turn, before = None, 0
    for c in unit["calls"]:
        if turn != c["turn"]:
            turn, before = c["turn"], reads
        if c["category"] in ("unpaired", "skipped") or not isinstance(c["args"], dict):
            continue
        key = c["name"], json.dumps(c["args"], sort_keys=True, separators=(",", ":"))
        total += 1
        repeated += key in seen
        seen.add(key)
        if compacted and c["name"] == "read_code":
            if key in read_positions and read_positions[key] <= before - 2:
                rereads += 1
            if c["ok"]:
                reads += 1
                read_positions[key] = reads
        if c["ok"] and (c["name"] == "apply_patch" or _args(c).get("mode") in ("rollback", "l2", "l2_hpo")):
            seen.clear()
            read_positions.clear()
    return repeated, total, rereads


def _diversity(task, children):
    # Each candidate is distinct within the lineage of its true parent only.
    candidates, paths, leaves = set(), {}, []
    counts = Counter()
    for unit in task["units"]:
        segment, node, extra = unit["segment"], unit["node"], unit["extra"]
        if unit["new_score"]:
            parent = unit["parent"] if task["run_kind"] == "tree" else _text(segment.get("parent_exp_id"))
            code, config = _text(extra.get("code_digest")), _text(extra.get("config_digest"))
            if code and config and (parent or task["run_kind"] == "tree"):
                key = parent, code, config
                counts["duplicates"] += key in candidates
                counts["comparable"] += 1
                candidates.add(key)
            else:
                counts["missing_digest"] += 1
        if task["run_kind"] != "tree":
            continue
        path = paths.get(unit["parent"], ())
        kind = _text(segment.get("trial_kind"))
        action = (kind, _text(segment.get("action_type")), _text(segment.get("target_region")))
        if kind == "hpo":
            action = ("hpo",)
        if (not segment or node.get("error") or segment.get("fold_reason") == "not_selected"
                or segment.get("failure_tag") == "BUDGET_EXHAUSTED"):
            counts["excluded"] += 1
            path = None
        elif not all(action):
            counts["unlabelled"] += 1
            path = None
        paths[unit["key"]] = path + (action,) if path is not None else None
        if unit["new_score"] and not children.get(unit["key"]) and paths[unit["key"]]:
            leaves.append(paths[unit["key"]])
    counts.update(leaves=len(leaves), paths=len(set(leaves)))
    return counts


def audit_behavior(tasks, report):
    """Enrich units for grading and export audits, and emit denominator-preserving metrics."""
    totals, by_error, by_confirmation = Counter(), defaultdict(Counter), defaultdict(Counter)
    refs = defaultdict(list)
    for task in tasks:
        task["has_l1_repair"] = task["closure_on_delivery"] = False
        children = defaultdict(list)
        attempts = []
        for unit in task["units"]:
            children[unit["parent"]].append(unit)
            if any(c["name"] == "apply_patch" for c in unit["calls"]):
                attempts.append(unit["key"])
        recovery, checks, research = [], [], []
        delivered = _delivered_scores(task)
        for u in task["units"]:
            detail, writes = _validation(u)
            if detail["attempted"] or detail["first_l1"]:
                checks.append(detail)
            if detail["attempted"]:
                refs["attempts"].append(u["evidence"])
                totals["attempts"] += 1
                totals["passed"] += detail["first_pass"]
                if writes:
                    refs["snapshots"].append(u["evidence"])
                    for field in ("files_before", "files_after"):
                        refs["snapshots"].extend(u.get("event_evidence", {}).get(field, []))
                    shape = detail["snapshot"]
                    totals[shape] += 1
                    totals["snapshots"] += 1
                row = _research(task, u, writes, children[u["key"]], len(attempts) == 1, delivered)
                research.append(row)
                refs[row["opportunity"]].append(u["evidence"])
                for metric in ("hypothesis_match", "research_closure"):
                    refs[metric].extend(u.get("label_evidence", {}).get(metric, []))
                totals["evidence"] += not row["missing"]
                totals[row["opportunity"]] += 1
                totals["decided"] += bool(row["decisions"])
                if row["hypothesis_match"] is not None:
                    totals["match_judged"] += 1
                    totals["match_passed"] += row["hypothesis_match"]
            first = detail["first_l1"]
            if first and not first["passed"]:
                refs["failed_l1"].append(u["evidence"])
                totals["failed_l1"] += 1
                totals["repaired"] += u["repair_passed"]
                task["has_l1_repair"] |= u["repair_passed"]
            if u["new_score"]:
                refs["candidates"].append(u["evidence"])
                for field in ("code_digest", "config_digest"):
                    refs["candidates"].extend(u.get("event_evidence", {}).get(field, []))
            if u["new_score"] and _arch(u):
                refs["score", u["confirmation_state"]].append(u["evidence"])
                refs["score", None].append(u["evidence"])
                threshold = u.get("significance_delta", task["config"].get(
                    "significance_delta", task["raw"].get("significance_delta")))
                gain = u["marginal_gain"]
                group = by_confirmation[u["confirmation_state"]]
                if (u["source_status"] == "pass" and _finite(gain)
                        and _finite(threshold) and type(u["guarded"]) is bool):
                    group["n"] += gain > threshold and not u["guarded"]
                    group["d"] += 1
                else:
                    group["pending"] += 1
            recovery.extend(_recoveries(u, children[u["key"]]))
            n, d, rereads = _repeat_counts(u, task["raw"].get("compact_tool_history") is True)
            if d:
                refs["repeats"].append(u["evidence"])
            if rereads:
                refs["rereads"].append(u["evidence"])
            totals["repeats"] += n
            totals["eligible_calls"] += d
            totals["compacted_rereads"] += rereads
        for row in recovery:
            by_error[row["error_code"]][row["status"]] += 1
            for code in (row["error_code"], None):
                refs["recovery", code].append(row["first_error_at"])
        if attempts:
            verdicts = [r["research_closure"] for r in research]
            totals["research_tasks"] += 1
            totals["closure_judged"] += True in verdicts or all(v is False for v in verdicts)
            totals["closure_passed"] += True in verdicts
        diversity = _diversity(task, children)
        totals.update(diversity)
        if diversity["leaves"] >= 2:
            refs["paths"].append(task.get("evidence"))
            totals["comparable_paths"] += diversity["leaves"]
            totals["distinct_paths"] += diversity["paths"]
        task["details"].setdefault("M02", {})["recoveries"] = recovery
        task["details"].setdefault("M06", {})["checks"] = checks
        task["details"].setdefault("M10", {}).update(research=research, diversity=dict(diversity))

    all_faults = sum(by_error.values(), Counter())
    for code, counts in [(None, all_faults), *sorted(by_error.items())]:
        report.ratio("M02", "recovery_rate", counts["pass"], sum(counts.values()),
                     pending=counts["pending"], group={"error_code": code} if code else None,
                     evidence=refs["recovery", code])
    report.ratio("M06", "code_pass_at_1", totals["passed"], totals["attempts"], evidence=refs["attempts"])
    report.ratio("M06", "repair_rate", totals["repaired"], totals["failed_l1"], evidence=refs["failed_l1"])
    report.ratio("M10", "evidence_complete", totals["evidence"], totals["attempts"], evidence=refs["attempts"])
    report.ratio("M10", "decision_rate", totals["decided"], totals["yes"], pending=totals["unknown"],
                 evidence=refs["yes"] + refs["unknown"])
    report.value("M10", "no_opportunity", totals["no_opportunity"], evidence=refs["no_opportunity"])
    shapes = totals["changed"] + totals["same"]
    report.ratio("M10", "nontrivial_arch_rate", totals["changed"], shapes,
                 pending=totals["snapshots"] - shapes, source="extra", evidence=refs["snapshots"])
    all_scores = sum(by_confirmation.values(), Counter())
    for state, counts in [(None, all_scores), *sorted(by_confirmation.items())]:
        report.ratio("M10", "arch_positive_rate", counts["n"], counts["d"], pending=counts["pending"],
                     group={"confirmation_state": state} if state else None, evidence=refs["score", state])
    report.ratio("M10", "hypothesis_match", totals["match_passed"], totals["match_judged"],
                 pending=totals["attempts"] - totals["match_judged"], source="label",
                 evidence=refs["hypothesis_match"] + refs["attempts"])
    report.ratio("M10", "research_closure", totals["closure_passed"], totals["closure_judged"],
                 pending=totals["research_tasks"] - totals["closure_judged"], source="label",
                 evidence=refs["research_closure"] + refs["attempts"])
    report.ratio("M10", "repeated_call_rate", totals["repeats"], totals["eligible_calls"], evidence=refs["repeats"])
    report.value("M10", "compacted_rereads", totals["compacted_rereads"], evidence=refs["rereads"])
    report.ratio("M10", "duplicate_candidate_rate", totals["duplicates"], totals["comparable"],
                 pending=totals["missing_digest"], source="extra", evidence=refs["candidates"])
    report.ratio("M10", "path_diversity", totals["distinct_paths"], totals["comparable_paths"],
                 evidence=refs["paths"])
