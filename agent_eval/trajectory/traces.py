"""Build an independent task, trial and request index from episode/tree JSONL."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict

from ..core import as_dict, identifier, obj

SCHEMAS = {"solarevo-trace/1": "episode", "solarevo-tree/1": "tree"}
RUN_FIELDS = {"episode": "episode_id", "tree": "tree_id"}
CATEGORIES = ("success", "format", "skipped", "failed", "unpaired")


def identity(record):
    kind = SCHEMAS.get(identifier(record.get("trace_schema_version")))
    if not kind:
        return None
    name = identifier(record.get(RUN_FIELDS[kind]))
    return (kind, name) if name else None


def _valid_segment(segment):
    if not isinstance(segment, dict) or not identifier(segment.get("fold_reason")):
        return False
    messages = segment.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        return False
    if any(not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant", "tool")
           for m in messages):
        return False
    if [m["role"] for m in messages[:2]] != ["system", "user"]:
        return False
    if not all(isinstance(m.get("content"), str) for m in messages[:2]):
        return False
    for m in messages:
        if "tool_calls" in m and not isinstance(m["tool_calls"], list):
            return False
    return all(k not in segment or identifier(segment[k]) for k in ("exp_id", "parent_exp_id"))


def _unit(task, key, parent, node, segment):
    label = "node" if node else "trial"
    return dict(key=key, parent=parent, node=node, segment=segment, calls=[], extra={},
                evidence=f"{task['evidence']}#{label}={key}", failed_patch_turns=[],
                source_status="skipped", confirmation_state="unknown", score_result={},
                new_score=False, marginal_gain=None, guarded=False, repair_passed=False)


def build_units(task):
    record = task["raw"]
    if task["run_kind"] == "episode":
        segments = record.get("segments")
        if not isinstance(segments, list):
            return "BAD_RECORD"
        for i, segment in enumerate(segments, 1):
            if not _valid_segment(segment):
                return "BAD_SEGMENT"
            index = segment.get("trial_index")
            if type(index) is not int or i != index:
                return "BROKEN_LINEAGE"
            task["units"].append(_unit(task, i, i - 1 or None, {}, segment))
        return None
    root = identifier(record.get("root_node_id", "root"))
    nodes = record.get("nodes")
    if (not root or not isinstance(nodes, list) or
            record.get("mode") not in ("rollout_tree", "inference_funnel")):
        return "BAD_RECORD"
    if any(not isinstance(n, dict) or type(n.get("depth")) is not int for n in nodes):
        return "BAD_RECORD"
    depths = {root: 0}
    for node in sorted(nodes, key=lambda n: n["depth"]):
        key, parent = identifier(node.get("node_id")), identifier(node.get("parent_node_id"))
        if not key or key in depths or parent not in depths or depths[parent] + 1 != node["depth"]:
            return "BROKEN_LINEAGE"
        depths[key] = node["depth"]
        if "segment" in node and not _valid_segment(node["segment"]):
            return "BAD_SEGMENT"
        if any(k in node and not identifier(node[k]) for k in ("exp_id", "parent_exp_id", "sibling_group_id")):
            return "BAD_RECORD"
        task["units"].append(_unit(task, key, parent if parent != root else None,
                                   node, node.get("segment", {})))
    if identifier(record.get("best_node_id")) not in depths:
        return "BROKEN_LINEAGE"
    return None


def _reply_category(response):
    if not response or type(response.get("ok")) is not bool:
        return "unpaired"
    if as_dict(response.get("error")).get("code") == "SKIPPED_AFTER_FOLD":
        return "skipped"
    if response["ok"]:
        return "success"
    return "format" if response.get("failure_tag") == "FORMAT_ERR" else "failed"


def exchanges(u):
    """A tool reply belongs only to the immediately preceding assistant turn."""
    messages = u["segment"].get("messages", [])
    i = 0
    orphans = []
    paired_scores = set()
    while i < len(messages):
        message = messages[i]
        i += 1
        if message["role"] == "tool":
            orphans.append(i)
        if message["role"] != "assistant":
            continue
        turn = i
        reqs = [as_dict(x) for x in message.get("tool_calls", [])]
        ids = Counter(identifier(c.get("id")) for c in reqs)
        replies = defaultdict(list)
        while i < len(messages) and messages[i]["role"] == "tool":
            reply = messages[i]
            i += 1
            cid = identifier(reply.get("tool_call_id"))
            if not cid or cid not in ids:
                orphans.append(i)
            else:
                replies[cid].append((i, reply))
        for index, call in enumerate(reqs, 1):
            cid = identifier(call.get("id"))
            fn = as_dict(call.get("function"))
            response = None
            if cid and ids[cid] == 1 and len(replies[cid]) == 1:
                number, reply = replies[cid][0]
                response = obj(reply.get("content"))
                if fn.get("name") == "verify_and_run":
                    paired_scores.add(number)
            category = _reply_category(response)
            if category == "unpaired":
                response = None
            u["calls"].append(dict(
                name=identifier(fn.get("name")) or "", args=obj(fn.get("arguments")),
                id=cid or "", turn=turn, index=index, response=response,
                ok=category == "success", category=category,
                error=identifier(as_dict((response or {}).get("error")).get("code")) or "",
                evidence=f"{u['evidence']}/messages/{turn}/calls/{index}"))
    # A successful orphan still declares a score, even when its request,
    # segment gain and node gain are all missing. Never fabricate a request.
    u["orphan_scores"] = []
    for number, message in enumerate(messages, 1):
        if message["role"] != "tool" or number in paired_scores:
            continue
        reply = obj(message.get("content")) or {}
        result = as_dict(reply.get("result"))
        if reply.get("ok") is True and result.get("mode") in ("l2", "l2_hpo"):
            u["orphan_scores"].append(result)
    return orphans


def _tree_checks(t, report):
    prompts = {}
    errors = 0
    for u in t["units"]:
        node, seg = u["node"], u["segment"]
        if node.get("error"):
            report.issue("M08", "BRANCH_ERROR", task=t, unit=u)
        elif not seg:
            report.issue("M08", "UNKNOWN_BRANCH", task=t, unit=u, status="pending")
        if not seg or t["raw"]["mode"] != "rollout_tree":
            continue
        prompt = [{k: m[k] for k in ("role", "content")} for m in seg["messages"][:2]]
        serialized = json.dumps(prompt, ensure_ascii=False, separators=(",", ":"))
        digest = "sha256:" + hashlib.sha256(serialized.encode()).hexdigest()
        same = prompts.setdefault(u["parent"], digest) == digest
        if not same or (node.get("prompt_sha256") and node["prompt_sha256"] != digest):
            report.issue("M08", "PROMPT_MISMATCH", task=t, unit=u)
            errors += 1
        elif not node.get("prompt_sha256"):
            report.issue("M08", "PROMPT_HASH_MISSING", task=t, unit=u, status="pending")
    rec, cfg = t["raw"], t["config"]
    counts = [rec.get("total_l2_runs"), rec.get("total_hpo_runs")]
    cap = cfg.get("max_total_l2_runs", as_dict(cfg.get("budget")).get("max_total_l2_runs"))
    allocated = sum(counts) if all(type(x) is int and x >= 0 for x in counts) else None
    violation = None
    if allocated is not None and type(cap) is int and cap >= 0:
        violation = allocated > cap
        if violation:
            report.issue("M08", "BUDGET_EXCEEDED", task=t, expected=cap, actual=allocated)
    else:
        report.issue("M08", "TREE_BUDGET_UNKNOWN", task=t, status="pending")
    t["details"]["M08"] = dict(tree_errors=errors, allocated=allocated, budget_violated=violation,
                                failed_branches=as_dict(cfg.get("summary")).get("failed_branches"))


def _calls(t, report):
    counts = Counter()
    for u in t["units"]:
        for number in exchanges(u):
            report.issue("M10", "ORPHAN_REPLY", task=t, unit=u, message_index=number)
            counts["orphan_replies"] += 1
        for message in u["segment"].get("messages", []):
            if message["role"] == "assistant":
                counts["assistant_turns"] += 1
                if not message.get("tool_calls"):
                    counts["no_call_turns"] += 1
        for c in u["calls"]:
            counts["requests"] += 1
            counts[c["category"]] += 1
            if c["category"] in ("format", "failed"):
                # Tool refusals are diagnostic facts, not necessarily integrity errors.
                report.issue("M02", "FORMAT_REJECTED" if c["category"] == "format" else "TOOL_FAILED",
                             task=t, unit=u, evidence=c["evidence"], status="info",
                             actual=c["error"], tool=c["name"], call_id=c["id"], message_index=c["turn"])
            if c["category"] == "unpaired":
                report.issue("M10", "UNPAIRED_CALL", task=t, unit=u, evidence=c["evidence"],
                             status="pending", call_id=c["id"], message_index=c["turn"])
                if c["name"] in ("apply_patch", "verify_and_run", "rollback_or_finish"):
                    t["uncertain"] = True
            elif c["args"] is None or not c["name"]:
                report.issue("M10", "BAD_CALL", task=t, unit=u, evidence=c["evidence"])
    assert counts["requests"] == sum(counts[k] for k in CATEGORIES)
    t["details"]["M10"] = dict(counts=dict(counts))
    report.counts.update(counts)


def _context(kind, name, task_id, cfg, evidence):
    return dict(task_id=task_id, run_kind=kind, run_id=name, config=cfg, raw={}, labels=[],
                evidence=evidence, units=[], details={}, reason_codes=[], pending_checks=[],
                grade="pending", status=None, uncertain=False, conflict=False,
                delivery_path=[], delivery_gain=None, delivery_unit=None,
                delivery_status="pending", strict_l3=False, has_l1_repair=False,
                closure_on_delivery=False)


def _register(configs):
    by_run = {}
    tasks = []
    ids = set()
    for i, cfg in enumerate(configs, 1):
        kind = cfg.get("run_kind", "tree" if "tree_id" in cfg else "episode")
        if kind not in ("episode", "tree"):
            raise ValueError(f"manifest entry {i}: invalid run_kind")
        name = identifier(cfg.get(RUN_FIELDS[kind], cfg.get("run_id")))
        if ("tree_id" in cfg and "episode_id" in cfg) or (
                "run_id" in cfg and cfg["run_id"] != name):
            raise ValueError(f"manifest entry {i}: conflicting run IDs")
        tid = identifier(cfg.get("task_id", name))
        if not tid or tid in ids or (name and (kind, name) in by_run):
            raise ValueError(f"manifest entry {i}: missing or duplicate task/run ID")
        t = _context(kind, name, tid, cfg, f"manifest:{i}")
        tasks.append(t)
        if name:
            by_run[kind, name] = t
        ids.add(tid)
    return tasks, by_run


def _completion(t, report):
    rec, cfg = t["raw"], t["config"]
    summary = as_dict(cfg.get("summary"))
    error = summary.get("error") or cfg.get("exit_code", 0) not in (0, None)
    reason = rec.get("termination_reason")
    tree = t["run_kind"] == "tree"
    good = bool(summary and not error and identifier(rec.get("best_exp_id")))
    for key in ("best_exp_id", RUN_FIELDS[t["run_kind"]]) + (("best_node_id",) if tree else ()):
        if summary and summary.get(key) != rec.get(key):
            good = False
            report.issue("M01", "SUMMARY_MISMATCH", task=t, field=key,
                         expected=rec.get(key), actual=summary.get(key))
    completed = good and (tree or reason in ("finish", "trial_budget_exhausted"))
    if summary and reason and summary.get("termination_reason", reason) != reason:
        completed = False
        report.issue("M01", "SUMMARY_MISMATCH", task=t, field="termination_reason",
                     expected=reason, actual=summary["termination_reason"])
    if error:
        t["status"] = "failed"
    elif completed:
        t["status"] = "completed"
    elif (reason == "no_tool_call" and not tree and (good or not summary)
          and (not summary or summary.get("termination_reason", reason) == reason)
          and t["units"] and t["units"][-1]["segment"].get("fold_reason") == reason):
        # A terminal fold caused by the agent's own actions. M01 still records
        # incomplete delivery, but this is an observed opportunity for M10.
        t["status"] = "no_tool_call"
    elif reason and reason not in ("finish", "trial_budget_exhausted"):
        t["status"] = "interrupted"
    elif summary:
        t["status"] = "failed"
    elif report.scope == "registered":
        report.issue("M01", "MISSING_SUMMARY", task=t, status="pending")
    t["details"]["M01"] = dict(completed=completed if summary or error else None,
                                termination_reason=reason)


def index_tasks(records, configs, report):
    tasks, by_run = _register(configs or [])
    groups = defaultdict(list)
    count = valid = 0
    evidence = []
    for row in records:
        count += 1
        raw, at = row["data"], row["evidence"]
        evidence.append(at)
        key = identity(raw or {})
        if key is None:
            report.issue("M10", "BAD_RECORD", evidence=at)
            continue
        groups[key].append(row)
    names = Counter(key[1] for key in groups)
    for key, matches in groups.items():
        kind, name = key
        at = matches[0]["evidence"]
        registered = by_run.get(key)
        task_id = name if names[name] == 1 and "/" not in name else f"{kind}/{name}"
        t = registered or _context(kind, name, task_id, {}, at)
        if configs is None:
            tasks.append(t)
        elif not registered:
            report.counts["unregistered_tasks"] += 1
            report.issue("M10", "UNREGISTERED_TASK", evidence=at, actual=name)
        t["evidence"] = at
        t["seen"] = True
        if len(matches) > 1:
            report.counts["duplicate_tasks"] += 1
            t.update(conflict=True, status="quarantined")
            report.issue("M10", "DUPLICATE_TASK", task=t, actual=[m["evidence"] for m in matches])
            continue
        t["raw"] = matches[0]["data"]
        problem = build_units(t)
        if problem:
            t.update(raw={}, units=[], conflict=problem == "BROKEN_LINEAGE", status="quarantined")
            report.issue("M10", problem, task=t)
            if kind == "tree":
                report.counts["tree_errors"] += 1
            continue
        valid += 1
        if registered or configs is None:
            _completion(t, report)
            if kind == "tree":
                _tree_checks(t, report)
            _calls(t, report)
    for t in tasks:
        if not t.get("seen"):
            t["status"] = "missing"
            report.counts["missing_tasks"] += 1
            report.issue("M10", "MISSING_TASK", task=t, status="pending")
    report.counts.update(nonempty_lines=count, valid_records=valid, tasks=len(tasks))
    report.ratio("M10", "record_valid", valid, count, evidence=evidence)
    if configs is not None:
        refs = [t["evidence"] for t in tasks]
        report.ratio("M10", "task_coverage", sum(bool(t["raw"]) for t in tasks), len(tasks),
                     source="extra", evidence=refs)
        states = [as_dict(t["details"].get("M01")).get("completed") for t in tasks]
        report.ratio("M01", "task_completion", sum(s is True for s in states), len(tasks),
                     pending=states.count(None), source="extra", evidence=refs)
    return tasks


def aggregate_calls(tasks, report):
    by_group = defaultdict(Counter)
    refs = defaultdict(list)
    turns = defaultdict(list)
    for t in tasks:
        if not t["raw"]:
            continue
        mode = t["raw"].get("mode") if t["run_kind"] == "tree" else "episode"
        counts = t["details"]["M10"]["counts"]
        by_group[("run_mode", mode)].update(counts)
        for group in (("", ""), ("run_mode", mode)):
            if counts.get("requests"):
                refs[group].append(t["evidence"])
            if counts.get("assistant_turns"):
                turns[group].append(t["evidence"])
        for u in t["units"]:
            for c in u["calls"]:
                tool = c["name"] or "unknown"
                mode_name = identifier((c["args"] or {}).get("mode"))
                if tool == "verify_and_run" and mode_name:
                    tool += "/" + mode_name
                by_group["tool", tool].update(["requests", c["category"]])
                refs["tool", tool].append(c["evidence"])
    for (kind, label), counts in [(("", ""), report.counts), *by_group.items()]:
        group = {kind: label} if kind else {}
        total = counts["requests"]
        for name, n in (("tool_success", counts["success"]), ("pairing_rate", total - counts["unpaired"]),
                        ("format_error_rate", counts["format"])):
            report.ratio("M10", name, n, total, group=group, evidence=refs[kind, label])
        if kind != "tool":
            report.ratio("M10", "no_call_rate", counts["no_call_turns"], counts["assistant_turns"],
                         group=group, evidence=turns[kind, label])


def count_distinct_candidates(trees, report):
    for task in trees:
        scored = [u for u in task["units"] if u["new_score"]]
        known = [(u["code_digest"], u["config_digest"]) for u in scored
                 if u.get("code_digest") and u.get("config_digest")]
        missing = len(scored) - len(known)
        tstats = task["details"]["M08"]
        tstats.update(scored_nodes=len(scored), missing_digests=missing,
                      distinct_scored=len(set(known)) if not missing else None)
        report.value("M08", "distinct_scored", tstats["distinct_scored"], group={"tree_id": task["run_id"]},
                     source="extra", pending=missing, evidence=[u["evidence"] for u in scored])
