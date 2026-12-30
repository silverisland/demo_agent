"""Build one local evidence plan per task from the existing, label-free audits."""
from __future__ import annotations

import re
from collections import Counter, defaultdict

from ..core import Report, identifier
from ..pipeline import _attach
from ..evidence.verification import audit_evidence
from ..trajectory.behavior import _decision, _result, _validation, audit_behavior
from ..trajectory.grading import check_integrity
from ..trajectory.scoring import audit_scores
from ..trajectory.traces import index_tasks
from .patches import patch_evidence, repair_error
from .types import Evidence, digest
from .visibility import decision_evidence, diagnosis_evidence


# This is a conservative refusal filter for the local client, not a guarantee
# that arbitrary user-supplied code can be safely sent to an external service.
_PRIVATE = re.compile(
    r"(?i)(?:</?(?:think|thinking|thought|reasoning|analysis)\b|-----BEGIN [^\n]*PRIVATE KEY|"
    r"\b(?:authorization|api[_-]?key|access[_-]?token|password|secret)\b['\"]?\s*[:=]|"
    r"\b(?:bearer\s+|sk-)[A-Za-z0-9_.\-]{8,}|[\w.+-]@[\w.-]+\.[A-Za-z]{2,}|"
    r"(?:^|[\s'\"=(])(?:/(?:Users|home|private|root|var|tmp|mnt|opt|etc|data|workspace)/|[a-z]:[\\/]))"
)


def _blocked(evidence, station):
    for item in evidence.items.values():
        text = item["text"]
        if _PRIVATE.search(text):
            return True
        if station and re.search(r"(?<!\w)" + re.escape(station) + r"(?!\w)", text, re.ASCII):
            return True
    return False


def prepare(records, configs, events, verdicts, batch_id, revision, diagnosis):
    """Use original in-memory audits. Never call the base CLI, save or grade."""
    report = Report("observed_only" if configs is None else "registered", batch_id, revision)
    tasks = index_tasks(records, configs, report)
    good = [t for t in tasks if t["raw"]]
    _attach(tasks, events, (), report)
    audit_scores(tasks, report)
    for task in good:
        check_integrity(task, report)
    audit_behavior(good, report)
    audit_evidence(tasks, verdicts, report)

    plans, excluded = {}, []
    for task in tasks:
        tid = task["task_id"]
        if not task["raw"]:
            excluded.append(dict(task_id=tid, status=task["status"], reasons=task["reason_codes"]))
            continue
        plans[tid] = list(_jobs(task, revision, diagnosis))
        if not plans[tid]:
            excluded.append(dict(task_id=tid, status="no_attempts"))
    return plans, {"tasks": len(tasks), "excluded": excluded,
                   "input_issues": dict(Counter(i["code"] for i in report.issues))}


def _jobs(task, revision, diagnosis):
    tree = task["run_kind"] == "tree"
    key = "node_id" if tree else "trial_index"
    units = {u["key"]: u for u in task["units"]}
    children = defaultdict(list)
    for unit in units.values():
        children[unit["parent"]].append(unit)
    station = identifier(task["raw"].get("station_id")) or identifier(task["config"].get("station_id"))
    conflict = task["conflict"] or task["status"] == "quarantined" or bool(
        {"PROMPT_MISMATCH", "UNMATCHED_EVENT", "BAD_EVENT"} &
        set(task["reason_codes"] + task["pending_checks"]))

    for row in task["details"]["M10"]["research"]:
        unit = units[row["key"]]
        # Reuse the exact version-aware list also used for M06 and M10.
        _, writes = _validation(unit)
        loc = dict(task_id=task["task_id"], run_id=task["run_id"], run_kind=task["run_kind"],
                   exp_id=unit["segment"].get("exp_id"), **{key: unit["key"]})

        def job(kind, evidence, **position):
            if conflict:
                evidence = Evidence().skip("abstain", "QUARANTINED")
            elif evidence.status == "ready" and _blocked(evidence, station):
                evidence.skip("abstain", "SENSITIVE_CONTEXT")
            identity = dict(loc, kind=kind, **position)
            # Bind H to the ordered versions, even if two edits have identical text.
            chain = [dict(turn=c["turn"], index=c["index"],
                          parent_exp_id=identifier(_result(c).get("parent_exp_id")),
                          exp_id=identifier(_result(c).get("exp_id"))) for c in writes] if kind == "H" else []
            fingerprint = digest([identity, chain, evidence.items, evidence.compacted, evidence.truncated])
            code = digest([revision, fingerprint])[:24]
            # Only the allowlisted request goes to the model. No source URI, IDs from
            # the manifest, delivery data or annotations enter its message stream.
            request = dict(id=code, kind=kind, items=evidence.items,
                           compacted=evidence.compacted, truncated=evidence.truncated)
            meta = dict(identity, id=code, evidence_sha256=fingerprint,
                        origin=unit["evidence"], sources=evidence.sources,
                        item_types={i: x["type"] for i, x in evidence.items.items()},
                        eligibility=evidence.status, reason=evidence.reason)
            if chain:
                meta["writes"] = chain
            return meta, request if evidence.status == "ready" else None

        if conflict:
            patch = Evidence()
        elif any(c["category"] == "unpaired" and c["name"] == "apply_patch" for c in unit["calls"]):
            patch = Evidence().skip("abstain", "UNPAIRED_WRITE")
        elif not writes:
            patch = Evidence().skip("not_applicable", "NO_SUCCESSFUL_WRITE")
        else:
            patch = patch_evidence(unit, writes)
        yield job("H", patch)
        if diagnosis:
            for write in writes:
                if conflict:
                    evidence = Evidence()
                elif repair_error(unit, write):
                    evidence = Evidence().skip("abstain", "REPAIR_REVIEW")
                else:
                    evidence = diagnosis_evidence(task, unit, write)
                yield job("D", evidence, turn=write["turn"], index=write["index"])

        for decision in row["decisions"]:
            child = units[decision["key"]]
            if conflict:
                evidence = Evidence()
            elif row["missing"]:
                evidence = Evidence().skip("abstain", "MISSING_" + row["missing"][0].upper())
            else:
                evidence = decision_evidence(task, unit, child, decision)
            yield job("C", evidence, **{"decision_" + key: child["key"]})

        # Do not silently turn unresolved siblings into a complete set of edges.
        unknown = []
        if row["scored"]:
            unknown = [child["key"] for child in children[unit["key"]]
                       if _decision(unit, [child])[0] == "unknown"]
        for child_key in unknown:
            yield job("C", Evidence().skip("abstain", "UNKNOWN_OPPORTUNITY"),
                      **{"unresolved_" + key: child_key})
        if not row["decisions"] and not unknown:
            if writes and unit["source_status"] == "pending":
                evidence = Evidence().skip("abstain", "UNVERIFIED_SCORE")
            else:
                reason = {"skipped": "NO_VERIFICATION", "yes": "NO_DECISION",
                          "no_opportunity": "NO_OPPORTUNITY"}[row["opportunity"]]
                evidence = Evidence().skip("not_applicable", reason)
            yield job("C", evidence)
