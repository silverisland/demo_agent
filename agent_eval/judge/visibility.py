"""Reconstruct the public evidence available *before* a hypothesis or decision."""
from __future__ import annotations

import json
import re

from ..core import as_dict, identifier, obj
from ..trajectory.behavior import _args, _messages, _prompt, _result, _shows_score
from .types import Evidence


_PRIVATE = re.compile(r"</?(?:think|thinking|thought|reasoning|analysis)\b", re.I)
_COLUMNS = {"exp_id", "parent", "action_type", "region", "hypothesis_brief", "L1",
            "delta_gain", "slice_effect", "tag"}
_NOTES = ("Caution: the probe", "Error attribution of ", "Region ledger ", "HPO ledger ",
          "Contrast of trials built on ", "structural_conflict ", "The previous trial failed L1")
_BUDGET = ("Current code version: ", "The trial budget is used up", "This is the last trial")


def _blocks(unit):
    # External hint text can contain fake tables and notes. Never promote it to evidence.
    text = re.sub(r"<external_hints>.*?</external_hints>", "", _prompt(unit), flags=re.S)
    if "<external_hints>" in text or "</external_hints>" in text:
        return []
    return text.split("\n\n")


def _damaged(record):
    return record.get("truncated") or record.get("compacted") or record.get("finish_reason") == "length"


def _table(block):
    """Validate the public schema before including even a comparison row."""
    lines = block.splitlines()
    if len(lines) < 3 or lines[0] not in (
            "Lineage table:", "Lineage table (slice_effect = ΔnRMSE%, negative is better):"):
        return None
    header = [cell.strip() for cell in lines[1].split("|")]
    if (header[0] != "exp_id" or len(set(header)) != len(header)
            or "delta_gain" not in header or set(header) - _COLUMNS):
        return None
    rows = {}
    for line in lines[2:]:
        cells = [cell.strip() for cell in line.split("|")]
        if not cells[0] or cells[0] in rows or len(cells) != len(header):
            return None
        rows[cells[0]] = dict(zip(header, cells))
    return rows


def _visible(unit, action):
    """Common, version-stable subset. No code reads or L1 text, even in uncompressed traces."""
    evidence = Evidence()
    turn = action["turn"]
    blocks = _blocks(unit)
    messages = _messages(unit)[:turn]
    if not blocks or any(_damaged(m) for m in messages) or _damaged(_args(action)):
        return evidence.skip("abstain", "TRUNCATED")
    at = unit["evidence"] + "/messages/2/content"
    if blocks[0].startswith("Baseline diagnosis (exp_0):\n"):
        summary = blocks[0].split("\n", 2)[1]
        parsed = obj(summary)
        if not parsed or _damaged(parsed):
            return evidence.skip("abstain", "TRUNCATED")
        evidence.add("diagnosis", "exp_0: " + summary, at + "/line/2")
    for number, block in enumerate(blocks, 1):
        if block.startswith(_NOTES + _BUDGET):
            kind = "budget" if block.startswith(_BUDGET) else "context"
            evidence.add(kind, block, f"{at}/block/{number}")
    for c in unit["calls"]:
        if c["turn"] >= turn:
            break  # even an earlier call index in the same assistant turn is not visible
        if c["category"] == "unpaired":
            return evidence.skip("abstain", "UNKNOWN_CONTEXT")
        if c["name"] != "get_diagnosis" or not c["ok"]:
            continue
        result = _result(c)
        version = identifier(result.get("exp_id"))
        if (_damaged(c["response"]) or _damaged(result) or _damaged(as_dict(result.get("diagnosis")))
                or not result.get("diagnosis") or not version or _args(c).get("exp_id", version) != version):
            return evidence.skip("abstain", "UNKNOWN_CONTEXT")
        public = {k: result[k] for k in ("exp_id", "section", "diagnosis") if k in result}
        evidence.add("diagnosis", json.dumps(public, ensure_ascii=False), c["evidence"] + "/result")
    return evidence


def _has_diagnosis(evidence):
    return any(item["type"] == "diagnosis" for item in evidence.items.values())


def _checked(evidence):
    if any(_PRIVATE.search(item["text"]) for item in evidence.items.values()):
        return Evidence().skip("abstain", "PRIVATE_MARKUP")
    return evidence


def diagnosis_evidence(task, unit, write):
    """D uses the research hypothesis as issued, never its effect or a future diagnosis."""
    enabled = unit["extra"].get("diagnosis_enabled", task["config"].get("diagnosis_enabled"))
    if enabled is False or unit["segment"].get("trial_kind") == "hpo":
        return Evidence().skip("not_applicable", "DIAGNOSIS_DISABLED" if enabled is False else "HPO")
    hypothesis = identifier(_args(write).get("hypothesis"))
    if not hypothesis:
        return Evidence().skip("abstain", "MISSING_HYPOTHESIS")
    evidence = _visible(unit, write)
    if evidence.status != "ready":
        return evidence
    if not _has_diagnosis(evidence):
        return Evidence().skip("abstain", "NO_VISIBLE_DIAGNOSIS")
    for block in _blocks(unit):
        if block.startswith("Lineage table"):
            if not _table(block):
                return Evidence().skip("abstain", "AMBIGUOUS_LINEAGE")
            evidence.add("context", block, unit["evidence"] + "/messages/2/content/lineage")
    evidence.add("hypothesis", hypothesis, write["evidence"] + "/args/hypothesis")
    return _checked(evidence)


def _lineage(unit, child, evidence):
    """The primary row must be unique, on the direct branch, and exactly as shown."""
    segment = unit["segment"]
    exp, score = segment.get("exp_id"), segment.get("delta_gain")
    if child["parent"] != unit["key"] or not _shows_score(child, exp, score):
        return False
    blocks = _blocks(child)
    tables = [block for block in blocks if block.startswith("Lineage table")]
    if len(tables) != 1:
        return False
    row = (_table(tables[0]) or {}).get(exp)
    if not row or row["delta_gain"].split(" ")[0] != f"{score:+.4f}":
        return False
    parent = segment.get("parent_exp_id")
    if parent and row.get("parent", parent) != parent:
        return False
    for block in blocks:
        if block.startswith("Current code version: ") and block.split(" ", 4)[3] != exp:
            return False
    source = child["evidence"] + "/messages/2/content/lineage"
    lines = tables[0].splitlines()
    for line_no, line in enumerate(lines[2:], 3):
        version = line.split("|", 1)[0].strip()
        kind = "lineage" if version == exp else "comparison"
        evidence.add(kind, "\n".join([*lines[:2], line]), f"{source}/line/{line_no}")
    return True


def decision_evidence(task, unit, child, decision):
    """C receives only the successor's visible prefix, not the parent's private audit data."""
    if task["run_kind"] == "episode" and child["key"] != unit["key"] + 1:
        return Evidence().skip("abstain", "AMBIGUOUS_LINEAGE")
    writes = [c for c in unit["calls"] if c["name"] == "apply_patch" and c["ok"]]
    if not writes or any(not identifier(_args(c).get("hypothesis")) for c in writes):
        return Evidence().skip("abstain", "MISSING_HYPOTHESIS")
    initial = _visible(unit, writes[0])
    if initial.status != "ready" or not _has_diagnosis(initial):
        return Evidence().skip("abstain", initial.reason or "NO_VISIBLE_DIAGNOSIS")
    action = next((c for c in child["calls"] if c["evidence"] == decision["at"] and c["ok"]), None)
    if not action or child["key"] != decision["key"]:
        return Evidence().skip("abstain", "AMBIGUOUS_LINEAGE")
    for c in child["calls"]:
        if c is action:
            break
        if c["ok"] and c["name"] in ("apply_patch", "rollback_or_finish"):
            return Evidence().skip("abstain", "PRIOR_BRANCH_CHANGE")
    evidence = _visible(child, action)
    if evidence.status != "ready":
        return evidence
    if not _lineage(unit, child, evidence):
        return Evidence().skip("abstain", "AMBIGUOUS_LINEAGE")
    for number, line in enumerate(_messages(child)[0]["content"].splitlines(), 1):
        if line.startswith("Goal: "):
            evidence.add("goal", line, f"{child['evidence']}/messages/1/content/line/{number}")
    for number, msg in enumerate(_messages(child)[:action["turn"]], 1):
        if msg["role"] == "assistant" and identifier(msg.get("content")):
            # Never access reasoning or reasoning_content. Discard inline private blocks too.
            public = re.split(r"</(?:think|thinking|thought|reasoning|analysis)>", msg["content"], flags=re.I)[-1]
            if public.strip() and not _PRIVATE.search(public):
                evidence.add("explanation", public, f"{child['evidence']}/messages/{number}/content")
    args = _args(action)
    if action["name"] == "apply_patch":
        field = "hypothesis"
        label = "apply_patch on " + unit["segment"]["exp_id"]
    else:
        field = "summary"
        label = f"{args['mode']} {args['target_exp_id']}"
    evidence.add("reason", args[field], action["evidence"] + "/args/" + field)
    evidence.add("action", label, action["evidence"] + "/args")
    return _checked(evidence)
