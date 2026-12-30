"""Read-only M11 reconciliation against M10's source index, independent of the exporter."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from . import advantage
from .options import validate_options
from ..core import as_dict, finite as _finite, identifier, obj as _obj

_DOUBTFUL = {"UNCONFIRMED_NOISE", "BOARD_REGRESSION"}
_INPUT_ERRORS = (TypeError, KeyError, AttributeError, ValueError, IndexError, RecursionError, OverflowError)
# Historical tool protocols accepted by SolarEvo 50e98d1.
_COMPATIBLE = {"sha256:" + h for h in ("1dc26234599001bb", "16523096e60aa063", "90d4982236ff6ea9",
                                       "946425cbf4c20f30", "80faae4789aef2d3")}
_CURRENT = "sha256:af3f959d1899904a"
_BLOCK = re.compile(r"<external_hints>\n.*?\n</external_hints>(?:\n\n)?", re.S)
_REFERENCE = re.compile(r"\b(?:external|paper)[ _-]hints?\b|\bthe hints\b|\bbackground notes?\b|"
                        r"\b(?:the|this|a|provided|cited) papers?\b|论文|文献|背景资料|外部提示", re.I)


def _prompt(messages):
    prompt = [{"role": m["role"], "content": m["content"]} for m in messages[:2]]
    encoded = json.dumps(prompt, ensure_ascii=False, separators=(",", ":")).encode()
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def _leaks(text, metas):
    if not metas:
        return False
    text = " ".join(text.lower().split())
    if _REFERENCE.search(text):
        return True
    for meta in metas:
        for item in meta.get("items", []):
            for key in ("title", "arxiv"):
                token = " ".join(str(item.get(key) or "").lower().split())
                if token and token in text:
                    return True
    return False


def _render(unit, metas, opts, sft):
    """Map pre-cleaning message positions to output positions, retaining the refused turn."""
    strip = opts.get("strip_external_hints", True)
    mode = opts.get("reasoning_mode", "think")
    kept, mask, positions, text = [], [], [], []
    keep, turn = True, None
    for pos, message in enumerate(unit["segment"].get("messages", []), 1):
        role = message["role"]
        out = {k: v for k, v in message.items() if k not in ("reasoning", "loss_mask")}
        if pos == 2:
            if strip and "external_hints_meta" in unit["segment"]:
                out["content"], changed = _BLOCK.subn("", message["content"])
                if changed != 1 or "external_hints>" in out["content"]:
                    raise ValueError("broken hint block")
            text.append(out.get("content", ""))
        if role == "assistant":
            calls = message.get("tool_calls") or []
            args = [_obj(c["function"]["arguments"]) for c in calls]
            keep = bool(calls) and None not in args
            if not keep:
                continue
            turn = len(mask)
            out["tool_calls"] = [
                {**c, "function": {**c["function"], "arguments": arg}}
                for c, arg in zip(calls, args)
            ]
            reasoning = message.get("reasoning")
            text.extend([reasoning or "", out.get("content") or ""])
            text.extend(str(v) for a in args for v in a.values())
            if reasoning and mode == "think":
                out["content"] = f"<think>\n{reasoning}\n</think>\n\n{message['content']}"
            elif reasoning and mode == "field":
                out["reasoning_content"] = reasoning
        if not keep:
            continue
        if role == "tool" and turn is not None:
            if (_obj(message.get("content")) or {}).get("failure_tag") == "FORMAT_ERR":
                mask[turn] = 0
        kept.append(out)
        positions.append(pos)
        mask.append(message.get("loss_mask", 1) if role == "assistant" else 0)
    leaks = strip and _leaks("\n".join(text), metas)
    if leaks and opts.get("hint_leaks", "drop") == "drop":
        return None
    if turn is None or (sft and not any(mask)):
        return None
    return kept, mask, positions, leaks


def _ancestors(task, unit, index):
    walked = []
    root = task["raw"].get("root_node_id", "root")
    while unit["key"] != root:
        walked.append(unit)
        if len(walked) > len(index):
            raise ValueError("cyclic tree")
        parent = unit["node"]["parent_node_id"]
        if parent == root:
            break
        unit = index[parent]
    return walked[::-1]


def _metas(path):
    return [u["segment"]["external_hints_meta"] for u in path if "external_hints_meta" in u["segment"]]


def _doubtful(unit):
    return (unit["node"].get("regression_guard_triggered")
            or unit["segment"].get("failure_tag") in _DOUBTFUL)


@dataclass
class Expected:
    task: dict
    unit: dict
    payload: dict
    other: dict = None
    positions: list = None
    leaks: bool = False


def _sft(task, opts, report):
    raw, units = task["raw"], task["units"]
    tree = task["run_kind"] == "tree"
    verdicts = opts.get("l3_verdicts")
    if verdicts is not None:
        verdict = verdicts.get(task["run_id"], {}).get("verdict")
        if verdict not in opts.get("allowed_verdicts", ["confirmed"]):
            return
    if opts.get("drop_idle", True):
        prefix = "total" if tree else "n"
        if raw.get(prefix + "_l2_runs") == 0 and not raw.get(prefix + "_hpo_runs"):
            return
    index = {u["key"]: u for u in units}
    all_winners = tree and opts.get("all_winning_branches")
    if all_winners:
        units = [u for u in sorted(units, key=lambda u: u["node"]["depth"])
                 if not advantage.truncated(u) and u["node"].get("l1_passed")
                 and _finite(u["node"].get("marginal_gain")) and not _doubtful(u)
                 and u["node"].get("delta_gain", 0) > raw.get("significance_delta", 0)]
    elif tree:
        selected = raw["best_node_id"]
        if selected == raw.get("root_node_id", "root"):
            return
        units = _ancestors(task, index[selected], index)
    hints = []
    for unit in units:
        segment = unit["segment"]
        if not segment:
            continue
        if (opts.get("drop_idle", True) and segment.get("fold_reason") == "finish"
                and "exp_id" not in segment and raw.get("best_exp_id") == "exp_0"):
            reply = _obj(segment["messages"][-1].get("content")) or {}
            if reply.get("trajectory_budget", {}).get("remaining_trials", 0) > 0:
                continue
        if all_winners:
            hints = _metas(_ancestors(task, unit, index))
        else:
            hints.extend(_metas([unit]))
        try:
            rendered = _render(unit, hints, opts, True)
        except _INPUT_ERRORS:
            report.issue("M11", "EXPORT_SOURCE_INCOMPLETE", task=task, unit=unit,
                         sample_type="sft", status="pending")
            continue
        if rendered:
            messages, mask, positions, leaks = rendered
            key = ("tree" if tree else "episode", task["run_id"], unit["key"])
            yield key, Expected(task, unit, dict(messages=messages, loss_mask=mask), positions=positions,
                                leaks=leaks)


def _pair_score(unit):
    node = unit["node"]
    if node.get("l1_passed") is False:
        return -1.0
    gain = node.get("marginal_gain")
    if _finite(gain):
        return min(gain, 0) - 0.01 if _doubtful(unit) else gain
    if (node.get("l1_passed") and unit["segment"].get("fold_reason") == "l2_result"
            and node.get("delta_gain") is None):
        return -0.5
    return None


def _dpo(task, opts, report):
    raw, units = task["raw"], task["units"]
    if task["run_kind"] != "tree" or raw.get("mode") != "rollout_tree":
        return
    if raw.get("compact_tool_history") and not opts.get("allow_compacted"):
        return
    margin = opts.get("min_margin")
    if margin is None:
        margin = max(raw.get("significance_delta") or 0, 0.002)
    index = {u["key"]: u for u in units}
    grouped = defaultdict(list)
    for unit in units:
        if not advantage.truncated(unit):
            score = _pair_score(unit)
            if score is not None:
                group = identifier(unit["node"].get("sibling_group_id"))
                if not group:
                    report.issue("M11", "MISSING_SIBLING_GROUP", task=task, unit=unit,
                                 sample_type="dpo", status="pending")
                    continue
                grouped[group].append((unit, score))
    for group, candidates in grouped.items():
        try:
            prompts = {(u["node"].get("prompt_sha256"), _prompt(u["segment"]["messages"]))
                       for u, _ in candidates}
            if len(prompts) != 1:
                report.issue("M11", "PROMPT_MISMATCH", task=task, sibling_group_id=group)
                continue
            sides = []
            for u, score in candidates:
                view = _render(u, _metas(_ancestors(task, u, index)), opts, False)
                if view:
                    sides.append((u, score, view))
        except _INPUT_ERRORS:
            report.issue("M11", "EXPORT_SOURCE_INCOMPLETE", task=task, sibling_group_id=group,
                         sample_type="dpo", status="pending")
            continue
        reliable = [s for s in sides if s[0]["node"].get("l1_passed") is True
                    and _finite(s[0]["node"].get("marginal_gain")) and not _doubtful(s[0])]
        if not reliable:
            continue
        top = max(reliable, key=lambda s: s[1])
        chosen, value, left = top
        pool = [s for s in sides if s is not top and value - s[1] >= margin - 1e-9]
        scored = sorted((s for s in pool if s[0]["node"].get("l1_passed")), key=lambda s: s[1])
        broken = [s for s in pool if s[0]["node"].get("l1_passed") is False]
        ordered = scored[:1] + broken[:1] + scored[1:] + broken[1:]
        for rejected, score, right in ordered[:opts.get("max_pairs_per_group", 2)]:
            key = (task["run_id"], group, chosen["key"], rejected["key"])
            payload = dict(prompt=left[0][:2], chosen=left[0][2:], rejected=right[0][2:],
                           chosen_score=value, rejected_score=score, margin=round(value - score, 6))
            yield key, Expected(task, chosen, payload, rejected, leaks=left[3] or right[3])


def _key(kind, data):
    if not isinstance(data, dict):
        return None
    m = as_dict(data.get("metadata"))
    if kind == "sft":
        if "node_id" in m:
            key = ("tree", m.get("episode_id"), m["node_id"])
        else:
            index = m.get("trial_index")
            if type(index) is not int or index < 1:
                return None
            key = ("episode", m.get("episode_id"), index)
            return key if identifier(key[1]) else None
    elif kind == "dpo":
        key = tuple(m.get(k) for k in ("tree_id", "sibling_group_id", "chosen_node_id", "rejected_node_id"))
    else:
        if "items" in data:
            return None
        key = data.get("tree_id"), data.get("node_id")
    return key if all(identifier(i) for i in key) else None


def _tools_match(sample, record):
    tools = sample.get("tools")
    if not isinstance(tools, list) or not tools:
        return False
    serial = json.dumps(tools, sort_keys=True, ensure_ascii=False)
    current = "sha256:" + hashlib.sha256(serial.encode()).hexdigest()[:16]
    origin = record.get("tools_schema_version")
    if not isinstance(origin, str) or not origin:
        return None
    return origin == current or (origin in _COMPATIBLE and current == _CURRENT)


def _matches(value, wanted):
    if _finite(wanted):
        return _finite(value) and math.isclose(value, wanted, rel_tol=1e-9, abs_tol=1e-9)
    return value == wanted


def _same_messages(actual, wanted):
    """Compare function parameters as JSON objects without touching either input."""
    if not isinstance(actual, list) or len(actual) != len(wanted):
        return False
    for item, expected in zip(actual, wanted):
        if not isinstance(item, dict):
            return False
        if "tool_calls" in item:
            if not isinstance(item["tool_calls"], list):
                return False
            calls = []
            for call in item["tool_calls"]:
                fn = as_dict(as_dict(call).get("function"))
                args = _obj(fn.get("arguments"))
                if args is None:
                    return False
                calls.append({**call, "function": {**fn, "arguments": args}})
            item = {**item, "tool_calls": calls}
        if item != expected:
            return False
    return True


def _status(failures, pending):
    return "fail" if failures else "pending" if pending else "pass"


def _source_flags(task, units, opts):
    raw, config = task["raw"], task["config"]
    station = raw.get("station_id") or config.get("station_id")
    split = raw.get("split_group") or config.get("split_group")
    expected = as_dict(opts.get("training_splits")).get(identifier(station))
    groups = opts.get("train_groups", ["train", "held_in"])
    failures, pending = set(), set()
    if task.get("grade") == "E":
        failures.add("QUARANTINED_SOURCE")
    if ((expected and expected not in groups) or (split and split not in groups)
            or (expected and split and expected != split)
            or any(config.get(k) and raw.get(k) and config[k] != raw[k]
                   for k in ("station_id", "split_group"))):
        failures.add("TRAIN_SPLIT_VIOLATION")
    elif not expected or not split:
        pending.add("TRAIN_SPLIT_UNKNOWN")
    if raw.get("compact_tool_history") and opts.get("strict_context"):
        pending.add("COMPACT_CONTEXT_UNKNOWN")
    for unit in units:
        if unit.get("source_status") == "fail":
            failures.add("INVALID_SCORE_SOURCE")
        elif unit.get("source_status") == "pending":
            pending.add("SCORE_SOURCE_MISSING")
    return failures, pending


def _l3_flags(task, unit, opts, fails, pending):
    if opts.get("l3_verdicts") is None:
        return
    raw, config = task["raw"], task["config"]
    verdict = opts["l3_verdicts"].get(task["run_id"], {})
    checked = task["details"].get("M09", {})
    fingerprint = config.get("l3_fingerprint") or checked.get("fingerprint")
    # Reproduce the exporter's ID-only filter in _sft. Training additionally
    # requires a verdict for this run kind, delivered version and fingerprint.
    if (("run_kind" in verdict and verdict["run_kind"] != task["run_kind"])
            or ("tree_id" in verdict and (task["run_kind"] != "tree" or verdict["tree_id"] != task["run_id"]))
            or ("episode_id" in verdict and (task["run_kind"] != "episode" or verdict["episode_id"] != task["run_id"]))
            or (task["run_kind"] == "episode" and verdict.get("best_node_id"))):
        fails.add("L3_VERSION_MISMATCH")
    pairs = [(verdict.get("best_exp_id"), raw.get("best_exp_id")),
             (verdict.get("fingerprint"), fingerprint)]
    if task["run_kind"] == "tree":
        pairs.append((verdict.get("best_node_id"), raw.get("best_node_id")))
    if any(a and b and a != b for a, b in pairs):
        fails.add("L3_VERSION_MISMATCH")
    elif not all(a and b for a, b in pairs):
        pending.add("L3_VERSION_UNKNOWN")
    if checked.get("skip_reason") == "L3_VERSION_MISMATCH":
        fails.add("L3_VERSION_MISMATCH")
    elif checked.get("l3_verdict") is None:
        pending.add("L3_VERDICT_UNVERIFIED")
    elif checked["l3_verdict"] != verdict.get("verdict"):
        fails.add("L3_VERDICT_MISMATCH")
    elif checked.get("noise_check") == "pending":
        pending.add("L3_NOISE_UNVERIFIED")
    if unit["segment"].get("exp_id") != raw.get("best_exp_id") or (
            task["run_kind"] == "tree" and unit["key"] != raw.get("best_node_id")):
        pending.add("NO_DIRECT_L3_EVIDENCE")


def _confirmation(unit, required, fails, pending):
    state = unit.get("confirmation_state") or "unknown"
    if state == "error":
        fails.add("CONFIRMATION_ERROR")
    elif state == "refuted":
        fails.add("CONFIRMATION_REFUTED")
    elif state == "not_triggered" and unit.get("confirmation_required") is True:
        fails.add("CONFIRMATION_NOT_STARTED")
    elif required and state != "confirmed":
        if state == "unknown":
            pending.add("CONFIRMATION_UNKNOWN")
        else:
            fails.add("CONFIRMATION_REQUIRED")


def _payload_check(kind, data, expected, fail, pending):
    """Check source format before stricter use-specific rules."""
    meta = as_dict(data.get("metadata"))
    for field, wanted in expected.payload.items():
        actual = (meta if field in {"margin", "chosen_score", "rejected_score"} else data).get(field)
        is_messages = field in ("messages", "prompt", "chosen", "rejected")
        if not (_same_messages(actual, wanted) if is_messages else _matches(actual, wanted)):
            fail.add("MISMATCH_" + field.upper())
    if kind == "advantage":
        return
    tools = _tools_match(data, expected.task["raw"])
    if tools is False:
        fail.add("TOOLS_SCHEMA_MISMATCH")
    elif tools is None:
        pending.add("TOOLS_SCHEMA_UNKNOWN")
    raw = expected.task["raw"]
    for field in ("station_id", "split_group", "model", "policy", "prompt_version"):
        if field in raw and meta.get(field) != raw[field]:
            fail.add("EXPORT_METADATA_MISMATCH")
    if kind == "sft":
        segment = expected.unit["segment"]
        for field in ("trial_index", "exp_id", "fold_reason", "delta_gain", "confirmed_multi_seed",
                      "trial_kind", "seed_scores", "failure_tag"):
            if field in segment and not _matches(meta.get(field), segment[field]):
                fail.add("EXPORT_METADATA_MISMATCH")
        mask = data.get("loss_mask")
        if not isinstance(mask, list) or not any(mask) or any(type(x) is not int or x not in (0, 1) for x in mask):
            fail.add("INVALID_LOSS_MASK")
    else:
        node, other = expected.unit["node"], expected.other["node"]
        if node["parent_node_id"] != other["parent_node_id"]:
            fail.add("DPO_PARENT_MISMATCH")
        if meta.get("prompt_sha256") != node.get("prompt_sha256"):
            fail.add("EXPORT_METADATA_MISMATCH")


def _sft_checks(row, exp, options, counts, fail, pending):
    task, unit = exp.task, exp.unit
    mask = row.get("loss_mask")
    active = {i for i, w in zip(exp.positions, mask if isinstance(mask, list) else []) if w == 1}
    bad = active.intersection(unit.get("failed_patch_turns", ()))
    if bad:
        fail.add("FAILED_PATCH_SUPERVISED")
        counts["failed_patch_turns"] += len(bad)
        counts["failed_patch_samples"] += 1
    if any(c["category"] == "unpaired" and c["turn"] in active for c in unit.get("calls", [])):
        pending.add("UNPAIRED_SUPERVISION")
    if active.intersection(unit.get("ambiguous_patch_turns", ())):
        pending.add("PATCH_CAUSE_UNKNOWN")
    if exp.leaks:
        fail.add("HINT_LEAK")
    if unit.get("source_status") == "pending":
        pending.add("SCORE_SOURCE_MISSING")
    elif unit.get("source_status") == "fail":
        fail.add("INVALID_SCORE_SOURCE")
    counts["clean"] += not fail and not pending
    counts["clean_pending"] += bool(pending and not fail)
    _l3_flags(task, unit, options, fail, pending)
    return {"supervised_turns": sorted(active), "failed_patch_turns": sorted(bad)}


def _strong_positive(exp, opts, fails, pending):
    task, unit = exp.task, exp.unit
    gain = unit.get("marginal_gain")
    threshold = task["config"].get("significance_delta", task["raw"].get("significance_delta"))
    if unit["segment"].get("trial_kind") == "hpo":
        fails.add("HPO_NOT_ARCH")
    if unit.get("guarded") or _doubtful(unit):
        fails.add("REGRESSION_OR_NOISE")
    if unit.get("source_status") != "pass" or not unit.get("new_score"):
        if unit.get("source_status") == "pending":
            pending.add("SCORE_SOURCE_MISSING")
        else:
            fails.add("NO_VERIFIED_NEW_SCORE")
    if not _finite(gain) or not _finite(threshold):
        pending.add("MARGINAL_GAIN_UNKNOWN")
    elif gain <= threshold:
        fails.add("INSUFFICIENT_ARCH_GAIN")
    _confirmation(unit, opts.get("require_confirmation", True), fails, pending)
    label = unit.get("hypothesis_match")
    if label is False:
        fails.add("HYPOTHESIS_MISMATCH")
    elif label is not True:
        pending.add("HYPOTHESIS_UNLABELED")


def _dpo_checks(exp, options, counts, unconfirmed, fail, pending):
    a, b = exp.unit, exp.other
    value, negative = exp.payload["chosen_score"], exp.payload["rejected_score"]
    if value <= negative:
        fail.add("DPO_NOT_STRICT")
    if exp.leaks:
        fail.add("HINT_LEAK")
    if a.get("guarded") or _doubtful(a):
        fail.add("REGRESSION_OR_NOISE")
    if a.get("source_status") != "pass" or not a.get("new_score"):
        if a.get("source_status") == "fail":
            fail.add("INVALID_SCORE_SOURCE")
        else:
            pending.add("SCORE_SOURCE_MISSING")
    for side in (a, b):
        if any(call["category"] == "unpaired" for call in side.get("calls", [])):
            pending.add("UNPAIRED_SUPERVISION")
        if _prompt(side["segment"]["messages"]) != side["node"].get("prompt_sha256"):
            fail.add("PROMPT_MISMATCH")
    if b.get("source_status") == "fail":
        fail.add("INVALID_SCORE_SOURCE")
    elif b.get("source_status") == "pending":
        pending.add("SCORE_SOURCE_MISSING")
    digests = [(u.get("extra", {}).get("code_digest"), u.get("extra", {}).get("config_digest"))
               for u in (a, b)]
    if not all(all(d) for d in digests):
        counts["duplicate_check_pending"] += 1
    elif digests[0] == digests[1]:
        fail.add("DUPLICATE_CANDIDATE")
    _confirmation(a, options.get("require_confirmation", False), fail, pending)
    if any(code.startswith("CONFIRMATION_") for code in fail):
        counts["unconfirmed_pairs"] += 1
        unconfirmed.add((exp.task["run_id"], a["key"]))
    if a.get("confirmation_state") == "not_triggered":
        counts["not_triggered_pairs"] += 1
    return {"margin": exp.payload["margin"], "positive_gain": value > 0}


def _advantage_rows(rows):
    """A malformed container stays one unkeyed row so missing items still count."""
    if len(rows) == 1 and "items" in as_dict(rows[0]["data"]):
        batch, loc = rows[0]["data"], rows[0]["evidence"]
        if isinstance(batch["items"], list):
            return ([{"data": item, "evidence": f"{loc}#items[{i}]"}
                     for i, item in enumerate(batch["items"])], batch)
    return rows, None


def _advantage_batch(tasks, rows, opts, report):
    """A file holds one comparable batch, either one complete object or an item per line."""
    trees = [t for t in tasks if t["run_kind"] == "tree" and t["raw"].get("mode") == "rollout_tree"]
    rows, batch = _advantage_rows(rows)
    # Compaction affects training eligibility. Keep the numerical comparison.
    try:
        expected, excluded, zero, rewards = advantage.replay(trees, dict(opts, allow_compacted=True))
    except _INPUT_ERRORS as err:
        report.issue("M11", "EXPORT_SOURCE_INCOMPLETE", sample_type="advantage", status="pending",
                     actual=str(err)[:200])
        return None, rows, set(), set()
    signatures = {tuple(str(t["config"].get(k, t["raw"].get(k))) for k in
                        ("station_id", "base_model", "split_group", "policy", "model", "data_version",
                         "baseline_fingerprint", "significance_delta")) for t in trees}
    fail, pending = set(), set()
    if not opts.get("allow_compacted") and any(t["raw"].get("compact_tool_history") for t in trees):
        fail.add("COMPACT_ADVANTAGE_REJECTED")
    if len(signatures) > 1:
        fail.add("INCOMPARABLE_ADVANTAGE_BATCH")
    prompts = {}
    for key, (task, unit, _) in expected.items():
        node = unit["node"]
        group = (key[0], node["sibling_group_id"])
        prompt = _prompt(unit["segment"]["messages"])
        if prompts.setdefault(group, prompt) != prompt or node.get("prompt_sha256", prompt) != prompt:
            fail.add("PROMPT_MISMATCH")
        if not node.get("prompt_sha256"):
            pending.add("PROMPT_HASH_MISSING")
        if rewards.get(key) == "fail":
            report.issue("M11", "UNCONFIRMED_REWARD", task=task, unit=unit,
                         expected="no credit", actual=node["marginal_gain"], affected_batch=True)
            fail.add("REWARD_BATCH_CONTAMINATED")
        elif rewards.get(key) == "pending":
            report.issue("M11", "REWARD_CONFIRMATION_UNKNOWN", task=task, unit=unit,
                         status="pending", actual=node["marginal_gain"], affected_batch=True)
            pending.add("REWARD_SOURCE_UNKNOWN")
        if unit.get("source_status") == "pending":
            pending.add("REWARD_SOURCE_UNKNOWN")
        if task.get("grade") == "E" or unit.get("source_status") == "fail":
            fail.add("REWARD_BATCH_CONTAMINATED")
    if batch is not None:
        recorded = batch.get("excluded_nodes")
        if (not isinstance(recorded, list) or not all(
                isinstance(pair, list) and len(pair) == 2 and all(identifier(x) for x in pair)
                for pair in recorded)
                or sorted([list(key) for key in excluded]) != sorted(recorded)
                or batch.get("is_zero_variance_group") is not (zero or not expected)):
            fail.add("ADVANTAGE_BATCH_METADATA_MISMATCH")
    if zero:
        pending.add("ZERO_VARIANCE")
    report.ratio("M11", "zero_variance_rate", int(zero), int(bool(expected)), source="replay",
                 evidence=[t["evidence"] for t in trees])
    if not rows:
        for code in fail:
            report.issue("M11", code, sample_type="advantage")
    return {k: Expected(t, u, p) for k, (t, u, p) in expected.items()}, rows, fail, pending


def _expected_samples(tasks, kind, rows, opts, report):
    generator = _sft if kind == "sft" else _dpo
    samples = {}
    if kind == "advantage":
        return _advantage_batch(tasks, rows, opts, report)
    for t in tasks:
        try:
            samples.update(generator(t, opts, report))
        except _INPUT_ERRORS:
            report.issue("M11", "EXPORT_SOURCE_INCOMPLETE", task=t, sample_type=kind, status="pending")
    return samples, rows, set(), set()


def _summarize(kind, counts, unconfirmed, report, evidence, selected):
    total = counts["actual"]
    if kind == "sft":
        report.ratio("M11", "sft_format_valid", counts["format"], total, pending=counts["format_pending"],
                     evidence=evidence)
        report.ratio("M11", "sft_auto_clean", counts["clean"], total, pending=counts["clean_pending"],
                     evidence=evidence)
        report.ratio("M11", "sft_positive_valid", counts["positive_pass"],
                     counts["positive_pass"] + counts["positive_fail"], pending=counts["positive_pending"],
                     source="label", evidence=selected)
    elif kind == "dpo":
        # Keep the original count keys, derived from the final training decision.
        counts["valid"], counts["valid_pending"] = counts["passed"], counts["pending"]
        counts["unconfirmed_winners"] = len(unconfirmed)
        report.ratio("M11", "dpo_valid", counts["valid"], total, pending=counts["valid_pending"],
                     evidence=evidence)
        report.value("M11", "unconfirmed_winners", len(unconfirmed), evidence=selected)
    else:
        errors = counts["extra"] + counts["missing"] + counts["mismatched"]
        report.value("M11", "advantage_errors", errors, source="replay", evidence=evidence)
    report.exports[kind] = dict(counts)


def _check_positives(tasks, positives, expected, seen, counts, report):
    source = {(t["run_kind"], t["run_id"], u["key"]): (t, u) for t in tasks for u in t["units"]}
    counts["positive_requested"] = len(positives)
    counts["positive_missing"] = len(positives - seen)
    for key in sorted(positives - expected.keys()):
        task, unit = source.get(key, (None, None))
        code = "POSITIVE_NOT_EXPORTED" if task else "UNKNOWN_POSITIVE_SOURCE"
        report.issue("M11", code, task=task, unit=unit, expected=key, sample_type="sft")


def _audit(kind, tasks, rows, opts, report):
    for task in tasks:
        if (task["raw"].get("compact_tool_history") and
                (kind == "sft" or task["raw"].get("mode") == "rollout_tree")):
            report.issue("M11", "COMPACTED_CONTEXT", task=task, sample_type=kind, status="info",
                         allow_compacted=bool(opts.get("allow_compacted")))
    batch_object = len(rows) == 1 and isinstance(as_dict(rows[0]["data"]).get("items"), list)
    expected, rows, batch_fail, batch_pending = _expected_samples(tasks, kind, rows, opts, report)
    if expected is None:
        # Missing source evidence cannot turn a malformed product into a pending-only run.
        invalid = [row for row in rows if _key(kind, row["data"]) is None]
        for row in invalid:
            report.issue("M11", "BAD_EXPORT_ROW", evidence=row["evidence"], sample_type=kind)
        report.exports[kind] = dict(status="fail" if invalid else "pending", reason="EXPORT_SOURCE_INCOMPLETE",
                                    actual=len(rows), failed=len(invalid), pending=len(rows) - len(invalid))
        return
    counts = Counter(expected=len(expected), actual=len(rows), matched=0, missing=0, extra=0,
                     mismatched=0, passed=0, failed=0, pending=0)
    if kind == "sft":
        positives = {("tree" if isinstance(key, str) else "episode", name, key)
                     for name, key in opts.get("positive_ids", [])}
        counts.update(failed_patch_turns=0, failed_patch_samples=0, positive_pass=0,
                      positive_pending=0, positive_fail=0)
    if kind == "dpo":
        counts.update(unconfirmed_pairs=0, duplicate_check_pending=0)
    if kind == "advantage":
        counts.update(excluded_check_pending=int(not batch_object), zero_variance_check_pending=int(not batch_object))
    evidence, selected = [row["evidence"] for row in rows], []
    unconfirmed, seen = set(), set()
    for row in rows:
        data, loc = row["data"], row["evidence"]
        key = _key(kind, data)
        exp = expected.get(key)
        if exp is None or key in seen:
            code = "BAD_EXPORT_ROW" if key is None else "DUPLICATE_EXPORT" if key in seen else "EXTRA_EXPORT"
            report.issue("M11", code, evidence=loc, actual=key, sample_type=kind,
                         task=exp.task if exp else None, unit=exp.unit if exp else None)
            counts["extra"] += 1
            counts["failed"] += 1
            continue
        seen.add(key)
        counts["matched"] += 1
        task, unit = exp.task, exp.unit
        fail, pending = set(), set()
        _payload_check(kind, data, exp, fail, pending)
        export_status = _status(fail, pending)
        counts["mismatched"] += export_status == "fail"
        counts["format"] += export_status == "pass"
        counts["format_pending"] += export_status == "pending"
        detail = {}
        if kind == "sft":
            detail = _sft_checks(data, exp, opts, counts, fail, pending)
        elif kind == "dpo":
            detail = _dpo_checks(exp, opts, counts, unconfirmed, fail, pending)
            if (task["run_id"], unit["key"]) in unconfirmed:
                selected.append(loc)
        else:
            detail["expected_advantage"] = exp.payload["advantage"]
        fail.update(batch_fail)
        pending.update(batch_pending)
        source_fail, source_pending = _source_flags(task, [unit, exp.other] if exp.other else [unit], opts)
        fail.update(source_fail)
        pending.update(source_pending)
        status = _status(fail, pending)
        counts[{"pass": "passed", "fail": "failed", "pending": "pending"}[status]] += 1
        usages = {kind: status}
        if kind == "sft":
            usages["arch_positive"] = "skipped"
            if key in positives:
                selected.append(loc)
                _strong_positive(exp, opts, fail, pending)
                positive = _status(fail, pending)
                usages["arch_positive"] = positive
                counts["positive_" + positive] += 1
            elif unit.get("confirmation_state") == "error":
                # A contextual example may still be valid, but never count its gain as a win.
                fail.add("CONFIRMATION_ERROR")
                usages["arch_positive"] = "fail"
                counts["unconfirmed_sft_candidates"] += 1
        record = dict(sample_type=kind, source_ids=key, evidence=loc, export_match=export_status,
                      training_status=usages, reason_codes=sorted(fail | pending), **detail)
        task["details"].setdefault("M11", {}).setdefault("samples", []).append(record)
        for code in sorted(fail | pending):
            report.issue("M11", code, evidence=loc, task=task, unit=unit, sample_type=kind,
                         source_ids=key, status="fail" if code in fail else "pending", **detail)
    for key, exp in expected.items():
        if key not in seen:
            report.issue("M11", "MISSING_EXPORT", expected=key, task=exp.task, unit=exp.unit,
                         sample_type=kind)
            counts["missing"] += 1
            if kind == "advantage":
                evidence.append(exp.unit["evidence"])
    if kind == "sft" and positives:
        _check_positives(tasks, positives, expected, seen, counts, report)
    assert counts["matched"] + counts["extra"] == len(rows)
    assert counts["matched"] + counts["missing"] == len(expected)
    assert counts["passed"] + counts["failed"] + counts["pending"] == len(rows)
    _summarize(kind, counts, unconfirmed, report, evidence, selected)


def audit_exports(tasks, products, options, report):
    """Audit only supplied products. An explicitly empty product still incurs missing rows."""
    options = {} if options is None else options
    validate_options(options)
    for kind in ("sft", "dpo", "advantage"):
        if kind in products:
            _audit(kind, tasks, list(products[kind]), options, report)
