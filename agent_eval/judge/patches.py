"""Build one outcome-blind H request per source unit from inline evidence only."""
from __future__ import annotations

from difflib import unified_diff
from pathlib import PurePosixPath

from ..core import identifier
from ..trajectory.behavior import _args, _messages, _result
from .types import Evidence


def repair_error(unit, write):
    """Return an L1 failure visible before this write and bound to its parent."""
    parent = _result(write).get("parent_exp_id")
    for call in reversed(unit["calls"]):
        if call["turn"] >= write["turn"]:
            continue
        if call["ok"] and call["name"] in ("apply_patch", "rollback_or_finish"):
            break
        args = _args(call)
        if call["name"] == "verify_and_run" and args.get("mode") == "l1":
            checked = _result(call).get("exp_id") or args.get("exp_id")
            if checked and checked != parent:
                continue
            if call["error"] in ("AST_SYNTAX_ERROR", "L1_CONTRACT_FAILED"):
                return call
            if call["ok"]:
                break
    return None


def _path(value):
    if not identifier(value) or "\\" in value or "\x00" in value:
        return None
    path = PurePosixPath(value.strip())
    if path.is_absolute() or ".." in path.parts or not path.name:
        return None
    return str(path)


def _snapshot(unit, exp, field):
    # An unversioned event belongs only to the terminal exp, never a repair draft.
    facts = unit.get("facts_by_version", {}).get(exp, {})
    if field in facts:
        files, source = facts[field]
    elif exp == unit["segment"].get("exp_id") and field in unit["extra"]:
        files, source = unit["extra"][field], unit["evidence"]
    else:
        return None, None
    if not isinstance(files, dict) or any(
            not name or _path(name) != name or not isinstance(code, str) or len(code) > 1_000_000
            for name, code in files.items()):
        raise ValueError("INCOMPLETE_DIFF")
    return files, f"{source or unit['evidence']}/payload/{field}"


def _apply(before, after, call):
    """Verify one in-memory transition. The tool's truncated diff is never proof."""
    args, result = _args(call), _result(call)
    raw_path = args.get("file_path", result.get("file_path"))
    path = _path(raw_path)
    if after is not None:
        changed = [p for p in before.keys() | after.keys() if before.get(p) != after.get(p)]
        if len(changed) != 1 or changed[0] not in after:
            raise ValueError("INCOMPLETE_DIFF")
        if raw_path is None:
            path = changed[0]
        if changed != [path]:
            raise ValueError("INCOMPLETE_DIFF")
    if not path or ("file_path" in result and _path(result["file_path"]) != path):
        raise ValueError("INCOMPLETE_DIFF")

    old = before.get(path)
    mode, replacement = args.get("mode"), args.get("replacement")
    if mode == "replace_block":
        target = args.get("target_block")
        if (old is None or not isinstance(target, str) or not target or old.count(target) != 1
                or not isinstance(replacement, str)):
            raise ValueError("INCOMPLETE_DIFF")
        new = old.replace(target, replacement, 1)
    elif mode == "write_file" and isinstance(replacement, str):
        if old is None and after is None:
            raise ValueError("INCOMPLETE_DIFF")
        new = replacement
    elif after is not None and not any(k in args for k in ("mode", "target_block", "replacement")):
        # Older records may omit edit arguments. Require both authoritative versions.
        new = after[path]
    else:
        raise ValueError("INCOMPLETE_DIFF")
    if new == old or (after is not None and after[path] != new):
        raise ValueError("INCOMPLETE_DIFF")
    return path, new


def _changes(old, new):
    # Keep both sides and nearby lines, including the case of a later full revert.
    if old is None:
        return "(new file)", new
    if old == new:
        return "(unchanged after all writes)", "(unchanged after all writes)"
    lines = list(unified_diff((old or "").splitlines(), new.splitlines(), lineterm="", n=2))[2:]
    if not lines:
        return repr(old), repr(new)
    return tuple("\n".join(line for line in lines if not line.startswith(exclude))
                 for exclude in ("+", "-"))


def _build(unit, writes):
    segment = unit["segment"]
    current = segment.get("parent_exp_id") or unit["node"].get("parent_exp_id")
    messages = _messages(unit)
    seen = {current}
    out = Evidence()
    touched = {}
    state = None
    previous = (0, 0)
    for number, call in enumerate(writes, 1):
        args, result = _args(call), _result(call)
        message = messages[call["turn"] - 1] if len(messages) >= call["turn"] else {}
        if any(m.get("truncated") or m.get("compacted") or m.get("finish_reason") == "length"
               for m in (message, args, result, call["response"])):
            raise ValueError("TRUNCATED")
        parent, exp = result.get("parent_exp_id"), result.get("exp_id")
        position = call["turn"], call["index"]
        if (not identifier(parent) or not identifier(exp) or parent == exp or exp in seen
                or (current and parent != current) or position <= previous):
            raise ValueError("AMBIGUOUS_LINEAGE")
        previous, current = position, exp
        seen.update((parent, exp))
        hypothesis = identifier(args.get("hypothesis"))
        if not hypothesis or result.get("hypothesis", hypothesis.strip()) != hypothesis.strip():
            raise ValueError("UNKNOWN_CONTEXT")
        before, src = _snapshot(unit, exp, "files_before")
        after, dest = _snapshot(unit, exp, "files_after")
        if state is None:
            if before is None:
                raise ValueError("INCOMPLETE_DIFF")
            initial, start = before, src
            state = before.copy()
        elif before is not None and before != state:
            raise ValueError("INCOMPLETE_DIFF")
        path, new = _apply(state, after, call)
        pointer = call["evidence"]
        repair = repair_error(unit, call)
        if repair:
            if number == 1:
                # No structured pure-repair flag exists. Do not infer intent from prose.
                raise ValueError("REPAIR_REVIEW")
            out.add("repair", f"Before write {number}: {repair['error']}", repair["evidence"])
        header = f"Write {number} ({path})"
        region = identifier(args.get("target_region"))
        out.add("hypothesis", f"{header} {region or ''}\n{hypothesis}", pointer + "/args/hypothesis")
        if len(writes) > 1:
            left, right = _changes(state.get(path), new)
            out.add("change", f"{header}\nBefore:\n{left}\nAfter:\n{right}", pointer)
        state[path] = new
        touched[path] = dest or pointer
    if current != segment.get("exp_id"):
        raise ValueError("AMBIGUOUS_LINEAGE")
    for path, end in touched.items():
        left, right = _changes(initial.get(path), state[path])
        out.add("before", f"{path}\n{left}", f"{start}/{path}")
        out.add("after", f"{path}\n{right}", f"{end}/{path}")
    # Supply actual final code and its caller/config context, not a guessed call graph.
    for path in sorted(state):
        out.add("use", f"{path}\n{state[path]}", f"{touched.get(path, start)}/{path}")
    return out


def patch_evidence(unit, writes):
    """Discard incomplete requests entirely, including any fragments already built."""
    calls = [c for c in unit["calls"] if c["name"] == "apply_patch"]
    if any(c["category"] == "unpaired" for c in calls) or [c for c in calls if c["ok"]] != writes:
        return Evidence().skip("abstain", "AMBIGUOUS_LINEAGE")
    if not writes:
        return Evidence().skip("not_applicable", "NO_WRITE")
    try:
        return _build(unit, writes)
    except ValueError as exc:
        return Evidence().skip("abstain", str(exc))
