"""Shared evidence and reporting primitives. Inputs are data, never executable."""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path


def finite(x):
    return type(x) in (int, float) and -1e308 <= x <= 1e308 and math.isfinite(x)


def identifier(value):
    return value if isinstance(value, str) and value.strip() else None


def as_dict(value):
    return value if isinstance(value, dict) else {}


def _pairs(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate JSON key")
        obj[key] = value
    return obj


def _number(text):
    value = float(text)
    if not finite(value):
        raise ValueError("nonfinite JSON number")
    return value


def decode(text):
    return json.loads(text, object_pairs_hook=_pairs, parse_constant=_number, parse_float=_number)


def obj(value):
    """Tool arguments and responses may be JSON strings or in-memory mappings."""
    if isinstance(value, str):
        try:
            value = decode(value)
        except (ValueError, RecursionError):
            return None
    return value if isinstance(value, dict) else None


def rows(paths):
    """Read nonempty physical lines, retaining malformed rows for accounting."""
    for path in paths:
        with Path(path).open("rb") as stream:
            for line_no, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    data = obj(line.decode("utf-8-sig"))
                except UnicodeError:
                    data = None
                yield {"data": data, "evidence": f"{path}:{line_no}"}


class Report:
    def __init__(self, scope="observed_only", batch_id="local", revision="unknown"):
        self.scope = scope
        self.batch_id = batch_id
        self.revision = revision
        self.metrics = []
        self.issues = []
        self.exports = {}
        self.counts = Counter()

    def ratio(self, module, name, n, d, *, pending=0, group=None, source="trace", evidence=None):
        if not 0 <= n <= d or pending < 0:
            raise ValueError(f"invalid counts for {module}.{name}: {n}/{d}")
        self.value(module, name, n / d if d else None, unit="ratio", group=group,
                   source=source, evidence=evidence, pending=pending)
        self.metrics[-1].update(n=n, d=d)

    def value(self, module, name, value, *, unit="count", group=None, source="trace",
              evidence=None, pending=0):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"nonfinite result for {module}.{name}")
        refs = [evidence] if isinstance(evidence, str) else evidence or []
        refs = list(dict.fromkeys(ref for ref in refs if identifier(ref)))
        sample = refs if self.scope == "replay" else refs[:10]
        self.metrics.append(dict(batch_id=self.batch_id, revision=self.revision,
                                 module=module, metric=name, group=group or {}, source=source,
                                 value=value, unit=unit, n=None, d=None, pending=pending,
                                 evidence=sample, evidence_total=len(refs),
                                 evidence_truncated=len(sample) < len(refs)))

    def issue(self, module, code, *, task=None, unit=None, evidence=None, expected=None,
              actual=None, status="fail", **extra):
        row = dict(module=module, code=code, status=status, expected=expected, actual=actual,
                   evidence=evidence or (unit or {}).get("evidence") or (task or {}).get("evidence"))
        if task is not None:
            row["task_id"] = task["task_id"]
            field = "pending_checks" if status == "pending" else "reason_codes"
            reasons = task.setdefault(field, [])
            if code not in reasons:
                reasons.append(code)
            if unit is not None:
                key = "node_id" if task.get("run_kind") == "tree" else "trial_index"
                row[key] = unit.get("key")
        self.issues.append({**row, **extra})
