"""Shadow totals only. No grades, labels, export filters or rewards."""
from __future__ import annotations

from collections import Counter, defaultdict

from .protocol import DIMENSIONS


def _ratio(n, d):
    return n / d if d else None


def _rate(total, judged, positive):
    return dict(n=positive, d=judged, total=total, pending=total - judged,
                value=_ratio(positive, judged), coverage=_ratio(judged, total),
                yield_rate=_ratio(positive, total))


def _closure(rows):
    # Every H row represents an attempted unit. No C opportunity, unresolved
    # sibling, missing H or missing decision score must not turn into a failure.
    units = defaultdict(list)
    for r in rows:
        key = r["task_id"], r.get("trial_index", r.get("node_id"))
        units[key].append(r)
    tasks = defaultdict(list)
    for (task, _), group in units.items():
        h = next(r for r in group if r["kind"] == "H")
        decisions = [r["verdict"] for r in group if r["kind"] == "C"]
        closed = None
        if h["verdict"] and decisions and all(decisions):
            closed = h["verdict"] == "positive" and "positive" in decisions
        tasks[task].append(closed)
    yes = sum(True in votes for votes in tasks.values())
    no = sum(all(v is False for v in votes) for votes in tasks.values())
    result = _rate(len(tasks), yes + no, yes)
    result["pending_with_failed_write"] = len({
        r["task_id"] for r in rows if r["kind"] == "H" and r["reason"] == "NO_SUCCESSFUL_WRITE"
        and True not in tasks[r["task_id"]]
    })
    per_task = [dict(task_id=tid, attempts=len(votes), positive=votes.count(True),
                     negative=votes.count(False), pending=votes.count(None),
                     closure="positive" if True in votes else "pending" if None in votes else "negative")
                for tid, votes in tasks.items()]
    return result, per_task


def summarize(rows):
    kinds, dimensions = {}, {}
    for kind, keys in DIMENSIONS.items():
        subset = [r for r in rows if r["kind"] == kind]
        counts = Counter(r["status"] for r in subset)
        kinds[kind] = dict(total=len(subset), eligible=sum(r["eligible"] for r in subset),
                           statuses=dict(counts),
                           reasons=dict(Counter(r["reason"] for r in subset if r["reason"])),
                           cache_hits=sum(r["cached"] for r in subset))
        for dim in keys:
            values = [r["scores"][dim]["s"] for r in subset if r["scores"]]
            scores = [v for v in values if v is not None]
            missing = values.count(None) + sum(r["status"] == "abstain" and not r["scores"] for r in subset)
            dimensions[dim] = dict(n=len(scores), missing=missing,
                                   histogram={str(i): scores.count(i) for i in range(3)},
                                   score_100=_ratio(50 * sum(scores), len(scores)))
    rates = {}
    for kind, metric in (("H", "hypothesis_match"), ("C", "decision_semantics")):
        # C placeholders describe unavailable opportunities, not valid decisions.
        votes = [r["verdict"] for r in rows if r["kind"] == kind and
                 (kind == "H" or "decision_node_id" in r or "decision_trial_index" in r)]
        rates[metric] = _rate(len(votes), len(votes) - votes.count(None), votes.count("positive"))
    rates["research_closure"], tasks = _closure(rows)
    sent = [r for r in rows if r["attempts"]]
    errors = sum(r["status"] == "error" for r in sent)
    usage = dict(requests=len(sent), calls=sum(r["attempts"] for r in sent),
                 errors=errors, error_rate=_ratio(errors, len(sent)),
                 tokens=sum(r["tokens"] for r in sent) if all(r["tokens"] is not None for r in sent) else None,
                 elapsed_ms=sum(r["elapsed_ms"] for r in sent))
    return dict(kinds=kinds, dimensions=dimensions, shadow_metrics=rates, task_closure=tasks, usage=usage)
