"""Run isolated shadow inference over read-only trace and event records."""
from __future__ import annotations

import json
import time

from .. import SPEC_VERSION
from ..core import identifier
from .client import ClientError
from .prepare import prepare
from .protocol import RUBRIC_VERSION, messages, validate, verdict
from .summary import summarize
from .types import digest


EXTRACTOR_VERSION = "1.0"
POLICY_VERSION = "loopback-1"


def _accept(row, scores):
    row["scores"] = scores
    row["verdict"] = verdict(row["kind"], scores)
    missing = [s["missing_code"] for s in scores.values() if s["s"] is None]
    row.update(status="abstain" if missing else "scored", reason=missing[0] if missing else None)


def _infer(row, request, client, max_chars):
    started = time.monotonic()
    for retry in (False, True):
        prompt = messages(request, retry=retry)
        if retry and sum(len(m["content"]) for m in prompt) > max_chars:
            row.update(status="error", reason="INVALID_RESPONSE")
            break
        row["attempts"] += 1
        tokens = None
        try:
            raw, tokens = client.complete(prompt)
            _accept(row, validate(request, raw))
            break
        except ClientError as exc:
            row.update(status="error", reason=str(exc))
            break
        except (ValueError, RecursionError):
            if retry:
                row.update(status="error", reason="INVALID_RESPONSE")
        finally:
            if tokens is None:
                row["tokens"] = None
            elif row["tokens"] is not None:
                row["tokens"] += tokens
    row["elapsed_ms"] = round((time.monotonic() - started) * 1000)


def _index_cache(previous):
    index = {}
    for row in previous:
        if not isinstance(row, dict) or row.get("mode") != "shadow" or "passed" in row:
            raise ValueError("仅能复用影子候选文件")
        key = identifier(row.get("cache_key"))
        if not key or row.get("status") not in ("scored", "abstain") or not row.get("scores"):
            continue
        if key in index:
            raise ValueError("重复的缓存键")
        index[key] = row
    return index


def _candidate(meta, request, versions, cache, max_chars):
    row = {k: v for k, v in meta.items() if k not in ("sources", "item_types", "origin", "eligibility", "writes")}
    row.update(mode="shadow", status=meta["eligibility"], eligible=request is not None, verdict=None,
               scores={}, attempts=0, tokens=0, cached=False, cache_key=None, elapsed_ms=0)
    if request is None:
        return row
    prompt = messages(request)
    if sum(len(m["content"]) for m in prompt) > max_chars:
        row.update(status="abstain", eligible=False, reason="CONTEXT_LIMIT")
        return row
    if versions["client"] is None:
        row.update(status="not_sampled", reason="PREVIEW")
        return row
    row["cache_key"] = digest([versions, prompt])
    hit = cache.get(row["cache_key"])
    if hit:
        if hit.get("id") != row["id"] or hit.get("evidence_sha256") != row["evidence_sha256"]:
            raise ValueError("缓存来源不一致")
        scores = validate(request, json.dumps({"id": hit["id"], "scores": hit["scores"]}, allow_nan=False))
        _accept(row, scores)
        row["cached"] = True
    return row


def run_shadow(records, *, configs=None, events=(), verdicts=None, batch_id="local",
               revision="unknown", diagnosis=False, client=None, previous=(),
               max_calls=100, max_chars=65536, seed=0):
    """Preview by default. A client explicitly enables inference, never label output."""
    if type(max_calls) is not int or max_calls < 0 or type(max_chars) is not int or max_chars < 1:
        raise ValueError("max_calls 必须为非负整数，max_chars 必须为正整数")
    plans, inputs = prepare(records, configs, events, verdicts, batch_id, revision, diagnosis)
    versions = dict(spec=SPEC_VERSION, extractor=EXTRACTOR_VERSION, rubric=RUBRIC_VERSION,
                    policy=POLICY_VERSION, client=client.settings if client is not None else None)
    cache = _index_cache(previous)
    if cache and client is None:
        raise ValueError("复用缓存需要相同的模型配置")
    remaining = max_calls
    candidates, manifest = [], []
    # Stable task sampling independent of trace order. Reserve the whole task,
    # including one possible format retry per uncached request, before calling.
    for tid in sorted(plans, key=lambda k: digest([seed, k])):
        group = []
        for meta, request in plans[tid]:
            row = _candidate(meta, request, versions, cache, max_chars)
            group.append((meta, row, request))
        needed = sum(row["status"] == "ready" for _, row, _ in group)
        within_budget = 2 * needed <= remaining
        for meta, row, request in group:
            if not within_budget and row["eligible"]:
                row.update(status="not_sampled", reason="TASK_BUDGET", cached=False,
                           verdict=None, scores={})
            elif row["status"] == "ready":
                _infer(row, request, client, max_chars)
                remaining -= row["attempts"]
            manifest.append(dict(meta, batch_id=batch_id, revision=revision,
                                 eligible=row["eligible"], status=row["status"], reason=row["reason"]))
            row.update(batch_id=batch_id, revision=revision, versions=versions)
            candidates.append(row)
    options = dict(diagnosis=diagnosis, seed=seed, max_calls=max_calls, max_chars=max_chars)
    summary = dict(mode="shadow", preview=client is None, batch_id=batch_id, revision=revision,
                   versions=versions, inputs=inputs, options=options, **summarize(candidates))
    return {"manifest": manifest, "candidates": candidates, "summary": summary}
