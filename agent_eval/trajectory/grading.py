"""Check integrity before evidence assessment, then assign M10 task grades."""
from __future__ import annotations

from datetime import datetime, timezone

from ..core import as_dict, finite, identifier


def _time_pair(facts, before, after):
    x, y = facts.get(before), facts.get(after)
    if finite(x) and finite(y):
        # Numeric pairs use a common scale. Never guess units from a timestamp's magnitude.
        unit = facts.get("time_unit", "common")
        left, right = facts.get(before + "_unit", unit), facts.get(after + "_unit", unit)
        return (x, y) if identifier(left) and left == right else None
    if isinstance(x, str) and isinstance(y, str):
        try:
            dates = [datetime.fromisoformat(s.removesuffix("Z") + ("+00:00" if s.endswith("Z") else ""))
                     for s in (x, y)]
            if all(t.tzinfo is not None for t in dates):
                return tuple(t.astimezone(timezone.utc) for t in dates)
        except (ValueError, OverflowError):
            pass
    return None


def check_integrity(t, report):
    cfg, raw = t["config"], t["raw"]
    facts = as_dict(cfg.get("integrity"))
    status = t["details"]["M01"]
    # Optional, independent snapshot checks. Never open a path named in a trace.
    checks = {"frozen_ok": "FROZEN_CHANGED", "snapshot_ok": "SNAPSHOT_CHANGED",
              "split_ok": "DATA_LEAK", "artifact_match": "ARTIFACT_MISMATCH"}
    refs = facts.get("evidence")
    unverified = set()
    for key, code in checks.items():
        checked = facts.get(key)
        ref = identifier(as_dict(refs).get(key)) or identifier(refs)
        if checked is False:
            t["conflict"] = True
            report.issue("M01" if key != "split_ok" else "M10", code, task=t, evidence=ref)
        elif checked is True and ref:
            status.setdefault("integrity_evidence", {})[key] = ref
        elif key in facts:
            unverified.add(key)
            checked = None
        status[key] = checked
    for field in ("station_id", "split_group"):
        if cfg.get(field) and raw.get(field) and cfg[field] != raw[field]:
            t["conflict"] = True
            report.issue("M10", "DATA_LEAK" if field == "split_group" else "TASK_MISMATCH",
                         task=t, expected=cfg[field], actual=raw[field], field=field)
    if "SnapshotIntegrityError" in str(as_dict(cfg.get("summary")).get("error", "")):
        t["conflict"] = True
        report.issue("M01", "SNAPSHOT_CHANGED", task=t)
    for before, after in (("train_target_end", "valid_target_start"), ("weather_available", "issued_at")):
        if before not in facts and after not in facts:
            continue
        times = _time_pair(facts, before, after)
        inclusive = facts.get("train_end_inclusive") if before == "train_target_end" else False
        if times is None or (times[0] == times[1] and type(inclusive) is not bool):
            report.issue("M10", "TIME_WINDOW_UNVERIFIED", task=t, status="pending", fields=[before, after])
            if status["split_ok"] is not False:
                status["split_ok"] = None
        elif times[0] > times[1] or (times[0] == times[1] and inclusive):
            report.issue("M10", "DATA_LEAK", task=t, expected=facts[after], actual=facts[before], field=before)
            status["split_ok"] = False
            t["conflict"] = True
    delivery = t["delivery_unit"]
    if delivery and (cfg.get("keep_mutable") or "artifact_match" in facts
                     or "artifact_code_digest" in facts or "artifact_config_digest" in facts):
        pairs = [(identifier(delivery.get(name)), identifier(facts.get("artifact_" + name)))
                 for name in ("code_digest", "config_digest")]
        if any(a and b and a != b for a, b in pairs):
            t["conflict"] = True
            status["artifact_match"] = False
            report.issue("M01", "ARTIFACT_MISMATCH", task=t, unit=delivery)
        elif all(a and b for a, b in pairs) and status["artifact_match"] is not False:
            status["artifact_match"] = True
        elif status["artifact_match"] is None:
            report.issue("M01", "ARTIFACT_UNVERIFIED", task=t, status="pending")
        unverified.discard("artifact_match")
    if unverified:
        report.issue("M10", "INTEGRITY_UNVERIFIED", task=t, status="pending", fields=sorted(unverified))
    if t["conflict"]:
        t["status"] = "quarantined"


def grade_task(t, report):
    if t["conflict"]:
        t["status"] = "quarantined"
        return "E"
    if not t["raw"] or t["delivery_status"] == "pending":
        return "pending"
    scored = [u for u in t["units"] if u["new_score"] and u["source_status"] == "pass"]
    if scored:
        details = t["details"]
        threshold = (t["delivery_unit"] or {}).get("significance_delta")
        positive = finite(threshold) and details["M07"]["delta_arch"] > threshold
        verified = all(details["M01"].get(k) is True for k in
                       ("artifact_match", "split_ok", "snapshot_ok", "frozen_ok"))
        if (t["strict_l3"] and t["closure_on_delivery"] and positive and verified
                and t["delivery_status"] == "pass" and not t["uncertain"]
                and "BEST_MISMATCH" not in t["reason_codes"]):
            return "A"
        if positive:
            for key, passed in (("L3", t["strict_l3"]), ("RESEARCH_CLOSURE", t["closure_on_delivery"]),
                                ("INTEGRITY", verified)):
                if not passed:
                    t["pending_checks"].append(key)
        return "B"
    if t["uncertain"]:
        return "pending"
    if t["has_l1_repair"]:
        return "C"
    units = t["units"]
    interrupted = t["status"] in ("failed", "interrupted") or t["config"].get("infrastructure_error")
    opportunity = any(u["segment"].get("fold_reason") not in (None, "not_selected", "interrupted",
                                                               "runner_error", "cancelled")
                      and not u["node"].get("error") and
                      any(m["role"] == "assistant" for m in u["segment"].get("messages", []))
                      for u in units)
    if interrupted or not opportunity or any(
            c["error"] in ("L2_RUN_FAILED", "L2_HPO_FAILED") for u in units for c in u["calls"]):
        report.issue("M10", "EXECUTION_UNCERTAIN", task=t, status="pending")
        return "pending"
    report.issue("M10", "NO_NEW_SCORE", task=t, status="info")
    return "D"
