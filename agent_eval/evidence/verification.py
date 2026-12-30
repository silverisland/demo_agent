"""Read-only checks of recorded scores (M07), L3 verdicts (M09) and paired gains.

Keep the runtime's partial, weighted score separate from the strict four-board
metric. This module never starts a worker, imports SolarEvo or opens a path from
a trace.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from math import isfinite, sqrt
from statistics import mean, stdev

from .supplemental import audit_supplemental

BOARDS = ("ods_ultra_short", "ods_short", "nanwang_ultra_short", "nanwang_short")
EPS = 1e-6


def _number(x):
    return type(x) in (int, float) and abs(x) < 1e100 and isfinite(x)


def _same(a, b):
    return _number(a) and _number(b) and abs(a - b) <= EPS


def _expected_seeds(config, stage):
    seeds = config.get(f"{stage}_seeds", config.get("seeds"))
    if seeds is None:
        first = config.get("seed", 42)
        count = config.get("confirm_seeds")
        if type(first) is int and type(count) is int and 1 < count <= 10000:
            seeds = list(range(first, first + count))
    if isinstance(seeds, list) and all(type(k) is int for k in seeds):
        if len(seeds) >= 2 and len(set(seeds)) == len(seeds):
            return {str(k) for k in seeds}
    return set()


def _means(rows):
    """A board missing in any run is missing from the mean."""
    if not rows or not all(isinstance(r, dict) for r in rows):
        return {}
    result = {}
    for board in BOARDS:
        values = [row.get(board) for row in rows]
        if all(_number(x) for x in values):
            result[board] = mean(values)
        elif any(x is not None and not _number(x) for x in values):
            return {}
    return result


def compute_scores(runs, baselines, config, *, fallback=None):
    """Recompute the weighted runtime result. A fallback is allowed only for L2."""
    if not isinstance(runs, dict) or not runs or not all(
        isinstance(s, str) and s.isascii() and s.isdigit() for s in runs
    ):
        return None
    candidate = _means(list(runs.values()))
    paired = isinstance(baselines, dict) and runs.keys() <= baselines.keys()
    baseline = _means([baselines[s] for s in runs] if paired else [fallback])
    weights = config.get("weights", dict.fromkeys(BOARDS, .25))
    limit = config.get("regression_threshold", -.01)
    policy = config.get("regression_policy", "flag")
    if (not _number(limit) or policy not in ("flag", "cap")
            or not isinstance(weights, dict) or set(weights).difference(BOARDS)
            or any(not _number(v) or v < 0 for v in weights.values())):
        return None
    gains = {k: (candidate[k] - value) / max(abs(value), EPS)
             for k, value in baseline.items() if k in candidate}
    norm = sum(weights.get(k, 0) for k in gains)
    if not norm:
        return None
    weighted = sum((weights.get(k, 0) / norm) * x for k, x in gains.items())
    lost = sorted(baseline.keys() - candidate.keys())
    regressed = sorted(k for k, v in gains.items() if v < limit)
    guarded = bool(lost or regressed)
    if policy == "cap" and guarded:
        weighted = min(0, weighted)
    complete = paired and len(gains) == 4 and all(abs(v) >= EPS for v in baseline.values())
    return {
        "expected_gain": weighted, "regressed_boards": regressed, "lost_metrics": lost,
        "guarded": guarded, "paired": paired, "seeds_used": sorted(runs),
        "worst_board_gain": min(gains.values()),
        "mean_gain": mean(gains.values()) if complete else None,
    }


def _l2(task, report, counts, evidence):
    config = task["config"]
    checks = []
    for unit in task["units"]:
        if not unit["new_score"]:
            continue
        extra = unit["extra"]
        if "l2_seed_metrics" not in extra and "l2_seed_baselines" not in config:
            continue
        evidence.extend(unit.get("event_evidence", {}).get("l2_seed_metrics", []))
        evidence.append(unit.get("evidence") or task["evidence"])
        if config.get("_evidence"):
            evidence.append(config["_evidence"])
        scores = compute_scores(extra.get("l2_seed_metrics"), config.get("l2_seed_baselines"),
                                config, fallback=config.get("l2_baseline"))
        if not scores:
            counts["pending"] += 1
            report.issue("M07", "GAIN_INPUT_MISSING", task=task, unit=unit, status="pending")
            continue
        observed = unit["score_result"].get("delta_gain")
        if unit.get("seeds_used") and set(scores["seeds_used"]) != set(unit["seeds_used"]):
            counts["pending"] += 1
            report.issue("M07", "GAIN_SEEDS_MISMATCH", task=task, unit=unit, status="pending",
                         expected=unit["seeds_used"], actual=scores["seeds_used"])
            continue
        match = _same(observed, scores["expected_gain"]) and unit["guarded"] == scores["guarded"]
        scores.update(observed_gain=observed, match=match, key=unit["key"])
        checks.append(scores)
        counts["checked"] += 1
        if not match:
            counts["mismatches"] += 1
            task["conflict"] = True
            report.issue("M07", "GAIN_MISMATCH", task=task, unit=unit,
                         expected={"delta_gain": scores["expected_gain"], "guarded": scores["guarded"]},
                         actual={"delta_gain": observed, "guarded": unit["guarded"]})
        unit["gain_check"] = scores
    if checks:
        task["details"].setdefault("M07", {})["gain_checks"] = checks


def _l2_threshold(task):
    config = task["config"]
    noise = config.get("noise_delta", .002)
    # The native L3 selector consumes the rounded value in the trace.
    threshold = task["raw"].get("significance_delta", config.get("significance_delta", 0))
    if _number(noise) and _number(threshold) and min(noise, threshold) >= 0:
        return max(noise, threshold)
    return None


def _verdict_index(verdicts, report):
    rows = defaultdict(list)
    for row in verdicts:
        if isinstance(row, dict) and ("tree_id" in row) != ("episode_id" in row):
            kind = "tree" if "tree_id" in row else "episode"
            run_id = row.get(f"{kind}_id")
            if isinstance(run_id, str) and run_id:
                rows[kind, run_id].append(row)
                continue
        report.issue("M09", "BAD_L3_VERDICT", evidence=row.get("_evidence") if isinstance(row, dict) else None)
    return rows


def _noise_plan(config, baselines):
    """Use the full baseline series, even when only one candidate seed was run."""
    if not isinstance(baselines, dict) or not baselines:
        return []
    count = config.get("l3_noise_seeds", config.get("noise_seeds", 3))
    paired = _expected_seeds(config, "l3")
    if isinstance(count, list):
        if not all(type(s) is int for s in count) or len(set(count)) != len(count):
            return []
        seeds = [str(s) for s in count]
    else:
        # Native verify-l3 trains the baseline with max(noise_seeds, confirm_seeds).
        candidates = config.get("l3_seeds", config.get("seeds"))
        first = candidates[0] if isinstance(candidates, list) and candidates else config.get("seed", 42)
        if type(first) is not int or type(count) is not int or not 1 <= count <= 10000:
            return []
        seeds = [str(first + i) for i in range(max(count, len(paired)))]
    return seeds if paired.issubset(seeds) else []


def _noise(seeds, baselines, settings):
    if not seeds or not isinstance(settings, dict):
        return None
    gains = []
    for seed in seeds:
        scores = compute_scores({seed: baselines.get(seed)}, {seed: baselines.get(seeds[0])}, settings)
        if scores is None:
            return None
        gains.append(scores["expected_gain"])
    return max(.002, sqrt(2) * stdev(gains)) if len(gains) >= 2 else .002


def _conflicting_results(rows):
    """A failed training can be retried. Two completed measurements must agree."""
    previous = {}
    for row in rows:
        if row.get("verdict") not in ("confirmed", "proxy_overfit"):
            continue
        for key in ("verdict", "l3_seed_metrics", "l3_delta_gain", "l3_regression_guard_triggered",
                    "l3_threshold", "l3_noise"):
            if key not in row:
                continue
            if key in previous:
                if previous[key] != row[key] and not _same(previous[key], row[key]):
                    return True
                continue
            previous[key] = row[key]
    return False


def _l3(task, rows, report):
    """Use the last matching verdict, never the last verdict for an ID alone."""
    raw, config = task["raw"], task["config"]
    threshold = _l2_threshold(task)
    best = raw.get("best_exp_id")
    gain = task.get("delivery_gain")
    info = task["details"]["M09"] = {
        "best_exp_id": best, "l2_threshold": threshold, "l3_verdict": None,
        "eligible": None, "seeds_used": [],
    }

    def pending(code, row=None):
        info["skip_reason"] = code
        info["evidence"] = (row or {}).get("_evidence") or task["evidence"]
        report.issue("M09", code, task=task, status="pending", evidence=info["evidence"])
        return None

    def conflict(code, row, **details):
        task["conflict"] = True
        info["l3_verdict"] = None
        info["skip_reason"] = code
        report.issue("M09", code, task=task, evidence=row.get("_evidence") or task["evidence"], **details)
        return None

    if best == "exp_0":
        info.update(eligible=False, l3_verdict="neutral")
        return None
    if not raw or not isinstance(best, str) or not best or not _number(gain) or threshold is None:
        return pending("L3_ELIGIBILITY_UNKNOWN")
    info["eligible"] = gain > threshold
    if not info["eligible"]:
        info["l3_verdict"] = "neutral"
        return None
    if task.get("conflict") or task.get("delivery_status") != "pass":
        return pending("L3_DELIVERY_UNVERIFIED")
    if not rows:
        return pending("L3_MISSING")
    fingerprint = config.get("l3_fingerprint")
    if not isinstance(fingerprint, str) or not fingerprint.strip():
        return pending("L3_FINGERPRINT_MISSING")
    tree = task["run_kind"] == "tree"
    matches = [r for r in rows if r.get("fingerprint") == fingerprint and r.get("best_exp_id") == best
               and (not tree or (raw.get("best_node_id") and r.get("best_node_id") == raw["best_node_id"]))]
    if not matches:
        return pending("L3_VERSION_MISMATCH", rows[-1])
    for row in matches:
        for name in ("station_id", "base_model"):
            expected = config.get(name) or raw.get(name)
            if expected and name in row and row[name] != expected:
                return pending("L3_VERSION_MISMATCH", row)
        if (("l2_delta_gain" in row and not _same(row["l2_delta_gain"], gain))
                or ("l2_threshold" in row and not _same(row["l2_threshold"], threshold))):
            return pending("L3_VERSION_MISMATCH", row)
    row = matches[-1]
    verdict = row.get("verdict")
    info.update(fingerprint=fingerprint, evidence=row.get("_evidence"))
    if len(matches) > 1:
        info["matching_rows"] = [r["_evidence"] for r in matches if r.get("_evidence")]
        if _conflicting_results(matches):
            return conflict("L3_MULTIPLE_CONFLICTING_VERDICTS", row,
                            matching_rows=info["matching_rows"], actual=[r.get("verdict") for r in matches])
    if verdict == "failed":
        info.update(l3_verdict="failed", failure_kind=row.get("failure_kind"))
        return None
    if verdict not in ("confirmed", "proxy_overfit"):
        return pending("L3_VERDICT_INVALID", row)
    delta = row.get("l3_delta_gain")
    guard = row.get("l3_regression_guard_triggered")
    cut = row.get("l3_threshold")
    if not _number(delta) or not _number(cut) or cut < 0 or type(guard) is not bool:
        return pending("L3_VERDICT_INCOMPLETE", row)
    noise = row.get("l3_noise", 0)
    if (not _number(noise) or noise < 0 or cut < config.get("noise_delta", .002)
            or ("l3_noise" in row and not _same(cut, max(config.get("noise_delta", .002), noise)))
            or (delta > cut and not guard) != (verdict == "confirmed")):
        return conflict("L3_VERDICT_CONFLICT", row)
    runs = row.get("l3_seed_metrics")
    if (not isinstance(runs, dict) or not runs or not _means(list(runs.values()))
            or not all(isinstance(s, str) and s.isascii() and s.isdigit() for s in runs)):
        return pending("L3_VERDICT_INCOMPLETE", row)
    info.update(l3_verdict=verdict, l3_threshold=cut, l3_delta_gain=delta, seeds_used=sorted(runs))
    # Native verify-l3 constructs a fresh proxy config. A weighted or capped
    # search configuration is not automatically inherited by full training.
    settings = config.get("l3_scoring", {})
    baselines = config.get("l3_seed_baselines")
    scores = (compute_scores(runs, baselines, settings)
              if isinstance(settings, dict) else None)
    if scores and (not _same(scores["expected_gain"], delta) or scores["guarded"] != guard):
        return conflict("L3_GAIN_MISMATCH", row)
    seeds = _noise_plan(config, baselines)
    expected_noise = _noise(seeds, baselines, settings)
    info.update(noise_seeds=seeds, expected_noise=expected_noise)
    if expected_noise is None:
        info["noise_check"] = "pending"
        report.issue("M09", "L3_NOISE_UNVERIFIED", task=task, status="pending",
                     evidence=info["evidence"], expected=seeds)
    else:
        expected_cut = max(config.get("noise_delta", .002), expected_noise)
        if (not _same(cut, expected_cut) or ("l3_noise" in row and not _same(noise, expected_noise))
                or (delta > expected_cut and not guard) != (verdict == "confirmed")):
            info["noise_check"] = "fail"
            return conflict("L3_NOISE_MISMATCH", row,
                            expected={"l3_noise": expected_noise, "l3_threshold": expected_cut},
                            actual={"l3_noise": row.get("l3_noise"), "l3_threshold": cut})
        info["noise_check"] = "pass"
    return scores


def _strict(task, stage, report, stats, scores):
    """E2E denominators are all registered tasks, including failed or missing ones."""
    raw, config = task["raw"], task["config"]
    unit = task.get("delivery_unit")
    info = task["details"].setdefault("E2E", {})[stage] = {"win": False, "mean_gain": None}

    def missing(reason):
        stats["pending"] += 1
        info.update(win=None, pending=reason)

    if raw.get("best_exp_id") == "exp_0" or task.get("status") in ("failed", "interrupted"):
        return
    if (not unit or task.get("delivery_status") != "pass" or unit["source_status"] != "pass"
            or task.get("status") == "quarantined" or task.get("conflict")):
        return missing("DELIVERY_UNVERIFIED")
    if stage == "L3":
        m09 = task["details"]["M09"]
        if m09["l3_verdict"] in ("failed", "neutral"):
            return
        if m09["l3_verdict"] is None:
            return missing(m09.get("skip_reason"))
        if m09["noise_check"] != "pass":
            return missing("L3_NOISE_UNVERIFIED")
        confirmed = m09["l3_verdict"] == "confirmed"
    else:
        confirmed = unit["confirmation_state"] == "confirmed"
        if unit["confirmation_state"] in ("disabled", "not_triggered", "error"):
            return
        if not scores or not scores["match"] or unit["confirmation_state"] == "unknown":
            return missing("L2_GAIN_UNVERIFIED")
    seeds = _expected_seeds(config, stage.lower())
    if not scores or not seeds or seeds != set(scores["seeds_used"]) or scores["mean_gain"] is None:
        report.issue("E2E", "PAIRED_EVIDENCE_INCOMPLETE", task=task, unit=unit,
                     expected=sorted(seeds), actual=scores and scores["seeds_used"],
                     stage=stage, status="pending")
        return missing("PAIRED_EVIDENCE_INCOMPLETE")
    threshold = _l2_threshold(task)
    limit = config.get("regression_threshold", -.01)
    if threshold is None or not _number(limit):
        return missing("THRESHOLD_MISSING")
    if stage == "L3":
        threshold = max(threshold, m09["l3_threshold"])
    station = config.get("station_id") or raw.get("station_id")
    if not isinstance(station, str) or not station.strip():
        return missing("STATION_MISSING")
    gain = scores["mean_gain"]
    stats["stations"][station].append(gain)
    win = confirmed and not scores["guarded"] and scores["worst_board_gain"] >= limit and gain > threshold
    info.update(mean_gain=gain, win=win, threshold=threshold)
    stats["wins"] += int(win)
    if stage == "L3":
        task["strict_l3"] = win


def _sources(tasks, stage):
    refs = []
    for task in tasks:
        if stage == "L3":
            info = task["details"]["M09"]
            refs.extend(info.get("matching_rows") or [info.get("evidence")])
        else:
            unit = task.get("delivery_unit") or {}
            refs.extend(unit.get("event_evidence", {}).get("l2_seed_metrics", []))
        refs.extend([task.get("evidence"), task["config"].get("_evidence")])
    return [r for r in refs if r]


def audit_evidence(tasks, verdicts, report, *, case_labels=()):
    """Add metrics only for requested evidence groups. Empty lists still count as requested."""
    checks = Counter()
    gain_evidence = []
    stages = {}
    if any("l2_seed_baselines" in t["config"] for t in tasks):
        stages["L2"] = {"stations": defaultdict(list), "wins": 0, "pending": 0}
    if verdicts is not None:
        index = _verdict_index(verdicts, report)
        stages["L3"] = {"stations": defaultdict(list), "wins": 0, "pending": 0}
    for task in tasks:
        task["strict_l3"] = False
        _l2(task, report, checks, gain_evidence)
        l3 = _l3(task, index.get((task["run_kind"], task["run_id"])), report) if verdicts is not None else None
        for stage, stats in stages.items():
            delivery = task.get("delivery_unit") or {}
            _strict(task, stage, report, stats, l3 if stage == "L3" else delivery.get("gain_check"))
    audit_supplemental(tasks, report, case_labels=case_labels)
    if checks:
        report.value("M07", "gain_mismatches", checks["mismatches"] if checks["checked"] else None,
                     source="extra", pending=checks["pending"], evidence=gain_evidence)
    if verdicts is not None:
        eligible = [t for t in tasks if t["details"]["M09"]["eligible"]]
        assessed = [t for t in eligible if t["details"]["M09"]["l3_verdict"] in ("confirmed", "proxy_overfit")]
        counts = Counter(t["details"]["M09"]["l3_verdict"] for t in eligible)
        confirmed = counts["confirmed"]
        judged = confirmed + counts["proxy_overfit"]
        report.ratio("M09", "l3_confirmation", confirmed, judged, source="retrain",
                     evidence=_sources(assessed, "L3"))
        refs = _sources(eligible, "L3")
        report.ratio("M09", "l3_coverage", judged, len(eligible), pending=counts[None], source="retrain", evidence=refs)
        report.ratio("M09", "l3_yield", confirmed, len(eligible), pending=counts[None], source="retrain", evidence=refs)
    for stage, stats in stages.items():
        means = [mean(values) for values in stats["stations"].values()]
        source = "retrain" if stage == "L3" else "extra"
        paired = [t for t in tasks if t["details"]["E2E"][stage]["mean_gain"] is not None]
        report.value("E2E", "mean_gain", mean(means) if means else None, unit="ratio",
                     group={"stage": stage}, source=source, evidence=_sources(paired, stage))
        if report.scope == "registered":
            report.ratio("E2E", "vir", stats["wins"], len(tasks), pending=stats["pending"],
                         group={"stage": stage}, source=source, evidence=_sources(tasks, stage))
