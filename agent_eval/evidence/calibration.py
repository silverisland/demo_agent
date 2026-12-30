"""Recompute calibration rankings from recorded runs, never from reported gains."""
from __future__ import annotations

from collections import defaultdict
from math import isclose, sqrt
from statistics import mean

from ..core import as_dict, finite, identifier
from .verification import compute_scores

LIMITS = {"min_spearman": ("spearman_rho", .75),
          "min_pairwise": ("pairwise_agreement_outside_noise", .85),
          "min_candidates": ("common_candidates", 6),
          "min_comparable_pairs": ("comparable_pairs", 10)}


def _ranks(values):
    positions = defaultdict(list)
    for rank, value in enumerate(sorted(values), 1):
        positions[value].append(rank)
    ranks = {value: mean(indices) for value, indices in positions.items()}
    return [ranks[value] for value in values]


def _statistics(short, full, noise):
    center = (len(short) + 1) / 2
    a, b = ([r - center for r in _ranks(scores)] for scores in (short, full))
    norm = sqrt(sum(r*r for r in a) * sum(r*r for r in b))
    rho = sum(x*y for x, y in zip(a, b)) / norm if norm else None
    pairs = agree = 0
    for i, gain in enumerate(full):
        for j in range(i):
            diff = gain - full[j]
            if abs(diff) > noise:
                pairs += 1
                agree += (short[i] - short[j]) * diff > 0
    regret = max(full) - full[short.index(max(short))] if full else None
    return dict(common_candidates=len(short), comparable_pairs=pairs,
                spearman_rho=rho, pairwise_agreement_outside_noise=agree / pairs if pairs else None,
                top1_regret=regret)


def _names(items, field):
    if not isinstance(items, list):
        return []
    names = [identifier(as_dict(item).get(field)) for item in items]
    if None in names or len(set(names)) != len(names):
        return []
    return names


def _budget_differences(plan, actual):
    """Compare only budget settings, not the reported ranking next to them."""
    fields = []
    if "epochs" in plan or "max_steps" in plan:
        fields.extend(("epochs", "max_steps"))
    if "timeout_s" in plan:
        fields.append("timeout_s")
    diff = {}
    for key in fields:
        expected, observed = plan.get(key), actual.get(key)
        if expected != observed or (expected is not None and not (finite(expected) and finite(observed))):
            diff[key] = {"expected": expected, "actual": observed}
    if fields or "overrides" in plan:
        expected, observed = plan.get("overrides") or {}, actual.get("overrides") or {}
        if expected != observed:
            diff["overrides"] = {"expected": expected, "actual": observed}
    return diff


def _index(data, cfg, saved, report):
    """The native report omits run fingerprints. Never combine ambiguous versions."""
    rows = defaultdict(list)
    seed = cfg.get("seed", saved.get("seed", 42))
    model = cfg.get("base_model", saved.get("base_model"))
    for row in data["runs"]:
        if not isinstance(row, dict):
            report.issue("M09", "BAD_CALIBRATION_ROW")
            continue
        if row.get("seed") != seed or (model and row.get("base_model") != model):
            continue
        key = identifier(row.get("candidate_id")), identifier(row.get("budget_name"))
        if None in key:
            report.issue("M09", "BAD_CALIBRATION_ROW", evidence=row.get("_evidence"))
            continue
        rows[key].append(row)
    return rows


def _measure(rows, expected, candidate, budget, report):
    fingerprints = {identifier(r.get("fingerprint")) for r in rows}
    if expected is None and len(fingerprints) == 1:
        expected = next(iter(fingerprints))
    valid = [r for r in rows if r.get("fingerprint") == expected] if identifier(expected) else []
    # A successful measurement is reused on resume, failed ones can be retried.
    selected = next((r for r in reversed(valid) if r.get("ok") is True), valid[-1] if valid else None)
    if selected is not None:
        if selected.get("ok") is False:
            return {}, False
        duration = selected.get("duration_s")
        if (selected.get("ok") is True and finite(duration) and 0 <= duration < 1e100
                and isinstance(selected.get("metrics"), dict)):
            return selected, False
    report.issue("M09", "CALIBRATION_RUN_UNVERIFIED", candidate=candidate, budget=budget,
                 evidence=rows[-1].get("_evidence") if rows else None, status="pending")
    return {}, True


def audit_calibration(data, report):
    """Audit a runs.jsonl/report.json pair and optional independent settings."""
    saved, cfg = as_dict(data.get("report")), as_dict(data.get("config"))
    actual = saved.get("l2_budgets")
    budgets = _names(cfg.get("l2_budgets", actual), "name")
    full = identifier(as_dict(cfg.get("l3_budget", saved.get("l3_budget"))).get("name", "l3"))
    candidates = _names(cfg.get("candidates", saved.get("candidates")), "id")
    if "candidates" in cfg and cfg["candidates"] == []:
        candidates = ["exp_0"]
    if candidates and "exp_0" not in candidates:
        candidates.insert(0, "exp_0")
    thresholds = as_dict(saved.get("thresholds"))
    limits = {field: cfg.get(key, thresholds.get(key, default))
              for key, (field, default) in LIMITS.items()}
    noise = cfg.get("noise_delta", saved.get("noise_delta", .002))
    if (not candidates or not budgets or not full or full in budgets or not isinstance(data.get("runs"), list)
            or not all(finite(x) and x >= 0 for x in [noise, *limits.values()])
            or any(type(limits[k]) is not int or limits[k] < n for k, n in
                   (("common_candidates", 2), ("comparable_pairs", 1)))):
        report.issue("M09", "CALIBRATION_INPUT_INVALID", status="pending")
        return
    candidates = ["exp_0"] + [name for name in candidates if name != "exp_0"]
    reported = {r["name"]: r for r in actual} if _names(actual, "name") else {}
    changes = {}
    for plan in cfg.get("l2_budgets", []):
        name = plan["name"]
        diff = _budget_differences(plan, reported.get(name, {}))
        if diff:
            changes[name] = diff
    diff = _budget_differences(as_dict(cfg.get("l3_budget")), as_dict(saved.get("l3_budget")))
    if diff:
        changes[full] = diff
    config_sources = [r["_evidence"] for r in (saved, cfg) if r.get("_evidence")]
    if (_names(actual, "name") != budgets or _names(saved.get("candidates"), "id") != candidates
            or full != as_dict(saved.get("l3_budget")).get("name")
            or any(key in cfg and cfg[key] != saved.get(key) for key in
                   ("base_model", "station_id", "seed", "noise_delta"))
            or any(key in cfg and cfg[key] != thresholds.get(key) for key in LIMITS) or changes):
        report.issue("M09", "CALIBRATION_CONFIG_MISMATCH", budget_differences=changes,
                     evidence=saved.get("_evidence"))
        report.value("M09", "recommended_budget", None, unit="name", source="retrain",
                     pending=1, evidence=config_sources)
        return
    rows = _index(data, cfg, saved, report)
    fingerprints = as_dict(cfg.get("fingerprints"))
    gains, durations, incomplete, sources = {}, {}, set(), {}
    for budget in [full, *budgets]:
        base = None
        for candidate in candidates:
            expected = as_dict(fingerprints.get(candidate)).get(budget)
            row, missing = _measure(rows[candidate, budget], expected, candidate, budget, report)
            if missing:
                incomplete.add(budget)
            if row.get("_evidence"):
                sources[candidate, budget] = row["_evidence"]
            if candidate == "exp_0":
                base = row.get("metrics")
            if row and base:
                scores = compute_scores({"0": row["metrics"]}, {"0": base}, {})
                if scores:
                    gains[candidate, budget] = scores["expected_gain"]
                    durations[candidate, budget] = row["duration_s"]
                elif candidate == "exp_0":
                    incomplete.add(budget)
                    report.issue("M09", "CALIBRATION_BASELINE_INVALID", budget=budget, status="pending")
    if ("exp_0", full) not in gains:
        report.issue("M09", "CALIBRATION_L3_BASELINE_MISSING", status="pending")
        return

    eligible = []
    for name in budgets:
        if name in incomplete or full in incomplete:
            continue
        common = [c for c in candidates if (c, name) in gains and (c, full) in gains]
        refs = [sources[c, b] for c in common for b in (name, full) if (c, b) in sources] + config_sources
        result = _statistics([gains[c, name] for c in common], [gains[c, full] for c in common], noise)
        result["mean_duration_s"] = mean(durations[c, name] for c in common) if common else None
        claimed = reported.get(name, {})
        for field, value in result.items():
            other = claimed.get(field)
            unit = "count" if field in ("common_candidates", "comparable_pairs") else "ratio"
            if field == "mean_duration_s":
                unit = "seconds"
            elif field == "spearman_rho":
                unit = "correlation"
            if field == "pairwise_agreement_outside_noise":
                pairs = result["comparable_pairs"]
                report.ratio("M09", field, round((value or 0) * pairs), pairs,
                             group={"budget": name}, source="retrain", evidence=refs)
            else:
                report.value("M09", field, value, group={"budget": name}, unit=unit, source="retrain",
                             evidence=refs)
            matches = other is None if value is None else finite(other) and isclose(value, other, abs_tol=1e-8)
            if field not in claimed or not matches:
                report.issue("M09", "CALIBRATION_METRIC_MISMATCH", budget=name, field=field,
                             expected=value, actual=other)
        passed = all(result[k] is not None and result[k] >= limit for k, limit in limits.items())
        reasons = claimed.get("rejected_because")
        if not isinstance(reasons, list) or bool(reasons) == passed:
            report.issue("M09", "CALIBRATION_ELIGIBILITY_MISMATCH", budget=name, expected=passed)
        if passed:
            eligible.append((name, result["mean_duration_s"]))
    chosen = min(eligible, key=lambda item: item[1])[0] if eligible and not incomplete else None
    report.value("M09", "recommended_budget", chosen, unit="name", source="retrain",
                 pending=int(bool(incomplete)), evidence=config_sources + list(sources.values()))
    if not incomplete and ("recommended_budget" not in saved or saved["recommended_budget"] != chosen):
        report.issue("M09", "CALIBRATION_RECOMMENDATION_MISMATCH",
                     expected=chosen, actual=saved.get("recommended_budget"))
