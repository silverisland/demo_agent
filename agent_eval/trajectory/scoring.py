"""M07/M10. Reconstruct branch-local versions, then verify claims in both directions."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from statistics import mean

from ..core import as_dict, finite, identifier

BASE = "exp_0"
MODES = ("l2", "l2_hpo")


def close(a, b):
    return finite(a) and finite(b) and abs(a - b) <= 1e-6


@dataclass(frozen=True)
class Version:
    parent: str = ""
    written: bool = False
    passed: bool | None = None  # None means no L1 evidence. False is an observed failed check.
    score: dict | None = None


def _confirmation(t, u, report):
    result, seg, cfg = u["score_result"], u["segment"], t["config"]
    confirmed = result.get("confirmed_multi_seed", seg.get("confirmed_multi_seed"))
    scores = as_dict(result.get("seed_scores", seg.get("seed_scores")))
    seeds = cfg.get("seeds")
    if not isinstance(seeds, list) or not seeds:
        start, number = cfg.get("seed", 42), cfg.get("confirm_seeds")
        if type(start) is int and type(number) is int and 0 < number <= 10000:
            seeds = list(range(start, start + number))
        else:
            seeds = []
    expected = {str(k) for k in seeds if type(k) is int}
    complete = len(expected) == len(seeds) and len(expected) > 1 and set(scores) == expected
    complete = complete and all(finite(x) for x in scores.values())
    u["seeds_used"] = sorted(scores)
    extra = u["extra"]
    threshold = extra.get("gain_to_beat")
    first = extra.get("first_delta_gain")
    started = extra.get("confirmation_started")
    error = bool(result.get("confirmation_error") or extra.get("confirmation_error"))
    multi = len(expected) == len(seeds) and len(expected) > 1
    required = None
    if multi and finite(first) and finite(threshold):
        if first <= threshold or extra.get("first_guarded") is True:
            required = False
        elif extra.get("first_guarded") is False:
            required = True
    disabled = cfg.get("confirm_seeds") == 1 or len(expected) == 1
    observed = error or len(scores) > 1
    u["confirmation_required"] = False if disabled else required
    u["confirmation_started"] = True if observed else started if type(started) is bool else None
    if observed and started is False:
        report.issue("M07", "CONFIRMATION_CONFLICT", task=t, unit=u, expected=True, actual=False)
        t["conflict"] = True
    if error:
        report.issue("M07", "CONFIRMATION_ERROR", task=t, unit=u)
        return "error"
    if required is True and started is False and not observed:
        report.issue("M07", "CONFIRMATION_NOT_STARTED", task=t, unit=u, expected=True, actual=False)
        return "not_triggered"
    if confirmed is True:
        if not complete:
            report.issue("M07", "SEEDS_UNVERIFIED", task=t, unit=u, status="pending",
                         expected=sorted(expected), actual=sorted(scores))
            return "unknown"
        if u["guarded"] or (finite(threshold) and u["gain"] <= threshold):
            report.issue("M07", "CONFIRMATION_CONFLICT", task=t, unit=u)
            t["conflict"] = True
            return "refuted"
        return "confirmed"
    if confirmed is False and complete:
        return "refuted"
    if disabled and confirmed is None:
        return "disabled"
    if not observed and started is not True and required is False:
        return "not_triggered"
    return "unknown"


def _source_problem(t, u, report, fail, *, expected=None, actual=None):
    u["source_status"] = "fail" if fail else "pending"
    if fail:
        t["conflict"] = True
    else:
        t["uncertain"] = True
    report.issue("M10", "SCORE_CONFLICT" if fail else "SCORE_SOURCE_MISSING", task=t,
                 unit=u, status=u["source_status"], expected=expected, actual=actual)


def _nearest(versions, exp):
    seen = set()
    while exp in versions and exp not in seen and exp != BASE:
        seen.add(exp)
        version = versions[exp]
        if version.score is not None:
            return version.score
        exp = version.parent
    return None


def _scan(t, u, versions, current, report, counts):
    seg, node = u["segment"], u["node"]
    claims, failures = [], []
    inherited = set(versions)
    for call in u["calls"]:
        args = call["args"] or {}
        result = as_dict((call["response"] or {}).get("result"))
        mode = args.get("mode")
        exp = identifier(result.get("exp_id"))
        parent = identifier(result.get("parent_exp_id"))
        target = identifier(args.get("exp_id")) or current
        if not call["ok"]:
            if call["error"] in ("L2_RUN_FAILED", "L2_HPO_FAILED"):
                failures.append(target)
            if (call["name"] == "verify_and_run" and mode == "l1" and target == current
                    and target in versions and call["error"] in ("AST_SYNTAX_ERROR", "L1_CONTRACT_FAILED")):
                versions[target] = replace(versions[target], passed=False)
            continue
        if call["name"] == "apply_patch" and exp:
            if exp in versions:
                t["conflict"] = True
                report.issue("M10", "BROKEN_LINEAGE", task=t, unit=u, actual=exp)
                continue
            valid = parent in versions and versions[parent].written
            if valid and current in versions and current != parent:
                t["conflict"] = True
                report.issue("M10", "BROKEN_LINEAGE", task=t, unit=u, expected=current, actual=parent)
                valid = False
            versions[exp] = Version(parent or "", valid)
            current = exp
        elif call["name"] == "rollback_or_finish":
            if result.get("mode") == "rollback":
                current = identifier(result.get("restored_exp_id")) or current
            elif result.get("mode") == "finish" and t["run_kind"] == "episode":
                t["finish_result"] = result
                t["finish_request"] = args
        elif call["name"] == "verify_and_run":
            if mode == "l1" and result.get("mode") == "l1" and exp == target and exp in versions:
                if current == target and type(result.get("l1_passed")) is bool:
                    versions[exp] = replace(versions[exp], passed=result["l1_passed"])
            elif mode in MODES or result.get("mode") in MODES:
                # Freeze prerequisites at the call. A later write or L1 check
                # cannot repair an earlier score's evidence retroactively.
                stale = target != current
                reused = mode == "l2_hpo" and exp in versions
                if mode == "l2_hpo" and exp and exp not in versions:
                    base = versions.get(parent, Version())
                    valid = base.written and (parent == BASE or
                            (base.score is not None and base.score["source_status"] == "pass"))
                    versions[exp] = Version(parent or "", valid, base.passed)
                    current = exp
                claims.append((call, result, target, versions.get(exp, Version()), stale, reused))
    exp = identifier(seg.get("exp_id")) or identifier(node.get("exp_id"))
    score = seg.get("delta_gain", node.get("delta_gain"))
    orphans = u["orphan_scores"]
    counts["successful_scores"] += len(claims)
    u["paired_scores"] = len(claims)
    if not claims and not orphans and score is None and "marginal_gain" not in node:
        return current
    if claims:
        call, result, target, version, stale, reused = claims[0]
    else:
        call, result, target, stale, reused = {}, {}, None, False, False
        if orphans:
            exp = identifier(orphans[0].get("exp_id")) or exp
            if score is None:
                score = orphans[0].get("delta_gain")
        version = versions.get(exp, Version())
    request = call.get("args") or {}
    mode = result.get("mode")
    version_id = identifier(result.get("exp_id")) or exp
    tree = t["run_kind"] == "tree"
    retest = bool(node.get("is_retest") or (tree and version_id in inherited)
                  or version.score is not None)
    candidate = bool(version_id != BASE and not retest)
    u["declared"] = candidate
    if candidate:
        counts["declared"] += 1
    u["score_result"] = result
    u["kind"] = "hpo" if mode == "l2_hpo" else "arch"
    u["exp_id"] = version_id
    u["gain"] = result.get("delta_gain")
    u["guarded"] = bool(result.get("regression_guard_triggered") or node.get("regression_guard_triggered")
                        or seg.get("failure_tag") == "BOARD_REGRESSION")
    u["significance_delta"] = next((x for x in (result.get("significance_threshold"),
                                 t["config"].get("significance_delta"), t["raw"].get("significance_delta"))
                                 if finite(x)), None)
    if not claims:
        if version.score and close(score, version.score["gain"]) and "marginal_gain" not in node:
            u["source_status"] = version.score["source_status"]
            return current
        failed_only = bool(exp and failures and (exp in failures or seg.get("trial_kind") == "hpo")
                           and version.score is None)
        _source_problem(t, u, report, failed_only or bool(version.score), actual=score)
        return current

    expected_id = result.get("parent_exp_id") if mode == "l2_hpo" else result.get("exp_id")
    fields = [(request.get("mode"), mode), (seg.get("exp_id"), result.get("exp_id")),
              (request.get("exp_id"), expected_id)]
    if tree:
        fields.append((node.get("exp_id"), version_id))
    conflicts = len(claims) > 1 or reused or any(a is not None and b is not None and a != b for a, b in fields)
    conflicts |= any(finite(x) and finite(u["gain"]) and not close(x, u["gain"])
                     for x in (seg.get("delta_gain"), node.get("delta_gain")))
    for key in ("confirmed_multi_seed", "seed_scores"):
        if key in seg and key in result and seg[key] != result[key]:
            conflicts = True
    parent_score = _nearest(versions, version.parent)
    parent_gain = parent_score["gain"] if parent_score else 0.0
    if finite(u["gain"]):
        u["marginal_gain"] = u["gain"] - parent_gain
    if tree and candidate and finite(node.get("marginal_gain")) and finite(u["marginal_gain"]):
        # Missing parent scores are missing evidence, not proof of falsification.
        if parent_score is not None or node.get("parent_exp_id") == BASE:
            conflicts |= not close(node["marginal_gain"], u["marginal_gain"])
    if mode == "l2_hpo" and finite(result.get("gain_over_parent")):
        base = versions.get(version.parent)
        if base and (base.score or version.parent == BASE) and finite(u["gain"]):
            measured = base.score["gain"] if base.score else 0.0
            u["hpo_gain"] = u["gain"] - measured
            conflicts |= not close(u["hpo_gain"], result["gain_over_parent"])
    if mode in MODES and seg.get("trial_kind") and seg["trial_kind"] != u["kind"]:
        conflicts = True
    if conflicts:
        _source_problem(t, u, report, True, expected=u["gain"], actual=score)
        return current

    consistent = (mode in MODES and mode == request.get("mode") and identifier(result.get("exp_id"))
                  and seg.get("exp_id") == version_id and seg.get("fold_reason") == "l2_result"
                  and close(seg.get("delta_gain"), u["gain"]) and bool(expected_id)
                  and (not tree or (node.get("exp_id") == version_id
                                    and close(node.get("delta_gain"), u["gain"]))))
    if consistent:
        counts["consistent"] += 1
    measured = bool(consistent and (not tree or not candidate or finite(node.get("marginal_gain"))))
    u["new_score"] = measured and candidate
    if not measured:
        _source_problem(t, u, report, False)
        return current
    u["confirmation_state"] = _confirmation(t, u, report)
    if version.passed is False or (stale and version.written and not t["uncertain"]):
        _source_problem(t, u, report, True, expected="current workspace with passing L1", actual=version_id)
    elif stale or not version.passed or not version.written or target != expected_id or (
            tree and candidate and node.get("l1_passed") is not True):
        _source_problem(t, u, report, False)
    else:
        u["source_status"] = "pass"
        if candidate:
            counts["traceable"] += 1
    if version_id in versions and version.score is None:
        versions[version_id] = replace(versions[version_id], score=u)
    if parent_score:
        u["ancestor_key"] = parent_score["key"]
    return current


def _eligible(t, u):
    """Automatic delivery follows ToolContext.is_effective and the tree's _gained."""
    result, seg = u["score_result"], u["segment"]
    if result.get("confirmed_multi_seed", seg.get("confirmed_multi_seed")) is False:
        return False
    if u["confirmation_state"] in ("error", "refuted"):
        return False
    unresolved_digest = False
    if t["run_kind"] == "tree":
        if (u["guarded"] or u["node"].get("error") or u["node"].get("is_retest")
                or seg.get("failure_tag") in ("UNCONFIRMED_NOISE", "BOARD_REGRESSION")):
            return False
        base = identifier(u["extra"].get("base_code_digest"))
        if u["kind"] != "hpo":
            digest = identifier(u["extra"].get("code_digest"))
            if base and digest:
                if base == digest:
                    return False
            elif t["raw"]["mode"] == "rollout_tree" and u is not t["delivery_unit"]:
                # One successful edit cannot be a no-op. Several edits to
                # the same files may have restored the parent byte for byte.
                paths = Counter(identifier((c["args"] or {}).get("file_path")) for c in u["calls"]
                                if c["name"] == "apply_patch" and c["ok"])
                unresolved_digest = bool(paths and min(paths.values()) > 1)
    delta = u["significance_delta"]
    if not finite(delta):
        return None
    # Only the top-level trace threshold is rounded to four decimal places.
    if (not finite(result.get("significance_threshold")) and not finite(t["config"].get("significance_delta"))
            and abs(u["gain"] - delta) <= .00005):
        return None
    if u["gain"] <= delta:
        return False
    return None if unresolved_digest else True


def _automatic_delivery(t, chosen):
    # Stable order within a depth is the runner's branch order, including ties.
    winner, best_key, undecided = None, (0.0, 0), []
    for position, u in enumerate(t["units"], 1):
        if not u["new_score"]:
            continue
        eligible = _eligible(t, u)
        if eligible is False:
            if u is chosen:
                return "fail", {"ineligible": u["key"]}
            continue
        key = (u["gain"], -position)
        if eligible is None or u["source_status"] != "pass":
            undecided.append(key)
        elif key > best_key:
            winner, best_key = u, key
    if undecided and max(undecided) > best_key:
        return "pending", None
    expected = dict(exp_id=winner["exp_id"] if winner else BASE, gain=best_key[0])
    if t["run_kind"] == "tree":
        expected["node_id"] = winner["key"] if winner else t["raw"].get("root_node_id", "root")
    return ("pass" if chosen is winner else "fail"), expected


def _delivery(t, by_key, versions, report):
    raw = t["raw"]
    best = identifier(raw.get("best_exp_id"))
    tree = t["run_kind"] == "tree"
    finish = t.get("finish_result", {})
    chosen = by_key.get(raw.get("best_node_id")) if tree else versions.get(best, Version()).score
    if not tree and best == BASE:
        chosen = None  # A measured baseline is never a new-model delivery.
    path = []
    if tree:
        cursor = chosen
        while cursor:
            path.append(cursor["key"])
            cursor = by_key.get(cursor["parent"])
        path.reverse()
    else:
        path = list(by_key)
    t["delivery_path"] = path
    t["delivery_unit"] = chosen
    t["delivery_gain"] = 0.0 if best == BASE else (chosen or {}).get("gain")
    mismatch = False
    if tree:
        if chosen is None:
            mismatch = best is not None and best != BASE
        else:
            mismatch = bool(best and chosen["node"].get("exp_id") and chosen["node"].get("exp_id") != best)
    status = "pass"
    if finish:
        targets = (best, identifier(finish.get("best_exp_id")), identifier(t["finish_request"].get("target_exp_id")))
        mismatch |= len(set(targets) - {None}) > 1
        if not all(targets):
            status = "pending"
    if not best or (best != BASE and (not chosen or chosen["source_status"] != "pass"
                                       or not chosen["new_score"])):
        status = "pending"
    if not tree and not finish and (raw.get("termination_reason") == "finish"
                                    or any(u["segment"].get("fold_reason") == "finish" for u in t["units"])):
        status = "pending"
    reported = raw.get("best_delta_gain") if tree else finish.get("delta_gain")
    if tree and not finite(reported):
        status = "pending"
    if (tree or best != BASE) and finite(reported) and finite(t["delivery_gain"]):
        mismatch |= not close(reported, t["delivery_gain"])
    if mismatch:
        status = "fail"
        t["conflict"] = True
        report.issue("M10", "DELIVERY_CONFLICT", task=t, expected=best, actual=reported)
    elif not finish and status == "pass":
        status, expected = _automatic_delivery(t, chosen)
        if status == "fail":
            t["conflict"] = True
            report.issue("M10", "BEST_MISMATCH", task=t, expected=expected,
                         actual=dict(exp_id=best, node_id=raw.get("best_node_id"), gain=t["delivery_gain"]))
    if status == "pending":
        report.issue("M10", "DELIVERY_SOURCE_MISSING", task=t, status="pending")
    t["delivery_status"] = status
    arch = hpo = 0.0
    cursor = chosen
    seen = set()
    while cursor and cursor["key"] not in seen:
        seen.add(cursor["key"])
        if cursor["source_status"] != "pass" or not finite(cursor.get("marginal_gain")):
            break
        if cursor.get("kind") == "hpo":
            hpo += cursor["marginal_gain"]
        else:
            arch += cursor["marginal_gain"]
        cursor = by_key.get(cursor.get("ancestor_key"))
    t["details"]["M07"] = {"delta_arch": arch, "delta_hpo": hpo, "delivery_gain": t["delivery_gain"]}
    t["details"]["M10"]["delivery_status"] = status


def audit_scores(tasks, report):
    counts = Counter()
    new, trees = [], []
    for t in tasks:
        if not t["raw"]:
            continue
        tree = t["run_kind"] == "tree"
        if tree:
            trees.append(t["details"]["M08"])
        versions = {BASE: Version(written=True, passed=True)}
        states, by_key = {}, {}
        current = BASE
        local = Counter()
        for u in t["units"]:
            if tree:
                parent = u["parent"]
                versions = dict(states[parent]) if parent is not None else {BASE: Version(written=True, passed=True)}
                inherited = identifier(by_key[parent]["node"].get("exp_id")) if parent is not None else BASE
                declared = identifier(u["node"].get("parent_exp_id"))
                if inherited and declared and inherited != declared:
                    t["conflict"] = True
                    report.issue("M10", "BROKEN_LINEAGE", task=t, unit=u, expected=inherited, actual=declared)
                current = inherited or declared or BASE
            current = _scan(t, u, versions, current, report, local)
            if tree:
                states[u["key"]] = versions
            elif u["segment"].get("fold_reason") == "l1_exhausted":
                # SolarEvo restores the last passing write, or the segment's starting version.
                current = identifier(u["segment"].get("parent_exp_id")) or BASE
                for c in u["calls"]:
                    reply = as_dict((c["response"] or {}).get("result"))
                    if c["ok"] and reply.get("mode") == "l1" and reply.get("l1_passed") is True:
                        current = identifier(reply.get("exp_id")) or current
            by_key[u["key"]] = u
        _delivery(t, by_key, versions, report)
        scored = [u for u in t["units"] if u["new_score"]]
        new.extend(scored)
        hpo_only = bool(scored and all(u["kind"] == "hpo" for u in scored))
        t["details"]["M10"].update(scores=dict(local), new_scores=len(scored), hpo_only=hpo_only)
        counts.update(local)
        counts["effective"] += bool(scored)
        counts["hpo_only"] += hpo_only
        if identifier(t["raw"].get("best_exp_id")) not in (None, BASE):
            counts["delivered"] += 1
            counts["traceable_delivery"] += t["delivery_status"] == "pass"
    report.ratio("M10", "effective_experiment", counts["effective"], len(tasks),
                 evidence=[t["evidence"] for t in tasks])
    report.ratio("M10", "score_consistency", counts["consistent"], counts["successful_scores"],
                 evidence=[u["evidence"] for t in tasks for u in t["units"] if u.get("paired_scores")])
    report.ratio("M10", "score_traceability", counts["traceable"], counts["declared"],
                 evidence=[u["evidence"] for t in tasks for u in t["units"] if u.get("declared")])
    report.ratio("M10", "delivery_traceable", counts["traceable_delivery"], counts["delivered"],
                 evidence=[t["evidence"] for t in tasks if identifier(t["raw"].get("best_exp_id")) not in (None, BASE)])
    report.counts.update(counts)
    confirmed = Counter(u["confirmation_state"] for u in new)
    missed = [u for u in new if u["confirmation_required"] is True and u["confirmation_started"] is False]
    started = sum(u["confirmation_started"] is True for u in new)
    evidence = [u["evidence"] for u in new]
    for u in new:
        for field in ("first_delta_gain", "gain_to_beat", "first_guarded", "confirmation_started",
                      "confirmation_error"):
            evidence.extend(u.get("event_evidence", {}).get(field, []))
    report.counts.update(confirmation_started=started, confirmation_error=confirmed["error"],
                         confirmation_required=sum(u["confirmation_required"] is True for u in new),
                         confirmation_confirmed=confirmed["confirmed"], confirmation_missed=len(missed))
    report.ratio("M07", "confirmation_rate", confirmed["confirmed"], started,
                 pending=confirmed["unknown"], source="extra", evidence=evidence)
    report.value("M07", "confirmation_missed", len(missed),
                 pending=confirmed["unknown"], source="extra", evidence=evidence)
    hpo = [u for u in new if finite(u.get("hpo_gain")) and u["source_status"] == "pass"]
    report.value("M07", "hpo_gain", mean(u["hpo_gain"] for u in hpo) if hpo else None, unit="ratio",
                 evidence=[u["evidence"] for u in hpo])
    if trees or report.counts["tree_errors"]:
        tree_refs = [t["evidence"] for t in tasks if t["run_kind"] == "tree" and t.get("seen")]
        report.value("M08", "tree_errors", sum(t["tree_errors"] for t in trees) + report.counts["tree_errors"],
                     evidence=tree_refs)
        report.value("M08", "budget_violations", sum(t["budget_violated"] is True for t in trees)
                     if any(t["budget_violated"] is not None for t in trees) else None,
                     pending=sum(t["budget_violated"] is None for t in trees), evidence=tree_refs)
