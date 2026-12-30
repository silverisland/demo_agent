"""Independent replay of SolarEvo's default reward and sibling/global advantages."""

from __future__ import annotations

import math
from collections import defaultdict
from statistics import fmean, pvariance


def truncated(unit):
    node, segment = unit["node"], unit["segment"]
    return (not segment or bool(node.get("error"))
            or segment.get("failure_tag") == "BUDGET_EXHAUSTED"
            or segment.get("fold_reason") == "not_selected")


def _net_gain(unit):
    node = unit["node"]
    gain = node.get("marginal_gain")
    if gain is None:
        return None
    if type(gain) not in (float, int) or not math.isfinite(gain):
        raise ValueError("invalid marginal gain")
    if node.get("regression_guard_triggered") or unit["segment"].get("failure_tag") == "UNCONFIRMED_NOISE":
        return 0.0
    return gain


def _reward(unit, index, delta):
    if not unit["node"].get("l1_passed") or _net_gain(unit) is None:
        return -2.0
    arch, hpo = [], []
    current = unit
    visited = set()
    while current:
        if current["key"] in visited:
            raise ValueError("cyclic tree")
        visited.add(current["key"])
        gain = _net_gain(current)
        if gain is not None:
            bucket = hpo if current["segment"].get("trial_kind") == "hpo" else arch
            bucket.append(gain)
        current = index.get(current["node"]["parent_node_id"])
    net_arch = sum(reversed(arch))
    weight = 0.65 if net_arch > delta else 0.20
    base = max(-1.0, min(5.0, net_arch / delta))
    tuning = max(0.0, min(2.0, sum(reversed(hpo)) / delta))
    return base + weight * tuning - 0.05 * len(arch) - 0.1 * sum(1.5 ** i for i in range(len(hpo)))


def _center(group, options):
    if not group:
        return {}
    eps = options.get("eps", 1e-8)
    variance = pvariance(group.values())
    mean = fmean(group.values())
    scale = math.sqrt(variance) + eps if options.get("normalize_std") else 1
    return {k: 0.0 if variance <= eps else (v - mean) / scale for k, v in group.items()}


def replay(tasks, options):
    """Replay one batch. Key all values by tree AND node, including sibling statistics."""
    excluded, eligible = set(), {}
    values, global_sets, groups = {}, defaultdict(dict), defaultdict(dict)
    reward_issues = {}
    for task in tasks:
        tree = task["raw"]
        if tree.get("mode") != "rollout_tree":
            raise ValueError("advantage requires rollout_tree")
        if tree.get("compact_tool_history") and not options.get("allow_compacted"):
            raise ValueError("compacted tree cannot be replayed")
        delta = tree.get("significance_delta") or 0.002
        if type(delta) not in (int, float) or not math.isfinite(delta) or delta <= 0:
            raise ValueError("invalid significance_delta")
        index = {u["key"]: u for u in task["units"]}
        children = defaultdict(list)
        for unit in sorted(index.values(), key=lambda u: -u["node"]["depth"]):
            node = unit["node"]
            key = (task["run_id"], unit["key"])
            if truncated(unit):
                excluded.add(key)
                continue
            if key in eligible:
                raise ValueError("duplicate tree/node identity")
            parent = node["parent_node_id"]
            if parent != tree.get("root_node_id", "root") and index[parent]["node"]["depth"] != node["depth"] - 1:
                raise ValueError("bad parent depth")
            eligible[key] = (task, unit)
            own = _reward(unit, index, delta)
            below = children[unit["key"]]
            value = own
            if below:
                if options.get("parent_backup") == "child_mean":
                    value = fmean(below)
                else:
                    value += options.get("child_weight", 0.5) * max(fmean(below) - own, 0)
            retest = (node.get("is_retest") or (node.get("exp_id")
                      and node.get("exp_id") == node.get("parent_exp_id")
                      and node.get("marginal_gain") is None))
            if not retest:
                children[parent].append(value)
            values[key] = value
            scope = node["depth"] if options.get("global_scope") == "depth" else None
            global_sets[scope][key] = value
            signal = _net_gain(unit) if options.get("local_signal") == "marginal_gain" else value
            if signal is not None:
                groups[(task["run_id"], node["sibling_group_id"])][key] = signal
            # Only an actual positive contribution can contaminate the batch.
            # The replayed formula itself must still match the native output.
            if (_net_gain(unit) or 0) > 0:
                state = unit.get("confirmation_state")
                if (state in ("error", "refuted") or unit.get("guarded")
                        or (state == "not_triggered" and unit.get("confirmation_required") is True)):
                    reward_issues[key] = "fail"
                elif state not in ("confirmed", "disabled", "not_triggered"):
                    reward_issues[key] = "pending"
    overall = {k: v for g in global_sets.values() for k, v in _center(g, options).items()}
    local = {k: v for g in groups.values() for k, v in _center(g, options).items()}
    expected = {}
    for key, (task, unit) in eligible.items():
        node = unit["node"]
        total = overall[key] + options.get("local_weight", 0.5) * local.get(key, 0)
        payload = dict(value=values[key], global_advantage=overall[key], local_advantage=local.get(key, 0),
                       advantage=total, weight=1.0, depth=node["depth"], sibling_group_id=node["sibling_group_id"])
        expected[key] = (task, unit, payload)
    zero = bool(values) and pvariance(values.values()) <= options.get("eps", 1e-8)
    return expected, excluded, zero, reward_issues
