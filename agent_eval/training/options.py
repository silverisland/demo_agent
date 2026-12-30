"""Check offline M11 options before reconstructing any samples."""
from __future__ import annotations

from ..core import finite, identifier

_VERDICTS = ("confirmed", "proxy_overfit", "neutral", "failed")


def validate_options(opts):
    if not isinstance(opts, dict):
        raise ValueError("--options 需要 JSON 对象")
    for key in ("strip_external_hints", "drop_idle", "all_winning_branches", "require_confirmation",
                "allow_compacted", "strict_context", "normalize_std"):
        if key in opts and type(opts[key]) is not bool:
            raise ValueError(f"{key} 需要布尔值")
    for key, choices in (
        ("reasoning_mode", ("think", "field", "drop")), ("hint_leaks", ("drop", "keep")),
        ("global_scope", ("all", "depth")), ("parent_backup", ("floored_blend", "child_mean")),
        ("local_signal", ("value", "marginal_gain")),
    ):
        if key in opts and opts[key] not in choices:
            raise ValueError(f"{key} 需要取自 {choices}")
    limit = opts.get("max_pairs_per_group", 2)
    if type(limit) is not int or limit < 1:
        raise ValueError("max_pairs_per_group 需要正整数")
    margin = opts.get("min_margin")
    if margin is not None and (not finite(margin) or margin < 0):
        raise ValueError("min_margin 需要非负数")
    for key in ("child_weight", "local_weight", "eps"):
        if key in opts and not finite(opts[key]):
            raise ValueError(f"{key} 需要有限数值")
    if not 0 <= opts.get("child_weight", .5) <= 1 or opts.get("eps", 1e-8) < 0:
        raise ValueError("child_weight 需要在 0 到 1 之间，eps 需要非负数")
    splits = opts.get("training_splits", {})
    if not isinstance(splits, dict) or not all(identifier(k) and identifier(v) for k, v in splits.items()):
        raise ValueError("training_splits 需要站点和分组的字符串映射")
    groups = opts.get("train_groups", [])
    if not isinstance(groups, list) or not all(identifier(g) for g in groups):
        raise ValueError("train_groups 需要分组名称列表")

    ids = opts.get("positive_ids", [])
    if not isinstance(ids, list) or not all(
            isinstance(pair, list) and len(pair) == 2 and identifier(pair[0]) and
            (identifier(pair[1]) or (type(pair[1]) is int and pair[1] > 0)) for pair in ids):
        raise ValueError("positive_ids 每项需要运行 ID 与节点 ID 或正整数段号")
    if len(ids) != len(set(map(tuple, ids))):
        raise ValueError("positive_ids 含重复指定的正例")
    verdicts = opts.get("l3_verdicts")
    if verdicts is not None and (not isinstance(verdicts, dict) or not all(
            identifier(k) and isinstance(v, dict) and v.get("verdict") in _VERDICTS
            for k, v in verdicts.items())):
        raise ValueError("l3_verdicts 需要运行 ID 与复验判定对象的映射")
    if "allowed_verdicts" in opts:
        allowed = opts["allowed_verdicts"]
        if (verdicts is None or not isinstance(allowed, list) or not allowed
                or not all(v in _VERDICTS for v in allowed)):
            raise ValueError("allowed_verdicts 需要配合 l3_verdicts 使用并指定合法判定列表")
