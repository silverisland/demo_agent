"""M08. Exercise the real tree runner with known proposal streams and an independent oracle."""
from __future__ import annotations

from .cases import Case
from .fixtures.runtime_fixtures import act, patch, verify
from .fixtures.tree import BAD, TreeWorld, edit, play, trial
from .fixtures.world import BASE_CODE


def _ids(depth, indices):
    return [f"n_{depth}_{i}" for i in indices]


def _check(root, name, scripts, gains, *, train, best, expand=(), tune=(), children=None,
           eval_top_k=None, winner_marginal=None, **settings):
    """Compare independently specified node sets. All submitted second-level scripts are fresh edits."""
    width = len(scripts)
    mode = "inference_funnel" if eval_top_k is not None else "rollout_tree"
    if eval_top_k is not None:
        settings.update(candidate_patches=width, eval_top_k=eval_top_k)
    else:
        settings.update(branch_factor=width)
        if children is None:
            children = [trial(f"child{i}") for i in range(width * settings.get("beam_width", 1))]
    settings["max_depth"] = 2 if children else 1
    world = TreeWorld()
    world.scripts = scripts + (children or [])
    world.by_code = gains
    tree = play(root / name, world, mode=mode, **settings)

    # The verifier and tuner stubs recorded actual launches, independently of trace fields.
    child_ids = _ids(2, range(len(expand) * width))
    proposed = _ids(1, range(width)) + child_ids
    expected_l2, expected_hpo = _ids(1, train) + child_ids, _ids(1, tune)
    expected = {
        "proposed": proposed, "logged": proposed,
        "l2_started": expected_l2, "hpo_started": expected_hpo,
        "scored": sorted(expected_l2 + expected_hpo),
        "expanded": _ids(1, expand), "parents_of_children": _ids(1, expand),
        "delivery": list(best), "failed_branches": 0,
    }
    nodes = tree["nodes"]
    # Every M08 script starts with an edit or a verification request. A client
    # only delivered a proposal if the runner consumed that first reply. In the
    # funnel, a pending request may never appear in the saved segment.
    slots = _ids(1, range(width)) + _ids(2, range(len(children or [])))
    submitted = [slot for slot, client, script in zip(slots, world.clients, world.scripts)
                 if len(client.replies) < len(script)]
    observed = {
        "proposed": submitted, "logged": sorted(n["node_id"] for n in nodes),
        "l2_started": sorted(world.trained), "hpo_started": sorted(world.tuned),
        "scored": sorted(n["node_id"] for n in nodes if n.get("delta_gain") is not None),
        "expanded": sorted(n["node_id"] for n in nodes if n.get("selected_for_expand")),
        "parents_of_children": sorted({n["parent_node_id"] for n in nodes if n["depth"] > 1}),
        "delivery": [tree.get(k) for k in ("best_node_id", "best_exp_id", "best_delta_gain")],
        "failed_branches": world.summary["failed_branches"],
    }
    if winner_marginal is not None:
        winner = next((n for n in nodes if n["node_id"] == best[0]), {})
        marginal = winner.get("marginal_gain")
        expected["winner_marginal"] = winner_marginal
        observed["winner_marginal"] = None if marginal is None else round(marginal, 8)

    details = {"width": width, **settings, "folds": {
        n["node_id"]: (n.get("segment") or {}).get("fold_reason") for n in nodes}}
    return Case("selection_mismatches", name, expected, observed, details=details, group={"mode": mode})


def run(root):
    """Controlled variants of SolarEvo tests/test_tree_runner.py scenarios at 50e98d1."""
    yield _check(root, "two_levels", [trial("a"), trial("b"), BAD, trial("c")],
                 {"a": .01, "b": .02, "c": -.01, "b0": .015, "b1": .05, "b2": .02, "b3": .03},
                 children=[trial(f"b{i}") for i in range(4)], train=[0, 1, 3], expand=[1],
                 best=("n_2_1", "exp_2", .05), winner_marginal=.03)

    regions = [trial("a", region="loss_head"), trial("b", region="loss_head"), trial("c", region="norm_embed")]
    yield _check(root, "beam_regions", regions, {"a": .05, "b": .04, "c": .01},
                 beam_width=2, train=[0, 1, 2], expand=[0, 2], best=("n_1_0", "exp_1", .05))

    guarded = {"delta_gain": .9, "regression_guard_triggered": True, "regressed_boards": ["ods_short"]}
    noise = {"delta_gain": .8, "confirmed_multi_seed": False, "seed_scores": {"42": 1., "43": .6}}
    yield _check(root, "guard_noise_l1", [trial("a"), trial("b"), BAD, trial("c")],
                 {"a": guarded, "b": noise, "c": .01}, train=[0, 1, 3], expand=[3],
                 best=("n_1_3", "exp_1", .01))

    for enabled in (False, True):
        yield _check(root, "fallback" if enabled else "stop_at_noise", [trial(k) for k in "ab"],
                     {"a": noise, "b": .001}, train=[0, 1], expand=[1] if enabled else [],
                     expand_on_no_gain=enabled, best=("root", "exp_0", 0.0))

    # Rewrite back to the parent in two successful writes. A single identical
    # write would simply test the tool's NO_OP_PATCH guard, not the digest check.
    repeat = [[act(verify("l2", exp_id="exp_0"))],
              [act(edit("temp")), act(patch(BASE_CODE)), act(verify("l1")), act(verify("l2"))],
              trial("fresh")]
    gains = {"base": .8, "fresh": .01}
    yield _check(root, "exclude_unchanged", repeat, gains, train=[0, 1, 2], expand=[2],
                 best=("n_1_2", "exp_1", .01))
    yield _check(root, "skip_unchanged", repeat, gains, eval_top_k=3, train=[2],
                 best=("n_1_2", "exp_1", .01))

    yield _check(root, "funnel_regions", [BAD, regions[0], *regions], {"a": .01, "c": .02},
                 eval_top_k=2, train=[1, 4], best=("n_1_4", "exp_1", .02))
    actions = regions[:2] + [trial("c", region="loss_head", action_type="Follow-up")]
    yield _check(root, "funnel_actions", actions, {"a": .01, "c": .02},
                 eval_top_k=2, train=[0, 2], best=("n_1_2", "exp_1", .02))
    # Changing only the metadata cannot make the same code eligible twice.
    yield _check(root, "deduplicate_code", [regions[0], trial("a", region="norm_embed"), regions[1]],
                 {"a": .01, "b": .02}, eval_top_k=3, train=[0, 2], best=("n_1_2", "exp_1", .02))

    def tune(lr):
        return [act(verify("l2_hpo", hpo_space={"train.lr": [lr, 2 * lr]}))]

    yield _check(root, "deduplicate_hpo", [tune(.001), tune(.001), tune(.002), trial("a")],
                 {"a": .01}, eval_top_k=4, train=[3], tune=[0, 2], best=("n_1_0", "exp_1", .03))

    # The same request in the children must first be refused as ALREADY_SCORED.
    children = [[act(verify("l2")), *trial("c")],
                [act(verify("l2"), edit("d"), verify("l1"), verify("l2"))]]
    yield _check(root, "funnel_retest", [trial("a"), trial("b")], {"a": .01, "c": .02, "d": .03},
                 eval_top_k=2, children=children, train=[0, 1], expand=[0], best=("n_2_1", "exp_2", .03))
