"""M04. Controlled real episodes adapted from tests/test_autoresearch.py (50e98d1)."""
from __future__ import annotations

from .cases import Case
from .fixtures.runtime_fixtures import BROKEN, MODEL_REL, act, finish, make_context, rollback, verify
from .fixtures.stub_agent import ScriptedAgent, write

# Freeze the labels independently of the production region enum and scoring code.
REGIONS = ("norm_embed", "backbone_block", "covariate_fusion", "loss_head",
           "macro_topology", "regularization_capacity")


class _Tuner:
    """Trimmed from the stub_agent tuner. Produce a separate successful HPO child."""

    def plan(self, workspace, node, space):
        return dict(space)

    def run(self, workspace, node, plan):
        return True, {"metrics": {}, "delta_gain": .04, "hpo_best_params": {"train.lr": .001},
                      "hpo_trials_used": 2, "changed_files": []}


def _edit(n, region, broken=False):
    text = BROKEN if broken else f"class M6Model:\n    a = {n}\n"
    return act(write(MODEL_REL, text, target_region=region))


def _scripts():
    l1, l2 = act(verify("l1")), act(verify("l2"))
    # Repair replaces a draft before the first score, then the second gain is marginal.
    yield ("repair", [_edit(1, "loss_head", True), l1, _edit(2, "loss_head"), l1, l2,
                      _edit(3, "loss_head"), l1, l2, act(finish("exp_3"))],
           [.030, .031], 1, ["l2_result", "l2_result", "finish"],
           {"loss_head": (2, .030, .001, "saturated")})
    # The discarded version never consumes a trial, and tuning has no model region.
    yield ("rollback_hpo", [_edit(1, "norm_embed"), act(rollback("exp_0")),
                            _edit(2, "covariate_fusion"), l1, l2,
                            act(verify("l2_hpo", hpo_space={"train.lr": [.001, .002]})),
                            act(finish("exp_3"))],
           [.025], 1, ["rollback", "l2_result", "l2_result", "finish"],
           {"covariate_fusion": (1, .025, .025, "active")})
    yield ("failed_l1", [_edit(1, "backbone_block", True), l1, act(finish("exp_0"))],
           [], 0, ["l1_exhausted", "finish"],
           {"backbone_block": (1, None, None, "failed")})


def run(root):
    from solarevo.autoresearch.research_context import ResearchContext
    from solarevo.autoresearch.roi_ledger import Noise, build_ledger, collect_trials
    from solarevo.runtime import SolarEvoEnv
    from solarevo.runtime.runner import OpenAIRunner

    for name, actions, gains, retries, folds, labels in _scripts():
        scripted = iter(gains)

        def score(workspace, node):
            return True, {"metrics": {}, "delta_gain": next(scripted)}

        ctx = make_context(root / name, max_trials=6, max_l1_retries=retries,
                           l2_verifier=score, hpo_tuner=_Tuner())
        env = SolarEvoEnv(ctx, metadata={"episode_id": name},
                          context_provider=ResearchContext(noise=Noise(), notes=False))
        OpenAIRunner(env, ScriptedAgent(*actions)).run()
        actual_folds = [s.fold_reason for s in env.segments]
        trials = collect_trials(ctx, env.segments, Noise())
        ledger = build_ledger(trials, significance_delta=.002)
        # A broken script should never inflate accuracy for untouched regions.
        if actual_folds != folds or (name == "rollback_hpo" and trials[-1].kind != "hpo"):
            raise ValueError(f"{name}: unexpected folds or trial kinds {actual_folds}")
        for region in REGIONS:
            fields = ("attempts", "best_gain", "last_gain", "status")
            expected = dict(zip(fields, labels.get(region, (0, None, None, "unexplored"))))
            row = ledger.get(region)
            actual = None
            if row is not None:
                actual = {k: getattr(row, k) for k in fields}
                actual["status"] = row.status.value
                for key in ("best_gain", "last_gain"):
                    if actual[key] is not None:
                        actual[key] = round(actual[key], 12)
            yield Case("ledger_accuracy", f"{name}.{region}", expected, actual,
                       details={"region": region, "folds": actual_folds}, group={"scenario": name})
