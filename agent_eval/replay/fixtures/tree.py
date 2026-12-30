"""Controlled branch clients copied and trimmed from tests/test_tree_runner.py (50e98d1)."""
from __future__ import annotations

import dataclasses
import json

from .runtime_fixtures import BROKEN, MODEL_REL, act, call, patch, verify
from .world import BASE_CODE, KEY, FakeWorld, ScriptedClient, make_config


def edit(name, *, region=None, action_type="Composition"):
    extra = {"target_region": region} if region else {}
    return call("apply_patch", file_path=MODEL_REL, mode="write_file", action_type=action_type,
                hypothesis=f"Variant {name} should reduce the ramp error.",
                replacement=f"class M6Model:\n    name = '{name}'\n", **extra)


def trial(name, **options):
    return [act(edit(name, **options)), act(verify("l1")), act(verify("l2"))]


BAD = [act(patch(BROKEN)), act(verify("l1")), act(patch(BROKEN + "# again\n")), act(verify("l1"))]


def _node_id(workspace):
    # The real runner creates <tree_id>.<node_id>/workspace per client.
    return workspace.parent.name.rsplit(".", 1)[-1]


class FakeTuner:
    def __init__(self, world):
        self.world = world

    def plan(self, workspace, node, space):
        return dict(space)

    def run(self, workspace, node, plan):
        self.world.tuned.append(_node_id(workspace))
        return True, {"metrics": {}, "delta_gain": 0.03, "hpo_best_params": {"train.lr": plan["train.lr"][0]},
                      "hpo_trials_used": 2, "changed_files": []}


class TreeWorld(FakeWorld):
    """One script per branch. Pin gains to code, never to siblings' reused exp_ids."""

    def __init__(self):
        super().__init__()
        self.scripts = []
        self.by_code = {}
        self.trained = []
        self.tuned = []
        self.requests = []
        self.tool_requests = []
        self.clients = []

    def components(self):
        return dataclasses.replace(super().components(), make_hpo_tuner=lambda *a, **kw: FakeTuner(self))

    def make_client(self, config, api_key):
        i = len(self.clients)
        client = ScriptedClient(self.scripts[i] if i < len(self.scripts) else [])
        client.requests = self.requests
        client.tool_requests = self.tool_requests
        self.clients.append(client)
        return client

    def make_l2_verifier(self, config, baseline, *, on_l2_complete, pre_run_check):
        run = super().make_l2_verifier(config, baseline, on_l2_complete=on_l2_complete, pre_run_check=pre_run_check)

        def verify_code(workspace, node):
            _, info = run(workspace, node)
            code = (workspace / MODEL_REL).read_text(encoding="utf-8")
            name = "base" if code == BASE_CODE else code.split("'")[1]
            self.trained.append(_node_id(workspace))
            result = self.by_code.get(name, 0.0)
            info.update(result if isinstance(result, dict) else {"delta_gain": result})
            # No real predictions exist in these synthetic L2 runs.
            return True, info

        return verify_code


def play(root, world, **settings):
    """Exercise real branch selection with one worker for deterministic request order."""
    from solarevo.tree import TreeSearchConfig, run_tree

    values = dict(make_config(root), max_l1_retries=1, significance_delta=0.002, confirm_seeds=1,
                  branch_workers=1, tree_id="t")
    config = TreeSearchConfig.from_mapping({**values, **settings})
    config.validate()
    world.summary = run_tree(config, world.components(), api_key=KEY)
    return json.loads(config.tree_path.read_text(encoding="utf-8"))
