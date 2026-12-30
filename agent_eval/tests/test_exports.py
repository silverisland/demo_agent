"""Independent inputs and known expectations for the read-only export auditor."""

from __future__ import annotations

import copy
import unittest

from agent_eval.training.advantage import replay
from agent_eval.core import Report
from agent_eval.training.exports import audit_exports


PROMPT = [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}]
HASH = "sha256:80592737615f5e3a7bd53aca5bba6c339926048cb7ab5785199f22810f83607b"
TOOLS = [{"type": "function", "function": {"name": "apply_patch"}}]
META = {"station_id": "s", "split_group": "train"}


def action(name):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": name, "function": {"name": "apply_patch", "arguments": {"x": name}}}
    ]}


def fixture(gains=(.05, .01), name="t", tree=True):
    units = []
    for i, gain in enumerate(gains, 1):
        key = str(i) if tree else i
        request = action(str(i))
        request["tool_calls"][0]["function"]["arguments"] = '{"x": "' + str(i) + '"}'
        messages = copy.deepcopy(PROMPT) + [request]
        segment = dict(trial_index=i, exp_id="exp_1", fold_reason="l2_result", messages=messages)
        node = dict(node_id=key, parent_node_id="root", depth=1, sibling_group_id="root:d1",
                    prompt_sha256=HASH, marginal_gain=gain, delta_gain=gain, l1_passed=True) if tree else {}
        units.append(dict(key=key, node=node, segment=segment, evidence=f"u{i}", source_status="pass",
                          new_score=True, marginal_gain=gain, confirmation_state="confirmed",
                          hypothesis_match=True, guarded=False, failed_patch_turns=[], extra={}))
    raw = dict(**META, mode="rollout_tree", tools_schema_version="sha256:3be12e4713fc7a3c",
               significance_delta=.005, best_exp_id="exp_1", best_node_id="1")
    return dict(task_id=name, run_kind="tree" if tree else "episode", run_id=name, units=units,
                grade="B", raw=raw, config={}, details={}, evidence=name)


def sample(i=1, tree=True):
    meta = dict(**META, episode_id="t", trial_index=i, exp_id="exp_1", fold_reason="l2_result")
    if tree:
        meta["node_id"] = str(i)
    return dict(tools=TOOLS, messages=PROMPT + [action(str(i))], loss_mask=[0, 0, 1], metadata=meta)


def pair(a=.05, b=.01):
    meta = dict(**META, tree_id="t", sibling_group_id="root:d1", chosen_node_id="1",
                rejected_node_id="2", chosen_score=a, rejected_score=b, margin=round(a-b, 6),
                prompt_sha256=HASH)
    return dict(tools=TOOLS, prompt=PROMPT, chosen=[action("1")], rejected=[action("2")], metadata=meta)


def audit(task, kind, rows, **options):
    report = Report()
    options.setdefault("training_splits", {"s": "train"})
    products = {kind: [{"data": row, "evidence": f"out:{i}"} for i, row in enumerate(rows, 1)]}
    audit_exports([task], products, options, report)
    return report.exports[kind], {row["code"] for row in report.issues}


class ExportChecks(unittest.TestCase):
    def test_missing_and_duplicate_do_not_cancel(self):
        task = fixture()
        stats, codes = audit(task, "sft", [sample(), sample()], all_winning_branches=True)
        self.assertEqual((stats["expected"], stats["actual"], stats["matched"]), (2, 2, 1))
        self.assertEqual((stats["missing"], stats["extra"]), (1, 1))
        self.assertEqual(codes, {"DUPLICATE_EXPORT", "MISSING_EXPORT"})
        stats, _ = audit(fixture(), "dpo", [])
        self.assertEqual(stats["missing"], 1)

    def test_sft_strong_positive_requires_labels_and_split(self):
        task = fixture((.02,), tree=False)
        stats, _ = audit(task, "sft", [sample(tree=False)], positive_ids=[["t", 1]])
        self.assertEqual((stats["format"], stats["clean"], stats["positive_pass"]), (1, 1, 1))
        task["units"][0]["hypothesis_match"] = None
        stats, codes = audit(task, "sft", [sample(tree=False)], positive_ids=[["t", 1]], training_splits={})
        self.assertEqual(stats["positive_pending"], 1)
        self.assertIn("TRAIN_SPLIT_UNKNOWN", codes)
        self.assertIn("HYPOTHESIS_UNLABELED", codes)

    def test_mask_tracks_source_turn_after_drop(self):
        task = fixture()
        first = task["units"][0]
        first["segment"]["messages"].insert(2, {"role": "assistant", "content": "no call"})
        first["failed_patch_turns"] = [4]
        stats, codes = audit(task, "sft", [sample()])
        self.assertEqual((stats["format"], stats["clean"], stats["failed_patch_turns"]), (1, 0, 1))
        self.assertIn("FAILED_PATCH_SUPERVISED", codes)
        self.assertEqual(first["segment"]["messages"][2]["content"], "no call")

    def test_refusal_requires_whole_turn_mask(self):
        task = fixture()
        reply = {"role": "tool", "tool_call_id": "x", "content": '{"failure_tag":"FORMAT_ERR"}'}
        task["units"][0]["segment"]["messages"][2:2] = [action("x"), reply]
        row = sample()
        row["messages"][2:2] = [action("x"), reply]
        row["loss_mask"] = [0, 0, 0, 0, 1]
        self.assertEqual(audit(task, "sft", [row])[0]["passed"], 1)
        row["loss_mask"][2] = 1
        self.assertIn("MISMATCH_LOSS_MASK", audit(task, "sft", [row])[1])

    def test_l3_wrong_version(self):
        task = fixture()
        verdict = dict(best_exp_id="old", fingerprint="fp", verdict="confirmed")
        stats, codes = audit(task, "sft", [sample()], l3_verdicts={"t": verdict})
        self.assertEqual(stats["failed"], 1)
        self.assertIn("L3_VERSION_MISMATCH", codes)

    def test_refused_positive_even_when_export_matches(self):
        task = fixture()
        task["units"][0]["confirmation_state"] = "error"
        stats, codes = audit(task, "sft", [sample(), sample(2)], all_winning_branches=True,
                             positive_ids=[["t", "1"], ["t", "2"]])
        self.assertIn("CONFIRMATION_ERROR", codes)
        self.assertEqual((stats["positive_pass"], stats["positive_fail"]), (1, 1))
        stats, codes = audit(task, "dpo", [pair()])
        self.assertEqual((stats["matched"], stats["mismatched"], stats["unconfirmed_winners"]), (1, 0, 1))
        self.assertEqual(stats["valid"], 0)
        self.assertIn("CONFIRMATION_ERROR", codes)

    def test_dpo_relative_preference_and_ties(self):
        good, _ = audit(fixture((-.01, -.02)), "dpo", [pair(-.01, -.02)])
        self.assertEqual(good["passed"], 1)
        bad, codes = audit(fixture((0, 0)), "dpo", [pair(0, 0)], min_margin=0)
        self.assertEqual(bad["failed"], 1)
        self.assertIn("DPO_NOT_STRICT", codes)

    def test_mismatched_metadata_and_broken_rows(self):
        row = pair()
        row["metadata"]["chosen_score"] = 3
        stats, codes = audit(fixture(), "dpo", [row, None, {}, {"metadata": 1}])
        self.assertEqual((stats["actual"], stats["extra"], stats["failed"]), (4, 3, 4))
        self.assertIn("BAD_EXPORT_ROW", codes)
        self.assertIn("MISMATCH_CHOSEN_SCORE", codes)

    def test_aggregate_uses_tree_id(self):
        a = fixture((.002, .006), "a")
        b = fixture((.004, .008), "b")
        a["raw"]["significance_delta"] = b["raw"]["significance_delta"] = .002
        expected, _, _, _ = replay([a, b], {})
        for i, key in enumerate([("a", "1"), ("a", "2"), ("b", "1"), ("b", "2")]):
            self.assertAlmostEqual(expected[key][2]["advantage"], [-2, 1, -1, 2][i])

    def test_dpo_bad_group_isolated(self):
        task = fixture((.05, .01, .03, .02))
        for unit in task["units"][2:]:
            unit["node"].update(parent_node_id="1", depth=2, sibling_group_id="1:d2")
        task["units"][2]["segment"]["messages"][2]["tool_calls"] = [None]
        stats, codes = audit(task, "dpo", [pair(), {"metadata": []}])
        self.assertEqual((stats["matched"], stats["passed"], stats["failed"]), (1, 1, 1))
        self.assertIn("EXPORT_SOURCE_INCOMPLETE", codes)

    def test_missing_message_and_unpaired_input_isolated(self):
        task = fixture(tree=False)
        task["units"][0]["segment"]["messages"][2]["tool_calls"] = [False]
        task["units"][1]["calls"] = [{"category": "unpaired", "turn": 3}]
        stats, codes = audit(task, "sft", [sample(2, tree=False)])
        self.assertEqual(stats["matched"], 1)
        self.assertEqual(stats["pending"], 1)
        self.assertIn("UNPAIRED_SUPERVISION", codes)

    def test_dpo_effective_configuration_duplicate(self):
        task = fixture()
        for unit in task["units"]:
            unit["extra"] = dict(code_digest="A", config_digest="B")
        self.assertIn("DUPLICATE_CANDIDATE", audit(task, "dpo", [pair()])[1])
        task["units"][1]["extra"]["config_digest"] = "C"
        self.assertEqual(audit(task, "dpo", [pair()])[0]["valid"], 1)

    def test_sft_external_hints(self):
        task = fixture()
        segment = task["units"][0]["segment"]
        segment["external_hints_meta"] = {"items": [{"title": "A forecast model"}]}
        segment["messages"][1]["content"] = "<external_hints>\nsection\n</external_hints>\n\nusr"
        self.assertEqual(audit(task, "sft", [sample()])[0]["passed"], 1)
        segment["messages"][2]["content"] = "I followed A forecast model"
        row = sample()
        row["messages"][2]["content"] = segment["messages"][2]["content"]
        self.assertEqual(audit(task, "sft", [row])[0]["extra"], 1)
        self.assertIn("HINT_LEAK", audit(task, "sft", [row], hint_leaks="keep")[1])

    def test_advantage_batch_contaminated_even_if_values_match(self):
        task = fixture()
        task["units"][0]["confirmation_state"] = "error"
        items = [dict(tree_id="t", node_id=str(i), sibling_group_id="root:d1", depth=1, weight=1,
                      value=v, global_advantage=d, local_advantage=d, advantage=d*1.5)
                 for i, v, d in [(1, 4.95, 1.5), (2, 1.95, -1.5)]]
        stats, codes = audit(task, "advantage", [dict(items=items, excluded_nodes=[], is_zero_variance_group=False)])
        self.assertEqual((stats["matched"], stats["mismatched"], stats["failed"]), (2, 0, 2))
        self.assertIn("UNCONFIRMED_REWARD", codes)
        task["raw"]["significance_delta"] = .002
        expected, _, zero, _ = replay([task], {})
        self.assertTrue(zero)
        self.assertTrue(all(v[2]["advantage"] == 0 for v in expected.values()))
