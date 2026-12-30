"""Exercise H using normalized calls and version-bound events, without a model."""
import copy
import unittest
from unittest.mock import patch

from agent_eval.core import Report
from agent_eval.judge.patches import patch_evidence, repair_error
from agent_eval.pipeline import _attach_event
from agent_eval.tests.test_pipeline import exchange, prompt, score
from agent_eval.trajectory.behavior import _validation
from agent_eval.trajectory.traces import _unit, exchanges


BASE = "def forward(x):\n    return x\n"
FINAL = BASE.replace("return x", "return 2*x")


def edit(i=1, old="return x", new="return 2*x", **changes):
    args = dict(hypothesis="double the output", file_path="m.py", mode="replace_block",
                target_block=old, replacement=new)
    args.update(changes)
    return exchange("apply_patch", args, {"parent_exp_id": f"e{i - 1}", "exp_id": f"e{i}",
                                          "diff_summary": "truncated, untrusted"})


def source(*groups, final="e1"):
    messages = prompt()
    for group in groups:
        messages += group
    segment = dict(parent_exp_id="e0", exp_id=final, messages=messages, delta_gain=99.99)
    unit = _unit({"evidence": "local.jsonl:2"}, 1, None, {}, segment)
    exchanges(unit)
    return unit


def snapshot(unit, before, after=None, exp=None):
    payload = dict(files_before=before)
    if after is not None:
        payload["files_after"] = after
    event = {"payload": payload, "_evidence": "events.jsonl:3"}
    if exp:
        event["exp_id"] = exp
    _attach_event({}, unit, event, Report())


def review(unit):
    return patch_evidence(unit, _validation(unit)[1])


def texts(request, kind):
    return [item["text"] for item in request.items.values() if item["type"] == kind]


class PatchEvidenceTests(unittest.TestCase):
    def test_outcome_blind_with_separate_local_sources(self):
        outputs = []
        for gain in (-.08, .08):
            unit = source(edit(), score("e1", gain))
            snapshot(unit, {"m.py": BASE})
            unit["segment"].update(delta_gain=gain, hypothesis="segment-level decoy")
            unit["segment"]["messages"][2]["reasoning"] = "private"
            unit["hypothesis_match"] = gain > 0
            writes = _validation(unit)[1]
            saved = copy.deepcopy(unit)
            with patch("builtins.open", side_effect=AssertionError("opened a trace path")):
                evidence = patch_evidence(unit, writes)
            self.assertEqual(unit, saved)
            self.assertEqual(evidence.status, "ready")
            self.assertEqual(set(evidence.items), set(evidence.sources))
            self.assertIn("return 2*x", texts(evidence, "after")[0])
            self.assertIn("def forward", texts(evidence, "use")[0])
            for secret in ("events.jsonl", "local.jsonl", "private", "decoy", "untrusted"):
                self.assertNotIn(secret, str(evidence.items))
            outputs.append(evidence.items)
        self.assertEqual(*outputs)

    def test_repair_keeps_hypotheses_and_only_final_net_change(self):
        failure = exchange("verify_and_run", dict(mode="l1", exp_id="e1"), {}, error="AST_SYNTAX_ERROR")
        unit = source(edit(new="return (2*x"), failure,
                      edit(2, "return (2*x", "return 2*x", hypothesis="fix syntax"), final="e2")
        snapshot(unit, {"m.py": BASE}, {"m.py": BASE.replace("x\n", "(2*x\n")}, exp="e1")
        evidence = review(unit)
        self.assertEqual(evidence.status, "ready")
        self.assertEqual(len(texts(evidence, "hypothesis")), 2)
        self.assertEqual(len(texts(evidence, "change")), 2)
        self.assertIn("AST_SYNTAX_ERROR", texts(evidence, "repair")[0])
        self.assertNotIn("(2*x", texts(evidence, "after")[0])
        self.assertIn("return 2*x", texts(evidence, "after")[0])

    def test_same_exp_id_different_nodes_take_their_own_snapshots(self):
        outputs = {}
        for node, factor in (("a", 2), ("b", 3)):
            write = exchange("apply_patch", {"hypothesis": "increase the output"},
                             {"parent_exp_id": "e0", "exp_id": "e1"})
            unit = source(write)
            unit.update(key=node, node={"node_id": node})
            snapshot(unit, {"m.py": BASE}, {"m.py": FINAL.replace("2*x", f"{factor}*x")})
            outputs[node] = texts(review(unit), "after")
        self.assertIn("2*x", outputs["a"][0])
        self.assertIn("3*x", outputs["b"][0])

    def test_reverted_patch_and_same_turn_write_order(self):
        write = edit()
        second = edit(2, "return 2*x", "return x", hypothesis="repair")
        second[0]["tool_calls"][0]["id"] = second[1]["tool_call_id"] = "next"
        write[0]["tool_calls"] += second[0]["tool_calls"]
        unit = source(write + [second[1]], final="e2")
        snapshot(unit, {"m.py": BASE}, exp="e1")
        evidence = review(unit)
        self.assertIn("unchanged", texts(evidence, "after")[0])
        self.assertNotIn("2*x", texts(evidence, "use")[0])
        unit["calls"][1]["index"] = 1
        self.assertEqual(review(unit).reason, "AMBIGUOUS_LINEAGE")

    def test_incomplete_or_wrong_version_is_never_used(self):
        unit = source(edit())
        self.assertEqual(review(unit).reason, "INCOMPLETE_DIFF")
        multi = source(edit(), edit(2, "2*x", "3*x"), final="e2")
        snapshot(multi, {"m.py": BASE}, {"m.py": FINAL.replace("2*x", "3*x")})
        self.assertEqual(review(multi).reason, "INCOMPLETE_DIFF")
        snapshot(multi, {"m.py": BASE}, exp="e1")
        self.assertEqual(review(multi).status, "abstain")  # second parent snapshot contradicts e1
        multi["calls"][1]["response"]["result"]["parent_exp_id"] = "wrong"
        self.assertEqual(review(multi).reason, "AMBIGUOUS_LINEAGE")
        self.assertFalse(review(multi).items)

    def test_reject_extra_edits_ambiguous_blocks_and_untrusted_paths(self):
        for before, after in [
                ({"m.py": BASE}, {"m.py": FINAL, "secret.py": "other change"}),
                ({"m.py": BASE * 2}, {"m.py": FINAL + BASE}),
                ({"m.py": BASE}, {"m.py": "mismatched"}),
                ({"m.py": BASE, "../x.py": "outside"}, None)]:
            unit = source(edit())
            snapshot(unit, before, after)
            self.assertEqual(review(unit).reason, "INCOMPLETE_DIFF")
        unit = source(edit())
        snapshot(unit, {"m.py": BASE})
        unit["segment"]["messages"][2]["finish_reason"] = "length"
        self.assertEqual(review(unit).reason, "TRUNCATED")

    def test_write_file_including_explicit_creation_and_inert_text(self):
        inert = "raise AssertionError('must never run')"
        unit = source(edit(mode="write_file", replacement=inert))
        snapshot(unit, {"caller.py": "import m"})
        self.assertEqual(review(unit).reason, "INCOMPLETE_DIFF")
        unit = source(edit(mode="write_file", replacement=inert))
        snapshot(unit, {"caller.py": "import m"}, {"caller.py": "import m", "m.py": inert})
        self.assertIn(inert, texts(review(unit), "after")[0])

    def test_only_failed_attempts_or_possible_repair(self):
        fail = exchange("apply_patch", {}, {}, error="WRITE_FORBIDDEN")
        self.assertEqual(review(source(fail)).status, "not_applicable")
        failure = exchange("verify_and_run", dict(mode="l1", exp_id="e0"), {}, error="L1_CONTRACT_FAILED")
        unit = source(failure, edit())
        snapshot(unit, {"m.py": BASE})
        self.assertEqual(review(unit).reason, "REPAIR_REVIEW")
        unit["calls"][0]["turn"] = unit["calls"][1]["turn"]
        self.assertIsNone(repair_error(unit, unit["calls"][1]))
