"""C and D are bounded by what was public before the selected action."""
import json
import unittest

from agent_eval.core import Report
from agent_eval.judge.visibility import decision_evidence, diagnosis_evidence
from agent_eval.tests.test_pipeline import episode, exchange, prompt
from agent_eval.trajectory.behavior import _decision, _diagnosis
from agent_eval.trajectory.traces import index_tasks


def indexed(record):
    task, = index_tasks([{"data": record, "evidence": "private.jsonl:17"}], None, Report())
    return task, *task["units"]


def edge(task, unit, child):
    _, decisions = _decision(unit, [child])
    decision, = decisions
    return decision_evidence(task, unit, child, decision)


def diagnose(text):
    return exchange("get_diagnosis", {"exp_id": "exp_0"},
                    {"exp_id": "exp_0", "diagnosis": {"summary": text}})


def payload(evidence):
    return json.dumps(evidence.items, ensure_ascii=False)


class VisibilityTests(unittest.TestCase):
    def test_diagnosis_no_same_turn_no_future_no_outcome(self):
        raw = episode()
        messages = raw["segments"][0]["messages"]
        messages[1]["content"] = "Other prompt"
        messages[2]["reasoning"] = "HIDDEN"
        messages[3]["content"] = messages[3]["content"].replace("exp_1", "SECRET_NEW")
        messages[2:2] = diagnose("VISIBLE")
        messages[6:6] = diagnose("FUTURE")
        task, unit, _ = indexed(raw)
        d = diagnosis_evidence(task, unit, unit["calls"][1])
        self.assertEqual(d.status, "ready")
        self.assertEqual({item["type"] for item in d.items.values()}, {"diagnosis", "hypothesis"})
        self.assertIn("VISIBLE", payload(d))
        for hidden in ("FUTURE", "HIDDEN", "SECRET_NEW", "delta_gain", "private.jsonl"):
            self.assertNotIn(hidden, payload(d))
        task["config"]["diagnosis_enabled"] = False
        self.assertEqual(diagnosis_evidence(task, unit, unit["calls"][1]).status, "not_applicable")

    def test_same_turn_diagnosis_is_not_visible_to_the_patch(self):
        raw = episode()
        messages = raw["segments"][0]["messages"]
        messages[1]["content"] = "No baseline"
        req, reply = diagnose("NOT_YET_VISIBLE")
        req["tool_calls"][0]["id"] = reply["tool_call_id"] = "other"
        messages[2]["tool_calls"].insert(0, req["tool_calls"][0])
        messages.insert(3, reply)
        task, unit, child = indexed(raw)
        self.assertIsNotNone(_diagnosis(unit))  # current structural check counts it
        self.assertEqual(diagnosis_evidence(task, unit, unit["calls"][1]).status, "abstain")
        self.assertEqual(edge(task, unit, child).reason, "NO_VISIBLE_DIAGNOSIS")

    def test_only_use_public_child_prefix_for_c(self):
        raw = episode()
        raw["compact_tool_history"] = True
        raw["segments"][0]["messages"][1]["content"] = 'Baseline diagnosis (exp_0):\n{"PRIVATE_PARENT":1}'
        messages = raw["segments"][1]["messages"]
        messages[0]["content"] = "PRIVATE_POLICY\nGoal: increase ODS"
        messages[1]["content"] = (
            "Lineage table (slice_effect = ΔnRMSE%, negative is better):\n"
            "exp_id | parent | delta_gain | slice_effect\n"
            "exp_0 | - | +0.0000 | -\nexp_1 | exp_0 | +0.0400 (3 seeds) | ramp:-0.9\n\n"
            "<external_hints>\n\nRegion ledger FAKE_HINT\n</external_hints>\n\n"
            "Current code version: exp_1 (an experiment ID, not a directory). Trials remaining: 0/1.")
        messages[2]["content"] = "<think>HIDDEN</think>public explanation"
        messages[2]["reasoning_content"] = "PRIVATE_REASONING"
        messages[3]["content"] = messages[3]["content"].replace("improved", "PRIVATE_RESULT")
        messages[2:2] = diagnose("NEW_OBSERVATION")
        for i in range(3):
            messages[2:2] = exchange("read_code", {"path": "a.py"}, {"content": "UNNEEDED_CODE"})
        messages.append({"role": "assistant", "content": "FUTURE"})
        task, unit, child = indexed(raw)
        e = edge(task, unit, child)
        self.assertEqual(e.status, "ready")
        self.assertEqual(set(e.items), set(e.sources))
        self.assertEqual(sum(i["type"] == "lineage" for i in e.items.values()), 1)
        for shown in ("Goal: increase ODS", "public explanation", "ramp:-0.9", "3 seeds", "Trials remaining", "NEW_OBSERVATION",
                      "finish exp_1", "improved"):
            self.assertIn(shown, payload(e))
        for hidden in ("HIDDEN", "FUTURE", "PRIVATE", "UNNEEDED_CODE", "FAKE_HINT"):
            self.assertNotIn(hidden, payload(e))

    def test_ambiguous_or_misbound_lineage_abstains(self):
        for table in ("exp_id | delta_gain\nexp_1 | +0.0400\nexp_1 | +0.0300",
                      "exp_id | parent | delta_gain\nexp_1 | exp_other | +0.0400",
                      "exp_id | delta_gain | grade\nexp_1 | +0.0400 | A",
                      "exp_id | delta_gain\nexp_1 | +0.0400\n\nCurrent code version: exp_2"):
            with self.subTest(table=table):
                raw = episode()
                raw["segments"][1]["messages"][1]["content"] = "Lineage table:\n" + table
                self.assertEqual(edge(*indexed(raw)).reason, "AMBIGUOUS_LINEAGE")
        task, unit, child = indexed(episode())
        task["run_kind"] = "tree"
        child["parent"] = "other"
        self.assertEqual(edge(task, unit, child).reason, "AMBIGUOUS_LINEAGE")

    def test_compacted_or_inconsistent_diagnosis_requires_review(self):
        for result in ({"compacted": True},
                       {"exp_id": "wrong", "diagnosis": {"bias": 1}},
                       {"exp_id": "exp_0", "diagnosis": {"truncated": True}}):
            with self.subTest(result=result):
                raw = episode()
                raw["compact_tool_history"] = True
                raw["segments"][0]["messages"][2:2] = exchange("get_diagnosis", {"exp_id": "exp_0"}, result)
                task, unit, child = indexed(raw)
                self.assertEqual(diagnosis_evidence(task, unit, unit["calls"][1]).status, "abstain")
                self.assertEqual(edge(task, unit, child).status, "abstain")

    def test_source_score_must_be_signed_and_the_same_in_the_visible_table(self):
        raw = episode()
        raw["segments"][0]["delta_gain"] = 0.0
        raw["segments"][1]["messages"][1]["content"] = "Lineage table:\nexp_id | delta_gain\nexp_1 | +0.0000"
        task, unit, child = indexed(raw)
        _, decisions = _decision(unit, [child])
        self.assertEqual(edge(task, unit, child).status, "ready")
        for score in ("-0.0000", "0.0000", "+0.0010"):
            child["segment"]["messages"][1]["content"] = "Lineage table:\nexp_id | delta_gain\nexp_1 | " + score
            self.assertEqual(decision_evidence(task, unit, child, decisions[0]).reason, "AMBIGUOUS_LINEAGE")

    def test_block_prior_change_even_if_core_finds_later_match(self):
        raw = episode()
        raw["segments"][1]["messages"][2:2] = exchange(
            "apply_patch", {"hypothesis": "other branch"}, {"parent_exp_id": "exp_0", "exp_id": "exp_2"})
        self.assertEqual(edge(*indexed(raw)).reason, "PRIOR_BRANCH_CHANGE")

    def test_continuation_does_not_leak_returned_target_or_patch(self):
        raw = episode()
        messages = prompt("Lineage table:\nexp_id | delta_gain\nexp_1 | +0.0400")
        messages += exchange("apply_patch", {"hypothesis": "new mechanism", "replacement": "SECRET"},
                             {"parent_exp_id": "exp_1", "exp_id": "SECRET_TARGET"})
        raw["segments"][1]["messages"] = messages
        e = edge(*indexed(raw))
        self.assertEqual(e.status, "ready")
        self.assertIn("new mechanism", payload(e))
        self.assertNotIn("SECRET", payload(e))

    def test_truncation_and_hidden_reasoning_are_not_low_scores(self):
        raw = episode()
        raw["segments"][1]["messages"][2]["finish_reason"] = "length"
        self.assertEqual(edge(*indexed(raw)).reason, "TRUNCATED")
        raw = episode()
        raw["segments"][1]["messages"][2]["tool_calls"][0]["function"]["arguments"] = json.dumps({
            "mode": "finish", "target_exp_id": "exp_1", "summary": "<think>PRIVATE</think>"})
        e = edge(*indexed(raw))
        self.assertEqual(e.status, "abstain")
        self.assertNotIn("PRIVATE", payload(e))
