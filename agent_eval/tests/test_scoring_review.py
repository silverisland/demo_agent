"""Regression cases for charge-time evidence, selection and confirmation."""
from copy import deepcopy
import json
import unittest

from agent_eval.tests.test_pipeline import ROOT, episode, evaluate_rows, exchange, metric, prompt, score


def automatic():
    raw = episode()
    raw["segments"].pop()
    raw["termination_reason"] = "trial_budget_exhausted"
    return raw


def tree():
    return json.loads((ROOT / "examples/confirmation_failure/tree.jsonl").read_text())


def grade(result):
    return result["episodes"][0]["grade"]


class ScoreReview(unittest.TestCase):
    def test_delayed_l1_cannot_certify_score(self):
        raw = episode()
        self.assertEqual(metric(evaluate_rows(raw), "score_traceability")["value"], 1)
        messages = raw["segments"][0]["messages"]
        messages[4:8] = messages[6:8] + messages[4:6]
        result = evaluate_rows(raw)
        self.assertEqual(grade(result), "pending")
        self.assertEqual(metric(result, "score_traceability")["value"], 0)
        self.assertEqual(result["segments"][0]["source_status"], "pending")
        self.assertIn("SCORE_SOURCE_MISSING", result["summary"]["issue_counts"])

    def test_latest_l1_and_workspace_are_binding(self):
        for insert in (exchange("verify_and_run", {"mode": "l1"}, {}, error="L1_CONTRACT_FAILED"),
                       exchange("apply_patch", {}, {"parent_exp_id": "exp_1", "exp_id": "exp_2"})):
            raw = episode()
            raw["segments"][0]["messages"][6:6] = insert
            result = evaluate_rows(raw)
            self.assertEqual(grade(result), "E")
            self.assertIn("SCORE_CONFLICT", result["summary"]["issue_counts"])
            self.assertEqual(metric(result, "score_traceability")["value"], 0)

    def test_orphan_declaration_without_request_or_segment_gain(self):
        raw = automatic()
        raw["episode_id"] = "orphan"
        segment = raw["segments"][0]
        segment.pop("delta_gain")
        del segment["messages"][-2]  # L2 reply now follows the paired L1 reply.
        segment["messages"][-1]["tool_call_id"] = "orphan"
        result = evaluate_rows(episode(), raw)
        self.assertEqual(metric(result, "score_traceability")["value"], .5)
        self.assertEqual(metric(result, "score_consistency")["d"], 1)
        self.assertEqual(metric(result, "effective_experiment")["n"], 1)
        self.assertEqual(result["episodes"][1]["grade"], "pending")
        segment["messages"][-1]["tool_call_id"] = "r"  # ambiguous duplicate reply
        self.assertEqual(metric(evaluate_rows(raw), "score_traceability")["d"], 1)

    def test_ineligible_tree_winner_and_valid_root(self):
        raw = tree()
        original = evaluate_rows(raw, configs=[dict(tree_id="t", seeds=[42, 43, 44])])
        self.assertEqual(grade(original), "B")
        self.assertEqual(metric(original, "confirmation_rate")["value"], .5)
        raw.update(best_node_id="n_1_0", best_delta_gain=.05)
        bad = evaluate_rows(raw)
        self.assertEqual(grade(bad), "E")
        self.assertEqual(metric(bad, "delivery_traceable")["value"], 0)
        self.assertIn("BEST_MISMATCH", bad["summary"]["issue_counts"])
        raw["nodes"].pop()
        raw.update(best_node_id="root", best_exp_id="exp_0", best_delta_gain=0.)
        self.assertEqual(grade(evaluate_rows(raw)), "B")

    def test_equal_gain_uses_first_eligible_branch(self):
        raw = tree()
        second = raw["nodes"][1]
        raw["nodes"][0] = dict(deepcopy(second), node_id="n_1_0")
        self.assertEqual(grade(evaluate_rows(raw)), "E")
        raw["best_node_id"] = "n_1_0"
        self.assertEqual(grade(evaluate_rows(raw)), "B")
        raw["nodes"][0]["regression_guard_triggered"] = True
        self.assertEqual(grade(evaluate_rows(raw)), "E")

    def test_two_writes_may_have_restored_parent(self):
        # rollout_tree can score an apparent high-gain branch, then discard
        # it on a digest comparison that is not included in the trace.
        raw = tree()
        branch = raw["nodes"][0]
        writes = exchange("apply_patch", {"file_path": "net.py"}, dict(exp_id="draft", parent_exp_id="exp_0"))
        writes += exchange("apply_patch", {"file_path": "net.py"}, dict(exp_id="exp_1", parent_exp_id="draft"))
        check = exchange("verify_and_run", dict(mode="l1"), dict(mode="l1", exp_id="exp_1", l1_passed=True))
        branch["segment"] = dict(episode()["segments"][0], messages=prompt() + writes + check + score())
        branch.update(delta_gain=.04, marginal_gain=.04)
        self.assertEqual(grade(evaluate_rows(raw)), "pending")
        event = dict(task_id="t", node_id="n_1_0", payload={"base_code_digest": "a", "code_digest": "a"})
        self.assertEqual(grade(evaluate_rows(raw, events=[event])), "B")
        event["payload"]["code_digest"] = "b"
        self.assertEqual(grade(evaluate_rows(raw, events=[event])), "E")

    def test_wrong_parent_id_is_not_a_valid_inherited_workspace(self):
        raw = tree()
        raw["nodes"][1]["parent_exp_id"] = "exp_9"
        result = evaluate_rows(raw)
        self.assertEqual(grade(result), "E")
        self.assertIn("BROKEN_LINEAGE", result["summary"]["issue_counts"])

    def test_automatic_delivery_and_conservative_finish(self):
        raw = automatic()
        raw["best_exp_id"] = "unknown_version"
        self.assertEqual(grade(evaluate_rows(raw)), "pending")
        raw["best_exp_id"] = "exp_0"
        self.assertEqual(grade(evaluate_rows(raw)), "E")
        raw["segments"].append(dict(trial_index=2, fold_reason="finish", messages=prompt() + exchange(
            "rollback_or_finish", dict(mode="finish", target_exp_id="exp_0", summary="prefer baseline"),
            dict(mode="finish", best_exp_id="exp_0"))))
        raw["termination_reason"] = "finish"
        self.assertEqual(grade(evaluate_rows(raw)), "B")
        del raw["segments"][-1]["messages"][-1]
        self.assertEqual(grade(evaluate_rows(raw)), "pending")

    def test_auto_return_after_scoring_baseline(self):
        raw = automatic()
        raw["best_exp_id"] = "exp_0"
        raw["segments"][0].update(exp_id="exp_0", messages=prompt() + score("exp_0"))
        result = evaluate_rows(raw)
        self.assertEqual(grade(result), "D")
        self.assertEqual(metric(result, "score_traceability")["d"], 0)
        self.assertNotIn("BEST_MISMATCH", result["summary"]["issue_counts"])

    def test_rounded_threshold_only_makes_close_cases_pending(self):
        raw = automatic()
        raw["significance_delta"] = .04
        self.assertEqual(grade(evaluate_rows(raw)), "pending")
        cfg = dict(episode_id="r", significance_delta=.03999)
        self.assertEqual(grade(evaluate_rows(raw, configs=[cfg])), "B")
        cfg["significance_delta"] = .04
        self.assertEqual(grade(evaluate_rows(raw, configs=[cfg])), "E")

    def test_confirmation_trigger_denominator_and_evidence(self):
        def check(**kwargs):
            data = dict(first_delta_gain=.04, first_guarded=False, gain_to_beat=.002,
                        confirmation_started=False)
            data.update(kwargs)
            event = dict(task_id="r", trial_index=1, payload=data, _evidence="events:1")
            return evaluate_rows(episode(), events=[event], configs=[dict(episode_id="r", confirm_seeds=3)])

        result = check()
        self.assertEqual(metric(result, "confirmation_missed")["value"], 1)
        self.assertIn("events:1", metric(result, "confirmation_missed")["evidence"])
        self.assertEqual(metric(result, "confirmation_rate")["d"], 0)
        for case in (dict(first_guarded=True), dict(first_delta_gain=.002)):
            self.assertEqual(metric(check(**case), "confirmation_missed")["value"], 0)
        started = check(confirmation_started=True)
        self.assertEqual(metric(started, "confirmation_rate")["d"], 1)
        self.assertEqual(metric(started, "confirmation_rate")["pending"], 1)

    def test_completed_idle_turns_vs_service_interruption(self):
        raw = automatic()
        messages = prompt()
        for i in range(3):
            if i:
                messages.append(dict(role="user", content="use tools"))
            messages.append(dict(role="assistant", content="thinking"))
        raw.update(best_exp_id="exp_0", termination_reason="no_tool_call",
                   segments=[dict(messages=messages, fold_reason="no_tool_call", trial_index=1)])
        cfg = dict(episode_id="r", exit_code=0, summary=dict(episode_id="r", best_exp_id="exp_0",
                                                           termination_reason="no_tool_call"))
        result = evaluate_rows(raw, configs=[cfg])
        self.assertEqual(grade(result), "D")
        self.assertEqual(metric(result, "task_completion")["n"], 0)
        cfg["summary"]["error"] = "Endpoint unavailable"
        self.assertEqual(grade(evaluate_rows(raw, configs=[cfg])), "pending")

    def test_tool_metric_points_to_its_only_contributor(self):
        records = []
        for i in range(10):
            raw = automatic()
            raw["episode_id"] = str(i)
            raw["best_exp_id"] = "exp_0"
            raw["segments"][0].update(exp_id="exp_0", messages=prompt() + score("exp_0"))
            records.append(raw)
        result = evaluate_rows(*records, episode())
        patch_metric, = [r for r in result["summary"]["metrics"]
                         if r["metric"] == "tool_success" and r["group"] == {"tool": "apply_patch"}]
        self.assertEqual(patch_metric["evidence"], ["synthetic:11#trial=1/messages/3/calls/1"])
