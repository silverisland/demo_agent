"""Examples from docs/EVALUATION_SPEC.md §§ M02, M06, M10.3 and M10.5 using only in-memory data."""
import unittest

from agent_eval.trajectory.behavior import audit_behavior
from agent_eval.core import Report


def call(name, args, result=None, error="", turn=3):
    return dict(name=name, args=args, response={"result": result}, error=error,
                category="failed" if error else "success", ok=not error, turn=turn,
                evidence=f"messages/{turn}")


def patch(index, turn=3, error=""):
    return call("apply_patch", {"hypothesis": "adjust ramp", "file_path": "a.py"},
                {"exp_id": f"exp_{index}", "parent_exp_id": f"exp_{index-1}"}, turn=turn, error=error)


def verify(index, turn, error="", mode="l1"):
    return call("verify_and_run", {"mode": mode}, None if error else {
        "exp_id": f"exp_{index}", "mode": mode, "l1_passed": True}, error, turn)


def unit(key, *calls, parent=None, scored=False, prompt="", extra=None):
    messages = [{"role": "system"}, {"role": "user", "content": prompt}, {"role": "assistant"}]
    segment = dict(messages=messages, parent_exp_id="exp_0", exp_id="exp_1",
                   trial_kind="arch", action_type="compose", target_region="head")
    if scored:
        segment["delta_gain"] = 0.03
    return dict(key=key, parent=parent, node={}, segment=segment, calls=calls, extra=extra or {},
                source_status="pass", new_score=scored, marginal_gain=0.03,
                confirmation_state="disabled", guarded=False, evidence=str(key))


def task(*units, kind="episode", labels=(), path=()):
    return dict(task_id="one", units=list(units), config={}, run_kind=kind, delivery_path=path,
                raw={"significance_delta": 0.01}, labels=labels, details={})


class BehaviorTests(unittest.TestCase):
    def check(self, *tasks):
        self.report = Report()
        audit_behavior(tasks, self.report)

    def ratio(self, name, n, d, **group):
        m, = [m for m in self.report.metrics if m["metric"] == name and m["group"] == group]
        self.assertEqual((m["n"], m["d"]), (n, d))
        self.assertEqual(m["value"], n/d if d else None)

    def test_l1_multifile_failure_and_repair(self):
        a = unit(1, patch(1), verify(1, 5, "AST_SYNTAX_ERROR"), patch(2, 7), verify(2, 9))
        b = unit(2, patch(1), patch(2, 5), verify(2, 7))
        t = task(a, b)
        self.check(t)
        self.ratio("code_pass_at_1", 1, 2)
        self.ratio("repair_rate", 1, 1)
        self.assertTrue(t["has_l1_repair"])
        self.assertEqual(a["failed_patch_turns"], [3])
        self.assertEqual(b["failed_patch_turns"], [])

    def test_ambiguous_writes_and_revert_are_not_repair(self):
        a = unit(1, patch(1), patch(2, 5), verify(2, 7, "L1_CONTRACT_FAILED"),
                 patch(3, 9), verify(3, 11), extra={"code_digest": "a", "base_code_digest": "a"})
        b = unit(2, patch(1, error="NO_OP_PATCH"), patch(1, 5), verify(1, 7))
        t = task(a, b)
        self.check(t)
        self.ratio("code_pass_at_1", 0, 2)
        self.ratio("repair_rate", 0, 1)
        self.assertEqual(a["failed_patch_turns"], [])
        self.assertEqual(a["ambiguous_patch_turns"], [3, 5])
        self.assertTrue(t["details"]["M06"]["checks"][0]["revert_only"])

    def test_tool_errors_do_not_cross_targets_or_turn_into_l1_failures(self):
        fail = call("read_code", {"path": "a"}, error="FILE_NOT_FOUND")
        a = unit(1, fail, fail, call("read_code", {"path": "b"}), verify(1, 7, "L1_RETRY_LIMIT_REACHED"))
        b = unit(2, fail, call("read_code", {"path": "a"}, turn=5))
        self.check(task(a, b))
        self.ratio("recovery_rate", 1, 2, error_code="FILE_NOT_FOUND")
        self.ratio("repair_rate", 0, 0)
        self.ratio("repeated_call_rate", 2, 6)

    def test_cross_fold_recovery_only_in_direct_successors(self):
        stale = call("verify_and_run", {"mode": "l2", "exp_id": "exp_1"}, error="STALE_WORKSPACE")
        rollback = call("rollback_or_finish", {"mode": "rollback"}, {"restored_exp_id": "exp_1"})
        already = verify(1, 5, "ALREADY_SCORED", "l2")
        t = task(unit(1, stale, rollback), unit(2, verify(1, 3, mode="l2"), parent=1),
                 unit(3, already), unit(4, parent=3), unit(5, scored=True, parent=4))
        self.check(t)
        self.ratio("recovery_rate", 1, 1, error_code="STALE_WORKSPACE")
        self.ratio("recovery_rate", 0, 1, error_code="ALREADY_SCORED")

    def test_correction_and_reread_after_history_compaction(self):
        error = call("read_code", {"path": "typo"}, error="FILE_NOT_FOUND")
        error["response"]["error"] = {"did_you_mean": ["a.py"]}
        reads = [call("read_code", {"path": name + ".py"}, turn=5 + 2 * i)
                 for i, name in enumerate("abca")]
        t = task(unit(1, error, *reads))
        t["raw"]["compact_tool_history"] = True
        self.check(t)
        self.ratio("recovery_rate", 1, 1)
        self.ratio("repeated_call_rate", 1, 5)
        metric, = [m for m in self.report.metrics if m["metric"] == "compacted_rereads"]
        self.assertEqual(metric["value"], 1)

    def test_no_borrowing_a_sibling_decision_or_label(self):
        first = unit("a", patch(1), scored=True, prompt='Baseline diagnosis (exp_0):\n{"bias":1}')
        seen = "Lineage table:\nexp_id | delta_gain\nexp_1 | +0.0300 (3 seeds)"
        finish = call("rollback_or_finish", {"mode": "finish", "target_exp_id": "exp_1", "summary": "done"},
                      {"best_exp_id": "exp_1"})
        t = task(first, unit("b", finish, parent="a", prompt=seen),
                 unit("c", parent="a", prompt=seen), kind="tree", path=["a", "c"],
                 labels=[dict(metric=m, passed=True, evidence="checked", node_id="a")
                         for m in ("hypothesis_match", "research_closure")])
        self.check(t)
        self.ratio("decision_rate", 1, 1)
        self.ratio("evidence_complete", 1, 1)
        self.ratio("research_closure", 1, 1)
        self.assertFalse(t["closure_on_delivery"])
        t["delivery_path"] = ["a", "b"]
        self.check(t)
        self.assertTrue(t["closure_on_delivery"])
        t["labels"].append(dict(metric="hypothesis_match", passed=False, evidence="other", node_id="a"))
        self.check(t)
        self.ratio("hypothesis_match", 0, 0)
        self.assertFalse(t["closure_on_delivery"])

    def test_no_opportunity_and_missing_source(self):
        a = unit(1, patch(1), scored=True)
        b = unit(2, patch(1), scored=True)
        b["source_status"] = "pending"
        self.check(task(a, b))
        self.ratio("decision_rate", 0, 0)
        self.ratio("evidence_complete", 0, 2)
        self.ratio("arch_positive_rate", 1, 1, confirmation_state="disabled")
        self.ratio("research_closure", 0, 0)

    def test_hpo_and_strict_score_threshold(self):
        hpo, near, regressed = [unit(i, scored=True) for i in (1, 2, 3)]
        hpo["kind"] = "hpo"
        near["significance_delta"] = 0.03
        regressed["guarded"] = True
        self.check(task(hpo, near, regressed))
        self.ratio("arch_positive_rate", 0, 2)

    def test_discarded_branch_not_promoted(self):
        a = unit(1, patch(1), scored=True, prompt='Baseline diagnosis (exp_0):\n{"bias":1}')
        b = unit(2, call("rollback_or_finish", {"mode": "rollback", "target_exp_id": "exp_0",
                                                "summary": "drop patch"}, {"restored_exp_id": "exp_0"}),
                 parent=1, prompt="Lineage table:\nexp_id | delta_gain\nexp_1 | +0.0300")
        c = unit(3, scored=True, parent=2)
        t = task(a, b, c, path=[1, 2, 3], labels=[
            dict(metric=m, passed=True, trial_index=1, evidence="review")
            for m in ("hypothesis_match", "research_closure")])
        t["delivery_unit"] = c
        self.check(t)
        self.ratio("research_closure", 1, 1)
        self.assertFalse(t["closure_on_delivery"])

    def test_candidate_and_path_diversity_and_inline_ast(self):
        a, b, c = [unit(k, patch(1), scored=True, extra={
            "files_before": {"a.py": "x=1"}, "files_after": {"a.py": "# comment\nx = 1"},
            "code_digest": "A", "config_digest": "B"}) for k in "abc"]
        c["extra"].update(files_after={"a.py": "x = 2"}, config_digest="C")
        c["segment"]["target_region"] = "loss"
        self.check(task(a, b, c, kind="tree"))
        self.ratio("duplicate_candidate_rate", 1, 3)
        self.ratio("path_diversity", 2, 3)
        self.ratio("nontrivial_arch_rate", 1, 3)

    def test_malformed_inputs_and_empty_batch(self):
        a = unit(1, call("apply_patch", None, error="INVALID_JSON_ARGS"), call("read_code", {"path": []}))
        a["extra"] = {"files_after": {"a.py": []}, "files_before": {"a.py": "a"}}
        self.check(task(a, labels=[None, {}]))
        self.ratio("code_pass_at_1", 0, 1)
        self.check()
        self.ratio("decision_rate", 0, 0)
