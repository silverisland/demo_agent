"""Regressions for the independently verified L3 and calibration review findings."""
from __future__ import annotations

import unittest
from math import sqrt

from agent_eval.tests.test_calibration import calibration_data, check
from agent_eval.tests.test_evidence import BOARDS, metric, readings, run, task, verdict


def noisy_pair():
    t = task()
    t["config"]["l3_seed_baselines"] = {
        str(42+i): dict.fromkeys(BOARDS, 100 + 10*i) for i in range(3)
    }
    row = verdict(gain=.03)
    row.update(l3_noise=.002, l3_seed_metrics={
        str(42+i): dict.fromkeys(BOARDS, (100 + 10*i) * 1.03) for i in range(3)
    })
    return t, row


class VerificationReview(unittest.TestCase):
    def test_default_l3_noise_plan_cannot_shrink_to_available_rows(self):
        t = task()
        t["config"].update(l3_seeds=[42, 43], l3_seed_baselines=readings(1, [42, 43]))
        row = dict(verdict(), l3_seed_metrics=readings(1.05, [42, 43]))
        result = run([t], [row])
        self.assertFalse(t["strict_l3"])
        self.assertEqual(t["details"]["M09"]["noise_seeds"], ["42", "43", "44"])
        self.assertEqual(metric(result, "vir", "L3")["pending"], 1)

    def test_same_low_claimed_noise_and_threshold_cannot_pass(self):
        t, row = noisy_pair()
        result = run([t], [row])
        self.assertFalse(t["strict_l3"])
        self.assertTrue(t["conflict"])
        self.assertEqual(metric(result, "vir", "L3")["n"], 0)
        self.assertEqual(metric(result, "l3_yield")["n"], 0)
        self.assertEqual(t["details"]["M09"]["skip_reason"], "L3_NOISE_MISMATCH")
        self.assertAlmostEqual(t["details"]["M09"]["expected_noise"], sqrt(2)*.1)

    def test_noise_uses_extra_baselines_not_only_candidate_pairs(self):
        t, row = noisy_pair()
        t["config"].update(l3_seeds=[42, 43], noise_seeds=3)
        del row["l3_seed_metrics"]["44"]
        row.update(l3_noise=sqrt(2)*.1, l3_threshold=sqrt(2)*.1, verdict="proxy_overfit")
        result = run([t], [row])
        self.assertFalse(result.issues)
        self.assertEqual(t["details"]["M09"]["noise_seeds"], ["42", "43", "44"])
        self.assertEqual(t["details"]["M09"]["seeds_used"], ["42", "43"])
        self.assertAlmostEqual(metric(result, "mean_gain", "L3")["value"], .03)

    def test_missing_noise_seed_is_pending_even_if_all_candidate_pairs_match(self):
        for field, value in (("noise_seeds", 3), ("l3_noise_seeds", [42, 43, 44])):
            t = task()
            t["config"].update(l3_seeds=[42, 43], l3_seed_baselines=readings(1, [42, 43]))
            t["config"][field] = value
            row = dict(verdict(), l3_seed_metrics=readings(1.05, [42, 43]))
            result = run([t], [row])
            self.assertFalse(t["strict_l3"])
            self.assertEqual(metric(result, "vir", "L3")["pending"], 1)
            self.assertEqual(t["details"]["E2E"]["L3"]["pending"], "L3_NOISE_UNVERIFIED")
            self.assertEqual(t["details"]["M09"]["l3_verdict"], "confirmed")

    def test_failed_retry_and_identical_completed_rows_are_allowed(self):
        t = task()
        result = run([t], [verdict(state="failed"), verdict(),
                           dict(verdict(), l3_delta_gain=.050000001, _evidence="v:3")])
        self.assertFalse(result.issues)
        self.assertTrue(t["strict_l3"])
        self.assertEqual(t["details"]["M09"]["evidence"], "v:3")

    def test_two_completed_conflicting_rows_are_not_cherry_picked(self):
        for older in (verdict(state="proxy_overfit", gain=.001), verdict(gain=.03)):
            t = task()
            result = run([t], [older, dict(verdict(), _evidence="verdict:2")])
            self.assertTrue(t["conflict"])
            self.assertFalse(t["strict_l3"])
            self.assertEqual(result.issues[0]["code"], "L3_MULTIPLE_CONFLICTING_VERDICTS")
            self.assertEqual(result.issues[0]["matching_rows"], ["verdict:1", "verdict:2"])

    def test_evidence_includes_only_contributing_verdicts(self):
        a, b = task("a"), task("b")
        result = run([a, b], [dict(verdict("b", "failed"), _evidence="v:2"), verdict()])
        self.assertNotIn("v:2", metric(result, "l3_confirmation")["evidence"])
        self.assertIn("v:2", metric(result, "l3_coverage")["evidence"])
        self.assertNotIn("v:2", metric(result, "mean_gain", "L3")["evidence"])
        self.assertIn("v:2", metric(result, "vir", "L3")["evidence"])


class CalibrationReview(unittest.TestCase):
    def test_same_name_different_settings_do_not_give_recommendation(self):
        for field, changed in (("epochs", 200), ("max_steps", 30), ("timeout_s", 10),
                               ("overrides", {"train": {"warmup_ratio": .1}})):
            with self.subTest(field=field):
                data = calibration_data()
                plan = {"name": "ep3", "epochs": 3, "timeout_s": 100}
                data["config"] = {"l2_budgets": [plan, {"name": "ep5"}]}
                data["report"]["l2_budgets"][0].update(plan, overrides={})
                self.assertEqual(check(data).metrics[-1]["value"], "ep3")
                data["report"]["l2_budgets"][0][field] = changed
                result = check(data)
                self.assertEqual(result.issues[0]["code"], "CALIBRATION_CONFIG_MISMATCH")
                self.assertIn(field, result.issues[0]["budget_differences"]["ep3"])
                self.assertIsNone(result.metrics[-1]["value"])
                self.assertEqual(result.metrics[-1]["pending"], 1)

    def test_full_budget_compared_even_if_plan_uses_default_name(self):
        data = calibration_data()
        data["config"] = {"l3_budget": {"max_steps": 20}}
        data["report"]["l3_budget"]["max_steps"] = 50
        result = check(data)
        self.assertIsNone(result.metrics[-1]["value"])
        self.assertEqual(result.issues[0]["budget_differences"]["l3"]["max_steps"],
                         {"expected": 20, "actual": 50})

    def test_excludes_unrelated_budget_sources(self):
        data = calibration_data()
        for row in data["runs"]:
            row["_evidence"] = row["budget_name"]
        result = check(data)
        first = next(r for r in result.metrics if r["group"] == {"budget": "ep3"})
        self.assertEqual(set(first["evidence"]), {"ep3", "l3"})
