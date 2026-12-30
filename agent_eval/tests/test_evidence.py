from __future__ import annotations

import unittest

from agent_eval.core import Report
from agent_eval.evidence.verification import BOARDS, compute_scores, audit_evidence


def readings(value, seeds=(42, 43, 44)):
    return {str(seed): dict.fromkeys(BOARDS, value) for seed in seeds}


def task(i="a", gain=.05, station="s"):
    unit = dict(key=1, new_score=True, source_status="pass", confirmation_state="confirmed",
                score_result={"delta_gain": gain}, guarded=False, segment={}, extra={})
    return dict(task_id=i, run_id=i, run_kind="episode", delivery_status="pass", delivery_gain=gain,
                units=[unit], delivery_unit=unit, details={}, labels=[], evidence="log:1",
                raw={"best_exp_id": "exp_1", "station_id": station},
                config={"seeds": [42, 43, 44], "l3_fingerprint": "current",
                        "l3_seed_baselines": readings(1)})


def verdict(i="a", state="confirmed", gain=.05):
    return dict(episode_id=i, best_exp_id="exp_1", fingerprint="current", verdict=state,
                l3_seed_metrics=readings(1 + gain), l3_delta_gain=gain, l3_threshold=.002,
                l3_regression_guard_triggered=False, _evidence="verdict:1")


def run(tasks, verdicts=None, scope="registered"):
    report = Report(scope)
    audit_evidence(tasks, verdicts, report)
    return report


def metric(report, name, stage=None):
    return next(m for m in report.metrics if m["metric"] == name
                and m["group"] == ({"stage": stage} if stage else {}))


class VerdictTests(unittest.TestCase):
    def test_native_borderline_schema(self):
        # Same fixture shape and scores as the upstream L3 borderline case.
        a = task(gain=.03)
        a["raw"].update(station_id="s1", best_exp_id="exp_2", base_model="m6")
        a["config"]["l3_seed_baselines"] = {str(42 + i): dict.fromkeys(BOARDS, 100 + 2*i)
                                           for i in range(3)}
        row = dict(episode_id="a", base_model="m6", station_id="s1", best_exp_id="exp_2",
                   verdict="confirmed", l2_delta_gain=.03, l2_threshold=.002, fingerprint="current",
                   l3_threshold=.028284271, l3_noise=.028284271, l3_delta_gain=7/102,
                   l3_duration_s=90, l3_regression_guard_triggered=False,
                   l3_lost_metrics=[], l3_regressed_boards={},
                   l3_board_gains=dict.fromkeys(BOARDS, 7/102),
                   l3_seed_metrics={str(42+i): dict.fromkeys(BOARDS, 103 + 6*i) for i in range(3)})
        r = run([a], [row])
        self.assertEqual(metric(r, "l3_confirmation")["value"], 1)
        self.assertTrue(a["strict_l3"])
        self.assertAlmostEqual(metric(r, "mean_gain", "L3")["value"], 7/102)

    def test_missing_scores_do_not_count_as_confirmed(self):
        for missing in ("l3_seed_metrics", "l3_threshold", "l3_delta_gain", "l3_regression_guard_triggered"):
            v = verdict()
            del v[missing]
            a = task()
            r = run([a], [v])
            self.assertIsNone(metric(r, "l3_confirmation")["value"])
            self.assertFalse(a["strict_l3"])

    def test_reporting_denominators(self):
        tasks = [task(k) for k in "abcdef"]
        tasks[4]["raw"]["best_exp_id"] = "exp_0"
        tasks[5]["delivery_gain"] = .002
        report = run(tasks, [verdict("a"), verdict("b", "proxy_overfit", .001),
                             verdict("c", "proxy_overfit", .0), verdict("d", "failed")])
        self.assertAlmostEqual(metric(report, "l3_confirmation")["value"], 1 / 3)
        self.assertAlmostEqual(metric(report, "l3_coverage")["value"], .75)
        self.assertAlmostEqual(metric(report, "l3_yield")["value"], .25)
        self.assertAlmostEqual(metric(report, "vir", "L3")["value"], 1 / 6)
        self.assertTrue(tasks[0]["strict_l3"])

    def test_last_matching_and_missing(self):
        tasks = [task(k) for k in "abcdef"]
        tasks[4]["config"].pop("l3_fingerprint")
        tasks[5]["raw"] = {}
        report = run(tasks, [verdict("a"), verdict("a", "failed"), verdict("b"),
                             dict(verdict("b"), fingerprint="old", verdict="failed"),
                             dict(verdict("c"), best_exp_id="exp_5"), verdict("e")])
        self.assertEqual([t["strict_l3"] for t in tasks], [False, True, False, False, False, False])
        self.assertEqual(metric(report, "l3_coverage")["d"], 5)
        self.assertEqual(metric(report, "vir", "L3")["d"], 6)
        self.assertEqual({i["code"] for i in report.issues},
                         {"L3_VERSION_MISMATCH", "L3_MISSING", "L3_FINGERPRINT_MISSING",
                          "L3_ELIGIBILITY_UNKNOWN"})

    def test_verified_is_not_necessarily_multi_seed(self):
        a = task()
        report = run([a], [dict(verdict(), l3_seed_metrics=readings(1.05, [42]))])
        self.assertEqual(metric(report, "l3_confirmation")["value"], 1)
        self.assertFalse(a["strict_l3"])
        self.assertEqual(metric(report, "vir", "L3")["pending"], 1)
        self.assertIsNone(metric(report, "mean_gain", "L3")["value"])

    def test_l3_does_not_inherit_nonstandard_search_weights(self):
        a = task()
        a["config"]["weights"] = {"ods_short": 1}
        v = verdict()
        for row in v["l3_seed_metrics"].values():
            row.update(ods_short=1.11, nanwang_short=1.03, ods_ultra_short=1.03, nanwang_ultra_short=1.03)
        run([a], [v])
        self.assertTrue(a["strict_l3"])

    def test_tree_requires_exact_node_and_run_kind(self):
        a = task()
        a.update(run_kind="tree")
        a["raw"]["best_node_id"] = "n_1"
        row = verdict()
        row["tree_id"] = row.pop("episode_id")
        run([a], [verdict(), dict(row, best_node_id="n_2")])
        self.assertFalse(a["strict_l3"])
        run([a], [dict(row, best_node_id="n_1")])
        self.assertTrue(a["strict_l3"])

    def test_no_vir_for_observed_only_or_no_verification(self):
        self.assertFalse(any(m["metric"] == "vir" for m in run([task()]).metrics))
        report = run([task()], [verdict()], "observed_only")
        self.assertFalse(any(m["metric"] == "vir" for m in report.metrics))

    def test_gain_and_threshold_contradictions(self):
        for v in [dict(verdict(), l3_delta_gain=.06), dict(verdict(), l3_noise=.05),
                  dict(verdict(), l3_regression_guard_triggered=True), dict(verdict(), verdict=[])]:
            a = task()
            report = run([a], [v])
            self.assertFalse(a["strict_l3"])
            self.assertEqual(metric(report, "l3_yield")["n"], 0)
            self.assertIsNone(metric(report, "l3_confirmation")["value"])

    def test_station_weighting(self):
        tasks = [task(), task("b"), task("c", station="other")]
        report = run(tasks, [verdict(), verdict("b", gain=.03), verdict("c", gain=.10)])
        self.assertAlmostEqual(metric(report, "mean_gain", "L3")["value"], .07)


class GainTests(unittest.TestCase):
    def test_wrong_gain_quarantines_even_with_an_l3_verdict(self):
        a = task()
        a["config"].update(l2_seed_baselines=readings(1))
        a["delivery_unit"]["extra"].update(l2_seed_metrics=readings(1.07))
        r = run([a], [verdict()])
        self.assertEqual(metric(r, "gain_mismatches")["value"], 1)
        self.assertTrue(a["conflict"])
        self.assertFalse(a["strict_l3"])
        self.assertEqual(metric(r, "vir", "L2")["n"], 0)

    def test_ratio_of_means_and_missing_board_on_second_seed(self):
        runs = {**readings(1, [42]), **readings(4, [43])}
        base = {**readings(1, [42]), **readings(3, [43])}
        scores = compute_scores(runs, base, {})
        self.assertAlmostEqual(scores["expected_gain"], .25)
        del runs["43"]["ods_short"]
        scores = compute_scores(runs, base, {"regression_policy": "cap"})
        self.assertEqual(scores["lost_metrics"], ["ods_short"])
        self.assertEqual(scores["expected_gain"], 0)
        self.assertIsNone(scores["mean_gain"])

    def test_disabled_and_unconfirmed_are_not_wins(self):
        tasks = [task(str(n)) for n in range(3)]
        for a, state in zip(tasks, ["confirmed", "disabled", "error"]):
            a["delivery_unit"]["confirmation_state"] = state
            a["config"]["l2_seed_baselines"] = readings(1)
            a["delivery_unit"]["extra"]["l2_seed_metrics"] = readings(1.05)
        report = run(tasks)
        self.assertEqual(metric(report, "gain_mismatches")["value"], 0)
        self.assertAlmostEqual(metric(report, "vir", "L2")["value"], 1/3)

    def test_weighted_gain_can_differ_from_strict(self):
        runs = readings(1)
        for row in runs.values():
            row["ods_short"] = 1.04
        scores = compute_scores(runs, readings(1), {"weights": {"ods_short": 1}})
        self.assertAlmostEqual(scores["expected_gain"], .04)
        self.assertAlmostEqual(scores["mean_gain"], .01)

    def test_fallback_cannot_support_strict_gain(self):
        scores = compute_scores(readings(1.02), {}, {}, fallback=dict.fromkeys(BOARDS, 1))
        self.assertAlmostEqual(scores["expected_gain"], .02)
        self.assertFalse(scores["paired"])
        self.assertIsNone(scores["mean_gain"])

    def test_malformed_config_and_missing_data(self):
        for malformed in [False, None, ["x"], {"42": None}, {"42": {"nanwang_short": True}}]:
            a = task()
            a["config"].update(l2_seed_baselines=readings(1), seeds=malformed)
            a["delivery_unit"]["extra"]["l2_seed_metrics"] = malformed
            report = run([a], [dict(verdict(), l3_seed_metrics=malformed)])
            self.assertIsNone(metric(report, "gain_mismatches")["value"])
            self.assertFalse(a["strict_l3"])


class SupplementalTests(unittest.TestCase):
    def test_labels_and_control(self):
        a = task()
        a["labels"] = [
            dict(metric="symptom_hit_at_3", expected_ids=["x"], returned_ids=["a", "b", "x"]),
            dict(metric="retrieval_hit_at_k", case_id="q", k=2, expected_ids=["x"], returned_ids=[]),
            dict(metric="retrieval_hit_at_k", case_id="control", expected_ids=[], returned_ids=["x"]),
            dict(metric="retrieval_hit_at_k", case_id="conflict", passed=True),
            dict(metric="retrieval_hit_at_k", case_id="conflict", passed=False),
        ]
        r = run([a])
        self.assertEqual(metric(r, "symptom_hit_at_3")["value"], 1)
        self.assertEqual(metric(r, "retrieval_hit_at_k")["d"], 1)
        self.assertEqual(metric(r, "retrieval_hit_at_k")["pending"], 1)
        self.assertEqual(r.counts["M05_false_positives"], 1)

    def test_hint_diagnosis_and_unrounded_change(self):
        def diagnosis(x):
            return {"summary": {"regime_breakdown": {
                name: {"nrmse_pct": x} for name in ("overall", "clear_sky")}}}
        a = task()
        a["config"].update(diagnosis_enabled=True, paper_kb="snapshot", gpu_seconds=120)
        a["delivery_unit"]["extra"].update(target_slice="clear", base_diagnosis=diagnosis(2.201),
                                           diagnosis=diagnosis(2))
        a["delivery_unit"]["segment"] = {
            "messages": [{}, {"content": "<external_hints>\nabc\n</external_hints>"}],
            "external_hints_meta": {"items": [{"id": "p"}]}}
        r = run([a])
        for key in ["target_slice_win", "diagnosis_coverage", "hint_coverage"]:
            self.assertEqual(metric(r, key)["value"], 1)
        self.assertEqual(metric(r, "gpu_seconds_per_task")["value"], 120)
