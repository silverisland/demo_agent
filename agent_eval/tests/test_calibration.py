import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from agent_eval import __main__ as cli
from agent_eval.core import Report
from agent_eval.evidence.calibration import _statistics, audit_calibration


def calibration_data():
    gains = dict(exp_0=0, c0=5, c1=3, c2=1, c3=-2, c4=-5, c5=-10)
    runs = [dict(candidate_id=candidate, base_model="m6", seed=42, budget_name=budget,
                 fingerprint="current", ok=True, metrics={"ods_short": 100 + g}, duration_s=d)
            for budget, d in [("ep3", 30), ("ep5", 50), ("l3", 300)] for candidate, g in gains.items()]
    expected = dict(common_candidates=7, comparable_pairs=21, spearman_rho=1.0,
                    pairwise_agreement_outside_noise=1.0, top1_regret=0.0, rejected_because=[])
    report = dict(base_model="m6", seed=42, noise_delta=.002, l3_budget={"name": "l3"},
                  candidates=[{"id": c} for c in gains],
                  l2_budgets=[dict(expected, name="ep3", mean_duration_s=30),
                              dict(expected, name="ep5", mean_duration_s=50)],
                  recommended_budget="ep3")
    return dict(runs=runs, report=report)


def check(data):
    result = Report()
    audit_calibration(data, result)
    return result


class CalibrationTests(unittest.TestCase):
    def test_calibration_cli_without_traces(self):
        data = calibration_data()
        with tempfile.TemporaryDirectory(dir=cli.ROOT) as tmp, patch.object(cli, "ROOT", Path(tmp)):
            folder = Path(tmp)
            (folder / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in data["runs"]))
            (folder / "report.json").write_text(json.dumps(data["report"]))
            with redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["--calibration", tmp, "--batch-id", "cal", "--report"]), 0)
            dest = folder / "evaluation_results/cal/unknown"
            summary = json.loads((dest / "summary.json").read_text())
            self.assertEqual(summary["metrics"][-1]["value"], "ep3")
            self.assertEqual(summary["issue_counts"], {})
            self.assertFalse(summary["inputs"]["trace"])
            self.assertIn("建议预算 | ep3", (dest / "report.md").read_text())

    def test_calibration_reproduces_native_shape(self):
        r = check(calibration_data())
        self.assertEqual(r.issues, [])
        self.assertEqual(r.metrics[-1]["value"], "ep3")

    def test_change_in_fast_budget_found_independently(self):
        data = calibration_data()
        for row in data["runs"]:
            if row["budget_name"] == "ep3":
                row["metrics"]["ods_short"] = 200 - row["metrics"]["ods_short"]
        r = check(data)
        m = {row["metric"]: row["value"] for row in r.metrics if row["group"] == {"budget": "ep3"}}
        self.assertEqual(m["spearman_rho"], -1)
        self.assertEqual(m["pairwise_agreement_outside_noise"], 0)
        self.assertAlmostEqual(m["top1_regret"], .15)
        self.assertEqual(r.metrics[-1]["value"], "ep5")
        self.assertIn("CALIBRATION_RECOMMENDATION_MISMATCH", {i["code"] for i in r.issues})

    def test_noise_boundary_and_ties(self):
        result = _statistics([1, 1, 2], [1, 2, 3], 1)
        self.assertAlmostEqual(result["spearman_rho"], 3 ** .5 / 2)
        self.assertEqual(result["comparable_pairs"], 1)
        self.assertEqual(result["pairwise_agreement_outside_noise"], 1)
        result = _statistics([1, 1], [1, 2], 0)
        self.assertEqual(result["pairwise_agreement_outside_noise"], 0)
        self.assertIsNone(result["spearman_rho"])
        self.assertEqual(result["top1_regret"], 1)
        self.assertIsNone(_statistics([], [], 0)["top1_regret"])

    def test_fingerprint_selection(self):
        data = calibration_data()
        data["runs"].append(dict(data["runs"][2], fingerprint="old", metrics={"ods_short": 0}))
        r = check(data)
        self.assertEqual(r.metrics[-1]["pending"], 1)
        self.assertIsNone(r.metrics[-1]["value"])
        data["config"] = {"fingerprints": {"c1": {"ep3": "current"}}}
        self.assertEqual(check(data).issues, [])

    def test_failed_training_vs_missing_row(self):
        data = calibration_data()
        data["runs"][0]["ok"] = False
        self.assertEqual(check(data).metrics[-1]["value"], "ep5")
        del data["runs"][0]
        self.assertEqual(check(data).metrics[-1]["pending"], 1)

    def test_no_eligible_budget(self):
        data = calibration_data()
        data["report"]["thresholds"] = {"min_candidates": 8}
        data["report"]["recommended_budget"] = None
        for entry in data["report"]["l2_budgets"]:
            entry["rejected_because"] = ["too few candidates"]
        r = check(data)
        self.assertEqual(r.issues, [])
        self.assertIsNone(r.metrics[-1]["value"])
        self.assertEqual(r.metrics[-1]["pending"], 0)
