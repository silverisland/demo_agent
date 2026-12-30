"""Regression cases for the independent M03 and M06 replay adapters."""
from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_eval.replay import diagnosis, verifier


ROOT = Path(__file__).resolve().parents[1]


def requires(*modules):
    return unittest.skipUnless(all(find_spec(name) for name in modules), "needs " + ", ".join(modules))


class TestNumericReplay(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=ROOT)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    @requires("numpy", "pandas")
    def test_known_bias_and_lag(self):
        cases = list(diagnosis.diagnosis_cases(self.root))
        self.assertEqual(len(cases), 4)
        self.assertTrue(all(c.passed for c in cases), cases)
        self.assertEqual(cases[0].actual, {"bias_pct": 5.0, "nrmse_pct": 5.0})
        self.assertEqual({c.actual["ramp_lag_steps"] for c in cases[1:]}, {-2, 0, 2})

    @requires("numpy", "torch")
    def test_probe_feature_denominator_and_missing_drop(self):
        cases = list(diagnosis.probe_cases(self.root))
        self.assertEqual(len(cases), 5)
        self.assertTrue(all(c.passed for c in cases), cases)
        by_status = {c.actual: c.details for c in cases}
        self.assertGreater(by_status["used"]["drop"], 3)
        self.assertLess(by_status["harmful"]["drop"], 0)
        self.assertEqual(by_status["unused"]["drop"], 0)
        for status in ("not_read", "not_measurable"):
            self.assertNotIn("drop", by_status[status])

    def test_correct_label_with_inconsistent_drop_fails(self):
        for label, item in (("unused", {}), ("not_read", {"drop": 0}), ("harmful", {"drop": 2}),
                            ("used", {"drop": 3}), ("not_measurable", {"drop": None})):
            self.assertFalse(diagnosis._drop_matches(label, item))

    def test_syntax_only_when_contract_deps_missing(self):
        with patch.object(verifier, "import_module", side_effect=ModuleNotFoundError("torch")):
            cases = verifier.run(self.root)
            valid, broken = next(cases), next(cases)
            with self.assertRaisesRegex(ImportError, "torch"):
                next(cases)
        self.assertEqual((valid.actual, broken.actual), (True, False))
        self.assertEqual(broken.details["failed_check"], "ast")
        self.assertEqual(valid.details["scope"], "syntax")
        self.assertFalse(list(self.root.iterdir()))

    @requires("numpy", "torch", "yaml", "transformers")
    def test_contract_matrix_and_cleanup(self):
        paths = sys.path[:]
        cases = list(verifier.run(self.root))
        self.assertEqual(sys.path, paths)
        self.assertFalse(list(self.root.iterdir()))
        self.assertEqual(sum(c.metric == "l1_false_accept" for c in cases), 5)
        self.assertEqual(sum(c.metric == "l1_false_reject" for c in cases), 4)
        self.assertTrue(all(c.passed for c in cases), cases)
        self.assertEqual({c.group["check"] for c in cases}, {"syntax", "shape", "loss", "gradient"})
        for case in cases:
            self.assertEqual(case.details["failed_check"], case.details["expected_failure"], case.name)
