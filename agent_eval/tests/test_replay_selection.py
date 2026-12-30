"""M08 controlled replay and fault injection."""
from __future__ import annotations

from collections import Counter
from importlib.util import find_spec
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


@unittest.skipUnless(sys.version_info >= (3, 11) and find_spec("yaml") and find_spec("solarevo"),
                     "needs SolarEvo, Python 3.11+ and PyYAML")
class TestSelectionReplay(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=Path(__file__).resolve().parents[1])
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_selection_matrix(self):
        from agent_eval.replay import selection

        cases = {case.name: case for case in selection.run(self.root)}
        self.assertEqual(Counter(c.group["mode"] for c in cases.values()),
                         {"rollout_tree": 6, "inference_funnel": 6})
        for name, case in cases.items():
            with self.subTest(name=name):
                self.assertEqual(case.metric, "selection_mismatches")
                self.assertEqual(case.expected, case.actual)
                self.assertTrue(case.passed)

        path = cases["two_levels"]
        self.assertEqual(path.details["folds"]["n_1_2"], "l1_exhausted")
        self.assertEqual(path.actual["delivery"], ["n_2_1", "exp_2", .05])
        self.assertEqual(path.actual["winner_marginal"], .03)
        self.assertEqual(cases["beam_regions"].actual["expanded"], ["n_1_0", "n_1_2"])
        self.assertEqual(cases["exclude_unchanged"].actual["expanded"], ["n_1_2"])
        self.assertEqual(cases["skip_unchanged"].actual["proposed"], ["n_1_0", "n_1_1", "n_1_2"])
        self.assertEqual(cases["skip_unchanged"].actual["l2_started"], ["n_1_2"])
        self.assertEqual(cases["deduplicate_code"].actual["l2_started"], ["n_1_0", "n_1_2"])
        self.assertEqual(cases["deduplicate_hpo"].actual["hpo_started"], ["n_1_0", "n_1_2"])

    def test_extra_launch_invisible_in_trace_is_a_mismatch(self):
        from agent_eval.replay import selection
        from agent_eval.replay.fixtures.tree import trial

        play = selection.play

        def extra_launch(root, world, **settings):
            record = play(root, world, **settings)
            world.trained.append("n_1_1")
            return record

        with patch.object(selection, "play", extra_launch):
            case = selection._check(self.root, "extra", [trial("a"), trial("b")], {"a": .01},
                                    train=[0], eval_top_k=1, best=("n_1_0", "exp_1", .01))
        self.assertFalse(case.passed)
        self.assertEqual(case.actual["scored"], case.expected["scored"])
        self.assertEqual(case.actual["l2_started"], ["n_1_0", "n_1_1"])
