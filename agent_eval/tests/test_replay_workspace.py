"""Positive and negative controls for M01 and the offline M05 index."""
from __future__ import annotations

import sqlite3
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent_eval.replay import knowledge, workspace


class ScratchCase(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=Path(__file__).resolve().parents[1])
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def collect(self, function):
        cases = list(function(self.root))
        by_name = {case.name: case for case in cases}
        self.assertEqual(len(by_name), len(cases))
        return by_name


@unittest.skipUnless(sys.version_info >= (3, 11), "SolarEvo workspaces need Python 3.11")
class TestWorkspaceReplay(ScratchCase):
    def test_workspace_controls_and_cleanup(self):
        cases = self.collect(workspace.isolation_cases)
        self.assertEqual(len(cases), 9)
        self.assertFalse([c for c in cases.values() if not c.passed])
        self.assertTrue(cases["snapshot_tampering"].actual["refused"])
        self.assertFalse(list((self.root / "runs").rglob("workspace")))

    def test_missing_frozen_check_is_detected(self):
        from solarevo.verifiers.workspace import WorkspaceManager

        with patch.object(WorkspaceManager, "verify_frozen", return_value=None):
            cases = self.collect(workspace.isolation_cases)
        self.assertEqual({c.name for c in cases.values() if not c.passed},
                         {"frozen_added", "frozen_modified", "frozen_deleted"})

    @unittest.skipUnless(find_spec("yaml"), "SolarEvo episodes need PyYAML")
    def test_episode_cache_tracks_only_score_inputs(self):
        cases = self.collect(workspace.cache_cases)
        self.assertFalse([c for c in cases.values() if not c.passed])
        original = cases["cold"].details["fingerprint"]
        for key in ("repeat", "timeout_only", "restored_model"):
            self.assertEqual(cases[key].details["fingerprint"], original)
            self.assertTrue(cases[key].actual["baseline_cached"])
        for key in ("station", "split", "training_epochs", "training_seed", "model_content", "training_data"):
            self.assertNotEqual(cases[key].details["fingerprint"], original)
            self.assertFalse(cases[key].actual["baseline_cached"])
        self.assertEqual(cases["concurrent"].actual, {"computations": 1, "correct_reads": 4})

    @unittest.skipUnless(find_spec("yaml"), "SolarEvo episodes need PyYAML")
    def test_constant_fingerprint_is_not_a_successful_hit(self):
        from solarevo.verifiers.workspace import BaselineCache

        with patch.object(BaselineCache, "fingerprint", return_value="0" * 64):
            cases = self.collect(workspace.cache_cases)
        self.assertTrue(cases["repeat"].passed)
        for key in ("station", "training_epochs", "model_content", "training_data"):
            self.assertFalse(cases[key].passed)


class TestKnowledgeReplay(ScratchCase):
    def test_persisted_index_after_update_and_prune(self):
        db = sqlite3.connect(":memory:")
        try:
            db.execute("CREATE VIRTUAL TABLE probe USING fts5(title)")
        except sqlite3.OperationalError:
            self.skipTest("SQLite FTS5 unavailable")
        finally:
            db.close()
        cases = self.collect(knowledge.run)
        self.assertFalse([c for c in cases.values() if not c.passed])
        self.assertTrue(cases["build.edge.exo_gated->exo_base"].actual)
        self.assertFalse(cases["update.edge.exo_gated->exo_base"].actual)
        self.assertEqual(cases["update.content.exo_gated"].actual["terms"], ["revised"])
        self.assertTrue(cases["update.paper.exo_lagged"].actual)
        self.assertFalse(cases["prune.paper.exo_lagged"].actual)
        self.assertFalse(cases["prune.edge.new_one->exo_base"].actual)

    def test_missing_extra_and_stale_are_counted_per_record(self):
        wanted = [dict(paper_id="a", title="A", abstract="Current", cites=["b"]),
                  dict(paper_id="b", title="B", abstract="Current")]
        observed = {"a": dict(title="A", abstract="Old", terms=[]), "c": {}}
        cases = knowledge._compare("update", wanted, observed, {("a", "c")})
        self.assertEqual({c.name: c.group["difference"] for c in cases if not c.passed}, {
            "update.paper.b": "missing", "update.edge.a->b": "missing", "update.paper.c": "extra",
            "update.edge.a->c": "extra", "update.content.a": "stale",
        })
