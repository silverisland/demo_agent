"""Regression tests for M11 decisions that differ from export reconstruction."""
from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_eval import __main__ as cli
from agent_eval.core import Report, rows
from agent_eval.pipeline import evaluate
from agent_eval.tests.test_exports import audit, fixture, pair, sample
from agent_eval.tests.test_pipeline import episode
from agent_eval.training.exports import audit_exports


ROOT = Path(__file__).resolve().parents[1]


def items():
    return [dict(tree_id="t", node_id=str(i), sibling_group_id="root:d1", depth=1,
                 value=v, global_advantage=d, local_advantage=d, advantage=d*1.5, weight=1)
            for i, v, d in [(1, 4.95, 1.5), (2, 1.95, -1.5)]]


class TestExportReview(unittest.TestCase):
    def test_final_dpo_metric_and_separate_supervision_metric(self):
        for grade, splits, expected in (("B", {"s": "train"}, "pass"), ("B", {}, "pending"),
                                        ("B", {"s": "test"}, "fail"), ("E", {"s": "train"}, "fail")):
            with self.subTest(grade=grade, splits=splits):
                task, report = fixture(), Report()
                task["grade"] = grade
                products = {"dpo": [dict(data=pair(), evidence="dpo:1")],
                            "sft": [dict(data=sample(), evidence="sft:1")]}
                audit_exports([task], products, {"training_splits": splits}, report)
                metrics = {m["metric"]: m for m in report.metrics}
                dpo = metrics["dpo_valid"]
                self.assertEqual((dpo["n"], dpo["d"], dpo["pending"]),
                                 (int(expected == "pass"), 1, int(expected == "pending")))
                self.assertEqual(dpo["evidence"], ["dpo:1"])
                self.assertEqual(metrics["sft_auto_clean"]["value"], 1.)
                for r in task["details"]["M11"]["samples"]:
                    self.assertEqual(r["export_match"], "pass")
                    self.assertEqual(r["training_status"][r["sample_type"]], expected)

    def test_malformed_container_causes_nonzero_gate(self):
        with TemporaryDirectory(dir=ROOT) as temp, patch.object(cli, "ROOT", Path(temp)):
            path = Path(temp)
            (path / "trace").write_text(json.dumps(episode()))
            (path / "bad").write_text('{"items":null}\n')
            with redirect_stdout(StringIO()):
                code = cli.main(["--trace", str(path / "trace"), "--advantage", str(path / "bad"),
                                 "--batch-id", "invalid", "--fail-on-issue"])
            self.assertEqual(code, 1)
            dest = path / "evaluation_results/invalid/unknown"
            issues = [json.loads(r) for r in (dest / "issues.jsonl").read_text().splitlines()]
            self.assertEqual([i["code"] for i in issues if i["status"] == "fail"], ["BAD_EXPORT_ROW"])

    def test_malformed_batch_keeps_missing_and_sibling_counts(self):
        for bad in (None, {}, "bad"):
            counts, codes = audit(fixture(), "advantage", [dict(items=bad)])
            self.assertEqual((counts["extra"], counts["failed"], counts["missing"]), (1, 1, 2))
            self.assertIn("BAD_EXPORT_ROW", codes)
        batch = dict(items=[items()[0], None], excluded_nodes=[], is_zero_variance_group=False)
        counts, codes = audit(fixture(), "advantage", [batch])
        self.assertEqual((counts["passed"], counts["failed"], counts["missing"]), (1, 1, 1))
        counts, codes = audit(fixture(), "advantage", [dict(batch, items=items(), excluded_nodes=None)])
        self.assertIn("ADVANTAGE_BATCH_METADATA_MISMATCH", codes)
        self.assertEqual(counts["failed"], 2)

    def test_advantage_confirmation_contributes_only_when_net_gain_positive(self):
        for state, result in (("confirmed", "passed"), ("error", "failed"),
                              ("refuted", "failed"), ("unknown", "pending")):
            task = fixture()
            task["units"][0]["confirmation_state"] = state
            counts, codes = audit(task, "advantage", items(), require_confirmation=True)
            self.assertEqual((counts["mismatched"], counts[result]), (0, 2))
            self.assertEqual(counts["excluded_check_pending"], 1)
            self.assertEqual("UNCONFIRMED_REWARD" in codes, result == "failed")
        task["units"][0]["confirmation_state"] = "refuted"
        task["units"][0]["segment"]["failure_tag"] = "UNCONFIRMED_NOISE"
        self.assertNotIn("UNCONFIRMED_REWARD", audit(task, "advantage", items())[1])

    def test_compacted_context_flags_and_eligibility(self):
        for kind, records in (("sft", [sample()]), ("dpo", [pair()]), ("advantage", items())):
            task = fixture()
            task["raw"]["compact_tool_history"] = True
            stats, codes = audit(task, kind, [] if kind == "dpo" else records)
            self.assertIn("COMPACTED_CONTEXT", codes)
            if kind == "sft":
                self.assertEqual(stats["passed"], 1)
            elif kind == "dpo":
                self.assertEqual(stats["expected"], 0)
            else:
                self.assertIn("COMPACT_ADVANTAGE_REJECTED", codes)
                self.assertEqual((stats["mismatched"], stats["failed"]), (0, 2))
            stats, codes = audit(task, kind, records, allow_compacted=True)
            self.assertEqual(stats["passed"], len(records))
            self.assertIn("COMPACTED_CONTEXT", codes)
            stats, _ = audit(task, kind, records, allow_compacted=True, strict_context=True)
            self.assertEqual(stats["pending"], len(records))

    def test_required_confirmation_missed_cannot_be_used_for_training(self):
        for kind, data in (("advantage", items()), ("dpo", [pair()])):
            task = fixture()
            winner = task["units"][0]
            winner.update(confirmation_state="not_triggered", confirmation_required=False)
            self.assertEqual(audit(task, kind, data)[0]["passed"], len(data))
            winner["confirmation_required"] = True
            self.assertEqual(audit(task, kind, data)[0]["failed"], len(data))

    def test_invalid_options_are_rejected_even_for_empty_exports(self):
        for options in ({"min_margin": -1}, {"max_pairs_per_group": 0}, {"child_weight": 1.2},
                        {"positive_ids": [["t", True]]}, {"local_signal": "wrong"}, {"hint_leaks": "unknown"},
                        {"strip_external_hints": "false"}, {"allowed_verdicts": ["confirmed"]}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                audit(fixture(), "dpo", [], **options)

    def test_unknown_filtered_and_missing_targets(self):
        stats, codes = audit(fixture(), "sft", [], positive_ids=[["t", "1"], ["t", "2"], ["t", "missing"]])
        self.assertEqual(codes, {"UNKNOWN_POSITIVE_SOURCE", "POSITIVE_NOT_EXPORTED", "MISSING_EXPORT"})
        self.assertEqual((stats["positive_requested"], stats["positive_missing"]), (3, 3))

    def test_filtered_sft_requires_independent_same_version_verdict(self):
        src = ROOT / "examples/confirmation_failure"
        cfg = json.loads((src / "manifest.json").read_text())["tasks"]
        cfg[0]["l3_fingerprint"] = "test"
        verdict = dict(tree_id="t", best_exp_id="exp_1", best_node_id="n_1_1",
                       fingerprint="test", verdict="confirmed")
        products = {"sft": list(rows([src / "sft.jsonl"]))}
        failed = [dict(verdict, verdict="failed")]
        for filtered, other, expected in ((True, None, "pending"), (True, [], "pending"),
                                          (True, failed, "fail"), (False, failed, "pass")):
            options = dict(training_splits={"s1": "held_in"})
            if filtered:
                options["l3_verdicts"] = {"t": verdict}
            report = evaluate(rows([src / "tree.jsonl"]), configs=cfg, verdicts=other,
                              products=products, options=options)
            detail = report["episodes"][0]["details"]["M11"]["samples"][0]
            self.assertEqual(detail["export_match"], "pass")
            self.assertEqual(detail["training_status"]["sft"], expected)

    def test_run_kind_and_noise_are_checked_for_filtered_samples(self):
        for kind, noise, expected in (("tree", "pass", "passed"), ("episode", "pass", "failed"),
                                      ("tree", "pending", "pending")):
            task = fixture()
            task["details"]["M09"] = dict(fingerprint="fp", l3_verdict="confirmed", noise_check=noise)
            verdict = dict(best_exp_id="exp_1", best_node_id="1", fingerprint="fp",
                           verdict="confirmed", run_kind=kind)
            stats, _ = audit(task, "sft", [sample()], l3_verdicts={"t": verdict})
            self.assertEqual(stats[expected], 1)

    def test_episode_id_cannot_certify_a_same_named_tree(self):
        task = fixture()
        task["details"]["M09"] = dict(fingerprint="fp", l3_verdict="confirmed", noise_check="pass")
        verdict = dict(episode_id="t", best_exp_id="exp_1", best_node_id="1",
                       fingerprint="fp", verdict="confirmed")
        stats, codes = audit(task, "sft", [sample()], l3_verdicts={"t": verdict})
        self.assertEqual(stats["failed"], 1)
        self.assertIn("L3_VERSION_MISMATCH", codes)
