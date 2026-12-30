"""Replay integration, aggregation and failure paths. No imports from SolarEvo tests."""
from __future__ import annotations

from contextlib import redirect_stdout
from dataclasses import asdict
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_eval.replay import __main__ as cli
from agent_eval.replay import runner, worker
from agent_eval.replay.cases import Case
from agent_eval.replay.report import summarize


def row(module, *args, **kwargs):
    return dict(module=module, **asdict(Case(*args, **kwargs)))


def overall(results):
    return {r["metric"]: r for r in results["summary"]["metrics"] if not r["group"]}


class TestReplay(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=runner.ROOT)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_denominators_false_accept_and_false_reject(self):
        cases = [row("M06", "l1_false_accept", "bad", False, True),
                 row("M06", "l1_false_accept", "syntax", False, False),
                 row("M06", "l1_false_reject", "good", True, False)]
        results = summarize("test", "v1", ["M06"], dict(cases=cases, errors=[]))
        metrics = overall(results)
        self.assertEqual(metrics["l1_false_accept"]["value"], .5)
        self.assertEqual(metrics["l1_false_reject"]["value"], 1.)
        self.assertEqual([i["evidence"] for i in results["issues"]], ["cases.jsonl:1", "cases.jsonl:3"])
        with patch.object(cli, "ROOT", self.root), patch.object(cli, "replay", return_value=results):
            with redirect_stdout(StringIO()):
                self.assertEqual(cli.main(["--fail-on-issue"]), 1)

    def test_no_credit_for_empty_suite_and_partial_dependency(self):
        def partial(root):
            yield Case("l1_false_accept", "invalid", False, False, group={"check": "syntax"})
            yield Case("l1_false_reject", "valid", True, True, group={"check": "syntax"})
            raise ModuleNotFoundError("missing torch")

        with patch("agent_eval.replay.verifier.run", partial), \
                patch("agent_eval.replay.knowledge.run", return_value=[]):
            data = worker.collect(self.root, ["M05", "M06"])
        results = summarize("partial", "v1", ["M05", "M06"], data)
        self.assertEqual(len(results["cases"]), 2)
        self.assertEqual(results["summary"]["coverage"], {"fail": 1, "pending": 2})
        metrics = overall(results)
        self.assertIsNone(metrics["index_mismatches"]["value"])
        self.assertEqual(metrics["l1_false_accept"]["d"], 1)
        self.assertEqual(metrics["l1_false_accept"]["status"], "pending")
        with patch.object(cli, "ROOT", self.root), patch.object(cli, "replay", return_value=results):
            with redirect_stdout(StringIO()):
                self.assertEqual(cli.main([]), 2)
        self.assertIn("missing torch", (self.root / "evaluation_results/partial/v1/report.md").read_text())

    def test_weighted_lengths_and_extra_entries(self):
        cases = [row("M02", "outline_accuracy", "a", True, False),
                 row("M02", "outline_extras", "extra", 0, 3)]
        for raw, sent in ((100, 50), (10, 65)):
            cases.append(row("M02", "context_reduction", str(raw), True, True,
                             details=dict(raw_length=raw, sent_length=sent, length_unit="token")))
        results = summarize("test", "v1", ["M02"], dict(cases=cases, errors=[]), tokenizer="test")
        metrics = overall(results)
        self.assertEqual(metrics["outline_extras"]["value"], 3)
        self.assertEqual(metrics["outline_accuracy"]["d"], 1)
        self.assertAlmostEqual(metrics["context_reduction"]["value"], 1 - 115 / 110)

    @unittest.skipUnless(sys.version_info >= (3, 11), "SolarEvo replay needs Python >= 3.11")
    def test_cli_output_and_module_scope(self):
        with patch.object(cli, "ROOT", self.root), redirect_stdout(StringIO()):
            code = cli.main(["--module", "M05", "--module", "M05", "--batch-id", "index"])
        self.assertEqual(code, 0)
        dest = self.root / "evaluation_results/index/unknown"
        self.assertEqual({f.name for f in dest.iterdir()},
                         {"summary.json", "cases.jsonl", "issues.jsonl", "report.md"})
        summary = json.loads((dest / "summary.json").read_text())
        self.assertEqual(summary["modules"], ["M05"])
        self.assertEqual(summary["coverage"], {"pass": 1})
        self.assertEqual(summary["case_count"], len((dest / "cases.jsonl").read_text().splitlines()))
        self.assertEqual((dest / "issues.jsonl").read_text(), "")
        with self.assertRaises(ValueError):
            runner.replay("test", "v1", modules=["M05"], tokenizer=self.root)


@unittest.skipUnless(sys.version_info >= (3, 11) and find_spec("yaml"), "needs Python >= 3.11 and PyYAML")
class TestContextAndLedger(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=runner.ROOT)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_outline_wrong_range_and_extra(self):
        from agent_eval.replay.context import MODEL_REL, outline_cases
        result = f"- {MODEL_REL}: class M6Model (L4-L12); def extra (L1-L1)"
        with patch("solarevo.tools.build_code_outline", return_value=result):
            cases = list(outline_cases(self.root))
        self.assertEqual(len(cases), 6)
        self.assertTrue(all(not c.passed for c in cases))
        self.assertEqual(cases[0].actual, (4, 12))
        self.assertEqual(cases[-1].actual, 1)

    def test_character_fallback_and_ledger(self):
        data = runner.replay("test", "v1", modules=["M02", "M04"])
        self.assertFalse(data["issues"], data["issues"])
        metrics = overall(data)
        self.assertNotIn("context_reduction", metrics)
        self.assertEqual(data["summary"]["skipped"][0]["metric"], "context_reduction")
        self.assertEqual(metrics["outline_accuracy"]["n"], 5)
        self.assertGreater(metrics["char_reduction"]["value"], 0)
        requests = [c for c in data["cases"] if c["metric"] == "char_reduction"]
        self.assertEqual(len(requests), 24)
        self.assertEqual({r["group"]["mode"] for r in requests}, {"episode", "rollout_tree"})
        self.assertEqual(metrics["ledger_accuracy"]["n"], 18)
        active = {r["name"]: r["actual"] for r in data["cases"] if r["metric"] == "ledger_accuracy"}
        self.assertEqual(active["repair.loss_head"]["attempts"], 2)
        self.assertEqual(active["rollback_hpo.norm_embed"]["attempts"], 0)
        self.assertEqual(active["failed_l1.backbone_block"]["status"], "failed")

    def test_independent_compression_policy(self):
        from agent_eval.replay.context import _policy

        def reply(**fields):
            return {"role": "tool", "content": json.dumps(fields)}

        raw = [reply(result={"start_line": i}) for i in range(4)]
        failed = reply(error={"message": "Traceback\nValueError: bad shape"})
        short = reply(error={"message": "ValueError: bad shape"})
        passed = reply(result={"l1_passed": True})
        self.assertFalse(_policy(raw, raw)["recent_reads"])
        self.assertFalse(_policy([failed], [short])["repaired_error"])
        self.assertFalse(_policy([failed, passed], [failed, passed])["repaired_error"])
        self.assertTrue(_policy([failed, passed], [short, passed])["repaired_error"])

    def test_missing_ledger_entry_counts_as_incorrect(self):
        from agent_eval.replay.research import run
        from solarevo.autoresearch import roi_ledger

        build = roi_ledger.build_ledger

        def drop_region(*args, **kwargs):
            return {k: v for k, v in build(*args, **kwargs).items() if k != "loss_head"}

        with patch.object(roi_ledger, "build_ledger", drop_region):
            cases = list(run(self.root))
        self.assertEqual(len(cases), 18)
        self.assertEqual([c.name for c in cases if not c.passed],
                         ["repair.loss_head", "rollback_hpo.loss_head", "failed_l1.loss_head"])

    @unittest.skipUnless(find_spec("transformers") and find_spec("tokenizers"), "needs local tokenizer libraries")
    def test_local_template_token_path(self):
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast

        # Tiny test vocabulary for API verification only, never used as a model baseline.
        tok = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        template = "{{ tools|tojson }} {{ messages|tojson }} {% if add_generation_prompt %}assistant{% endif %}"
        PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]",
                                chat_template=template).save_pretrained(self.root)
        results = runner.replay("test", "v1", modules=["M02"], tokenizer=self.root)
        self.assertFalse(results["issues"], results["issues"])
        metrics = overall(results)
        self.assertNotIn("char_reduction", metrics)
        cut = metrics["context_reduction"]
        self.assertEqual((cut["length_unit"], cut["cases"]), ("token", 24))
        self.assertGreater(cut["raw_length"], cut["sent_length"])
        self.assertAlmostEqual(cut["value"], 1 - cut["sent_length"] / cut["raw_length"])
