"""Confirmed review cases for event alignment, independent labels and publish checks."""
from __future__ import annotations

from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_eval import __main__ as cli
from agent_eval.io.validation import validate_outputs
from agent_eval.tests.test_pipeline import ROOT, episode, evaluate_rows, exchange, metric


def event(module, name, payload, line=1, **extra):
    return dict(task_id="r", trial_index=1, module=module, event=name,
                payload=payload, _evidence=f"events:{line}", **extra)


def retrieval(name="q", **fields):
    return dict(case_id=name, metric="retrieval_hit_at_k", expected_ids=["x"],
                returned_ids=["z", "x"], **fields)


class EventReview(unittest.TestCase):
    def test_missed_required_confirmation_cannot_raise_auc(self):
        raw = episode()
        message = raw["segments"][0]["messages"][-1]
        response = json.loads(message["content"])
        response["trajectory_budget"] = {"used_trials": 1}
        message["content"] = json.dumps(response)
        facts = dict(first_delta_gain=.04, gain_to_beat=.002, first_guarded=False, confirmation_started=False)
        result = evaluate_rows(raw, events=[event("M07", "scores", facts)],
                               configs=[dict(episode_id="r", seeds=[42, 43, 44])])
        self.assertEqual(metric(result, "auc_at_5")["value"], 0)
        self.assertIn("CONFIRMATION_NOT_STARTED", result["summary"]["issue_counts"])

    def test_unrelated_status_and_conflicting_score(self):
        a = event("M03", "diagnosis", {"status": "ok", "source": "callback"})
        b = event("M07", "scores", {"status": "confirmed", "source": "run",
                                     "l2_seed_metrics": {"42": {"ods_short": 100.}}}, 2)
        c = deepcopy(b)
        c["_evidence"] = "events:3"
        c["payload"]["l2_seed_metrics"]["42"]["ods_short"] += 1e-10
        valid = evaluate_rows(episode(), events=[a, b, c])
        self.assertEqual(valid["episodes"][0]["grade"], "B")
        self.assertNotIn("CONFLICTING_EVENT", valid["summary"]["issue_counts"])
        self.assertEqual(len(valid["segments"][0]["events"]), 3)
        c["payload"]["l2_seed_metrics"]["42"]["ods_short"] = 101.
        invalid = evaluate_rows(episode(), events=[a, b, c])
        self.assertEqual(invalid["episodes"][0]["grade"], "E")
        problem = next(i for i in invalid["issues"] if i["code"] == "CONFLICTING_EVENT")
        self.assertEqual((problem["field"], problem["previous_evidence"], problem["evidence"]),
                         ("l2_seed_metrics", "events:2", "events:3"))

    def test_repair_draft_cannot_change_delivered_digest(self):
        raw = episode()
        raw["segments"][0]["messages"][2:2] = exchange(
            "apply_patch", {"hypothesis": "draft"}, {"parent_exp_id": "exp_0", "exp_id": "draft"})
        def snapshot(name, digest):
            return event("M01", "snapshot", {"code_digest": digest, "config_digest": "cfg"}, exp_id=name)

        cfg = dict(episode_id="r", keep_mutable=False,
                   integrity=dict(artifact_code_digest="final", artifact_config_digest="cfg"))
        result = evaluate_rows(raw, configs=[cfg], events=[snapshot("draft", "old"), snapshot("exp_1", "final"),
                                                         snapshot("unseen", "third")])
        self.assertNotIn("CONFLICTING_EVENT", result["summary"]["issue_counts"])
        self.assertEqual(result["summary"]["issue_counts"]["UNMATCHED_EVENT"], 1)
        self.assertTrue(result["episodes"][0]["details"]["M01"]["artifact_match"])
        cfg["integrity"]["artifact_code_digest"] = "wrong"
        result = evaluate_rows(raw, configs=[cfg], events=[snapshot("exp_1", "final")])
        self.assertEqual(result["episodes"][0]["grade"], "E")

    def test_time_windows(self):
        def check(**values):
            facts = dict(split_ok=True, evidence="audit:1", **values)
            t = evaluate_rows(episode(), configs=[dict(episode_id="r", integrity=facts)])["episodes"][0]
            return t["details"]["M01"]["split_ok"], t["grade"]

        self.assertEqual(check(weather_available=5, issued_at=5), (True, "B"))
        self.assertEqual(check(train_target_end=2, valid_target_start=2, train_end_inclusive=True), (False, "E"))
        self.assertEqual(check(train_target_end=2, valid_target_start=2, train_end_inclusive=False), (True, "B"))
        self.assertEqual(check(weather_available="2026-01-01T10:01:00+08:00", issued_at="2026-01-01T02:00:00Z"),
                         (False, "E"))
        for facts in (dict(weather_available=3), dict(train_target_end=3, valid_target_start=3),
                      dict(weather_available=3, issued_at="bad"),
                      dict(weather_available=2, issued_at=4, weather_available_unit="s", issued_at_unit="ms")):
            self.assertEqual(check(**facts), (None, "B"))

    def test_independent_cases_and_requested_k(self):
        labels = [retrieval(), retrieval("b", k=3), retrieval("c", task_id="r"),
                  retrieval("d", task_id="absent"), retrieval("e", per_request=4, k=3)]
        result = evaluate_rows(episode(), configs=[dict(episode_id="r", per_request=1)], labels=labels)
        score = metric(result, "retrieval_hit_at_k")
        self.assertEqual((score["n"], score["d"], score["pending"]), (2, 3, 1))
        self.assertEqual(result["summary"]["issue_counts"]["UNKNOWN_LABEL_TASK"], 1)
        self.assertEqual(result["summary"]["issue_counts"]["RETRIEVAL_LIMIT_MISMATCH"], 1)

    def test_cli_case_only_and_input_provenance(self):
        with TemporaryDirectory(dir=ROOT) as tmp, patch.object(cli, "ROOT", Path(tmp)), redirect_stdout(StringIO()):
            root = Path(tmp)
            labels = root / "labels.jsonl"
            labels.write_text(json.dumps(retrieval()) + "\n")
            self.assertEqual(cli.main(["--labels", str(labels), "--batch-id", "queries", "--report"]), 0)
            dest = root / "evaluation_results/queries/unknown"
            summary = json.loads((dest / "summary.json").read_text())
            self.assertIn("独立标注", (dest / "report.md").read_text())
            self.assertEqual(summary["metrics"][0]["evidence"], [str(labels) + ":1"])
            self.assertEqual(summary["inputs"]["files"]["labels"]["path"], str(labels))
            self.assertFalse(summary["inputs"]["trace"])
            paths = dict(trace=episode(), labels=retrieval(), events=event("M03", "diagnosis", {}),
                         summaries={"episode_id": "r"}, manifest={"tasks": [{"episode_id": "r"}]}, options={})
            args = ["--batch-id", "complete"]
            for key, data in paths.items():
                path = root / (key + ".json")
                path.write_text(json.dumps(data))
                args.extend(["--" + key, str(path)])
            self.assertEqual(cli.main(args), 0)
            summary = json.loads((root / "evaluation_results/complete/unknown/summary.json").read_text())
            for name in paths:
                self.assertTrue(summary["inputs"][name])
            self.assertEqual(summary["inputs"]["files"]["options"]["sha256"], sha256(b"{}").hexdigest())


class OutputReview(unittest.TestCase):
    def test_evidence_is_scoped_and_truncation_is_explicit(self):
        rows = [dict(episode(), episode_id=f"ep{i}") for i in range(11)]
        result = evaluate_rows(*rows)
        self.assertEqual(metric(result, "tool_success")["evidence_total"], 11)
        self.assertTrue(metric(result, "tool_success")["evidence_truncated"])
        self.assertEqual(len(metric(result, "tool_success")["evidence"]), 10)
        validate_outputs(result)

    def test_damaged_summary_never_published(self):
        base = evaluate_rows(episode(), configs=[dict(episode_id="r")], products={"sft": []})
        validate_outputs(base)
        with TemporaryDirectory(dir=ROOT) as tmp, patch.object(cli, "ROOT", Path(tmp)):
            for damage in ("duplicate", "grade", "call", "exports", "ratio", "refs"):
                changed = deepcopy(base)
                s = changed["summary"]
                if damage == "duplicate":
                    s["metrics"].append(s["metrics"][0])
                elif damage == "grade":
                    s["grades"]["E"] += 1
                elif damage == "call":
                    s["counts"]["failed"] = 5
                elif damage == "exports":
                    s["exports"]["sft"]["actual"] += 1
                elif damage == "ratio":
                    metric(changed, "tool_success")["n"] = -1
                else:
                    metric(changed, "tool_success")["evidence_total"] = 0
                with self.subTest(damage=damage), self.assertRaisesRegex(ValueError, "评估结果校验失败"):
                    cli.save(changed)
                self.assertFalse((Path(tmp) / "evaluation_results/local/unknown").exists())
