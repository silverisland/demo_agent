"""End-to-end tests with local data only. Never import the SolarEvo runtime."""
from __future__ import annotations

import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from agent_eval import __main__ as cli
from agent_eval.core import rows
from agent_eval.io.inputs import load_manifest
from agent_eval.pipeline import evaluate


ROOT = Path(__file__).resolve().parents[1]
MOCK = ROOT.parent / "experiments/m6_mock_audit_round1/trace.jsonl"


def exchange(name, args, result, error=None):
    # Reusing the same ID in different turns is permitted by the protocol.
    req = dict(id="r", type="function", function=dict(name=name, arguments=json.dumps(args)))
    reply = dict(ok=True, result=result) if not error else dict(ok=False, error=dict(code=error))
    return [dict(role="assistant", content="", tool_calls=[req], loss_mask=1),
            dict(role="tool", tool_call_id="r", content=json.dumps(reply), loss_mask=0)]


def prompt(text='Baseline diagnosis (exp_0):\n{"bias": 3}'):
    return [dict(role="system", content="sys", loss_mask=0), dict(role="user", content=text, loss_mask=0)]


def score(exp="exp_1", gain=0.04, **extra):
    return exchange("verify_and_run", dict(mode="l2", exp_id=exp),
                    dict(mode="l2", exp_id=exp, delta_gain=gain, **extra))


def episode():
    messages = prompt()
    messages += exchange("apply_patch", {"hypothesis": "remove bias"},
                         {"parent_exp_id": "exp_0", "exp_id": "exp_1"})
    messages += exchange("verify_and_run", {"mode": "l1"},
                         dict(mode="l1", exp_id="exp_1", l1_passed=True))
    messages += score()
    finish = prompt("Lineage table:\nexp_id | delta_gain\nexp_1 | +0.0400")
    finish += exchange("rollback_or_finish", dict(mode="finish", target_exp_id="exp_1", summary="improved"),
                       dict(mode="finish", best_exp_id="exp_1", delta_gain=.04, summary="improved"))
    return dict(trace_schema_version="solarevo-trace/1", episode_id="r", best_exp_id="exp_1",
                termination_reason="finish", significance_delta=.002, station_id="s", segments=[
                    dict(messages=messages, trial_index=1, fold_reason="l2_result", exp_id="exp_1",
                         parent_exp_id="exp_0", trial_kind="arch", delta_gain=.04),
                    dict(messages=finish, trial_index=2, fold_reason="finish")])


def evaluate_rows(*records, **kw):
    return evaluate([{"data": rec, "evidence": f"synthetic:{i}"} for i, rec in enumerate(records, 1)],
                    debug=True, **kw)


def metric(r, name):
    return next(m for m in r["summary"]["metrics"] if m["metric"] == name and not m["group"])


class PipelineTests(unittest.TestCase):
    def test_mock(self):
        result = evaluate(rows([MOCK]))
        for name, n, d in [("tool_success", 3, 10), ("pairing_rate", 10, 10),
                           ("no_call_rate", 2, 12), ("effective_experiment", 0, 1)]:
            self.assertEqual((metric(result, name)["n"], metric(result, name)["d"]), (n, d))
        self.assertEqual(result["episodes"][0]["grade"], "D")
        self.assertIsNone(metric(result, "score_traceability")["value"])
        self.assertNotIn("grades", result["summary"])

    def test_credit_reconciliation(self):
        raw = episode()
        raw["split_group"] = "train"
        raw["segments"][0]["external_hints_meta"] = dict(source="pasa", items=[{"id": "p1"}, {"id": "p2"}])
        config = [dict(episode_id="r", paper_outcomes="write")]
        row = dict(episode_id="r", exp_id="exp_1", split_group="train", paper_id="p1", delta_gain=.02)
        r = evaluate_rows(raw, configs=config, outcomes=[row, dict(row, paper_id="p2")])
        self.assertEqual(metric(r, "credit_mismatches")["value"], 0)
        r = evaluate_rows(raw, configs=config, outcomes=[row, row])
        self.assertEqual(metric(r, "credit_mismatches")["value"], 2)

    def test_env_capture(self):
        r = evaluate_rows(episode(), checks=["PASS  python ok", "WARN repo", "FAIL  api error"])
        self.assertEqual(metric(r, "environment_failures")["value"], 1)

    def test_missing_reply(self):
        record = next(rows([MOCK]))["data"]
        del record["segments"][0]["messages"][21]
        result = evaluate_rows(record)
        self.assertEqual(metric(result, "pairing_rate")["n"], 9)
        self.assertEqual(result["episodes"][0]["grade"], "pending")
        missed = [i["message_index"] for i in result["issues"] if i["code"] == "UNPAIRED_CALL"]
        self.assertEqual(missed, [21])

    def test_two_credit_trial(self):
        raw = episode()
        msg = raw["segments"][0]["messages"][-1]
        reply = json.loads(msg["content"])
        reply["trajectory_budget"] = {"used_trials": 2}
        msg["content"] = json.dumps(reply)
        result = evaluate_rows(raw)
        self.assertAlmostEqual(metric(result, "auc_at_5")["value"], (0 + .04 * 4) / 5)

    def test_native_export_failure_fixture(self):
        folder = ROOT / "examples/confirmation_failure"
        products = {k: list(rows([folder / (k + ".jsonl")])) for k in ("sft", "dpo", "advantage")}
        report = evaluate(rows([folder / "tree.jsonl"]), products=products,
                          configs=load_manifest(folder / "manifest.json")[1],
                          options=json.loads((folder / "options.json").read_text()))
        exports = report["summary"]["exports"]
        self.assertEqual(exports["sft"]["passed"], 1)
        self.assertEqual(exports["dpo"]["failed"], 1)
        self.assertEqual(exports["dpo"]["unconfirmed_winners"], 1)
        self.assertEqual(exports["advantage"]["failed"], 2)
        self.assertEqual(metric(report, "advantage_errors")["value"], 0)
        self.assertTrue(all(row["mismatched"] == 0 for row in exports.values()))

    def test_observed_mode_does_not_infer_manifest(self):
        r = evaluate_rows(None, episode())
        self.assertEqual(r["summary"]["scope"], "observed_only")
        self.assertEqual(metric(r, "record_valid")["value"], .5)
        self.assertNotIn("task_completion", [m["metric"] for m in r["summary"]["metrics"]])

    def test_claims_and_sources_are_independent(self):
        raw = episode()
        before = copy.deepcopy(raw)
        result = evaluate_rows(raw)
        self.assertEqual(raw, before)
        self.assertEqual(result["episodes"][0]["grade"], "B")
        self.assertEqual(metric(result, "score_traceability")["value"], 1)
        self.assertEqual(metric(result, "evidence_complete")["value"], 1)
        del raw["segments"][0]["messages"][2:6]
        result = evaluate_rows(raw)
        self.assertEqual(metric(result, "effective_experiment")["value"], 1)
        self.assertEqual(metric(result, "score_traceability")["value"], 0)
        self.assertEqual(result["episodes"][0]["grade"], "pending")

    def test_conflicting_score(self):
        raw = episode()
        raw["segments"][0]["delta_gain"] = .9
        r = evaluate_rows(raw)
        self.assertEqual(r["episodes"][0]["grade"], "E")
        self.assertIn("SCORE_CONFLICT", r["summary"]["issue_counts"])

    def test_delayed_reply(self):
        raw = episode()
        m = raw["segments"][0]["messages"]
        m[2]["tool_calls"][0]["id"] = m[3]["tool_call_id"] = "late"
        m[3], m[4] = m[4], m[3]
        r = evaluate_rows(raw)
        self.assertEqual(metric(r, "pairing_rate")["value"], .75)
        self.assertEqual(r["summary"]["counts"]["orphan_replies"], 1)

    def test_skipped_format_and_duplicate(self):
        raw = episode()
        m = raw["segments"][0]["messages"]
        m[3]["content"] = '{"ok":false,"error":{"code":"SKIPPED_AFTER_FOLD"},"failure_tag":"FORMAT_ERR"}'
        m[4]["tool_calls"] *= 2
        r = evaluate_rows(raw)
        self.assertEqual(metric(r, "format_error_rate")["n"], 0)
        self.assertEqual(r["summary"]["counts"]["skipped"], 1)
        self.assertEqual(r["summary"]["counts"]["unpaired"], 2)

    def test_missing_and_duplicates(self):
        cfg = [dict(episode_id="r", task_id="task"), dict(episode_id="missing")]
        r = evaluate_rows(episode(), configs=cfg)
        self.assertEqual(metric(r, "task_coverage")["value"], .5)
        self.assertEqual(metric(r, "effective_experiment")["value"], .5)
        self.assertEqual(r["summary"]["grades"]["pending"], 1)
        r = evaluate_rows(episode(), None, episode(), configs=cfg)
        self.assertEqual(r["summary"]["grades"]["E"], 1)
        self.assertEqual(sum(r["summary"]["grades"].values()), 2)
        self.assertEqual(metric(r, "record_valid")["d"], 3)

    def test_hpo_from_baseline(self):
        raw = episode()
        raw["segments"][0].update(trial_kind="hpo", messages=prompt() + exchange(
            "verify_and_run", {"mode": "l2_hpo", "exp_id": "exp_0"},
            dict(mode="l2_hpo", exp_id="exp_1", parent_exp_id="exp_0", delta_gain=.04, gain_over_parent=.04)))
        r = evaluate_rows(raw)
        self.assertEqual(metric(r, "score_traceability")["value"], 1)
        self.assertEqual(metric(r, "hpo_gain")["value"], .04)
        self.assertTrue(r["episodes"][0]["details"]["M10"]["hpo_only"])

    def test_grade_a_needs_full_evidence(self):
        raw = episode()
        cfg = dict(episode_id="r", station_id="s", seeds=[42, 43], noise_delta=.002,
                   l3_fingerprint="f", l3_noise_seeds=[42, 43], integrity=dict(frozen_ok=True, snapshot_ok=True,
                                                       split_ok=True, artifact_match=True, evidence="audit:1"))
        def boards(value):
            return {str(seed): dict.fromkeys(("ods_ultra_short", "ods_short", "nanwang_ultra_short",
                                                "nanwang_short"), value) for seed in cfg["seeds"]}
        cfg["l3_seed_baselines"] = boards(100)
        verdict = dict(episode_id="r", best_exp_id="exp_1", station_id="s", fingerprint="f",
                       l2_delta_gain=.04, verdict="confirmed", l2_threshold=.002, l3_threshold=.002,
                       l3_delta_gain=.03, l3_regression_guard_triggered=False, l3_seed_metrics=boards(103))
        labels = [dict(task_id="r", metric=name, trial_index=1, passed=True, evidence="label:1")
                  for name in ("hypothesis_match", "research_closure")]
        r = evaluate_rows(raw, configs=[cfg], labels=labels, verdicts=[verdict])
        self.assertEqual(r["episodes"][0]["grade"], "A", r["episodes"])
        unverified = copy.deepcopy(cfg)
        unverified["integrity"].pop("evidence")
        insufficient = evaluate_rows(raw, configs=[unverified], labels=labels, verdicts=[verdict])
        self.assertEqual(insufficient["episodes"][0]["grade"], "B")
        self.assertIn("INTEGRITY_UNVERIFIED", insufficient["summary"]["issue_counts"])
        verdict["fingerprint"] = "old"
        self.assertEqual(evaluate_rows(raw, configs=[cfg], labels=labels,
                                      verdicts=[verdict])["episodes"][0]["grade"], "B")

    def test_siblings_never_share_patch_evidence(self):
        seg = episode()["segments"][0]
        nodes = [dict(node_id=str(i), depth=1, parent_node_id="root", exp_id="exp_1", delta_gain=.04,
                      l1_passed=True, marginal_gain=.04, segment=copy.deepcopy(seg)) for i in (1, 2)]
        del nodes[1]["segment"]["messages"][2:6]
        tree = dict(trace_schema_version="solarevo-tree/1", tree_id="t", mode="rollout_tree", nodes=nodes,
                    best_node_id="1", best_exp_id="exp_1", best_delta_gain=.04)
        r = evaluate_rows(tree)
        self.assertEqual(metric(r, "score_traceability")["value"], .5)
        nodes[0]["parent_node_id"] = "2"
        self.assertEqual(evaluate_rows(tree)["episodes"][0]["grade"], "E")

    def test_integrity_leak(self):
        for facts in ({"snapshot_ok": False}, {"weather_available": 20, "issued_at": 19}):
            result = evaluate_rows(episode(), configs=[{"episode_id": "r", "integrity": facts}])
            self.assertEqual(result["episodes"][0]["grade"], "E")

    def test_real_export_fixture_distinguishes_task_from_training_quality(self):
        src = ROOT / "examples/confirmation_failure"
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp, patch.object(cli, "ROOT", Path(tmp)):
            args = ["--batch-id", "test", "--trace", str(src / "tree.jsonl"), "--report", "--fail-on-issue"]
            for name in ("manifest", "options", "sft", "dpo", "advantage"):
                extension = ".json" if name in ("manifest", "options") else ".jsonl"
                args.extend(["--" + name, str(src / (name + extension))])
            with redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(args), 1)
            dest = Path(tmp) / "evaluation_results/test/50e98d1"
            summary = json.loads((dest / "summary.json").read_text())
            self.assertEqual(summary["grades"]["B"], 1)
            self.assertEqual(summary["exports"]["sft"]["passed"], 1)
            self.assertEqual(summary["exports"]["dpo"]["failed"], 1)
            self.assertEqual(summary["exports"]["advantage"]["failed"], 2)
            self.assertEqual(summary["exports"]["advantage"]["mismatched"], 0)
            rendered = (dest / "report.md").read_text()
            self.assertIn("dpo.jsonl:1 · node=n_1_0", rendered)
            self.assertIn("n_1_1 / exp_1", rendered)

    def test_cli_artifacts_and_input_preservation(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp, patch.object(cli, "ROOT", Path(tmp)):
            data = Path(tmp) / "input.jsonl"
            content = b"bad line\n" + json.dumps(episode()).encode()
            data.write_bytes(content)
            args = ["--trace", str(data), "--batch-id", "test", "--revision", "abc", "--fail-on-issue"]
            with redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(args), 1)
            dest = Path(tmp) / "evaluation_results/test/abc"
            self.assertEqual({p.name for p in dest.iterdir()}, {"summary.json", "episodes.jsonl", "issues.jsonl"})
            summary = json.loads((dest / "summary.json").read_text())
            self.assertEqual(summary["issue_counts"]["BAD_RECORD"], 1)
            self.assertEqual(data.read_bytes(), content)
            with self.assertRaises(ValueError):
                cli.save({"summary": summary})
            with self.assertRaises(ValueError):
                cli.save({"summary": dict(summary, revision="../escape")})
