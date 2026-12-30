"""Exercise isolated shadow requests, decisions, budgets, and caches on synthetic data."""
import copy
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_eval.core import rows
from agent_eval.io.inputs import _objects
from agent_eval.judge.client import ClientError
from agent_eval.judge.protocol import DIMENSIONS, messages
from agent_eval.judge.shadow import run_shadow
from agent_eval.pipeline import evaluate
from agent_eval.tests.test_pipeline import episode


EXAMPLE = Path(__file__).resolve().parents[1] / "examples/judge"


def reply(request, marks):
    scores = {}
    for dim in DIMENSIONS[request["kind"]]:
        value = marks.get(dim, 2)
        scores[dim] = dict(s=value, why="Synthetic test", refs=list(request["items"]) if value is not None else [],
                           missing_code=None if value is not None else "UNKNOWN_CONTEXT")
    return json.dumps(dict(id=request["id"], scores=scores))


class Scripted:
    def __init__(self, *answers, model="fixture-v1"):
        self.settings = {"model": model}
        self.answers = list(answers)
        self.requests = []

    def complete(self, messages):
        request = json.loads(messages[1]["content"])
        self.requests.append(request)
        answer = self.answers.pop(0) if self.answers else {}
        if isinstance(answer, Exception):
            raise answer
        return (reply(request, answer) if isinstance(answer, dict) else answer), 10


def demo(**kwargs):
    return run_shadow(rows([EXAMPLE / "trace.jsonl"]), events=_objects(EXAMPLE / "events.jsonl"), **kwargs)


def tree():
    parent, child = episode()["segments"]
    first = dict(node_id="p", parent_node_id="root", depth=1, segment=parent, parent_exp_id="exp_0",
                 exp_id="exp_1", delta_gain=0.04, marginal_gain=0.04, l1_passed=True)
    branches = [dict(node_id=k, parent_node_id="p", depth=2, segment=copy.deepcopy(child))
                for k in ("a", "b")]
    return dict(trace_schema_version="solarevo-tree/1", tree_id="r", mode="rollout_tree", root_node_id="root", nodes=[first] + branches,
                best_node_id="p", best_exp_id="exp_1", significance_delta=.002, station_id="s")


def branch_shadow(record, client):
    event = dict(task_id="r", node_id="p", exp_id="exp_1", payload={
        "files_before": {"a.py": "def forward(x): return x+1"},
        "files_after": {"a.py": "def forward(x): return x"}})
    return run_shadow([dict(data=record, evidence="t:1")], events=[event], client=client)


class ShadowTests(unittest.TestCase):
    def test_shadow_outputs_never_touch_original_inputs_or_labels(self):
        records = list(rows([EXAMPLE / "trace.jsonl"]))
        events = _objects(EXAMPLE / "events.jsonl")
        records[0]["data"]["segments"][0]["messages"][2]["reasoning"] = "hidden"
        original = copy.deepcopy((records, events))
        baseline = evaluate(records, events=events)
        client = Scripted({}, {"D": 1}, {})
        result = run_shadow(records, events=events, client=client, diagnosis=True)
        self.assertEqual(original, (records, events))
        self.assertEqual(baseline, evaluate(records, events=events))
        # Even if a caller mistakenly supplies candidates, the only observable
        # change is the input inventory recording that a labels file was given.
        wrong_file = evaluate(records, events=events, labels=result["candidates"])
        self.assertTrue(wrong_file["summary"]["inputs"]["labels"])
        wrong_file["summary"]["inputs"]["labels"] = False
        self.assertEqual(baseline, wrong_file)
        self.assertEqual([q["kind"] for q in client.requests], ["H", "D", "C"])
        for token in ("shadow-demo", "synthetic-pv", "trace.jsonl", "hidden", "events.jsonl"):
            self.assertNotIn(token, str(client.requests))
        self.assertNotIn("+0.0400", str(client.requests[:2]))
        self.assertNotIn("def forward", str(client.requests[1:]))
        self.assertNotIn("def forward", str(result))
        self.assertNotIn('"passed"', json.dumps(result))
        self.assertEqual({x["id"] for x in result["manifest"]}, {q["id"] for q in client.requests})
        summary = result["summary"]
        self.assertEqual(summary["usage"]["tokens"], 30)
        self.assertEqual(summary["dimensions"]["D"]["score_100"], 50)
        self.assertEqual(summary["shadow_metrics"]["research_closure"]["value"], 1)

    def test_abstain_vs_partial_and_negative(self):
        for marks, expected in (({"R": 1}, 0), ({"I": None}, None), ({"I": 0, "R": None}, None)):
            with self.subTest(marks=marks):
                s = demo(client=Scripted({}, marks))["summary"]
                self.assertEqual(s["shadow_metrics"]["research_closure"]["value"], expected)
                self.assertEqual(s["usage"]["errors"], 0)
        s = demo(client=Scripted({"P": 1}, {}))["summary"]
        self.assertEqual(s["shadow_metrics"]["research_closure"]["value"], 0)
        self.assertEqual(s["shadow_metrics"]["decision_semantics"]["value"], 1)

    def test_no_call_for_broken_inputs_or_incomplete_evidence(self):
        with patch("socket.create_connection", side_effect=AssertionError("unexpected network")):
            p = demo()
        self.assertTrue(p["summary"]["preview"])
        self.assertTrue(all(r["eligible"] and r["reason"] == "PREVIEW" for r in p["candidates"]))
        client = Scripted()
        self.assertTrue(all(r["reason"] == "CONTEXT_LIMIT"
                            for r in demo(client=client, max_chars=8)["candidates"]))
        rec = list(rows([EXAMPLE / "trace.jsonl"]))
        ev = _objects(EXAMPLE / "events.jsonl")
        duplicate = run_shadow(rec + rec, client=client)
        self.assertFalse(duplicate["candidates"])
        self.assertIn("DUPLICATE_TASK", duplicate["summary"]["inputs"]["input_issues"])
        for bad in (dict(ev[0], payload={"files_before": {}}), dict(ev[0], exp_id="exp_wrong")):
            result = run_shadow(rec, events=ev + [bad], client=client)
            self.assertEqual({r["reason"] for r in result["manifest"]}, {"QUARANTINED"})
        self.assertFalse(client.requests)

    def test_sensitive_patch_blocked_before_inference(self):
        for text in ("# /Users/private/model", "# 本次synthetic-pv站点", "# key@example.org",
                     "api_key='secret'", "# <analysis>private", "# <thought>private"):
            ev = _objects(EXAMPLE / "events.jsonl")
            for snap in ev[0]["payload"].values():
                snap["model.py"] += text
            client = Scripted()
            result = run_shadow(rows([EXAMPLE / "trace.jsonl"]), events=ev, client=client)
            self.assertEqual([q["kind"] for q in client.requests], ["C"])
            self.assertEqual(result["candidates"][0]["reason"], "SENSITIVE_CONTEXT")
            self.assertNotIn(text, str(result))

    def test_format_retry_and_unavailable_service_are_not_negative(self):
        client = Scripted("bad", {}, ClientError("TIMEOUT"))
        result = demo(client=client)
        h, c = result["candidates"]
        self.assertEqual((h["status"], h["attempts"]), ("scored", 2))
        self.assertEqual((c["status"], c["attempts"], c["reason"]), ("error", 1, "TIMEOUT"))
        self.assertEqual(result["summary"]["usage"]["error_rate"], .5)
        self.assertIsNone(result["summary"]["shadow_metrics"]["research_closure"]["value"])
        again = demo(client=Scripted("{}", "{}", {}), previous=result["candidates"])
        self.assertTrue(again["candidates"][0]["cached"])
        self.assertEqual(again["candidates"][1]["reason"], "INVALID_RESPONSE")

    def test_budget_also_applies_to_format_retry(self):
        first = Scripted()
        demo(client=first)
        cap = sum(len(m["content"]) for m in messages(first.requests[0]))
        h = demo(client=Scripted("bad"), max_chars=cap)["candidates"][0]
        self.assertEqual((h["attempts"], h["status"]), (1, "error"))

    def test_extractor_abstention_counts_as_missing(self):
        result = run_shadow(rows([EXAMPLE / "trace.jsonl"]), client=Scripted())
        p = result["summary"]["dimensions"]["P"]
        self.assertEqual((p["n"], p["missing"], p["score_100"]), (0, 1, None))

    def test_cache_identity_validation_and_whole_task_reservation(self):
        s = demo(client=Scripted(), max_calls=3)["summary"]
        self.assertEqual(s["usage"]["calls"], 0)
        self.assertEqual(s["kinds"]["H"]["reasons"], {"TASK_BUDGET": 1})
        first = demo(client=Scripted(), max_calls=4)["candidates"]
        cached = demo(client=Scripted(), previous=first, max_calls=0, batch_id="other")
        self.assertTrue(all(r["cached"] for r in cached["candidates"]))
        self.assertEqual(cached["summary"]["usage"]["calls"], 0)
        for changed in (dict(revision="next"), dict(client=Scripted(model="new-model"))):
            cfg = {"client": Scripted(), **changed}
            self.assertEqual(demo(**cfg, previous=first)["summary"]["usage"]["calls"], 2)
        first[0]["scores"]["P"]["refs"] = ["bogus"]
        with self.assertRaises(ValueError):
            demo(client=Scripted(), previous=first)

    def test_tree_missing_decision_blocks_false_even_if_sibling_negative(self):
        t = tree()
        result = branch_shadow(t, Scripted({}, {"R": 0}, {"I": None}))
        self.assertEqual([r["decision_node_id"] for r in result["candidates"][1:]], ["a", "b"])
        rates = result["summary"]["shadow_metrics"]
        self.assertEqual(rates["decision_semantics"]["coverage"], .5)
        self.assertIsNone(rates["research_closure"]["value"])
        result = branch_shadow(t, Scripted({}, {"R": 0}, {}))
        self.assertEqual(result["summary"]["shadow_metrics"]["research_closure"]["value"], 1)
        t["mode"] = "inference_funnel"
        t["nodes"][-1]["segment"]["messages"][1]["content"] = "No visible result"
        result = branch_shadow(t, Scripted({}, {"R": 0}))
        self.assertEqual(result["candidates"][-1]["reason"], "UNKNOWN_OPPORTUNITY")
        self.assertIsNone(result["summary"]["shadow_metrics"]["research_closure"]["value"])

    def test_registered_task_binding_and_incomplete_plan(self):
        configs = [{"task_id": "review-task", "episode_id": "shadow-demo"},
                   {"task_id": "missing", "episode_id": "unobserved"}]
        ev = _objects(EXAMPLE / "events.jsonl")
        ev[0]["task_id"] = "review-task"
        client = Scripted()
        result = run_shadow(rows([EXAMPLE / "trace.jsonl"]), configs=configs,
                            events=ev, client=client)
        summary = result["summary"]
        self.assertEqual(summary["inputs"]["tasks"], 2)
        self.assertEqual(summary["inputs"]["excluded"][0]["task_id"], "missing")
        self.assertEqual(summary["task_closure"][0]["closure"], "positive")
        h, c = result["manifest"]
        self.assertEqual((h["task_id"], h["run_id"]), ("review-task", "shadow-demo"))
        self.assertEqual(h["writes"][0]["parent_exp_id"], "exp_0")
        self.assertEqual(c["decision_trial_index"], 2)
        self.assertNotIn("review-task", str(client.requests))
        self.assertNotIn("shadow-demo", str(client.requests))

    def test_change_in_patch_context_invalidates_h_only(self):
        previous = demo(client=Scripted())["candidates"]
        events = _objects(EXAMPLE / "events.jsonl")
        for snap in events[0]["payload"].values():
            snap["model.py"] += "# extra context\n"
        client = Scripted()
        result = run_shadow(rows([EXAMPLE / "trace.jsonl"]), events=events,
                            client=client, previous=previous, max_calls=2)
        self.assertEqual([r["kind"] for r in client.requests], ["H"])
        h, c = result["candidates"]
        self.assertNotEqual(h["evidence_sha256"], previous[0]["evidence_sha256"])
        self.assertTrue(c["cached"])
        held = run_shadow(rows([EXAMPLE / "trace.jsonl"]), events=events,
                          client=Scripted(), previous=previous, max_calls=0)
        self.assertTrue(all(r["status"] == "not_sampled" and not r["scores"]
                            for r in held["candidates"]))

    def test_failed_patch_only_does_not_create_negative_closure(self):
        raw = episode()
        raw["segments"][0]["messages"] = raw["segments"][0]["messages"][:4]
        raw["segments"][0]["messages"][3]["content"] = json.dumps(
            {"ok": False, "error": {"code": "NO_OP_PATCH"}})
        source = raw["segments"][0]
        source.pop("delta_gain")
        source.pop("exp_id")
        source["fold_reason"] = "finish"
        raw.update(segments=[source], best_exp_id="exp_0")
        result = run_shadow([dict(data=raw, evidence="failed:1")], client=Scripted())
        rates = result["summary"]["shadow_metrics"]
        self.assertEqual(result["summary"]["usage"]["calls"], 0)
        self.assertEqual(rates["decision_semantics"]["total"], 0)
        self.assertEqual(rates["research_closure"]["pending_with_failed_write"], 1)
        self.assertIsNone(rates["research_closure"]["value"])
