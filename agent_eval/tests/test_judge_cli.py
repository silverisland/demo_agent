"""Test the actual CLI and HTTP serialization without a network or a model."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from agent_eval.io.inputs import _objects
from agent_eval.judge import __main__ as cli
from agent_eval.judge.client import LocalChat
from agent_eval.tests.test_judge_shadow import EXAMPLE, reply


ENDPOINT = "http://127.0.0.1:8000/v1/chat/completions"
INFER = ["--endpoint", ENDPOINT, "--model", "local-v1"]


class ChatSocket:
    """Tiny in-memory socket for HTTPConnection; no localhost port required."""
    def __init__(self, output, status=200, model="local-v1"):
        self.output, self.status, self.model = output, status, model
        self.data = bytearray()

    def setsockopt(self, *_args):
        pass

    def sendall(self, data):
        self.data.extend(data)

    def makefile(self, _):
        header, body = bytes(self.data).split(b"\r\n\r\n", 1)
        self.output.append((header, json.loads(body)))
        wire = json.loads(self.output[-1][1]["messages"][1]["content"])
        message = dict(role="assistant", content=reply(wire, {"P": 2, "R": 1}))
        data = json.dumps(dict(model=self.model, choices=[dict(finish_reason="stop", message=message)],
                               usage={"total_tokens": 100})).encode()
        prefix = (f"HTTP/1.1 {self.status} X\r\nLocation: https://example.invalid/\r\n"
                  f"Content-Length: {len(data)}\r\n\r\n")
        return io.BytesIO(prefix.encode() + data)

    def close(self):
        pass


class JudgeCliTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        override = patch.object(cli, "ROOT", self.root)
        override.start()
        self.addCleanup(override.stop)
        self.base = ["--trace", str(EXAMPLE / "trace.jsonl"), "--events", str(EXAMPLE / "events.jsonl"),
                     "--revision", "test"]

    def invoke(self, batch, *args, code=0):
        stream = io.StringIO()
        with redirect_stdout(stream), redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(self.base + ["--batch-id", batch, *args]), code)
        return Path(json.loads(stream.getvalue())["output"])

    def test_preview_defaults_offline_and_protects_output(self):
        with patch("socket.create_connection", side_effect=AssertionError("network")):
            path = self.invoke("dry")
            self.assertEqual(path, self.root / "results/dry/test")
            self.assertEqual({f.name for f in path.iterdir()},
                             {"judge_manifest.jsonl", "judge_candidates.jsonl", "judge_summary.json"})
            before = (path / "judge_candidates.jsonl").read_bytes()
            for name, opts in (("dry", INFER), ("..", INFER), ("bad", ["--labels", "no"]),
                               ("bad", ["--model", "no"]), ("bad", ["--reuse", "no"])):
                with self.assertRaises(SystemExit):
                    self.invoke(name, *opts)
            self.assertEqual(before, (path / "judge_candidates.jsonl").read_bytes())
            self.assertFalse((self.root / "evaluation_results").exists())

    def test_local_protocol_and_explicit_cache(self):
        requests = []
        def connect(sockaddr, *_args, **_kwargs):
            self.assertEqual(sockaddr, ("127.0.0.1", 8000))
            return ChatSocket(requests)
        with patch("socket.create_connection", side_effect=connect):
            path = self.invoke("shadow", *INFER, "--diagnosis")
            previous = path / "judge_candidates.jsonl"
            reused = self.invoke("next", *INFER, "--diagnosis", "--reuse", str(previous), "--max-calls", "0")
        self.assertEqual(len(requests), 3)
        for headers, body in requests:
            self.assertTrue(headers.startswith(b"POST /v1/chat/completions HTTP/1.1"))
            self.assertNotIn(b"Authorization", headers)
            self.assertEqual((body["model"], body["temperature"], body["stream"]), ("local-v1", 0, False))
            self.assertNotIn("tools", body)
        self.assertTrue(all(r["cached"] for r in _objects(reused / "judge_candidates.jsonl")))
        summary = json.loads((path / "judge_summary.json").read_text())
        self.assertEqual(summary["usage"]["tokens"], 300)
        self.assertEqual(summary["dimensions"]["R"]["score_100"], 50)
        self.assertEqual(summary["shadow_metrics"]["research_closure"]["value"], 0)

    def test_block_nonlocal_urls_and_unsafe_paths_before_connection(self):
        with patch("socket.create_connection", side_effect=AssertionError("network")):
            for endpoint in ("https://example.org/v1/chat/completions", ENDPOINT + "?x=y",
                             ENDPOINT.replace("127.0.0.1", "localhost.example.org"),
                             ENDPOINT.replace("127.0.0.1", "user@127.0.0.1"),
                             ENDPOINT.replace("8000", "65536"), ENDPOINT.replace("127.0.0.1", "0.0.0.0")):
                with self.subTest(endpoint=endpoint), self.assertRaises(ValueError):
                    LocalChat(endpoint, "local-v1")
            outside = self.root / "unrelated"
            outside.mkdir()
            (self.root / "results").symlink_to(outside, target_is_directory=True)
            with self.assertRaises(SystemExit):
                self.invoke("symlink", *INFER)
            self.assertFalse(list(outside.iterdir()))

    def test_redirects_version_mismatch_and_timeouts_do_not_generate_scores(self):
        for reason, side_effect in (("HTTP_302", lambda *a: ChatSocket([], status=302)),
                                    ("MODEL_MISMATCH", lambda *a: ChatSocket([], model="other")),
                                    ("TIMEOUT", TimeoutError("private diagnostic"))):
            with self.subTest(reason=reason), patch("socket.create_connection", side_effect=side_effect) as call:
                path = self.invoke(reason, *INFER, code=1)
                self.assertEqual(call.call_count, 2)
                rows = _objects(path / "judge_candidates.jsonl")
                self.assertEqual({r["reason"] for r in rows}, {reason})
                self.assertTrue(all(r["status"] == "error" and r["verdict"] is None for r in rows))
                self.assertNotIn("private diagnostic", str(rows))
