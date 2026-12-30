"""M02. Measure the actual requests and verify outline ranges using read_code."""
from __future__ import annotations

import copy
import json
import re
from collections import defaultdict

from .cases import Case
from .fixtures.outline import FILES, MODEL, SYMBOLS
from .fixtures.runtime_fixtures import MODEL_REL, act, finish, make_context, patch, verify
from .fixtures.stub_agent import ScriptedAgent, WireAuditor, read


def _entries(outline):
    for path, body in re.findall(r"^- (\S+): (.*)$", outline, flags=re.M):
        for entry in body.split("; "):
            match = re.fullmatch(r"(class|def) (\w+) \(L(\d+)-L(\d+)(?:: (.*))?\)", entry)
            if not match:
                yield path, entry, None
                continue
            kind, name, start, end, methods = match.groups()
            yield path, f"{kind} {name}", (int(start), int(end))
            for method in methods.split(", ") if methods else []:
                found = re.fullmatch(r"(\w+) L(\d+)-L(\d+)", method)
                if found:
                    symbol, start, end = found.groups()
                    yield path, f"{name}.{symbol}", (int(start), int(end))
                else:
                    yield path, method, None


def outline_cases(root):
    from solarevo.tools import ToolRegistry, build_code_outline

    ctx = make_context(root)
    for path, text in FILES.items():
        (root / path).write_text(text, encoding="utf-8")
    files = ctx.list_files(MODEL_REL.rsplit("/", 1)[0])
    outline = build_code_outline(root, files, max_files=4, max_chars=900)
    registry = ToolRegistry(ctx)
    spans = defaultdict(list)
    for path, name, span in _entries(outline):
        spans[path, name].append(span)
    for (path, name), wanted in SYMBOLS.items():
        offered = spans[path, name]
        span = offered.pop(0) if offered else None
        readable = False
        if span:
            start, end = span
            args = dict(path=path, start_line=start, end_line=end)
            reply = registry.dispatch("read_code", args)
            source = FILES[path].splitlines()
            expected = "\n".join(f"{i}: {source[i-1]}" for i in range(wanted[0], wanted[1]+1))
            readable = reply.ok and reply.result.get("content") == expected
        yield Case("outline_accuracy", name, wanted, span, passed=span == wanted and readable,
                   details={"path": path, "read_back": readable})
    extras = [{"path": p, "symbol": n, "lines": s} for (p, n), seq in spans.items() for s in seq]
    yield Case("outline_extras", "extra_symbols", 0, len(extras), details={"symbols": extras})


class _Recorder(ScriptedAgent):
    """Adapted from RecordingClient in tests/test_code_outline.py at 50e98d1."""

    def __init__(self, compact, *turns):
        super().__init__(*turns)
        self.auditor = WireAuditor(append_only=not compact)
        self.requests = []

    def complete(self, messages, tools):
        self.requests.append(copy.deepcopy((messages, tools)))
        return super().complete(messages, tools)


def _reads():
    return [act(read(MODEL_REL, 1, 18)) for _ in range(4)]


def _episode(root, compact):
    from solarevo.runtime import SolarEvoEnv
    from solarevo.runtime.runner import OpenAIRunner

    def check(workspace, node):
        if node.exp_id == "exp_1":
            return False, {"message": "Traceback (most recent call last):\n  File x\nValueError: bad shape"}
        return True, {}

    ctx = make_context(root, l1_verifier=check)
    (root / MODEL_REL).write_text(MODEL, encoding="utf-8")
    agent = _Recorder(compact, *_reads(), act(patch()), act(verify("l1")),
                      act(patch("class M6Model:\n    repaired = True\n")), act(verify("l1")),
                      act(verify("l2")), act(finish("exp_2")))
    env = SolarEvoEnv(ctx, metadata={"episode_id": "controlled"})
    record = OpenAIRunner(env, agent, compact_tool_history=compact).run()
    return agent.requests, record["segments"]


def _tree(root, compact):
    from .fixtures.tree import TreeWorld, play, trial

    world = TreeWorld()
    world.scripts = [_reads() + trial(code) for code in ("one", "two")]
    world.by_code = {"one": .01, "two": .02}
    record = play(root, world, max_depth=1, branch_factor=2, compact_tool_history=compact)
    requests = list(zip(world.requests, world.tool_requests, strict=True))
    return requests, [node["segment"] for node in record["nodes"]]


def _size(messages, tools, tokenizer):
    from solarevo.runtime.llm_client import to_wire_messages

    wire = to_wire_messages(messages, "reasoning_content")
    if tokenizer is None:
        return len(json.dumps({"messages": wire, "tools": tools}, ensure_ascii=False, separators=(",", ":")))
    ids = tokenizer.apply_chat_template(wire, tools=tools, tokenize=True,
                                        add_generation_prompt=True, return_dict=False)
    if not isinstance(ids, list) or not ids or not isinstance(ids[0], int):
        raise ValueError("聊天模板没有返回一维 token ID 序列")
    return len(ids)


def _policy(raw, compact):
    """Independent checks, even if both the runner and its helper regress together."""
    def replies(messages):
        return [json.loads(m["content"]) for m in messages if m["role"] == "tool"]

    original, actual = replies(raw), replies(compact)
    reads = [i for i, row in enumerate(original) if "start_line" in row.get("result", {})]
    checks = {"recent_reads": len(original) == len(actual), "repaired_error": True}
    if not checks["recent_reads"]:
        return checks
    checks["recent_reads"] = (all(actual[i].get("compacted") is True for i in reads[:-2])
                              and all(actual[i] == original[i] for i in reads[-2:]))
    for i, row in enumerate(original):
        message = row.get("error", {}).get("message", "")
        if "Traceback" in message:
            repaired = any(r.get("result", {}).get("l1_passed") for r in original[i+1:])
            expected = "ValueError: bad shape" if repaired else message
            checks["repaired_error"] = actual[i].get("error", {}).get("message") == expected
    return checks


def compression_cases(root, tokenizer_path=None):
    from solarevo.runtime.runner import compact_messages_for_request

    tokenizer = None
    if tokenizer_path:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path), local_files_only=True,
                                                  trust_remote_code=False)
        if not tokenizer.chat_template:
            raise ValueError("本地分词器缺少 chat_template")
    metric = "context_reduction" if tokenizer is not None else "char_reduction"
    unit = "token" if tokenizer is not None else "char"
    for mode, run in (("episode", _episode), ("rollout_tree", _tree)):
        raw, logged = run(root / mode / "raw", False)
        sent, compact_log = run(root / mode / "compact", True)
        if len(raw) != len(sent) or not raw:
            raise ValueError(f"{mode}: unpaired requests")
        if logged != compact_log:
            raise ValueError(f"{mode}: compacting requests changed the recorded trajectory")
        for i, ((original, tools), (actual, actual_tools)) in enumerate(zip(raw, sent), 1):
            before = copy.deepcopy(original)
            expected = compact_messages_for_request(original)
            facts = {"unchanged": original == before, "tools_match": tools == actual_tools,
                     "messages_match": actual == expected, **_policy(before, actual)}
            details = dict(raw_length=_size(before, tools, tokenizer),
                           sent_length=_size(actual, actual_tools, tokenizer), length_unit=unit)
            yield Case(metric, f"{mode}.{i}", dict.fromkeys(facts, True), facts,
                       details=details, group={"mode": mode})
