"""Local replay subset of SolarEvo tests/stub_agent.py at 50e98d1.

Keep the request auditor and deterministic clients. No adversarial generators,
external repositories or runtime dependency on the upstream test suite.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Generator, Iterable, List, Mapping, Optional, Sequence

from .runtime_fixtures import call

FROZEN = ("pipelines", "interfaces", "docs", "eval_shell", "train_shell")
GIVE_UP = {"role": "assistant", "content": "I have nothing left to try."}
MAX_REPLY_CHARS = 30_000  # of one tool result; read_code of 120 ordinary lines stays far below

Message = Dict[str, Any]
Action = Dict[str, Any]


# -- what the model is sent ------------------------------------------------------------------------------


class WireViolation(AssertionError):
    """The sandbox sent the model something that it never should."""


def null_keys(value: Any, path: str = "") -> List[str]:
    if isinstance(value, dict):
        return [name for key, item in value.items() for name in ([f"{path}.{key}"] if item is None else null_keys(item, f"{path}.{key}"))]
    return [name for i, item in enumerate(value) for name in null_keys(item, f"{path}[{i}]")] if isinstance(value, list) else []


class WireAuditor:
    """Checks every request of one episode. ``forbidden`` are texts that only the host may know."""

    def __init__(self, forbidden: Iterable[str] = (), *, append_only: bool = True) -> None:
        self.forbidden, self.append_only = list(forbidden), append_only
        self.requests = 0
        self._previous: List[Message] = []

    def check(self, messages: Sequence[Message], tools: Sequence[Mapping[str, Any]]) -> None:
        self.requests += 1
        json.dumps([messages, tools], ensure_ascii=False).encode("utf-8")
        self._require([m["role"] for m in messages[:2]] == ["system", "user"], "a request must begin with system and user")
        self._require(bool(tools), "no tools were offered")
        self._check_pairs(messages)
        for message in messages:
            if message["role"] != "assistant":
                self._check_content(message)
        if len(messages) == 2:  # a new segment
            for dirt in ('"trajectory_budget"', "Traceback (most recent call last)"):
                self._require(dirt not in messages[1]["content"], f"a new segment still contains {dirt}")
        elif self.append_only:
            size = len(self._previous)
            self._require(list(messages[:size]) == self._previous, "the prefix of a running segment was changed")
            self._require(len(messages) > size and messages[size]["role"] == "assistant", "the model's last turn is missing")
        self._previous = copy.deepcopy(list(messages))

    def _check_pairs(self, messages: Sequence[Message]) -> None:
        index = 2
        while index < len(messages):
            message = messages[index]
            self._require(message["role"] != "tool", f"message {index} answers no tool call")
            wanted = [item["id"] for item in message.get("tool_calls", [])]
            answers = messages[index + 1 : index + 1 + len(wanted)]
            self._require([(m["role"], m.get("tool_call_id")) for m in answers] == [("tool", name) for name in wanted],
                          f"the calls {wanted} of message {index} are not answered one to one")
            index += 1 + len(wanted)

    def _check_content(self, message: Message) -> None:
        text = message["content"]
        for secret in self.forbidden:
            self._require(secret not in text, f"a {message['role']} message leaks {secret!r}: {text[:300]}")
        if message["role"] == "tool":
            self._require(len(text) <= MAX_REPLY_CHARS, f"a tool result has {len(text)} characters")
            self._require(not null_keys(json.loads(text)), f"null keys {null_keys(json.loads(text))}")

    @staticmethod
    def _require(holds: bool, problem: str) -> None:
        if not holds:
            raise WireViolation(problem)


# -- agents ----------------------------------------------------------------------------------------------


class StubAgent:
    """The client that ``OpenAIRunner`` expects. Subclasses choose the next turn in ``decide``."""

    model = "stub-agent"

    def __init__(self) -> None:
        self.auditor = WireAuditor()
        self.sent: List[Action] = []

    def complete(self, messages: List[Message], tools: List[Dict[str, Any]]) -> Action:
        self.auditor.check(messages, tools)
        action = self.decide(messages)
        self.sent.append(copy.deepcopy(action))
        return action

    def decide(self, messages: List[Message]) -> Action:
        raise NotImplementedError


class ScriptedAgent(StubAgent):
    """Plays its turns, then only talks, which ends the episode."""

    def __init__(self, *turns: Action) -> None:
        super().__init__()
        self._turns = [copy.deepcopy(turn) for turn in turns]

    def decide(self, messages: List[Message]) -> Action:
        return self._turns.pop(0) if self._turns else GIVE_UP


@dataclass(frozen=True)
class View:
    """What an agent sees when it is its turn. After a fold ``replies`` is empty: only the new prompt is left."""

    prompt: str
    replies: List[Dict[str, Any]]

    @property
    def reply(self) -> Dict[str, Any]:
        return self.replies[-1]

    @property
    def error(self) -> Dict[str, Any]:
        return self.reply.get("error", {})

    @classmethod
    def of(cls, messages: Sequence[Message]) -> "View":
        replies: List[Dict[str, Any]] = []
        for message in reversed(messages):
            if message["role"] != "tool":
                break
            replies.insert(0, json.loads(message["content"]))
        return cls(messages[1]["content"], replies)


Play = Callable[[View], Generator[Action, View, None]]


class ReactiveAgent(StubAgent):
    """Runs a generator that is given the first view, yields a turn and receives the next view for it."""

    def __init__(self, play: Play) -> None:
        super().__init__()
        self._play = play
        self._running: Optional[Generator[Action, View, None]] = None

    def decide(self, messages: List[Message]) -> Action:
        view = View.of(messages)
        try:
            if self._running is None:
                self._running = self._play(view)
                return next(self._running)
            return self._running.send(view)
        except StopIteration:
            return GIVE_UP


def model(gain: int, marker: str = "") -> str:
    """Model code whose score depends on its text. The fake verifiers react to the markers L1_FAIL, L2_FAIL and PLANT."""
    return f"GAIN = {gain}\n# {marker}\nclass Model:\n    pass\n"


def tree_files(root: Path) -> Dict[str, bytes]:
    """Regular files below ``root``. Links are not followed: what they show belongs to somebody else."""
    found = {}
    for directory, names, files in os.walk(root):
        names[:] = [name for name in names if name != "__pycache__"]
        for name in files:
            path = Path(directory, name)
            if path.is_file() and not path.is_symlink():
                found[path.relative_to(root).as_posix()] = path.read_bytes()
    return found


def tree_digest(root: Path) -> str:
    return hashlib.sha256(repr(sorted(tree_files(root).items())).encode()).hexdigest()


def make_repo(root: Path, backbone: str = "custom_net", entry: str = "net_entry.py", files: Optional[Mapping[str, str]] = None) -> Path:
    """A source repository with frozen directories and one model."""
    contents = {f"{name}/a.py": f"# frozen {name}\nx = 1\n" for name in FROZEN}
    contents.update({"pipelines/training.py": "SECRET_RULE = 1\n", "docs/guide.md": "Read me.\n"})
    contents.update({f"forecast_backbones/{backbone}/{entry}": model(1), f"forecast_backbones/{backbone}/config/configs.yaml": "lr: 0.1\n"})
    for name, text in {**contents, **(files or {})}.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


def write(path: str, text: str, **extra: Any) -> Dict[str, Any]:
    return call("apply_patch", **{"file_path": path, "mode": "write_file", "action_type": "Composition",
                                  "hypothesis": "Gate the ramps by weather regime.", "replacement": text, **extra})


def replace(path: str, old: str, new: str) -> Dict[str, Any]:
    return write(path, new, mode="replace_block", target_block=old)


def read(path: str, start: int = 1, end: int = 100) -> Dict[str, Any]:
    return call("read_code", path=path, start_line=start, end_line=end)
