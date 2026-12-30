"""Evidence handed to a judge, with local-only source pointers kept separate."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Optional


def digest(value):
    data = json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode("ascii")).hexdigest()


@dataclass
class Evidence:
    items: dict = field(default_factory=dict)
    sources: dict = field(default_factory=dict)
    compacted: list = field(default_factory=list)
    truncated: list = field(default_factory=list)
    status: str = "ready"
    reason: Optional[str] = None

    def add(self, kind, text, source):
        if not isinstance(text, str) or not text.strip() or not source:
            raise ValueError("empty evidence")
        ref = f"{kind}{len(self.items) + 1}"
        self.items[ref] = {"type": kind, "text": text}
        self.sources[ref] = source
        return ref

    def skip(self, status, reason):
        self.status, self.reason = status, reason
        return self
