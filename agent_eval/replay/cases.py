"""One independent observation, before any metric is aggregated."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Case:
    metric: str
    name: str
    expected: Any
    actual: Any
    passed: bool | None = None
    details: dict | None = None
    group: dict | None = None

    def __post_init__(self):
        if self.passed is None:
            object.__setattr__(self, "passed", self.expected == self.actual)
        if type(self.passed) is not bool or not self.name:
            raise ValueError("Each replay case requires a name and a boolean outcome.")
