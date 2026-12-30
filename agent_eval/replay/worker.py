"""Run the fixed replay suites inside one disposable Python process."""
from __future__ import annotations

import json
import sys
from contextlib import redirect_stdout
from dataclasses import asdict
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

# Only these adapters can be selected. Each has an independent workspace.
SUITES = (
    ("M01", "workspace", "isolation_cases", ("isolation_violations",)),
    ("M01", "workspace", "cache_cases", ("cache_mismatches",)),
    ("M02", "context", "outline_cases", ("outline_accuracy", "outline_extras")),
    ("M02", "context", "compression_cases", ("context_reduction",)),
    ("M03", "diagnosis", "diagnosis_cases", ("diagnosis_accuracy",)),
    ("M03", "diagnosis", "probe_cases", ("probe_accuracy",)),
    ("M04", "research", "run", ("ledger_accuracy",)),
    ("M05", "knowledge", "run", ("index_mismatches",)),
    ("M06", "verifier", "run", ("l1_false_accept", "l1_false_reject")),
    ("M08", "selection", "run", ("selection_mismatches",)),
)
MODULES = tuple(dict.fromkeys(s[0] for s in SUITES))


def collect(base, modules, tokenizer=None):
    cases, errors = [], []
    for module, file, function, metrics in SUITES:
        if module not in modules:
            continue
        options = {}
        if function == "compression_cases":
            options["tokenizer_path"] = tokenizer
            if tokenizer is None:
                metrics = ("char_reduction",)
        seen = set()
        try:
            run = getattr(import_module(f".{file}", __package__), function)
            with TemporaryDirectory(dir=base, prefix=module + "-") as tmp:
                for case in run(Path(tmp), **options):
                    key = (case.metric, case.name)
                    if case.metric not in metrics or key in seen:
                        raise ValueError(f"未登记或重复的用例 {key}")
                    row = dict(module=module, **asdict(case))
                    json.dumps(row, allow_nan=False)
                    cases.append(row)
                    seen.add(key)
                missing = set(metrics) - {metric for metric, name in seen}
                if missing:
                    raise ValueError(f"没有产生用例 {sorted(missing)}")
        except Exception as exc:
            # Retain partial evidence (e.g. M06 AST-only) and continue the other suites.
            errors.append(dict(module=module, metrics=metrics, suite=f"{file}.{function}",
                               status="pending" if isinstance(exc, ImportError) else "fail",
                               reason=f"{type(exc).__name__}: {str(exc)[:500]}"))
    return dict(cases=cases, errors=errors)


if __name__ == "__main__":
    options = json.load(sys.stdin)
    # The parent owns this directory and can clean it even after a worker timeout.
    base = Path.cwd()
    if base.parent != Path(__file__).resolve().parents[1] or not base.name.startswith(".replay-"):
        raise SystemExit("请使用 python3 -B -m agent_eval.replay 启动回放")
    with redirect_stdout(sys.stderr):
        result = collect(base, **options)
    print(json.dumps(result, ensure_ascii=True, allow_nan=False))
