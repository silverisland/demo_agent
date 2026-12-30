"""Serialize computed results into a staging directory prepared by the CLI."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from . import path_component
from .render import render_report
from .validation import validate_outputs


def encode_json(data, pretty=False):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2 if pretty else None) + "\n"


def save_results(base, results, *, markdown=False, grades=False, renderer=render_report):
    summary = results["summary"]
    batch, revision = map(path_component, (summary["batch_id"], summary["revision"]))
    root = base / "evaluation_results"
    batch_dir = root / batch
    for part in (root, batch_dir):
        if part.is_symlink():
            raise ValueError(f"结果目录不允许符号链接 {part}")
        part.mkdir(exist_ok=True)
    dest = batch_dir / revision
    if dest.exists() or dest.is_symlink():
        raise ValueError(f"结果目录已存在，请更换 --batch-id。{dest}")
    with TemporaryDirectory(dir=batch_dir, prefix=".building-") as tmp:
        stage = Path(tmp)
        write_files(stage, results, markdown=markdown, grades=grades, renderer=renderer)
        stage.rename(dest)
    return dest


def write_files(stage, results, *, markdown, grades, renderer=render_report):
    validate_outputs(results)
    summary = results["summary"]
    (stage / "summary.json").write_text(encode_json(summary, True), encoding="utf-8")
    for group in ("episodes", "issues", "segments", "cases"):
        if group in results:
            with (stage / (group + ".jsonl")).open("w", encoding="utf-8") as f:
                f.writelines(encode_json(row) for row in results[group])
    if markdown:
        (stage / "report.md").write_text(renderer(results), encoding="utf-8")
    if grades:
        with (stage / "grades.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            fields = ("task_id", "run_kind", "run_id", "grade", "reason_codes", "pending_checks")
            writer.writerow(fields)
            for t in results["episodes"]:
                values = [json.dumps(t[k], ensure_ascii=False) if isinstance(t[k], list)
                          else str(t[k] or "") for k in fields]
                writer.writerow("'" + x if x.lstrip().startswith(("=", "+", "-", "@")) else x for x in values)
