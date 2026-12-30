"""Load saved traces, registration, evidence and training data from explicit CLI paths."""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

from ..core import decode, identifier, rows
from . import path_component


def _objects(path):
    if not path:
        return []
    records = []
    for row in rows([path]):
        if row["data"] is None:
            raise ValueError(f"{row['evidence']} 需要 JSON 对象")
        records.append({**row["data"], "_evidence": row["evidence"]})
    return records


def _calibration(folder, config_path):
    if not folder:
        if config_path:
            raise ValueError("--calibration-config 需配合 --calibration")
        return None
    folder = Path(folder)
    data = {"runs": _objects(folder / "runs.jsonl"),
            "report": decode((folder / "report.json").read_text(encoding="utf-8-sig"))}
    if config_path:
        data["config"] = decode(Path(config_path).read_text(encoding="utf-8-sig"))
    if not all(isinstance(data.get(k, {}), dict) for k in ("report", "config")):
        raise ValueError("校准报告和配置必须是 JSON 对象")
    data["report"]["_evidence"] = str(folder / "report.json")
    if config_path:
        data["config"]["_evidence"] = str(config_path)
    return data


def load_manifest(path):
    if not path:
        return {}, None
    path = Path(path)
    if path.suffix in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError:
            raise ValueError("YAML 清单需安装 PyYAML，也可使用 JSON 或 JSONL 清单") from None
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError:
            raise ValueError("无法解析 YAML 清单") from None
    elif path.suffix == ".jsonl":
        data = _objects(path)
    else:
        data = decode(path.read_text(encoding="utf-8-sig"))
    if isinstance(data, list):
        data = {"tasks": data}
    if not isinstance(data, dict):
        raise ValueError("清单应为任务列表或含 tasks 或 episodes 的对象")
    tasks, defaults = data.get("tasks", data.get("episodes")), data.get("defaults", {})
    if (not isinstance(tasks, list) or not tasks or not isinstance(defaults, dict)
            or not all(isinstance(t, dict) for t in tasks)):
        raise ValueError("请检查任务列表和 defaults")
    return data, [{**defaults, **t} for t in tasks]


def _summaries(configs, path):
    if not path:
        return
    if configs is None:
        raise ValueError("--summaries 需提供 --manifest 以确定任务范围")
    by_id = {}
    for entry in _objects(path):
        key = "tree_id" if "tree_id" in entry else "episode_id"
        name = identifier(entry.get(key))
        if not name:  # Final batch statistics have no run ID.
            continue
        if (key, name) in by_id:
            raise ValueError(f"重复运行摘要 {name}")
        by_id[key, name] = entry
    for cfg in configs:
        key = "tree_id" if "tree_id" in cfg or cfg.get("run_kind") == "tree" else "episode_id"
        summary = by_id.get((key, identifier(cfg.get(key, cfg.get("run_id")))))
        if summary:
            if "summary" in cfg:
                raise ValueError("清单已有摘要，不能重复传入")
            cfg["summary"] = summary


def _input_files(args):
    """Retain source locations. Fingerprint configuration without exposing its contents."""
    files = {}
    if args.trace:
        files["trace"] = [str(path) for path in args.trace]
    for key in ("manifest", "summaries", "checks", "events", "labels", "outcomes", "l3", "options",
                "sft", "dpo", "advantage", "calibration", "calibration_config"):
        path = getattr(args, key)
        if not path:
            continue
        files[key] = {"path": str(path)}
        if key in ("manifest", "options", "calibration_config"):
            files[key]["sha256"] = sha256(Path(path).read_bytes()).hexdigest()
    return files


def load_inputs(args):
    """Build keyword arguments for pipeline.evaluate; keep the trace reader lazy."""
    if not args.trace and (not (args.calibration or args.labels) or any(
            (args.manifest, args.events, args.summaries, args.sft, args.dpo,
             args.outcomes, args.advantage, args.l3))):
        raise ValueError("请提供 --trace。独立案例标注或校准结果可单用 --labels 或 --calibration")
    meta, configs = load_manifest(args.manifest)
    _summaries(configs, args.summaries)
    batch = args.batch_id or meta.get("batch_id") or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    revision = args.revision or meta.get("revision", "unknown")
    path_component(batch)
    path_component(revision)
    products = {name: list(rows([getattr(args, name)])) for name in ("sft", "dpo", "advantage")
                if getattr(args, name)}
    options = decode(Path(args.options).read_text(encoding="utf-8")) if args.options else {}
    if not isinstance(options, dict):
        raise ValueError("--options 需要 JSON 对象")
    return dict(
        records=rows(args.trace) if args.trace else None,
        configs=configs, events=_objects(args.events), labels=_objects(args.labels),
        verdicts=_objects(args.l3) if args.l3 else None, products=products,
        calibration=_calibration(args.calibration, args.calibration_config),
        checks=Path(args.checks).read_text(encoding="utf-8").splitlines() if args.checks else None,
        outcomes=_objects(args.outcomes) if args.outcomes else None,
        options=options if args.options else None, debug=args.debug, batch_id=batch, revision=revision,
        input_files=_input_files(args),
    )
