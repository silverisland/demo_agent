"""Standalone shadow command. Never accepts labels or writes evaluation_results."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from ..core import rows
from ..io import path_component
from ..io.inputs import _objects, _summaries, load_manifest
from ..io.outputs import encode_json
from .client import LocalChat
from .shadow import run_shadow


ROOT = Path(__file__).resolve().parent


def _destination(batch, revision):
    folder = ROOT / "results"
    for part in (folder, folder / batch):
        if part.is_symlink():
            raise ValueError(f"影子结果目录不允许符号链接 {part}")
        part.mkdir(exist_ok=True)
    dest = folder / batch / revision
    if dest.exists() or dest.is_symlink():
        raise ValueError(f"结果已存在，请更换 --batch-id {dest}")
    return dest


def _save(dest, results):
    with TemporaryDirectory(dir=dest.parent, prefix=".shadow-") as tmp:
        stage = Path(tmp)
        for key in ("manifest", "candidates"):
            with (stage / f"judge_{key}.jsonl").open("w", encoding="utf-8") as stream:
                for item in results[key]:
                    stream.write(encode_json(item))
        (stage / "judge_summary.json").write_text(encode_json(results["summary"], True), encoding="utf-8")
        stage.rename(dest)


def _parser():
    parser = argparse.ArgumentParser(prog="python3 -m agent_eval.judge", allow_abbrev=False,
                                     description="独立轨迹语义评估。默认只检查证据，不请求模型或生成标签。")
    parser.add_argument("--trace", action="append", required=True, help="轨迹 JSONL，可重复")
    parser.add_argument("--manifest", help="原评估器任务登记清单")
    parser.add_argument("--summaries", help="任务运行摘要，需配合 --manifest")
    parser.add_argument("--events", help="含版本快照的补采事件 JSONL")
    parser.add_argument("--l3", help="可选复验文件，仅参与本地完整性核验")
    parser.add_argument("--batch-id", help="影子批次名，默认按 UTC 时间生成")
    parser.add_argument("--revision", help="采集版本，默认取清单或 unknown")
    parser.add_argument("--diagnosis", action="store_true", help="单独评估假设的诊断依据")
    parser.add_argument("--endpoint", help="显式启用本机推理，如 http://127.0.0.1:8000/v1/chat/completions")
    parser.add_argument("--model", help="本机模型版本，需配合 --endpoint")
    parser.add_argument("--timeout", type=float, default=90, help="本机请求超时秒数，默认 90")
    parser.add_argument("--max-calls", type=int, default=100, help="含重试的调用上限，默认 100。0 时仅复用")
    parser.add_argument("--max-chars", type=int, default=65536, help="单请求消息字符上限，超限弃评")
    parser.add_argument("--seed", type=int, default=0, help="任务抽样顺序种子，默认 0")
    parser.add_argument("--reuse", help="同配置的历史 judge_candidates.jsonl，按请求复核")
    return parser


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    if (args.endpoint is None) != (args.model is None) or (args.reuse and not args.endpoint):
        parser.error("--model 和 --endpoint 必须同时指定，--reuse 也需要这两个参数")
    try:
        client = LocalChat(args.endpoint, args.model, args.timeout) if args.endpoint is not None else None
        meta, configs = load_manifest(args.manifest)
        _summaries(configs, args.summaries)
        batch = path_component(args.batch_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
        revision = path_component(args.revision or meta.get("revision", "unknown"))
        dest = _destination(batch, revision)
        result = run_shadow(rows(args.trace), configs=configs, events=_objects(args.events),
                            verdicts=_objects(args.l3) if args.l3 else None,
                            batch_id=batch, revision=revision, diagnosis=args.diagnosis,
                            client=client, previous=_objects(args.reuse),
                            max_calls=args.max_calls, max_chars=args.max_chars, seed=args.seed)
        result["summary"]["inputs"]["source_batch_id"] = meta.get("batch_id")
        _save(dest, result)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    summary = result["summary"]
    print(json.dumps(dict(output=str(dest), mode="shadow", preview=summary["preview"],
                          usage=summary["usage"], kinds=summary["kinds"]), ensure_ascii=False))
    return int(summary["usage"]["errors"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
