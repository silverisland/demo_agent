"""python -B -m agent_eval.replay [--module M02] [--tokenizer LOCAL_DIR]"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone

from ..io import path_component
from ..io.outputs import encode_json, save_results
from .report import render_replay
from .runner import ROOT, replay
from .worker import MODULES


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python3 -B -m agent_eval.replay",
                                     description="独立回放 SolarEvo 组件，使用 agent_eval 内固定的测试桩")
    parser.add_argument("--module", choices=MODULES, action="append", help="可重复，默认执行全部模块")
    parser.add_argument("--tokenizer", help="本地 Hugging Face 分词器目录，缺省只计算字符缩减率")
    parser.add_argument("--batch-id", default=datetime.now(timezone.utc).strftime("replay_%Y%m%dT%H%M%S%fZ"))
    parser.add_argument("--revision", default="unknown", help="被测 SolarEvo 的代码版本")
    parser.add_argument("--fail-on-issue", action="store_true", help="观测不符时返回 1")
    args = parser.parse_args(argv)
    try:
        results = replay(path_component(args.batch_id), path_component(args.revision),
                         modules=args.module or MODULES, tokenizer=args.tokenizer)
        dest = save_results(ROOT, results, markdown=True, renderer=render_replay)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    summary = results["summary"]
    print(encode_json(dict(output=str(dest), scope="replay", cases=summary["case_count"],
                           coverage=summary["coverage"], issues=summary["issue_counts"])), end="")
    if "replay_incomplete" in summary["issue_counts"]:
        return 2
    return int(args.fail_on_issue and bool(results["issues"]))


if __name__ == "__main__":
    raise SystemExit(main())
