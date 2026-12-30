"""python -m agent_eval --trace ...   (run from the SolarEvo directory)."""
from __future__ import annotations

import argparse
from pathlib import Path

from .io.inputs import load_inputs
from .io.outputs import encode_json, save_results
from .pipeline import evaluate

ROOT = Path(__file__).resolve().parent


def save(results, *, markdown=False, grades=False):
    return save_results(ROOT, results, markdown=markdown, grades=grades)


def _parser():
    parser = argparse.ArgumentParser(prog="python3 -m agent_eval",
                                     description="SolarEvo 离线评估，仅写入 agent_eval/evaluation_results")
    batch = parser.add_argument_group("批次与原始轨迹")
    batch.add_argument("--trace", action="append", default=[], help="原始 JSONL，可重复传入单链和树日志")
    batch.add_argument("--manifest", help="登记清单 JSON/JSONL 或 YAML")
    batch.add_argument("--summaries", help="逐任务摘要 JSONL，需配合 --manifest")
    batch.add_argument("--batch-id", help="默认取清单字段或 UTC 时间")
    batch.add_argument("--revision", help="采集代码版本，未知时为 unknown")

    evidence = parser.add_argument_group("补充证据与复验")
    evidence.add_argument("--checks", help="已保存的 check-env 纯文本输出")
    evidence.add_argument("--events", help="补采事件 JSONL")
    evidence.add_argument("--labels", help="案例或任务标注 JSONL，独立检索与症状案例可单独运行")
    evidence.add_argument("--outcomes", help="本批次新增的 paper_outcomes.jsonl 行")
    evidence.add_argument("--l3", help="完整复验结果 JSONL")
    evidence.add_argument("--calibration", help="M09 校准目录，含 runs.jsonl 和 report.json，可单独运行")
    evidence.add_argument("--calibration-config", help="校准档位与指纹配置 JSON")

    training = parser.add_argument_group("M11 训练数据审核")
    training.add_argument("--sft", help="SFT 导出 JSONL")
    training.add_argument("--dpo", help="DPO 导出 JSONL")
    training.add_argument("--advantage", help="优势计算结果 JSONL")
    training.add_argument("--options", help="导出参数与训练要求 JSON")

    output = parser.add_argument_group("输出与退出状态")
    output.add_argument("--debug", action="store_true", help="输出 segments.jsonl")
    output.add_argument("--report", action="store_true", help="生成中文 report.md")
    output.add_argument("--grades", action="store_true", help="导出任务等级 grades.csv")
    output.add_argument("--fail-on-issue", action="store_true", help="任一 fail 异常使进程返回 1，仍写完整报告")
    return parser


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        results = evaluate(**load_inputs(args))
        dest = save(results, markdown=args.report, grades=args.grades)
    except (OSError, ValueError, RecursionError) as exc:
        parser.error(str(exc))
    summary = results["summary"]
    print(encode_json({
        "output": str(dest), "scope": summary["scope"], "tasks": len(results["episodes"]),
        "issues": summary["issue_counts"], "grades": summary.get("grades"),
    }), end="")
    return int(args.fail_on_issue and any(x["status"] == "fail" for x in results["issues"]))


if __name__ == "__main__":
    raise SystemExit(main())
