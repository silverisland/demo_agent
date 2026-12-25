#!/usr/bin/env python3
"""按调用 ID 统计 SolarEvo trace/1 的读码错误。只读本地文件，Python 3.9+。"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


HINTS = {
    "FILE_NOT_FOUND": "检查工作区中是否有该文件，核对模型目录与文件名。",
    "READ_FORBIDDEN": "检查工作区相对路径和允许读取的目录，避免绝对路径和 ..。",
    "LINE_RANGE_TOO_LARGE": "单次最多读 120 行，起止行都计入。分次读 1–120、121–240。",
    "INVALID_LINE_RANGE": "起始行从 1 开始，结束行不能小于起始行。",
    "INVALID_ARG_TYPE": "检查 path 是否为字符串，两个行号是否为整数。",
    "MISSING_OR_BAD_ARGS": "检查是否提供 path、start_line 和 end_line 三个参数。",
    "UNKNOWN_ARGUMENTS": "去掉 read_code 不支持的额外字段。",
    "INVALID_JSON_ARGS": "核对工具参数能否解析成单个 JSON 对象。",
    "INVALID_ARGS_TYPE": "核对工具参数的 JSON 类型。",
    "INVALID_FILE_OPERATION": "在本地查看该条回包，核对文件访问与编码问题。",
    "OTHER": "错误码未知或缺失。请在本地查看对应回包。",
}


def obj(value):
    return value if isinstance(value, dict) else {}


def parse(value):
    if isinstance(value, dict):
        return value
    try:
        return obj(json.loads(value))
    except (TypeError, ValueError, RecursionError, OverflowError):
        return {}


def call_id(value):
    return value if isinstance(value, str) else ""


def reads(messages):
    """仅用紧跟该助手消息的工具回复配对，避免不同轮次复用 ID 时错配。"""
    for i, msg in enumerate(messages):
        if obj(msg).get("role") != "assistant":
            continue
        calls = msg.get("tool_calls")
        if not isinstance(calls, list) or not calls:
            continue
        ids = Counter(call_id(obj(c).get("id")) for c in calls)
        replies = defaultdict(list)
        j = i + 1
        while j < len(messages) and obj(messages[j]).get("role") == "tool":
            reply = messages[j]
            replies[call_id(reply.get("tool_call_id"))].append(reply.get("content"))
            j += 1
        for n, call in enumerate(calls, 1):
            if obj(obj(call).get("function")).get("name") != "read_code":
                continue
            key = call_id(call.get("id"))
            raw = replies[key][0] if key and ids[key] == 1 and len(replies[key]) == 1 else None
            yield i + 1, n, len(calls) > 1, parse(raw), len(raw) if isinstance(raw, str) else 0


def rate(failed, total):
    return f"{failed}/{total}（{failed / total:.1%}）" if total else "没有可计算的回包"


def audit(source):
    errors, stats, first = Counter(), Counter(), {}
    for row, raw in enumerate(source, 1):
        if not raw.strip():
            continue
        ep = parse(raw)
        segments = ep.get("segments")
        if ep.get("trace_schema_version") != "solarevo-trace/1" or not isinstance(segments, list):
            stats["bad_rows"] += 1
            continue
        stats["episodes"] += 1
        for seg, part in enumerate(segments, 1):
            messages = obj(part).get("messages")
            if not isinstance(messages, list):
                stats["bad_segments"] += 1
                continue
            for position, number, multi, reply, length in reads(messages):
                stats["calls"] += 1
                code = call_id(obj(reply.get("error")).get("code"))
                if code == "SKIPPED_AFTER_FOLD":
                    stats["skipped"] += 1
                    continue
                if type(reply.get("ok")) is not bool:
                    stats["unknown"] += 1
                    continue
                group = "multi" if multi else "single"
                stats[group] += 1
                if reply["ok"]:
                    stats["ok"] += 1
                    stats["ok_chars"] += length
                    if obj(reply.get("result")).get("content") == "":
                        stats["empty"] += 1
                else:
                    stats[group + "_fail"] += 1
                    stats["fail_chars"] += length
                    code = code if code in HINTS else "OTHER"
                    errors[code] += 1
                    first.setdefault(code, (row, seg, position, number))

    failures = sum(errors.values())
    print(f"识别任务 {stats['episodes']} 个，read_code 请求 {stats['calls']} 次。")
    if stats["bad_rows"] or stats["bad_segments"]:
        print(f"已略过 {stats['bad_rows']} 行和 {stats['bad_segments']} 个分段，以下仅统计可识别部分。")
    print(f"读码成功 {stats['ok']} 次（其中空内容 {stats['empty']} 次），失败 {failures} 次，"
          f"折叠后跳过 {stats['skipped']} 次，无法可靠配对或解析 {stats['unknown']} 次。")
    print("读码失败率（仅按明确返回成功或失败的调用计算）", rate(failures, failures + stats["ok"]))
    print("单调用轮中的读码失败率", rate(stats["single_fail"], stats["single"]))
    print("多调用轮中的读码失败率", rate(stats["multi_fail"], stats["multi"]))
    print(f"成功读码回包 {stats['ok_chars']:,} 字符，失败读码回包 {stats['fail_chars']:,} 字符。")
    if errors:
        print("\n按失败次数排序，位置从 1 开始，消息序号包含 system 和 user。")
    for code, count in errors.most_common():
        line, seg, msg, number = first[code]
        print(f"{code}  {count} 次（占失败的 {count / failures:.1%}）")
        print(f"  首次出现在原文件第 {line} 行、第 {seg} 段、第 {msg} 条消息的第 {number} 个调用。")
        print(" ", HINTS[code])
    return 0 if stats["episodes"] else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="原始 trace.jsonl")
    args = parser.parse_args()
    try:
        with args.trace.open("rb") as source:
            raise SystemExit(audit(source))
    except OSError:
        parser.error("无法读取文件，请检查文件路径和权限。")
