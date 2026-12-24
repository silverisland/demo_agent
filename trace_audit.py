#!/usr/bin/env python3
"""SolarEvo trace/1 离线检查。仅生成摘要和定位清单，不执行补丁，不导出训练集。Python 3.9+。"""
import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

TOOLS = {"read_code":"读码", "get_diagnosis":"诊断", "apply_patch":"补丁"}
MODES = {"verify_and_run":{"l1":"L1", "l2":"L2", "l2_hpo":"HPO", "l3":"L3"},
         "rollback_or_finish":{"rollback":"回滚", "finish":"提交"}}
FOLDS = ("l2_result", "l1_exhausted", "rollback", "finish", "no_tool_call",
         "trial_budget_exhausted", "max_steps", "runner_error")
TAGS = ("FORMAT_ERR", "L1_SYNTAX_SHAPE", "L1_NAN_BUDGET", "HYPOTHESIS_MISMATCH",
        "NO_SIGNIFICANT_GAIN", "UNCONFIRMED_NOISE", "BOARD_REGRESSION", "BUDGET_EXHAUSTED")
BOARDS = ("ods_ultra_short", "ods_short", "nanwang_ultra_short", "nanwang_short")
BROKEN = "结构异常"
REVIEW = "行为复核"
TRAIN = "训练前复核"
SCOPE = "数据范围"
SIZE = "长度提醒"

def reject(*_):
    raise ValueError("non-standard JSON")

def unique(items):
    obj = dict(items)
    if len(items) != len(obj):
        reject()
    return obj

def number(s):
    n = float(s)
    return n if math.isfinite(n) else reject()

def parse(raw):
    return json.loads(raw, parse_constant=reject, parse_float=number, object_pairs_hook=unique)

def obj(x):
    return x if isinstance(x, dict) else {}

def string(x):
    return x if isinstance(x, str) else ""

def exp(x):
    return x if re.fullmatch(r"exp_[0-9]{1,12}", string(x)) else ""

def finite(x):
    return (type(x) is float and math.isfinite(x)) or (type(x) is int and x.bit_length() <= 1023)

def segment(s, i, state, issue, sizes, counts, warn):
    msgs = s.get("messages")
    flags = set()
    def mark(kind, why, at=0):
        flags.add(kind)
        issue(kind, why, i, at)

    if type(s.get("trial_index")) is not int or s["trial_index"] != i:
        mark(BROKEN, "分段编号不连续")
    fold = s.get("fold_reason")
    if fold not in FOLDS:
        mark(REVIEW, "未识别的折叠原因")
        fold = "other"
    if not isinstance(msgs, list) or len(msgs) < 2:
        mark(BROKEN, "消息列表缺失或过短")
        msgs = []
    elif [obj(m).get("role") for m in msgs[:2]] != ["system", "user"]:
        mark(BROKEN, "段首缺少 system 和 user")
    actions, pending, previous = [], {}, None
    last_used, gain, failure = "", "", ""
    measured, had_assistant = False, False
    local = Counter()
    for j, msg in enumerate(msgs, 1):
        m = obj(msg)
        role, content = m.get("role"), m.get("content")
        if role != "tool" and pending:
            mark(BROKEN, "上轮调用缺回包", next(iter(pending.values()))[2])
            pending.clear()
        if role not in ("system","user","assistant","tool") or not isinstance(content, str):
            mark(BROKEN, "角色或正文类型异常", j)
            continue
        if type(m.get("loss_mask")) is not int or m["loss_mask"] != int(role == "assistant"):
            mark(BROKEN, "原始角色掩码不符", j)
        if role in ("system","user"):
            local["系统提示" if role == "system" else "用户上下文"] += len(content)
            if j > 2 and (role != "user" or not actions or actions[-1] != "无调用"):
                mark(REVIEW, "段中额外提示", j)
            continue
        if role == "assistant":
            if j > 1 and obj(msgs[j-2]).get("role") == "assistant":
                mark(REVIEW, "助手连续发言", j)
            had_assistant = True
            counts["助手消息"] += 1
            reasoning = string(m.get("reasoning"))
            local["助手正文"] += len(content)
            local["推理字段"] += len(reasoning)
            if warn and len(reasoning) + len(content) > warn:
                mark(SIZE, "助手文本较长", j)
            calls = m.get("tool_calls", [])
            if not isinstance(calls, list):
                mark(BROKEN, "tool_calls 类型错误", j)
                continue
            if not calls:
                mark(REVIEW, "助手未调用工具", j)
                actions.append("无调用")
                previous = None
            if len(calls) > 1:
                mark(REVIEW, "一轮多个调用", j)
            for call in calls:
                counts["工具调用"] += 1
                fn = obj(obj(call).get("function"))
                name, cid = string(fn.get("name")), string(obj(call).get("id"))
                raw = fn.get("arguments")
                local["工具参数"] += len(raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False))
                try:
                    args = parse(raw) if isinstance(raw, str) else raw
                    if not isinstance(args, dict):
                        reject()
                except (ValueError, RecursionError, OverflowError):
                    mark(REVIEW, "工具参数不是合法 JSON 对象", j)
                    args = {}
                label = TOOLS.get(name) or MODES.get(name, {}).get(string(args.get("mode")), "未知")
                if label == "未知":
                    mark(REVIEW, "未知工具或模式", j)
                if label in ("读码", "诊断") and previous == (label, args):
                    mark(REVIEW, "连续相同读取请求", j)
                previous = (label, args)
                if label == "补丁" and args.get("mode") == "replace_block" and args.get("target_block") == args.get("replacement"):
                    mark(REVIEW, "替换前后相同", j)
                if not cid or cid in pending:
                    mark(BROKEN, "同轮调用 ID 缺失或重复", j)
                else:
                    pending[cid] = (label, args, j)
            continue

        item = pending.pop(string(m.get("tool_call_id")), None)
        if not item:
            mark(BROKEN, "回包 ID 无对应调用", j)
            local["未匹配回包"] += len(content)
            continue
        label, args, assistant_pos = item
        local[label + "回包"] += len(content)
        if warn and len(content) > warn:
            mark(SIZE, label + "回包较长", j)
        try:
            reply = obj(parse(content))
            if type(reply.get("ok")) is not bool:
                reject()
        except (ValueError, RecursionError, OverflowError):
            mark(BROKEN, "回包不是有效工具结果", j)
            continue
        ok = reply["ok"]
        r = obj(reply.get("result"))
        used = obj(reply.get("trajectory_budget")).get("used_trials")
        if type(used) is int and 0 <= used <= 10**9:
            last_used = used
        code = obj(reply.get("error")).get("code")
        skipped = code == "SKIPPED_AFTER_FOLD"
        actions.append(label + ("✓" if ok else "跳过" if skipped else "×"))
        if skipped:
            mark(REVIEW, "折叠后跳过调用", assistant_pos)
            continue
        eid = exp(r.get("exp_id"))
        if not ok:
            counts["工具失败"] += 1
            mark(REVIEW, label + "调用失败", assistant_pos)
            if label == "L1" and code in ("AST_SYNTAX_ERROR", "L1_CONTRACT_FAILED"):
                prior = exp(args.get("exp_id")) or state["current"]
                if prior in state["patches"]:
                    pi, pj = state["patches"][prior]
                    if pi == i:
                        mark(TRAIN, "该补丁后续未过 L1", pj)
                    else:
                        issue(TRAIN, "该补丁后续未过 L1", pi, pj)
            continue
        if not r:
            mark(BROKEN, "成功回包缺少 result", j)
        if label == "补丁":
            if not eid:
                mark(BROKEN, "补丁缺少版本编号", j)
            else:
                state["current"] = eid
                state["patches"][eid] = (i, assistant_pos)
            if r.get("diff_summary") == "":
                mark(REVIEW, "补丁差异摘要为空", assistant_pos)
        elif label == "回滚":
            state["current"] = exp(r.get("restored_exp_id"))
        elif label == "L1":
            if eid and r.get("l1_passed") is True:
                state["passed"].add(eid)
            else:
                mark(BROKEN, "L1 成功回包证据不全", j)
        elif label in ("L2", "HPO"):
            measured = True
            value = r.get("delta_gain")
            consistent = (eid and eid == s.get("exp_id") and finite(value)
                          and finite(s.get("delta_gain")) and s["delta_gain"] == value
                          and r.get("mode") == args.get("mode"))
            if not consistent:
                mark(BROKEN, "评分版本、模式或收益不一致", j)
            if finite(value):
                gain = value
            if label == "L2" and eid != "exp_0" and eid not in state["passed"]:
                mark(TRAIN, "未找到对应版本的 L1 通过记录", j)
            if label == "HPO":
                state["current"] = eid
            if any(not finite(obj(r.get("metrics")).get(k)) for k in BOARDS):
                mark(TRAIN, "四榜不齐", j)
            if any(r.get(k) for k in ("regression_guard_triggered","regressed_boards","lost_metrics")):
                mark(TRAIN, "单榜退化或丢失", j)
            if r.get("confirmation_error"):
                mark(TRAIN, "种子确认过程报错", j)
            if not finite(r.get("significance_threshold")) or r["significance_threshold"] < 0 or not finite(value):
                mark(TRAIN, "缺少有效分数或阈值", j)
            elif value <= r["significance_threshold"]:
                mark(TRAIN, "收益未过噪声门槛", j)
            scores = obj(r.get("seed_scores"))
            if (r.get("confirmed_multi_seed") is not True or s.get("confirmed_multi_seed") is not True
                    or len(scores) < 3 or not all(finite(v) for v in scores.values()) or scores != s.get("seed_scores")):
                mark(TRAIN, "缺少一致的三种子确认证据", j)
            if consistent:
                state["scored"].add(eid)
        elif label == "提交":
            target = exp(args.get("target_exp_id"))
            state["finish"] = True
            if not target or target != r.get("best_exp_id") or target != state["best"]:
                mark(BROKEN, "提交版本与回包或记录不一致", assistant_pos)
            elif target != "exp_0" and target not in state["scored"]:
                mark(TRAIN, "提交版本没有匹配的成功评分", assistant_pos)
    if pending:
        mark(BROKEN, "段末调用缺回包", next(iter(pending.values()))[2])
    if not had_assistant:
        mark(REVIEW, "没有助手动作")
    if fold == "l2_result" and not measured:
        mark(TRAIN, "扣除预算但无成功评分")
    if measured and fold != "l2_result":
        mark(BROKEN, "评分回包与分段原因不一致")
    if s.get("failure_tag"):
        failure = s["failure_tag"] if s["failure_tag"] in TAGS else "other"
        mark(TRAIN, "分段带失败标签")
    if state["outside"]:
        flags.add(SCOPE)
    sizes.update(local)
    return [i, fold, exp(s.get("exp_id")), last_used, " → ".join(actions), gain, failure,
            sum(local.values()), "、".join(sorted(flags))]

def audit(path, output, held_in=None, warn=8000):
    seen, versions = {}, set()
    counts, sizes, categories, reasons, endings = [Counter() for _ in range(5)]
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    with path.open("rb") as src, (output/"segments.csv").open("x", encoding="utf-8-sig", newline="") as sf, \
            (output/"issues.csv").open("x", encoding="utf-8-sig", newline="") as ef:
        segments, issues = csv.writer(sf), csv.writer(ef)
        segments.writerow(["原文件行","段序号","折叠原因","实验编号","段末累计Trial","动作与回包","相对收益小数","段标签","文本字符","段内提示"])
        issues.writerow(["原文件行","段序号","消息序号","类别","说明"])
        for line, raw in enumerate(src, 1):
            if not raw.strip():
                counts["空行"] += 1
                continue
            counts["非空行"] += 1
            def issue(kind, reason, seg=0, msg=0, at_line=line):
                issues.writerow([at_line, seg, msg, kind, reason])
                categories[kind] += 1
                reasons[reason] += 1
            try:
                ep = obj(parse(raw.decode("utf-8-sig")))
            except (ValueError, RecursionError, OverflowError):
                issue(BROKEN, "外层 JSON 异常、重复键或非有限数")
                continue
            if ep.get("trace_schema_version") != "solarevo-trace/1":
                issue(BROKEN, "不是支持的原始轨迹版本")
                continue
            counts["识别为 trace/1"] += 1
            tool_version = string(ep.get("tools_schema_version"))
            if not tool_version:
                issue(REVIEW, "工具版本缺失")
            else:
                versions.add(tool_version)
            key = (string(ep.get("station_id")), string(ep.get("episode_id")))
            if not all(key) or key[0] == "all":
                issue(SCOPE, "缺具体站号或任务编号")
            elif key in seen:
                issue(SCOPE, "同站任务编号重复")
                issue(SCOPE, "同站任务编号重复的首条", at_line=seen[key])
            else:
                seen[key] = line
            outside = bool(ep.get("synthetic") or ep.get("split_group") != "held_in" or
                           not all(key) or key[0] == "all" or (held_in is not None and key[0] not in held_in))
            if ep.get("synthetic"):
                issue(SCOPE, "标记为模拟数据")
            if ep.get("split_group") != "held_in":
                issue(SCOPE, "非 held_in 或缺分组")
            if held_in is not None and key[0] not in held_in:
                issue(SCOPE, "不在提供的训练站清单")
            end = ep.get("termination_reason")
            endings[end if end in FOLDS else "other"] += 1
            if end != "finish":
                issue(REVIEW, "未显式提交，单独检查已有有效段")
            parts = ep.get("segments")
            if not isinstance(parts, list) or not parts:
                issue(REVIEW if end == "runner_error" else BROKEN, "缺少可检查的段")
                continue
            state = dict(patches={}, current="exp_0", passed=set(), scored=set(), best=exp(ep.get("best_exp_id")),
                         finish=False, outside=outside)
            for i, part in enumerate(parts, 1):
                counts["分段"] += 1
                try:
                    row = segment(obj(part), i, state, issue, sizes, counts, warn)
                except (TypeError, ValueError, IndexError, OverflowError, RecursionError):
                    issue(BROKEN, "段内数据类型或数值异常", i)
                    continue
                segments.writerow([line] + row)
            if end == "finish" and (not state["finish"] or obj(parts[-1]).get("fold_reason") != "finish"):
                issue(BROKEN, "提交结束标志缺少对应证据")
    total = sum(sizes.values())
    summary = {
        "用途":"只读排查，未生成合格名单。一次失败可能触发多项提示。",
        "计数":dict(counts), "工具版本种数":len(versions), "提供训练站清单":held_in is not None,
        "结束原因":dict(endings), "提示次数":dict(categories), "具体提示":dict(reasons.most_common()),
        "消息文本字符占比(非token)":{k:round(v/total*100,2) for k,v in sizes.most_common() if total},
        "消息字符数":dict(sizes.most_common()), "长文本提醒阈值":warn,
    }
    (output/"summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    return summary

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("--out", type=Path, default=Path("trace-audit"), help="新建目录，拒绝覆盖")
    p.add_argument("--held-in", type=Path, help="可选，每行一个已核实的训练站号")
    p.add_argument("--warn-chars", type=int, default=8000, help="单条助手文本或回包超长提醒，0 关闭")
    p.add_argument("--fail-on-structure", action="store_true", help="发现结构异常或没识别到轨迹时以 1 退出")
    a = p.parse_args()
    if not a.trace.is_file() or a.warn_chars < 0:
        p.error("输入须为现有文件，长度阈值须非负")
    try:
        allowed = None
        if a.held_in:
            allowed = {s.strip() for s in a.held_in.read_text(encoding="utf-8-sig").splitlines()} - {"", "all"}
            if not allowed:
                p.error("站点清单为空")
        stats = audit(a.trace, a.out, allowed, a.warn_chars)
    except FileExistsError:
        p.error("目录已存在，请改用新的 --out 目录")
    except (OSError, UnicodeError) as error:
        p.error("文件读写失败，请检查文件权限、清单编码及可用空间。类型 " + type(error).__name__)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    if a.fail_on_structure and (stats["提示次数"].get(BROKEN) or not stats["计数"].get("识别为 trace/1")):
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
