"""Human-readable view of the machine outputs. No independent metric calculations."""
from __future__ import annotations

from html import escape

LABELS = {
    "credit_mismatches": "论文收益写回差异", "environment_failures": "环境检查失败数",
    "task_completion": "任务完成率", "record_valid": "记录合格率", "task_coverage": "采集覆盖率",
    "pairing_rate": "调用配对率", "tool_success": "工具成功率", "no_call_rate": "无调用轮占比",
    "format_error_rate": "格式拒绝率", "effective_experiment": "有效实验率",
    "score_consistency": "评分一致率", "score_traceability": "新评分来源可核率",
    "delivery_traceable": "交付可追溯率", "repair_rate": "修复率", "code_pass_at_1": "首次通过率",
    "evidence_complete": "科研证据齐全率", "decision_rate": "有机会时的决策率",
    "nontrivial_arch_rate": "结构变化率", "arch_positive_rate": "改模改善率",
    "hypothesis_match": "假设与修改一致率", "research_closure": "科研闭环完整率",
    "repeated_call_rate": "重复请求率", "duplicate_candidate_rate": "重复候选率",
    "path_diversity": "路径多样性", "confirmation_rate": "多种子确认率",
    "l3_coverage": "复验覆盖率", "l3_yield": "应复验任务确认占比", "l3_confirmation": "条件确认率",
    "sft_auto_clean": "SFT 监督内容清洁率", "sft_format_valid": "SFT 结构合格率",
    "retrieval_hit_at_k": "检索命中率", "symptom_hit_at_3": "前三症状命中率",
    "confirmation_missed": "应追加但未启动次数",
    "dpo_valid": "可靠偏好对合格率", "recovery_rate": "错误恢复率",
    "vir": "有效提升率", "mean_gain": "四榜平均增益", "no_opportunity": "无决策机会",
    "auc_at_5": "前五次计费试验平均最佳增益", "gain_mismatches": "评分差异次数",
    "gpu_seconds_per_task": "平均每任务 GPU 秒数", "recommended_budget": "建议预算",
    "diagnosis_coverage": "诊断覆盖率", "target_slice_win": "目标切片改善率",
    "hint_coverage": "提示覆盖率", "cost_per_golden": "单条 A 级轨迹成本",
    "hpo_gain": "调参净增益", "golden_yield": "A 级产出率",
    "compacted_rereads": "压缩后重读次数", "tree_errors": "树结构错误",
    "distinct_scored": "不同评分候选数", "budget_violations": "超预算树数",
    "advantage_errors": "优势复算与导出不一致项数", "zero_variance_rate": "零方差批次占比",
    "unconfirmed_winners": "未确认的偏好胜方数", "sft_positive_valid": "改模正例合格率",
}


def _cell(x):
    text = escape(str(x)).replace("|", "&#124;").replace("\n", " ").replace("\r", " ")
    return text.replace("[", "&#91;").replace("]", "&#93;").replace("`", "&#96;")


def render_report(results):
    s = results["summary"]
    lines = ["# SolarEvo 离线评估", "", f"批次 {_cell(s['batch_id'])} · 版本 {_cell(s['revision'])} · "
             f"{len(results['episodes'])} 个任务", ""]
    if not s["inputs"]["trace"]:
        sources = [name for key, name in (("calibration", "校准结果"), ("labels", "独立标注"))
                   if s["inputs"].get(key)]
        lines.append("本次仅核对" + "和".join(sources) + "。")
    elif s["scope"] == "observed_only":
        lines.append("仅统计已观测记录。没有登记清单，无法推断未采集任务数和整批等级分布。")
    else:
        lines.append("按登记清单统计。缺失任务保留在分母。")
        lines.extend(["", " · ".join(f"{k} 级 {n}" if k != "pending" else f"未定级 {n}"
                                      for k, n in s["grades"].items())])
    if s["inputs"]["trace"]:
        c = s["counts"]
        lines += ["", f"共 {c.get('requests', 0)} 次工具请求，成功 {c.get('success', 0)} 次，"
                  f"格式拒绝 {c.get('format', 0)} 次，未配对 {c.get('unpaired', 0)} 次。"
                  f"有新评分的任务共 {c.get('effective', 0)} 个。"]
    lines += ["", "## 评估读数", "", "— 表示无适用分母或没有足够证据。分组详情见 summary.json。",
              "", "| 模块 | 指标 | 结果 | 分子 / 分母 | 待核 |", "|---|---|---:|---:|---:|"]
    for m in s["metrics"]:
        group = m["group"]
        if "tool" in group or "run_mode" in group or "grade" in group:
            continue
        name = LABELS.get(m["metric"], m["metric"])
        if group:
            name += " · " + " / ".join(map(str, group.values()))
        v = m["value"]
        value = "—" if v is None else f"{v:.2%}" if m["unit"] == "ratio" else str(v)
        pair = "—" if m["d"] is None else f"{m['n']} / {m['d']}"
        lines.append(f"| {m['module']} | {_cell(name)} | {_cell(value)} | {pair} | {m['pending']} |")
    if s["exports"]:
        lines += ["", "## 训练样本对账", "", "任务等级与训练用途分开判定。优势值复算一致时，奖励来源仍可能不合格。", "",
                  "| 类型 | 预期 | 实际 | 漏导 | 多导 | 通过 | 拒绝 | 待核 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for kind, counts in s["exports"].items():
            fields = ("expected", "actual", "missing", "extra", "passed", "failed", "pending")
            lines.append("| " + kind + " | " + " | ".join(str(counts.get(k, "—")) for k in fields) + " |")
    lines += ["", "## 任务明细", "", "展示前 50 项。完整记录见 episodes.jsonl。", "",
              "| 任务 | 级别 | 交付版 | 原因与待核项 |", "|---|---|---|---|"]
    for t in results["episodes"][:50]:
        reason = ", ".join(t["reason_codes"] + t["pending_checks"]) or "—"
        delivery = " / ".join(str(x) for x in (t.get("best_node_id"), t.get("best_exp_id")) if x)
        lines.append(f"| {_cell(t['task_id'])} | {t['grade']} | {_cell(delivery or '—')} | {_cell(reason)} |")
    lines += ["", "## 检查记录", "", "info 表示观察到的事件，pending 表示证据不足，fail 表示已发现违规或矛盾。", ""]
    if not s["issue_counts"]:
        lines += ["本批已执行的检查没有记录异常。"]
    lines += [f"- {_cell(code)} × {count}" for code, count in s["issue_counts"].items()]
    if results["issues"]:
        lines += ["", "前 20 个检查记录如下。完整位置见 issues.jsonl。", "",
                  "| 模块 | 检查 | 状态 | 观测 | 位置 |", "|---|---|---|---|---|"]
        for item in results["issues"][:20]:
            value = item["actual"]
            loc = " · ".join(str(x) for x in (item.get("task_id"), item.get("evidence")) if x) or "—"
            if item.get("node_id") and "#node=" not in loc:
                loc += f" · node={item['node_id']}"
            fields = (item["module"], item["code"], item["status"],
                      str(value)[:80] if value is not None else "—", loc)
            lines.append("| " + " | ".join(map(_cell, fields)) + " |")
    return "\n".join(lines) + "\n"
