# M11 训练数据核验

[返回使用说明](../README.md) · [批次与轨迹分级](INPUTS.md) · [审核样例](../examples/confirmation_failure/)

从 SolarEvo 项目根目录运行。每次只给出同一批次的原始轨迹和实际需要审核的产物。原始消息、版本、评分和确认状态由 M10 读取一次。M11 仅使用 Python 标准库，既不导入 SolarEvo，也不改写任何输入。未提供某类文件时跳过对应审核，提供空文件时仍计算漏导数。

```bash
python3 -B -m agent_eval --trace runs/tree_trace.jsonl \
  --sft runs/sft.jsonl --dpo runs/dpo.jsonl --options options.json
```

输入路径为示例。`--sft` 和 `--dpo` 读取现有命令生成的 JSONL。`--advantage` 读取已保存的优势计算结果。所有文件每行一个 JSON 对象，建议按单次实验和同一导出参数分别执行。

## 可选参数

`--options` 接受一个 JSON 对象。下例审核默认最佳路径 SFT 和同胞间偏好对，并对指定改模片段额外核验强正例资格。

```json
{
  "training_splits": {"station_01": "train", "station_02": "held_in"},
  "positive_ids": [["tree_01", "n_1_1"], ["episode_02", 1]],
  "all_winning_branches": false,
  "max_pairs_per_group": 2
}
```

| 选项 | 用途与未指定时的行为 |
| --- | --- |
| `training_splits`、`train_groups` | 独立的站点到分组映射，默认训练组为 `["train", "held_in"]`。缺映射则训练资格待核，结构对账继续。 |
| `positive_ids` | 指定待审 SFT 改模正例。树用树 ID 和字符串节点 ID，单链用运行 ID 和从 1 开始的整数段号。缺少独立假设标签时只输出自动判定，内容不合格的样本可直接拒绝。未指定时不推测哪些片段是改模正例。 |
| `require_confirmation` | 省略时仅强正例要求完整的多种子确认，普通 DPO 允许相对偏好。显式布尔值覆盖这两类用途。追加失败始终禁止作为强正例或可靠胜方。配置种子及标注见[补充输入](EVIDENCE.md)。 |
| `reasoning_mode`、`strip_external_hints`、`hint_leaks` | 依次默认 `"think"`、`true`、`"drop"`。其余推理格式为 `"field"` 或 `"drop"`，保留泄漏项用 `"keep"`。应当与导出时采用的参数一致。 |
| `all_winning_branches`、`drop_idle` | SFT 默认只核对最佳路径、丢弃空转，分别为 `false`、`true`。全部胜方模式仅导出胜方本段。 |
| `min_margin`、`max_pairs_per_group` | DPO 默认门槛为 `max(significance_delta, 0.002)`，每个同胞组最多两对。以未舍入分差选择候选。强制零门槛时也不能将平局用作可靠偏好。 |
| `allow_compacted`、`strict_context` | 默认均为 `false`。DPO 默认跳过压缩树，Advantage 默认拒绝压缩批次。要求严格还原线上上下文时，压缩轨迹标记待核。 |

**L3 过滤**　若导出 SFT 时启用了 L3 过滤，在 `options.json` 内提供实际过滤时使用的 `l3_verdicts`，以运行 ID 为键，值为导出器实际读取的末次判定对象。`allowed_verdicts` 默认只含 `"confirmed"`。以下是单链片段。

```json
{
  "l3_verdicts": {
    "episode_02": {"best_exp_id": "exp_3", "fingerprint": "fp02", "verdict": "confirmed"}
  }
}
```

导出重建使用 `l3_verdicts`，训练资格同时核对 `--l3` 提供的 M09 同运行类型、同交付版和指纹结果。单链用 `episode_id`，树用 `tree_id` 并核对 `best_node_id`。即便两种运行同名也不能互借判定。结论明确矛盾时拒绝，缺独立结果或噪声证据时待核。祖先和其他胜方不能借用交付版的直接复验证据。未启用 L3 过滤时，普通 SFT 不依赖复验文件。

导出选项格式不合法时返回 2，例如 `max_pairs_per_group=0` 或重复的 `positive_ids`。指定正例找不到来源时记 `UNKNOWN_POSITIVE_SOURCE`，来源存在但导出规则未选中时记 `POSITIVE_NOT_EXPORTED`，已被选中但导出文件缺行时记 `MISSING_EXPORT`。

## Advantage 批次

一次只核对一个同配置的 `rollout_tree` 批次，包含本次输入的全部此类树。每条记录对应一个 `NodeAdvantage`，字段为 `tree_id`、`node_id`、`sibling_group_id`、`depth`、`value`、`global_advantage`、`local_advantage`、`advantage` 和 `weight`。也可传入一行完整批次对象，含 `items` 数组、`excluded_nodes` 二元组数组和 `is_zero_variance_group` 布尔值。后者可同时核对截断节点和零方差标志。

默认按[评估规格书](EVALUATION_SPEC.md)中的奖励公式独立复算。支持 `global_scope`（`all` 或 `depth`）、`local_signal`（`value` 或 `marginal_gain`）、`parent_backup`（`floored_blend` 或 `child_mean`）、`child_weight`、`local_weight`、`eps` 和 `normalize_std`。暂不重放外部自定义奖励函数。单个节点的错误正奖励可能改变全批均值，此时整批标记 `REWARD_BATCH_CONTAMINATED`。公式匹配仍可独立通过。

## 如何读结果

- `summary.json` 的 `exports` 按产物列出预期、实际、来源匹配、内容不符、漏导、多导和按用途审核统计。`matched` 只表示来源键匹配，`mismatched` 记录其中内容不符的数量。先核对来源，再看训练资格。
- `episodes.jsonl` 的 `details.M11.samples` 记录样本来源、`export_match`、`training_status` 和异常码。SFT 的上下文资格与 `arch_positive` 改模强正例资格分开。`sft_positive_valid` 只汇总实际收到且预先指定的样本。未收到的目标通过 `MISSING_EXPORT` 追查。
- `issues.jsonl` 中，`FAILED_PATCH_SUPERVISED` 对应源消息的错误写入轮，`CONFIRMATION_ERROR` 代表验证追加种子失败，`UNCONFIRMED_REWARD` 定位污染奖励的节点。`pending` 表示证据不足，不能算入已通过数量。
- `sft_auto_clean` 只统计监督内容检查，不代表允许训练。`dpo_valid` 使用最终 `training_status.dpo=pass` 的对数除以实际总行数。站点禁训、E 级来源或站点映射待核均不计通过。样本的 `tools` 与源轨迹的工具协议指纹核对，并兼容指定代码版本接受的历史协议。
- DPO 两端都提供 `code_digest` 和 `config_digest` 才能判重。相同代码和生效配置的重复候选拒绝，同码不同配置允许比较。缺摘要仅计入 `duplicate_check_pending`，不单独改变偏好对资格。
- 压缩上下文单列 `COMPACTED_CONTEXT`，默认禁止将压缩批次用于 Advantage。对实际产生正奖励的节点，追加出错、确认被否定或明确漏验均拒绝整批，确认状态不明记待核。平铺输入无法核对的排除列表与零方差声明分别记 `excluded_check_pending` 和 `zero_variance_check_pending`。
- 损坏的实际行或容器（如 `{"items":null}`）记 `BAD_EXPORT_ROW`，使用 `--fail-on-issue` 时返回 1。缺少来源证据单独处理。样本明细保留其余可核对的记录。

运行 `python3 -B -m unittest discover -s agent_eval/tests -p 'test_exports.py'` 可单独验证 M11。测试使用合成记录，覆盖跨树中心化、未确认胜方、错误补丁监督权重、提示泄漏、同码重复、组内坏数据隔离及含重复项的对账。
