# 补采、标注与复验输入

[返回使用说明](../README.md) · [批次与轨迹分级](INPUTS.md) · [评估规格书](EVALUATION_SPEC.md)

这些输入供专项指标使用。基础轨迹质检无需准备它们。评估器只读加载清单、事件、标签和复验文件，不访问日志中提到的路径，不调用训练程序或修改采集配置。以下片段仅用于离线评估。

## 四榜与种子

单个登记任务示例使用两颗种子。未提供 `seeds` 时可以显式给出 `seed` 和 `confirm_seeds`，后者表示总数。L3 使用不同种子时设置 `l3_seeds`。基线必须来自同一数据版本、预算和切分。四榜值在同一量纲下给出，种子键是十进制字符串。

```json
{
  "task_id": "r1",
  "episode_id": "episode_1",
  "station_id": "s1",
  "seeds": [42, 43],
  "l3_noise_seeds": [42, 43],
  "noise_delta": 0.002,
  "regression_threshold": -0.01,
  "regression_policy": "flag",
  "l2_seed_baselines": {
    "42": {"ods_ultra_short": 100, "ods_short": 100, "nanwang_ultra_short": 100, "nanwang_short": 100},
    "43": {"ods_ultra_short": 100, "ods_short": 100, "nanwang_ultra_short": 100, "nanwang_short": 100}
  },
  "l3_fingerprint": "valid-run-fingerprint",
  "l3_seed_baselines": {
    "42": {"ods_ultra_short": 100, "ods_short": 100, "nanwang_ultra_short": 100, "nanwang_short": 100},
    "43": {"ods_ultra_short": 100, "ods_short": 100, "nanwang_ultra_short": 100, "nanwang_short": 100}
  }
}
```

M07 从每个新评分版本的补采事件读取 `payload.l2_seed_metrics`。单链用 `trial_index`，树改用 `node_id`。以下是一条 JSONL 记录。实际输出中 `seed_scores` 只含相对增益，不能代替四榜原值。

```json
{"task_id":"r1","trial_index":1,"module":"M07","event":"scores","payload":{"l2_seed_metrics":{"42":{"ods_ultra_short":103,"ods_short":103,"nanwang_ultra_short":103,"nanwang_short":103},"43":{"ods_ultra_short":105,"ods_short":105,"nanwang_ultra_short":105,"nanwang_short":105}}}}
```

示例先算每榜的种子均值 104，再算相对基线 100 的变化，得到 0.04。M07 用实际 `weights` 归一化可比榜权重，默认四榜等权。任一参评种子缺榜，该榜即缺失。缺少同种子基线时，仅在另给 `l2_baseline` 四榜对象后才回退到公共基线。该回退值不能证明严格多种子提升。已确认增益或退化标记不符时报告 `GAIN_MISMATCH` 并隔离任务。缺基线、种子或埋点独立标待核。

## M07 追加验证

M07 的追加验证事件可提供 `first_delta_gain`、`gain_to_beat`、`first_guarded` 和 `confirmation_started`。要求多种子且首轮严格超过门槛、无退化时应启动追加验证。若明确没有启动，计入 `confirmation_missed` 并报告 `CONFIRMATION_NOT_STARTED`。该项不能提高搜索效率或充当已确认的训练信号。

## M09 与端到端结果

读取本次 `verify-l3` 保存的逐任务 JSONL。示例中的指纹为演示值，实际需要登记来自本次复验计划或独立核对后的预期指纹 `l3_fingerprint`。该值不同于缓存的 `baseline_fingerprint`。评估器不会从任意一条结果反推预期版本。

```json
{"episode_id":"episode_1","station_id":"s1","best_exp_id":"exp_1","fingerprint":"valid-run-fingerprint","verdict":"confirmed","l2_delta_gain":0.04,"l2_threshold":0.002,"l3_threshold":0.002,"l3_noise":0.002,"l3_delta_gain":0.03,"l3_regression_guard_triggered":false,"l3_seed_metrics":{"42":{"ods_ultra_short":102,"ods_short":102,"nanwang_ultra_short":102,"nanwang_short":102},"43":{"ods_ultra_short":104,"ods_short":104,"nanwang_ultra_short":104,"nanwang_short":104}}}
```

- 匹配运行类型、运行 ID、交付版本及指纹。树使用 `tree_id` 替代 `episode_id`，另核对 `best_node_id`。失败重试或相同结果取最后一条匹配记录。同版本的已完成复验出现相互矛盾的判定或实测值时，报告 `L3_MULTIPLE_CONFLICTING_VERDICTS` 并隔离。
- 噪声基线种子与候选复验种子分开。可用 `l3_noise_seeds` 声明完整有序种子列表或数量。数量缺省使用 `noise_seeds`，两者都缺省按上游默认 3 颗，至少覆盖候选计划。分别计算各基线相对首颗基线的四榜增益。噪声取 0.002 与增益样本标准差乘 √2 的较大值，复验门槛再取噪声与 `noise_delta` 的较大值。漏种子时保留原生判定，严格胜出待核。报告值与复算值矛盾时记 `L3_NOISE_MISMATCH`，不计胜出。
- 原生完整训练采用独立的默认算分配置。若独立复训使用自定义规则，可在清单的 `l3_scoring` 对象中传入 `weights`、`regression_threshold` 和 `regression_policy`。搜索阶段的自定义权重不会自动沿用到复训。
- 只有非原版交付、L2 增益显著的任务进入复验分母。缺结果、错版和失败留在分母。M09 同时输出有判定任务中的确认率、判定覆盖率、全部应复验任务中的确认产出率。
- 单种子也可能被原生工具判为 confirmed。严格 L3 胜出还须四榜齐全、至少两颗约定种子及配对基线齐全、通过来源核验、重算增益超过共同噪声线且单榜无退化。L2 则要求 M07 多种子确认通过。两层分别计算，按 `group.stage` 区分。单站内取均值后再对站点等权，`vir` 分母为所有登记任务。无清单不计算 `vir`。
- `gpu_seconds` 可按任务登记搜索实占 GPU 秒，含失败和追加训练，不含 L3。任何任务缺失成本时整批 `gpu_seconds_per_task` 留空。

## M09 跨预算排名校准

`--calibration DIR` 指向同一模型的校准目录，目录中须有原始 `runs.jsonl` 与完整 `report.json`。可选 `--calibration-config` 提供独立 JSON 配置，使用原校准配置的 `base_model`、`station_id`、`seed`、`l2_budgets`、`l3_budget`、`candidates`、`noise_delta` 和四项门槛。省略配置时沿用报告中的任务范围和门槛，无法独立核实配置是否被改动。

1. 逐档核对计划与报告中的轮数、步数、超时和覆盖参数。同名预算若显式配置不符，报 `CALIBRATION_CONFIG_MISMATCH`，推荐置空。按候选、预算、模型和种子关联原始测量。每组只有一个指纹时以该组为准。历史文件存在同候选同预算的多个指纹时，从独立配置的 `fingerprints` 指定本次采纳的值，例如 `{"fingerprints":{"c1":{"ep3":"current"}}}`。评估器不访问原实验的代码或数据目录，也不重新生成指纹。无法选定唯一版本时该档与最终推荐待核。
2. 先取同档 `exp_0` 为基线，复算每个候选的可比榜增益。L2 与 L3 取共同候选，明确失败的训练只影响对应档。共同候选含原版，顺序为原版在先，其余按配置顺序。平局取平均秩，计算 Spearman 相关系数。L3 分差绝对值严格大于噪声门槛的候选对才进入排序一致率，L2 平局计不一致。选优损失取 L3 最高增益减去 L2 第一名对应的 L3 增益。
3. 核对共同候选数、可比对数、三项排名结果、平均耗时与是否被拒。候选数、可比对数、相关系数及一致率四项均达标时，在合格档中按共同候选的平均 L2 耗时取最小值。无合格档时结果为空。缺行或指纹不明时推荐也为空，但会记录待核原因。指标按 `group.budget` 分开。

## M03 至 M05 可选证据

| 用途 | 输入与核对规则 |
| --- | --- |
| M03 诊断覆盖率 | 任务或事件配置 `diagnosis_enabled=true`。事件的 `diagnosis.summary.regime_breakdown.overall.nrmse_pct` 应为有限非负数。回调确认失败用 `diagnosis_state=callback_failed`，缺表用 `missing_table`，无证据待核。 |
| M04 切片改善率 | 在修改前声明 `target_slice` 为 `clear` 或 `ramp`。事件内 `base_diagnosis` 取最近有分祖先，`diagnosis` 取候选，分别读取 `clear_sky` 或 `cloudy_ramp` 的 nRMSE。以原值差严格小于负阈值判胜，阈值依次取事件 `threshold_pp`、任务 `slice_noise` 中对应天气键、0.2 个百分点。启用任务 `slice_evaluation=true` 时缺目标的改模也会报告。 |
| M05 提示覆盖率 | 任务配置 `hints_enabled=true` 或 `paper_kb`。核对段首用户消息中唯一完整的外部提示块和非空 `external_hints_meta.items`，同时按来源及触发原因汇总。 |

标注文件中一行对应一个案例。症状和检索案例可以只用 `case_id` 单独运行 `python3 -B -m agent_eval --labels labels.jsonl --report`。给出 `task_id` 时仍须能关联任务。客观判定可传有序 `returned_ids` 和独立 `expected_ids`，也可仅传独立判定 `passed`。同任务同指标同案例冲突时待核。无相关目标的对照只计误报，不进入命中率。检索上限 `per_request` 先取任务配置，再取独立案例配置，默认 2。K 缺省使用该上限，超过上限记待核。

```jsonl
{"task_id":"r1","case_id":"symptom-1","metric":"symptom_hit_at_3","expected_ids":["cloudy_ramp"],"returned_ids":["clear_sky","cloudy_ramp"]}
{"task_id":"r1","case_id":"query-1","metric":"retrieval_hit_at_k","k":2,"expected_ids":["paper-1"],"returned_ids":["paper-1","paper-2"]}
```

## 论文收益与试验效率

`--outcomes` 接收本次采集新增的论文收益行。输入应仅含本批的增量，包含其他批次的完整历史会产生未匹配行。清单提供 `paper_outcomes`、`split_group`，可写组限 `held_in` 和 `train`。按版本取首次 PaSa 提示，沿树的最佳路径或单链逐项检查已评分改模。边际收益在噪声内记零，其余按有 ID 的条目均分并保留六位小数。按运行、实验、论文、分组对照行及重数。明细在 `details.M05.credits`。缺配置或评分来源无法核对时待核。

单链 `auc_at_5` 使用工具回包的 `trajectory_budget.used_trials` 重放前五个计费单位，初始最佳增益为零。跨多个计费单位的结果仅在最后一个单位生效，正常提前结束沿用末值。缺少必要计费事件或证据不完整时留空，并记录待核数量。

本阶段核验来自外部的测量与标签，不重跑诊断、探针、归因或检索，不启动 L2 校准或 L3 训练。
