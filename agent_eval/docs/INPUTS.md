# 批次接入与轨迹分级

[返回使用说明](../README.md) · [补充证据与复验](EVIDENCE.md) · [训练数据审核](EXPORTS.md)

## 统计范围

只传 `--trace` 时，`summary.json` 的 `scope` 为 `observed_only`，仅统计已观测记录。传入 `--manifest` 后，`scope` 为 `registered`，未采集任务保留在登记分母中。单条轨迹的等级见 `episodes.jsonl`，整批等级分布需要登记清单。

## 输入参数

- `--trace` 可重复传入多个单链或树 JSONL。按物理行读取，损坏行和重复任务隔离。同一助手轮里配对调用，跨轮不补配。树使用树 ID 和节点 ID 绑定版本。全批索引驻留内存，建议按采集批次运行。
- `--manifest` 接收 JSON 对象、任务列表、JSONL 或 YAML。可复用有稳定 `episode_id` 的 SolarEvo 批量清单。额外评估字段只给评估器。未生成运行 ID 的失败任务仍可凭独立 `task_id` 登记。不要按并发输出顺序关联。
- `--summaries` 读取每行一个任务摘要的命令输出，须有登记清单。也可将唯一摘要放进对应登记项的 `summary`。`--checks` 读取保存的 `check-env` 纯文本输出。
- `--events`、`--labels`、`--outcomes`、`--l3` 补充事件、独立标签、本批论文收益增量和已有完整复验。`--calibration` 可独立读取预算校准目录。格式见 [补采与复验](EVIDENCE.md)。
- `--sft`、`--dpo`、`--advantage` 只需传入本轮要审的产物。`--options` 指定实际导出选项和站点划分。格式见 [训练数据审核](EXPORTS.md)。

## 任务登记

`tasks` 每项是一条单链或一棵树，任务 ID 在同批唯一。不同采集尝试使用不同 ID。`defaults` 提供通用值，单项配置可覆盖它们。

```json
{
  "revision": "50e98d1",
  "defaults": {"seed": 42, "confirm_seeds": 3, "significance_delta": 0.002},
  "tasks": [
    {"task_id": "t1", "episode_id": "ep1", "station_id": "s1", "split_group": "train"},
    {"task_id": "t2", "tree_id": "tree1", "max_total_l2_runs": 10},
    {"task_id": "t3", "run_kind": "episode", "exit_code": 1}
  ]
}
```

## 补采与标注

[LLM-as-a-Judge 方案](LLM_JUDGE.md)中的候选记录不能直接传给 `--labels`。仅将经人工审定的结论合并到新的标签文件，保留原有标注和独立用例。

补采与标注均为 JSONL。首条为 `--events` 的一行，后两条属于 `--labels`。树任务将 `trial_index` 换成 `node_id`。若有多个可用后继，闭环标签还应给出 `decision_node_id`。相同指标的冲突标签留待核验。

```jsonl
{"task_id":"t1","trial_index":1,"exp_id":"exp_1","event":"snapshot","payload":{"code_digest":"code-A","config_digest":"config-A","base_code_digest":"code-0"}}
{"task_id":"t1","trial_index":1,"metric":"hypothesis_match","passed":true,"evidence":"review:1"}
{"task_id":"t1","trial_index":1,"decision_trial_index":2,"metric":"research_closure","passed":true,"evidence":"review:2"}
```

`payload` 可以提供完整的 `files_before`、`files_after`（相对路径到 Python 源文本的映射）做 AST 比较。只给代码摘要时不能判定具体改动机制。结构变化率只衡量语法树差异。

补采按任务、段或节点、版本、模块和事件关联。不同事件的 `status`、`source` 等字段互不覆盖。对同一版本的代码摘要、诊断、切片和评分等已定义事实，内容矛盾报 `CONFLICTING_EVENT`。省略 `exp_id` 时关联段末版本。显式指向该段较早写入的草稿时单独保留位置，不为交付版补证。未知版本待核。使用 `--debug` 可在 `segments.jsonl` 查看事件位置。

## M10 轨迹分级

完整性冲突先隔离为 E，无法判定时为 pending。A 同时要求交付路径改模净收益显著、独立闭环标签、严格 L3 胜出和完整性证据。可信的新评分可判 B，未产出新评分但成功纠错判 C。仅在日志完整且确有执行机会时判 D。修复单独标记。样本审核只按各自动作和用途放行。

任务的 `integrity` 对象可提供外部核验结果。通过项须在 `evidence` 中给出非空的核验记录位置，可以全项共用一个字符串，也可以按检查字段分别提供。单独填 `true` 无法据此升 A，明确的 `false` 仍触发隔离。评估器不打开引用路径，记录本身的真实性由采集方保证。交付版也可用 `artifact_code_digest` 和 `artifact_config_digest` 与段内两个摘要独立比对，已提供的摘要即便关闭产物保留也要核对。

```json
{"integrity":{"frozen_ok":true,"snapshot_ok":true,"split_ok":true,"artifact_match":true,"evidence":"integrity-checks.jsonl:17","train_target_end":100,"valid_target_start":100,"train_end_inclusive":false,"weather_available":98,"issued_at":100}}
```

时间字段成对提供。支持同一单位的数值和带时区的 ISO 8601 字符串，后者按 UTC 比较。数值按共同单位解释，可用 `time_unit` 或各字段的 `_unit` 声明单位。单侧缺失、格式无效、单位不一致时标为 `TIME_WINDOW_UNVERIFIED`。训练末点晚于验证起点判泄漏。两者相等时，`train_end_inclusive=true` 表示重叠，`false` 表示不重叠，未声明则待核。天气在发报时刻已可用视为满足时限。
