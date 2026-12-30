# SolarEvo Agent 评估

在 SolarEvo 项目根目录运行。默认入口 `python3 -B -m agent_eval` 只读已保存的数据，不导入 `solarevo`，不执行轨迹中的代码。独立入口 `python3 -B -m agent_eval.replay` 在子进程中用固定测试桩调用 SolarEvo 组件。两者都不请求模型服务或启动真实训练，结果写入 `agent_eval/evaluation_results/`。

[评估规格书 v0.6.1](docs/EVALUATION_SPEC.md) · [组件回放](docs/REPLAY.md) · [批次接入与分级](docs/INPUTS.md) · [补充证据与复验](docs/EVIDENCE.md) · [训练数据审核](docs/EXPORTS.md)

[LLM Judge 影子评估](docs/LLM_JUDGE.md#运行影子评估)使用单独的 `python3 -B -m agent_eval.judge` 命令。默认只预检证据，显式指定本机模型才推理。结果单独保存在 `agent_eval/judge/results/`，不发布正式标签。

## 快速运行

### M01–M06、M08 组件回放

使用 Python 3.11 及以上版本并安装[回放依赖](replay/requirements.txt)。运行全部 11 项指标，或用可重复的 `--module` 选择模块。

```bash
python3 -B -m agent_eval.replay --revision "$(git rev-parse --short HEAD)" --fail-on-issue
python3 -B -m agent_eval.replay --module M04 --module M08
```

回放自动生成 `report.md`、`summary.json`、`cases.jsonl` 和 `issues.jsonl`。M02 需传入 `--tokenizer 本地目录` 才能计算 token 缩减率。未提供时只报告字符缩减率，token 指标记为跳过。详见[回放范围与指标口径](docs/REPLAY.md)。

### M10 原始轨迹质检

M10 与 M11 离线入口支持 Python 3.9 及以上版本。默认只依赖标准库，YAML 清单额外需要 PyYAML。以下两个样例均为模拟数据。

```bash
python3 -B -m agent_eval \
  --trace experiments/m6_mock_audit_round1/trace.jsonl \
  --revision 50e98d1 --report --debug
```

这条历史模拟轨迹来自 SolarEvo 仓库。预期有 10 次请求，成功 3 次，格式拒绝 7 次，无调用 2 轮，未产生新评分，单条判 D。没有登记清单，不能据此推算其他任务的成功率。

### M11 训练数据审核

```bash
example=agent_eval/examples/confirmation_failure
python3 -B -m agent_eval \
  --trace "$example/tree.jsonl" --manifest "$example/manifest.json" \
  --sft "$example/sft.jsonl" --dpo "$example/dpo.jsonl" \
  --advantage "$example/advantage.jsonl" --options "$example/options.json" \
  --report --debug --grades
```

[树轨迹与导出样例](examples/confirmation_failure/)由 SolarEvo `50e98d1` 的测试桩和导出器生成。甲在首个种子上提升 5%，追加验证失败。乙在三个种子上确认提升 1%。导出器将甲选为胜方。预期 SFT 通过 1 条、DPO 拒绝 1 对、Advantage 拒绝 2 项。优势值复算一致，但奖励使用了未确认的提升。

## 查看离线评估结果

终端打印结果目录 `agent_eval/evaluation_results/<batch_id>/<revision>/`。批次和版本优先使用命令行参数，其次使用清单。默认批次为 UTC 时间，版本为 `unknown`。已有结果不会覆盖，生成目录已由本目录的 `.gitignore` 忽略。

| 文件 | 生成方式 | 内容 |
| --- | --- | --- |
| `report.md` | `--report` | 中文汇总、任务等级、异常及其位置 |
| `summary.json` | 默认 | 统计范围、计数、指标、输入和训练样本对账。`group={}` 表示总体结果 |
| `episodes.jsonl` | 默认 | 每任务一行，含运行状态、轨迹等级和 `details.M11` 各用途审核结果 |
| `issues.jsonl` | 默认 | 用 `task_id`、`trial_index` 或 `node_id`、`call_id` 和 `evidence` 回查，行号与消息位置从 1 开始 |
| `segments.jsonl` | `--debug` | 每段或节点的调用分类、评分来源、确认状态和修复情况 |
| `grades.csv` | `--grades` | 任务等级、原因及待核项 |

`info` 记录运行事实，`pending` 表示证据不足，`fail` 表示已发现问题。无适用分母的比例为 `null`。默认返回 0 表示评估完成。加 `--fail-on-issue` 后，有 `fail` 时写完结果再返回 1。输入或配置错误返回 2。

v0.6.1 起，A 级要求可定位的完整性证据。训练放行看 `training_status`，SFT 内容清洁率只衡量监督内容。落盘前校验指标唯一性、分子分母、调用分类、等级与训练样本数量。校验失败返回 2，不发布该批次。输入文件位置和配置摘要见 `summary.inputs.files`。

## 代码位置

| 位置 | 职责 |
| --- | --- |
| [__main__.py](__main__.py) · [io/](io/) | 命令参数、目录保护、输入解析、文件写入和报告渲染 |
| [pipeline.py](pipeline.py) · [core.py](core.py) | 编排评估、关联任务证据、统计指标与问题 |
| [trajectory/](trajectory/) | 单链与树结构、工具配对、版本与评分溯源、行为和 [M10 分级](trajectory/grading.py) |
| [evidence/](evidence/) | 环境检查、补采和标注、论文收益、四榜复算、校准与 L3 复验 |
| [training/](training/) | M11 的 [SFT 与 DPO 对账](training/exports.py)、[Advantage 复算](training/advantage.py)和奖励来源审核 |
| [replay/](replay/) · [fixtures/](replay/fixtures/) | 固定用例回放、独立预期值、逐条核对与分组统计、本地测试桩 |
| [tests/](tests/) · [examples/](examples/) | 自动化测试与可复现的样例输入 |

评估器尚未接入生产埋点、跨版本配对报告或自定义奖励函数。真实模型的科研收益需结合实测轨迹与复训结果评估。

## 参数与测试

```bash
python3 -B -m agent_eval --help
python3 -B -m agent_eval.replay --help
python3 -B -m unittest discover -s agent_eval/tests -v
```
