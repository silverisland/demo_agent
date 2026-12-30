# SolarEvo 组件回放

`python3 -B -m agent_eval.replay` 独立执行[评估规格书](EVALUATION_SPEC.md)中 M01–M06 和 M08 的 11 项回放指标。它验证固定输入下的组件行为。脚本已指定动作与收益，不能据此判断真实 Agent 的选题、改模或长期科研收益。

## 运行

在 SolarEvo 根目录使用 Python 3.11+。完整回放需要 PyYAML、NumPy、Pandas、PyTorch、Transformers 和支持 FTS5 的 SQLite。可用现有环境，也可在 `agent_eval` 内单独安装。安装依赖与实际回放分开进行。

```bash
python3 -m venv agent_eval/.venv
source agent_eval/.venv/bin/activate
python3 -m pip install -r agent_eval/replay/requirements.txt
```

```bash
# 全部模块，发现与预期不符的观测时返回非零
python3 -B -m agent_eval.replay --revision "$(git rev-parse --short HEAD)" --fail-on-issue

# 只回放台账和树筛选
python3 -B -m agent_eval.replay --module M04 --module M08

# 用目标模型的本地分词器和聊天模板计算请求长度
python3 -B -m agent_eval.replay --module M02 --tokenizer /path/to/local/tokenizer
```

`--module` 可重复，重复模块仅运行一次。`--revision` 记录被测代码版本，缺省为 `unknown`。`--batch-id` 默认按 UTC 时间生成。每次写入新目录 `agent_eval/evaluation_results/<batch_id>/<revision>/`，已有目录不会被覆盖。

## 回放边界

- [启动器](../replay/runner.py)在 `agent_eval/` 内创建临时工作目录，启动一个独立 Python 子进程。[执行器](../replay/worker.py)按套件分配工作区，结束后清理临时仓库、索引、快照和缓存。调用真实 `solarevo` 组件，无需改动其源码、测试或配置。
- [本地测试桩](../replay/fixtures/)来自 SolarEvo `50e98d1`。`stub_agent.py` 保留 StubAgent、脚本代理与请求检查，`runtime_fixtures.py` 提供工具动作与工作区构造，`world.py` 和 `tree.py` 分别裁剪自 `test_cli.py` 和 `test_tree_runner.py`。大纲、数值和模型样例的来源见各文件头。执行时不导入或读取仓库的 `tests/`。
- 只执行随评估器提供的固定代码。客户端、基线、L2 和 HPO 使用脚本回复。M03 使用合成信号和小模型，M06 在 CPU 执行固定模型的前向及反向检查。无需真实电站数据、LLM 服务、训练作业或网络。M07、M09 的真实训练收益和校准依赖实测证据，仍由离线入口处理。

## 11 项主指标

| 模块 | 指标 | 观测与计算 |
| --- | --- | --- |
| [M01](../replay/workspace.py) | `isolation_violations` | 并行副本、合法修改、冻结文件增删改、快照篡改及源目录对照。累计与预期不符的检查数。 |
| M01 | `cache_mismatches` | 逐项修改站点、数据、训练参数或模型，核对命中标记、实际指纹、基线计算次数和并发复用。累计异常场景数。 |
| [M02](../replay/context.py) | `outline_accuracy` | 路径、符号、行区间和读回内容都正确的条目数 ÷ 预标注条目数。额外或重复项记入 `outline_extras`。 |
| M02 | `context_reduction` | 单链和树模式在相同脚本下分别关闭、打开压缩。逐请求配对，按同一聊天模板计算 1 − 发送 token 总数 ÷ 原始 token 总数。另查最近两次读取、修复后的错误摘要和原始轨迹一致性。 |
| [M03](../replay/diagnosis.py) | `diagnosis_accuracy` | 核对 5% 恒定偏差、爬坡提前两步、延迟两步和对齐场景。全部预期字段正确的场景数 ÷ 场景总数。 |
| M03 | `probe_accuracy` | 核对 used、unused、harmful、not_read、not_measurable 及扰动降幅。符合预期的特征数 ÷ 标注特征数。 |
| [M04](../replay/research.py) | `ledger_accuracy` | 修复、回退与调参、L1 失败三组脚本各查六个区域。尝试次数、最佳收益、最近收益和状态均正确的区域数 ÷ 18。 |
| [M05](../replay/knowledge.py) | `index_mismatches` | 在建库、更新和删除后读回论文及引用边，核对标题、摘要和全文检索。分别累计缺失、多余和过期记录。 |
| [M06](../replay/verifier.py) | `l1_false_accept` | 放行的错误模型数 ÷ 错误模型数。按语法、形状、损失和梯度分组。 |
| M06 | `l1_false_reject` | 拒绝的正确模型数 ÷ 正确模型数。缺少契约依赖时仅保留语法观测，整体标为待核。 |
| [M08](../replay/selection.py) | `selection_mismatches` | 两种模式各六个场景。核对提案、实际开训、去重、多样性、保护条件、扩展及交付。任一不符计一次场景差异。 |

M02 的 `--tokenizer` 只接受含聊天模板的本地 Hugging Face 分词器目录，禁用在线加载和远程代码。未提供时将 `context_reduction` 记入 `skipped`，另按一致的消息和工具 JSON 统计 `char_reduction`。显式提供但无法加载时报告未完成。缩减率允许负值，不设阈值。标为通过表示配对与压缩行为满足约束。

## 读取结果

| 文件 | 用途 |
| --- | --- |
| `report.md` | 中文指标、分子分母、跳过原因及失败位置 |
| `summary.json` | `scope=replay`，`coverage` 只计所选主指标。`metrics` 中 `group={}` 为总体，其余按模式、错误类型或场景分组。`source=replay`。 |
| `cases.jsonl` | 每条观测包含模块、指标、用例名、预期、实测、判定和细节。`evidence` 指向从 1 开始的行号。 |
| `issues.jsonl` | `replay_mismatch` 记录实际差异，`replay_incomplete` 记录未执行完的套件与原因。无异常时为空。 |

默认返回 0 表示完成。`--fail-on-issue` 使实测不符时返回 1。参数错误、依赖缺失或执行未完成返回 2。某套件中断时保留已有观测并继续其他套件，无观测的指标值为 `null`。未传分词器导致的跳过不影响退出码。

运行 `python3 -B -m unittest discover -s agent_eval/tests -p 'test_replay*.py' -v` 可复查正负用例和汇总逻辑。单元测试中的微型分词器只验证接口及公式，不用于目标模型的测量。
