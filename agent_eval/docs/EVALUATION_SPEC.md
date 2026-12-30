# SolarEvo 自动化评估系统设计规格书

版本 v0.6.1 · 代码基线 [GitHub dev @ 50e98d1](https://github.com/GeorgeT27/SolarEvo/tree/50e98d19792cae287efc25c6c41527ddc3b83537) · [命令入口](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/cli.py) · [运行依赖](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/pyproject.toml)

## 模块与评估范围

[M10 原始轨迹质检](#m10-原始轨迹数据质量评估)独立运行，回答采集是否完整、评分是否有据、哪些轨迹可复用。[M11 训练数据审核](#m11-训练数据生成与质量评估)在有导出样本或优势计算结果时运行，回答哪些训练信号可信。M01–M09 提供运行事实、专项回归与复验结果。模块编号用于查找职责。

| 模块 | 现有入口与能力 | 核心评估问题 |
| --- | --- | --- |
| [M01 运行环境与任务调度](#m01-运行环境与任务调度) | `check-env`、`run`、`batch`、工作区和基线缓存 | 任务是否隔离、完整执行，结果能否追溯到登记任务？ |
| [M02 工具调用与上下文管理](#m02-工具调用与上下文管理) | 五个原子工具、代码大纲、分段、历史压缩 | 调用失败后能否恢复，压缩后保留了哪些信息？ |
| [M03 光伏诊断与输入探针](#m03-光伏诊断与输入探针) | 预测误差分解、天气切片、输入扰动 | 已知误差和输入依赖能否被正确识别？ |
| [M04 科研决策与改模](#m04-科研决策与改模) | 症状归因、区域台账、研究提示、实验反馈 | 诊断能否转化成对应修改，修改是否改善目标切片？ |
| [M05 论文知识库与提示注入](#m05-论文知识库与提示注入) | 方法卡、离线检索、提示注入、效果写回 | 是否检索到相关方法，写回是否正确，对改模有何影响？ |
| [M06 L1 代码验证与修复](#m06-l1-代码验证与修复) | L1 语法、模型契约及修复重试 | 验证器能否识别坏补丁，Agent 能否首次通过或修复？ |
| [M07 L2 短训与超参数搜索](#m07-l2-短训与超参数搜索) | L2 代理训练、多种子确认、超参数搜索（HPO） | 候选是否完成评分，收益来自改模还是调参？ |
| [M08 树搜索与候选筛选](#m08-树搜索与候选筛选) | `run-tree` 的多分支展开和候选筛选 | 同预算下测试了哪些新候选，分支选择与计费是否正确？ |
| [M09 短训校准与完整复验](#m09-短训校准与完整复验) | `calibrate-l2`、`verify-l3` | 短训排名是否可靠，交付版收益能否保留到完整训练？ |
| [M10 原始轨迹数据质量评估](#m10-原始轨迹数据质量评估) | 单链与树原始记录 | 记录是否完整，科研过程与分数是否可信，多少轨迹具备复用价值？ |
| [M11 训练数据生成与质量评估](#m11-训练数据生成与质量评估) | `export-sft`、`export-dpo`、树节点优势 | 哪些动作可监督、偏好排序是否可靠、奖励是否有区分度？ |

**实现边界**　“现有实现”和“运行产物”对应上方提交。M09 已有校准与单链复验输出。M10 的输入来自已有轨迹日志。评估入口见[使用说明](../README.md)，受控用例与实测轨迹分别出报告。

### 执行入口

| 触发条件 | 执行一次的工作 | 结果与边界 |
| --- | --- | --- |
| 代码或规则改动 | [组件回放](REPLAY.md)覆盖 M01–M06、M08 的 11 项指标。M11 的导出与优势复算沿用离线评估和单元测试 | 回放独立记录预期、实际值、分组指标和异常。每批日志无需重跑。 |
| 采集结束或导入历史记录 | M10 只读解析一次，建立任务、段或节点、调用三类记录及版本索引。M01 复用任务对账，M02/M06 复用调用和修复，M07/M08 复用评分和父链 | 默认核验结构、配对、评分来源和交付，按 `episode`、`rollout_tree`、`inference_funnel` 分组。无登记清单只报观测口径。 |
| 导出 SFT、DPO 或计算 Advantage 后 | M11 复用同批 M10 结果，按来源核对实际产物。可单独启动，缺索引时调用同一个 M10 解析器 | 分别报告导出是否符合代码规则、样本是否可用于指定训练目标。M10 不依赖 M11。 |

**默认批次结果**　M10 汇总记录合格率、调用配对率、工具成功率、有效实验率、评分一致率、评分来源可核率和交付可追溯率。登记任务另报采集覆盖率、完成率与等级分布。M11 按实际产物汇总导出差异、失败补丁带权、未确认胜方、受影响奖励和各用途合格数。模块明细复用同一批结果。

**按证据启用**　已有补采、标注、复训结果时，只更新相关检查及汇总。未配置的专项检查标为 `skipped`，已要求但证据不足标为 `pending`。离线检测不执行轨迹中的代码，不启动训练或模型请求。

| 取数 | 自动化边界 |
| --- | --- |
| 日志 | 解析现有轨迹、导出文件或保存的命令输出。只对有记录的事实作判断。 |
| 回放 | 用固定代码、配置和带预期值的输入重跑函数或测试。组件回放使用复制到 `agent_eval/replay/fixtures/` 的本地测试桩。 |
| 补采 | 需要运行清单、事件、代码摘要或内存快照。缺失时返回待核，并列明缺什么。 |
| 标注 | 按稳定标识关联独立标签，自动汇总通过、失败和待核数量。 |
| 复训 | 读取真实训练及配对基线产物。测试桩只能验证计算规则。 |

[输入与关联规则](#记录关联)和[评估输出文件](#评估器输出)对全部模块生效。未特别标明的实验产物路径相对于 `runs_root`，默认值为 `runs`。命令行显式路径优先。

## M01 运行环境与任务调度

**现有实现**　`check-env` 调用 [check_environment](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/check_env.py#L33-L62) 检查目标仓库、数据、L1、Python 依赖和模型服务。`run` 通过 [run_episode](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/episode.py#L274-L373) 为一次实验创建工作区、获取基线、绑定验证器，在要求保留时恢复交付版，结束后清理工作区。`batch` 由 [run_batch](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/episode.py#L483-L540) 分配并发任务和 GPU。

| 项目 | 代码中的数据与行为 |
| --- | --- |
| 输入信息 | `EpisodeConfig` 读取 YAML/JSON 与命令行覆盖值。`target_repo`、`base_model` 定位代码，`train_dir`、`valid_dir`、`station_id`、`split_group` 确定数据，`model`、`request_params`、`policy` 确定 Agent，`seed`、`max_trials`、`max_l1_retries`、`max_turns` 确定随机性与预算。批量另读 `--manifest`、`--workers`、`--gpus`。 |
| 依赖工具 | [WorkspaceManager 和 BaselineCache](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/verifiers/workspace.py) 隔离可变代码，校验冻结目录，对模型、数据标识和训练配置生成缓存指纹。调用 OpenAI 兼容客户端与训练子进程。`--skip-llm` 跳过服务探测。 |
| 运行产物 | `check-env` 打印 `status/name/detail`。单链标准输出为摘要 JSON，包含 `episode_id`、`best_exp_id`、`termination_reason`、`trials_used`、`baseline_cached`、`trace_path` 等。批量逐任务输出，末行是批次汇总。默认写 `trace.jsonl` 和 `baseline_cache/<fingerprint>.json`。仅启用 `keep_mutable` 时尝试保留 `<episode_id>/artifacts/exp_<base_model>`。 |

**自动化评估**　复用 M10 的任务表，左连接逐任务摘要与退出状态，排除批量末行。分别判断任务完成、新评分和正收益。`max_turns` 耗尽在轨迹中记 `max_steps`，与 `no_tool_call`、进程中断分列。`l1_exhausted` 通常只结束当前段。

| 评估输出 | 取数 | 自动计算与判定 |
| --- | --- | --- |
| `environment_failures` 环境异常 | 日志 | 按检查项统计 `Check.status=FAIL` 的次数和原因。保留 WARN 和未执行项。环境异常与 Agent 行为分开归类。 |
| `task_completion` 任务完成率 | 补采 | 恰有一份成功摘要、记录结构合格且交付标识能对应的任务数 ÷ 登记任务数。单链限 `finish` 或 `trial_budget_exhausted`，树取摘要与最佳节点一致的任务。原版和虚拟根可计完成。保留文件、分数可信性另验。 |
| `isolation_violations` 隔离异常 | 回放 | 在[并行工作区测试](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/tests/test_verifiers_workspace.py)中改变一个副本，逐例比较其他副本和源目录。对冻结文件增删改后调用 `verify_frozen`。统计跨目录污染、漏检及合法修改被拒的用例数，分别期望 0。 |
| `cache_mismatches` 缓存异常 | 回放 | 回放相同输入及单独变更模型内容、数据标识或训练配置的用例。比较实际指纹和 `baseline_cached` 与预期的命中或失效行为，统计不一致数。 |

**评估输出**　记录 `completed`、`termination_reason`、`baseline_cached`、`artifact_match`。启用 `keep_mutable` 时，清理前从交付版本快照取文件清单与逐文件摘要，和保留目录比对。树须绑定[最佳分支工作区](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/tree/runner.py#L582-L595)、`best_node_id`、`best_exp_id`，同时留存生效配置摘要。关闭保留时跳过，缺证据待核，已证实错版隔离。

**回归用例**　[并发读同一缓存](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/tests/test_verifiers_workspace.py#L513-L528)的四个线程只触发一次计算。[快照校验](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/tools/context.py#L354-L386)发现已存内容改变时抛出 `SnapshotIntegrityError`。单独回放此用例，预期不采信受影响评分。快照在工作区旁，清理后无法从轨迹重建文件摘要。

## M02 工具调用与上下文管理

**现有实现**　[OpenAIRunner](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/runtime/runner.py#L56-L92) 逐轮请求模型。[SolarEvoEnv.step](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/runtime/env.py#L218-L262) 规范化消息，按顺序执行工具，在验证结束、回退、提交或预算耗尽时收束当前段。段内失败允许继续修复。

| 项目 | 代码中的数据与行为 |
| --- | --- |
| 输入信息 | 当前段的 system/user 提示、历史消息、工具定义、模型回复 `tool_calls[].{id,function.name,function.arguments}`，以及 `ToolContext` 中的文件、诊断、版本和预算。 |
| 依赖工具 | [五个原子工具](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/tools/schemas.py)分别读取诊断 `get_diagnosis`、按行读码 `read_code`、修改代码 `apply_patch`、验证训练 `verify_and_run`、回退或交付 `rollback_or_finish`。[build_code_outline](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/tools/code_outline.py#L15-L28) 用 Python AST 生成大纲，默认最多 4 个文件、900 字符。可通过 `compact_tool_history` 压缩发给模型的历史。 |
| 运行产物 | 单链 `segments[].messages` 或树 `nodes[].segment.messages` 保存规范化消息。解析工具消息 `content` 得 `ok`、`result`、`error`、`failure_tag`、`trajectory_budget`。段内另有 `fold_reason`。压缩请求时仍保留完整历史，轨迹中的 `compact_tool_history` 标记压缩已启用。 |

**自动化评估**　复用 [10.1 配对](#101-数据结构完整性)和 [10.2 计数](#102-工具调用有效性)。在同段内按工具、错误码、目标对象和操作意图合并未解决的连续重试。只在可确认同一故障时关联纠正路径或参数的后续操作。

| 评估输出 | 取数 | 自动计算与判定 |
| --- | --- | --- |
| `recovery_rate` 错误恢复率 | 日志 | 每类已恢复故障数 ÷ 该类故障数。读码或补丁须在同一目标上成功，读 a 失败后读无关 b 成功不计。`STALE_WORKSPACE` 允许纠正目标，或经回退后在同路径下一段验证请求版。`ALREADY_SCORED` 需在该段或紧邻后继试验完成新评分。每个故障最多恢复一次，无法确认关联时待核。 |
| `outline_accuracy` 大纲定位正确率 | 回放 | 以[已知行号的模型文件](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/tests/test_code_outline.py#L66-L99)为输入。在相同文件和字符上限下，`build_code_outline` 输出的路径、符号和行区间均正确且可由 `read_code` 读回的条目数 ÷ 预期条目数。额外条目单列。 |
| `context_reduction` 请求压缩率 | 回放 | 单链和 `rollout_tree` 按每次助手回复前的段内历史重建请求。在调用[压缩函数](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/runtime/runner.py#L13-L56)前后，用同一聊天模板与分词器计算输入长度。结果为 1 − 压缩后总 token 数 ÷ 原始总 token 数。缺分词器时仅输出字符缩减率 `char_reduction`。 |

**漏斗模式**　[候选提议阶段](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/tree/runner.py#L384-L410)可能在 L2 前将一次模型回复拆成多条助手消息，未入选的挂起调用也可能没有落盘。此模式需在 [_ask](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/tree/runner.py#L439-L447) 处补采真实请求边界和压缩前后长度，缺失时压缩率待核。M10 仍按已落盘的消息计数。

**评估输出**　按错误类型保留首次出现时的 `tool`、`error_code`、`first_error_at`、`recovered_at`。记录 `raw_length`、`sent_length`、`length_unit`。缺少聊天模板或分词器时只比较同一序列化方式的字符数。日志大小不能折算实际 API 费用。

**回归用例**　[同轮六个调用](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/tests/test_adversarial_protocol.py#L108-L116)前三个成功，后三个为 `SKIPPED_AFTER_FOLD`，只训练一次。压缩回放保留最近两次成功读码全文，后续 L1 通过后才缩短早期失败信息。原始消息数组须与回放前逐项相同。

## M03 光伏诊断与输入探针

**现有实现**　[build_diagnosis](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/diagnose/pv_diagnose.py#L100-L216) 按容量归一化，计算白天误差、偏差、天气切片及爬坡时移。基线诊断随基线缓存，候选经 `make_l2_diagnosis_callback` 更新诊断。启用 [run_sensitivity_probe](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/diagnose/sensitivity_probe.py) 时，在基线上逐项扰动输入、重复前向推理。

| 项目 | 代码中的数据与行为 |
| --- | --- |
| 输入信息 | 预测表必需列为 `station`、`timestamp_win`、`cap`、`observe_power_future`、`observe_power_predict`。气象协变量按站点和发报时间关联。四榜成绩和参考版本用于对比。探针另需 `enable_sensitivity_probe=true`、基线检查点、验证批次和扰动配置。 |
| 依赖工具 | NumPy、pandas 计算统计量，PyArrow 读取 Parquet。探针通过 PyTorch 和目标模型做推理。`get_diagnosis(exp_id, section)` 读取已生成的诊断分区。 |
| 运行产物 | 候选诊断保存在 `ctx.diagnoses[exp_id]`，含 `summary.regime_breakdown` 等分区。基线探针位于 `baseline.extras["probe"]`，包含 `inputs[].name/status/drop`。诊断回调不会默认把每个候选的完整结果另存为文件。 |

**自动化评估**　在诊断回调处按任务、版本及树节点保存结果、预测表来源与回调状态。用 M10 的新评分集合做覆盖率分母。多种子时预测表来自首个种子，四榜可为跨种子均值，两类证据分别记录。诊断的 `compare` 取最近有诊断的祖先，M04 计算切片收益时另找最近已评分祖先。`drop` 为扰动后减原始白天 nRMSE，单位为百分点。

| 评估输出 | 取数 | 自动计算与判定 |
| --- | --- | --- |
| `diagnosis_accuracy` 诊断正确率 | 回放 | 满足全部预期字段的用例数 ÷ 诊断用例数。[恒定偏差用例](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/tests/test_pv_diagnose.py#L123-L130)在归一化真值上加 0.05，预期 `overall.bias_pct` 与 `overall.nrmse_pct` 均为 5。[爬坡时移用例](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/tests/test_pv_diagnose.py#L179-L188)延迟 2 步，预期 `cloudy_ramp.ramp_lag_steps=2`。 |
| `probe_accuracy` 输入识别率 | 回放 | `inputs[].status` 与[受控输入标签](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/tests/test_sensitivity_probe.py)一致的特征数 ÷ 已标注特征数。区分 used、unused、harmful、not_read 和 not_measurable，核对可测项 `drop` 的方向。 |
| `diagnosis_coverage` 诊断覆盖率 | 补采 | 产生有限数值 `summary.regime_breakdown.overall.nrmse_pct` 的新评分候选数 ÷ 启用诊断的新评分候选数。读取诊断回调后的 `ctx.diagnoses[exp_id]` 或保存的诊断结果。未保存结果时仅凭工具调用次数无法判定。 |

**评估输出**　逐候选记录 `diagnosis_state`、`overall_nrmse_pct`、`clear_nrmse_pct`、`ramp_nrmse_pct`。已启用且确定缺表或回调失败时计为未覆盖。无法确认是否执行回调时标待核。逐特征记录 `name`、`expected_status`、`actual_status`、`drop`。

**回归用例**　[受控输入](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/tests/test_sensitivity_probe.py#L92-L103)中，`ghi` 为 used 且 `drop > 3`，`temp` 为 unused 且 `drop = 0`，`wind` 为 not_read 且没有 `drop`。缺测值与零变化分开保存。

## M04 科研决策与改模

**现有实现**　[ResearchContext.__call__](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/autoresearch/research_context.py#L81-L127) 在开段时对当前诊断调用 `attribute`，按可改善上限排列症状。缺失代码区域标签时用文件差异、动作和假设推断。[collect_trials 与 build_ledger](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/autoresearch/roi_ledger.py#L66-L115) 合并同次修复，按最近有分的祖先计算边际收益，更新各区域的尝试历史。

| 项目 | 代码中的数据与行为 |
| --- | --- |
| 输入信息 | 当前 `ctx.current_exp_id`、实验谱系 `ctx.lineage`、诊断摘要、基线探针、已结束的段、剩余预算、噪声和策略版本。`dual_track` 渲染研究笔记，`base` 关闭该组笔记。 |
| 依赖工具 | 症状归因、区域分类、台账和提示渲染均为 Python 规则。Agent 读取提示后通过 `read_code` 和 `apply_patch` 实施修改。论文提示来自 M05。 |
| 运行产物 | 内存对象 `Finding` 含 `symptom`、`evidence`、`ceiling_pct`，`Trial` 含 `base_exp_id`、`regions`、`marginal_gain`、`slices`。`PromptContext` 将研究笔记和扩展谱系送入下一段。日志可见 `target_region`、`slice_effect` 和提示文本，未保存完整结构化台账。 |

**自动化评估**　独立症状标签核对排序，固定序列核对台账。失败尝试可计次数，无分不入收益序列，HPO 不占结构区域次数。[工具协议](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/tools/schemas.py)没有 `target_slice`，由评测用例或改动前事件声明目标天气，禁止从 `target_region` 或结果反推。

| 评估输出 | 取数 | 自动计算与判定 |
| --- | --- | --- |
| `symptom_hit_at_3` 归因命中率 | 标注 | 对有主症状标签的诊断样例运行 [attribute](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/autoresearch/attribution.py)。前三个 `Finding.symptom` 命中主症状的样例数 ÷ 有主症状样例数。无症状对照单列误报数。 |
| `ledger_accuracy` 台账正确率 | 回放 | 对[固定实验序列](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/tests/test_autoresearch.py)回放修复、失败、回退和调参。逐区域比较 `attempts`、`best_gain`、`last_gain`、`status`，四项全对的区域数 ÷ 已标注区域数。 |
| `target_slice_win` 目标切片改善率 | 补采 | 在同一切片上计算 `Δ = 候选 nRMSE − 最近已评分祖先 nRMSE`（百分点）。用未舍入差值判断 `Δ < −threshold_pp`，胜出次数 ÷ 目标和两端原值齐全的次数。缺目标或原值单列。[台账回放](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/autoresearch/roi_ledger.py#L153-L160)仍按 `round(Δ, 2)` 校验实现。 |

**评估输出**　保存每次 `symptoms_top3`、`regions`、`base_exp_id`、`target_slice`、`slice_delta_pp`、`threshold_pp`。切片名 `clear/ramp` 对应 `clear_sky/cloudy_ramp`。每个切片阈值取基线 `extras.noise` 中的同名值，默认按 `max(0.2, √2 × 基线跨种子样本标准差)` 计算，少于两项取 0.2 个百分点。综合增益阈值 `significance_delta` 独立使用。假设和决策质量复用 [10.3](#103-科研过程完整性)。

**回归用例**　[连续修改 loss_head](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/tests/test_autoresearch.py#L295-L304)，综合阈值 0.002，累计增益依次为 0.030 和 0.031。预期 `attempts=2`、`best_gain=0.030`、`last_gain=0.001`、`status=saturated`。

## M05 论文知识库与提示注入

**现有实现**　`build-paper-kb` 经 [build_kb](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/paper_rag/store.py#L48-L110) 增量更新文献和引用边，仅 `--prune` 删除本次来源不再包含的文献。`check-paper-kb` 检查库和症状覆盖。有 `papers.sqlite` 时 [PaSaHints.request](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/paper_rag/pasa.py#L58-L112) 按症状检索、沿引用扩展并轮流选取结果。普通 Markdown 卡片目录走 [select_cards](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/paper_rag/selector.py)。

| 项目 | 代码中的数据与行为 |
| --- | --- |
| 输入信息 | 文献 JSONL 或 Markdown、卡片、可选向量矩阵与 ID 表。在线实验读取 `paper_kb`、`paper_outcomes`、`split_group`，以及触发原因、症状、已展示文献和请求次数。 |
| 依赖工具 | SQLite FTS5、离线检索器、摘要生成器和 `OutcomeLedger`。默认规则路径可离线复测。评估另需固定索引快照、带相关 ID 集合的查询及写回前后的文件。 |
| 运行产物 | 建库写 `<out>/papers.sqlite`，标准输出含 `added`、`updated`、`unchanged`、`removed`、`edges`。段内保留用户提示块与 `external_hints_meta` 中的 `source`、`trigger`、`symptoms` 和 `items[].id`。符合写回条件时向库目录追加 `paper_outcomes.jsonl`。 |

**自动化评估**　按库版本分开测索引、检索和提示。每个查询清空历史再取前 K 个，K 不能超过实际返回上限，PaSa 默认每次最多返回 2 篇。以配置确定启用段，校验提示块与元数据。按真实请求计数另需记录请求事件。写回逐行比较新增记录，保留重复项。

| 评估输出 | 取数 | 自动计算与判定 |
| --- | --- | --- |
| `index_mismatches` 索引差异 | 回放 | 在[已知文献集](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/tests/test_paper_kb.py)上依次建库、增量更新、删除。比较预期与实际文献 ID、引用边及更新内容，分别统计缺失、多余和过期记录。 |
| `retrieval_hit_at_k` 检索命中率 | 标注 | 对每条独立查询重置检索历史。前 K 个返回 ID 至少命中一篇标注相关文献的查询数 ÷ 存在相关文献的查询数。空返回计未命中，无相关文献的查询单列误召回。 |
| `hint_coverage` 提示覆盖率 | 补采 | 原始用户提示含完整外部提示块且 `external_hints_meta.items` 非空的段数 ÷ 开启知识库的段数。按 source 和 trigger 拆分。旧提示可跨段沿用，覆盖段数不能当检索请求数。 |
| `credit_mismatches` 写回差异 | 补采 | 对允许写回、有提示、已评分且非 HPO 的实验，按[分摊规则](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/autoresearch/research_context.py#L160-L183)将噪声内边际收益置零，否则保留符号。取该版本首段有效提示元数据，按有 ID 的条目数均分并保留六位小数。逐项比对任务、实验、论文 ID 和收益，计缺写、错写及多写。 |

**评估输出**　每条查询保存 `query_id`、`k`、`returned_ids`、`relevant_ids`、`hit`，每次写回按 `episode_id`、`exp_id`、`paper_id`、`split_group` 对比 `delta_gain`。仅 PaSa 的 [write 模式](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/paper_rag/outcomes.py#L27-L46)且分组为 `held_in` 或 `train` 时允许写回。树将 `tree_id` 填入 `episode_id`，仅结算最佳路径。漏斗、普通卡片和禁写分组的新增行数应为 0。

**回归用例**　[两篇论文连续提示](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/tests/test_pasa_hints.py#L133-L157)，两次累计增益为 0.030 和 0.031，第二次边际收益在噪声内。预期共 4 行，首轮每篇 0.015，次轮每篇 0。切到 `dev` 后无新增记录。分摊值衡量提示关联的收益，知识库净效应另取开关对照的配对交付增益差。

## M06 L1 代码验证与修复

**现有实现**　[apply_patch](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/tools/atomic_tools.py#L194-L285) 校验路径及替换条件，写入后生成子版本与快照。[verify_and_run](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/tools/atomic_tools.py#L429-L505) 的 `l1` 模式先对本次修改的 Python 文件做 AST 解析，再调用已配置的模型契约检查。验证器正常返回后校验快照、恢复对应代码。环境按整段累计 L1 失败。

| 项目 | 代码中的数据与行为 |
| --- | --- |
| 输入信息 | `file_path`、`mode`、`hypothesis`、`action_type`、`replacement` 等补丁参数，当前文件内容和 `current_exp_id`。验证输入为目标 `exp_id`、`changed_files`、模型配置、契约 `ContractSpec` 与 `max_l1_retries`。 |
| 依赖工具 | Python `ast`、[make_l1_verifier](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/verifiers/l1_contract.py#L264-L293) 和 [L1 子进程](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/verifiers/_l1_worker.py)。子进程用 PyTorch 和受控输入检查模型加载、参数量、前向形状、损失与反向梯度。 |
| 运行产物 | 成功补丁回包有 `parent_exp_id`、`exp_id`、`file_path`、`diff_summary`。L1 成功回包含 `result.mode`、`exp_id`、`l1_passed`、`details`，失败保留 `error.code`、`failure_tag`。段内有 `fold_reason`。`diff_summary` 会截断，完整差异需保存前后文件。 |

**自动化评估**　以 M10 配对事件维护当前版。按成功补丁的父子版本连接验证，失败缺版本号时取请求指定版或当时工作区版。仅 `AST_SYNTAX_ERROR` 和 `L1_CONTRACT_FAILED` 计实际失败。`STALE_WORKSPACE` 和 `L1_RETRY_LIMIT_REACHED` 为状态拒绝。无法定位版本时保留请求并标待核。

| 评估输出 | 取数 | 自动计算与判定 |
| --- | --- | --- |
| `l1_false_accept` / `l1_false_reject` | 回放 | 在[已知正确和错误的模型用例](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/tests/test_verifiers_l1.py)上，分别计算错误模型被放行数 ÷ 错误模型数、正确模型被拒数 ÷ 正确模型数。语法、形状、损失和梯度异常分别统计。未加载契约验证器的运行只评语法。 |
| `code_pass_at_1` 首次通过率 | 日志 | 分母为发起过补丁请求的单链段或树节点数。分子要求首次真实 L1 检查前补丁写入均成功，且验证当时最新版本的首次 L1 满足 `ok=true`、`l1_passed=true`。可连续修改多个文件。此前补丁被拒、未验证或修复后才通过均不计首次通过。 |
| `repair_rate` 修复率 | 日志 | 首次真实 L1 失败后，同段有修复补丁且后继新版本通过 L1 的段或节点数 ÷ 首次真实 L1 失败的段或节点数。回退重做、确认仅还原原内容不算修复。 |

**评估输出**　记录首次补丁是否受理、首次真实验证结果、失败和修复版本、动作位置，供 M10 定级和 M11 检查监督权重。只还原原内容标 `revert_only`，缺文件摘要时注明内容未核。`NO_OP_PATCH` 保留请求，不产生新版本。

**回归用例**　[两次重试的失败序列](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/tests/test_runtime_env.py#L132-L147)中，初检及两次修复都失败，预期第三次失败后 `fold_reason=l1_exhausted`，段记录 `exp_3` 和起始版 `exp_0`。该试验首次通过和修复成功均为 0。 另一用例首段失败，次段连续两次成功写入后首验通过，首次通过率应为 1/2。

## M07 L2 短训与超参数搜索

**现有实现**　[run_l2_proxy](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/verifiers/l2_proxy_runner.py#L260-L315) 在当前版本单独启动一次训练。[compute_gain](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/verifiers/l2_proxy_runner.py#L317-L347) 比较候选与基线，[L2Evaluator.settle](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/verifiers/l2_proxy_runner.py#L459-L526) 决定是否追加种子。`l2_hpo` 由 [L2HpoTuner](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/verifiers/l2_hpo_runner.py#L140-L206) 在父版上搜索，成功后将最优配置作为新子版返回。

| 项目 | 代码中的数据与行为 |
| --- | --- |
| 输入信息 | 已通过 L1 的当前版、训练与验证数据、`L2ProxyConfig` 中的榜单权重、退化规则、预算、种子及基线成绩。`max_steps` 优先于 `epochs`。HPO 另取 `hpo_space`、`hpo_n_trials`、`hpo_trial_cost` 和超时。 |
| 依赖工具 | [训练子进程](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/verifiers/_l2_worker.py) 调用目标仓库训练流程。训练依赖 PyTorch 等目标项目环境。HPO 可用 Optuna，未安装时可走内置采样。当前[进程管理](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/verifiers/l2_proxy_runner.py#L224-L257)使用 `os.waitid`，不提供该接口的 macOS 环境运行短训或探针时需适配。仓库模拟实验有[兼容脚本](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/experiments/m6_mock_audit_round1/run_episode_macos_shim.py)。 |
| 运行产物 | 每次训练默认在工作区 `.solarevo_l2/<运行目录>/` 生成 `request.json`、`train.log`，正常返回时有 `result.json`。工具回包含 `metrics`、`delta_gain` 与适用的退化字段，段可含 `seed_scores`、`confirmed_multi_seed`、`trial_kind`。HPO 成功回包另含 `parent_exp_id`、`gain_over_parent`、`hpo_best_params`、`hpo_trials_used`。 |

**自动化评估**　先按 [10.4](#104-实验结果可信度) 提取逐次新评分。在清理前保存实际生效配置、首轮结果、`gain_to_beat`、追加事件及分种子四榜成绩。各榜均以高分为优。先对实际参评种子逐榜求均值，再算相对变化，任一种子缺某榜则该榜均值为空。同种子基线不全时，按[基线选择规则](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/verifiers/l2_proxy_runner.py#L459-L465)回退到默认基线并注明。`seed_scores` 是逐种子相对增益，无法还原四榜原始成绩。

| 评估输出 | 取数 | 自动计算与判定 |
| --- | --- | --- |
| `gain_mismatches` 评分差异 | 补采 | 按生效配置和基线重算各榜相对变化 `(候选分 − 基线分) / max(abs(基线分), 1e-6)`。对双方有分的榜按权重归一化求和。基线有分但候选缺分，或单榜低于 `regression_threshold`，触发保护。`flag` 保留总分，`cap` 将正增益置零。与回包增益和保护标记比对，统计不一致数。 |
| `confirmation_rate` 多种子确认率 | 补采 | 已确认数 ÷ 实际触发追加的候选数。依据首轮结果和追加事件还原触发集合，包含追加失败项。另报应触发却未执行数及证据不足数。 |
| `confirmation_missed` 漏验数 | 补采 | 要求多种子、首轮增益严格超过门槛、无退化且明确未启动追加验证的候选数。证据不全不直接判漏验。 |
| `hpo_gain` 调参净增益 | 日志 | 每次成功搜索计算 HPO 子版 `delta_gain` 减父版 `delta_gain`，核对回包 `gain_over_parent`。`exp_0` 曾单独评分时减实测值，无评分时减 0。按搜索取均值，失败搜索另计。区分搜索次数和内部参数尝试次数。 |

**确认状态**　M07、M10 和 M11 共用[追加种子判定](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/verifiers/l2_proxy_runner.py#L467-L526)。期望集合取生效配置，从 `seed` 起连续 `confirm_seeds` 个。将 `seed_scores` 的 JSON 键还原为整数，逐项核对有限值。保存首轮增益、`gain_to_beat`、实际种子、保护标志与工具回包中的 `confirmation_error`。未配置追加时按单种子记录，缺生效配置不能推断未开启。

| `confirmation_state` | 判定顺序与依据 |
| --- | --- |
| `error` | 有追加错误或失败事件。即使保留正分且 `failure_tag` 为空，仍不得认定确认成功。 |
| `disabled` / `not_triggered` | 未开启多种子，或已开启但首轮未严格越过 `gain_to_beat` 或触发保护。 |
| `confirmed` / `refuted` | 已追加且种子齐全。`confirmed_multi_seed=true`、最终仍越过门槛且无退化为确认。完成验证但未通过为未确认。 |
| `unknown` | 无法区分未触发、缺记录或未完成。单凭 `false` 或缺失字段无法判断原因。字段明确矛盾时另报冲突。 |

**评分对账**　输出 `expected_gain`、`observed_gain`、`regressed_boards`、`lost_metrics`、`gain_over_parent`。无正权重可比榜时标不可比。默认退化线为 −0.01，增益核对绝对容差 `1e-6`。训练失败仍可能计费，`STALE_WORKSPACE` 和 `ALREADY_SCORED` 在计费前返回。

[reward_telemetry](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/tools/telemetry.py) 在路径归因时固定以 `exp_0` 增益 0 为起点，沿最佳有效路径汇总 `delta_arch` 与 `delta_hpo`。两者之和应与该路径终点增益一致，允许绝对误差 `1e-6`。若 Agent 显式交付其他版本，交付收益按实际交付版重取。

**回归用例**　[改模后调参](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/tests/test_multi_seed_hpo.py#L380-L405)得到结构增益 0.02、调参增益 0.03，交付 `exp_3`。预期 `n_l2_runs=2`、`n_hpo_runs=1`、`hpo_trials_total=2`，路径增益为 0.05。

**超时回归**　用固定时钟分别覆盖[搜索总时限](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/verifiers/l2_hpo_runner.py#L170-L185)和[单次训练超时](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/verifiers/l2_hpo_runner.py#L236-L260)。首次检查剩余时间 ≤ 0 时应无训练请求。若尚有时间且首个参数可用，首个训练请求发出后超时、总时限也耗尽时应有 1 个请求。两例均可返回 `L2_HPO_FAILED`，依据请求与超时事件区分，缺事件时不靠报错文本猜测。

## M08 树搜索与候选筛选

**现有实现**　`run-tree` 调用 `run_tree`，由 [_Tree._grow](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/tree/runner.py#L277-L304) 逐层展开。`rollout_tree` 从同一父节点分叉，各自执行一次试验。`inference_funnel` 在将要训练时暂停，[_pick_candidates](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/tree/runner.py#L493-L544) 去重并选择部分候选验证。每层再选下一层的父节点，独立维护全树最佳交付版。

| 项目 | 代码中的数据与行为 |
| --- | --- |
| 输入信息 | [TreeSearchConfig](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/tree/config.py) 包含 `episode`、`tree_id`、`mode`、`max_depth`、`max_total_l2_runs` 等。多分支模式取 `branch_factor`、`beam_width`，漏斗模式取 `candidate_patches`、`eval_top_k`。另需分支并发及 GPU 配置。 |
| 依赖工具 | 每个分支复用 M02 环境与 M06–M07 验证器。[训练配额控制](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/tree/runner.py#L95-L133)共享 L2 和 HPO 次数。工作区和上下文分叉后独立变更。 |
| 运行产物 | 默认写 `tree_trace.jsonl`，可由 `--tree-out` 覆盖。[TreeRecord](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/tree/schema.py#L14-L87) 含 `best_node_id`、`best_exp_id`、`best_delta_gain`、`total_l2_runs`、`total_hpo_runs`、`nodes[]`。节点记录父子关系、初始提示摘要、段和评分。摘要另含 `failed_branches`、`tree_path`。开启保留时尝试写 `<tree_id>/artifacts/exp_<base_model>`。 |

**自动化评估**　沿用 M10 的节点与父链索引。同胞组按 `sibling_group_id` 划分，以 [prompt_sha256](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/runtime/messages.py#L49-L54) 对最初两条消息的角色和正文重算摘要。分别比较候选提交、实际入训、产生评分、被选扩展及最终交付五个集合。未入选请求可能尚未写入段，没有筛选前候选快照时，只报观测到的集合。

| 评估输出 | 取数 | 自动计算与判定 |
| --- | --- | --- |
| `tree_errors` 结构异常 | 日志 | 沿用 [10.1 数据结构完整性](#101-数据结构完整性) 的树结构错误。对同父同轮的 rollout 分支比较初始 system/user 原文和重算的 `prompt_sha256`。逐类报告异常数，缺失提示单列。 |
| `distinct_scored` 不同候选数 | 补采 | 在同一棵树内对 M10 新评分按代码及生效配置摘要去重。与 10.5 共用摘要，10.5 另限定同父版。摘要不全时单列缺失数，不用 `exp_id` 代替。 |
| `selection_mismatches` 筛选差异 | 回放 | 在[固定候选集](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/tests/test_tree_runner.py)回放筛选。两种模式都排除继承重测和与父版代码摘要相同的非 HPO 候选。漏斗按代码摘要和调参空间去重，核对区域与动作多样性、`eval_top_k` 和入训集合。多分支模式排除未通过 L1、触发单榜退化保护或被标记为噪声的分支，再核对有效收益、`expand_on_no_gain`、区域多样性及 `beam_width` 下的扩展集合。 |
| `budget_violations` 超预算次数 | 日志 | 统计 `total_l2_runs + total_hpo_runs > max_total_l2_runs` 的树数。上限取生效配置，默认 10。一次 HPO 占一个树配额，单链 `hpo_trial_cost` 不参与。缺上限依据待核。 |

**评估输出**　记录提案、开训、评分、扩展及交付节点 ID 和 `failed_branches`。[配额在等待 GPU 前占用](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/tree/runner.py#L110-L119)，另有训练事件时核对已占配额、实际开训、成功评分和排队取消。两份配额只开训一次不自动判超支。`not_selected` 无实测分，误淘汰率需独立验证。

**回归用例**　[两层、每层四个分支](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/tests/test_tree_runner.py#L166-L197)共 8 个节点，首层只扩展 `n_1_1`。预期 `total_l2_runs=7`，最佳 `n_2_1` 的累计增益 0.05、边际增益 0.03。[工作区版本不匹配](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/tests/test_adversarial_state.py#L63-L70)时，工具拒绝，训练次数和消耗的试验数均为 0。

## M09 短训校准与完整复验

**现有实现**　`calibrate-l2` 调用 [calibrate 和 build_report](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/verifiers/l2_calibration.py#L242-L365)，让同一组候选在多档 L2 预算和一档 L3 预算下运行。`verify-l3` 调用 [verify_l3](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/verifiers/l3_filter.py#L143-L233)，筛选单链交付版，以完整预算复训并作逐任务判定。

| 项目 | 代码中的数据与行为 |
| --- | --- |
| 输入信息 | 校准读取 `--config` 中的 `base_model`、`station_id`、`candidates`、`l2_budgets`、`l3_budget`、`seed` 及数据目录。复验读取 `--trace`、站点到训练与验证数据的映射、`--artifacts-root` 下的 `<episode_id>/artifacts/exp_<base_model>`、噪声和种子配置。 |
| 依赖工具 | 复用目标训练流程、基线缓存、M07 算分和工作区校验。完整复验依赖 M01 保留的交付代码。当前 `verify-l3` 直接处理单链，树任务另需匹配同一交付节点的独立复训证据。 |
| 运行产物 | 校准目录 `<out>/<base_model>/` 下，`runs.jsonl` 记录 `candidate_id`、`budget_name`、`seed`、`fingerprint`、`ok`、`metrics`、`duration_s`，`report.json` 含 `l2_budgets`、`thresholds`、`recommended_budget`。复验向 `--out` 追加 JSONL，含 `episode_id`、`best_exp_id`、`fingerprint`、`verdict`，按结果附 `l3_seed_metrics`、`l3_delta_gain`、`failure_kind` 等。 |

**自动化评估**　校准按候选、预算和当前指纹取有效结果，按档复算排名。复验先从全部符合条件的交付版生成分母，再关联判定。`missing_artifact` 和 `baseline_failed` 仅在命令摘要的 `skipped` 中计数，跳过的任务不追加判定。逐任务 `skip_reason` 由调度事件或文件核验补齐，无法定位则待核。

| 评估输出 | 取数 | 自动计算与判定 |
| --- | --- | --- |
| `spearman_rho` 排名相关性 | 复训 | 按预算取 L2、L3 均有结果的候选交集，含基线。各自相对同档基线计算增益，平局取平均秩，再求两组秩的 Pearson 相关系数。任一侧无区分度则无定义。 |
| `pairwise_agreement_outside_noise` 排序一致率 | 复训 | 只取 L3 增益差绝对值大于 `noise_delta` 的候选对。两档严格同序的对数 ÷ 可比对数，L2 平局算不一致。与相关性、共同候选数、可比对数一起核对报告 `thresholds`。 |
| `top1_regret` 选优损失 | 复训 | 最高 L3 增益减去 L2 第一名对应的 L3 增益。L2 并列时按基线在前、其余候选按配置顺序取首个。另核对 `recommended_budget` 是否为满足四项阈值且平均耗时最短的档位，无合格档时应为空。 |
| `l3_confirmation` / `l3_coverage` / `l3_yield` | 复训 | N 为非原版且 L2 增益严格大于 `max(noise_delta, significance_delta)` 的应复验任务数。`flag` 保留正分时仍按此判断。按 `episode_id + best_exp_id + fingerprint` 取本次末次匹配判定。C 为 confirmed 数，P 为 proxy_overfit 数。依次输出 C/(C+P)、(C+P)/N、C/N。失败、跳过、缺失仍在 N 中。 |

**评估输出**　按预算记录 `common_candidates`、`comparable_pairs`、`mean_duration_s`、`rejected_because`。默认合格条件为相关系数 ≥ 0.75、排序一致率 ≥ 0.85、共同候选 ≥ 6、可比对 ≥ 10。采用实际配置覆盖值。只有基线时不能给出可靠排名。计划和报告的同名预算若轮数、步数、超时或覆盖参数不一致，推荐结果留空。

**复验门槛核对**　按[独立噪声种子计划](EVIDENCE.md)复算各基线相对首颗基线的增益。噪声取 `max(0.002, √2 × 增益样本标准差)`。缺少计划内基线时严格胜出待核。同版本、同指纹的已完成判定互相矛盾时隔离，失败重试与一致重跑按最后一条匹配结果核对。

每个应复验任务记录 `l2_threshold`、`l3_threshold`、`l3_verdict`、`seeds_used`、`skip_reason`。L3 增益严格超过 `max(noise_delta, L3 基线噪声)` 且未触发退化保护时为 confirmed，否则为 proxy_overfit。训练失败记 failed，未满足 L2 显著条件记 neutral。只有[临界结果](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/verifiers/l3_filter.py#L354-L379)按配置补种子，confirmed 本身无法证明多种子确认。

**回归用例**　7 个共同候选、21 个可比对，预期相关系数和一致率均为 1，选优损失 0，选中 `ep3`。六条复验中 confirmed 1、proxy_overfit 2、neutral 2、failed 1，三个比例依次为 1/3、3/4、1/4。若 10 项应复验中只确认 1 项、失败 9 项，结果为 100%、10%、10%。

## M10 原始轨迹数据质量评估

**现有实现**　[episode_record](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/runtime/env.py#L285-L303) 汇总单链段和交付信息，[TreeRecord.to_dict](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/tree/schema.py#L14-L87) 汇总整棵树。[TraceLogger.write](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/runtime/trace_logger.py#L24-L44) 删除空值字段后按行追加。检测对象是导出前的记录，一条单链或整棵树各计一个任务。检测过程只读，不依赖 SFT、DPO 或学生模型。

| 项目 | 代码中的数据与行为 |
| --- | --- |
| 输入信息 | 单链 `trace.jsonl`、树 `tree_trace.jsonl`。清单、摘要、网关事件、数据划分、代码与配置快照、独立标签和 L3 结果按需关联。 |
| 依赖工具 | SolarEvo 用 `TraceLogger` 写入原始记录。评估器用 Python 标准库逐行解析 JSONL，按任务 ID、段或节点和调用 ID 对账。 |
| 运行产物 | 单链日志每行含一个任务的 `segments`，树日志每行含一棵树的 `nodes`。两类日志均保留原始消息与交付信息。质检结果见[评估器输出](#评估器输出)。 |

**自动化评估**　按[记录关联](#记录关联)建立索引。先完成 10.1–10.2，再按 10.4 还原评分及交付，供 10.3 和 10.5 使用，最后执行 10.6。任务级状态与事件级检查分开，原记录始终保留。

| 记录 | 关联及去重 | 下游复用 |
| --- | --- | --- |
| 任务 | 同批按运行类型和运行 ID 分组。保留路径与从 1 开始的物理行号。重复组整组隔离，不用末行覆盖。 | M01 完成率、M09 复验、M10 分级 |
| 段或节点 | 单链用 `episode_id + trial_index`。树用 `tree_id + node_id`，沿 `parent_node_id` 回溯到虚拟根，兄弟节点允许同名 `exp_id`。共享祖先按原节点只计一次。 | M06 修复、M07 收益、M08 搜索、M11 样本 |
| 调用 | 段或节点内按助手消息序号、调用序号定位。解析 `function.arguments` 和工具消息 `content`，提取 `ok`、`result`、`error.code`、`failure_tag` 与预算。 | M02 恢复、M06 验证、M10 评分和决策、M11 监督轮 |

### 10.1 数据结构完整性

| 评估输出 | 取数 | 自动计算与判定 |
| --- | --- | --- |
| `record_valid` 记录合格率 | 日志 | 结构合格行数 ÷ 非空行数。每行须为 JSON 对象，`trace_schema_version` 取 `solarevo-trace/1` 或 `solarevo-tree/1`，任务 ID 非空且唯一。单链 `segments` 段号从 1 连续递增。树 `nodes` 节点 ID 唯一，父链无环，深度按层加 1，最佳节点存在或为虚拟根。 |
| `task_coverage` 采集覆盖率 | 补采 | 能唯一匹配合格记录的登记任务数 ÷ 登记任务数。按任务清单左连接，分别输出缺失、重复、未登记任务数。无清单时返回空值，不能由日志自行推算缺任务数。 |
| `pairing_rate` 调用配对率 | 日志 | 同轮 ID 唯一、紧随该助手消息的工具消息中恰有一个同 ID 且 `ok` 为布尔值的可解析回包的请求数 ÷ 全部已落盘请求数。到下一条非工具消息即关闭匹配窗口。缺包、重号、坏包或重复回包均不配对，无请求的回包计 `orphan_replies`。跨轮可复用 ID。 |

**结构边界**　非空段须有 `fold_reason`，消息以 system、user 开始。工具调用轮允许正文为空，结束段可无 `exp_id`。中断可留下空段集。树的节点结构与段内容分开核验。已确认断链、环或同节点多义时，隔离整项并保留错误路径。坏行不能定位任务时只隔离该行。

| 特殊情况 | 处理 |
| --- | --- |
| 节点带 `error`、预算截断或 `fold_reason=not_selected` | 分列创建或执行失败、截断、未入选，核对 `failed_branches`。保留已实际发生的调用，不为未执行动作补失败。 |
| [漏斗候选](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/tree/runner.py#L459-L481)无 `segment` 也无 `error` | 有筛选事件时识别挂起后未执行，缺证据记 `UNKNOWN_BRANCH`。该节点无可计调用，不据此判整棵树损坏。 |
| [规范化](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/runtime/messages.py#L87-L141)重写了请求 ID 或省略调用 | 只能报告落盘协议质量。原始响应、网关 `finish_reason`、超时或截断另取事件。服务中断、训练失败和 Agent 无动作分别归类。 |

**数据隔离（补采）**　按任务核对 `station_id`、`split_group`、数据版本、站点映射和训练/验证样本时间窗。按[时间端点和来源字段](INPUTS.md)核对预测区间及天气可用时刻。确认越界报 `DATA_LEAK`，单边缺失、不可比或相等端点的开闭语义不明时记待核。冻结文件和快照检查复用 M01。A 级所用的外部完整性声明需提供核验记录位置。

### 10.2 工具调用有效性

| 评估输出 | 取数 | 自动计算与判定 |
| --- | --- | --- |
| `tool_success` 有效工具调用率 | 日志 | 唯一配对且 `ok=true` 的请求数 ÷ 全部请求数。按工具名和验证模式分组。失败、跳过、未配对均保留在分母。 |
| `no_call_rate` 无调用轮占比 | 日志 | `tool_calls` 为空或缺省的助手消息数 ÷ 全部助手消息数。系统、用户和工具消息均不计入。 |
| `format_error_rate` 格式拒绝率 | 日志 | `ok=false` 且 `failure_tag=FORMAT_ERR` 的已配对请求数，扣除 [SKIPPED_AFTER_FOLD](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/runtime/env.py#L322-L340) 后除以全部请求数。按 `error.code` 细分参数、路径、`NO_OP_PATCH`、`STALE_WORKSPACE` 等原因。L1 实际验证失败单列。 |

**计数校验**　结构可读且唯一的任务进入调用统计。每个请求依次归入未配对、跳过、成功、格式拒绝、其他失败之一，五类之和等于请求数。孤立回包单列。`SKIPPED_AFTER_FOLD` 虽带 `FORMAT_ERR` 仍只算跳过。恢复成功不改写历史，恢复率由 M02 计算。

### 10.3 科研过程完整性

每个发起过 `apply_patch` 的段或节点计一次改模尝试，连续写入和同段修复合并。保留各动作的版本和顺序。纯 HPO 与无改模任务另列。只沿同一条连续路径连接以下证据。

| 环节 | 自动识别 | 不能推出的结论 |
| --- | --- | --- |
| 诊断 | 在修改前解析[段首提示](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/runtime/env.py#L445-L471)中的原版诊断，或匹配可见版本的 `get_diagnosis` 成功回包。记录诊断来源、版本与位置。 | 每段重复的原版诊断只说明信息可见。声称根据上次结果调整时，还需定位上一候选的可见成绩或诊断。 |
| 假设与修改 | 成功写入前有非空 `hypothesis`，关联文件、父子版本和实际差异。只有计划、请求被拒或 `NO_OP_PATCH` 不计写入。 | `target_region` 可能来自假设本身。只改注释、空白或回写原内容标疑似无实质改动，语义匹配需独立标签。 |
| 验证 | 该次改模产生的版本有 10.4 可追溯的新评分。修复后必须是新版本通过 L1。 | 旧版 L1、其他分支得分、HPO 子版得分均不能替代改模验证。 |
| 决策 | 结果可见后的下一次 Agent 试验中，`rollback_or_finish` 成功且含非空 `summary`，或基于该结果提出新假设并成功写入。定位目标、理由及后继段。 | 调度器选优、自动回退和分支截断不算决策。理由是否支持结果交由标注。 |

**决策机会**　单链看后续段，树看直接子节点，须存在能看到该结果的实际助手轮。零剩余训练预算仍可能提交。终叶、未展开、日志证实未获执行机会者记 `no_opportunity`，证据残缺记 `unknown`。同一评分有多个后继时，至少一条连续路径满足即可计一次。任务定级只沿交付路径取证。

| 评估输出 | 取数 | 自动计算与判定 |
| --- | --- | --- |
| `evidence_complete` 科研证据齐全率 | 日志 | 四环节按序齐全且评分来源可核的改模尝试数 ÷ 发起过改模的段或节点数。保留无决策机会项，按缺失环节分组。 |
| `decision_rate` 有机会时的决策率 | 日志 | 有决策机会且观察到后续决策的已评分改模数 ÷ 有决策机会的已评分改模数。无机会、机会未知分别计数。 |
| `nontrivial_arch_rate` 结构变化率 | 补采 | 排除纯 HPO。对成功写入的改模试验，逐文件比较起点与最终候选的 Python AST（忽略位置、注释和格式）。至少一个语法树发生变化的试验数 ÷ 有完整可比快照的改模试验数。缺快照、解析失败或非 Python 改动单列。此项只筛查表面修改。 |
| `arch_positive_rate` 改模改善率 | 日志 | 改模边际收益严格超过 `significance_delta` 且未触发退化的次数 ÷ 有可信边际分和退化判定的新改模评分次数。排除 HPO、原版、重测。按 M07 的确认状态分组，未验证的改善仅作观测。 |
| `hypothesis_match` 假设与修改一致率 | 标注 | 对象和机制均与假设相符的改模数 ÷ 独立标注已判定的抽检改模数。对照含仅改注释、无关修改。 |
| `research_closure` 科研闭环完整率 | 标注 | 至少一条路径证据齐全、假设匹配且决策理由符合结果的任务数 ÷ 已判定的抽检任务数。合理回退可通过，纯调参不能通过。另报计划数、已判数和待核数。 |

两项语义标注的辅助评审设计见 [LLM-as-a-Judge 方案](LLM_JUDGE.md)。当前版本仍读取独立标签，不发起模型请求。方案中的模型候选与正式标签分开保存。

### 10.4 实验结果可信度

**版本索引**　以成功 `apply_patch` 回包的 `parent_exp_id → exp_id` 建直接父链。段级父版通常是段起点，树节点父版是父分支版本。连续写入、修复时三者可不同。回退以 `result.restored_exp_id` 更新当前版，允许后续段验证此前写入的同一版本。树只继承祖先快照，禁止按全树 `exp_id` 查找。

| 步骤 | 计算规则 | 异常处理 |
| --- | --- | --- |
| 从调用找评分 | `verify_and_run` 请求和成功回包 `result.mode` 同为 `l2` 或 `l2_hpo`，回包 `exp_id`、有限 `delta_gain` 和 `fold_reason=l2_result` 的段一致。树再核对节点。L2 的请求版对应 `result.exp_id`，HPO 的请求版对应 `result.parent_exp_id`，返回子版须为新 ID。 | 训练失败也可能产生 `l2_result`，不能只看段名。`ALREADY_SCORED`、`STALE_WORKSPACE` 与失败回包不产生新分。 |
| 从评分反查来源 | 遍历段和节点的每个评分声明，合并同一试验对同一成绩的重复表达。按事件顺序定位同路径、同版本的成功评分。改模须找到写入链及最终版本成功 L1。HPO 核对已过 L1 的父版、非原版父版的既有评分、新子版及回包父子 ID。 | `exp_0` 初始化已过 L1，[HPO 子版继承父版验证](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/tools/atomic_tools.py#L354-L426)，不要求独立补丁。缺写入、L1 或回包报 `SCORE_SOURCE_MISSING`，待核。失败 HPO 生成子版本号也不等于评分成功。 |
| 分离新分和引用 | 原版、继承或 `is_retest`、提交和摘要中的分数均按来源核对，不重复计新分。树新评分还要求 `marginal_gain` 有限，等于节点分减父分，根起点为 0。单链边际收益等于当前增益减最近已评分祖先增益，路径起点为 0。 | 既有评分可被重复引用。只有同一事件字段明确矛盾，或已证实该新版本仅评分失败却保留分数且无合法来源，才报 `SCORE_CONFLICT`。不能由一次失败推翻此前有效分数。 |

**新评分**　指请求、回包、段和适用的节点匹配，且属于非原版、非继承、非重测的新候选评分。零分和负分也计数。反查结果用 `source_status` 标记，通过为 `pass`，冲突为 `fail`，证据缺失为 `pending`。仅通过项可用于可信收益、B 级探索和训练正例。

| 评估输出 | 取数 | 自动计算与判定 |
| --- | --- | --- |
| `effective_experiment` 有效实验率 | 日志 | 至少一次新评分的任务数 ÷ 登记任务数。整树最多一次，只有 HPO 新评分的任务另列。无清单时分母取观测到的唯一任务数。 |
| `score_consistency` 评分记录一致率 | 日志 | 请求、回包、段和适用节点一致的成功评分数 ÷ 已配对且成功的 L2/HPO 评分回包数。含原版。缺字段不计一致。 |
| `score_traceability` 新评分来源可核率 | 日志 | 反查通过的新评分声明数 ÷ 所有声称产生新评分的试验数。取成功回包、段与节点的新评分声明并集，包含无匹配请求的孤立分数，按试验去重。另列缺证据和冲突数。 |
| `delivery_traceable` 交付可追溯率 | 日志 | 交付标识与同路径有效评分可核对的非原版任务数 ÷ 声明交付非原版的任务数。原版交付另查选优原因。 |

**交付核验**　单链以最后一次成功 `finish` 的 `result.best_exp_id` 为准，核对请求 `target_exp_id`。无显式交付才按[有效候选](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/tools/context.py#L257-L268)选最高分，要求增益严格超过阈值且 `confirmed_multi_seed` 不为 false。自动交回原版却存在可交付版本时报 `BEST_MISMATCH`，明确保守提交原版记录理由。原版交付记 0，原版单独实测值另存。

树按[有效分支](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/tree/runner.py#L492-L518)核对最高有效累计增益，无有效分支时取虚拟根。平分时沿用运行器先选中的节点。比对 `best_node_id + best_exp_id + best_delta_gain`，允许最佳为非叶节点。版本相同也须匹配分支。阈值优先取生效配置或回包 `significance_threshold`，只有舍入值且会改变结论时待核。产物比对、交付路径归因、完整复验分别复用 M01、M07、M09。

### 10.5 轨迹冗余与多样性

| 评估输出 | 取数 | 自动计算与判定 |
| --- | --- | --- |
| `repeated_call_rate` 重复请求率 | 日志 | 同一段内按工作区状态、工具名和键排序后的参数 JSON 分组。补丁生效、回退或评分后切换状态。每组超出首条的次数之和 ÷ 参数可解析且已配对的非跳过请求数。压缩后重读单列，不据此判低质。 |
| `duplicate_candidate_rate` 重复候选率 | 补采 | 同任务同父版内，按实际代码与生效配置摘要分组。各组超出首条的候选数之和 ÷ 摘要齐全的新评分候选数。缺摘要时另报缺失数。相同补丁序列仅标疑似重复，拦截重测不计重复训练。 |
| `path_diversity` 探索路径多样性 | 日志 | 对同一棵树中完成新评分的叶节点，从根到叶依次提取 节点 `segment` 内的 `trial_kind`、`action_type`、`target_region` 组成序列。不同序列数 ÷ 可比较路径数。HPO 记为单独的 `hpo` 动作，缺标签、未入选及截断路径单列。少于两条可比路径返回空值。 |

### 10.6 优质轨迹判定与分级

按下表从上到下取第一个满足的等级，每个任务只记一次。另记 `has_l1_repair`、`hpo_only`、`pending_checks` 和证据位置。复用 M06 的修复判定，其他分支的修复只影响标签，不覆盖已取得的探索结果。

| 顺序 | 等级 | 自动判定条件 |
| --- | --- | --- |
| 1 | E 异常隔离 | 确认任务 ID 冲突、谱系断裂、分数矛盾、交付错版、跨组泄漏、冻结文件或快照被篡改。保留证据，不允许该任务进入训练。 |
| 2 | `pending` 未定级 | 登记任务缺失，或关键记录缺失、运行中断等足以改变后续判级，无法判断是否有可信探索、修复或执行机会。仅缺高等级所需的标注或复验不在此列。 |
| 3 | A 已复验的优质轨迹 | 同一交付路径有经独立核实的改模闭环，交付路径改模净增益 `delta_arch > significance_delta`，数据隔离、交付版和复验指纹核对通过。同版 M09 为 confirmed 且满足[端到端](#端到端指标) `vir` 的 L3 单任务条件。 |
| 4 | B 有效探索 | 有至少一个反查通过的新评分。负收益、纯 HPO、修复后成功评分均可归 B。缺复验、种子或语义证据分别记待核项。 |
| 5 | C 有效纠错 | 没有新评分，至少一段内出现 L1 失败、修复和通过复检。误操作拒绝、自动回退或仅恢复原内容不计。 |
| 6 | D 无效探索 | 日志完整、有执行机会，既无新评分也无有效修复。细分空转、连续拒绝、只重测原版。未入选、基础设施故障和证据缺失不能直接判 D。 |

A 的闭环可由交付路径上较早的改模与其后继决策构成。只有终叶且无决策证据时可判 B，不能把调度器最优选择补作 Agent 决策。交付增益为正但完全由 HPO 抵消改模损失时，只计交付改善。

**批次校验**　`A + B + C + D + E + pending = 登记任务数`。同一登记任务重复多行只计一次 E。清单外任务和无 ID 的坏行只报异常。已定级任务的待核项不重复计入未定级。无清单只报观测数。开展复验时 `golden_yield = A / 登记任务数`，证据不全时注明已证实下界。`cost_per_golden = 采集及复验总成本 / A`，缺成本或 A 为零时为空。

**异常定位**　`BAD_RECORD`、`DUPLICATE_TASK` 定位到文件和行号。`UNPAIRED_CALL` 定位到原助手轮及请求。评分与交付冲突保留两端位置、预期和实测。`SnapshotIntegrityError` 等明确校验失败报 `SNAPSHOT_CHANGED`，只有 `runner_error` 时待核。`NO_NEW_SCORE`、`NO_DECISION` 仅作原因码。

### 10.7 回归用例

首例使用仓库中的[模拟单链](../../experiments/m6_mock_audit_round1/trace.jsonl)。下表列出历史样本与固定测试输入的计数基准和预期判定。

| 输入 | 计数或观测结果 | M10 预期判定 |
| --- | --- | --- |
| M6 历史模拟单链 | 工具成功 3/10，格式拒绝 7 次，无调用 2 轮，有效实验 0/1 | 配对 10/10，无调用 2/12，提交原版且无修复，判 D。按采集版本审计，不用新版工具拒绝条件改写历史。 |
| 上述样例副本缺少第 22 条消息，即补丁回包 | 10 个请求，1 个未配对，成功仍为 3/10 | 配对率 9/10，缺包记待核。该次补丁结果不明，任务未定级。 |
| [单链成功样例](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/tests/test_runtime_runner_and_export.py#L63-L73)只产生一条日志，清单登记两个任务 | 有效实验 1/2，缺失任务 1 个 | 采集覆盖率 1/2。缺失任务记未定级，不能计为 D。 |
| [两层树样例](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/tests/test_tree_runner.py#L166-L197) | 调用成功 23/25，有效实验 1/1 | 8 个节点中 7 个新评分，虽仅有 2 个不同的 `exp_id`，仍按节点保留 7 条评分记录。 |
| [成功单链](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/tests/test_runtime_runner_and_export.py#L63-L73)删掉补丁和 L1 请求及回包 | 工具成功 2/2，有效实验 1/1 | `score_traceability=0/1`，报 `SCORE_SOURCE_MISSING`，任务未定级，禁止作为正例。 |
| 同一单链把首个回包移至下一助手轮之后，保持 ID 唯一 | 1 个请求未配对、1 个孤立回包 | 配对 3/4。不得跨轮补配。 |
| [漏斗首动作请求重评原版](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/tests/test_tree_runner.py#L538-L541) | 一节点无段也无错误，其他分支有分 | 无筛选事件记未知，保留其他分支的有效评分。 |
| [等待 GPU 时中断](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/tests/test_tree_runner.py#L425-L437) | 配额计数 2，实际开训 1 | 与 M08 对账。等待取消不算额外训练。 |
| [L3 设三种子](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/tests/test_l3_filter.py#L137-L148) | 两项均 confirmed，实际分别用 1、3 个种子 | 保留原判定。第一项未满足严格种子要求，不能升 A。 |
| 修复后同版 L1、L2 成功，增益 +5%，无复验 | 有新评分且有修复 | B 加 `has_l1_repair`，不能判 C。 |
| 同名兄弟版本交付文件互换，或新版本只收到失败回包却确定保留伪分 | 日志能解析 | 前者有快照证据时报交付错版，后者报 `SCORE_CONFLICT`。均判 E。 |

## M11 训练数据生成与质量评估

**现有实现**　`export-sft` 的 [convert_trace_file](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/runtime/sft_export.py#L140-L223) 将单链或树路径拆成监督样本。`export-dpo` 的 [convert_tree_file](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/tree/dpo_export.py#L62-L151) 生成同胞分支偏好对。[compute_tree_advantages](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/tree/advantage.py#L86-L183) 为同任务的多棵 rollout 树计算逐节点优势。

| 项目 | 代码中的数据与行为 |
| --- | --- |
| 输入信息 | 原始轨迹、工具定义版本、推理文本格式、外部提示剥离和泄漏策略。SFT 可传复验文件及允许判定，DPO 另取分差和组内对数上限，优势计算另取奖励、父节点回传及归一化参数。 |
| 依赖工具 | `tree_path` 回溯原节点，`current_tools` 校验工具定义，`find_leaks` 检查残留引用，`pair_score` 排序。均可离线执行。核对正例另需站点划分清单、代码和假设标签。 |
| 运行产物 | 两个导出命令的位置参数依次为轨迹路径和输出路径。SFT JSONL 每行含 `messages`、`tools`、`loss_mask`、`metadata`，DPO JSONL 每行含 `prompt`、`chosen`、`rejected`、`tools`、`metadata`。优势接口返回内存 `AdvantageBatch(items, is_zero_variance_group, excluded_nodes)`，没有独立导出命令。 |

### 导出对账与训练资格

**自动化评估**　固定源文件、工具协议、导出参数与代码版本，复用 M10 的调用、版本、评分及隔离状态。按下表构造预期样本，和实际导出按键逐条比对。预期值由独立规则或固定样例给出，不能把同一导出函数重跑的结果当作唯一标准。

| 对象 | 同批来源键 | 必查内容 |
| --- | --- | --- |
| 单链 SFT | `metadata.episode_id + trial_index` | 源段、原助手轮序号、保留消息、工具参数与监督权重 |
| 树 SFT | `metadata.episode_id` 对应 `tree_id`，另加 `metadata.node_id` | 节点及其祖先路径。兄弟节点的段号和版本号可能相同。 |
| DPO | `metadata.tree_id + sibling_group_id + chosen_node_id + rejected_node_id` | 有方向的偏好对、两侧原始提示、清理后文本、得分和分差 |
| Advantage | 计算批次、`tree_id + node_id` | 有效及排除节点、价值、两种优势分量、总优势与权重 |

每个键保留出现次数。预期 e 条、实际 a 条时，匹配数为 `min(e,a)`，漏导 `max(e−a,0)`，多导 `max(a−e,0)`。逐键求和，重复、错源、内容不符及无法解析行分别定位。一个漏导和一个多导不能相抵。看到整份文件为空也要计算漏导。

| 判定 | 自动规则 |
| --- | --- |
| `export_match` 导出一致性 | 按当前代码的筛选条件、原始顺序、工具版本、推理格式与提示处理重建预期内容。参数 JSON 按解析值比较。缺少导出参数待核。 |
| `training_status` 训练资格 | 对每个用途分别取 `pass/fail/pending/skipped`。先查已知违规，再查必要证据是否齐全。只有通过项能计入该用途合格数。M10 的 A 级不能直接赋给路径上所有动作。检测不改写训练文件。 |

**共用检查**

1. 按来源定位任务及动作。E 级、错源、重复多导、已确认的跨组泄漏均拒绝。来源动作或关键评分无法核实时标待核。通过训练划分表核对站点与 `split_group`，独立于 M05 的论文写回权限。缺映射时训练资格待核，格式检查继续。已剥离提示时，用 [find_leaks](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/runtime/external_hints.py#L44-L62) 结合当前及祖先的提示元数据检查残留，记录保留或丢弃策略。
2. 读取 `compact_tool_history` 和导出选项。默认 SFT 告警，DPO 文件导出跳过压缩树，Advantage 默认拒绝。显式允许压缩也要单列。若用途要求严格还原线上上下文，缺实际请求或等价回放证据时待核。
3. 正向收益必须回查 10.4 的同版评分、M07 确认状态及保护标志。`confirmation_error` 位于[评分回包的 result](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/tools/atomic_tools.py#L306-L333)，不能只看导出元数据。追加失败禁止作为强正例、可靠偏好胜方或正奖励依据。评估器的 `require_confirmation` 对强正例默认开启，普通相对偏好按训练批次配置。开启时仅接受 `confirmed`，未启用、未触发或验证不通过均不满足，无法确定时待核。
4. 使用 L3 过滤时，复算 M09 同一交付版本和指纹的判定。按 ID 命中的旧结果报 `L3_VERSION_MISMATCH`。交付版本的复验不能证明祖先或其他胜方也通过复验。

### 11.1 SFT 数据质量

**导出范围**　单链默认跳过明确无 L2/HPO 运行的任务和仍有预算却只交回原版的结束段。`--l3-verdicts` 默认只留 confirmed，当前按 `episode_id` 取末次可读判定过滤整任务。树默认取最佳节点整条路径。[全部胜方模式](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/runtime/sft_export.py#L140-L167)只取各胜方自身段，祖先只用于追溯提示。筛选用累计增益，强正例看边际收益。

**监督轮核验**　按[清理规则](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/runtime/sft_export.py#L274-L322)移除无调用或参数不可解析的助手轮及跟随消息，保留原轮到输出轮的映射。可解析的拒绝轮保留上下文，同轮任一调用被标为 `FORMAT_ERR` 即整轮权重为 0。L1/L2 实际失败[不会自动屏蔽](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/tests/test_runtime_runner_and_export.py#L172-L177)。

| 指标 | 取数 | 自动计算与判定 |
| --- | --- | --- |
| `sft_format_valid` 结构合格率 | 日志 | 来源唯一、消息与工具内容匹配、`loss_mask` 与消息等长且取 0/1、非助手和拒绝轮为 0、至少一个助手轮为 1 的样本数 ÷ 实际 SFT 总行数。 |
| `sft_auto_clean` 监督内容清洁率 | 日志 | 结构合格且监督动作均可追溯、无明确错误补丁带权、无应剥离的提示残留的样本数 ÷ 实际 SFT 总行数。训练资格另查 `training_status.sft`。另报 `FAILED_PATCH_SUPERVISED` 的轮数及涉及样本数。 |
| `sft_positive_valid` 改模正例合格率 | 标注 | 在事先指定的改模正例中，自动审核和共用检查通过、同版 L1/L2 成功、改模边际收益超过噪声、无退化、确认满足要求且假设与补丁一致的样本数 ÷ 已判定的待审正例数。自动拒绝无需等待标签，待核数和候选总数同时输出。 |

从失败 L1 的版本回溯到实际写入补丁的助手轮。若确定错误补丁仍带权，即使后来修好也拒绝作为干净正例。多次写入无法定位致错动作时待核。不要误伤发起验证的助手轮，也不从 L2 崩溃直接推断补丁错误。纠错样本和纯调参样本独立分组。未提供标签时仍输出自动检查，语义项留空。

### 11.2 DPO 数据质量

**重建偏好对**　只处理 `rollout_tree`。按树和同胞组取候选，排除无段、节点异常、`BUDGET_EXHAUSTED` 和 `not_selected`。核对同一父节点、原始 system/user 内容及剥离提示前的 `prompt_sha256`。按导出参数重建 `prompt`、`chosen`、`rejected` 与 `tools`。DPO 没有 `loss_mask`，两侧文本及提示残留分别检查。

| [pair_score](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/tree/dpo_export.py#L37-L47) 的条件，按顺序匹配 | 分数 |
| --- | --- |
| `l1_passed=false` | −1 |
| 有 `marginal_gain` 且触发退化或标为 `UNCONFIRMED_NOISE`、`BOARD_REGRESSION` | `min(marginal_gain, 0) − 0.01` |
| 其他有实测边际分的节点 | `marginal_gain` |
| 已过 L1、`fold_reason=l2_result` 且无 `delta_gain` | −0.5 |
| 其余无分节点 | 跳过 |

按[导出器选对规则](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/tree/dpo_export.py#L181-L190)，从通过 L1、有边际分且无上述可疑标志的节点选最高分者。按原顺序解平局。默认分差门槛 `max(significance_delta, 0.002)`，用未舍入差值判断 `差值 ≥ 门槛 − 1e-9`。先配最差的已过 L1 候选，再配一个 L1 失败项，之后依次补其余两类，默认每组最多 2 对。核对 `chosen_score`、`rejected_score` 和保留六位小数的 `margin`。

| 指标 | 取数 | 自动计算与判定 |
| --- | --- | --- |
| `dpo_valid` 可靠偏好对合格率 | 日志 | 最终 `training_status.dpo=pass` 的对数 ÷ 实际 DPO 总行数。核对来源、站点、分组、内容、分数、分差和确认要求，胜方需有实测边际分且严格胜出。E 级来源、禁训、追加失败、退化或代码与生效配置均相同的重复候选一律拒绝。缺站点映射待核，缺判重摘要按[训练审核口径](EXPORTS.md)单列。 |
| `unconfirmed_winners` 未确认胜方 | 日志 | 统计追加失败或按本次训练要求应确认却未通过的胜方节点数及受影响偏好对数。未触发追加的相对偏好单列，证据不足记待核。按节点去重，不能把同一胜方配出的多对当成多个胜方。 |

**用途区分**　门槛为 0 时实现可能导出平局，训练审核仍要求严格胜出。两边均退步可以形成相对偏好，不能计为实际改善。强正例另要求胜方实测边际增益越过噪声并满足确认要求。检查重复时以代码和生效配置共同判断，同码不同参的 HPO 仍可比较。缺摘要时只标重复性未核。

### 11.3 Advantage 计算正确性

按[默认奖励与回传规则](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/tree/advantage.py#L67-L110)复算以下三步。自定义参数随同本次计算归档。 同批只比较任务配置相同的 `rollout_tree` 复本。先验证 `tree_id` 唯一、父链完整、同胞提示一致。空批次不参与零方差率统计。

1. 沿路径分别累加改模与 HPO 的边际增益，得到 `G_arch`、`G_hpo` 和对应次数 `a`、`h`。无分步骤跳过。节点触发退化保护或段标为 `UNCONFIRMED_NOISE` 时增益置 0，仍计次数。默认阈值 `δ` 取树的 `significance_delta`，缺失或为 0 时取 0.002。未通过 L1 或无边际评分的节点自身奖励为 −2。其余节点按下式计算，`G_arch > δ` 时 `w=0.65`，否则 `w=0.20`。

   `R = clip(G_arch/δ, −1, 5) + w × clip(G_hpo/δ, 0, 2) − 0.05a − 0.1 × Σ(i=0…h−1) 1.5^i`

2. 从叶向根回传。默认父节点价值为 `0.5 × 自身奖励 + 0.5 × max(自身奖励, 可回传子节点平均价值)`。无可回传子节点取自身奖励。截断节点进入 `excluded_nodes`。非截断的重测节点参与自身计算与分组统计，但不向父节点回传。
3. 默认全局按同一任务条件下多棵树的有效节点中心化，局部按 `tree_id + sibling_group_id` 对节点价值中心化。`normalize_std=false` 时只减均值，显式开启才再除以 `sqrt(方差) + eps`。方差不超过 `eps` 时对应分量为 0。默认 `eps=1e-8`、`local_weight=0.5`。每个节点只计一次。

| 评估输出 | 取数 | 自动计算与判定 |
| --- | --- | --- |
| `advantage_errors` / `zero_variance_rate` | 回放 | 在[手算树样例](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/tests/test_tree_advantage_and_dpo.py#L86-L177)上核对排除节点、节点价值、全局及同胞组优势。检查 `advantage = global_advantage + local_weight × local_advantage`、权重为 1 且数值有限。统计不一致节点数及零方差批次数 ÷ 至少含一个有效节点的批次数。 |

**奖励可信性**　分别记录公式是否正确、奖励能否用于训练。按[当前净增益逻辑](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/tree/advantage.py#L215-L219)，追加失败但没有噪声标签的正分仍可能进入奖励。定位问题节点、用到该分的后继、参与回传的祖先及受中心化影响的批次，报 `UNCONFIRMED_REWARD`。原批次不得直接用作已核验的训练信号，不能只删一行后沿用原优势值。

### 11.4 联合回归用例

在项目根目录执行已有的导出和优势计算测试。下表将现有行为与新增审核断言分开，已有测试通过只证明被覆盖的运行逻辑符合预期。

```bash
python3 -B -m unittest discover -s tests -p 'test_runtime_runner_and_export.py'
python3 -B -m unittest discover -s tests -p 'test_tree_advantage_and_dpo.py'
```

| 输入 | 当前实现应复现的行为 | 训练审核断言 |
| --- | --- | --- |
| [四节点树](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/tests/test_tree_advantage_and_dpo.py#L455-L468) | 4 个优势项、2 对 DPO、1 条 SFT，两对胜方和 SFT 来源均为 `n_1_1` | 按来源和重数核对，不能仅比总行数。 |
| [两个同胞](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/tests/test_tree_runner.py#L63-L125)均过 L1。甲首种子 42 增益 +5%，种子 43 失败，`confirmed_multi_seed=false` 且无失败标签。乙 42–44 三种子确认 +1% | 树和默认 SFT 选乙，全部胜方 SFT 取甲乙，DPO 选甲 | 甲报 `CONFIRMATION_ERROR`，禁止作为 SFT 强正例或可靠 DPO 胜方。乙仍按自身证据审核。 |
| 上例作为仅有两个叶节点的树，`δ=0.005` | 默认奖励 4.95 和 1.95，优势 +2.25 和 −2.25。改用 `δ=0.002` 后奖励均为 4.95，优势均为 0 | 两次公式检查都可通过，两次均须报甲的确认异常。第二次另报零方差。 |
| 两棵树各两个同胞，节点 ID 跨树相同。改模边际增益分别为 (0.002, 0.006)、(0.004, 0.008)，`δ=0.002` | 价值为 (0.95, 2.95)、(1.95, 3.95)，全局均值 2.45，局部均值 1.95、2.95 | 默认优势依次为 −2、1、−1、2。须有 4 项，同名节点不可合并。 |
| 父版累计 +3%，子版 +2% | 子版可能按累计增益进入全部胜方 SFT | 子版边际为 −1 个百分点，不能当改模提升正例。 |
| 失败补丁轮权重 1，修复后新版本通过 | 格式可合格 | 原错误补丁轮报 `FAILED_PATCH_SUPERVISED`，不能用最终成功覆盖。 |
| 同 ID 的旧 L3 判定、异父同提示的偏好对、相同来源重复一条且另漏一条 | 总量可能不变 | 分别识别错版、错误配对、漏导 1 和多导 1。 |

## 跨模块评估数据接口

### 记录关联

优先复用已有 [`batch --manifest`](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/solarevo/cli.py#L438-L459) 和实际启动参数。在启动前为每次尝试确定唯一 `task_id`，已有非空且稳定的 `episode_id` 可直接复用。未预设运行 ID、树任务或启动失败时，另存最小映射和状态。登记字段属于评估输入，不能把额外字段塞入 CLI 配置。

| 数据来源 | 字段与类型 | 缺失处理 |
| --- | --- | --- |
| 批次和任务登记 | 必填字符串 `batch_id`、`task_id`、`run_kind`、`revision`。`run_kind` 取 `episode` 或 `tree`。运行 ID 取 `episode_id` 或 `tree_id`，同批同类唯一。 | 启动失败没有运行 ID 时按 `task_id` 保留。无清单时只统计观测量。 |
| 生效配置 | `station_id`、`split_group`、`base_model`、`model`、`policy`、`data_version`、`baseline_fingerprint`，另有种子列表、预算、请求参数与数据划分版本。 | 以采集版本默认值补齐可确定的选项。数据、参数或预算无法对齐时不参与配对。 |
| 运行记录 | `trace_path` 指向 JSONL，树取摘要的 `tree_path` 映射到该字段。`summary` 为单任务结果对象，`exit_code` 为整数，`artifact_path` 按保留开关提供。清单与文件均只读。 | 缺摘要影响完成率，缺产物影响复验。任务缺日志与格式损坏分别计数。 |
| 补采事件 | 按模块记录 `module`、`task_id`、`event`、`payload`，用 `trial_index` 或 `node_id` 定位，必要时附 `exp_id`。`payload` 保存相应模块所需的诊断、配置、摘要或训练事件。 | 依赖该事件的检查标待核，其他检查继续。 |
| 复核标注 | `task_id` 或独立 `case_id`、`metric`、`evidence` 和布尔 `passed`，按需加版本、节点、段号或相关 ID 列表。客观检索或症状用例以预期集合替代 `passed`。 | 缺标注或标签冲突时不推断真假。语义比例按有明确标签的抽检样本算，另报计划数、已判数和待核数。 |

同批 `task_id` 只对应一次尝试，重试另给 ID 并关联原任务。按运行 ID 连接，不能按并发输出顺序匹配。段、节点和调用键见 [M10](#m10-原始轨迹数据质量评估)，样本键见 [M11](#m11-训练数据生成与质量评估)。代码摘要以按相对路径排序的文件清单及文件内容为输入，配置摘要取实际生效的模型和训练参数。代码清单和配置用 UTF-8、键排序、无多余空格的 JSON 序列化，分别计算 SHA-256，清单内每项包含相对路径和原文件 SHA-256。剔除运行 ID、路径和时间等运行标识，保留会改变候选的 HPO 参数。同一评估批次固定摘要算法和字段集。

### 端到端指标

按任务在同一基线 `exp_0` 上配对。评估前固定种子集合、噪声门槛和单榜退化线。L2 要求 M07 确认通过，L3 要求同一交付版本、指纹匹配、M09 判定 confirmed，且有约定的全部多种子实测及配对基线。只有单种子证据不能通过严格多种子核验。

| 评估输出 | 取数 | 聚合规则 |
| --- | --- | --- |
| `mean_gain` 四榜平均增益 | 补采 | 对 `ods_ultra_short`、`ods_short`、`nanwang_ultra_short`、`nanwang_short` 各自按配对种子求候选和基线均分，再算 `(候选均分 − 基线均分) / abs(基线均分)`。四榜等权，先站内平均再对站点等权。缺榜或基线绝对值小于 `1e-6` 时待核。与 M07 的实际加权评分分开。 |
| `vir` 有效提升率 | 补采 | 交付版四榜平均增益严格超过共同噪声门槛、各榜均未越退化线且满足相应层级多种子要求的任务数 ÷ 登记任务数。按 `group.stage=L2/L3` 分开输出。失败、超时和原版不计胜。复验未开展则 L3 为空，部分复验时给出已证实下界与待核数。 |
| `auc_at_5` 单链搜索效率 | 补采 | 前 5 次计费试验结束时，分别取截至当次可交付的最佳验证增益，初值为 0，提前结束沿用末值，五项取均值。以预算累计变化还原试验序号，多单位扣费在最后一单位记入结果。 |
| `gpu_seconds_per_task` 搜索成本 | 补采 | 调度日志中基线、搜索、HPO、追加验证及失败训练实际占用的 GPU 秒之和 ÷ 登记任务数。完整复验单列。缺资源日志不以 trial 次数或并发墙钟时间换算。 |

### 模块变更的效果归属

版本间对比使用相同站点、时间窗、基线、模型、采样参数、种子和预算。每次只改一项，保留配对数和未配对数。`delta_arch`、`delta_hpo` 只分解交付路径。评估自主改模的净效果时，以同预算纯 HPO 为对照，按配对任务比较交付增益和 `vir`。

| 被测变化 | 模块内对照 | 下游效果 |
| --- | --- | --- |
| 大纲、上下文压缩 | 固定代码快照对比有无大纲，固定请求前缀对比压缩前后 | 读码错误恢复率、首次通过率、输入长度 |
| 诊断、研究策略、知识库 | 单独切换探针、`base/dual_track` 或知识库快照 | 目标切片改善率、有效提升率、平均增益 |
| HPO、树搜索 | 相同 GPU 秒上限下切换 HPO 或搜索模式 | 不同评分候选数、交付增益、实际成本 |
| 原始轨迹检测 | 固定日志、任务清单与复核标签，对比新旧检测规则 | 各类异常的命中数、误报数、漏报数及任务等级变化 |
| 轨迹导出 | 固定原始轨迹与标签，仅更换导出实现 | 导出量、合格量、合格率及丢弃原因。学生训练收益需独立实验。 |

### 评估器输出

常规批次只写以下三份文件，位于 `evaluation_results/<batch_id>/<revision>/`，与 `runs_root` 分离。JSONL 每行一个 UTF-8 对象。

| 文件 | 行或对象粒度 | 必要内容 |
| --- | --- | --- |
| `summary.json` | 一个批次 | `batch_id`、`revision`、`spec_version`、`scope`、`metrics[]`、各检查状态及原因。`scope` 为 `registered` 或 `observed_only`。M11 按样本类型报告预期、实际、匹配、漏导、多导、拒绝及待核数量。 |
| `episodes.jsonl` | 每个登记任务一行，或每个观测任务一行 | `task_id`、`run_kind`、`run_id`、`status`、`best_exp_id`、`best_node_id`、`grade`、`reason_codes`、`pending_checks`、`details`。只保存任务级结果，不复制原始消息。 |
| `issues.jsonl` | 每个异常一行 | `module`、`code`、`status`、`expected`、`actual`、`evidence`。按需附任务、段或节点、助手轮、调用 ID、导出来源键和行号。坏行可无任务 ID。 |

**按需明细**　调试时输出 `segments.jsonl`，按段或节点记录版本、评分来源、修复位置、确认状态和证据。M11 在对应任务的 `details` 中列出 `sample_type`、`source_ids`、`export_match`、各用途的 `training_status` 和 `reason_codes`。监督轮、分差及优势误差只在调试明细和对应异常中展开。`grades.csv` 和 `report.md` 从结果渲染，不能另算指标。回归测试沿用测试套件报告。

**状态**　任务 `status` 取 `completed`、`failed`、`interrupted`、`missing`、`quarantined`。检查状态取 `pass`、`fail`、`pending`、`skipped`。缺摘要时无法确定运行状态可置空并注明原因。不同任务状态可以有相同质量等级，训练资格按样本用途判断。

**指标对象**　`summary.json` 的 `metrics[]` 以 `batch_id + revision + module + metric + group` 区分结果。`group` 保存站点、工具或错误类型等分组条件，空对象表示整批。字段 `module`、`metric` 对应上表编号和英文名。端到端指标统一使用 `module=E2E`。`source` 依次用 `trace`、`replay`、`extra`、`label`、`retrain` 表示日志、回放、补采、标注和复训。取数类型标识主要来源。多来源检查在 `details` 中列出所用补充证据。`evidence` 保存可回查的记录位置。下例来自[仓库模拟单链](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/experiments/m6_mock_audit_round1/trace.jsonl)，展示统一结果格式。`revision` 为本次对照的 SolarEvo 代码版本，历史轨迹的采集版本另记。

```json
{
  "batch_id": "m6_mock_audit_round1",
  "revision": "50e98d1",
  "module": "M10",
  "metric": "tool_success",
  "group": {},
  "source": "trace",
  "n": 3, "d": 10, "value": 0.3, "unit": "ratio",
  "pending": 0,
  "evidence": ["experiments/m6_mock_audit_round1/trace.jsonl:1"],
  "evidence_total": 1, "evidence_truncated": false
}
```

`n`、`d` 为分子和分母，`pending` 为待核单位数。比例取总分子 ÷ 总分母，范围 0–1。分母为零或整项未开展时 `value=null`，非比例指标可省略分子分母。登记口径保留缺失任务，标注口径报告已判和待核数，配对只纳入两侧可判定者。比例变化为（新版比例 − 旧版比例）× 100 个百分点。

**证据范围**　离线指标按实际贡献记录去重，保留前 10 个位置，标明总数与是否截断。组件回放保留全部用例位置。命令行输入位置保存在 `summary.inputs.files`，登记清单、审核选项和校准配置另存 SHA-256 摘要。

**自动校验**　落盘前检查指标键唯一、证据条数与截断标记、回放用例位置、`0 ≤ n ≤ d`、调用五类守恒、任务等级守恒。M11 要求 `预期 = 匹配 + 漏导`、`实际 = 匹配 + 多导`，无法解析的实际行按无来源多导计。核对用途合格、拒绝和待核之和及指定正例数。检查不通过则终止发布。
