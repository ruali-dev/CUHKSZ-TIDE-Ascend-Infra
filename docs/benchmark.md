# 推理性能评测与证据复算

四台服务器共 32 张 Ascend 910B，运行 DeepSeek V4.1 Flash 1214 W4A8。Prefill（P）和 Decode（D）分离，两侧各 DP2 × TP8。版本名指实验部署，vLLM 基线为 0.30.0。[Coding Agent 实战](coding-agent.md) 是单独的客户端负载，未并入这里的单流统计。

[单流回归](#单流回归) · [缓存复用](#亲和与前缀缓存) · [百万检索](#百万输入与历史重放) · [离线复核](#离线复核) · [图表来源](figures.md)

## 单流回归

![32K 与 128K 各四次实测、中位数和范围](assets/figures/decode.svg)

使用 [固定序列](../benchmark/warmup_check.py) 和种子 `7319240`。每批先发 6 次 42-token 短问，每次最多输出 32 tokens。接着分别对 32,768 和 131,072 tokens 的相同输入请求 4 次，每次要求生成满 512 tokens。最后执行中文提醒、独立工具选择、第二次工具选择和结果回传。工具返回随机八位数，末条必须关联当轮调用 ID 并准确回答。归档中每批前 17 条请求体摘要相同，末条内容动态变化。全程串行，不预探测，不自动重试。

[八版逐请求表](../benchmark/data/regression.csv) 共 144 条。64 条长输入的 `completion_tokens` 和 `reasoning_tokens` 均为 512，全部在思考阶段耗尽预算，未生成正文。下表按每版每档 4 条请求取持续解码速率中位数（tok/s）。

| 部署 | 窗口 | 草稿宽度 | 32K | 128K |
|---|---:|---:|---:|---:|
| v9-B | 256K | 未启用 | 31.73 | 30.24 |
| v9-C | 256K | 5 | 36.96 | 38.11 |
| v10 | 256K | 5 | 37.58 | 37.32 |
| v11 | 256K | 4 | 36.55 | 36.60 |
| v11-1M | 1M | 4 | 34.70 | 35.38 |
| v11-1M diag1 | 1M | 4 | 35.96 | 34.62 |
| v11-1M diag2 | 1M | 4 | 36.75 | 36.27 |
| v12-alpha R3 | 1M | 5 | **51.36** | **49.63** |

R3 对比 diag2 的增幅为 **39.76% 和 36.84%**。仅 32K 的中位数超过 50 tok/s。输入、预算和顺序相同，草稿宽度、诊断开关、查询图和融合算子同步变化，无法拆分每项优化的独立收益。R3 前 6 条短问也达到生成上限，未输出正文。正文与工具调用检查集中在最后 4 条。

### 客户端计时

[流式解析器](../benchmark/stream_metrics.py) 使用单调时钟。TTFT 从建连前到首个非空思考、正文或工具增量。首个 SSE 事件、首段正文、首个工具增量另记。持续解码速率为 `(completion_tokens − 1) × 1000 / (last_output_ms − ttft_ms)`，TPOT 为其倒数换算成毫秒。端到端速率则用全部输出量除以从建连前到 `[DONE]` 的时间。单块输出或不足两个 token 时，持续速率留空。块间隔是 SSE 交付间隔，不能解释为逐 token 时间。

归档中每条速率和毫秒时间分别保留三位小数。脚本先用时间差核对长输入速率，再按已记录的速率取中位数，最后四舍五入。相对增幅使用展示取整前的中位数。例如 R3 的两个中位数为 51.3565 和 49.6345。工具回传可能一次送达多个 token，R3 第 18 条的持续速率因此留空。

### 投机解码与图回放

[窗口数据](../benchmark/data/windows.json) 将投机统计、主机周期、图回放和 P 侧缓存分开。草稿轮数为 `drafted / K`，含额外 token 的每轮产出为 `1 + accepted / 轮数`。脚本检查逐位置接受数递减、总数相符和宽度整除。下表的周期按每个档位的 8 个主机窗口重新取中位数，按请求序号、长度和实际 D 副本交叉核验。投机窗口与主机窗口的边界不同。

| 档位 | 部署 | 投机窗口 | 草稿轮数 | 每轮产出 | 主机周期中位数（ms，8 窗口） |
|---|---|---:|---:|---:|---:|
| 32K | diag2 | 8 | 723 | 2.841 | 77.755 |
| 32K | R3 | 7 | 721 | 2.843 | 55.670 |
| 128K | diag2 | 10 | 734 | 2.796 | 77.3595 |
| 128K | R3 | 7 | 700 | 2.929 | 59.1475 |

32K 的每轮产出接近，主机周期缩短约 28.4%。128K 的周期缩短约 23.5%，每轮产出也有所增加。diag1 的 19 个诊断窗口漏记草稿前向，不能把计数 0 当作没有前向开销。diag2 改为在 AOT 入口观测，16 个主机窗口各记录 64 轮。

R3 最后可见的图回放累计值，D0 正常/空闲分别为 512/1,280，D1 为 960/768。四组可见记录均未报告回退。累计快照不能相加，同样无法据此保证所有轮次、启动数值校验或未记录时段的状态。

## 亲和与前缀缓存

![逐会话对比 32K 和 128K 首次与重复请求的 TTFT](assets/figures/prefix.svg)

[v10 亲和专项](../benchmark/data/affinity.csv) 单独执行 18 条请求。固定短问使用 A、B、B、A、A、B 顺序，长前缀同一档只换会话，最后四条模拟增长历史和两轮工具。A 的 11 条都落到 P0，B 的 7 条都落到 P1。两路负载分数均为 0，只验证低负载亲和路径。128K 的四条均由 D0 拉取，P1、P0 各一次首次和一次重复，平均 TTFT 从 34.11 s 降至 3.02 s，下降 91.1%。末四条输入从 32,743 增至 36,816 tokens，均为 P0 → D1。

R3 的 18 个 P 侧增量按引擎、顺序和输入长度对齐，每台各 9 个。两个引擎同 P 重复时，32K 均为 **32,640 / 32,767 = 99.61%**，128K 均为 **130,944 / 131,071 = 99.90%**。分母是 P 侧查询增量，每条恰好比 API 输入少一个 token。包含首次请求在内，整批累计 **327,424 / 656,848 = 49.85%**。本轮未指定会话，不能由这组计数推导亲和策略的净收益。同期 API `cached_tokens` 全为 0。

**首输出与总耗时。** 对比 diag2 与 R3 的 128K 同 P 重复请求，TTFT 中位数从 **2.171 s 升至 3.109 s**，总耗时中位数则从 **16.366 s 降至 13.675 s**。每版仅两次（[第 13、14 条](../benchmark/data/regression.csv)，分别为 P0 → D1、P1 → D1），无法据此判断首输出变慢的原因。

[双引擎计数解析器](../benchmark/prefix_log.py) 遇到重置、重同步或不连续的增量会丢弃相应基线，零查询时不给出百分比。不能把本次服务端计数用于推算另一个时段的 Agent 命中率。

## 百万输入与历史重放

![四档检索的实际目标位置及首次 TTFT](assets/figures/context.svg)

[v11 K4 1M 检索和重放](../benchmark/data/context.json) 的配置上限为 1,048,576 tokens。按单轮用户模板精确计数，在约 5%、50%、95% 位置放入不同的六位编号，并混入同格式干扰项。只按最终正文中的三个编号及顺序判分，思考内容不参与。四档共 **12/12** 命中，本地计数与服务端 usage 完全一致。

| 实际输入 | 实际输出 | 干扰项 | TTFT（s） | 最慢 TP 拉取（ms） |
|---:|---:|---:|---:|---:|
| 262,144 | 131 | 1,384 | 73.805 | 276.29 |
| 524,288 | 205 | 2,806 | 174.222 | 554.28 |
| 786,432 | 218 | 4,150 | 303.605 | 823.61 |
| 1,048,064 | 284 | 5,586 | 463.420 | 1,116.03 |

末档预留 512 tokens，实用输入加输出距离配置上限还有 228 tokens。这一组仅验证四条合成检索的计数和答案。

在同一部署上按原参数重建末档，三条专项请求固定同一会话，未清缓存。历史重放、紧邻重复、逆序尾问的 TTFT 依次为 **13.475、13.269、13.125 s**，均在 P1，分别走 D1、D1、D0，9/9 项正确。最后一条仅保留 1,048,018 个公共 token，要求逆序回答，排除简单复读。每次八个 TP 各拉取 3,029,693,952 字节，合计约 22.57 GiB。463.420 s 来自上一批历史检索，不能与重放直接相除得出同轮冷暖加速比。

## 离线复核

从仓库根目录运行。Python 3.10+ 即可运行本节的公开数据复算脚本，唯一可选的分词器测试在缺少依赖或词表时跳过。

```console
python -X utf8 -B benchmark/verify.py
python -X utf8 -B -m unittest discover -s benchmark -p "test_*.py"
```

[复算脚本](../benchmark/verify.py) 仅读取 [data](../benchmark/data/) 中的白名单字段。回归表按版本和序号对齐，实战表使用相对时间，亲和实验的会话重命名为 A、B。原文、绝对时间、会话键、请求标识、证书、原始日志和模型资产均未打包。表内的 P/D 位置、命中判分和计数取自当时的归档，公开材料可重算统计和检查一致性。重新判分、检查源日志完整性或复核某个真实请求的身份仍需要受限原件。

## 构造与发送新请求

[入口](../benchmark/runner.py) 默认生成计划。短问和模拟工具只需标准库。回归、精确检索和重放还需 [tokenizers 0.23.3](../benchmark/requirements-optional.txt) 和自行取得的 [1214 分词器](https://www.modelscope.cn/models/Eco-Tech/DeepSeek-V4.1-Flash-1214-w4a8)。将 `BENCHMARK_TOKENIZER` 指向本机的 `tokenizer.json`，也可以放在被忽略的 `benchmark/.local/tokenizer.json`。模型分支可变，校验以 [retrieval.py](../benchmark/retrieval.py) 中的分词器 SHA-256 和 42-token 短问为准。单用户默认 high、无工具的前后缀依据 [vLLM 0.30.0 编码器](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/tokenizers/deepseek_v41_encoding.py) 适配。使用其他模板需重新标定。

```console
python -m pip install -r benchmark/requirements-optional.txt
python -X utf8 -B benchmark/runner.py plan --suite tools
python -X utf8 -B benchmark/runner.py plan --suite regression
python -X utf8 -B benchmark/runner.py plan --suite retrieval --k 1024
python -X utf8 -B benchmark/runner.py plan --suite replay
```

`retrieval` 每次只构造一档，`--k` 可选 256、512、768、1024。`replay` 生成新会话，依次构造原问、相同重复、尾问逆序三个请求。新会话的第一个请求可能是冷请求，无法重建历史时刻的缓存驻留状态。

**以下命令会实际调用自有服务。** 在进程环境中提供 `BENCHMARK_ENDPOINT`（完整 HTTPS 路径，例如 `https://example.invalid/v1/chat/completions`）、`BENCHMARK_MODEL` 和 `BENCHMARK_API_KEY`。私有 CA 可经 `BENCHMARK_CA` 指定本地 PEM 文件。通过已有的秘密管理方式注入密钥，命令行无需携带密钥。

```console
python -X utf8 -B benchmark/runner.py send --suite smoke
python -X utf8 -B benchmark/runner.py send --suite tools
```

使用同样的 `send` 动作可执行已检查过的长输入计划。`regression` 最多 18 次，`tools` 最多两次，`replay` 最多三次。探针按配置直连，校验主机名与证书链，不跟随重定向，不自动重试。百万输入的读写空闲时限为 1,200 s。模型需提供单路 SSE、稳定请求 ID、结束原因、独立的流末 usage 和 `[DONE]`。工具往返需要自动选工具及适配的解析器，重放需要服务端接受顶层 `session_id`。失败即停，标准输出逐行给出 JSON 指标，默认省略标识和内容。原部署的专用隧道、证书固定和人工快照等待未随通用入口分发。

## 自有日志的离线分析

使用 `--include-request-id` 可在本地关联自己的请求。仅将单次输出的 JSON 交给 [pd_trace.py](../benchmark/pd_trace.py)，保留在受控环境内。它识别以六位时分秒开头的 `HHMMSS-prefill-0-0.txt`、`HHMMSS-decode-0-1.txt` 等快照，按完整 UUID 对齐 P 交接、D 拉取和 Worker 调度。短前缀仅在唯一匹配时采纳，同侧多个内部后缀标记为歧义，共享传输独立列出。八版共 140 份快照，144 条都定位到 P/D，142 条看到了 TP0–7，缺失两条的最慢可见值不能当作完整尾延迟。

```console
python -X utf8 -B benchmark/pd_trace.py --logs benchmark/.local/snapshots --client benchmark/.local/request.json
```

[投机窗口解析器](../benchmark/spec_windows.py) 的 `summarize(log_dir, k=4)` 或 `k=5` 按 D 和时间去重，校验打印精度、草稿宽度和位置计数。测试中的 [P/D 快照](../benchmark/test_pd_trace.py)、[投机统计](../benchmark/test_spec_windows.py) 和 [缓存增量](../benchmark/test_prefix_log.py) 均为合成样例，可用于适配自己的日志格式。
