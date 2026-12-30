![CUHKSZ-TIDE-Ascend-Infra · 四机 32 卡 Ascend 910B 分布式推理](docs/assets/figures/cover.svg)

[系统架构](#系统架构) · [核心贡献](#核心技术贡献) · [性能](#性能实测) · [Agent 实战](#coding-agent-实战) · [快速开始](#快速开始) · [工程演进](#engineering-timeline) · [Roadmap](#roadmap)

面向受限 Kubernetes 环境的昇腾大模型分布式推理部署与性能优化实践。涵盖多机 PD 分离、推理引擎定制、投机解码、算子优化、百万上下文、缓存感知调度及真实智能体工作负载验证。

在香港中文大学（深圳）TIDE 平台上，四台八卡服务器运行 **DeepSeek-V4.1-Flash-1214 W4A8**。推理镜像固定，容器没有可用终端。通过服务配置挂载 Python 扩展，在 **vLLM / vLLM-Ascend** 中接入自定义 Worker、Triton 算子和会话调度，用 **Mooncake** 交接 KV。

![三项独立实测。32K 单流持续解码 51.36 tok/s，最大检索输入 1,048,064 token，128K 同副本首次与重复平均首输出延迟 34.11 与 3.02 秒。](docs/assets/figures/highlights.svg)

第一阶段已完成四机验收。上图分别取自[单流回归](docs/benchmark.md#单流回归)、[百万检索](docs/benchmark.md#百万输入与历史重放)和[低负载亲和实验](docs/benchmark.md#亲和与前缀缓存)。[部署指南](docs/deployment.md) · [离线复算](#快速开始)

## 系统架构

![四机 PD 拓扑。Router 分派请求，两个 Prefill 副本负责上下文计算，Decode 通过 Mooncake 拉取 KV 并流式返回。](docs/assets/figures/architecture.svg)

每侧 **DP2 × TP8、EP16**。张量并行留在单机，专家并行跨同侧两机。P0 的 API 根据会话和负载选择 P 副本，P1 以 headless 模式参与。D 侧独立调度，八个 TP 并行拉取选中副本的 KV。命中 P 侧前缀能省去重复计算，跨机传输仍可能发生。

[请求时序与降级策略](docs/architecture.md) · [平台配置模板](configs/platform.yaml) · [部署与回退](docs/deployment.md)

## 核心技术贡献

**固定镜像下扩展推理引擎**\
在 TIDE 上配置四机 PD 拓扑，联通平台 Router、vLLM-Ascend 和 Mooncake。通过 Python 命名空间包与 `--worker-cls` 接入自研 [Worker](src/ds41_engram_v11/load_worker.py)，在[自定义执行器](src/ds41_engram_v11/fast_executor.py)中用 `memfd` 减少启动时的管道阻塞。两侧共用[七个挂载文件](build_tools/stage.py)，无需修改镜像。[扩展点与生命周期](docs/architecture.md#固定镜像内的扩展点)

**把权重加载的等待移出关键路径**\
扩展原生 EP 过滤，在取张量前[跳过非本地专家的量化辅助参数](src/ds41_engram_v11/load_probe.py)，每个 rank 额外排除 129,600 个键。再让[后台线程顺序读取两张 Engram 大表](src/ds41_engram_v11/engram_pipeline.py)，主线程同时加载普通分片。启用流水线后，最慢 Worker 的加载时间从 504.25 降至 384.94 秒。[读表流水线](docs/optimizations.md#2-把-engram-读表移出前台关键路径)

**定位偶发的首问停顿**\
用[自研探针](src/ds41_engram_v11/diagnostic_worker.py)按副本、TP 和调度形状追踪编译与加载，定位到 C2 压缩路径的 Triton 冷编译，随后在各 Worker 内用[隔离缓冲预热](src/ds41_engram_v11/c2_probe.py)。两个 P 副本首次短问的 Worker 首步 CPU 调用中位数均从约 9.5 秒降至 0.55 秒以内。[冷编译诊断](docs/optimizations.md#4-从偶发十秒首步定位到-triton-特化)

**缩短 DSpark 投机解码周期**

- **查询图开发**　保留上游 DSpark 的采样和拒绝修正，自行实现[单流查询图捕获与回放](src/port030/query.py)。EP16 下空闲副本也可能参与集合通信，因此活跃与空闲路径各用一张图。
- **门控移植**　原样复用 vLLM-Ascend 的 A3 旋转 Engram 门控内核，为 910B（A2）实现[布局校验、实例绑定与恢复](src/port030/gate/__init__.py)。
- **SWA 算子二次开发**　基于上游槽位映射内核，[改写非压缩滑窗的寻址逻辑](src/port030/swa/kernel.py)，一次发射同时生成二维坐标和平面槽位，再[按物理组接入元数据构建器](src/port030/swa/__init__.py)。

32K 单流每轮产出基本持平，主机周期中位数从 77.755 降至 55.670 ms。[执行路径与边界](docs/optimizations.md#5-缩短-dspark-的每轮周期) · [上游来源与修改说明](THIRD_PARTY_NOTICES.md)

**让长历史回到已有前缀的副本**\
在 P 侧 API 实现[会话亲和中间件](src/ds41_engram_v11/affinity.py)，按会话散列选择副本，参照 vLLM 的负载评分决定何时交回原生调度。低负载下两个会话的 18 条请求均落到预期副本。[按引擎采集的计数](src/monitor/)用于区分前缀匹配与实际命中。[亲和与前缀缓存](docs/benchmark.md#亲和与前缀缓存)

## 性能实测

![八组配置的单流持续解码速率。每个点对应一次请求，菱形为每档四次的中位数。](docs/assets/figures/decode.svg)

32K 输入的持续解码中位数从 **36.75 提高到 51.36 tok/s**（+39.76%），128K 从 **36.27 提高到 49.63 tok/s**（+36.84%）。两组均为 1M 上限。从 K4 诊断版到 K5 查询图方案，草稿宽度、图、算子和诊断开销同时变化，以上为联合收益。长输入每次的 512 token 生成预算均在思考阶段用完。

- **上下文容量**　1M 为输入和生成合计 1,048,576 token。百万检索由稳定回退版完成，四档共 12/12 个位置正确。最大一条生成 284 token，首输出延迟（TTFT）为 463.42 秒。查询图方案的受控单流测试覆盖至 128K。
- **前缀复用**　128K 输入在两个 P 各测一对首次和重复请求，平均首输出延迟从 **34.11 降至 3.02 秒**，未做亲和开关消融。另一次回归中，128K 同 P 重复请求的服务端计数命中率为 99.90%。
- **服务启动**　从计算 Pod 创建到最后一个计算侧 API 就绪，非投机 256K 三轮平均 595.33 秒，投机 1M 查询图配置单轮 792 秒。两个配置的启动工作量不同。

[测试方法与完整数据](docs/benchmark.md) · [逐请求结果](benchmark/data/regression.csv) · [启动与加载记录](evidence/) · [图表生成方法](docs/figures.md)

## Coding Agent 实战

DSH Lite 通过本地网关执行多轮工具调用与并发编程任务。约三小时内交付四个项目，最大单次输入 **451,891 token**。下图来自实机验收记录。[本地运行四个作品](examples/coding-agent/) · 星渊协议源码为 DeepSeek 桌面原版，在线版另含 Codex 后续移动端适配。

<table>
<tr>
<th width="50%">SINGULARITY<br>黑洞模拟<br><a href="examples/coding-agent/singularity/">查看源码</a></th>
<th width="50%">星渊协议<br>肉鸽射击<br><a href="examples/coding-agent/astra-abyss/">查看源码</a> · <a href="https://abyss.ruali.cn/">在线试玩</a></th>
</tr>
<tr>
<td align="center"><a href="docs/assets/agent/singularity.png"><img alt="黑洞、吸积盘与实时参数面板" src="docs/assets/agent/singularity.png" width="100%"></a></td>
<td align="center"><a href="docs/assets/agent/astra-abyss.png"><img alt="星渊协议的武器选择界面" src="docs/assets/agent/astra-abyss.png" width="100%"></a></td>
</tr>
<tr>
<th>NEON BEATS<br>电子鼓机<br><a href="examples/coding-agent/neon-beats/">查看源码</a></th>
<th>寻路实验室<br>算法可视化<br><a href="examples/coding-agent/pathfinder/">查看源码</a></th>
</tr>
<tr>
<td align="center"><a href="docs/assets/agent/neon-beats.png"><img alt="电子鼓机的 16 步音序器和频谱" src="docs/assets/agent/neon-beats.png" width="100%"></a></td>
<td align="center"><a href="docs/assets/agent/pathfinder.png"><img alt="同一地图中 A* 与 Dijkstra 的搜索路径" src="docs/assets/agent/pathfinder.png" width="100%"></a></td>
</tr>
</table>

![约三小时的在途请求数。下方展开 25 秒的七路新输出采样，每行对应一个请求。](docs/assets/figures/agent.svg)

在途峰值为 **8**。橙线处放大的 25 秒内，**7 条请求**在每个 5 秒区间都有新输出。蓝点表示采样观察到新的输出，无法据此还原逐秒 token 数。

前 505 条入队请求中，496 条正常结束，457 条以工具调用结束。繁忙半小时聚合吞吐下界为 **154.71 tok/s**。计入等待、人工恢复和一次网关重启，全程交付 904,127 token，平均 **83.50 tok/s**。

[接入流程与四项交付](docs/coding-agent.md) · [失败与恢复](docs/coding-agent.md#失败与恢复) · [脱敏请求表](benchmark/data/agent.csv)

## 快速开始

**离线复算**　使用 Python 3.10+，从仓库根目录运行。以下命令只读本地数据。另见[生成评测计划](benchmark/README.md)。

```sh
python evidence/verify.py
python benchmark/verify.py
```

**构建部署包**　使用 CPython 3.12、标准 zlib 和 PyYAML。构建无需 NPU、模型权重、上游源码或历史 ZIP。

```sh
python -m pip install -r requirements.txt
python build_tools/build.py
python build_tools/build.py --verify
python tools/preflight.py v12-k5
```

产物位于 `dist/`。预检只列出挂载文件和表单示例。`v12-k5` 对应性能主线 v12-alpha K5 1M Query R3，`v11-k4` 为已验证百万检索的稳定回退。`v12-k4` 仅作离线对照。

[部署指南](docs/deployment.md) · [版本选择与已知限制](docs/versions.md) · [构建校验与发行包](docs/validation.md) · [运行 Benchmark](benchmark/README.md)

## Engineering Timeline

第一阶段实机验收后，我将开发资产整理成这个独立仓库。下图根据 TIDE 服务配置、部署日志和验收记录还原工程演进。

![第一阶段两天工程演进。13 份服务配置的创建时间与原生部署、R3 就绪、Agent 验收分别标记。](docs/assets/figures/timeline.svg)

**12 月 29 日**　原生四机 PD 跑通后，逐副本追踪揭示了 Triton 冷编译。补热解决短问停顿后，优化转向权重加载、进程启动、投机解码和会话亲和。

**12 月 30 日**　完成百万检索。两轮诊断补齐了遗漏的草稿前向计时，随后两次查询图启动自检失败。第三轮通过结构检查和单流回归，再进入 Coding Agent 实战。

[13 份服务配置、失败复盘与方案取舍](docs/evolution.md)

## Roadmap

以下是后续研究方向，尚未完成设备验证。

- **16 卡 PD**　重算本地专家数、权重与 KV 预算，验证两机各八卡时的连接器拓扑。
- **跨机通信**　分开量化 EP 集合通信、KV 拉取与排队，评估计算和传输重叠。
- **单流解码**　固定诊断开销，分别验证草稿宽度、查询图和融合算子的收益，补齐百万检索与数值一致性测试。

## 项目与许可

这是我（**ruali**）在香港中文大学（深圳）TIDE 平台上主导并维护的个人项目，不代表学校或平台官方发布。

我负责制定技术目标、设计实验，在实测中发现异常并决定技术路线，同时负责算力调度、多 Agent 协调和最终验收。GPT 与 Codex 参与方案讨论、源码分析、实现和测试。

除另有标注外，自研且有权授权的代码和文档采用 [Apache License 2.0](LICENSE)。上游版权与修改说明见 [NOTICE](NOTICE) 和[第三方声明](THIRD_PARTY_NOTICES.md)。模型、镜像、原始日志、凭据、DSH Lite 和独立网关不随库分发。
