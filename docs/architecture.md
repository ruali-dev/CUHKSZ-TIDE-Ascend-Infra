# 架构与请求执行

部署目标是让同一套平台表单能启动两组协作的推理引擎。平台负责分配机器、启动 Router 和注入集群参数，镜像仍然管理 vLLM 的入口、进程组和设备。仓库提供可挂载的 Python 扩展、两端的补充配置、评测工具与聚合数据。校内平台、模型、网关、DSH Lite 各自独立。

## 四机并行域

![四机并行域与 Mooncake KV 传输，虚线为向 Router 返回的交接信息和流式输出](assets/figures/architecture.svg)

| 逻辑节点 | 本地卡 | DP rank | 侧内 EP rank | 接入方式 |
| --- | ---: | ---: | --- | --- |
| P0 | 8 | 0 | 0–7 | Prefill API，现场两个 API 进程，连接两个 P 引擎 |
| P1 | 8 | 1 | 8–15 | headless，参与 DP 调度和专家通信 |
| D0 | 8 | 0 | 0–7 | Decode API，KV consumer |
| D1 | 8 | 1 | 8–15 | Decode API，KV consumer |

每侧的 16 个进程按 DP2 × TP8 排列。本地 DP1 让张量并行留在单机。MoE 层在同一批进程上组成 EP16，仍有跨机专家交换。PP、Prefill Context Parallel、Decode Context Parallel 均为 1。P 和 D 各有自己的 EP 通信域，侧间交接走 MooncakeConnectorV2。验收时可用每侧 world size 16、15 个 Gloo 对端和 DP1/TP7/EP15 交叉核对。

```mermaid
sequenceDiagram
    participant C as 客户端或 Agent 网关
    participant R as PD Router
    participant A as P 侧 API
    participant P as 被选中的 P 引擎
    participant D as 被选中的 D 引擎
    C->>R: Chat Completions，可带 session_id
    R->>A: Prefill 请求，do_remote_decode
    A->>A: 检查角色、会话、负载和已有 Rank 头
    A->>P: vLLM 内部 DP 调度
    P->>P: 查前缀、分块计算、登记 KV
    P-->>R: KV 交接信息
    R->>D: Decode 请求与连接信息
    D->>P: 同一请求下 8 个 TP 拉取 KV
    P-->>D: Mooncake 数据传输
    loop 直到停止条件
        D->>D: 目标验证、采样、下一轮草稿
        D-->>R: 非空增量或工具参数
        R-->>C: SSE 增量
    end
    R-->>C: usage 与流结束标记
```

这是按实际交接与拉取事件还原的逻辑时序。平台代理源码未随项目交付，图中省略重试、流缓冲和释放时序。P 命中前缀能减少重复计算，D 仍可能需要大规模搬运。v11 百万重放时，每请求 8 个 TP 合计仍拉取约 22.57 GiB。用完整请求标识关联 P 交接与 D 拉取，对同一请求取最慢 TP 的时延、各 TP 字节求和。不要把 8 条并行记录算成 8 个请求。

## 固定镜像内的扩展点

| 阶段 | 源码入口 | 职责 |
| --- | --- | --- |
| Python 导入 | [compact.py](../build_tools/compact.py)、[stage.py](../build_tools/stage.py) | 构建时合并相对导入和冲突符号。挂载目录在解释器搜索路径下，不依赖 `__init__.py` |
| 多进程 | [fast_executor.py](../src/ds41_engram_v11/fast_executor.py)、[spawn_payload.py](../src/ds41_engram_v11/spawn_payload.py) | 先校验上游代码，再局部替换进程工厂。子进程恢复路径在导入设备库前即可运行 |
| 加载与预热 | [load_worker.py](../src/ds41_engram_v11/load_worker.py)、[diagnostic_worker.py](../src/ds41_engram_v11/diagnostic_worker.py) | 复用 NPUWorker 生命周期，限制加载作用域，记录冷编译和 KV 规格 |
| D 端扩展 | [worker_tail.py](../src/experimental/worker_tail.py)、[port030](../src/port030/) | 组合 Port030Mixin 与 LoadWorker。主图捕获后准备查询图，计入额外图池，运行时由 TP0 按桶计数 |
| P 端扩展 | [affinity.py](../src/ds41_engram_v11/affinity.py)、[监控](../src/monitor/) | 每请求做可选的本地提示，API 0 在 lifespan 内采集两引擎累计计数 |

## 亲和决策与降级

v8 的 6 次外部 Rank 提示中有 3 次实际 P 不符，具体丢头环节无法由客户端确定。把选择放在 P 侧 API 可以在代理转发之后、原生负载均衡之前读取本地状态，也避开对 D 落点的强制绑定。

1. 只处理内部 DP2、`kv_producer` 上的 `POST /v1/chat/completions`。保留已有的 `X-Data-Parallel-Rank`。检查编码和请求体边界。单个请求最多 8 MiB、1,024 个事件，每进程最多 16 个并发读者。读过的 ASGI 事件按原序回送。
2. 请求须包含正确的远端 Decode 标记和长度 1–128 的非空 `session_id`。对 UTF-8 字节做 SHA-256，以首字节模 2 选择首选副本。网关应使用稳定的匿名会话键，避免把用户身份写入日志。
3. 对每个引擎计算 `max(clients × inflight, waiting + running) + 6 × waiting × max(0, kv_fraction − 0.5)`。若首选分数比另一侧高至少 3，放弃提示。3 是经验阈值，单位是调度分数。状态缺失、负载过高、请求过大或会话无效时，继续走原生调度。
4. 只有 `reason=affinity` 才注入本地 Rank 头。中间件不修改 JSON、分配缓存或延长 KV 生命周期。前缀复用仍取决于实际 Token 串、驻留、驱逐和路由。

v1.1 在 v1 决策之外增加 Prometheus 采集，默认每 5 秒一次。对 engine 0、1 分别建立基线，重置或不同步后重新建立。有效窗口以命中增量之和除以查询增量之和。不能用单个会话哈希反推某一请求命中了多少块。参见[评测方法](benchmark.md)和[部署验收](deployment.md)。
