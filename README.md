# CUHKSZ-TIDE-Ascend-Infra

面向受限 Kubernetes 环境的昇腾大模型分布式推理部署与性能优化实践。涵盖多机 PD 分离、推理引擎定制、投机解码、算子优化、百万上下文、缓存感知调度及真实智能体工作负载验证。

在香港中文大学（深圳）校内 TIDE 平台，四机 32 卡 Ascend 910B 运行 DeepSeek-V4.1-Flash-1214 W4A8。平台固定推理镜像，推理容器没有可用终端。项目将扩展组装成可直接导入的 Python 文件，通过服务配置整目录挂载，用 `--worker-cls`、自定义执行器和 ASGI 中间件接入原有推理流程。

**第一阶段已完成实机验收。** 性能主线为 v12-alpha K5 1M Query R3，稳定回退为 v11 K4 1M。v12 K4 同代码对照仅完成离线验证。由 ruali 个人主导和维护，使用 GPT 与 Codex 辅助开发。项目不代表学校或 TIDE 平台官方发布。

```mermaid
flowchart LR
    C[Chat / Coding Agent] --> R[PD Router]
    R --> A[P 侧 API · 会话亲和]
    subgraph P["Prefill · DP2 × TP8 · EP16"]
        P0[P0 · 8 NPU]
        P1[P1 · 8 NPU · headless]
    end
    A --> P0
    A --> P1
    P0 --> KV[Mooncake KV 交接]
    P1 --> KV
    subgraph D["Decode · DP2 × TP8 · EP16"]
        D0[D0 · 8 NPU]
        D1[D1 · 8 NPU]
    end
    R -->|调度解码| D
    KV --> D0
    KV --> D1
    D -->|SSE| R
    R -->|思考、正文、工具增量| C
```

## 实测结果

| 场景 | 结果 | 证据和范围 |
| --- | --- | --- |
| 32K 单流持续解码 | **36.75 → 51.36 tok/s**，+39.76% | [v11 diag2 K4 与 R3 K5](docs/benchmark.md#单流回归)，每档各 4 条、输出 512 token，取中位数 |
| 128K 单流持续解码 | **36.27 → 49.63 tok/s**，+36.84% | [逐请求表](benchmark/data/regression.csv)，两档均为整套改动的联合结果 |
| 百万上下文 | **1,048,064 输入 + 284 输出** | [v11 K4 分档检索](docs/benchmark.md#百万输入与历史重放)，四档 12/12 个位置正确，最大输入首次 TTFT 463.42 s |
| 128K 同副本复用 | 平均 TTFT **34.11 → 3.02 s** | [v10 亲和专项](docs/benchmark.md#亲和与前缀缓存)，两个 P 各一次首次、一次重复，未做开关消融 |
| 冷启动 | v8 非投机 256K 平均 **595.33 s**，R3 投机 1M **792 s** | [就绪记录](evidence/startup.json)，计算 Pod 创建至最后计算侧 API 就绪，分别为三轮和一轮 |
| Coding Agent | **4 个项目交付**，496/505 条入队请求正常结束 | [约三小时实战](docs/coding-agent.md)，七路连续 25 秒有新输出，繁忙半小时聚合下界 154.71 tok/s，全程交付 83.50 tok/s |

1M 指输入与生成合计的上限 1,048,576。R3 受控单流回归覆盖至 128K，前 14 条在思考阶段达到生成预算。实际编程负载含工具等待和人工恢复，最大单次输入为 451,891。服务端前缀命中率需用 P 侧计数确认，网关估算单列。

## Engineering Timeline

2026 年 12 月 29–30 日，北京时间。下表按工程里程碑分段，配置创建、服务就绪和验收分别计时。

| 阶段 | 改变方案的实测结果 |
| --- | --- |
| 12 月 29 日上午 · 原生 PD | 16 卡试部署暴露并行度与连接器配置不一致。四机两侧统一 DP2 × TP8 后，流式 Chat 跑通 |
| 午后 · v2–v4 | 通过挂载的自定义 Worker 定位 Triton 冷编译。C2 补热后，两个 P 副本的首次短问首步 CPU 调用中位数均从约 9.5 s 降至 0.55 s 以内 |
| 傍晚 · v5–v8 | 提前过滤专家权重、重叠读表、并行启动 Worker。v8 非投机 256K 三轮启动平均 595.33 s |
| 晚间 · v9–v10 | 分开验证 DSpark K5、投机路径补热与会话亲和。低负载下，18 条带会话键的请求全部落到预期 P 副本 |
| 12 月 30 日上午至中午 · v11 | K4 完成百万输入检索。两轮诊断修正草稿前向漏计，定位查询前向与 SWA 元数据开销 |
| 下午至晚间 · v12-alpha 与实战 | 查询图两轮启动自检失败，R3 就绪后 32K 单流达到 51.36 tok/s。随后完成约三小时的 Coding Agent 验收 |

[查看 13 份服务配置的创建时间、失败复盘与版本取舍](docs/evolution.md)

## 快速开始

从仓库根目录复核历史数据。以下三条仅需 Python 标准库，不读取私有日志或访问服务。

```sh
python -B -X utf8 evidence/verify.py
python -B -X utf8 benchmark/verify.py
python -B -X utf8 benchmark/runner.py plan --suite tools
```

使用 **CPython 3.12、标准 zlib 和 PyYAML** 重建三套部署包。构建不需要 NPU、模型、上游源码或历史 ZIP。

```sh
python -m pip install -r requirements.txt
python -B -X utf8 build_tools/build.py
python -B -X utf8 build_tools/build.py --verify
python -B -X utf8 tools/preflight.py v12-k5
```

输出在 `dist/`。对外分发请生成[附带许可证和第三方声明的完整包](docs/validation.md#带许可声明的独立分发包)。预检打印待上传的七个文件和平台表单示例，不会部署。按[部署指南](docs/deployment.md)补齐镜像、模型卷、网络与角色配置。需要新的实测时先阅读[评测入口](benchmark/README.md)，只有显式选择 `send` 才会发送请求。

## 工程导航

| 想了解的问题 | 入口 |
| --- | --- |
| P/D 如何分组、路由和传输 KV | [架构与请求时序](docs/architecture.md) |
| 如何在固定镜像上挂载、验收、降级和回退 | [部署指南](docs/deployment.md) · [平台表单](configs/platform.yaml) |
| 为何首问偶发停顿，怎样减少读表等待与每轮开销 | [性能优化](docs/optimizations.md) · [加载与预热](src/ds41_engram_v11/) · [解码扩展](src/port030/) |
| 如何检查八版回归、百万检索和缓存命中 | [Benchmark](docs/benchmark.md) · [公开数据](benchmark/data/) |
| 多轮工具调用和并发实际表现如何 | [Coding Agent 实战](docs/coding-agent.md) · [四项交付截图](docs/coding-agent.md#实机截图) |
| 为什么保留两个 K4，查询图自检还有哪些盲区 | [版本演进与限制](docs/versions.md) |
| 如何复现构建并核对实机产物 | [构建与验证](docs/validation.md) · [逐文件摘要](configs/reference.json) |
| 哪些代码来自上游 | [第三方版权、许可与修改说明](THIRD_PARTY_NOTICES.md) |

## 许可与署名

Copyright 2026 ruali。自主开发且有权授权的代码与文档采用 [Apache License 2.0](LICENSE)。上游代码保留各自版权，详见 [NOTICE](NOTICE) 和[第三方声明](THIRD_PARTY_NOTICES.md)。模型、镜像、原始日志、认证材料和独立应用工程不随库分发。
