# 受限 Kubernetes 上的部署与回退

本文复现第一阶段的 **TIDE 原生 PD 服务**。所需操作均可从有权限的平台表单、模型管理、服务配置和日志导出完成。示例中的占位符必须按本次环境填写。仓库不连接平台，也不包含平台控制器或独立 Router。

## 1. 核对镜像和资源

- 四台八卡 Ascend 910B，A2，Linux CPython 3.12，vLLM 和 vLLM-Ascend 均为 0.30.0，V1 NPUModelRunner。镜像需已提供相容的 torch、torch_npu、CANN、驱动、HCCL、Triton Ascend、MooncakeConnectorV2 和 DeepSeek V4.1 ModelSlim 支持。保留镜像内的运行时。仓库的 requirements 只用于离线工具。相同版本号下的镜像补丁仍可能导致 PIN 拒绝。
- 选择平台的 PD 分离模式。历史表单每侧 1 个逻辑 Pod、16 卡、128 核、640 G 内存、320 G 共享内存，实分配为两台八卡计算 Pod。先看调度结果再判断总配额。不要把 320 G 作为额外独立内存相加。两张表每机注册主机内存约 206 GiB，还需留出其他张量、进程和页缓存空间。
- 通过平台提供的模型卷、角色端口、进程发现和主机网络接入。确认 P/D 各自的 DP 通信及跨侧 KV 通道互通。历史成功配置的主机接口为 `eth0`，实际接口按平台选取。六个环境变量沿用成功组合，未逐项消融。它们不足以证明 NPU 的实际数据路径。

## 2. 准备权重

通过获授权的模型目录或平台模型管理取得 **DeepSeek-V4.1-Flash-1214 W4A8** 的匹配版本。使用原有模型卷，所有节点必须看到同一个模型根目录。先按来源核验模型授权和自定义代码，再启用历史配置的 `trust-remote-code`。下载器、权重、分词器、模型配置和镜像均不随库分发。

[文件清单](../configs/model-files.sha256)每行依次为 SHA-256、字节数、相对文件名。主索引含 187,076 个键，81 个常规分片和 2 张 Engram 表共 528,035,355,536 字节。单看索引 metadata 会低估表的开销。清单额外包含配置、模板、分词器、量化描述和 `optional/quarot.safetensors`。复现旋转门控时应保留该旋转资产，检查器按完整布局检查。

运行时固定容器内路径 `/workspace/DeepSeek-V4.1-Flash-1214-w4a8`。主、草模型路径都要符合 [dspark_guard.py](../src/ds41_engram_v11/dspark_guard.py)。本地校验目录可以不同。若平台无法提供此挂载点，应重新审查模型路径、索引、两张表布局及模型适配，并为新配置独立建档。R3 会拒绝不满足条件的 D 端配置。

## 3. 生成配套文件

在仓库根目录使用 CPython 3.12，标准 zlib。默认命令只处理本机文件。

```sh
python -m pip install -r requirements.txt
python -B -X utf8 build_tools/build.py
python -B -X utf8 build_tools/build.py --verify
python -B -X utf8 tools/preflight.py v12-k5 --site /opt/python/lib/python3.12/site-packages
```

`--site` 指向**容器解释器**的真实 site-packages。上例只展示路径格式。可从镜像说明、同镜像开发环境或平台日志确认。若本机能访问模型目录，可加 `--weights /path/to/model` 核对清单大小、非主体文件摘要和索引映射。加 `--full` 才会读取全部 83 片计算摘要，约需顺序读取 528 GB。

| 用途 | 只上传此目录内的文件 | P / D 的 config 文件名 |
| --- | --- | --- |
| R3 主线 | `dist/v12-k5/ds41_engram_v12/`，7 件 | `prefill-k5.yaml` / `decode-k5.yaml` |
| 同代码 K4 对照 | `dist/v12-k4/ds41_engram_v12/`，7 件 | `prefill-k4.yaml` / `decode-k4.yaml` |
| 稳定回退 | `dist/v11-k4/ds41_engram_v11/`，6 件 | `prefill-k4.yaml` / `decode-k4.yaml` |

1. 为每套版本新建独立服务配置，逐文件上传对应目录中的所有 Python 和 YAML，保持同一层。不要上传 ZIP、仓库源码树、校验清单或单独的内核文件。平台拒收下划线开头的文件，命名空间包可省去 `__init__.py`。
2. 两侧都选**整目录挂载**，留空单文件选择。以主线为例，挂至 `<SITE_PACKAGES>/ds41_engram_v12`，避免挂到 site-packages 根部或多嵌一层。这样 `--worker-cls` 能直接导入，Triton 也能读取真实源文件。无需写入容器启动脚本或另加模型卷。
3. 依据 [platform.yaml](../configs/platform.yaml) 和 preflight 输出填写参数。它们是表单对照表，**不能作为 vLLM 的 config 上传**。两侧各用 shared_arguments 的 11 项和本角色 port，再填一次 `config`，值为容器内的 YAML 绝对路径。无值布尔开关在预览中应呈现为开关。不要把 resolved_worker 或 expected_connector 当成新 CLI 参数。
4. 将环境变量放入两侧环境表。保留平台注入的地址、rank、本地 DP 数、P1 headless、API 进程数及 KV 参数。不要在公共表强制所有 P 实例启动 API。检查 Router 的服务发现和模型别名。若平台已有同名参数，只保留一处来源。

主线生成后的关键参数如下，省略平台已注入的字段。每行是一侧的参数片段。

```text
--config <SITE_PACKAGES>/ds41_engram_v12/prefill-k5.yaml
--config <SITE_PACKAGES>/ds41_engram_v12/decode-k5.yaml
```

检查预览和实际日志两遍。P/D 的 DP2、TP8、每机本地 DP1、PCP1、PP1、DCP1、EP 开启，两端 Mooncake 描述的 prefill/decode 也应各为 DP2、TP8。两侧模型长度 1,048,576，max-num-seqs 为 8，显存比例 0.85。保留 chunked prefill、block-size 128、主权重 prefetch 单线程和 draft lazy。P 只装 LoadWorker 与亲和中间件，D 使用 ExperimentalDWorker，保留 draft enforce_eager。两侧静态 K 必须一致。

## 4. 服务验收

| 顺序 | 应看到的证据 | 不符合时 |
| --- | --- | --- |
| 调度 | 4 个计算 Pod 和 Router，P1 headless，进程组大小正确 | 卡在创建阶段先查卷挂载和资源事件。不要先改 Worker |
| 启动 | P0 与两个 D API 就绪，P1 引擎完成初始化。32 rank 的 `load_echo` 或后续 `first_dispatch` | 从计算 Pod 创建计时，排除提交前等待。日志可能只有末尾 100 行，优先保存两台 D，再分批保存 P |
| 加载 | `transport=memfd mode=aux aux=129600 pipeline=overlap`、两个 reader 为 stream、`prefetch=local`、`spec_gate=dspark draft_writes=72` | 对照源码摘要、权重目录、TP/EP 映射及各 rank 的 reason。部分回退会延长启动 |
| 预热 | K5 的 `spark_k=5 spark_q=5`，P 的 spark_ctx=41，D 为 6。KV 块数为正 | 查看 slot、C2、Indexer 和 DSpark 键。D 不执行 P 专用 C2 |
| R3 图 | D 共 16 个 `port_ready`，每卡 `package_k=5 port030=query,gate,swa gate_layers=2 swa_hook=1 query_graphs=2` | 检查 query_check 的 structural、numeric_warn 与缓存目录。保留警告原值，缺行单独记录 |
| P 监控 | P0 只有 API 0 采集，`interval_s=5 residency=0`，两个引擎各有基线 | 核对 Prometheus 多进程目录和采集线程，首次读数不计入区间 |
| 实际请求 | 不同短问、工具选择和回填、流正常结束。每次 P 交接对应 D 的 TP0–7 拉取，观察两 D 的真实与空闲回放 | 按[评测指南](benchmark.md)检查。要留真首问就直接开始正式序列，另用独立启动做冒烟 |

在本地分别归档同一部署的启动与运行快照，保留 `*-prefill-0-0.txt`、`*-decode-0-1.txt` 等角色后缀。不要混入另一次启动。示例目录均被 Git 忽略。

```sh
python -B -X utf8 tools/report.py --k 5 --startup .local/startup --logs .local/runtime
python -B -X utf8 tools/report11.py --k 4 --startup .local/v11-startup --logs .local/v11-runtime
```

两行分别用于 v12 和 v11。报告器会对缺补热、异常字段和运行期编译等返回失败，单独的启动尾部可能缺行。即使退出成功，也要检查 missing_load、missing_kv、query_check.missing 和数值警告。不要公开导出原文或含关联标识的解析结果。

## 5. 故障与回退

- `Expected 8, but got 2` 在构造引擎配置时出现，先比对 D 的实际 DP 和连接器 decode.dp_size。P 校验通过只说明 producer 一侧一致。`ModuleNotFoundError` 先查挂载层级、命名空间和使用的解释器。
- 若首问慢，按请求拆分建连、上传、P 排队与首步、KV 拉取、D 生成和首个非空增量。检查 `phase=runtime`，包括 `step=-`。某个 Worker 没有编译事件不能说明全链路没有等待。
- 亲和和采集可分别用 `DS41_AFFINITY_ENABLED=0` 与 `DS41_PREFIX_MONITOR=0` 关闭。后者仅 v1.1 有效。`DS41_V11_TIMING=0` 关闭轮计时。`DS41_SPAWN_MODE=native` 使用原生载荷路径，`DS41_TABLE_MODE=native` 禁用流式读表。`ENGRAM_WARMUP=off` 关闭该组补热，框架原生预热仍保留。
- D 侧 `DS41_V12_QUERY`、`DS41_V12_GATE`、`DS41_V12_SWA` 分别控制独立查询图、旋转门控和槽映射，默认全为 1。需要定位时一次仅改一项，两个 D 的所有 rank 一致，整组重启。查询图关闭时预计 `query_graphs=0`。D 侧按包内 K、生成文件 `experimental.py` 的内容摘要和启用的开关组合[划分编译缓存目录](../src/experimental/switches.py)。未合入该文件的源码不参与摘要计算。不要在集合通信或 KV 写入后原地重试。
- 发生输出异常、OOM、设备错误或通信超时时，停止导流并保留日志。将两端切回 v11 的独立六文件配置、`ds41_engram_v11` 挂载和两个 K4 路径，移除 v12 专用环境覆盖，保留 1M 及原拓扑，重启并重新走验收。v11 两端都是 LoadWorker，使用 Affinity v1，无查询图计数。只改 K 或只关三个开关仍是 v12。
