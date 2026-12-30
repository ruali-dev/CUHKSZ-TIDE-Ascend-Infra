# 构建与离线验证

## 构建边界

[构建入口](../build_tools/build.py) 只依赖标准库和 PyYAML。[baseline.py](../build_tools/baseline.py) 读取 18 个 v11 模块和 [P](../configs/prefill-k4.yaml)、[D](../configs/decode-k4.yaml) 配置，从 K4 唯一的静态宽度字段派生 K5。v11 的主干就是后续加载路径的源代码，无需先运行旧版安装器。

1. [compact.py](../build_tools/compact.py) 静态合并 4 个启动模块和 12 个 Worker 模块，检查相对导入、全局符号冲突及 Python 语法。Affinity v1 和 FastExecutor 独立保留。得到 v11 的 4 个 Python 和 2 份 YAML。
2. [middleware.py](../build_tools/middleware.py) 以固定摘要的 v1 为基础合入采集器和 lifespan 钩子，校验生成的 v1.1 摘要。[stage.py](../build_tools/stage.py) 为 v12 改写包名，合入六份有独立摘要的 port030 模块、开关、缓存隔离和 D Worker。内核保留实际文件位置，供 Triton 读取源码。
3. [配置校验](../build_tools/check_config.py) 检查 Worker、执行器、只在 P 侧启用的中间件和草稿宽度。K4/K5 除文件名、YAML 宽度和两处 Python 常量外必须相同。生成前逐项对照[实机归档清单](../configs/reference.json)，写后读回 ZIP、平铺目录和 `dist/SHA256SUMS`。`--verify` 只读。
4. `dist/`、`.local/`、日志和模型文件都不进版本库。修改运行时代码后先审查差异，再为新版本建立独立参考值，保留第一阶段参考清单。不要让普通构建自动接受新哈希。四个历史源码文件含混合换行，[Git 属性](../.gitattributes)保留其原始字节。

## 带许可声明的独立分发包

构建三套部署件后，在仓库根目录执行以下命令。打包器首先验证三份内层 ZIP 的原始摘要，拒绝使用不同压缩流生成的替代归档。

```sh
python -B -X utf8 build_tools/bundle.py
python -B -X utf8 build_tools/bundle.py --verify
```

生成的 `dist/CUHKSZ-TIDE-Ascend-Infra-phase1.zip` 含三份部署 ZIP、[LICENSE](../LICENSE)、[NOTICE](../NOTICE)、[第三方修改说明](../THIRD_PARTY_NOTICES.md)、[上游许可副本](../licenses/Apache-2.0.txt) 和 SHA256SUMS。外层清单只覆盖包内的七个有效载荷。`--verify` 用当前已审文件重新生成预期字节，在内存中与外层包逐字节比对。部署时按[部署指南](deployment.md)选择一套内层文件上传。

## 本地复核结果

Windows，CPython 3.12.14，zlib 1.3.2，PyYAML 6.0.5。按 Git 索引导出独立目录，不带历史包或已有 dist，执行 README 构建和只读验证。三套 ZIP 与原归档的 SHA-256 如下。

| 配置 | 挂载文件数 | SHA-256 |
| --- | ---: | --- |
| v12-k5 | 7 | `4585471023c4a4ac4911fe905b62800d2c6fac85e14bea50a98f264f5afda0a1` |
| v12-k4 | 7 | `47250aa1c6a24b147969e8b85c6695ed5a940789af4bcbdd135fc57c516da5d0` |
| v11-k4 | 6 | `669de4152d53f19f50d189df85cdc1cf2f0108678476f6e0f7582632a721660f` |

三个目录共 20 个文件均与对应历史快照一致，R3 的 ZIP 和实验文件摘要另与当时的部署清单一致。这验证了本地交付件与归档的关系，线上挂载未重新读取。CPython 3.14.2 的 zlib-ng 产生不同压缩流。如仅需核对解压内容，可在构建和验证时都显式传 `--allow-recompressed`。此时仍核对每个成员，不能声称 ZIP 字节相同。

| 验证 | 结果 |
| --- | --- |
| 基础测试 | 67 项，含外层分发包、路由、监控、配置拒绝、流水线故障、KV 与报告解析 |
| 评测工具 | 57 项，含本地分词器。无分词器时 56 项通过、1 项跳过 |
| CPU 加载与分派 | 8 项，另行检查 v11 六文件导入、pickle 与启动隔离 |
| port030 模块 | 34 项 CPU 合约测试 |
| R3 平铺包 | K5、K4 各 30 项，复用模块测试，另覆盖两 DP 和 8 种开关组合 |
| 参数及监控 | 三套 P、P headless、D 用原版参数解析工具和代表性参数定义通过。两套 v12 ZIP 的 API 0 采集、基线和退出检查通过 |
| 加载审计 | 16 EP rank 的 2,073,600 次远端辅助拒绝。32 次模拟读表，152,312,832 字节与上游一致。草稿回放覆盖 K3/4/5、两种旋转分支及六类故障注入 |
| 证据 | [启动与图](../evidence/verify.py)、[评测与实战](../benchmark/verify.py)复算通过。归档日志用迁移后的 R3 报告器重解析，27 条加载、32 份补热、19 个投机窗口 |

## 复核命令

先运行 README 的构建。基础检查使用本仓库和本地依赖。建议使用隔离环境。CPU Torch 可按环境预装，本次为 2.16.0+cpu，safetensors 0.8.0。监控生命周期单独使用带 FastAPI、HTTPX、prometheus-client 的 Python 3.14.2。依赖文件列出测试所需库，不替代设备镜像的运行依赖。

```sh
python -m pip install -r requirements-test.txt
python -B -X utf8 tools/check_tree.py
python -B -X utf8 tools/figures/render.py --check
python -B -X utf8 -m unittest discover -s tests
python -B -X utf8 -m unittest discover -s benchmark
```

### 可选上游回放

取 [vLLM v0.30.0 源码归档](https://github.com/vllm-project/vllm/archive/refs/tags/v0.30.0.tar.gz)和 [vLLM-Ascend v0.30.0 源码归档](https://github.com/vllm-project/vllm-ascend/archive/refs/tags/v0.30.0.tar.gz)，分别命名为 `v.tar.gz`、`a.tar.gz`。置于 `.local/upstream/`。使用可信来源，保留归档目录层级与源码原字节。[准备工具](../tools/prepare_sources.py) 固定两份归档摘要，仅提取测试所需的 10 个 Python 文件。托管方重新压缩后归档摘要可能不同，须复查版本和文件差异，不要直接跳过校验。以下为 Bash 示例，PowerShell 使用 `$env:变量名` 设置相同路径。

```sh
export DS41_SOURCES="$PWD/.local/upstream"
export DS41_SOURCE_030="$PWD/.local/source-030"
python -B -X utf8 tools/prepare_sources.py
python -B -X utf8 tests/check_parser.py
python -B -X utf8 -m unittest discover -s tests -p 'cpu_*.py'
python -B -X utf8 -m unittest discover -s src/port030 -t src
python -B -X utf8 tests/check_compact.py
python -B -X utf8 tests/verify.py --k 5
python -B -X utf8 tests/verify.py --k 4
python -B -X utf8 tests/check_monitor.py
```

### 可选模型索引回放

将获准使用的 1214 原版 `config.json` 放在 `DS41_SOURCES` 下，`DS41_INDEX` 指向本地原版索引。下列验证使用实际索引、上游分派和合成的小表或符号张量，不需要完整权重。完整分词器测试另设 `BENCHMARK_TOKENIZER` 指向匹配的 tokenizer.json。不要使用 `-O` 禁用断言。

```sh
export DS41_INDEX="$PWD/.local/model/quant_model_weights.safetensors.index.json"
python -B -X utf8 tests/audit.py
python -B -X utf8 tests/audit_cpu.py "$DS41_SOURCES/a.tar.gz" "$DS41_SOURCES/v.tar.gz" "$DS41_INDEX"
python -B -X utf8 tests/verify.py --k 5 --weights
```

## 公开树检查

[文档图表](figures.md)可以从仓库内的脱敏数据重新生成，使用上面的只读命令检查 SVG 是否同步。本地检查覆盖 Python 语法、相对链接与锚点、JSON 和 YAML 解析、许可全文、上游署名和四张验收截图的文件摘要。另对 Git 索引检查空白、绝对工作站路径、私网地址、常见凭据格式、真实请求标识和部署时间标记。校验只覆盖已审文件，外部 URL 没有逐条联网探测。忽略目录可能包含本地模型或上游测试缓存，不能把整个工作目录直接打包发布。

## 设备复验边界

本轮只做离线取证、构建和测试。未读取完整权重或校验全部分片，未在容器安装包，未发起在线请求。CPU 替身无法验证 NPU 编译产物、异步 HCCL/MC2、Host-UVA 真正注册、KV 写入一致性、生成质量、峰值内存或服务稳定性。镜像、模型、平台配置变动后，按[部署验收](deployment.md)和[回归顺序](benchmark.md)重新确认。
