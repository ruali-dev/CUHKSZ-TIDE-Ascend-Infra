# 第三方版权、许可与修改说明

CUHKSZ-TIDE-Ascend-Infra 由 ruali 主导开发和维护，使用 GPT 与 Codex 辅助实现、调试和文档整理。除另有标注外，项目中由 ruali 创作并有权授权的代码和文档采用 [Apache License 2.0](LICENSE)。下列上游材料保留原版权和许可。学校、平台、模型及第三方项目的名称仅用于标明技术背景和来源。

## 随源码或部署包分发的材料

下列上游文件均标注 `SPDX-License-Identifier: Apache-2.0` 和 `SPDX-FileCopyrightText: Copyright contributors to the vLLM project`。适用的[许可副本](licenses/Apache-2.0.txt)与项目根目录 LICENSE 内容相同。

### 旋转 Engram 门控

- 来源为 [vLLM-Ascend v0.34.0rc1 / engram_gate_a3.py](https://github.com/vllm-project/vllm-ascend/blob/v0.34.0rc1/vllm_ascend/ops/triton/engram_gate_a3.py)。
- `src/port030/gate/kernel.py` 原样引用该文件，包含上游的 Triton-Ascend LayerNorm 参考链接。原件与仓库文件的 SHA-256 均为 `e55246d3fd89c167baaa3032c0f6e3de45f9e5d14dc97eb3523dbcccc645802a`。
- ruali 在 `src/port030/gate/__init__.py` 中实现 910B A2 的实例绑定、形状检查和恢复逻辑。v12 平铺时将原内核放入按开关启用的条件块，保留署名、引用、内核体和类型标注。0.34.0rc1 仅是该内核的来源，运行框架仍为 0.30.0。

### 滑窗注意力槽位映射

- 来源为 [vLLM-Ascend v0.30.0 / packed_cache_slot_mapping.py](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/ops/triton/packed_cache_slot_mapping.py)。原件 SHA-256 为 `d1948b535f6e600512660ceae66f936db13344b94ca1392100d8b3db597677ea`。
- `src/port030/swa/kernel.py` 由 ruali 修改。针对 A2 非压缩 SWA 移除请求尾部过滤、压缩寻址和位置输入，在一次发射中写入 int32 二维坐标与 int64 平面槽位。负槽归一为 −1。文件头保留原 SPDX、版权及改编声明。改编件 SHA-256 为 `953f980bc18c1a91725534708ef1bea7ad1e8a64aac644bd9f02dec5e1e008e3`。
- `src/port030/swa/__init__.py` 为本项目的 builder 适配。它按物理组填充缓存，保留原 builder 的后续流程。

### 评测中的模板片段

`benchmark/retrieval.py` 的 PREFIX 和 SUFFIX 取自 [vLLM v0.30.0 / deepseek_v41_encoding.py](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/tokenizers/deepseek_v41_encoding.py) 的格式。ruali 将其限定为单轮用户输入、默认 high、无工具，用于校准 Token 长度。该文件未包含完整编码器、词表或模型。此片段仅在评测源码树中使用。

### 生成文件和再分发

`build_tools/stage.py` 在构建时合并源码，调整相对导入、局部命名与条件缩进。v12 K4 和 K5 的 `ds41_engram_v12/experimental.py` 都包含上述两份内核，按原模块分段标明来源。v11 K4 不包含它们。源码和部署件的版本对应关系由 `configs/reference.json` 记录。

核对 [vLLM v0.30.0](https://github.com/vllm-project/vllm/blob/v0.30.0/LICENSE)、[vLLM-Ascend v0.30.0](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/LICENSE)、[vLLM-Ascend v0.34.0rc1](https://github.com/vllm-project/vllm-ascend/blob/v0.34.0rc1/LICENSE) 三份源码归档后，根目录 LICENSE 均与所附副本逐字节一致。未发现适用于上述文件的额外 NOTICE。根目录 [NOTICE](NOTICE) 为本项目汇总的归属声明。

按 [Apache License 2.0 第 4 节](https://www.apache.org/licenses/LICENSE-2.0) 分发时，应随附许可证，保留适用声明，在修改过的文件中标明改动。独立分发部署件可使用 `build_tools/bundle.py` 生成的外层包，内含三套原始布局的 ZIP、许可与声明、SHA256SUMS。上传到平台时只取选定版本的内层挂载文件。

## 接口依赖与实验材料

| 组件 | 使用边界 |
| --- | --- |
| vLLM、vLLM-Ascend 0.30.0 | 权重迭代、ModelSlim、执行器、模型与图适配在运行时校验上游源码，并在限定范围内包装或重绑定。亲和策略参照 [DPLBAsyncMPClient](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/v1/engine/core_client.py) 计算负载，独立实现会话散列、阈值与回退。可选回放由使用者提供上游归档 |
| PyTorch、torch_npu、Triton Ascend、Mooncake、CANN、驱动及其他 Python 依赖 | 通过环境提供或按依赖声明安装，仓库和部署包均不捆绑其发行件 |
| DeepSeek-V4.1-Flash-1214 W4A8 | 仅提供校验清单、布局约束与调用方法。权重、配置原件、分词器和镜像均由使用者按各自许可取得 |
| DSH Lite 与独立网关 | 仅记录接口、合成示例和脱敏结果，未分发客户端、网关或用户对话 |

## Coding Agent 实战项目

[四个作品](examples/coding-agent/)由 DeepSeek-V4.1-Flash-1214 W4A8 在 DSH Lite 实战中生成。收录桌面版星渊协议、NEON BEATS 和寻路实验室的原生 HTML、CSS 和 JavaScript，未引入外部游戏素材或音频采样。在线试玩的移动端适配未并入本仓库。

SINGULARITY 保留原 [package.json](examples/coding-agent/singularity/package.json) 的 ISC 许可标记。下列组件由 npm 按[锁文件](examples/coding-agent/singularity/package-lock.json)安装，仓库不分发依赖目录、字体文件或构建产物。

| 用途 | 组件与锁定版本 | 许可 |
| --- | --- | --- |
| 渲染与后处理 | Three.js 0.188.0 | MIT |
| 字体 | JetBrains Mono 6.0.1、Manrope 6.0.0、Instrument Serif 6.0.0（均为 Fontsource 包版本） | SIL OFL 1.1 |
| 开发依赖 | Vite 8.4.6、playwright-core 1.66.1 | 分别为 MIT、Apache-2.0 |

另行分发 SINGULARITY 构建产物时，请一并保留 `three/LICENSE` 和三个 Fontsource 包各自的 `LICENSE`，其中包含字体版权声明。

本项目的授权仅覆盖有权授权的部分，不授予第三方商标、服务访问权或另行取得的外部资产的使用权。
