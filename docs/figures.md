# 图表与数据来源

[首页](../README.md)和技术文档共用一组自包含 SVG。生成器只需 Python 3.10+ 标准库，读取仓库内的 CSV、JSON 和工程时间线。不会连接推理服务。四张应用图片保留[验收原图](assets/agent/)，不参与图表渲染。

## 更新图表

在仓库根目录依次运行下列命令。先复核两组记录，再生成图表。`--check` 只在内存中生成，逐字节检查已提交文件。

```sh
python -B -X utf8 evidence/verify.py
python -B -X utf8 benchmark/verify.py
python -B -X utf8 tools/figures/render.py
python -B -X utf8 tools/figures/render.py --check
```

生成器会检查分组数、每档样本数、图轴范围和关键字段。加入新实验时，先确定要比较的指标和基线，再更新[分组与标注](../tools/figures/charts.py)。更改证据后应同时复核正文结论。不要用 `-O` 跳过断言。

## 如何读图

| 图 | 来源与计算 |
| --- | --- |
| [首页指标](assets/figures/highlights.svg) | 持续解码取 R3 的 32K 四次中位数，最大实际输入与命中数取四档检索，平均 TTFT 取亲和专项的两对 128K。各项来源见下表 |
| [单流解码](assets/figures/decode.svg) | [八批回归](../benchmark/data/regression.csv)。按版本和实际输入长度分组，保留输出 512 token 的四次成功请求。横坐标为持续解码速率，菱形为中位数，线段为最小至最大值。圆点沿纵向错开以便看清重叠样本，纵向距离没有数值含义 |
| [Worker 加载](assets/figures/loading.svg) | [逐进程加载数据](../evidence/loader.csv)。各取完整的 32 个 rank。墙钟和两张表前台等待是不同计时边界，不能相加。未将只有 27 条加载快照的 R3 并入对照 |
| [Triton 首步](assets/figures/cold.svg) | [首步数据](../evidence/first-step.csv)。每版每副本取一次首调度的八个 TP，CPU 调用时长由微秒转为秒，客户端的端到端等待另计 |
| [前缀复用](assets/figures/prefix.svg) | [亲和专项](../benchmark/data/affinity.csv)。按输入长度、实际 P 分组，核对会话相同后按请求序号取首次与重复请求。128K 两组分别取算术平均。图中没有推算缓存命中率 |
| [百万检索](assets/figures/context.svg) | [检索记录](../benchmark/data/context.json) 的 `retrieval` 数组。输入长度和目标偏移均除以 1,048,576，TTFT 使用独立的 500 秒刻度。每档一条，未混入重放批次 |
| [Agent 并发](assets/figures/agent.svg) | [请求区间](../benchmark/data/agent.csv)按 `[start_ms, end_ms)` 扫描，含未成功的入队请求。同一时刻的起止合并处理，曲线未平滑。橙色区域是[采样文件](../benchmark/data/agent-samples.json)指定的半小时，细线为 25 秒窗口起点。下图的点是七条流相对窗口起点的实测进度采样，不代表等量 token |
| [工程演进](assets/figures/timeline.svg) | [创建时间表](evolution.md#13-份服务配置)提供 13 个圆点的位置。部署事件和实战起止使用同文记录的时刻，两个日期共用北京时间 10–23 时的横轴，夜间省略 |
| [封面](assets/figures/cover.svg)与[系统架构](assets/figures/architecture.svg) | [矢量源文件](../tools/figures/system_art.py)手工布局。封面为四机八卡阵列示意，架构图按[节点角色和请求时序](architecture.md)绘制，连线不表示物理网络距离或带宽 |

## 图形约定

[绘图组件](../tools/figures/draw.py)使用统一的字号、配色和内置明暗色样式。拓扑中青色为 Prefill，蓝紫色为 Decode。实线标示请求和数据去向，虚线标示返回给 Router 的信息与输出。性能图使用各自的图例。GitHub 上可点开原图查看细节，正文和数据表提供同一结果的文本版本。
