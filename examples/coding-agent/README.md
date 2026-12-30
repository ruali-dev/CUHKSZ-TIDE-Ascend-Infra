# Coding Agent 实战源码

这四个浏览器项目由 DSH Lite 调用 TIDE 上的 DeepSeek-V4.1-Flash-1214 W4A8 生成，用于验证长上下文、多轮工具调用和多智能体并发。这里保留第一阶段交付的运行代码。运行作品无需模型服务或 Agent 环境。[实机截图与验收记录](../../docs/coding-agent.md)

| 项目 | 体验重点 | 启动方式 |
| --- | --- | --- |
| [SINGULARITY](singularity/) | 实时光线追踪与引力透镜。拖动视角、滚轮缩放，按 H 切换沉浸模式 | 见下方命令 |
| [星渊协议](astra-abyss/) | 任选初始武器，按 Enter 出击。WASD 移动，鼠标瞄准 | 打开 `astra-abyss/index.html` |
| [NEON BEATS](neon-beats/) | 8 轨、16 步音序器，Web Audio 实时合成鼓声。点击播放后可编辑节奏 | 打开 `neon-beats/index.html` |
| [寻路实验室](pathfinder/) | 双栏对比 A*、Dijkstra 和 BFS。绘制障碍或生成迷宫，观察探索范围和路径长度 | 打开 `pathfinder/index.html` |

星渊协议收录的是 DeepSeek 交付的桌面版。[在线试玩](https://abyss.ruali.cn/)另含后续由 Codex 完成的移动端适配。

## 运行 SINGULARITY

使用支持 WebGL 2 的浏览器和 Node.js 22.12+（本次验证使用 Node.js 24）。从仓库根目录运行以下命令，打开终端显示的本地地址。

```sh
cd examples/coding-agent/singularity
npm ci
npm exec -- vite --host 127.0.0.1
```

首次安装需从 npm 获取依赖。`npm run build` 会生成可由静态服务器托管的 `dist/`。依赖与字体许可见[第三方声明](../../THIRD_PARTY_NOTICES.md#coding-agent-实战项目)。
