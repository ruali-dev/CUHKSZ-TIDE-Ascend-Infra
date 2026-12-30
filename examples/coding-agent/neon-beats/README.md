# NEON BEATS · NB-16 电子音乐鼓机

一个零依赖、无需外部音频素材的浏览器鼓机。界面采用深色硬件设备与霓虹灯语言，所有声音均由 Web Audio API 实时合成。

![NEON BEATS](../../../docs/assets/agent/neon-beats.png)

## 运行

直接用现代浏览器打开 `index.html` 即可。也可以在当前目录启动一个静态服务器：

```bash
python -m http.server 8080 --bind 127.0.0.1
# 打开 http://127.0.0.1:8080
```

首次点击播放或试听音色时，浏览器会激活音频引擎（建议使用 Chrome / Edge / Firefox / Safari 的较新版本）。

## 功能

- **16 步节拍编辑器**：8 条乐器轨 × 16 步，点击即可点亮或熄灭步进；每 4 步为一拍，方便辨认小节。
- **8 种合成打击乐器**：底鼓、军鼓、拍手、闭镲、开镲、低通鼓、高通鼓、牛铃。
- **播放 / 暂停**：20 ms 前瞻调度器 + Web Audio 时钟，节拍稳定；空格键可随时切换。
- **BPM 与音量**：60–200 BPM 滑杆与微调按钮；主输出旋钮支持拖拽、滚轮、键盘方向键和双击复位，另附同步滑杆。
- **随机生成节奏**：按 House / Techno / 碎拍等律动模板组合底鼓、军鼓、拍手、镲片、通鼓与牛铃，结果可直接继续编辑。
- **实时音频频谱**：对数频率柱 + 峰值保持 + 动态波形，通过 `AnalyserNode` 读取真实输出信号，由 Canvas 逐帧绘制。
- **节拍同步动画**：当前步进高亮、触发脉冲、拍点指示灯、小节计数、主音量电平表，以及随拍点呼吸的播放键、品牌标记与频谱背景。
- **5 套预设节奏**：Neon Pulse、Midnight Drive、Warehouse、Electro Pop、Blackout Break。
- **轨道静音与试听**：点击乐器名称可单独试听音色，点击 `M` 可静音/取消静音整条轨道。

## 快捷键

| 按键 | 动作 |
| --- | --- |
| `Space` | 播放 / 暂停 |
| `R` | 随机生成节奏 |
| `1`–`5` | 切换预设节奏 |
| `↑` / `↓` / `←` / `→` | 当旋钮获得焦点时以 2% 步进调节音量 |
| `PageUp` / `PageDown` | 当旋钮获得焦点时以 10% 步进调节音量 |

## 技术说明

- 纯 HTML、CSS、JavaScript，无框架、无构建步骤、无网络请求。
- 鼓声由振荡器、滤波噪声、包络与音高扫频实时合成；主链为 `masterBus → gate → DynamicsCompressor → masterGain → AnalyserNode → destination`。
- 节拍调度使用 `setInterval` 做前瞻，具体发声时间交给 `AudioContext.currentTime`，避免定时器抖动影响律动。
- 界面动画由 `requestAnimationFrame` 驱动，并与调度器生成的视觉事件队列同步。

## 文件

| 文件 | 说明 |
| --- | --- |
| `index.html` | 页面结构与 SVG 图标 |
| `styles.css` | 深色设备风格、霓虹灯光、响应式布局与节拍动画 |
| `app.js` | 音序器、合成器引擎、预设/随机生成、Canvas 频谱与交互逻辑 |
