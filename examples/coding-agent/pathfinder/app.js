(function () {
  "use strict";

  /* ──────────────────────────────────────────────────────────
     Constants & small helpers
     ────────────────────────────────────────────────────────── */
  const COLS = 41;
  const ROWS = 23;
  const N = COLS * ROWS;
  const TAU = Math.PI * 2;
  const DIRS = [[0, -1], [1, 0], [0, 1], [-1, 0]];
  const ALGO_NAMES = { astar: "A*", dijkstra: "Dijkstra", bfs: "BFS" };
  const PATH_REVEAL_MS = 560;
  const UI_INTERVAL_MS = 45;
  const DPR_CAP = 2;

  function $(id) {
    return document.getElementById(id);
  }

  function idxOf(x, y) {
    return y * COLS + x;
  }

  function clamp(value, lo, hi) {
    return value < lo ? lo : value > hi ? hi : value;
  }

  function clamp01(value) {
    return value < 0 ? 0 : value > 1 ? 1 : value;
  }

  function easeOutCubic(t) {
    const u = 1 - clamp01(t);
    return 1 - u * u * u;
  }

  function isFinished(status) {
    return status === "done" || status === "unreachable";
  }

  /* ──────────────────────────────────────────────────────────
     Colour palette — cyan → blue → violet → rose
     ────────────────────────────────────────────────────────── */
  const COLOR_STOPS = [
    { t: 0.0, c: [36, 228, 255] },
    { t: 0.34, c: [77, 138, 255] },
    { t: 0.67, c: [157, 122, 255] },
    { t: 1.0, c: [255, 112, 188] }
  ];

  function colorRgbAt(t) {
    const x = clamp01(t);
    for (let i = 1; i < COLOR_STOPS.length; i += 1) {
      const right = COLOR_STOPS[i];
      if (x <= right.t) {
        const left = COLOR_STOPS[i - 1];
        const f = (x - left.t) / (right.t - left.t || 1);
        return [
          Math.round(left.c[0] + (right.c[0] - left.c[0]) * f),
          Math.round(left.c[1] + (right.c[1] - left.c[1]) * f),
          Math.round(left.c[2] + (right.c[2] - left.c[2]) * f)
        ];
      }
    }
    return COLOR_STOPS[COLOR_STOPS.length - 1].c;
  }

  function rgba(rgb, alpha) {
    return "rgba(" + rgb[0] + "," + rgb[1] + "," + rgb[2] + "," + alpha + ")";
  }

  /* ──────────────────────────────────────────────────────────
     Binary min-heap used by A* and Dijkstra
     ────────────────────────────────────────────────────────── */
  class MinHeap {
    constructor(compare) {
      this.items = [];
      this.compare = compare;
    }

    get size() {
      return this.items.length;
    }

    push(item) {
      const a = this.items;
      let i = a.length;
      a.push(item);
      while (i > 0) {
        const parent = (i - 1) >> 1;
        if (this.compare(a[parent], item) <= 0) break;
        a[i] = a[parent];
        i = parent;
      }
      a[i] = item;
    }

    pop() {
      const a = this.items;
      if (a.length === 0) return undefined;
      const top = a[0];
      const last = a.pop();
      if (a.length > 0) {
        let i = 0;
        while (true) {
          const left = (i << 1) + 1;
          if (left >= a.length) break;
          const right = left + 1;
          let child = left;
          if (right < a.length && this.compare(a[right], a[left]) < 0) child = right;
          if (this.compare(a[child], last) >= 0) break;
          a[i] = a[child];
          i = child;
        }
        a[i] = last;
      }
      return top;
    }
  }

  /* ──────────────────────────────────────────────────────────
     Shared state & DOM references
     ────────────────────────────────────────────────────────── */
  const state = {
    grid: new Uint8Array(N),
    start: { x: 1, y: 1 },
    goal: { x: COLS - 2, y: ROWS - 2 },
    phase: "idle", // idle | running | paused | done
    speed: 140,
    panels: [],
    drag: null,
    hover: null,
    lastUIUpdate: 0
  };

  const ui = {
    runBtn: $("runBtn"),
    runLabel: $("runLabel"),
    runIcon: $("runIcon"),
    speedRange: $("speedRange"),
    speedValue: $("speedValue"),
    mazeBtn: $("mazeBtn"),
    clearBtn: $("clearBtn"),
    resetBtn: $("resetBtn"),
    verdict: $("verdict"),
    keyA: $("keyA"),
    keyB: $("keyB"),
    cmpNodesA: $("cmpNodesA"),
    cmpNodesB: $("cmpNodesB"),
    cmpPathA: $("cmpPathA"),
    cmpPathB: $("cmpPathB"),
    cmpTimeA: $("cmpTimeA"),
    cmpTimeB: $("cmpTimeB"),
    cmpValNodesA: $("cmpValNodesA"),
    cmpValNodesB: $("cmpValNodesB"),
    cmpValPathA: $("cmpValPathA"),
    cmpValPathB: $("cmpValPathB"),
    cmpValTimeA: $("cmpValTimeA"),
    cmpValTimeB: $("cmpValTimeB"),
    winNodes: $("winNodes"),
    winPath: $("winPath"),
    winTime: $("winTime"),
    barNodesA: $("barNodesA"),
    barNodesB: $("barNodesB"),
    barPathA: $("barPathA"),
    barPathB: $("barPathB"),
    barTimeA: $("barTimeA"),
    barTimeB: $("barTimeB")
  };

  const ICONS = {
    play: '<svg viewBox="0 0 20 20" fill="none"><path d="M6.3 3.8l9.1 5.5a.7.7 0 0 1 0 1.2l-9.1 5.7a.7.7 0 0 1-1.1-.6V4.4a.7.7 0 0 1 1.1-.6Z" fill="currentColor"/></svg>',
    pause: '<svg viewBox="0 0 20 20" fill="none"><rect x="5.1" y="3.6" width="3.4" height="12.8" rx="1.2" fill="currentColor"/><rect x="11.5" y="3.6" width="3.4" height="12.8" rx="1.2" fill="currentColor"/></svg>',
    replay: '<svg viewBox="0 0 20 20" fill="none"><path d="M4.1 7.4A6.4 6.4 0 1 1 3.6 11" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/><path d="M3.8 3.9v3.8H7.6" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>'
  };

  function createRuntime() {
    return {
      trace: null,
      eventIndex: 0,
      accum: 0,
      visited: new Map(),
      frontier: new Set(),
      nodes: 0,
      path: [],
      pathAt: 0,
      elapsed: 0,
      status: "idle",
      lastCell: -1,
      lastAt: 0
    };
  }

  function createPanel(config) {
    const panel = {
      id: config.id,
      side: config.side,
      sideName: config.side === "left" ? "左侧" : "右侧",
      accentRgb: config.accentRgb,
      algo: config.algo,
      canvas: config.canvas,
      wrap: config.wrap,
      ctx: config.canvas.getContext("2d"),
      statusPill: config.statusPill,
      statusText: config.statusText,
      nodesEl: config.nodesEl,
      pathEl: config.pathEl,
      pathUnitEl: config.pathUnitEl,
      timeEl: config.timeEl,
      algoButtons: Array.from(config.panelEl.querySelectorAll(".algo-btn")),
      layout: { w: 0, h: 0, cell: 15, ox: 0, oy: 0 },
      dpr: 1,
      rt: createRuntime()
    };
    return panel;
  }

  state.panels = [
    createPanel({
      id: "left",
      side: "left",
      accentRgb: [59, 232, 255],
      algo: "astar",
      canvas: $("canvas-left"),
      wrap: $("wrap-left"),
      panelEl: $("panel-left"),
      statusPill: $("status-left"),
      statusText: $("statusText-left"),
      nodesEl: $("nodes-left"),
      pathEl: $("path-left"),
      pathUnitEl: $("pathUnit-left"),
      timeEl: $("time-left")
    }),
    createPanel({
      id: "right",
      side: "right",
      accentRgb: [178, 155, 255],
      algo: "dijkstra",
      canvas: $("canvas-right"),
      wrap: $("wrap-right"),
      panelEl: $("panel-right"),
      statusPill: $("status-right"),
      statusText: $("statusText-right"),
      nodesEl: $("nodes-right"),
      pathEl: $("path-right"),
      pathUnitEl: $("pathUnit-right"),
      timeEl: $("time-right")
    })
  ];

  /* ──────────────────────────────────────────────────────────
     Maze generation
     ────────────────────────────────────────────────────────── */
  function shuffledDirs() {
    const order = [0, 1, 2, 3];
    for (let i = order.length - 1; i > 0; i -= 1) {
      const j = Math.floor(Math.random() * (i + 1));
      const tmp = order[i];
      order[i] = order[j];
      order[j] = tmp;
    }
    return order;
  }

  function generateMaze() {
    state.grid.fill(1);
    const visited = new Uint8Array(N);
    const startIdx = idxOf(1, 1);
    const stack = [startIdx];
    state.grid[startIdx] = 0;
    visited[startIdx] = 1;

    while (stack.length > 0) {
      const cur = stack[stack.length - 1];
      const cx = cur % COLS;
      const cy = (cur - cx) / COLS;
      const order = shuffledDirs();
      let advanced = false;

      for (let k = 0; k < order.length; k += 1) {
        const dx = DIRS[order[k]][0];
        const dy = DIRS[order[k]][1];
        const nx = cx + dx * 2;
        const ny = cy + dy * 2;
        if (nx < 1 || nx > COLS - 2 || ny < 1 || ny > ROWS - 2) continue;
        const nextIdx = idxOf(nx, ny);
        if (visited[nextIdx]) continue;

        visited[nextIdx] = 1;
        state.grid[nextIdx] = 0;
        state.grid[idxOf(cx + dx, cy + dy)] = 0;
        stack.push(nextIdx);
        advanced = true;
        break;
      }

      if (!advanced) stack.pop();
    }

    // Braid a handful of walls to create loops and interesting route choices.
    let opened = 0;
    let guard = 0;
    while (opened < 16 && guard < 480) {
      guard += 1;
      const x = 1 + Math.floor(Math.random() * (COLS - 2));
      const y = 1 + Math.floor(Math.random() * (ROWS - 2));
      const i = idxOf(x, y);
      if (state.grid[i] === 1) {
        state.grid[i] = 0;
        opened += 1;
      }
    }

    state.start = { x: 1, y: 1 };
    state.goal = { x: COLS - 2, y: ROWS - 2 };
    state.grid[idxOf(state.start.x, state.start.y)] = 0;
    state.grid[idxOf(state.goal.x, state.goal.y)] = 0;
  }

  function clearGrid() {
    state.grid.fill(0);
    state.start = { x: 2, y: Math.floor(ROWS / 2) };
    state.goal = { x: COLS - 3, y: Math.floor(ROWS / 2) };
  }

  /* ──────────────────────────────────────────────────────────
     Search traces
     Each event represents one closed node plus the neighbours
     that were newly opened / relaxed during its expansion.
     ────────────────────────────────────────────────────────── */
  function heuristic(i) {
    const x = i % COLS;
    const y = (i - x) / COLS;
    return Math.abs(x - state.goal.x) + Math.abs(y - state.goal.y);
  }

  function restorePath(parent, s, g, found) {
    if (!found) return [];
    const path = [];
    let cur = g;
    let guard = N + 2;
    while (cur !== -1 && guard > 0) {
      guard -= 1;
      path.push(cur);
      if (cur === s) break;
      cur = parent[cur];
    }
    if (path[path.length - 1] !== s) return [];
    path.reverse();
    return path;
  }

  function buildBfsTrace(s, g) {
    const parent = new Int32Array(N).fill(-1);
    const seen = new Uint8Array(N);
    const queue = new Int32Array(N);
    let head = 0;
    let tail = 0;
    const events = [];
    let found = false;

    queue[tail] = s;
    tail += 1;
    seen[s] = 1;

    while (head < tail) {
      const cur = queue[head];
      head += 1;
      const added = [];
      events.push({ cell: cur, n: added });

      if (cur === g) {
        found = true;
        break;
      }

      const cx = cur % COLS;
      const cy = (cur - cx) / COLS;
      for (let k = 0; k < 4; k += 1) {
        const nx = cx + DIRS[k][0];
        const ny = cy + DIRS[k][1];
        if (nx < 0 || nx >= COLS || ny < 0 || ny >= ROWS) continue;
        const ni = ny * COLS + nx;
        if (state.grid[ni] || seen[ni]) continue;
        seen[ni] = 1;
        parent[ni] = cur;
        queue[tail] = ni;
        tail += 1;
        added.push(ni);
      }
    }

    return { events, path: restorePath(parent, s, g, found), found, nodes: events.length };
  }

  function buildWeightedTrace(s, g, astar) {
    const gScore = new Float64Array(N).fill(Infinity);
    const parent = new Int32Array(N).fill(-1);
    const closed = new Uint8Array(N);
    const events = [];
    let found = false;

    const heap = astar
      ? new MinHeap((a, b) => (a.f - b.f) || (a.h - b.h))
      : new MinHeap((a, b) => a.d - b.d);

    gScore[s] = 0;
    if (astar) {
      const h = heuristic(s);
      heap.push({ i: s, f: h, h: h });
    } else {
      heap.push({ i: s, d: 0 });
    }

    while (heap.size > 0) {
      const top = heap.pop();
      const cur = top.i;
      if (closed[cur]) continue;
      closed[cur] = 1;

      const added = [];
      events.push({ cell: cur, n: added });

      if (cur === g) {
        found = true;
        break;
      }

      const cx = cur % COLS;
      const cy = (cur - cx) / COLS;
      const curG = gScore[cur];

      for (let k = 0; k < 4; k += 1) {
        const nx = cx + DIRS[k][0];
        const ny = cy + DIRS[k][1];
        if (nx < 0 || nx >= COLS || ny < 0 || ny >= ROWS) continue;
        const ni = ny * COLS + nx;
        if (state.grid[ni] || closed[ni]) continue;

        const ng = curG + 1;
        if (ng < gScore[ni]) {
          gScore[ni] = ng;
          parent[ni] = cur;
          if (astar) {
            const h = heuristic(ni);
            heap.push({ i: ni, f: ng + h, h: h });
          } else {
            heap.push({ i: ni, d: ng });
          }
          added.push(ni);
        }
      }
    }

    return { events, path: restorePath(parent, s, g, found), found, nodes: events.length };
  }

  function buildTrace(algorithm, s, g) {
    if (algorithm === "bfs") return buildBfsTrace(s, g);
    if (algorithm === "dijkstra") return buildWeightedTrace(s, g, false);
    return buildWeightedTrace(s, g, true);
  }

  /* ──────────────────────────────────────────────────────────
     Simulation control
     ────────────────────────────────────────────────────────── */
  function resetRuntimes() {
    for (const p of state.panels) p.rt = createRuntime();
  }

  function resetSimulation() {
    state.phase = "idle";
    resetRuntimes();
    refreshUI(performance.now(), true);
  }

  function startComparison() {
    if (state.phase === "running") return;

    if (state.phase === "paused") {
      state.phase = "running";
      refreshUI(performance.now(), true);
      return;
    }

    resetRuntimes();
    const s = idxOf(state.start.x, state.start.y);
    const g = idxOf(state.goal.x, state.goal.y);

    for (const p of state.panels) {
      const rt = p.rt;
      rt.trace = buildTrace(p.algo, s, g);
      rt.status = "running";
      rt.frontier.add(s);
    }

    state.phase = "running";
    state.lastUIUpdate = 0;
    refreshUI(performance.now(), true);
  }

  function pauseComparison() {
    if (state.phase !== "running") return;
    state.phase = "paused";
    refreshUI(performance.now(), true);
  }

  function toggleRun() {
    if (state.phase === "running") pauseComparison();
    else startComparison();
  }

  function finishRuntime(rt, now) {
    rt.status = rt.trace.found ? "done" : "unreachable";
    rt.path = rt.trace.path;
    rt.pathAt = now;
    rt.nodes = rt.trace.nodes;
    rt.elapsed = Math.max(rt.elapsed, 0.01);
    rt.frontier.clear();
    rt.accum = 0;
  }

  function processEvent(rt, now) {
    const trace = rt.trace;
    const ev = trace.events[rt.eventIndex];
    rt.eventIndex += 1;

    rt.frontier.delete(ev.cell);
    rt.visited.set(ev.cell, { order: rt.eventIndex - 1, at: now });
    for (let k = 0; k < ev.n.length; k += 1) {
      const ni = ev.n[k];
      if (!rt.visited.has(ni)) rt.frontier.add(ni);
    }

    rt.nodes = rt.eventIndex;
    rt.lastCell = ev.cell;
    rt.lastAt = now;
  }

  function stepSimulation(dt, now) {
    const rate = state.speed / 1000; // nodes per millisecond
    const frameSteps = dt * rate;

    for (const p of state.panels) {
      const rt = p.rt;
      if (rt.status !== "running") continue;

      const events = rt.trace.events;
      const remaining = events.length - rt.eventIndex;
      const willFinish = rt.accum + frameSteps >= remaining;

      if (willFinish) {
        const needed = Math.max(0, remaining - rt.accum);
        rt.elapsed += Math.min(dt, needed / rate);
      } else {
        rt.elapsed += dt;
      }

      rt.accum += frameSteps;
      let count = Math.min(remaining, Math.floor(rt.accum));
      rt.accum -= count;

      while (count > 0) {
        processEvent(rt, now);
        count -= 1;
      }

      if (rt.eventIndex >= events.length) {
        finishRuntime(rt, now);
      }
    }

    if (state.phase === "running" && state.panels.every((p) => p.rt.status !== "running")) {
      state.phase = "done";
      refreshUI(now, true);
    }
  }

  /* ──────────────────────────────────────────────────────────
     DOM updates
     ────────────────────────────────────────────────────────── */
  function panelLabel(p) {
    return p.sideName + " " + ALGO_NAMES[p.algo];
  }

  function updateRunButton() {
    let label;
    let icon;
    if (state.phase === "running") {
      label = "暂停对比";
      icon = ICONS.pause;
    } else if (state.phase === "paused") {
      label = "继续对比";
      icon = ICONS.play;
    } else if (state.phase === "done") {
      label = "重新运行";
      icon = ICONS.replay;
    } else {
      label = "开始对比";
      icon = ICONS.play;
    }
    ui.runLabel.textContent = label;
    ui.runBtn.setAttribute("aria-label", label);
    if (ui.runIcon.dataset.icon !== icon) {
      ui.runIcon.dataset.icon = icon;
      ui.runIcon.innerHTML = icon;
    }
    ui.runBtn.classList.toggle("is-paused", state.phase === "running");
    ui.runBtn.classList.toggle("is-resume", state.phase === "paused");
  }

  function updateSpeedUI() {
    const min = Number(ui.speedRange.min);
    const max = Number(ui.speedRange.max);
    const pct = ((state.speed - min) / (max - min)) * 100;
    ui.speedRange.style.setProperty("--pct", pct.toFixed(1) + "%");
    ui.speedValue.innerHTML = state.speed + " <small>节点/秒</small>";
  }

  function updatePanelUI(p) {
    const rt = p.rt;
    const paused = state.phase === "paused" && rt.status === "running";
    const visualStatus = paused ? "paused" : rt.status;
    let statusLabel;

    if (visualStatus === "idle") {
      statusLabel = "待运行";
    } else if (visualStatus === "running") {
      const total = rt.trace ? Math.max(1, rt.trace.events.length) : 1;
      const pct = Math.min(100, Math.round((rt.eventIndex / total) * 100));
      statusLabel = "搜索中 · " + pct + "%";
    } else if (visualStatus === "paused") {
      statusLabel = "已暂停";
    } else if (visualStatus === "done") {
      statusLabel = "已抵达";
    } else {
      statusLabel = "路径不可达";
    }

    if (p.statusPill.dataset.status !== visualStatus) {
      p.statusPill.dataset.status = visualStatus;
    }
    if (p.statusText.textContent !== statusLabel) p.statusText.textContent = statusLabel;

    const nodesText = String(rt.nodes);
    if (p.nodesEl.textContent !== nodesText) p.nodesEl.textContent = nodesText;

    let pathText = "—";
    let pathUnit = "步";
    let pathClass = "";
    if (rt.status === "done") {
      pathText = String(Math.max(0, rt.path.length - 1));
    } else if (rt.status === "unreachable") {
      pathText = "不可达";
      pathUnit = "";
      pathClass = "is-na";
    } else if (rt.status === "idle") {
      pathClass = "is-dim";
    }

    if (p.pathEl.textContent !== pathText) p.pathEl.textContent = pathText;
    if (p.pathUnitEl.textContent !== pathUnit) p.pathUnitEl.textContent = pathUnit;
    p.pathEl.classList.toggle("is-na", pathClass === "is-na");
    p.pathEl.classList.toggle("is-dim", pathClass === "is-dim");

    const timeText = (rt.elapsed / 1000).toFixed(2);
    if (p.timeEl.textContent !== timeText) p.timeEl.textContent = timeText;
  }

  function setBadge(el, result, phase) {
    let text = "对比中";
    let cls = "is-live";

    if (result === null || result === undefined) {
      if (phase === "idle") {
        text = "等待";
        cls = "";
      } else if (phase === "paused") {
        text = "已暂停";
        cls = "";
      } else if (phase === "done") {
        text = "完成";
        cls = "";
      }
    } else if (result === "a" || result === "b") {
      text = el.dataset.winText || "领先";
      cls = "is-win";
    } else if (result === "tie") {
      text = "持平";
      cls = "is-tie";
    } else if (result === "bad") {
      text = "均不可达";
      cls = "is-bad";
    }

    if (el.textContent !== text) el.textContent = text;
    el.classList.toggle("is-live", cls === "is-live");
    el.classList.toggle("is-win", cls === "is-win");
    el.classList.toggle("is-tie", cls === "is-tie");
    el.classList.toggle("is-bad", cls === "is-bad");
  }

  function setMetricValue(el, text, opts) {
    const options = opts || {};
    if (el.textContent !== text) el.textContent = text;
    el.classList.toggle("is-na", Boolean(options.na));
    el.classList.toggle("is-dim", Boolean(options.dim));
  }

  function setWinnerClass(el, isWinner) {
    el.classList.toggle("winner", Boolean(isWinner));
  }

  function setBar(el, value, maxValue) {
    let pct = 0;
    if (Number.isFinite(value) && Number.isFinite(maxValue) && maxValue > 0 && value > 0) {
      pct = Math.max(3, (value / maxValue) * 100);
    }
    const width = pct.toFixed(1) + "%";
    if (el.style.width !== width) el.style.width = width;
  }

  function updateDockUI() {
    const a = state.panels[0];
    const b = state.panels[1];
    const ra = a.rt;
    const rb = b.rt;
    const phase = state.phase;
    const bothFinished = isFinished(ra.status) && isFinished(rb.status);
    const finishedA = isFinished(ra.status);
    const finishedB = isFinished(rb.status);

    ui.keyA.textContent = ALGO_NAMES[a.algo];
    ui.keyB.textContent = ALGO_NAMES[b.algo];

    // Path values: undefined = not known yet, null = unreachable, number = steps.
    const pathA = ra.status === "done" ? Math.max(0, ra.path.length - 1) : ra.status === "unreachable" ? null : undefined;
    const pathB = rb.status === "done" ? Math.max(0, rb.path.length - 1) : rb.status === "unreachable" ? null : undefined;

    setMetricValue(ui.cmpNodesA, String(ra.nodes));
    setMetricValue(ui.cmpNodesB, String(rb.nodes));

    if (pathA === undefined) setMetricValue(ui.cmpPathA, "—", { dim: true });
    else if (pathA === null) setMetricValue(ui.cmpPathA, "不可达", { na: true });
    else setMetricValue(ui.cmpPathA, String(pathA));

    if (pathB === undefined) setMetricValue(ui.cmpPathB, "—", { dim: true });
    else if (pathB === null) setMetricValue(ui.cmpPathB, "不可达", { na: true });
    else setMetricValue(ui.cmpPathB, String(pathB));

    const timeA = ra.elapsed / 1000;
    const timeB = rb.elapsed / 1000;
    setMetricValue(ui.cmpTimeA, timeA.toFixed(2));
    setMetricValue(ui.cmpTimeB, timeB.toFixed(2));

    // Determine winners only when both panels are finished.
    let resNodes = null;
    let resPath = null;
    let resTime = null;

    if (bothFinished) {
      resNodes = ra.nodes === rb.nodes ? "tie" : ra.nodes < rb.nodes ? "a" : "b";

      if (pathA !== null && pathB !== null) {
        resPath = pathA === pathB ? "tie" : pathA < pathB ? "a" : "b";
      } else if (pathA !== null) {
        resPath = "a";
      } else if (pathB !== null) {
        resPath = "b";
      } else {
        resPath = "bad";
      }

      const diff = ra.elapsed - rb.elapsed;
      resTime = Math.abs(diff) < 6 ? "tie" : diff < 0 ? "a" : "b";
    }

    ui.winNodes.dataset.winText = "更少";
    ui.winPath.dataset.winText = "更短";
    ui.winTime.dataset.winText = "更快";
    setBadge(ui.winNodes, resNodes, phase);
    setBadge(ui.winPath, resPath, phase);
    setBadge(ui.winTime, resTime, phase);

    setWinnerClass(ui.cmpValNodesA, resNodes === "a" || resNodes === "tie");
    setWinnerClass(ui.cmpValNodesB, resNodes === "b" || resNodes === "tie");
    setWinnerClass(ui.cmpValPathA, resPath === "a" || resPath === "tie");
    setWinnerClass(ui.cmpValPathB, resPath === "b" || resPath === "tie");
    setWinnerClass(ui.cmpValTimeA, resTime === "a" || resTime === "tie");
    setWinnerClass(ui.cmpValTimeB, resTime === "b" || resTime === "tie");

    const nodesMax = Math.max(ra.nodes, rb.nodes);
    setBar(ui.barNodesA, ra.nodes, nodesMax);
    setBar(ui.barNodesB, rb.nodes, nodesMax);

    const pathMax = Math.max(pathA === null || pathA === undefined ? 0 : pathA, pathB === null || pathB === undefined ? 0 : pathB);
    setBar(ui.barPathA, pathA === null || pathA === undefined ? 0 : pathA, pathMax);
    setBar(ui.barPathB, pathB === null || pathB === undefined ? 0 : pathB, pathMax);

    const timeMax = Math.max(ra.elapsed, rb.elapsed);
    setBar(ui.barTimeA, ra.elapsed, timeMax);
    setBar(ui.barTimeB, rb.elapsed, timeMax);

    let verdict;
    if (phase === "idle") {
      verdict = "绘制障碍或生成迷宫，点击「开始对比」观察两种算法同场竞速。";
    } else if (phase === "paused") {
      verdict = "对比已暂停 · " + panelLabel(a) + " 已探索 <strong>" + ra.nodes + "</strong> 个节点，"
        + panelLabel(b) + " 已探索 <strong>" + rb.nodes + "</strong> 个节点。";
    } else if (phase === "running") {
      if (finishedA && !finishedB) {
        verdict = "<strong>" + panelLabel(a) + "</strong> 已完成搜索，" + panelLabel(b) + " 仍在推进…";
      } else if (finishedB && !finishedA) {
        verdict = "<strong>" + panelLabel(b) + "</strong> 已完成搜索，" + panelLabel(a) + " 仍在推进…";
      } else if (ra.nodes === rb.nodes) {
        verdict = "双路搜索同速推进中 · 两边均已探索 <strong>" + ra.nodes + "</strong> 个节点。";
      } else {
        const leader = ra.nodes < rb.nodes ? a : b;
        const trailing = leader === a ? b : a;
        const leaderNodes = leader.rt.nodes;
        const trailingNodes = trailing.rt.nodes;
        verdict = "双路搜索同速推进中 · <strong>" + panelLabel(leader) + "</strong> 暂以 "
          + leaderNodes + " 个节点领先（" + trailingNodes + " 个）。";
      }
    } else {
      const reachableA = ra.status === "done";
      const reachableB = rb.status === "done";

      if (!reachableA && !reachableB) {
        verdict = "两种算法均未找到可行路径，清除部分障碍后再试一次。";
      } else if (reachableA !== reachableB) {
        const good = reachableA ? a : b;
        const bad = reachableA ? b : a;
        verdict = "<strong>" + panelLabel(good) + "</strong> 成功抵达终点；" + panelLabel(bad) + " 未找到可行路径。";
      } else {
        const pathEqual = pathA === pathB;
        if (ra.nodes !== rb.nodes) {
          const leader = ra.nodes < rb.nodes ? a : b;
          const fewer = Math.abs(ra.nodes - rb.nodes);
          const pct = Math.round((fewer / Math.max(ra.nodes, rb.nodes)) * 100);
          const pathPart = pathEqual
            ? "路径长度一致"
            : "路径长度分别为 " + pathA + " 步与 " + pathB + " 步";
          verdict = "<strong>" + panelLabel(leader) + "</strong> 少探索 " + fewer + " 个节点（−" + pct + "%），" + pathPart + "。";
        } else if (Math.abs(ra.elapsed - rb.elapsed) >= 6) {
          const leader = ra.elapsed < rb.elapsed ? a : b;
          verdict = "两者探索节点数相同，" + (pathEqual ? "路径长度一致，" : "")
            + "<strong>" + panelLabel(leader) + "</strong> 用时更短。";
        } else {
          verdict = "两种算法探索节点数相同" + (pathEqual ? "，路径长度一致" : "") + "，表现相当。";
        }
      }
    }

    if (ui.verdict.dataset.text !== verdict) {
      ui.verdict.dataset.text = verdict;
      ui.verdict.innerHTML = verdict;
    }
  }

  function refreshUI(now, force) {
    if (!force && now - state.lastUIUpdate < UI_INTERVAL_MS) return;
    state.lastUIUpdate = now;
    updateRunButton();
    for (const p of state.panels) updatePanelUI(p);
    updateDockUI();
  }

  /* ──────────────────────────────────────────────────────────
     Canvas sizing
     ────────────────────────────────────────────────────────── */
  function resizePanelCanvas(p) {
    const rect = p.wrap.getBoundingClientRect();
    if (rect.width < 4 || rect.height < 4) return;

    const dpr = Math.min(window.devicePixelRatio || 1, DPR_CAP);
    const w = rect.width;
    const h = rect.height;
    p.canvas.width = Math.round(w * dpr);
    p.canvas.height = Math.round(h * dpr);
    p.dpr = dpr;

    // Reserve a slim band for the labels floating above the grid.
    const compact = w < 500;
    const topPad = compact ? 34 : 37;
    const sidePad = compact ? 4 : 12;
    const bottomPad = compact ? 6 : 9;
    const cell = Math.max(5, Math.floor(Math.min(
      (w - sidePad * 2) / COLS,
      (h - topPad - bottomPad) / ROWS
    )));
    const gridW = cell * COLS;
    const gridH = cell * ROWS;
    const ox = Math.floor((w - gridW) / 2);
    const oy = topPad + Math.floor((h - topPad - bottomPad - gridH) / 2);

    p.layout = { w: w, h: h, cell: cell, ox: ox, oy: oy };
  }

  /* ──────────────────────────────────────────────────────────
     Canvas drawing helpers
     ────────────────────────────────────────────────────────── */
  function roundRectPath(ctx, x, y, w, h, r) {
    const radius = Math.min(r, w * 0.5, h * 0.5);
    ctx.beginPath();
    ctx.moveTo(x + radius, y);
    ctx.arcTo(x + w, y, x + w, y + h, radius);
    ctx.arcTo(x + w, y + h, x, y + h, radius);
    ctx.arcTo(x, y + h, x, y, radius);
    ctx.arcTo(x, y, x + w, y, radius);
    ctx.closePath();
  }

  function tracePolyline(ctx, pts) {
    ctx.beginPath();
    ctx.moveTo(pts[0][0], pts[0][1]);
    for (let i = 1; i < pts.length; i += 1) {
      ctx.lineTo(pts[i][0], pts[i][1]);
    }
  }

  function buildPathPoints(path, cell, ox, oy) {
    const pts = [];
    for (let i = 0; i < path.length; i += 1) {
      const idx = path[i];
      const x = idx % COLS;
      const y = (idx - x) / COLS;
      pts.push([ox + (x + 0.5) * cell, oy + (y + 0.5) * cell]);
    }
    return pts;
  }

  function truncatePolyline(pts, progress) {
    if (pts.length <= 1 || progress >= 1) return pts.slice();
    if (progress <= 0) return [];

    let total = 0;
    const lengths = [];
    for (let i = 1; i < pts.length; i += 1) {
      const dx = pts[i][0] - pts[i - 1][0];
      const dy = pts[i][1] - pts[i - 1][1];
      const len = Math.hypot(dx, dy);
      lengths.push(len);
      total += len;
    }

    let remaining = total * progress;
    const out = [pts[0]];
    for (let i = 1; i < pts.length; i += 1) {
      const len = lengths[i - 1];
      if (len <= remaining) {
        out.push(pts[i]);
        remaining -= len;
      } else {
        const f = len > 0 ? remaining / len : 0;
        out.push([
          pts[i - 1][0] + (pts[i][0] - pts[i - 1][0]) * f,
          pts[i - 1][1] + (pts[i][1] - pts[i - 1][1]) * f
        ]);
        break;
      }
    }
    return out;
  }

  function polylineLength(pts) {
    let total = 0;
    for (let i = 1; i < pts.length; i += 1) {
      total += Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
    }
    return total;
  }

  function pointOnPolyline(pts, distance) {
    let remaining = distance;
    for (let i = 1; i < pts.length; i += 1) {
      const dx = pts[i][0] - pts[i - 1][0];
      const dy = pts[i][1] - pts[i - 1][1];
      const len = Math.hypot(dx, dy);
      if (remaining <= len || i === pts.length - 1) {
        const f = len > 0 ? clamp01(remaining / len) : 0;
        return { x: pts[i - 1][0] + dx * f, y: pts[i - 1][1] + dy * f };
      }
      remaining -= len;
    }
    return { x: pts[0][0], y: pts[0][1] };
  }

  function drawEndpoint(ctx, cx, cy, cell, type, now, dragging) {
    const start = type === "start";
    const rgb = start ? [66, 242, 197] : [255, 102, 143];
    const accent = start ? "#42f2c5" : "#ff668f";
    const pulse = 0.5 + 0.5 * Math.sin(now * 0.0032 + (start ? 0 : 1.8));

    // Soft halo around the endpoint.
    ctx.save();
    ctx.globalCompositeOperation = "lighter";
    const halo = ctx.createRadialGradient(cx, cy, cell * 0.18, cx, cy, cell * (dragging ? 1.95 : 1.7));
    halo.addColorStop(0, rgba(rgb, 0.23 + 0.07 * pulse));
    halo.addColorStop(1, rgba(rgb, 0));
    ctx.fillStyle = halo;
    ctx.beginPath();
    ctx.arc(cx, cy, cell * (dragging ? 1.95 : 1.7), 0, TAU);
    ctx.fill();
    ctx.restore();

    // Breathing orbit ring.
    ctx.save();
    ctx.strokeStyle = rgba(rgb, 0.25 + 0.18 * pulse);
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.arc(cx, cy, cell * (0.82 + 0.075 * pulse + (dragging ? 0.05 : 0)), 0, TAU);
    ctx.stroke();
    ctx.restore();

    const size = cell * (dragging ? 0.84 : 0.76);
    const x = cx - size * 0.5;
    const y = cy - size * 0.5;
    const radius = cell * 0.235;

    const body = ctx.createLinearGradient(x, y, x + size, y + size);
    if (start) {
      body.addColorStop(0, "#a3ffe7");
      body.addColorStop(0.45, "#3aecc3");
      body.addColorStop(1, "#08a092");
    } else {
      body.addColorStop(0, "#ffd09c");
      body.addColorStop(0.45, "#ff789f");
      body.addColorStop(1, "#d94374");
    }

    ctx.save();
    ctx.shadowColor = accent;
    ctx.shadowBlur = cell * (0.85 + 0.22 * pulse);
    roundRectPath(ctx, x, y, size, size, radius);
    ctx.fillStyle = body;
    ctx.fill();
    ctx.shadowBlur = 0;
    ctx.strokeStyle = "rgba(255,255,255,0.56)";
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.restore();

    // Glyph: "play" triangle for start, flag for goal.
    ctx.save();
    ctx.fillStyle = "rgba(3,23,28,0.82)";
    if (start) {
      ctx.beginPath();
      ctx.moveTo(cx - size * 0.13, cy - size * 0.2);
      ctx.lineTo(cx + size * 0.23, cy);
      ctx.lineTo(cx - size * 0.13, cy + size * 0.2);
      ctx.closePath();
      ctx.fill();
    } else {
      const px = cx - size * 0.13;
      ctx.strokeStyle = "rgba(3,23,28,0.82)";
      ctx.lineWidth = Math.max(1.3, size * 0.105);
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(px, cy - size * 0.22);
      ctx.lineTo(px, cy + size * 0.23);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(px + size * 0.02, cy - size * 0.21);
      ctx.lineTo(px + size * 0.36, cy - size * 0.11);
      ctx.lineTo(px + size * 0.02, cy + size * 0.01);
      ctx.closePath();
      ctx.fill();
    }
    ctx.restore();
  }

  function drawPanel(p, now) {
    const ctx = p.ctx;
    const layout = p.layout;
    const w = layout.w;
    const h = layout.h;
    if (w < 2 || h < 2) return;

    ctx.setTransform(p.dpr, 0, 0, p.dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const cell = layout.cell;
    const ox = layout.ox;
    const oy = layout.oy;
    const gap = Math.max(1.35, Math.min(3.5, cell * 0.15));
    const size = cell - gap;
    const radius = Math.min(6.5, Math.max(2.1, cell * 0.24));
    const sIdx = idxOf(state.start.x, state.start.y);
    const gIdx = idxOf(state.goal.x, state.goal.y);
    const rt = p.rt;

    // 1 ── Base cells and walls
    for (let idx = 0; idx < N; idx += 1) {
      const gx = idx % COLS;
      const gy = (idx - gx) / COLS;
      const sx = ox + gx * cell + gap * 0.5;
      const sy = oy + gy * cell + gap * 0.5;

      if (state.grid[idx]) {
        roundRectPath(ctx, sx, sy, size, size, radius);
        ctx.fillStyle = "#111d39";
        ctx.fill();
        ctx.strokeStyle = "rgba(112,139,230,0.24)";
        ctx.lineWidth = 1;
        ctx.stroke();

        // Thin top-edge sheen gives walls a tactile, machined feel.
        if (cell >= 10) {
          ctx.beginPath();
          ctx.moveTo(sx + radius * 0.8, sy + 1.2);
          ctx.lineTo(sx + size - radius * 0.8, sy + 1.2);
          ctx.strokeStyle = "rgba(177,198,255,0.1)";
          ctx.stroke();
        }
      } else {
        roundRectPath(ctx, sx, sy, size, size, radius);
        ctx.fillStyle = "rgba(19,33,63,0.56)";
        ctx.fill();
      }
    }

    // 2 ── Closed / expanded nodes, coloured by search order
    const totalEvents = rt.trace ? Math.max(1, rt.trace.events.length) : 1;
    if (rt.visited.size > 0) {
      rt.visited.forEach((info, idx) => {
        if (idx === sIdx || idx === gIdx || state.grid[idx]) return;
        const gx = idx % COLS;
        const gy = (idx - gx) / COLS;
        const sx = ox + gx * cell + gap * 0.5;
        const sy = oy + gy * cell + gap * 0.5;
        const cx = sx + size * 0.5;
        const cy = sy + size * 0.5;

        const t = clamp01((info.order + 0.5) / totalEvents);
        const age = Math.max(0, now - info.at);
        const pop = clamp01(age / 250);
        const eased = 1 - Math.pow(1 - pop, 3);
        const wave = 0.5 + 0.5 * Math.sin(gx * 0.52 + gy * 0.4 - now * 0.0019 + t * 9);
        const rgb = colorRgbAt(t);

        ctx.save();
        if (pop < 1) {
          const s = 0.7 + 0.3 * eased;
          ctx.translate(cx, cy);
          ctx.scale(s, s);
          ctx.translate(-cx, -cy);
        }
        ctx.shadowColor = rgba(rgb, 0.55 * eased);
        ctx.shadowBlur = pop < 1 ? 18 * (1 - pop) : 4 + 5 * wave;
        ctx.fillStyle = rgba(rgb, 0.21 + 0.5 * eased + 0.075 * wave);
        roundRectPath(ctx, sx, sy, size, size, radius);
        ctx.fill();

        // Moving diagonal light bands ride over the colour gradient.
        ctx.shadowBlur = 0;
        ctx.fillStyle = "rgba(255,255,255," + (0.025 + 0.105 * wave).toFixed(3) + ")";
        roundRectPath(ctx, sx, sy, size, size, radius);
        ctx.fill();
        ctx.restore();
      });
    }

    // 3 ── Travelling glow around the node most recently expanded
    if (rt.lastCell >= 0 && (rt.status === "running" || rt.status === "paused")) {
      const fade = clamp01(1 - (now - rt.lastAt) / 680);
      if (fade > 0) {
        const lx = rt.lastCell % COLS;
        const ly = (rt.lastCell - lx) / COLS;
        const cx = ox + (lx + 0.5) * cell;
        const cy = oy + (ly + 0.5) * cell;
        const r = cell * 3.7;
        const glow = ctx.createRadialGradient(cx, cy, 0, cx, cy, r);
        glow.addColorStop(0, "rgba(133,236,255," + (0.3 * fade).toFixed(3) + ")");
        glow.addColorStop(0.36, "rgba(96,154,255," + (0.14 * fade).toFixed(3) + ")");
        glow.addColorStop(1, "rgba(96,154,255,0)");
        ctx.save();
        ctx.globalCompositeOperation = "lighter";
        ctx.fillStyle = glow;
        ctx.beginPath();
        ctx.arc(cx, cy, r, 0, TAU);
        ctx.fill();
        ctx.restore();
      }
    }

    // 4 ── Open frontier cells pulse at the leading edge
    if (rt.frontier.size > 0) {
      const tEst = clamp01((rt.eventIndex + 0.5) / totalEvents);
      rt.frontier.forEach((idx) => {
        if (idx === sIdx || idx === gIdx || state.grid[idx] || rt.visited.has(idx)) return;
        const gx = idx % COLS;
        const gy = (idx - gx) / COLS;
        const sx = ox + gx * cell + gap * 0.5;
        const sy = oy + gy * cell + gap * 0.5;
        const pulse = 0.5 + 0.5 * Math.sin(now * 0.0062 + gx * 0.8 + gy * 0.55);
        const rgb = colorRgbAt(tEst);

        ctx.save();
        ctx.shadowColor = rgba(rgb, 0.8);
        ctx.shadowBlur = 6 + 8 * pulse;
        ctx.fillStyle = rgba(rgb, 0.43 + 0.28 * pulse);
        roundRectPath(ctx, sx, sy, size, size, radius);
        ctx.fill();
        ctx.shadowBlur = 0;
        ctx.strokeStyle = "rgba(236,250,255," + (0.2 + 0.3 * pulse).toFixed(3) + ")";
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.restore();
      });
    }

    // 5 ── Final path: layered neon glow, bright core, flowing pulse
    if (rt.status === "done" && rt.path.length > 1) {
      const rawProgress = clamp01((now - rt.pathAt) / PATH_REVEAL_MS);
      const progress = easeOutCubic(rawProgress);
      const fullPts = buildPathPoints(rt.path, cell, ox, oy);
      const pts = truncatePolyline(fullPts, progress);

      if (pts.length > 1) {
        const first = pts[0];
        const last = pts[pts.length - 1];
        const grad = ctx.createLinearGradient(first[0], first[1], last[0], last[1]);
        grad.addColorStop(0, "#5ff2ff");
        grad.addColorStop(0.38, "#8ec5ff");
        grad.addColorStop(0.72, "#c2a4ff");
        grad.addColorStop(1, "#ff93d2");

        ctx.save();
        ctx.globalCompositeOperation = "lighter";
        ctx.lineCap = "round";
        ctx.lineJoin = "round";

        // Wide atmospheric bloom.
        tracePolyline(ctx, pts);
        ctx.strokeStyle = grad;
        ctx.globalAlpha = 0.17;
        ctx.lineWidth = cell * 0.82;
        ctx.shadowColor = "#3de8ff";
        ctx.shadowBlur = cell * 1.25;
        ctx.stroke();

        // Mid neon tube.
        ctx.globalAlpha = 0.72;
        ctx.lineWidth = cell * 0.36;
        ctx.shadowBlur = cell * 0.85;
        ctx.stroke();

        // White-hot core.
        ctx.globalAlpha = 1;
        ctx.strokeStyle = "rgba(255,255,255,0.96)";
        ctx.lineWidth = Math.max(1.6, cell * 0.13);
        ctx.shadowColor = "#ffffff";
        ctx.shadowBlur = Math.max(4, cell * 0.35);
        ctx.stroke();

        // Moving dashes suggest direction of travel.
        tracePolyline(ctx, pts);
        ctx.setLineDash([cell * 0.24, cell * 1.7]);
        ctx.lineDashOffset = -now * 0.052;
        ctx.globalAlpha = 0.85;
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = Math.max(1.3, cell * 0.12);
        ctx.shadowColor = "#a2f5ff";
        ctx.shadowBlur = cell * 0.55;
        ctx.stroke();
        ctx.setLineDash([]);

        // A few light motes travelling along the wire.
        const length = polylineLength(pts);
        for (let i = 0; i < 3; i += 1) {
          const f = (now * 0.0002 + i / 3) % 1;
          const pt = pointOnPolyline(pts, f * length);
          ctx.globalAlpha = 0.95;
          ctx.fillStyle = "#ffffff";
          ctx.shadowColor = "#74f1ff";
          ctx.shadowBlur = cell * 1.05;
          ctx.beginPath();
          ctx.arc(pt.x, pt.y, Math.max(1.4, cell * 0.14), 0, TAU);
          ctx.fill();
        }
        ctx.restore();
      }
    }

    // 6 ── Hover / drag target outline
    if (state.hover && state.hover.panelId === p.id) {
      const hx = state.hover.x;
      const hy = state.hover.y;
      const sx = ox + hx * cell + gap * 0.5;
      const sy = oy + hy * cell + gap * 0.5;
      const drag = state.drag && state.drag.panelId === p.id ? state.drag : null;
      let invalid = false;

      if (drag && (drag.type === "start" || drag.type === "goal")) {
        const other = drag.type === "start" ? state.goal : state.start;
        invalid = Boolean(state.grid[idxOf(hx, hy)]) || (hx === other.x && hy === other.y);
      }

      ctx.save();
      const rgb = invalid ? [255, 113, 136] : p.accentRgb;
      ctx.fillStyle = rgba(rgb, invalid ? 0.1 : 0.07);
      ctx.strokeStyle = rgba(rgb, invalid ? 0.95 : 0.64);
      ctx.lineWidth = 1.5;
      roundRectPath(ctx, sx - 0.5, sy - 0.5, size + 1, size + 1, radius + 0.5);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }

    // 7 ── Start & goal nodes on top
    const drag = state.drag;
    const startCx = ox + (state.start.x + 0.5) * cell;
    const startCy = oy + (state.start.y + 0.5) * cell;
    const goalCx = ox + (state.goal.x + 0.5) * cell;
    const goalCy = oy + (state.goal.y + 0.5) * cell;
    drawEndpoint(ctx, startCx, startCy, cell, "start", now, Boolean(drag && drag.type === "start"));
    drawEndpoint(ctx, goalCx, goalCy, cell, "goal", now, Boolean(drag && drag.type === "goal"));
  }

  /* ──────────────────────────────────────────────────────────
     Pointer interaction: draw walls, drag start / goal
     ────────────────────────────────────────────────────────── */
  function cellFromEvent(event, p) {
    const layout = p.layout;
    if (!layout || layout.w < 2) return null;
    const rect = p.wrap.getBoundingClientRect();
    const localX = event.clientX - rect.left;
    const localY = event.clientY - rect.top;
    const gx = Math.floor((localX - layout.ox) / layout.cell);
    const gy = Math.floor((localY - layout.oy) / layout.cell);
    if (gx < 0 || gx >= COLS || gy < 0 || gy >= ROWS) return null;
    return { x: gx, y: gy };
  }

  function applyWall(type, x, y) {
    if ((x === state.start.x && y === state.start.y) || (x === state.goal.x && y === state.goal.y)) return;
    const idx = idxOf(x, y);
    state.grid[idx] = type === "paint" ? 1 : 0;
  }

  function paintLine(x0, y0, x1, y1, type) {
    let x = x0;
    let y = y0;
    const dx = Math.abs(x1 - x0);
    const sx = x0 < x1 ? 1 : -1;
    const dy = -Math.abs(y1 - y0);
    const sy = y0 < y1 ? 1 : -1;
    let err = dx + dy;

    for (let guard = 0; guard < COLS + ROWS + 6; guard += 1) {
      applyWall(type, x, y);
      if (x === x1 && y === y1) break;
      const e2 = 2 * err;
      if (e2 >= dy) {
        err += dy;
        x += sx;
      }
      if (e2 <= dx) {
        err += dx;
        y += sy;
      }
    }
  }

  function updatePointerCursor(p, event) {
    let cursor = "crosshair";
    const cell = cellFromEvent(event, p);
    if (state.drag && state.drag.panelId === p.id) {
      cursor = state.drag.type === "start" || state.drag.type === "goal" ? "grabbing" : "crosshair";
    } else if (cell) {
      if (cell.x === state.start.x && cell.y === state.start.y) cursor = "grab";
      else if (cell.x === state.goal.x && cell.y === state.goal.y) cursor = "grab";
    }
    if (p.canvas.style.cursor !== cursor) p.canvas.style.cursor = cursor;
  }

  function setupInteraction(p) {
    const canvas = p.canvas;

    canvas.addEventListener("pointerdown", (event) => {
      if (event.pointerType === "mouse" && event.button !== 0) return;
      const cell = cellFromEvent(event, p);
      if (!cell) return;

      // Any edit starts a fresh comparison.
      if (state.phase !== "idle") resetSimulation();

      let type;
      if (cell.x === state.start.x && cell.y === state.start.y) {
        type = "start";
      } else if (cell.x === state.goal.x && cell.y === state.goal.y) {
        type = "goal";
      } else {
        const idx = idxOf(cell.x, cell.y);
        type = state.grid[idx] ? "erase" : "paint";
        applyWall(type, cell.x, cell.y);
      }

      state.drag = {
        type: type,
        panelId: p.id,
        lastX: cell.x,
        lastY: cell.y,
        pointerId: event.pointerId
      };
      state.hover = { panelId: p.id, x: cell.x, y: cell.y };

      try {
        canvas.setPointerCapture(event.pointerId);
      } catch (err) {
        /* pointer capture is an enhancement, not a requirement */
      }

      updatePointerCursor(p, event);
      refreshUI(performance.now(), true);
      event.preventDefault();
    });

    canvas.addEventListener("pointermove", (event) => {
      const cell = cellFromEvent(event, p);

      if (!cell) {
        if (!state.drag) {
          state.hover = null;
          if (p.canvas.style.cursor !== "crosshair") p.canvas.style.cursor = "crosshair";
        }
        return;
      }

      state.hover = { panelId: p.id, x: cell.x, y: cell.y };
      const drag = state.drag;

      if (drag && drag.panelId === p.id) {
        if (drag.type === "start" || drag.type === "goal") {
          const idx = idxOf(cell.x, cell.y);
          const other = drag.type === "start" ? state.goal : state.start;
          const current = drag.type === "start" ? state.start : state.goal;
          const valid = !state.grid[idx] && !(cell.x === other.x && cell.y === other.y);
          if (valid && (cell.x !== current.x || cell.y !== current.y)) {
            if (drag.type === "start") state.start = { x: cell.x, y: cell.y };
            else state.goal = { x: cell.x, y: cell.y };
            refreshUI(performance.now(), true);
          }
        } else if (drag.type === "paint" || drag.type === "erase") {
          paintLine(drag.lastX, drag.lastY, cell.x, cell.y, drag.type);
          drag.lastX = cell.x;
          drag.lastY = cell.y;
        }
      }

      updatePointerCursor(p, event);
      event.preventDefault();
    });

    const endDrag = (event) => {
      if (!state.drag || state.drag.panelId !== p.id) return;
      state.drag = null;
      try {
        canvas.releasePointerCapture(event.pointerId);
      } catch (err) {
        /* no-op */
      }
      updatePointerCursor(p, event);
      refreshUI(performance.now(), true);
    };

    canvas.addEventListener("pointerup", endDrag);
    canvas.addEventListener("pointercancel", endDrag);

    canvas.addEventListener("pointerleave", (event) => {
      if (state.drag) return;
      if (state.hover && state.hover.panelId === p.id) state.hover = null;
      updatePointerCursor(p, event);
    });

    canvas.addEventListener("contextmenu", (event) => event.preventDefault());
  }

  /* ──────────────────────────────────────────────────────────
     Algorithm switching & controls
     ────────────────────────────────────────────────────────── */
  function updateAlgoButtons(p) {
    for (const btn of p.algoButtons) {
      const active = btn.dataset.algo === p.algo;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    }
  }

  function setPanelAlgorithm(p, algo) {
    if (!ALGO_NAMES[algo] || p.algo === algo) return;
    p.algo = algo;
    updateAlgoButtons(p);
    resetSimulation();
    startComparison();
  }

  function bindControls() {
    ui.runBtn.addEventListener("click", toggleRun);

    ui.speedRange.addEventListener("input", () => {
      state.speed = Number(ui.speedRange.value);
      updateSpeedUI();
    });

    ui.mazeBtn.addEventListener("click", () => {
      generateMaze();
      resetSimulation();
      startComparison();
    });

    ui.clearBtn.addEventListener("click", () => {
      clearGrid();
      resetSimulation();
      startComparison();
    });

    ui.resetBtn.addEventListener("click", () => {
      resetSimulation();
    });

    for (const p of state.panels) {
      for (const btn of p.algoButtons) {
        btn.addEventListener("click", () => setPanelAlgorithm(p, btn.dataset.algo));
      }
    }

    window.addEventListener("keydown", (event) => {
      if (event.defaultPrevented || event.metaKey || event.ctrlKey || event.altKey) return;
      const tag = event.target && event.target.tagName ? event.target.tagName : "";
      if (event.code === "Space") {
        if (tag === "BUTTON" || tag === "INPUT" || tag === "TEXTAREA") return;
        event.preventDefault();
        toggleRun();
      } else if (event.key === "m" || event.key === "M") {
        if (tag === "INPUT" || tag === "TEXTAREA") return;
        event.preventDefault();
        generateMaze();
        resetSimulation();
        startComparison();
      }
    });
  }

  /* ──────────────────────────────────────────────────────────
     Main loop & bootstrap
     ────────────────────────────────────────────────────────── */
  let lastFrame = performance.now();

  function frame(now) {
    const dt = Math.min(50, Math.max(0, now - lastFrame));
    lastFrame = now;

    if (state.phase === "running") {
      stepSimulation(dt, now);
      refreshUI(now);
    }

    for (const p of state.panels) drawPanel(p, now);
    requestAnimationFrame(frame);
  }

  function init() {
    updateSpeedUI();
    bindControls();

    for (const p of state.panels) {
      resizePanelCanvas(p);
      if (typeof ResizeObserver !== "undefined") {
        const observer = new ResizeObserver(() => resizePanelCanvas(p));
        observer.observe(p.wrap);
      }
      setupInteraction(p);
      updateAlgoButtons(p);
    }

    window.addEventListener("resize", () => {
      for (const p of state.panels) resizePanelCanvas(p);
    });

    // Open with a freshly braided maze and an automatic A* vs Dijkstra race.
    generateMaze();
    resetSimulation();
    startComparison();

    lastFrame = performance.now();
    requestAnimationFrame(frame);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
