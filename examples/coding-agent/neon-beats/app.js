/* =========================================================
   NEON BEATS — NB-16 Rhythm Synthesizer
   Pure Web Audio synthesis, step sequencing & visualisation
   ========================================================= */

(() => {
  "use strict";

  /* ---------- Instrument & pattern definitions ---------- */

  const TRACKS = [
    { key: "kick",    num: "01", name: "底鼓",   en: "KICK",        color: "#38f2ff", rgb: "56, 242, 255" },
    { key: "snare",   num: "02", name: "军鼓",   en: "SNARE",       color: "#ff4fc3", rgb: "255, 79, 195" },
    { key: "clap",    num: "03", name: "拍手",   en: "CLAP",        color: "#ff7a59", rgb: "255, 122, 89" },
    { key: "closed",  num: "04", name: "闭镲",   en: "CLOSED HAT",  color: "#d4ff5e", rgb: "212, 255, 94" },
    { key: "open",    num: "05", name: "开镲",   en: "OPEN HAT",    color: "#ffe968", rgb: "255, 233, 104" },
    { key: "lowTom",  num: "06", name: "低通鼓", en: "LOW TOM",     color: "#9e7bff", rgb: "158, 123, 255" },
    { key: "hiTom",   num: "07", name: "高通鼓", en: "HI TOM",      color: "#529bff", rgb: "82, 155, 255" },
    { key: "cowbell", num: "08", name: "牛铃",   en: "COWBELL",     color: "#ffb347", rgb: "255, 179, 71" }
  ];

  const PRESETS = [
    {
      id: "neon-pulse",
      name: "NEON PULSE",
      bpm: 124,
      desc: "经典 House 律动 · 霓虹脉冲",
      pattern: {
        kick:    "x...x...x...x...",
        snare:   "....x.......x...",
        clap:    "....x.......x...",
        closed:  "x.x.x.x.x.x.x.x.",
        open:    "..x...x...x.....",
        lowTom:  "..............x.",
        hiTom:   ".............x..",
        cowbell: "...x...x...x...x"
      }
    },
    {
      id: "midnight-drive",
      name: "MIDNIGHT DRIVE",
      bpm: 118,
      desc: "复古合成器浪潮 · 午夜干线",
      pattern: {
        kick:    "x.....x.x.x.....",
        snare:   "....x.......x...",
        clap:    "............x...",
        closed:  "x.x.x.x.x.x.x.x.",
        open:    "..x...x...x.....",
        lowTom:  ".............x..",
        hiTom:   "..............x.",
        cowbell: ".......x.......x"
      }
    },
    {
      id: "warehouse",
      name: "WAREHOUSE",
      bpm: 138,
      desc: "高峰时段 Techno · 仓库频率",
      pattern: {
        kick:    "x...x...x...x...",
        snare:   "....x.......x...",
        clap:    "....x.......x...",
        closed:  "x.xxx.xxx.xxx.xx",
        open:    "..x...x...x...x.",
        lowTom:  ".............x.x",
        hiTom:   "..............x.",
        cowbell: ".....x.....x...."
      }
    },
    {
      id: "electro-pop",
      name: "ELECTRO POP",
      bpm: 112,
      desc: "跳跃电子流行 · 未来切分",
      pattern: {
        kick:    "x..x..x...x..x..",
        snare:   "....x.......x...",
        clap:    "....x.......x...",
        closed:  "x.x.x.x.x.x.x.x.",
        open:    "..x...x...x...x.",
        lowTom:  "...............x",
        hiTom:   "............x...",
        cowbell: "...x...x...x...."
      }
    },
    {
      id: "blackout-break",
      name: "BLACKOUT BREAK",
      bpm: 96,
      desc: "暗夜碎拍律动 · 低频重击",
      pattern: {
        kick:    "x..x....x..x....",
        snare:   "....x.......x...",
        clap:    "....x.......x...",
        closed:  "x.xxx.x.x.xxx.x.",
        open:    ".......x.......x",
        lowTom:  "..............x.",
        hiTom:   ".............x..",
        cowbell: ".....x.....x...."
      }
    }
  ];

  const KNOB_DEFAULT = 78;
  const BPM_MIN = 60;
  const BPM_MAX = 200;
  const STEPS = 16;
  const LOOKAHEAD_MS = 20;
  const SCHEDULE_AHEAD = 0.1;
  const BAR_START_DELAY = 0.065;

  /* ---------- State ---------- */

  const state = {
    bpm: PRESETS[0].bpm,
    volume: KNOB_DEFAULT,
    playing: false,
    started: false,
    activePreset: PRESETS[0].id,
    pattern: patternFromStrings(PRESETS[0].pattern),
    muted: TRACKS.map(() => false),
    currentStep: -1,
    currentBeat: -1,
    bar: 1
  };

  /* ---------- DOM references ---------- */

  const $ = (selector, root = document) => root.querySelector(selector);

  const dom = {
    brand: $(".brand"),
    playButton: $("#playButton"),
    transportLabel: $("#transportLabel"),
    transportSub: $("#transportSub"),
    engineStatus: $("#engineStatus"),
    bpmDown: $("#bpmDown"),
    bpmUp: $("#bpmUp"),
    bpmValue: $("#bpmValue"),
    bpmRange: $("#bpmRange"),
    randomButton: $("#randomButton"),
    clearButton: $("#clearButton"),
    presets: $("#presets"),
    ruler: $("#ruler"),
    trackRows: $("#trackRows"),
    seqScroll: $("#seqScroll"),
    visualizer: $("#visualizer"),
    scopeLive: $("#scopeLive"),
    scopeInfo: $("#scopeInfo"),
    volumeKnob: $("#volumeKnob"),
    knobTicks: $("#knobTicks"),
    volumeRange: $("#volumeRange"),
    volumeValue: $("#volumeValue"),
    volumeDb: $("#volumeDb"),
    meterL: $("#meterL"),
    meterR: $("#meterR"),
    beatPips: $("#beatPips"),
    stepReadout: $("#stepReadout"),
    beatReadout: $("#beatReadout"),
    barValue: $("#barValue"),
    toast: $("#toast")
  };

  /* ---------- Runtime variables ---------- */

  let audio = null;
  let noiseCache = null;
  let freqData = null;
  let timeData = null;
  let vizCtx = null;
  let canvasW = 0;
  let canvasH = 0;
  let canvasDpr = 1;

  let rowEls = [];
  let stepEls = [];
  let beatPipEls = [];
  let stepNumEls = [];

  let timerId = null;
  let nextStepTime = 0;
  let nextStepCounter = 0;
  let visualQueue = [];

  let beatPulse = 0;
  let lastFrameTime = 0;
  let lastRms = 0;
  let lastLow = 0;
  let lastHigh = 0;
  let meterL = 0;
  let meterR = 0;
  let peakHeights = new Float32Array(56);

  let toastTimer = null;
  let knobDrag = null;

  /* ---------- Small utilities ---------- */

  function clamp(value, min, max) {
    return Math.min(max, Math.max(min, value));
  }

  function pad2(value) {
    return String(value).padStart(2, "0");
  }

  function pick(list) {
    return list[Math.floor(Math.random() * list.length)];
  }

  function patternFromStrings(map) {
    const output = {};
    TRACKS.forEach((track) => {
      const source = map[track.key] || "";
      const row = new Array(STEPS).fill(false);
      for (let i = 0; i < STEPS; i += 1) row[i] = source[i] === "x";
      output[track.key] = row;
    });
    return output;
  }

  function clonePattern() {
    const output = {};
    TRACKS.forEach((track) => {
      output[track.key] = [...state.pattern[track.key]];
    });
    return output;
  }

  function showToast(message) {
    if (!dom.toast) return;
    dom.toast.textContent = message;
    dom.toast.classList.add("is-visible");
    window.clearTimeout(toastTimer);
    toastTimer = window.setTimeout(() => {
      dom.toast.classList.remove("is-visible");
    }, 1900);
  }

  function setRangeFill(input, percent) {
    input.style.setProperty("--fill", `${clamp(percent, 0, 100).toFixed(1)}%`);
  }

  /* ---------- Build interface ---------- */

  function buildRuler() {
    dom.ruler.innerHTML = "";
    stepNumEls = [];
    for (let i = 0; i < STEPS; i += 1) {
      const span = document.createElement("span");
      span.className = "step-num";
      if (i % 4 === 0) span.classList.add("is-downbeat");
      span.textContent = pad2(i + 1);
      dom.ruler.appendChild(span);
      stepNumEls.push(span);
    }
  }

  function buildTrackRows() {
    dom.trackRows.innerHTML = "";
    rowEls = [];
    stepEls = [];

    TRACKS.forEach((track, trackIndex) => {
      const row = document.createElement("div");
      row.className = "track";
      row.dataset.track = track.key;
      row.style.setProperty("--track-color", track.color);
      row.style.setProperty("--track-rgb", track.rgb);

      const info = document.createElement("div");
      info.className = "track__info";

      const audition = document.createElement("button");
      audition.type = "button";
      audition.className = "track__audition";
      audition.dataset.trackIndex = String(trackIndex);
      audition.setAttribute("aria-label", `试听${track.name}`);
      audition.title = `试听${track.name}`;

      const num = document.createElement("span");
      num.className = "track__num";
      num.textContent = track.num;

      const name = document.createElement("span");
      name.className = "track__name";
      const nameZh = document.createElement("strong");
      nameZh.textContent = track.name;
      const nameEn = document.createElement("small");
      nameEn.textContent = track.en;
      name.append(nameZh, nameEn);

      audition.append(num, name);

      const mute = document.createElement("button");
      mute.type = "button";
      mute.className = "track__mute";
      mute.dataset.trackIndex = String(trackIndex);
      mute.textContent = "M";
      mute.title = "静音 / 取消静音";
      mute.setAttribute("aria-label", `静音${track.name}`);
      mute.setAttribute("aria-pressed", "false");

      info.append(audition, mute);

      const steps = document.createElement("div");
      steps.className = "steps";
      steps.setAttribute("role", "group");
      steps.setAttribute("aria-label", `${track.name}步进`);

      const cells = [];
      for (let step = 0; step < STEPS; step += 1) {
        const cell = document.createElement("button");
        cell.type = "button";
        cell.className = "step";
        cell.dataset.trackIndex = String(trackIndex);
        cell.dataset.step = String(step);
        cell.setAttribute("aria-label", `${track.name}，第 ${step + 1} 步`);
        cell.setAttribute("aria-pressed", "false");
        steps.appendChild(cell);
        cells.push(cell);
      }

      row.append(info, steps);
      dom.trackRows.appendChild(row);
      rowEls.push(row);
      stepEls.push(cells);
    });
  }

  function buildPresets() {
    dom.presets.innerHTML = "";
    PRESETS.forEach((preset, index) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "preset";
      button.dataset.preset = String(index);
      button.title = `${preset.name} · ${preset.bpm} BPM · ${preset.desc}`;
      button.setAttribute("aria-label", `载入预设 ${preset.name}，${preset.bpm} BPM，${preset.desc}`);
      button.setAttribute("aria-pressed", "false");

      const name = document.createElement("span");
      name.className = "preset__name";
      name.textContent = preset.name;

      const bpm = document.createElement("span");
      bpm.className = "preset__bpm";
      const bpmNumber = document.createElement("b");
      bpmNumber.textContent = String(preset.bpm);
      bpm.append(bpmNumber, document.createTextNode(" BPM"));

      button.append(name, bpm);
      dom.presets.appendChild(button);
    });
  }

  function buildKnobTicks() {
    const NS = "http://www.w3.org/2000/svg";
    dom.knobTicks.innerHTML = "";
    const total = 20;
    for (let i = 0; i <= total; i += 1) {
      const major = i % 5 === 0;
      const angle = (-135 + (270 * i) / total) * (Math.PI / 180);
      const inner = major ? 61 : 63.5;
      const outer = 67;
      const line = document.createElementNS(NS, "line");
      line.setAttribute("x1", (70 + Math.sin(angle) * inner).toFixed(2));
      line.setAttribute("y1", (70 - Math.cos(angle) * inner).toFixed(2));
      line.setAttribute("x2", (70 + Math.sin(angle) * outer).toFixed(2));
      line.setAttribute("y2", (70 - Math.cos(angle) * outer).toFixed(2));
      if (major) line.classList.add("is-major");
      dom.knobTicks.appendChild(line);
    }
  }

  function syncCells() {
    TRACKS.forEach((track, trackIndex) => {
      const row = state.pattern[track.key];
      stepEls[trackIndex].forEach((cell, stepIndex) => {
        const on = Boolean(row[stepIndex]);
        cell.classList.toggle("is-on", on);
        cell.setAttribute("aria-pressed", String(on));
      });
    });
  }

  function updatePresetButtons() {
    dom.presets.querySelectorAll(".preset").forEach((button, index) => {
      const active = PRESETS[index] && PRESETS[index].id === state.activePreset;
      button.classList.toggle("is-active", active);
      button.setAttribute("aria-pressed", String(active));
    });
  }

  /* ---------- Controls ---------- */

  function setBpm(value, options = {}) {
    const bpm = clamp(Math.round(Number(value) || PRESETS[0].bpm), BPM_MIN, BPM_MAX);
    state.bpm = bpm;
    dom.bpmValue.textContent = String(bpm);
    if (options.source !== "range") dom.bpmRange.value = String(bpm);
    setRangeFill(dom.bpmRange, ((bpm - BPM_MIN) / (BPM_MAX - BPM_MIN)) * 100);
    document.documentElement.style.setProperty("--beat-duration", `${(60 / bpm).toFixed(4)}s`);
  }

  function volumeToGain(percent) {
    return Math.pow(clamp(percent, 0, 100) / 100, 1.7) * 1.25;
  }

  function setVolume(value, options = {}) {
    const volume = clamp(Math.round(Number(value) || 0), 0, 100);
    state.volume = volume;
    dom.volumeValue.textContent = String(volume);
    dom.volumeKnob.style.setProperty("--volume", String(volume));
    dom.volumeKnob.setAttribute("aria-valuenow", String(volume));
    dom.volumeKnob.setAttribute("aria-valuetext", `${volume}%`);
    if (options.source !== "range") dom.volumeRange.value = String(volume);
    setRangeFill(dom.volumeRange, volume);

    const gain = volumeToGain(volume);
    if (volume === 0) {
      dom.volumeDb.textContent = "−∞ dB";
    } else {
      const db = 20 * Math.log10(gain);
      dom.volumeDb.textContent = `${db >= 0 ? "+" : ""}${db.toFixed(1)} dB`;
    }

    if (audio) {
      const now = audio.ctx.currentTime;
      const gainParam = audio.masterGain.gain;
      gainParam.cancelScheduledValues(now);
      gainParam.setTargetAtTime(gain, now, 0.018);
    }
  }

  function loadPreset(index, options = {}) {
    const preset = PRESETS[index];
    if (!preset) return;

    state.pattern = patternFromStrings(preset.pattern);
    state.activePreset = preset.id;
    setBpm(preset.bpm);
    syncCells();
    updatePresetButtons();

    if (!options.silent) {
      showToast(`预设已载入 · ${preset.name} / ${preset.bpm} BPM`);
    }
  }

  function markCustomPattern() {
    if (state.activePreset !== null) {
      state.activePreset = null;
      updatePresetButtons();
    }
  }

  function toggleStep(trackIndex, stepIndex) {
    const track = TRACKS[trackIndex];
    if (!track) return;

    const next = !state.pattern[track.key][stepIndex];
    state.pattern[track.key][stepIndex] = next;

    const cell = stepEls[trackIndex][stepIndex];
    cell.classList.toggle("is-on", next);
    cell.setAttribute("aria-pressed", String(next));

    markCustomPattern();

    if (next && !state.playing) {
      previewVoice(track.key);
    }
  }

  function clearPattern() {
    TRACKS.forEach((track) => state.pattern[track.key].fill(false));
    state.activePreset = null;
    syncCells();
    updatePresetButtons();
    showToast("步进已清空 · SILENT GRID");
  }

  function randomizePattern() {
    const pattern = {};
    TRACKS.forEach((track) => {
      pattern[track.key] = new Array(STEPS).fill(false);
    });

    const kickTemplates = [
      [0, 4, 8, 12],
      [0, 4, 8, 12],
      [0, 4, 8, 12, 10],
      [0, 4, 8, 12, 14],
      [0, 4, 8, 12, 7],
      [0, 3, 6, 8, 11, 14],
      [0, 3, 6, 10, 13],
      [0, 2, 7, 8, 10, 15],
      [0, 6, 8, 10, 14],
      [0, 3, 8, 11]
    ];

    const kicks = [...pick(kickTemplates)];
    if (Math.random() < 0.34) {
      const extra = pick([2, 7, 10, 13, 15]);
      if (!kicks.includes(extra)) kicks.push(extra);
    }
    kicks.forEach((step) => { pattern.kick[step] = true; });
    pattern.kick[0] = true;

    pattern.snare[4] = true;
    pattern.snare[12] = true;
    if (Math.random() < 0.36) {
      const ghost = pick([7, 11, 15]);
      if (!pattern.kick[ghost]) pattern.snare[ghost] = true;
    }

    const clapMode = Math.random();
    if (clapMode < 0.58) {
      pattern.clap[4] = true;
      pattern.clap[12] = true;
    } else if (clapMode < 0.82) {
      pattern.clap[12] = true;
    }

    const hatStyles = [
      [0, 2, 4, 6, 8, 10, 12, 14],
      [0, 2, 4, 6, 8, 10, 12, 14],
      [2, 6, 10, 14],
      [0, 2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15],
      [0, 2, 4, 5, 6, 8, 10, 12, 13, 14],
      [1, 3, 5, 7, 9, 11, 13, 15]
    ];
    pick(hatStyles).forEach((step) => { pattern.closed[step] = true; });
    if (Math.random() < 0.13) {
      for (let i = 0; i < STEPS; i += 1) pattern.closed[i] = Math.random() < 0.7;
      if (!pattern.closed.some(Boolean)) pattern.closed[0] = true;
    }

    let opens = [...pick([
      [2, 6, 10, 14],
      [2, 6, 10],
      [6, 10, 14],
      [3, 7, 11, 15],
      []
    ])];
    if (Math.random() < 0.2) opens = opens.filter(() => Math.random() < 0.65);
    opens.forEach((step) => { pattern.open[step] = true; });

    const fillMode = Math.random();
    if (fillMode < 0.64) {
      if (fillMode < 0.22) {
        pattern.hiTom[13] = true;
        pattern.lowTom[14] = true;
        if (Math.random() < 0.4) pattern.lowTom[15] = true;
      } else if (fillMode < 0.42) {
        pattern.lowTom[15] = true;
      } else if (fillMode < 0.55) {
        pattern.hiTom[14] = true;
        pattern.lowTom[15] = true;
      } else {
        pattern.lowTom[pick([11, 13, 14])] = true;
      }
    }

    const cowbellMode = Math.random();
    if (cowbellMode < 0.22) {
      [3, 7, 11, 15].forEach((step) => { pattern.cowbell[step] = true; });
    } else if (cowbellMode < 0.46) {
      [5, 11].forEach((step) => { pattern.cowbell[step] = true; });
    } else if (cowbellMode < 0.62) {
      [7, 15].forEach((step) => { pattern.cowbell[step] = true; });
    } else if (cowbellMode < 0.74) {
      [2, 10].forEach((step) => { pattern.cowbell[step] = true; });
    }

    state.pattern = pattern;
    state.activePreset = null;
    syncCells();
    updatePresetButtons();

    dom.randomButton.classList.remove("is-spinning");
    void dom.randomButton.offsetWidth;
    dom.randomButton.classList.add("is-spinning");
    showToast("新节奏已生成 · RANDOM GROOVE");
  }

  function toggleMute(trackIndex) {
    const track = TRACKS[trackIndex];
    if (!track) return;

    state.muted[trackIndex] = !state.muted[trackIndex];
    const row = rowEls[trackIndex];
    const isMuted = state.muted[trackIndex];
    row.classList.toggle("is-muted", isMuted);

    const button = row.querySelector(".track__mute");
    button.setAttribute("aria-pressed", String(isMuted));
    button.setAttribute("aria-label", `${isMuted ? "取消静音" : "静音"}${track.name}`);

    showToast(`${track.name}${isMuted ? "已静音" : "已恢复"} · MUTE ${isMuted ? "ON" : "OFF"}`);
  }

  /* ---------- Web Audio engine ---------- */

  function getNoiseBuffer(ctx) {
    if (noiseCache && noiseCache.ctx === ctx) return noiseCache.buffer;
    const length = Math.floor(ctx.sampleRate * 2);
    const buffer = ctx.createBuffer(1, length, ctx.sampleRate);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < length; i += 1) {
      data[i] = Math.random() * 2 - 1;
    }
    noiseCache = { ctx, buffer };
    return buffer;
  }

  function noiseSource(ctx, time, duration) {
    const source = ctx.createBufferSource();
    source.buffer = getNoiseBuffer(ctx);
    const maxOffset = Math.max(0.01, 1.82 - duration);
    source.start(time, Math.random() * maxOffset, duration);
    return source;
  }

  function percEnvelope(param, time, peak, decay, attack = 0.002) {
    param.setValueAtTime(0.0001, time);
    param.linearRampToValueAtTime(peak, time + attack);
    param.exponentialRampToValueAtTime(0.0001, time + attack + decay);
  }

  async function ensureAudio() {
    if (audio) {
      if (audio.ctx.state === "suspended") {
        try { await audio.ctx.resume(); } catch (_) { /* browser may still block */ }
      }
      return audio;
    }

    const AudioCtor = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtor) throw new Error("Web Audio API is not available");

    const ctx = new AudioCtor({ latencyHint: "interactive" });

    const masterBus = ctx.createGain();
    masterBus.gain.value = 1;

    const previewBus = ctx.createGain();
    previewBus.gain.value = 1;

    const gate = ctx.createGain();
    gate.gain.value = 0;

    const compressor = ctx.createDynamicsCompressor();
    compressor.threshold.value = -15;
    compressor.knee.value = 18;
    compressor.ratio.value = 4;
    compressor.attack.value = 0.003;
    compressor.release.value = 0.16;

    const masterGain = ctx.createGain();
    masterGain.gain.value = volumeToGain(state.volume);

    const analyser = ctx.createAnalyser();
    analyser.fftSize = 2048;
    analyser.smoothingTimeConstant = 0.82;
    analyser.minDecibels = -90;
    analyser.maxDecibels = -18;

    masterBus.connect(gate);
    previewBus.connect(compressor);
    gate.connect(compressor);
    compressor.connect(masterGain);
    masterGain.connect(analyser);
    analyser.connect(ctx.destination);

    audio = { ctx, masterBus, previewBus, gate, compressor, masterGain, analyser };
    freqData = new Uint8Array(analyser.frequencyBinCount);
    timeData = new Uint8Array(analyser.fftSize);
    peakHeights = new Float32Array(56);
    noiseCache = null;

    dom.scopeInfo.textContent = `FFT 2048 · ${(ctx.sampleRate / 1000).toFixed(1).replace(/\.0$/, "")} KHZ`;

    if (ctx.state === "suspended") {
      try { await ctx.resume(); } catch (_) { /* ignore */ }
    }

    return audio;
  }

  /* ---------- Drum voices (100% synthesised) ---------- */

  function playKick(time, destination) {
    const ctx = audio.ctx;

    const body = ctx.createOscillator();
    body.type = "sine";
    body.frequency.setValueAtTime(168, time);
    body.frequency.exponentialRampToValueAtTime(54, time + 0.09);
    body.frequency.exponentialRampToValueAtTime(42, time + 0.34);
    const bodyGain = ctx.createGain();
    bodyGain.gain.setValueAtTime(0.0001, time);
    bodyGain.gain.linearRampToValueAtTime(1, time + 0.004);
    bodyGain.gain.exponentialRampToValueAtTime(0.0001, time + 0.46);
    body.connect(bodyGain);
    bodyGain.connect(destination);
    body.start(time);
    body.stop(time + 0.5);

    const sub = ctx.createOscillator();
    sub.type = "triangle";
    sub.frequency.setValueAtTime(82, time);
    sub.frequency.exponentialRampToValueAtTime(45, time + 0.18);
    const subGain = ctx.createGain();
    percEnvelope(subGain.gain, time, 0.18, 0.23, 0.006);
    sub.connect(subGain);
    subGain.connect(destination);
    sub.start(time);
    sub.stop(time + 0.3);

    const click = noiseSource(ctx, time, 0.06);
    const clickHighpass = ctx.createBiquadFilter();
    clickHighpass.type = "highpass";
    clickHighpass.frequency.value = 1700;
    const clickGain = ctx.createGain();
    clickGain.gain.setValueAtTime(0.16, time);
    clickGain.gain.exponentialRampToValueAtTime(0.0001, time + 0.022);
    click.connect(clickHighpass);
    clickHighpass.connect(clickGain);
    clickGain.connect(destination);
  }

  function playSnare(time, destination) {
    const ctx = audio.ctx;

    const noise = noiseSource(ctx, time, 0.3);
    const bandpass = ctx.createBiquadFilter();
    bandpass.type = "bandpass";
    bandpass.frequency.value = 1900;
    bandpass.Q.value = 0.75;
    const highpass = ctx.createBiquadFilter();
    highpass.type = "highpass";
    highpass.frequency.value = 650;
    const noiseGain = ctx.createGain();
    percEnvelope(noiseGain.gain, time, 0.46, 0.17, 0.002);
    noise.connect(bandpass);
    bandpass.connect(highpass);
    highpass.connect(noiseGain);
    noiseGain.connect(destination);

    const tone = ctx.createOscillator();
    tone.type = "triangle";
    tone.frequency.setValueAtTime(205, time);
    tone.frequency.exponentialRampToValueAtTime(150, time + 0.1);
    const toneGain = ctx.createGain();
    percEnvelope(toneGain.gain, time, 0.22, 0.105, 0.002);
    tone.connect(toneGain);
    toneGain.connect(destination);
    tone.start(time);
    tone.stop(time + 0.16);
  }

  function playClap(time, destination) {
    const ctx = audio.ctx;

    const noise = noiseSource(ctx, time, 0.36);
    const bandpass = ctx.createBiquadFilter();
    bandpass.type = "bandpass";
    bandpass.frequency.value = 1180;
    bandpass.Q.value = 1.15;
    const highpass = ctx.createBiquadFilter();
    highpass.type = "highpass";
    highpass.frequency.value = 520;
    const gain = ctx.createGain();

    gain.gain.setValueAtTime(0.0001, time);
    const bursts = [
      [0, 0.48, 0.010],
      [0.017, 0.35, 0.028],
      [0.034, 0.42, 0.045]
    ];
    bursts.forEach(([offset, peak, end]) => {
      gain.gain.setValueAtTime(0.0001, time + offset);
      gain.gain.linearRampToValueAtTime(peak, time + offset + 0.0015);
      gain.gain.exponentialRampToValueAtTime(0.0001, time + end);
    });
    gain.gain.setValueAtTime(0.0001, time + 0.05);
    gain.gain.linearRampToValueAtTime(0.3, time + 0.056);
    gain.gain.exponentialRampToValueAtTime(0.0001, time + 0.28);

    noise.connect(bandpass);
    bandpass.connect(highpass);
    highpass.connect(gain);
    gain.connect(destination);
  }

  function playHat(time, destination, open) {
    const ctx = audio.ctx;
    const duration = open ? 0.34 : 0.075;

    const noise = noiseSource(ctx, time, duration + 0.05);
    const highpass = ctx.createBiquadFilter();
    highpass.type = "highpass";
    highpass.frequency.value = open ? 6200 : 7600;
    highpass.Q.value = 0.7;
    const bandpass = ctx.createBiquadFilter();
    bandpass.type = "bandpass";
    bandpass.frequency.value = open ? 9500 : 10200;
    bandpass.Q.value = 0.55;
    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.0001, time);
    gain.gain.linearRampToValueAtTime(open ? 0.2 : 0.24, time + 0.003);
    gain.gain.exponentialRampToValueAtTime(0.0001, time + duration);

    noise.connect(highpass);
    highpass.connect(bandpass);
    bandpass.connect(gain);
    gain.connect(destination);
  }

  function playTom(time, destination, low) {
    const ctx = audio.ctx;
    const startFreq = low ? 165 : 260;
    const endFreq = low ? 82 : 145;
    const decay = low ? 0.3 : 0.2;
    const level = low ? 0.68 : 0.56;

    const osc = ctx.createOscillator();
    osc.type = "sine";
    osc.frequency.setValueAtTime(startFreq, time);
    osc.frequency.exponentialRampToValueAtTime(endFreq, time + (low ? 0.14 : 0.1));
    osc.frequency.exponentialRampToValueAtTime(endFreq * 0.86, time + decay);
    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.0001, time);
    gain.gain.linearRampToValueAtTime(level, time + 0.004);
    gain.gain.exponentialRampToValueAtTime(0.0001, time + decay + 0.06);
    osc.connect(gain);
    gain.connect(destination);
    osc.start(time);
    osc.stop(time + decay + 0.1);

    const click = noiseSource(ctx, time, 0.05);
    const lowpass = ctx.createBiquadFilter();
    lowpass.type = "lowpass";
    lowpass.frequency.value = 520;
    const clickGain = ctx.createGain();
    clickGain.gain.setValueAtTime(0.13, time);
    clickGain.gain.exponentialRampToValueAtTime(0.0001, time + 0.03);
    click.connect(lowpass);
    lowpass.connect(clickGain);
    clickGain.connect(destination);
  }

  function playCowbell(time, destination) {
    const ctx = audio.ctx;

    const oscA = ctx.createOscillator();
    oscA.type = "square";
    oscA.frequency.value = 540;
    const oscB = ctx.createOscillator();
    oscB.type = "square";
    oscB.frequency.value = 800;

    const mixA = ctx.createGain();
    mixA.gain.value = 0.5;
    const mixB = ctx.createGain();
    mixB.gain.value = 0.5;

    const bandpass = ctx.createBiquadFilter();
    bandpass.type = "bandpass";
    bandpass.frequency.value = 1250;
    bandpass.Q.value = 1.15;
    const highpass = ctx.createBiquadFilter();
    highpass.type = "highpass";
    highpass.frequency.value = 450;

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.0001, time);
    gain.gain.linearRampToValueAtTime(0.36, time + 0.002);
    gain.gain.exponentialRampToValueAtTime(0.0001, time + 0.24);

    oscA.connect(mixA);
    oscB.connect(mixB);
    mixA.connect(bandpass);
    mixB.connect(bandpass);
    bandpass.connect(highpass);
    highpass.connect(gain);
    gain.connect(destination);

    oscA.start(time);
    oscB.start(time);
    oscA.stop(time + 0.27);
    oscB.stop(time + 0.27);
  }

  function triggerVoice(key, time, destination) {
    switch (key) {
      case "kick": playKick(time, destination); break;
      case "snare": playSnare(time, destination); break;
      case "clap": playClap(time, destination); break;
      case "closed": playHat(time, destination, false); break;
      case "open": playHat(time, destination, true); break;
      case "lowTom": playTom(time, destination, true); break;
      case "hiTom": playTom(time, destination, false); break;
      case "cowbell": playCowbell(time, destination); break;
      default: break;
    }
  }

  async function previewVoice(key) {
    try {
      const a = await ensureAudio();
      triggerVoice(key, a.ctx.currentTime + 0.006, a.previewBus);
      if (!state.playing) updateTransportUI();
    } catch (error) {
      showToast("音频引擎不可用 · 请检查浏览器音频设置");
    }
  }

  /* ---------- Sequencer transport ---------- */

  function scheduleStep(step, time) {
    if (!audio) return;
    TRACKS.forEach((track, trackIndex) => {
      if (!state.muted[trackIndex] && state.pattern[track.key][step]) {
        triggerVoice(track.key, time, audio.masterBus);
      }
    });
  }

  function scheduler() {
    if (!state.playing || !audio) return;
    const now = audio.ctx.currentTime;

    // After a throttled background tab, skip ahead to the next bar cleanly.
    if (nextStepTime < now - 0.1) {
      nextStepTime = now + BAR_START_DELAY;
      nextStepCounter = Math.ceil(nextStepCounter / STEPS) * STEPS;
      visualQueue.length = 0;
      return;
    }

    while (nextStepTime < now + SCHEDULE_AHEAD) {
      const step = nextStepCounter % STEPS;
      const bar = Math.floor(nextStepCounter / STEPS) + 1;
      scheduleStep(step, nextStepTime);
      visualQueue.push({ step, bar, time: nextStepTime });
      nextStepCounter += 1;
      nextStepTime += 60 / state.bpm / 4;
    }
  }

  async function play() {
    if (state.playing) return;

    let a;
    try {
      a = await ensureAudio();
    } catch (error) {
      showToast("无法启动音频引擎 · 当前浏览器不支持 Web Audio");
      return;
    }
    if (state.playing) return;

    state.playing = true;
    state.started = true;

    const now = a.ctx.currentTime;
    const gateParam = a.gate.gain;
    if (typeof gateParam.cancelAndHoldAtTime === "function") {
      gateParam.cancelAndHoldAtTime(now);
    } else {
      const current = gateParam.value;
      gateParam.cancelScheduledValues(now);
      gateParam.setValueAtTime(current, now);
    }
    gateParam.linearRampToValueAtTime(1, now + 0.018);

    nextStepTime = now + BAR_START_DELAY;
    nextStepCounter = 0;
    visualQueue = [];
    state.currentStep = -1;
    state.currentBeat = -1;
    state.bar = 1;

    timerId = window.setInterval(scheduler, LOOKAHEAD_MS);
    scheduler();
    updateTransportUI();
  }

  function pause() {
    if (!state.playing) return;
    state.playing = false;

    if (timerId !== null) {
      window.clearInterval(timerId);
      timerId = null;
    }
    visualQueue = [];

    if (audio) {
      const now = audio.ctx.currentTime;
      const gateParam = audio.gate.gain;
      if (typeof gateParam.cancelAndHoldAtTime === "function") {
        gateParam.cancelAndHoldAtTime(now);
      } else {
        const current = gateParam.value;
        gateParam.cancelScheduledValues(now);
        gateParam.setValueAtTime(current, now);
      }
      gateParam.linearRampToValueAtTime(0, now + 0.025);
    }

    beatPulse = 0;
    clearPlayheadVisuals();
    updateTransportUI();
  }

  async function togglePlay() {
    if (state.playing) pause();
    else await play();
  }

  function updateTransportUI() {
    const playing = state.playing;
    document.body.classList.toggle("is-playing", playing);
    document.body.classList.toggle("is-paused", !playing && state.started);
    dom.brand.classList.toggle("is-pulsing", playing);
    dom.playButton.classList.toggle("is-playing", playing);
    dom.playButton.setAttribute("aria-label", playing ? "暂停" : "播放");
    dom.playButton.setAttribute("aria-pressed", String(playing));

    dom.scopeLive.classList.toggle("is-live", playing);
    const liveLabel = dom.scopeLive.querySelector("b");
    if (liveLabel) liveLabel.textContent = playing ? "LIVE" : "IDLE";

    if (playing) {
      dom.transportLabel.textContent = "GROOVE IN MOTION";
      dom.transportSub.textContent = "实时音频引擎运行中 · 16 步循环";
      dom.engineStatus.textContent = "ENGINE LIVE";
    } else if (state.started) {
      dom.transportLabel.textContent = "PAUSED / STANDBY";
      dom.transportSub.textContent = "按空格键或点击播放继续";
      dom.engineStatus.textContent = "ENGINE PAUSED";
    } else if (audio) {
      dom.transportLabel.textContent = "READY TO DROP";
      dom.transportSub.textContent = "音色已就绪 · 按下播放开始";
      dom.engineStatus.textContent = "ENGINE READY";
    } else {
      dom.transportLabel.textContent = "READY TO DROP";
      dom.transportSub.textContent = "按下播放，或按空格键";
      dom.engineStatus.textContent = "ENGINE STANDBY";
    }
  }

  function clearPlayheadVisuals() {
    stepEls.forEach((cells) => {
      cells.forEach((cell) => cell.classList.remove("is-playhead", "is-triggered"));
    });
    stepNumEls.forEach((el) => el.classList.remove("is-now"));
    beatPipEls.forEach((pip) => pip.classList.remove("is-active", "is-pulse"));
    dom.stepReadout.textContent = "-- / 16";
    dom.beatReadout.textContent = "-- / 4";
    dom.barValue.textContent = "001";
    state.currentStep = -1;
    state.currentBeat = -1;
  }

  function onStepVisual(step, bar) {
    const previousStep = state.currentStep;

    if (previousStep !== step) {
      if (previousStep >= 0) {
        stepEls.forEach((cells) => cells[previousStep].classList.remove("is-playhead"));
      }
      stepEls.forEach((cells) => cells[step].classList.add("is-playhead"));
      stepNumEls.forEach((el, index) => el.classList.toggle("is-now", index === step));
    }

    state.currentStep = step;
    state.bar = bar;

    const beat = Math.floor(step / 4);
    if (beat !== state.currentBeat) {
      state.currentBeat = beat;
      beatPulse = beat === 0 ? 1 : 0.68;
      beatPipEls.forEach((pip, index) => {
        pip.classList.toggle("is-active", index === beat);
        pip.classList.remove("is-pulse");
        if (index === beat) {
          void pip.offsetWidth;
          pip.classList.add("is-pulse");
        }
      });
    }

    dom.stepReadout.textContent = `${pad2(step + 1)} / 16`;
    dom.beatReadout.textContent = `${beat + 1} / 4`;
    dom.barValue.textContent = String(bar).padStart(3, "0");

    TRACKS.forEach((track, trackIndex) => {
      const cell = stepEls[trackIndex][step];
      if (state.pattern[track.key][step] && !state.muted[trackIndex]) {
        cell.classList.remove("is-triggered");
        void cell.offsetWidth;
        cell.classList.add("is-triggered");
        window.setTimeout(() => cell.classList.remove("is-triggered"), 320);
      }
    });
  }

  /* ---------- Canvas visualiser ---------- */

  function resizeCanvas() {
    const rect = dom.visualizer.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(1, Math.round(rect.width * dpr));
    const height = Math.max(1, Math.round(rect.height * dpr));

    if (dom.visualizer.width !== width || dom.visualizer.height !== height) {
      dom.visualizer.width = width;
      dom.visualizer.height = height;
    }

    canvasDpr = dpr;
    canvasW = rect.width;
    canvasH = rect.height;
    if (vizCtx) vizCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  function roundedBar(ctx, x, y, width, height, radius) {
    const r = Math.min(radius, width / 2, height);
    ctx.beginPath();
    ctx.moveTo(x, y + height);
    ctx.lineTo(x, y + r);
    ctx.quadraticCurveTo(x, y, x + r, y);
    ctx.lineTo(x + width - r, y);
    ctx.quadraticCurveTo(x + width, y, x + width, y + r);
    ctx.lineTo(x + width, y + height);
    ctx.closePath();
    ctx.fill();
  }

  function drawScope(timestamp, dt) {
    if (!vizCtx || !canvasW || !canvasH) return;

    const ctx = vizCtx;
    const width = canvasW;
    const height = canvasH;
    const now = timestamp / 1000;
    const playing = state.playing && Boolean(audio);
    const padX = 10;
    const usable = width - padX * 2;
    const spectrumTop = 24;
    const baseline = Math.round(height * 0.66);
    const maxBarHeight = baseline - spectrumTop;
    const waveCenter = Math.round(height * 0.84);
    const waveAmp = Math.min(19, Math.max(11, (height - baseline) * 0.43));
    const barCount = 56;

    ctx.clearRect(0, 0, width, height);
    ctx.save();

    const background = ctx.createLinearGradient(0, 0, 0, height);
    background.addColorStop(0, "rgba(8, 12, 20, 0.5)");
    background.addColorStop(1, "rgba(5, 7, 13, 0.86)");
    ctx.fillStyle = background;
    ctx.fillRect(0, 0, width, height);

    if (beatPulse > 0.001) {
      const glow = ctx.createRadialGradient(width * 0.5, baseline, 0, width * 0.5, baseline, width * 0.75);
      glow.addColorStop(0, `rgba(56, 242, 255, ${(beatPulse * 0.12).toFixed(3)})`);
      glow.addColorStop(0.52, `rgba(125, 110, 255, ${(beatPulse * 0.05).toFixed(3)})`);
      glow.addColorStop(1, "rgba(0, 0, 0, 0)");
      ctx.fillStyle = glow;
      ctx.fillRect(0, 0, width, height);
    }

    // Micro labels
    ctx.save();
    ctx.fillStyle = "rgba(255, 255, 255, 0.28)";
    ctx.font = "600 7.5px 'Cascadia Mono', 'SFMono-Regular', Consolas, monospace";
    ctx.textBaseline = "top";
    ctx.textAlign = "left";
    ctx.fillText("FREQUENCY / LOG", padX, 9);
    ctx.textAlign = "right";
    ctx.fillText("dB", width - padX, 9);
    ctx.restore();

    // Spectrum grid
    ctx.strokeStyle = "rgba(255, 255, 255, 0.052)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let i = 0; i <= 4; i += 1) {
      const y = Math.round(baseline - (maxBarHeight * i) / 4) + 0.5;
      ctx.moveTo(padX, y);
      ctx.lineTo(width - padX, y);
    }
    for (let i = 1; i < 8; i += 1) {
      const x = Math.round(padX + (usable * i) / 8) + 0.5;
      ctx.moveTo(x, spectrumTop);
      ctx.lineTo(x, baseline);
    }
    ctx.stroke();

    // Axis labels
    ctx.fillStyle = "rgba(255, 255, 255, 0.27)";
    ctx.font = "600 7.5px 'Cascadia Mono', 'SFMono-Regular', Consolas, monospace";
    ctx.textBaseline = "top";
    ctx.textAlign = "left";
    ctx.fillText("20 Hz", padX, baseline + 7);
    ctx.textAlign = "right";
    ctx.fillText("20 kHz", width - padX, baseline + 7);
    ctx.textAlign = "left";

    // Spectrum data
    if (playing && freqData && audio) audio.analyser.getByteFrequencyData(freqData);
    lastLow = 0;
    lastHigh = 0;
    if (playing && freqData) {
      let lowSum = 0;
      for (let i = 1; i < 10; i += 1) lowSum += freqData[i];
      let highSum = 0;
      for (let i = 80; i < 180; i += 1) highSum += freqData[i];
      lastLow = lowSum / (9 * 255);
      lastHigh = highSum / (100 * 255);
    }

    const gradient = ctx.createLinearGradient(padX, 0, width - padX, 0);
    gradient.addColorStop(0, "#38f2ff");
    gradient.addColorStop(0.28, "#6cb4ff");
    gradient.addColorStop(0.54, "#ac83ff");
    gradient.addColorStop(0.78, "#ff4fc3");
    gradient.addColorStop(1, "#ffb04b");

    const sampleRate = audio ? audio.ctx.sampleRate : 48000;
    const binHz = sampleRate / 2048;
    const minFreq = 38;
    const maxFreq = 16000;
    const slot = usable / barCount;
    const barWidth = Math.max(2, slot * 0.58);
    const release = Math.pow(0.925, dt * 60);

    for (let i = 0; i < barCount; i += 1) {
      let value = 0;

      if (playing && freqData) {
        const f0 = minFreq * Math.pow(maxFreq / minFreq, i / barCount);
        const f1 = minFreq * Math.pow(maxFreq / minFreq, (i + 1) / barCount);
        let binStart = clamp(Math.floor(f0 / binHz), 0, freqData.length - 1);
        let binEnd = clamp(Math.ceil(f1 / binHz), binStart + 1, freqData.length);
        let peak = 0;
        for (let b = binStart; b < binEnd; b += 1) {
          if (freqData[b] > peak) peak = freqData[b];
        }
        value = Math.pow(peak / 255, 0.9) * 1.05 + beatPulse * 0.025;
      } else {
        const envelope = 0.45 + 0.55 * (1 - Math.abs((i / barCount) * 2 - 1));
        const breath = 0.5 + 0.5 * Math.sin(now * 1.35 - i * 0.17);
        value = 0.035 + 0.055 * envelope * breath + 0.02 * Math.max(0, Math.sin(now * 2.2 + i * 0.37));
      }

      value = clamp(value, 0, 1);
      peakHeights[i] = value > peakHeights[i] ? value : peakHeights[i] * release;

      const barHeight = Math.max(2, value * maxBarHeight);
      const x = padX + i * slot + (slot - barWidth) / 2;
      const y = baseline - barHeight;
      const position = i / barCount;
      let glowColor;
      if (position < 0.28) glowColor = "rgba(56, 242, 255, 0.72)";
      else if (position < 0.54) glowColor = "rgba(108, 180, 255, 0.7)";
      else if (position < 0.78) glowColor = "rgba(172, 131, 255, 0.68)";
      else if (position < 0.92) glowColor = "rgba(255, 79, 195, 0.68)";
      else glowColor = "rgba(255, 176, 75, 0.66)";

      ctx.globalAlpha = playing ? 0.96 : 0.68;
      ctx.fillStyle = gradient;
      ctx.shadowColor = glowColor;
      ctx.shadowBlur = playing ? 9 : 4;
      roundedBar(ctx, x, y, barWidth, barHeight, 2.4);

      if (peakHeights[i] > 0.04) {
        ctx.shadowBlur = 0;
        ctx.globalAlpha = playing ? 0.82 : 0.42;
        const peakY = baseline - peakHeights[i] * maxBarHeight;
        ctx.fillStyle = "rgba(232, 252, 255, 0.88)";
        ctx.fillRect(x, Math.max(spectrumTop - 3, peakY - 3), barWidth, 1.5);
      }
    }

    ctx.globalAlpha = 1;
    ctx.shadowBlur = 0;

    // Waveform region
    ctx.strokeStyle = "rgba(255, 255, 255, 0.065)";
    ctx.lineWidth = 1;
    ctx.setLineDash([2, 4]);
    ctx.beginPath();
    ctx.moveTo(padX, waveCenter + 0.5);
    ctx.lineTo(width - padX, waveCenter + 0.5);
    ctx.stroke();
    ctx.setLineDash([]);

    lastRms = 0;
    if (playing && timeData && audio) {
      audio.analyser.getByteTimeDomainData(timeData);
      let sum = 0;
      let count = 0;
      for (let i = 0; i < timeData.length; i += 8) {
        const sample = (timeData[i] - 128) / 128;
        sum += sample * sample;
        count += 1;
      }
      lastRms = Math.sqrt(sum / Math.max(1, count));
    }

    const pointCount = 160;
    ctx.beginPath();
    for (let i = 0; i <= pointCount; i += 1) {
      const x = padX + (usable * i) / pointCount;
      let sample;

      if (playing && timeData) {
        const index = Math.min(timeData.length - 1, Math.floor((i / pointCount) * (timeData.length - 1)));
        sample = ((timeData[index] - 128) / 128) * 1.55;
      } else {
        sample = (
          Math.sin(i * 0.115 + now * 2.4) * 0.55 +
          Math.sin(i * 0.049 - now * 1.7) * 0.35 +
          Math.sin(i * 0.27 + now * 0.9) * 0.12
        ) * 0.11;
      }

      const y = waveCenter + clamp(sample, -1.1, 1.1) * waveAmp;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }

    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    ctx.strokeStyle = playing ? "rgba(56, 242, 255, 0.28)" : "rgba(56, 242, 255, 0.16)";
    ctx.lineWidth = 5;
    ctx.shadowColor = "rgba(56, 242, 255, 0.9)";
    ctx.shadowBlur = 14;
    ctx.stroke();

    ctx.strokeStyle = playing ? "rgba(215, 252, 255, 0.97)" : "rgba(160, 238, 251, 0.56)";
    ctx.lineWidth = 1.35;
    ctx.shadowBlur = 5;
    ctx.stroke();

    ctx.restore();
  }

  function updateMeters(dt) {
    const playing = state.playing && Boolean(audio);
    const raw = playing ? clamp(Math.pow(Math.max(0, lastRms) * 4.0, 0.72), 0, 1) : 0;
    const targetL = raw * (0.9 + 0.1 * Math.min(1, lastHigh * 3.2));
    const targetR = raw * (0.9 + 0.1 * Math.min(1, lastLow * 2.6));

    const attack = 1 - Math.pow(0.0008, dt);
    const release = 1 - Math.pow(0.09, dt);
    meterL += (targetL - meterL) * (targetL > meterL ? attack : release);
    meterR += (targetR - meterR) * (targetR > meterR ? attack : release);

    dom.meterL.style.transform = `scaleX(${clamp(meterL, 0, 1).toFixed(3)})`;
    dom.meterR.style.transform = `scaleX(${clamp(meterR, 0, 1).toFixed(3)})`;
  }

  function animate(timestamp) {
    const dt = Math.min(0.06, Math.max(0.001, (timestamp - lastFrameTime) / 1000 || 0.016));
    lastFrameTime = timestamp;

    beatPulse = Math.max(0, beatPulse - dt * 3);

    if (state.playing && audio) {
      const now = audio.ctx.currentTime;
      while (visualQueue.length && visualQueue[0].time <= now) {
        const event = visualQueue.shift();
        if (now - event.time < 0.3) onStepVisual(event.step, event.bar);
      }
    }

    drawScope(timestamp, dt);
    updateMeters(dt);
    window.requestAnimationFrame(animate);
  }

  /* ---------- Knob interaction ---------- */

  function endKnobDrag(pointerId) {
    if (!knobDrag) return;
    if (pointerId !== undefined && knobDrag.pointerId !== pointerId) return;
    knobDrag = null;
    document.body.classList.remove("is-adjusting");
  }

  function bindKnob() {
    dom.volumeKnob.addEventListener("pointerdown", (event) => {
      if (event.pointerType === "mouse" && event.button !== 0) return;
      event.preventDefault();
      dom.volumeKnob.focus({ preventScroll: true });
      try { dom.volumeKnob.setPointerCapture(event.pointerId); } catch (_) { /* ignore */ }
      knobDrag = {
        pointerId: event.pointerId,
        startY: event.clientY,
        startVolume: state.volume
      };
      document.body.classList.add("is-adjusting");
    });

    dom.volumeKnob.addEventListener("pointermove", (event) => {
      if (!knobDrag || event.pointerId !== knobDrag.pointerId) return;
      const delta = (knobDrag.startY - event.clientY) * 0.62;
      setVolume(knobDrag.startVolume + delta);
    });

    dom.volumeKnob.addEventListener("pointerup", (event) => endKnobDrag(event.pointerId));
    dom.volumeKnob.addEventListener("pointercancel", (event) => endKnobDrag(event.pointerId));
    dom.volumeKnob.addEventListener("lostpointercapture", (event) => endKnobDrag(event.pointerId));

    dom.volumeKnob.addEventListener("wheel", (event) => {
      event.preventDefault();
      setVolume(state.volume + (event.deltaY < 0 ? 2 : -2));
    }, { passive: false });

    dom.volumeKnob.addEventListener("dblclick", () => {
      setVolume(KNOB_DEFAULT);
      showToast(`总音量已复位 · ${KNOB_DEFAULT}%`);
    });

    dom.volumeKnob.addEventListener("keydown", (event) => {
      let next = state.volume;
      switch (event.key) {
        case "ArrowUp":
        case "ArrowRight": next += 2; break;
        case "ArrowDown":
        case "ArrowLeft": next -= 2; break;
        case "PageUp": next += 10; break;
        case "PageDown": next -= 10; break;
        case "Home": next = 0; break;
        case "End": next = 100; break;
        default: return;
      }
      event.preventDefault();
      setVolume(next);
    });
  }

  /* ---------- Events ---------- */

  function handleShortcut(event) {
    if (event.repeat || event.ctrlKey || event.metaKey || event.altKey) return;

    const target = event.target;
    const tagName = target && target.tagName ? target.tagName.toLowerCase() : "";
    if (tagName === "textarea" || tagName === "select") return;
    if (tagName === "input") return;
    if (target && typeof target.closest === "function" && target.closest('[role="slider"]')) return;

    if (event.code === "Space" || event.key === " ") {
      event.preventDefault();
      togglePlay();
      return;
    }

    if (event.key === "r" || event.key === "R") {
      event.preventDefault();
      randomizePattern();
      return;
    }

    if (/^[1-5]$/.test(event.key)) {
      const index = Number(event.key) - 1;
      if (PRESETS[index]) {
        event.preventDefault();
        loadPreset(index);
      }
    }
  }

  function bindEvents() {
    dom.playButton.addEventListener("click", () => { togglePlay(); });

    dom.bpmRange.addEventListener("input", (event) => {
      setBpm(event.target.value, { source: "range" });
    });
    dom.bpmDown.addEventListener("click", () => setBpm(state.bpm - 1));
    dom.bpmUp.addEventListener("click", () => setBpm(state.bpm + 1));

    dom.volumeRange.addEventListener("input", (event) => {
      setVolume(event.target.value, { source: "range" });
    });

    dom.randomButton.addEventListener("click", randomizePattern);
    dom.clearButton.addEventListener("click", clearPattern);

    dom.randomButton.addEventListener("animationend", (event) => {
      if (event.target.classList.contains("action-btn__icon")) {
        dom.randomButton.classList.remove("is-spinning");
      }
    });

    dom.presets.addEventListener("click", (event) => {
      const button = event.target.closest(".preset");
      if (!button) return;
      loadPreset(Number(button.dataset.preset));
    });

    dom.trackRows.addEventListener("click", (event) => {
      const audition = event.target.closest(".track__audition");
      if (audition) {
        previewVoice(TRACKS[Number(audition.dataset.trackIndex)].key);
        return;
      }

      const mute = event.target.closest(".track__mute");
      if (mute) {
        toggleMute(Number(mute.dataset.trackIndex));
        return;
      }

      const cell = event.target.closest(".step");
      if (cell) {
        toggleStep(Number(cell.dataset.trackIndex), Number(cell.dataset.step));
      }
    });

    window.addEventListener("keydown", handleShortcut);
    bindKnob();
  }

  /* ---------- Boot ---------- */

  function init() {
    vizCtx = dom.visualizer.getContext("2d");
    beatPipEls = Array.from(dom.beatPips.querySelectorAll(".beat-pip"));

    buildRuler();
    buildTrackRows();
    buildPresets();
    buildKnobTicks();
    bindEvents();

    loadPreset(0, { silent: true });
    setVolume(KNOB_DEFAULT, { source: "init" });
    updateTransportUI();

    resizeCanvas();
    if ("ResizeObserver" in window) {
      const observer = new ResizeObserver(resizeCanvas);
      observer.observe(dom.visualizer);
    } else {
      window.addEventListener("resize", resizeCanvas);
    }

    lastFrameTime = performance.now();
    window.requestAnimationFrame(animate);
  }

  // Compact public API for integration and quick console experiments.
  window.NeonBeats = Object.freeze({
    get state() {
      return {
        bpm: state.bpm,
        volume: state.volume,
        playing: state.playing,
        activePreset: state.activePreset,
        currentStep: state.currentStep,
        muted: [...state.muted],
        pattern: clonePattern()
      };
    },
    togglePlay,
    loadPreset,
    randomizePattern,
    setBpm,
    setVolume
  });

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init, { once: true });
  } else {
    init();
  }
})();
