/* ============================================================
 *  ASTRA ABYSS · 星渊协议
 *  audio.js — fully synthesized SFX + ambient synth soundtrack
 *  (Web Audio API, no external assets)
 * ============================================================ */
(function () {
  'use strict';

  function pref(key, fallback) {
    try {
      const v = localStorage.getItem(key);
      return v === null ? fallback : v === '1';
    } catch (e) { return fallback; }
  }
  function savePref(key, on) {
    try { localStorage.setItem(key, on ? '1' : '0'); } catch (e) { /* ignore */ }
  }

  class AstraAudio {
    constructor() {
      this.ctx = null;
      this.master = null;
      this.sfxBus = null;
      this.musicBus = null;
      this.delay = null;
      this.noiseBuf = null;
      this.sfxOn = pref('astra_abyss_sfx', true);
      this.musicOn = pref('astra_abyss_music', true);
      this._musicTimer = null;
      this._musicStep = 0;
      this._musicNext = 0;
      this._musicNodes = [];
      this._last = {};
      this._duck = 1;
      this._pausedDuck = false;
    }

    init() {
      if (this.ctx) {
        if (this.ctx.state === 'suspended') this.ctx.resume().catch(() => {});
        return;
      }
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      try {
        this.ctx = new AC();
      } catch (e) { this.ctx = null; return; }

      const c = this.ctx;
      const comp = c.createDynamicsCompressor();
      comp.threshold.value = -16;
      comp.knee.value = 22;
      comp.ratio.value = 5;
      comp.attack.value = 0.004;
      comp.release.value = 0.22;
      comp.connect(c.destination);

      this.master = c.createGain();
      this.master.gain.value = 0.92;
      this.master.connect(comp);

      this.sfxBus = c.createGain();
      this.sfxBus.gain.value = this.sfxOn ? 1 : 0;
      this.sfxBus.connect(this.master);

      this.musicBus = c.createGain();
      this.musicBus.gain.value = 0;
      this.musicBus.connect(this.master);

      this.delay = c.createDelay(1.0);
      this.delay.delayTime.value = 0.32;
      const fb = c.createGain(); fb.gain.value = 0.32;
      const dlp = c.createBiquadFilter(); dlp.type = 'lowpass'; dlp.frequency.value = 2200;
      const dwet = c.createGain(); dwet.gain.value = 0.35;
      this.delay.connect(dlp); dlp.connect(fb); fb.connect(this.delay);
      dlp.connect(dwet); dwet.connect(this.musicBus);
      this._delaySend = this.delay;

      // white-noise buffer
      const len = Math.floor(c.sampleRate * 2);
      this.noiseBuf = c.createBuffer(1, len, c.sampleRate);
      const data = this.noiseBuf.getChannelData(0);
      for (let i = 0; i < len; i++) data[i] = Math.random() * 2 - 1;

      this._applyMusicVol();
      if (this.musicOn) this._startMusic();
      if (this.ctx.state === 'suspended') this.ctx.resume().catch(() => {});
    }

    setSfx(on) {
      this.sfxOn = on; savePref('astra_abyss_sfx', on);
      if (this.sfxBus) this.sfxBus.gain.setTargetAtTime(on ? 1 : 0, this.ctx.currentTime, 0.03);
    }
    setMusic(on) {
      this.musicOn = on; savePref('astra_abyss_music', on);
      if (!this.ctx) { if (on) this.init(); return; }
      this._applyMusicVol();
      if (on) this._startMusic(); else this._stopMusic();
    }
    _applyMusicVol() {
      if (!this.musicBus) return;
      const target = this.musicOn ? 0.235 * this._duck : 0;
      this.musicBus.gain.setTargetAtTime(target, this.ctx.currentTime, 0.25);
    }
    setDuck(mult, paused) {
      this._duck = mult; this._pausedDuck = !!paused;
      this._applyMusicVol();
    }

    /* ---------------- low-level helpers ---------------- */
    _can(name, ms) {
      const t = performance.now();
      if (this._last[name] && t - this._last[name] < ms) return false;
      this._last[name] = t;
      return true;
    }
    _tone(o) {
      if (!this.ctx || !this.sfxOn && !o.music) return;
      if (this.ctx.state === 'suspended') return;
      const c = this.ctx;
      const t = c.currentTime + (o.delay || 0);
      const osc = c.createOscillator();
      osc.type = o.type || 'sine';
      osc.frequency.setValueAtTime(Math.max(20, o.f0), t);
      if (o.f1) osc.frequency.exponentialRampToValueAtTime(Math.max(20, o.f1), t + o.dur * (o.bend || 1));
      if (o.detune) osc.detune.value = o.detune;
      const g = c.createGain();
      const vol = Math.max(0.0001, o.vol || 0.05);
      const atk = o.attack === undefined ? 0.004 : o.attack;
      g.gain.setValueAtTime(0.0001, t);
      g.gain.linearRampToValueAtTime(vol, t + atk);
      if (o.sustain === undefined) {
        g.gain.exponentialRampToValueAtTime(0.0001, t + o.dur);
      } else {
        g.gain.setValueAtTime(vol, t + Math.max(atk, o.dur * o.sustain));
        g.gain.exponentialRampToValueAtTime(0.0001, t + o.dur);
      }
      let node = osc;
      if (o.lp) {
        const f = c.createBiquadFilter(); f.type = 'lowpass'; f.frequency.value = o.lp; f.Q.value = o.q || 0.7;
        osc.connect(f); node = f;
      }
      node.connect(g);
      const dest = o.music ? this.musicBus : this.sfxBus;
      g.connect(dest);
      if (o.send && this._delaySend) { const sg = c.createGain(); sg.gain.value = o.send; g.connect(sg); sg.connect(this._delaySend); }
      osc.start(t); osc.stop(t + o.dur + 0.06);
    }
    _noise(o) {
      if (!this.ctx || !this.noiseBuf || (!this.sfxOn && !o.music)) return;
      if (this.ctx.state === 'suspended') return;
      const c = this.ctx;
      const t = c.currentTime + (o.delay || 0);
      const src = c.createBufferSource();
      src.buffer = this.noiseBuf;
      src.loop = true;
      const f = c.createBiquadFilter();
      f.type = o.filter || 'lowpass';
      f.frequency.setValueAtTime(Math.max(30, o.f0 || 1000), t);
      if (o.f1) f.frequency.exponentialRampToValueAtTime(Math.max(30, o.f1), t + o.dur);
      f.Q.value = o.q === undefined ? 0.8 : o.q;
      const g = c.createGain();
      const vol = Math.max(0.0001, o.vol || 0.08);
      const atk = o.attack === undefined ? 0.006 : o.attack;
      g.gain.setValueAtTime(0.0001, t);
      g.gain.linearRampToValueAtTime(vol, t + atk);
      g.gain.exponentialRampToValueAtTime(0.0001, t + o.dur);
      src.connect(f); f.connect(g);
      const dest = o.music ? this.musicBus : this.sfxBus;
      g.connect(dest);
      if (o.send && this._delaySend) { const sg = c.createGain(); sg.gain.value = o.send; g.connect(sg); sg.connect(this._delaySend); }
      src.start(t, Math.random() * 1.2); src.stop(t + o.dur + 0.06);
    }

    /* ---------------- public SFX ---------------- */
    play(name, data) {
      if (!this.ctx) return;
      data = data || {};
      const r = Math.random();
      switch (name) {
        case 'wave_start':
          this._tone({ type: 'triangle', f0: 330, f1: 440, dur: 0.24, vol: 0.05, send: 0.2 });
          this._tone({ type: 'sine', f0: 660, f1: 880, dur: 0.34, vol: 0.03, delay: 0.1, send: 0.25 });
          break;
        case 'snipe_charge':
          if (!this._can('snipe_charge', 150)) break;
          this._tone({ type: 'sawtooth', f0: 220, f1: 880, dur: 0.8, vol: 0.035, lp: 1600, attack: 0.25 });
          break;
        case 'meteor_boom':
          if (!this._can('meteor_boom', 70)) break;
          this._noise({ filter: 'lowpass', f0: 760, f1: 120, dur: 0.48, vol: 0.15 });
          this._tone({ type: 'sine', f0: 88, f1: 32, dur: 0.42, vol: 0.14 });
          this._noise({ filter: 'bandpass', f0: 1700, dur: 0.16, vol: 0.045, q: 0.7, delay: 0.01 });
          break;
        case 'click':
          this._tone({ type: 'triangle', f0: 680, f1: 980, dur: 0.07, vol: 0.055 });
          break;
        case 'hover':
          if (!this._can('hover', 45)) break;
          this._tone({ type: 'sine', f0: 1180, dur: 0.035, vol: 0.022 });
          break;
        case 'select':
          this._tone({ type: 'triangle', f0: 520, f1: 760, dur: 0.1, vol: 0.06 });
          this._tone({ type: 'sine', f0: 1040, dur: 0.14, vol: 0.035, delay: 0.06 });
          break;
        case 'shoot_pulse':
          if (!this._can('shoot_pulse', 42)) break;
          this._tone({ type: 'sawtooth', f0: 1080 * (0.92 + r * 0.16), f1: 420, dur: 0.075, vol: 0.04, lp: 2600 });
          this._noise({ filter: 'highpass', f0: 2600, dur: 0.035, vol: 0.016 });
          break;
        case 'shoot_scatter':
          if (!this._can('shoot_scatter', 55)) break;
          this._noise({ filter: 'bandpass', f0: 1700, f1: 380, dur: 0.17, vol: 0.12, q: 0.6 });
          this._tone({ type: 'sine', f0: 150, f1: 55, dur: 0.13, vol: 0.085 });
          break;
        case 'shoot_rail':
          if (!this._can('shoot_rail', 60)) break;
          this._tone({ type: 'sawtooth', f0: 1600, f1: 160, dur: 0.3, vol: 0.07, lp: 3000 });
          this._noise({ filter: 'bandpass', f0: 3200, f1: 600, dur: 0.24, vol: 0.07, q: 1.1 });
          this._tone({ type: 'sine', f0: 110, f1: 45, dur: 0.2, vol: 0.07 });
          break;
        case 'shoot_arc':
          if (!this._can('shoot_arc', 50)) break;
          this._tone({ type: 'square', f0: 1900 * (0.9 + r * 0.2), f1: 700, dur: 0.075, vol: 0.033, lp: 3800 });
          this._noise({ filter: 'bandpass', f0: 4200, dur: 0.075, vol: 0.038, q: 2.4 });
          this._tone({ type: 'triangle', f0: 1350, f1: 560, dur: 0.06, vol: 0.035, delay: 0.035 });
          break;
        case 'shoot_swarm':
          if (!this._can('shoot_swarm', 55)) break;
          this._noise({ filter: 'bandpass', f0: 480, f1: 2400, dur: 0.2, vol: 0.062, q: 1.4 });
          this._tone({ type: 'triangle', f0: 230, f1: 500, dur: 0.16, vol: 0.04 });
          break;
        case 'drone_shoot':
          if (!this._can('drone_shoot', 80)) break;
          this._tone({ type: 'sine', f0: 1240, f1: 720, dur: 0.055, vol: 0.022 });
          break;
        case 'hit':
          if (!this._can('hit', 28)) break;
          this._noise({ filter: 'highpass', f0: 2400, dur: 0.028, vol: 0.032 });
          this._tone({ type: 'sine', f0: 360, f1: 170, dur: 0.045, vol: 0.025 });
          break;
        case 'crit':
          if (!this._can('crit', 45)) break;
          this._tone({ type: 'triangle', f0: 1720 * (0.94 + r * 0.12), f1: 2380, dur: 0.09, vol: 0.05 });
          this._noise({ filter: 'highpass', f0: 4200, dur: 0.04, vol: 0.026 });
          break;
        case 'kill':
          if (!this._can('kill', 45)) break;
          this._noise({ filter: 'bandpass', f0: 1100, f1: 300, dur: 0.2, vol: 0.085, q: 0.6 });
          this._tone({ type: 'sine', f0: 150, f1: 48, dur: 0.19, vol: 0.075 });
          break;
        case 'explode':
          this._noise({ filter: 'lowpass', f0: 1000, f1: 130, dur: 0.62, vol: 0.22 });
          this._tone({ type: 'sine', f0: 96, f1: 30, dur: 0.5, vol: 0.19 });
          this._noise({ filter: 'bandpass', f0: 1900, dur: 0.2, vol: 0.055, q: 0.8, delay: 0.015 });
          break;
        case 'boss_explode':
          this._noise({ filter: 'lowpass', f0: 1500, f1: 70, dur: 1.5, vol: 0.32 });
          this._tone({ type: 'sine', f0: 82, f1: 22, dur: 1.35, vol: 0.3 });
          this._noise({ filter: 'bandpass', f0: 2300, f1: 400, dur: 0.35, vol: 0.1, delay: 0.22 });
          this._noise({ filter: 'lowpass', f0: 900, f1: 90, dur: 0.9, vol: 0.2, delay: 0.36 });
          this._tone({ type: 'sine', f0: 64, f1: 26, dur: 0.9, vol: 0.19, delay: 0.38 });
          break;
        case 'hurt':
          this._tone({ type: 'sawtooth', f0: 260, f1: 65, dur: 0.3, vol: 0.15, lp: 900 });
          this._noise({ filter: 'bandpass', f0: 760, f1: 260, dur: 0.22, vol: 0.11, q: 0.7 });
          break;
        case 'shield_hit':
          this._tone({ type: 'sine', f0: 900, f1: 1380, dur: 0.16, vol: 0.075 });
          this._tone({ type: 'triangle', f0: 1800, f1: 2100, dur: 0.11, vol: 0.035 });
          break;
        case 'shield_break':
          this._noise({ filter: 'highpass', f0: 600, f1: 4800, dur: 0.32, vol: 0.12 });
          this._tone({ type: 'triangle', f0: 1500, f1: 260, dur: 0.3, vol: 0.06 });
          break;
        case 'shield_ready':
          if (!this._can('shield_ready', 600)) break;
          this._tone({ type: 'sine', f0: 660, f1: 990, dur: 0.2, vol: 0.04 });
          break;
        case 'dash':
          if (!this._can('dash', 90)) break;
          this._noise({ filter: 'bandpass', f0: 280, f1: 2600, dur: 0.24, vol: 0.11, q: 1.2 });
          this._tone({ type: 'sine', f0: 180, f1: 520, dur: 0.2, vol: 0.045 });
          break;
        case 'nova':
          this._tone({ type: 'sine', f0: 150, f1: 42, dur: 0.55, vol: 0.17 });
          this._noise({ filter: 'bandpass', f0: 2600, f1: 260, dur: 0.38, vol: 0.11, q: 0.7 });
          break;
        case 'pickup':
          if (!this._can('pickup', 42)) break;
          this._tone({ type: 'sine', f0: 860 + r * 260, f1: 1400 + r * 200, dur: 0.075, vol: 0.034 });
          break;
        case 'heal':
          this._tone({ type: 'sine', f0: 520, f1: 780, dur: 0.2, vol: 0.055 });
          this._tone({ type: 'triangle', f0: 780, f1: 1040, dur: 0.22, vol: 0.04, delay: 0.09 });
          break;
        case 'levelup':
          [523, 659, 784, 1047].forEach((f, i) => {
            this._tone({ type: 'triangle', f0: f, dur: 0.34, vol: 0.06, delay: i * 0.085, send: 0.25 });
            this._tone({ type: 'sine', f0: f * 2, dur: 0.26, vol: 0.022, delay: i * 0.085 + 0.02 });
          });
          break;
        case 'wave_clear':
          [392, 523, 659, 784].forEach((f, i) => {
            this._tone({ type: 'triangle', f0: f, dur: 0.6, vol: 0.043, delay: i * 0.1, send: 0.3 });
          });
          break;
        case 'boss_warn':
          [0, 0.72].forEach((d, i) => {
            const f = i === 0 ? 82 : 65;
            this._tone({ type: 'sawtooth', f0: f, dur: 0.62, vol: 0.14, lp: 700, delay: d, attack: 0.06 });
            this._tone({ type: 'square', f0: f * 1.5, dur: 0.58, vol: 0.045, lp: 800, delay: d, attack: 0.08 });
          });
          this._noise({ filter: 'lowpass', f0: 320, dur: 1.3, vol: 0.13, attack: 0.4 });
          break;
        case 'boss_phase':
          this._tone({ type: 'sine', f0: 72, f1: 26, dur: 1.0, vol: 0.24 });
          this._noise({ filter: 'bandpass', f0: 280, f1: 2000, dur: 0.75, vol: 0.12, q: 0.8 });
          this._tone({ type: 'triangle', f0: 280, f1: 1100, dur: 0.7, vol: 0.055, attack: 0.1 });
          break;
        case 'summon':
          this._noise({ filter: 'bandpass', f0: 560, f1: 2300, dur: 0.28, vol: 0.065, q: 1 });
          this._tone({ type: 'sine', f0: 170, f1: 440, dur: 0.24, vol: 0.055 });
          break;
        case 'laser_charge':
          this._tone({ type: 'sawtooth', f0: 90, f1: 880, dur: 0.82, vol: 0.055, lp: 1600, attack: 0.15 });
          this._noise({ filter: 'highpass', f0: 1800, dur: 0.8, vol: 0.04, attack: 0.5 });
          break;
        case 'laser_fire':
          this._noise({ filter: 'bandpass', f0: 1600, dur: 0.38, vol: 0.11, q: 0.7 });
          this._tone({ type: 'sawtooth', f0: 160, f1: 110, dur: 0.36, vol: 0.07, lp: 900 });
          break;
        case 'meteor_warn':
          if (!this._can('meteor_warn', 120)) break;
          this._tone({ type: 'sine', f0: 640, f1: 320, dur: 0.18, vol: 0.028 });
          break;
        case 'enemy_fire':
          if (!this._can('enemy_fire', 60)) break;
          this._tone({ type: 'triangle', f0: 480, f1: 250, dur: 0.1, vol: 0.026, lp: 1800 });
          break;
        case 'teleport':
          if (!this._can('teleport', 70)) break;
          this._noise({ filter: 'bandpass', f0: 900, f1: 300, dur: 0.35, vol: 0.045, q: 1.6 });
          this._tone({ type: 'sine', f0: 280, f1: 90, dur: 0.3, vol: 0.035 });
          break;
        case 'pause':
          this._tone({ type: 'triangle', f0: 620, f1: 440, dur: 0.12, vol: 0.05 });
          break;
        case 'resume':
          this._tone({ type: 'triangle', f0: 440, f1: 660, dur: 0.12, vol: 0.05 });
          break;
        case 'game_over':
          [392, 330, 262, 196].forEach((f, i) => {
            this._tone({ type: 'sawtooth', f0: f, dur: 0.75, vol: 0.06, lp: 800, delay: i * 0.28, send: 0.35, attack: 0.03 });
          });
          this._tone({ type: 'sine', f0: 84, f1: 32, dur: 1.3, vol: 0.22, delay: 0.82 });
          this._noise({ filter: 'lowpass', f0: 700, f1: 80, dur: 1.4, vol: 0.1, delay: 0.82 });
          break;
        case 'victory':
          [392, 523, 659, 784, 1047, 1319, 1568].forEach((f, i) => {
            this._tone({ type: 'triangle', f0: f, dur: 0.8, vol: 0.06, delay: i * 0.11, send: 0.35 });
            this._tone({ type: 'sine', f0: f / 2, dur: 0.7, vol: 0.035, delay: i * 0.11 });
          });
          break;
        case 'record':
        case 'new_record':
          [1047, 1319, 1568, 2093].forEach((f, i) => this._tone({ type: 'sine', f0: f, dur: 0.45, vol: 0.04, delay: i * 0.07, send: 0.4 }));
          break;
      }
    }

    /* ---------------- generative ambient soundtrack ---------------- */
    _startMusic() {
      if (this._musicTimer || !this.ctx) return;
      this._musicNext = this.ctx.currentTime + 0.12;
      this._musicTimer = setInterval(() => this._scheduleMusic(), 95);
      this._scheduleMusic();
    }
    _stopMusic() {
      if (this._musicTimer) { clearInterval(this._musicTimer); this._musicTimer = null; }
    }
    _scheduleMusic() {
      if (!this.ctx || !this.musicOn) return;
      if (this.ctx.state !== 'running') return;
      const stepDur = 60 / 92 / 4; // sixteenth
      let guard = 0;
      while (this._musicNext < this.ctx.currentTime + 0.24 && guard++ < 16) {
        this._scheduleStep(this._musicStep, this._musicNext);
        this._musicStep = (this._musicStep + 1) % 128;
        this._musicNext += stepDur;
      }
    }
    _scheduleStep(step, t) {
      const c = this.ctx, bpm = 92, beat = 60 / bpm, stepDur = beat / 4;
      const chords = [
        { root: 45, notes: [0, 3, 7, 10, 14] }, // Am9
        { root: 41, notes: [0, 4, 7, 11, 14] }, // Fmaj7
        { root: 36, notes: [0, 4, 7, 11, 14] }, // Cmaj7
        { root: 40, notes: [0, 3, 7, 10, 14] }  // Em7
      ];
      const chordIndex = Math.floor(step / 32) % chords.length;
      const chord = chords[chordIndex];
      const local = step % 32;
      const loopT = t - c.currentTime;
      const mtof = m => 440 * Math.pow(2, (m - 69) / 12);

      // ---- pad chord (every 32 steps) ----
      if (local === 0) {
        const dur = 32 * stepDur + 2.2;
        const padGain = c.createGain();
        padGain.gain.setValueAtTime(0.0001, t);
        padGain.gain.linearRampToValueAtTime(0.115, t + 1.1);
        padGain.gain.setValueAtTime(0.115, t + 32 * stepDur - 1.2);
        padGain.gain.exponentialRampToValueAtTime(0.0001, t + dur);
        const lp = c.createBiquadFilter(); lp.type = 'lowpass'; lp.frequency.value = 780; lp.Q.value = 0.4;
        padGain.connect(lp); lp.connect(this.musicBus);
        chord.notes.slice(0, 4).forEach((iv, i) => {
          for (let det = -5; det <= 5; det += 10) {
            const o = c.createOscillator();
            o.type = i === 0 ? 'triangle' : 'sawtooth';
            o.frequency.value = mtof(chord.root + 12 + iv);
            o.detune.value = det + (i % 2 ? 2 : -2);
            const og = c.createGain(); og.gain.value = i === 0 ? 0.24 : 0.085;
            o.connect(og); og.connect(padGain);
            o.start(t); o.stop(t + dur + 0.1);
          }
        });
      }

      // ---- sub bass ----
      if (local % 8 === 0) {
        const isLift = local === 8 || local === 24;
        const midi = chord.root - 12 + (isLift ? 12 : 0);
        const o = c.createOscillator(); o.type = 'sine'; o.frequency.value = mtof(midi);
        const saw = c.createOscillator(); saw.type = 'sawtooth'; saw.frequency.value = mtof(midi);
        const lp = c.createBiquadFilter(); lp.type = 'lowpass'; lp.frequency.value = 260; lp.Q.value = 2;
        const g = c.createGain();
        const dur = beat * 1.6;
        g.gain.setValueAtTime(0.0001, t);
        g.gain.linearRampToValueAtTime(0.17, t + 0.025);
        g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
        o.connect(g); saw.connect(lp); lp.connect(g); g.connect(this.musicBus);
        o.start(t); o.stop(t + dur + 0.05); saw.start(t); saw.stop(t + dur + 0.05);
      }

      // ---- soft pulse kick ----
      if (local % 8 === 0) {
        const o = c.createOscillator(); o.type = 'sine';
        o.frequency.setValueAtTime(115, t);
        o.frequency.exponentialRampToValueAtTime(42, t + 0.16);
        const g = c.createGain();
        g.gain.setValueAtTime(0.0001, t);
        g.gain.linearRampToValueAtTime(0.15, t + 0.008);
        g.gain.exponentialRampToValueAtTime(0.0001, t + 0.22);
        o.connect(g); g.connect(this.musicBus);
        o.start(t); o.stop(t + 0.26);
      }

      // ---- airy hat ----
      if (local % 4 === 2) {
        const src = c.createBufferSource(); src.buffer = this.noiseBuf;
        const hp = c.createBiquadFilter(); hp.type = 'highpass'; hp.frequency.value = 6500;
        const g = c.createGain(); const d = 0.035 + (local % 8 === 6 ? 0.03 : 0);
        g.gain.setValueAtTime(0.0001, t);
        g.gain.linearRampToValueAtTime(0.018, t + 0.004);
        g.gain.exponentialRampToValueAtTime(0.0001, t + d);
        src.connect(hp); hp.connect(g); g.connect(this.musicBus);
        src.start(t, Math.random()); src.stop(t + d + 0.02);
      }

      // ---- crystalline arpeggio ----
      const arpSteps = [0, 2, 4, 6, 8, 10, 12, 14, 18, 20, 22, 24, 26, 28, 30];
      if (arpSteps.includes(local)) {
        const patt = [0, 2, 1, 3, 2, 4, 3, 1, 2, 4, 3, 2, 1, 3, 4];
        const idx = arpSteps.indexOf(local);
        const iv = chord.notes[patt[idx] % chord.notes.length];
        const midi = chord.root + 24 + iv;
        const o = c.createOscillator(); o.type = idx % 3 === 0 ? 'triangle' : 'sine';
        o.frequency.value = mtof(midi);
        const g = c.createGain();
        const dur = 0.42 + (idx % 2) * 0.15;
        g.gain.setValueAtTime(0.0001, t);
        g.gain.linearRampToValueAtTime(idx % 4 === 0 ? 0.036 : 0.024, t + 0.008);
        g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
        o.connect(g); g.connect(this.musicBus);
        const send = c.createGain(); send.gain.value = 0.55; g.connect(send); send.connect(this._delaySend);
        o.start(t); o.stop(t + dur + 0.05);
      }
    }
  }

  window.AstraAudio = AstraAudio;
})();
