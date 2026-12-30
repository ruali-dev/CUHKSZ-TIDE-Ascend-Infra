/* ============================================================
 *  ASTRA ABYSS · 星渊协议
 *  game.js — simulation, rendering, progression & boss encounters
 *  (single canvas, fixed 1600×900 logical space)
 * ============================================================ */
(function () {
  'use strict';

  const D = window.AstraData;
  const TAU = Math.PI * 2;
  const W = 1600, H = 900;
  const PAD_X = 46, PAD_TOP = 64, PAD_BOTTOM = 50;
  const MAX_PARTICLES = 820;

  const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
  const lerp = (a, b, t) => a + (b - a) * t;
  const rand = (a, b) => a + Math.random() * (b - a);
  const randInt = (a, b) => Math.floor(rand(a, b + 1));
  const pick = (arr) => arr[Math.floor(Math.random() * arr.length)];
  const dist = (ax, ay, bx, by) => Math.hypot(ax - bx, ay - by);

  function angDiff(from, to) {
    let d = (to - from) % TAU;
    if (d > Math.PI) d -= TAU;
    if (d < -Math.PI) d += TAU;
    return d;
  }
  function hexToRgb(hex) {
    if (typeof hex !== 'string') return null;
    let h = hex.replace('#', '');
    if (h.length === 3) h = h[0] + h[0] + h[1] + h[1] + h[2] + h[2];
    if (h.length !== 6) return null;
    const n = parseInt(h, 16);
    if (Number.isNaN(n)) return null;
    return { r: (n >> 16) & 255, g: (n >> 8) & 255, b: n & 255 };
  }
  function rgba(hex, a) {
    const c = hexToRgb(hex) || { r: 255, g: 255, b: 255 };
    return 'rgba(' + c.r + ',' + c.g + ',' + c.b + ',' + a + ')';
  }
  function mulberry(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  /* Boss attack rotations per phase. Every entry: {name, dur}. */
  const BOSS_PATTERNS = {
    prism: {
      1: [{ name: 'fan', dur: 4.0 }, { name: 'spiral', dur: 4.2 }, { name: 'fan', dur: 3.6 }, { name: 'ring', dur: 3.4 }],
      2: [{ name: 'spiral', dur: 4.5 }, { name: 'fan', dur: 3.8 }, { name: 'summon', dur: 2.5 }, { name: 'ring', dur: 3.4 }, { name: 'fan', dur: 3.6 }],
      3: [{ name: 'cross', dur: 3.9 }, { name: 'spiral', dur: 4.6 }, { name: 'ring', dur: 3.6 }, { name: 'fan', dur: 3.8 }, { name: 'summon', dur: 2.3 }]
    },
    leviathan: {
      1: [{ name: 'ring', dur: 4.2 }, { name: 'fan', dur: 3.7 }, { name: 'meteor', dur: 4.0 }, { name: 'ring', dur: 3.4 }],
      2: [{ name: 'spiral', dur: 4.6 }, { name: 'meteor', dur: 4.2 }, { name: 'laser', dur: 3.7 }, { name: 'summon', dur: 2.5 }, { name: 'ring', dur: 3.6 }],
      3: [{ name: 'laser', dur: 3.8 }, { name: 'ring', dur: 3.6 }, { name: 'spiral', dur: 4.8 }, { name: 'meteor', dur: 4.3 }, { name: 'fan', dur: 3.6 }]
    },
    sovereign: {
      1: [{ name: 'spiral', dur: 4.8 }, { name: 'fan', dur: 3.9 }, { name: 'ring', dur: 3.6 }, { name: 'meteor', dur: 4.0 }],
      2: [{ name: 'cross', dur: 4.0 }, { name: 'summon', dur: 2.5 }, { name: 'spiral', dur: 4.8 }, { name: 'ring', dur: 3.6 }, { name: 'fan', dur: 3.8 }, { name: 'meteor', dur: 4.0 }],
      3: [{ name: 'cross', dur: 4.2 }, { name: 'spiral', dur: 5.0 }, { name: 'ring', dur: 3.8 }, { name: 'laser', dur: 3.8 }, { name: 'meteor', dur: 4.2 }, { name: 'fan', dur: 3.8 }]
    }
  };
  const BOSS_NAMES = { prism: '棱镜监视者', leviathan: '虚空利维坦', sovereign: '星渊主宰' };
  const ELITE_PREFIX = ['炽金', '虚空', '猩红', '寂灭', '星蚀'];

  const FALLBACK_CARDS = [
    { id: 'emergency_repair', name: '应急修复', en: 'EMERGENCY REPAIR', tag: '生存', rarity: 'common', max: 99, icon: 'heal', fallback: true, desc: '立即修复 <b>25</b> 点装甲。', apply(run, p) { p.hull = Math.min(p.maxHull, p.hull + 25); } },
    { id: 'emergency_power', name: '应急供能', en: 'EMERGENCY POWER', tag: '火力', rarity: 'common', max: 99, icon: 'damage', fallback: true, desc: '所有伤害 <b>+10%</b>。', apply(run) { run.stats.damage *= 1.10; } },
    { id: 'emergency_plating', name: '临时镀层', en: 'FIELD PLATING', tag: '生存', rarity: 'common', max: 99, icon: 'armor', fallback: true, desc: '最大装甲 <b>+10</b>，并修复 10 点装甲。', apply(run, p) { p.maxHull += 10; p.hull = Math.min(p.maxHull, p.hull + 10); } }
  ];

  class AstraGame {
    constructor(canvas) {
      this.canvas = canvas;
      this.ctx = canvas.getContext('2d', { alpha: false });
      this.ratio = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.round(W * this.ratio);
      canvas.height = Math.round(H * this.ratio);
      this.ctx.setTransform(this.ratio, 0, 0, this.ratio, 0, 0);
      this.ctx.imageSmoothingEnabled = true;

      this.audio = null;
      this.hooks = {};
      this.input = { keys: new Set(), mouse: { x: 800, y: 430 }, mouseDown: false };

      this.state = 'menu';
      this.clock = 0;
      this.weaponId = 'pulse';
      this.weapon = D.WEAPONS.pulse;
      this.player = null;
      this.run = null;

      this.enemies = [];
      this.boss = null;
      this.pBullets = [];
      this.missiles = [];
      this.eBullets = [];
      this.portals = [];
      this.orbs = [];
      this.hazards = [];
      this.particles = [];
      this.shockwaves = [];
      this.arcs = [];
      this.floats = [];
      this.shootingStars = [];
      this.epicBoom = null;
      this.drones = [];

      this.nextId = 1;
      this.pendingLevelUps = 0;
      this.choices = [];
      this.levelChoices = [];
      this.waveState = 'combat';
      this.intermissionT = 0;
      this.waveClearDone = false;
      this.shake = 0;
      this.hitStop = 0;
      this.hurtFlash = 0;
      this.screenFlash = 0;
      this.deathT = 0;
      this.shootStarT = 1.2;
      this.lowHullPulse = 0;

      this.glowCache = {};
      this._initBackground();
    }

    bindAudio(audio) { this.audio = audio; }
    setHooks(h) { this.hooks = h || {}; }
    sfx(name, data) { if (this.audio) this.audio.play(name, data); }

    setPreviewWeapon(id) {
      if (!D.WEAPONS[id]) return;
      this.weaponId = id;
      this.weapon = D.WEAPONS[id];
    }

    /* ============================================================
     *  BACKGROUND ASSETS (procedural, generated once)
     * ============================================================ */
    _initBackground() {
      const rng = mulberry(7741);
      const mk = (count, seed) => {
        const r = mulberry(seed);
        const arr = [];
        for (let i = 0; i < count; i++) {
          arr.push({
            x: r() * 1640, y: r() * 940,
            s: 0.55 + r() * 1.1,
            a: 0.25 + r() * 0.5,
            tw: 0.5 + r() * 2.2,
            ph: r() * TAU,
            big: r() < 0.12,
            hue: r()
          });
        }
        return arr;
      };
      this.starsFar = mk(120, 101);
      this.starsMid = mk(72, 202);
      this.starsNear = mk(32, 303);
      // give near stars more size and brightness
      this.starsNear.forEach(s => { s.s += 0.8; s.a = 0.65 + rng() * 0.35; s.big = rng() < 0.55; });

      this.nebA = this._buildNebula(881, [
        'rgba(74,104,255,.34)', 'rgba(126,74,255,.30)', 'rgba(38,170,255,.22)', 'rgba(180,70,220,.20)'
      ], 26, 1900, 1040);
      this.nebB = this._buildNebula(992, [
        'rgba(255,74,160,.20)', 'rgba(42,220,210,.22)', 'rgba(120,80,255,.22)', 'rgba(255,150,70,.12)'
      ], 22, 1900, 1040);
      this.planet = this._buildPlanet();

      this.bgGrad = this.ctx.createLinearGradient(0, 0, 0, H);
      this.bgGrad.addColorStop(0, '#02030b');
      this.bgGrad.addColorStop(0.45, '#050818');
      this.bgGrad.addColorStop(1, '#080515');
    }

    _buildNebula(seed, colors, blobs, w, h) {
      const cv = document.createElement('canvas');
      cv.width = w; cv.height = h;
      const x = cv.getContext('2d');
      const r = mulberry(seed);
      const dim = (col, k) => col.replace(/[\d.]+\)$/, (m) => (parseFloat(m) * k).toFixed(3) + ')');
      x.globalCompositeOperation = 'screen';
      for (let i = 0; i < blobs; i++) {
        const cx = r() * w, cy = r() * h;
        const rad = 160 + r() * 420;
        const col = colors[Math.floor(r() * colors.length)];
        const g = x.createRadialGradient(cx, cy, 0, cx, cy, rad);
        g.addColorStop(0, dim(col, 0.62));
        g.addColorStop(0.45, dim(col, 0.22));
        g.addColorStop(1, 'rgba(0,0,0,0)');
        x.fillStyle = g;
        x.fillRect(cx - rad, cy - rad, rad * 2, rad * 2);
      }
      // soft distant gas filaments (kept extremely faint so they read as nebula, not strokes)
      for (let i = 0; i < 10; i++) {
        const cx = r() * w, cy = r() * h, rad = 180 + r() * 320;
        const a0 = r() * TAU, a1 = a0 + 0.7 + r() * 1.4;
        x.strokeStyle = dim(colors[Math.floor(r() * colors.length)], 0.18);
        x.lineWidth = 34 + r() * 54;
        x.lineCap = 'round';
        x.beginPath();
        x.arc(cx, cy, rad, a0, a1);
        x.stroke();
      }
      // fine star dust
      x.globalCompositeOperation = 'source-over';
      for (let i = 0; i < 1400; i++) {
        const a = 0.05 + r() * 0.24;
        x.fillStyle = r() < 0.25 ? 'rgba(170,210,255,' + a + ')' : 'rgba(255,255,255,' + a + ')';
        const s = r() * 1.4 + 0.3;
        x.fillRect(r() * w, r() * h, s, s);
      }
      return cv;
    }

    _buildPlanet() {
      const S = 720, cx = S / 2, cy = S / 2, R = 190;
      const cv = document.createElement('canvas');
      cv.width = cv.height = S;
      const x = cv.getContext('2d');

      // atmospheric halo
      let g = x.createRadialGradient(cx, cy, R * 0.82, cx, cy, R * 1.72);
      g.addColorStop(0, 'rgba(96,154,255,.28)');
      g.addColorStop(0.45, 'rgba(86,110,255,.12)');
      g.addColorStop(1, 'rgba(60,60,180,0)');
      x.fillStyle = g;
      x.fillRect(0, 0, S, S);

      const drawRing = (front) => {
        x.save();
        x.translate(cx, cy + 14);
        x.rotate(-0.28);
        const rings = [
          { rx: R * 1.55, ry: R * 0.40, w: 12, c: 'rgba(150,178,255,.34)' },
          { rx: R * 1.78, ry: R * 0.48, w: 5, c: 'rgba(255,190,130,.24)' },
          { rx: R * 1.38, ry: R * 0.34, w: 3, c: 'rgba(200,220,255,.24)' }
        ];
        rings.forEach(ring => {
          for (let pass = 0; pass < 2; pass++) {
            const grad = x.createLinearGradient(-ring.rx, 0, ring.rx, 0);
            const a = pass === 0 ? 'rgba(0,0,0,0)' : ring.c;
            grad.addColorStop(0, 'rgba(0,0,0,0)');
            grad.addColorStop(0.18, ring.c);
            grad.addColorStop(0.5, 'rgba(210,232,255,.55)');
            grad.addColorStop(0.82, ring.c);
            grad.addColorStop(1, 'rgba(0,0,0,0)');
            x.strokeStyle = pass === 0 ? ring.c : grad;
            x.globalAlpha = pass === 0 ? 0.25 : 1;
            x.lineWidth = pass === 0 ? ring.w + 9 : ring.w;
            x.beginPath();
            if (front) x.ellipse(0, 0, ring.rx, ring.ry, 0, 0.04, Math.PI - 0.04);
            else x.ellipse(0, 0, ring.rx, ring.ry, 0, Math.PI + 0.04, TAU - 0.04);
            x.stroke();
          }
          x.globalAlpha = 1;
        });
        x.restore();
      };

      drawRing(false);

      // body
      x.save();
      x.beginPath(); x.arc(cx, cy, R, 0, TAU); x.clip();
      g = x.createRadialGradient(cx - R * 0.5, cy - R * 0.55, R * 0.1, cx, cy, R * 1.12);
      g.addColorStop(0, '#a9dcff');
      g.addColorStop(0.24, '#5d86e0');
      g.addColorStop(0.52, '#3a3a9a');
      g.addColorStop(0.78, '#1d194d');
      g.addColorStop(1, '#0a0822');
      x.fillStyle = g;
      x.fillRect(cx - R, cy - R, R * 2, R * 2);

      // cloud bands
      x.save();
      x.translate(cx, cy);
      x.rotate(-0.24);
      const bands = [
        { y: -R * 0.72, h: R * 0.2, c: 'rgba(150,215,255,.30)' },
        { y: -R * 0.45, h: R * 0.12, c: 'rgba(90,110,255,.35)' },
        { y: -R * 0.18, h: R * 0.25, c: 'rgba(185,130,255,.22)' },
        { y: R * 0.12, h: R * 0.1, c: 'rgba(100,180,255,.24)' },
        { y: R * 0.34, h: R * 0.2, c: 'rgba(70,60,190,.4)' },
        { y: R * 0.64, h: R * 0.14, c: 'rgba(150,110,255,.18)' }
      ];
      bands.forEach((b, i) => {
        x.fillStyle = b.c;
        x.beginPath();
        x.ellipse(Math.sin(i * 1.9) * 40, b.y, R * 1.5, b.h, 0, 0, TAU);
        x.fill();
      });
      // brighter cloud swirls
      x.strokeStyle = 'rgba(200,235,255,.16)';
      x.lineWidth = 10;
      x.lineCap = 'round';
      for (let i = 0; i < 5; i++) {
        x.beginPath();
        x.ellipse(-30 + i * 22, -R * 0.4 + i * R * 0.24, R * 0.95, 22 + (i % 2) * 10, 0.06 * i, 0.2, 2.4);
        x.stroke();
      }
      x.restore();

      // terminator shadow
      g = x.createRadialGradient(cx - R * 0.58, cy - R * 0.6, R * 0.2, cx + R * 0.25, cy + R * 0.3, R * 1.45);
      g.addColorStop(0, 'rgba(5,8,30,0)');
      g.addColorStop(0.55, 'rgba(5,8,30,.34)');
      g.addColorStop(1, 'rgba(2,3,14,.92)');
      x.fillStyle = g;
      x.fillRect(cx - R, cy - R, R * 2, R * 2);
      x.restore();

      // rim light
      x.save();
      x.strokeStyle = 'rgba(150,225,255,.72)';
      x.lineWidth = 3.2;
      x.shadowColor = '#71c8ff';
      x.shadowBlur = 22;
      x.beginPath(); x.arc(cx, cy, R - 1.5, -2.65, -0.32); x.stroke();
      x.strokeStyle = 'rgba(180,140,255,.5)';
      x.beginPath(); x.arc(cx, cy, R - 1.5, 0.42, 1.2); x.stroke();
      x.restore();

      drawRing(true);
      return cv;
    }

    /* ============================================================
     *  RUN LIFECYCLE
     * ============================================================ */
    enterMenu() {
      this.state = 'menu';
      this.player = null;
      this.run = null;
      this.boss = null;
      this.enemies = [];
      this.pBullets = [];
      this.missiles = [];
      this.eBullets = [];
      this.portals = [];
      this.orbs = [];
      this.hazards = [];
      this.particles = [];
      this.shockwaves = [];
      this.arcs = [];
      this.floats = [];
      this.epicBoom = null;
      this.drones = [];
      this.choices = [];
      this.pendingLevelUps = 0;
      this.hurtFlash = 0;
      this.shake = 0;
      this.input.mouseDown = false;
      this.shootingStars = [];
      if (this.audio) this.audio.setDuck(1, false);
    }

    startRun(weaponId) {
      const wid = D.WEAPONS[weaponId] ? weaponId : 'pulse';
      this.weaponId = wid;
      this.weapon = D.WEAPONS[wid];
      this.nextId = 1;
      this.enemies = [];
      this.boss = null;
      this.pBullets = [];
      this.missiles = [];
      this.eBullets = [];
      this.portals = [];
      this.orbs = [];
      this.hazards = [];
      this.particles = [];
      this.shockwaves = [];
      this.arcs = [];
      this.floats = [];
      this.drones = [];
      this.epicBoom = null;
      this.input.mouseDown = false;
      this.input.keys.clear();
      this.pendingLevelUps = 0;
      this.choices = [];
      this.levelChoices = [];
      this.shake = 0; this.hitStop = 0; this.hurtFlash = 0; this.screenFlash = 0;
      this.deathT = 0; this.waveClearDone = false;

      const run = {
        weaponId: wid, weaponMods: {}, upgrades: {},
        level: 1, xp: 0, xpNext: this.xpForLevel(1), pendingLevelUps: 0,
        score: 0, kills: 0, combo: 0, comboTimer: 0, maxCombo: 0,
        time: 0, wave: 0, endless: false,
        drones: 0, dashNova: 0, berserk: false,
        stats: {
          damage: 1, fireRate: 1, speed: 1, critChance: 0.06, critMult: 2.0,
          pickup: 190, xpMult: 1, size: 1, lifesteal: 0, dashCdMult: 1,
          dashInvuln: 0, shieldRegen: 0, shieldDelay: 4.5, execute: 0
        }
      };
      this.run = run;

      const aim = Math.atan2(this.input.mouse.y - 600, this.input.mouse.x - 800);
      this.player = {
        x: 800, y: 600, vx: 0, vy: 0, angle: aim, radius: 16, hitR: 10,
        hull: 100, maxHull: 100, shield: 0, maxShield: 0,
        shieldTimer: 0, shieldBreakFx: 0,
        invuln: 1.0, hurtInvuln: 0,
        dashT: 0, dashTotal: 0.16, dashCd: 0, dashMax: 1.6,
        dashDirX: 1, dashDirY: 0, ghostT: 0, ghosts: [],
        fireCd: 0, muzzleFlash: 0, thrust: 0, alive: true,
        droneCd: 0.2, droneAngle: 0, droneFireIdx: 0, dronePos: [],
        hitFlash: 0, sputterT: 0, lowHullWarned: false, seed: rand(0, 10)
      };

      this.state = 'playing';
      this.waveState = 'combat';
      this.intermissionT = 0;
      this.beginWave(1);
      if (this.audio) this.audio.setDuck(1, false);
    }

    xpForLevel(level) {
      return Math.floor(38 + 20 * level + 4.2 * Math.pow(level, 1.48));
    }

    pause() {
      if (this.state !== 'playing') return false;
      this.state = 'paused';
      this.input.mouseDown = false;
      if (this.audio) this.audio.setDuck(0.35, true);
      return true;
    }
    resume() {
      if (this.state !== 'paused') return false;
      this.state = 'playing';
      if (this.audio) this.audio.setDuck(1, false);
      return true;
    }

    /* ============================================================
     *  UPGRADE SYSTEM
     * ============================================================ */
    rollChoices(n) {
      const run = this.run;
      const pool = D.UPGRADES.filter(u => {
        if (u.weapon && u.weapon !== run.weaponId) return false;
        return (run.upgrades[u.id] || 0) < u.max;
      });
      const chosen = [];
      while (chosen.length < n && pool.length) {
        let total = 0;
        const weights = pool.map(u => {
          let w = D.RARITIES[u.rarity].weight;
          if (u.weapon) w *= 1.28;
          // slight boost for brand-new weapon routes early on
          if (u.weapon && !(run.upgrades[u.id] || 0)) w *= 1.15;
          total += w;
          return w;
        });
        let roll = Math.random() * total;
        let idx = 0;
        for (let i = 0; i < pool.length; i++) {
          roll -= weights[i];
          if (roll <= 0) { idx = i; break; }
        }
        chosen.push(pool[idx]);
        pool.splice(idx, 1);
      }
      const fbs = FALLBACK_CARDS.slice();
      while (chosen.length < n) {
        const idx = Math.floor(Math.random() * fbs.length);
        chosen.push(fbs.splice(idx, 1)[0]);
      }
      const order = { common: 0, rare: 1, epic: 2, legend: 3 };
      chosen.sort((a, b) => (order[a.rarity] || 0) - (order[b.rarity] || 0));
      return chosen;
    }

    openLevelUp() {
      if (this.pendingLevelUps <= 0 || this.state !== 'playing') return;
      this.levelChoices = this.rollChoices(3);
      this.state = 'levelup';
      this.input.mouseDown = false;
      if (this.audio) {
        this.audio.setDuck(0.5, false);
        this.audio.play('levelup');
      }
      this.player.invuln = Math.max(this.player.invuln, 0.6);
      if (this.hooks.onLevelUp) {
        this.hooks.onLevelUp({
          choices: this.levelChoices, level: this.run.level,
          pending: this.pendingLevelUps, weapon: this.weapon,
          xp: this.run.xp, xpNext: this.run.xpNext
        });
      }
    }

    chooseUpgrade(index) {
      if (this.state !== 'levelup') return false;
      const card = this.levelChoices[index];
      if (!card) return false;
      const run = this.run, p = this.player;
      const prev = run.upgrades[card.id] || 0;
      const next = prev + 1;
      run.upgrades[card.id] = next;
      card.apply(run, p, next);
      // safety clamps
      p.hull = Math.max(1, Math.min(p.maxHull, p.hull));
      p.shield = Math.min(p.maxShield, p.shield);
      run.stats.critChance = Math.min(0.85, run.stats.critChance);
      this.pendingLevelUps = Math.max(0, this.pendingLevelUps - 1);
      run.pendingLevelUps = this.pendingLevelUps;
      this.sfx('select');
      // celebratory burst (will animate once gameplay resumes)
      this.spawnShockwave(p.x, p.y, 95, 0.65, '#ffe4a8', 2.5);
      this.spawnSparks(p.x, p.y, '#ffe4a8', 16, 80, 260, 1.6, 3.2);
      this.addFloatText(p.x, p.y - 48, prev === 0 ? 'NEW MODULE' : 'UPGRADED', '#ffe4a8', 16, false, -34);

      if (this.pendingLevelUps > 0) {
        this.levelChoices = this.rollChoices(3);
        if (this.hooks.onLevelUp) {
          this.hooks.onLevelUp({
            choices: this.levelChoices, level: run.level,
            pending: this.pendingLevelUps, weapon: this.weapon,
            xp: run.xp, xpNext: run.xpNext
          });
        }
      } else {
        this.state = 'playing';
        this.levelChoices = [];
        if (this.audio) this.audio.setDuck(1, false);
        if (this.hooks.onLevelUpEnd) this.hooks.onLevelUpEnd();
      }
      return true;
    }

    gainXP(amount) {
      const run = this.run;
      if (!run || !this.player.alive) return;
      run.xp += amount * run.stats.xpMult;
      let leveled = false;
      while (run.xp >= run.xpNext) {
        run.xp -= run.xpNext;
        run.level++;
        run.xpNext = this.xpForLevel(run.level);
        this.pendingLevelUps++;
        leveled = true;
      }
      run.pendingLevelUps = this.pendingLevelUps;
      if (leveled) this._levelFlash = 0.6;
      if (leveled && this.pendingLevelUps > 0 && this.state === 'playing') this.openLevelUp();
    }

    /* ============================================================
     *  PLAYER INPUT / ABILITIES
     * ============================================================ */
    tryDash() {
      const p = this.player;
      if (this.state !== 'playing' || !p || !p.alive) return false;
      if (p.dashCd > 0 || p.dashT > 0) return false;
      const k = this.input.keys;
      let dx = 0, dy = 0;
      if (k.has('KeyA') || k.has('ArrowLeft')) dx -= 1;
      if (k.has('KeyD') || k.has('ArrowRight')) dx += 1;
      if (k.has('KeyW') || k.has('ArrowUp')) dy -= 1;
      if (k.has('KeyS') || k.has('ArrowDown')) dy += 1;
      if (dx === 0 && dy === 0) {
        dx = Math.cos(p.angle); dy = Math.sin(p.angle);
      }
      const m = Math.hypot(dx, dy) || 1;
      dx /= m; dy /= m;
      p.dashDirX = dx; p.dashDirY = dy;
      p.dashT = p.dashTotal;
      p.dashMax = 1.6 * this.run.stats.dashCdMult;
      p.dashCd = p.dashMax;
      p.ghostT = 0;
      p.invuln = Math.max(p.invuln, 0.24 + this.run.stats.dashInvuln);
      p.hurtInvuln = 0;
      this.sfx('dash');
      this.shake = Math.max(this.shake, 3.5);
      // burst of speed sparks at the tail
      for (let i = 0; i < 10; i++) {
        const a = Math.atan2(-dy, -dx) + rand(-0.5, 0.5);
        this.addParticle({
          x: p.x - dx * 18, y: p.y - dy * 18,
          vx: Math.cos(a) * rand(80, 260), vy: Math.sin(a) * rand(80, 260),
          life: rand(0.18, 0.36), maxLife: 0.36, size: rand(2, 4),
          color: this.weapon.color, kind: 'spark', drag: 3, layer: 'front'
        });
      }
      return true;
    }

    /* ============================================================
     *  MAIN UPDATE
     * ============================================================ */
    update(dt) {
      dt = Math.min(dt, 0.05);
      this.clock += dt;
      if (this.state === 'menu') {
        this._updateAmbient(dt, true);
        return;
      }
      if (this.state === 'playing') {
        this._updateAmbient(dt, false);
        if (this.hitStop > 0) {
          this.hitStop -= dt;
          return;
        }
        this._updatePlaying(dt);
        return;
      }
      if (this.state === 'dying') {
        this._updateAmbient(dt, false);
        this.deathT -= dt;
        this._updateFx(dt * 0.75);
        this.hurtFlash = Math.max(0, this.hurtFlash - dt * 0.8);
        if (this.deathT <= 0) {
          this.state = 'gameover';
          if (this.audio) this.audio.setDuck(0.45, false);
          this.sfx('game_over');
          if (this.hooks.onGameOver) this.hooks.onGameOver(this.getSnapshot());
        }
        return;
      }
      // paused / levelup / gameover / victory: gentle ambient only
      this._updateAmbient(dt, this.state === 'gameover' || this.state === 'victory');
    }

    _updateAmbient(dt, sparse) {
      // shooting stars
      this.shootStarT -= dt;
      if (this.shootStarT <= 0) {
        this.shootStarT = sparse ? rand(3.2, 6.8) : rand(1.1, 2.8);
        const fromLeft = Math.random() < 0.65;
        const sp = rand(520, 900);
        const ang = fromLeft ? rand(0.28, 0.55) : rand(0.95, 1.2);
        this.shootingStars.push({
          x: fromLeft ? rand(-80, 480) : rand(900, 1650), y: rand(-40, 200),
          vx: Math.cos(ang) * sp, vy: Math.sin(ang) * sp,
          life: rand(0.7, 1.2), maxLife: 1.2, len: rand(90, 170)
        });
      }
      for (let i = this.shootingStars.length - 1; i >= 0; i--) {
        const s = this.shootingStars[i];
        s.x += s.vx * dt; s.y += s.vy * dt; s.life -= dt;
        if (s.life <= 0) this.shootingStars.splice(i, 1);
      }
    }

    _updatePlaying(dt) {
      const run = this.run, p = this.player;
      run.time += dt;
      this.shake = Math.max(0, this.shake * Math.exp(-dt * 6.5) - dt * 0.8);
      this.hurtFlash = Math.max(0, this.hurtFlash - dt * 2.4);
      this.screenFlash = Math.max(0, this.screenFlash - dt * 2.2);

      // combo timer
      if (run.combo > 0) {
        run.comboTimer -= dt;
        if (run.comboTimer <= 0) { run.combo = 0; run.comboTimer = 0; }
      }

      // intermission & wave flow
      if (this.waveState === 'intermission') {
        this.intermissionT -= dt;
        if (this.intermissionT <= 0) {
          if (run.wave >= 15 && !run.endless) {
            this._triggerVictory();
            return;
          }
          this.beginWave(run.wave + 1);
        }
      }

      this._updatePlayer(dt);
      this._updateDrones(dt);
      this._updateWeapons(dt);
      this._updatePortals(dt);
      this._updateEnemies(dt);
      this._updateBossesExtra(dt);
      this._updatePlayerBullets(dt);
      this._updateMissiles(dt);
      this._updateEnemyBullets(dt);
      this._updateOrbs(dt);
      this._updateHazards(dt);
      this._updateFx(dt);

      // cleanup dead
      if (this.enemies.some(e => e.dead)) this.enemies = this.enemies.filter(e => !e.dead);
      if (this.boss && this.boss.dead) this.boss = null;

      // wave clear detection
      if (this.state === 'playing' && this.waveState === 'combat' && run.wave > 0 &&
          !this.boss && this.portals.length === 0 && this.enemies.length === 0) {
        this._waveClear();
      }
    }

    _updateFx(dt) {
      // shockwaves
      for (let i = this.shockwaves.length - 1; i >= 0; i--) {
        const s = this.shockwaves[i];
        s.life -= dt;
        if (s.life <= 0) this.shockwaves.splice(i, 1);
      }
      // particles
      for (let i = this.particles.length - 1; i >= 0; i--) {
        const q = this.particles[i];
        q.life -= dt;
        if (q.life <= 0) { this.particles.splice(i, 1); continue; }
        q.x += q.vx * dt; q.y += q.vy * dt;
        if (q.drag) {
          const d = Math.exp(-q.drag * dt);
          q.vx *= d; q.vy *= d;
        }
        if (q.grav) q.vy += q.grav * dt;
        q.rot += (q.vr || 0) * dt;
        if (q.grow) q.size += q.grow * dt;
      }
      // arcs
      for (let i = this.arcs.length - 1; i >= 0; i--) {
        const a = this.arcs[i];
        a.life -= dt;
        if (a.life <= 0) this.arcs.splice(i, 1);
      }
      // floating texts
      for (let i = this.floats.length - 1; i >= 0; i--) {
        const f = this.floats[i];
        f.life -= dt;
        if (f.life <= 0) { this.floats.splice(i, 1); continue; }
        f.y += f.vy * dt;
        f.vy *= Math.exp(-2.4 * dt);
      }
      // boss death chain-explosions
      if (this.epicBoom) {
        const eb = this.epicBoom;
        eb.t -= dt; eb.next -= dt;
        if (eb.next <= 0) {
          eb.next = rand(0.06, 0.12);
          const a = rand(0, TAU), rr = rand(0, eb.size * 0.95);
          this.spawnExplosionFx(eb.x + Math.cos(a) * rr, eb.y + Math.sin(a) * rr,
            Math.random() < 0.5 ? eb.color : eb.accent, rand(1.1, 2.1), { quiet: false });
          this.shake += 2.2;
        }
        if (eb.t <= 0) this.epicBoom = null;
      }
      if (this.hitStop > 0) this.hitStop -= dt;
    }

    /* ============================================================
     *  PLAYER UPDATE
     * ============================================================ */
    _updatePlayer(dt) {
      const p = this.player, k = this.input.keys, st = this.run.stats;
      const mx = this.input.mouse.x, my = this.input.mouse.y;
      p.angle = Math.atan2(my - p.y, mx - p.x);
      p.invuln = Math.max(0, p.invuln - dt);
      p.hurtInvuln = Math.max(0, p.hurtInvuln - dt);
      p.hitFlash = Math.max(0, p.hitFlash - dt);
      p.muzzleFlash = Math.max(0, p.muzzleFlash - dt);
      p.shieldBreakFx = Math.max(0, p.shieldBreakFx - dt);
      p.droneCd = Math.max(0, p.droneCd - dt);
      if (this._levelFlash > 0) this._levelFlash = Math.max(0, this._levelFlash - dt);

      // movement input
      let dx = 0, dy = 0;
      if (k.has('KeyA') || k.has('ArrowLeft')) dx -= 1;
      if (k.has('KeyD') || k.has('ArrowRight')) dx += 1;
      if (k.has('KeyW') || k.has('ArrowUp')) dy -= 1;
      if (k.has('KeyS') || k.has('ArrowDown')) dy += 1;
      const mag = Math.hypot(dx, dy);
      if (mag > 0) { dx /= mag; dy /= mag; }
      p.thrust = lerp(p.thrust, mag > 0 ? 1 : (p.dashT > 0 ? 1 : 0.1), Math.min(1, dt * 9));
      const maxSpd = 425 * st.speed;

      if (p.dashT > 0) {
        // dash overrides normal movement
        const dashSpd = 1850;
        p.x += p.dashDirX * dashSpd * dt;
        p.y += p.dashDirY * dashSpd * dt;
        p.dashT -= dt;
        p.ghostT -= dt;
        if (p.ghostT <= 0) {
          p.ghostT = 0.035;
          p.ghosts.push({ x: p.x, y: p.y, angle: p.angle, life: 0.22, maxLife: 0.22 });
          if (p.ghosts.length > 9) p.ghosts.shift();
        }
        // racing motes
        for (let i = 0; i < 2; i++) {
          this.addParticle({
            x: p.x + rand(-10, 10), y: p.y + rand(-10, 10),
            vx: -p.dashDirX * rand(80, 240) + rand(-40, 40), vy: -p.dashDirY * rand(80, 240) + rand(-40, 40),
            life: rand(0.22, 0.45), maxLife: 0.45, size: rand(1.5, 3.2),
            color: i === 0 ? this.weapon.color : this.weapon.color2, kind: 'spark', drag: 2.2, layer: 'front'
          });
        }
        if (p.dashT <= 0) {
          p.vx = p.dashDirX * maxSpd * 0.85;
          p.vy = p.dashDirY * maxSpd * 0.85;
          if (this.run.dashNova > 0) this._dashNova();
        }
      } else {
        const acc = 3600 * Math.sqrt(st.speed);
        p.vx += dx * acc * dt;
        p.vy += dy * acc * dt;
        const drag = Math.exp(-5.4 * dt);
        if (mag === 0) { p.vx *= drag; p.vy *= drag; }
        else {
          // clamp to max speed smoothly
          const sp = Math.hypot(p.vx, p.vy);
          if (sp > maxSpd) { p.vx = p.vx / sp * maxSpd; p.vy = p.vy / sp * maxSpd; }
        }
        p.x += p.vx * dt;
        p.y += p.vy * dt;
      }

      // arena bounds
      if (p.x < PAD_X) { p.x = PAD_X; p.vx = Math.max(0, p.vx); if (p.dashT > 0) p.dashT = 0; }
      if (p.x > W - PAD_X) { p.x = W - PAD_X; p.vx = Math.min(0, p.vx); if (p.dashT > 0) p.dashT = 0; }
      if (p.y < PAD_TOP) { p.y = PAD_TOP; p.vy = Math.max(0, p.vy); if (p.dashT > 0) p.dashT = 0; }
      if (p.y > H - PAD_BOTTOM) { p.y = H - PAD_BOTTOM; p.vy = Math.min(0, p.vy); if (p.dashT > 0) p.dashT = 0; }

      // dash cooldown (starts on use)
      if (p.dashCd > 0) p.dashCd = Math.max(0, p.dashCd - dt);

      // afterimage lifetimes
      for (let i = p.ghosts.length - 1; i >= 0; i--) {
        p.ghosts[i].life -= dt;
        if (p.ghosts[i].life <= 0) p.ghosts.splice(i, 1);
      }

      // shield recharge
      p.shieldTimer += dt;
      if (p.maxShield > 0 && p.shield < p.maxShield && p.shieldTimer >= st.shieldDelay) {
        const before = p.shield;
        p.shield = Math.min(p.maxShield, p.shield + st.shieldRegen * dt);
        if (before < p.maxShield && p.shield >= p.maxShield) {
          this.sfx('shield_ready');
          this.spawnShockwave(p.x, p.y, 52, 0.45, '#7fdcff', 2);
        }
      }

      // engine trail particles
      if (Math.random() < dt * (34 + p.thrust * 70)) {
        const a = p.angle + Math.PI + rand(-0.18, 0.18);
        const side = Math.random() < 0.5 ? -10 : 10;
        const ox = p.x + Math.cos(p.angle + Math.PI) * 30 + Math.cos(p.angle + Math.PI / 2) * side;
        const oy = p.y + Math.sin(p.angle + Math.PI) * 30 + Math.sin(p.angle + Math.PI / 2) * side;
        this.addParticle({
          x: ox, y: oy,
          vx: Math.cos(a) * rand(40, 130) + p.vx * 0.18, vy: Math.sin(a) * rand(40, 130) + p.vy * 0.18,
          life: rand(0.2, 0.45), maxLife: 0.45, size: rand(2.2, 4.6),
          color: Math.random() < 0.45 ? this.weapon.color2 : this.weapon.color,
          kind: 'trail', drag: 2.6, layer: 'back'
        });
      }

      // low hull sputter
      if (p.hull / p.maxHull < 0.35) {
        p.sputterT -= dt;
        if (p.sputterT <= 0) {
          p.sputterT = rand(0.08, 0.22);
          const a = rand(0, TAU);
          this.addParticle({
            x: p.x + Math.cos(a) * 14, y: p.y + Math.sin(a) * 14,
            vx: Math.cos(a) * rand(20, 80) + p.vx * 0.3, vy: Math.sin(a) * rand(20, 80) + p.vy * 0.3,
            life: rand(0.25, 0.5), maxLife: 0.5, size: rand(1.5, 3),
            color: '#ff8f5a', kind: 'ember', drag: 2, layer: 'front'
          });
        }
      }
    }

    _dashNova() {
      const p = this.player, run = this.run;
      const rank = run.dashNova;
      if (!rank) return;
      const radius = 140 + 22 * rank;
      const dmg = 28 * rank * this._dmgMult();
      this.spawnShockwave(p.x, p.y, radius, 0.5, '#ffe1a1', 4);
      this.spawnShockwave(p.x, p.y, radius * 0.72, 0.38, this.weapon.color, 2.2);
      let hit = 0;
      for (const e of this.enemies) {
        if (e.dead || e.spawnT > 0) continue;
        const d = dist(p.x, p.y, e.x, e.y);
        if (d < radius + e.r * 0.6) {
          const nx = (e.x - p.x) / (d || 1), ny = (e.y - p.y) / (d || 1);
          this.damageEnemy(e, dmg, { canCrit: true, source: 'nova' });
          e.vx += nx * 260; e.vy += ny * 260;
          hit++;
        }
      }
      // shred nearby enemy bullets
      for (const b of this.eBullets) {
        if (!b.dead && dist(p.x, p.y, b.x, b.y) < radius) {
          b.dead = true;
          this.addParticle({ x: b.x, y: b.y, vx: rand(-50, 50), vy: rand(-50, 50), life: 0.25, maxLife: 0.25, size: 2.5, color: b.color, kind: 'spark', drag: 2, layer: 'front' });
        }
      }
      this.eBullets = this.eBullets.filter(b => !b.dead);
      this.shake = Math.max(this.shake, 7);
      this.sfx('nova');
    }

    _dmgMult() {
      let m = this.run.stats.damage;
      const p = this.player;
      if (this.run.berserk && p.hull / p.maxHull < 0.4) m *= 1.3;
      return m;
    }
    _rateMult() {
      let m = this.run.stats.fireRate;
      const p = this.player;
      if (this.run.berserk && p.hull / p.maxHull < 0.4) m *= 1.2;
      return m;
    }
    _comboMult(combo) {
      return 1 + Math.min(25, Math.max(0, combo)) * 0.04;
    }
    _mod(id) { return this.run.weaponMods[id] || 0; }

    /* ============================================================
     *  WEAPON FIRING
     * ============================================================ */
    _updateWeapons(dt) {
      const p = this.player;
      if (p.fireCd > 0) p.fireCd = Math.max(0, p.fireCd - dt);
      if (this.state !== 'playing' || !p.alive) return;
      if (this.input.mouseDown && p.fireCd <= 0) {
        this._fireWeapon();
      }
    }

    _fireWeapon() {
      const p = this.player, W = this.weapon;
      const px = p.x + Math.cos(p.angle) * 34, py = p.y + Math.sin(p.angle) * 34;
      p.muzzleFlash = 0.07;
      switch (W.id) {
        case 'pulse': {
          const r1 = this._mod('pulse_cap'), r2 = this._mod('pulse_lens'), r3 = this._mod('pulse_pierce'), r4 = this._mod('pulse_twin');
          const rate = this._rateMult();
          p.fireCd = 0.135 / (rate * (1 + 0.15 * r1));
          const dmg = 10 * (1 + 0.24 * r2) * this._dmgMult();
          const spd = 1150 * (1 + 0.10 * r1);
          const count = 1 + r4;
          for (let i = 0; i < count; i++) {
            const off = count === 1 ? rand(-0.018, 0.018) : (i === 0 ? -0.045 : 0.045) + rand(-0.012, 0.012);
            this._spawnPBullet(px + rand(-3, 3), py + rand(-3, 3), p.angle + off, spd, dmg, {
              r: 5 * this.run.stats.size * (1 + 0.1 * r2), pierce: r3,
              life: 1.35 * (1 + 0.25 * r3), kind: 'pulse', color: '#5de8ff', color2: '#a487ff'
            });
          }
          this.sfx('shoot_pulse');
          break;
        }
        case 'scatter': {
          const rFeed = this._mod('scatter_feed'), rBurn = this._mod('scatter_burn'), rChoke = this._mod('scatter_choke'), rBoom = this._mod('scatter_boom');
          p.fireCd = 0.56 / this._rateMult();
          const pellets = 7 + 2 * rFeed;
          const dmg = 6.6 * (1 + 0.10 * rChoke) * this._dmgMult();
          const spread = 0.58 * Math.max(0.4, 1 - 0.22 * rChoke);
          const life = 0.52 * (1 + 0.30 * rChoke);
          const burnFactor = rBurn ? 0.25 + 0.15 * rBurn : 0;
          for (let i = 0; i < pellets; i++) {
            const ang = p.angle + (pellets === 1 ? 0 : (i / (pellets - 1) - 0.5) * spread) + rand(-0.035, 0.035);
            this._spawnPBullet(px, py, ang, rand(980, 1140), dmg, {
              r: 4.4 * this.run.stats.size, pierce: 0, life,
              kind: 'scatter', color: '#ffd27a', color2: '#ff7a45',
              burnFactor, boom: !!rBoom, knock: 150
            });
          }
          // muzzle cone flash
          for (let i = 0; i < 6; i++) {
            const a = p.angle + rand(-0.36, 0.36);
            this.addParticle({ x: px, y: py, vx: Math.cos(a) * rand(160, 420), vy: Math.sin(a) * rand(160, 420), life: rand(0.12, 0.25), maxLife: 0.25, size: rand(2, 4.2), color: '#ffb454', kind: 'spark', drag: 3, layer: 'front' });
          }
          this.shake = Math.max(this.shake, 2.2);
          this.sfx('shoot_scatter');
          break;
        }
        case 'rail': {
          const rCoil = this._mod('rail_coil'), rSlug = this._mod('rail_slug'), rChain = this._mod('rail_chain');
          p.fireCd = 0.72 / (this._rateMult() * (1 + 0.18 * rCoil));
          const dmg = 44 * (1 + 0.30 * rSlug) * this._dmgMult();
          this._spawnPBullet(px, py, p.angle, 1900 * (1 + 0.15 * rCoil), dmg, {
            r: 8 * this.run.stats.size, pierce: 3 + rSlug, life: 1.25,
            kind: 'rail', color: '#c19bff', color2: '#5bc8ff', chain: !!rChain
          });
          // rail ignition ring
          this.spawnShockwave(px, py, 34, 0.22, '#bfa2ff', 2);
          this.addParticle({ x: px, y: py, vx: Math.cos(p.angle) * 200, vy: Math.sin(p.angle) * 200, life: 0.16, maxLife: 0.16, size: 16, color: '#e6d8ff', kind: 'flash', drag: 2, layer: 'front' });
          this.shake = Math.max(this.shake, 3.2);
          this.sfx('shoot_rail');
          break;
        }
        case 'arc': {
          const rCoil = this._mod('arc_coil'), rCond = this._mod('arc_conduit'), rFocus = this._mod('arc_focus'), rMark = this._mod('arc_mark');
          const cd = 0.34 / (this._rateMult() * (1 + 0.20 * rFocus));
          const dmg = 17 * (1 + 0.20 * rCond) * this._dmgMult();
          const ok = this._fireArc(dmg, 3 + rCoil, 560 * (1 + 0.18 * rFocus), Math.min(0.93, 0.72 + 0.06 * rCond), !!rMark);
          p.fireCd = ok ? cd : cd * 0.35;
          this.sfx('shoot_arc');
          if (!ok) {
            for (let i = 0; i < 3; i++) this.addParticle({ x: px + rand(-6, 6), y: py + rand(-6, 6), vx: rand(-60, 60), vy: rand(-60, 60), life: 0.18, maxLife: 0.18, size: 2.2, color: '#8fe7ff', kind: 'spark', drag: 2, layer: 'front' });
          }
          break;
        }
        case 'swarm': {
          const rQueen = this._mod('swarm_queen'), rCluster = this._mod('swarm_cluster'), rFuel = this._mod('swarm_fuel'), rTrack = this._mod('swarm_track');
          p.fireCd = 0.66 / (this._rateMult() * (1 + 0.16 * rFuel));
          const count = 2 + rQueen;
          const impDmg = 13 * (1 + 0.25 * rTrack) * this._dmgMult();
          const expDmg = 17 * (1 + 0.25 * rCluster) * this._dmgMult();
          const radius = 86 * (1 + 0.22 * rCluster);
          const spd = 430 * (1 + 0.20 * rFuel);
          const turn = 3.3 + 1.1 * rTrack;
          for (let i = 0; i < count; i++) {
            const off = (i - (count - 1) / 2) * 0.24;
            const side = off * 42;
            const mx = px + Math.cos(p.angle + Math.PI / 2) * side;
            const my = py + Math.sin(p.angle + Math.PI / 2) * side;
            this._spawnMissile(mx, my, p.angle + off, {
              speed: spd, turn, impDmg, expDmg, radius, color: '#8ff2b0', color2: '#ffd166'
            });
          }
          this.shake = Math.max(this.shake, 1.6);
          this.sfx('shoot_swarm');
          break;
        }
      }
    }

    _spawnPBullet(x, y, angle, speed, damage, opts) {
      const b = {
        id: this.nextId++, x, y, vx: Math.cos(angle) * speed, vy: Math.sin(angle) * speed,
        angle, speed, damage, r: opts.r || 5, pierce: opts.pierce || 0, life: opts.life || 1.3,
        maxLife: opts.life || 1.3, kind: opts.kind || 'pulse', color: opts.color || '#5de8ff',
        color2: opts.color2 || '#a487ff', hit: [], dead: false,
        burnFactor: opts.burnFactor || 0, boom: !!opts.boom, chain: !!opts.chain, knock: opts.knock || 0
      };
      this.pBullets.push(b);
      return b;
    }

    _spawnMissile(x, y, angle, opts) {
      const m = {
        id: this.nextId++, x, y, angle, speed: opts.speed * 0.55, accel: opts.speed * 1.8,
        maxSpeed: opts.speed * 1.9, turn: opts.turn, impDmg: opts.impDmg, expDmg: opts.expDmg,
        radius: opts.radius, color: opts.color, color2: opts.color2, targetId: 0,
        life: 3.4, dead: false, trailT: 0, vx: 0, vy: 0
      };
      const tgt = this._pickMissileTarget(x, y);
      if (tgt) m.targetId = tgt.id;
      m.vx = Math.cos(angle) * m.speed; m.vy = Math.sin(angle) * m.speed;
      this.missiles.push(m);
      return m;
    }

    _pickMissileTarget(x, y) {
      const m = this.input.mouse;
      let best = null, bestScore = Infinity;
      for (const e of this.enemies) {
        if (e.dead || e.spawnT > 0.1) continue;
        // prefer what the cursor is closest to, else nearest to launch point
        const score = dist(m.x, m.y, e.x, e.y) * 0.65 + dist(x, y, e.x, e.y) * 0.35;
        if (score < bestScore) { bestScore = score; best = e; }
      }
      return best;
    }

    _fireArc(dmg, chains, range, falloff, mark) {
      const p = this.player;
      let target = null, best = Infinity;
      for (const e of this.enemies) {
        if (e.dead || e.spawnT > 0.05) continue;
        const dx = e.x - p.x, dy = e.y - p.y;
        const d = Math.hypot(dx, dy);
        if (d > range + e.r) continue;
        const a = Math.atan2(dy, dx);
        const diff = Math.abs(angDiff(p.angle, a));
        if (diff > 0.52 && d > 150) continue;
        const score = d + diff * 520;
        if (score < best) { best = score; target = e; }
      }
      if (!target) return false;
      const nx = p.x + Math.cos(p.angle) * 24, ny = p.y + Math.sin(p.angle) * 24;
      const hitIds = new Set([target.id]);
      let prev = { x: nx, y: ny };
      let cur = target;
      let mult = 1;
      const primaryDmg = dmg;
      for (let i = 0; i <= chains; i++) {
        if (!cur || cur.dead) break;
        const px = cur.x, py = cur.y;
        this.addArc(prev.x, prev.y, px, py, i === 0 ? '#8cecff' : '#d2a8ff', i === 0 ? 4.2 : 3.1 - i * 0.25, 0.16 + i * 0.02);
        const before = cur.hp;
        this.damageEnemy(cur, primaryDmg * mult, { canCrit: true, source: 'arc' });
        if (mark && !cur.dead) {
          cur.shockT = 3;
          cur.shockAmp = 0.18;
          this.spawnShockwave(px, py, cur.r + 16, 0.3, '#d2a8ff', 1.6);
        }
        prev = { x: px, y: py };
        // next link
        mult *= falloff;
        let next = null, nd = Infinity;
        for (const e of this.enemies) {
          if (e.dead || hitIds.has(e.id) || e.spawnT > 0.05) continue;
          const d = dist(px, py, e.x, e.y);
          if (d < 270 + e.r && d < nd) { nd = d; next = e; }
        }
        if (!next) break;
        hitIds.add(next.id);
        cur = next;
      }
      this.shake = Math.max(this.shake, 1.8);
      return true;
    }

    /* ============================================================
     *  DRONES
     * ============================================================ */
    _updateDrones(dt) {
      const p = this.player, run = this.run;
      if (!p.dronePos) p.dronePos = [];
      this.drones = [];
      if (run.drones <= 0) return;
      p.droneAngle += dt * 1.65;
      for (let i = 0; i < run.drones; i++) {
        const a = p.droneAngle + i * Math.PI;
        const dx = p.x + Math.cos(a) * 64, dy = p.y + Math.sin(a) * 64;
        const d = { x: dx, y: dy, angle: p.angle, i };
        this.drones.push(d);
      }
      if (p.droneCd <= 0) {
        p.droneCd = 0.62 / Math.pow(this._rateMult(), 0.45);
        const d = this.drones[p.droneFireIdx % this.drones.length];
        let tgt = null, best = Infinity;
        for (const e of this.enemies) {
          if (e.dead || e.spawnT > 0.1) continue;
          const dd = dist(d.x, d.y, e.x, e.y);
          if (dd < 680 && dd < best) { best = dd; tgt = e; }
        }
        if (tgt) {
          p.droneFireIdx++;
          const a = Math.atan2(tgt.y - d.y, tgt.x - d.x);
          this._spawnPBullet(d.x, d.y, a, 1080, 8 * (1 + 0.35 * (run.drones - 1)) * this._dmgMult(), {
            r: 3.8 * run.stats.size, pierce: 0, life: 1.1, kind: 'drone', color: '#8ef1ff', color2: '#c2a8ff'
          });
          // keep slot for next drone
          p.droneCd = 0.62 / Math.pow(this._rateMult(), 0.45);
          this.sfx('drone_shoot');
        } else {
          p.droneCd = 0.12;
        }
      }
    }

    /* ============================================================
     *  PORTALS & WAVES
     * ============================================================ */
    _waveTable(wave) {
      const keys = Object.keys(D.WAVE_TABLES).map(Number).sort((a, b) => a - b);
      let k = keys[0];
      for (const n of keys) if (wave >= n) k = n;
      return D.WAVE_TABLES[k];
    }

    _pickTypeForWave(wave) {
      const table = this._waveTable(wave);
      let total = 0;
      for (const row of table) total += row[1];
      let roll = Math.random() * total;
      for (const row of table) {
        roll -= row[1];
        if (roll <= 0) return row[0];
      }
      return table[0][0];
    }

    _pickSpawnPoint(avoid) {
      const p = this.player;
      for (let tries = 0; tries < 16; tries++) {
        const side = randInt(0, 3);
        let x, y;
        if (side === 0) { x = rand(80, W - 80); y = rand(95, 230); }
        else if (side === 1) { x = rand(80, W - 80); y = rand(H - 240, H - 95); }
        else if (side === 2) { x = rand(90, 390); y = rand(100, H - 100); }
        else { x = rand(W - 390, W - 90); y = rand(100, H - 100); }
        const minDist = avoid || 250;
        if (!p || dist(x, y, p.x, p.y) > minDist) return { x, y };
      }
      return { x: 800 + rand(-500, 500), y: 140 };
    }

    beginWave(n) {
      const run = this.run, p = this.player;
      run.wave = n;
      this.waveState = 'combat';
      this.waveClearDone = false;
      this.intermissionT = 0;
      this.portals = [];
      this.hazards = [];
      const bossWave = n % 5 === 0;
      if (bossWave) {
        const tier = Math.floor(n / 5);
        const def = D.BOSSES[(tier - 1) % D.BOSSES.length];
        this.portals.push({
          x: 800, y: 205, delay: 1.7, total: 1.7, kind: 'boss',
          bossKind: def.id, bossTier: tier, color: def.glow, radius: 118
        });
        if (this.hooks.onWaveBanner) {
          this.hooks.onWaveBanner({ wave: n, boss: true, sub: '首领波次 · 巨型灵能反应逼近', alert: true });
        }
        this.sfx('boss_warn');
      } else {
        const specs = this._generateWaveSpecs(n);
        for (const s of specs) {
          this.portals.push({
            x: s.x, y: s.y, delay: s.delay, total: s.delay, kind: 'enemy',
            type: s.type, elite: s.elite, color: s.elite ? '#ffd166' : D.ENEMIES[s.type].color,
            radius: s.elite ? 46 : 36
          });
        }
        if (this.hooks.onWaveBanner) {
          this.hooks.onWaveBanner({
            wave: n, boss: false,
            sub: n === 1 ? '星区已封锁 · 清除所有敌对信号' : (n === 4 ? '高能反应递增 · 精英单位可能出现' : '敌方增援抵达 · 保持机动'),
            alert: false
          });
        }
        this.sfx('wave_start');
      }
      // put player gently back in bounds if necessary
      p.x = clamp(p.x, PAD_X, W - PAD_X);
      p.y = clamp(p.y, PAD_TOP, H - PAD_BOTTOM);
    }

    _generateWaveSpecs(wave) {
      const table = this._waveTable(wave);
      let budget = Math.round(5 + wave * 2.1);
      if (wave >= 8) budget = Math.min(budget, 30);
      budget = Math.max(6, budget);
      let eliteBudget = 2;
      const eliteChance = wave >= 3 ? Math.min(0.26, 0.065 + wave * 0.012) : 0;
      let hasElite = false;
      const specs = [];
      let group = 0;
      let guard = 0;
      let totalWeight = 0;
      table.forEach(r => { totalWeight += r[1]; });

      while (budget > 0 && guard++ < 60) {
        let roll = Math.random() * totalWeight;
        let type = table[0][0];
        for (const row of table) { roll -= row[1]; if (roll <= 0) { type = row[0]; break; } }
        const special = type === 'tank' || type === 'sniper';
        let size = special ? 1 : (type === 'scout' || type === 'bomber') ? randInt(2, 3) : randInt(1, 2);
        size = Math.min(size, budget);
        const base = this._pickSpawnPoint();
        let groupElite = false;
        if (eliteBudget > 0 && Math.random() < eliteChance) {
          groupElite = true; eliteBudget--; hasElite = true;
        }
        for (let i = 0; i < size; i++) {
          const offX = size > 1 ? rand(-34, 34) : 0, offY = size > 1 ? rand(-30, 30) : 0;
          specs.push({
            type, x: clamp(base.x + offX, 64, W - 64), y: clamp(base.y + offY, 78, H - 74),
            elite: groupElite && i === 0,
            delay: Math.min(6.0, 0.25 + group * 0.46 + rand(0, 0.22))
          });
        }
        budget -= size;
        group++;
      }
      // guarantee an elite from wave 4 onward (unless the roll already made one)
      if (wave >= 4 && !hasElite) {
        const candidates = specs.filter(s => s.type === 'gunner' || s.type === 'weaver' || s.type === 'tank' || s.type === 'sniper');
        if (candidates.length) candidates[Math.floor(Math.random() * candidates.length)].elite = true;
      }
      return specs;
    }

    _updatePortals(dt) {
      for (let i = this.portals.length - 1; i >= 0; i--) {
        const p = this.portals[i];
        p.delay -= dt;
        if (p.delay <= 0) {
          this.portals.splice(i, 1);
          if (p.kind === 'boss') {
            this._spawnBoss(p.bossKind, p.bossTier, p.x, p.y);
          } else {
            this._spawnEnemy(p.type, p.x, p.y, !!p.elite, true);
          }
        }
      }
    }

    _waveClear() {
      const run = this.run, p = this.player;
      const bonus = 150 * run.wave;
      run.score += bonus;
      this.waveState = 'intermission';
      this.intermissionT = 2.35;
      this.waveClearDone = true;
      this.clearEnemyBullets(true);
      this.hazards = [];
      this.epicBoom = null;
      // make all remaining orbs stream to the player
      for (const o of this.orbs) { o.age = Math.max(o.age, 4); o.pull = Math.max(o.pull || 0, 200); }
      if (p.alive && p.hull < p.maxHull) p.hull = Math.min(p.maxHull, p.hull + 6);
      if (p.alive && p.maxShield > 0) { p.shield = Math.min(p.maxShield, p.shield + 8); }
      this.sfx('wave_clear');
      if (this.hooks.onWaveClear) this.hooks.onWaveClear({ wave: run.wave, bonus });
    }

    _triggerVictory() {
      if (this.state !== 'playing') return;
      this.state = 'victory';
      this.input.mouseDown = false;
      if (this.audio) this.audio.setDuck(0.6, false);
      this.sfx('victory');
      if (this.hooks.onVictory) this.hooks.onVictory(this.getSnapshot());
    }

    continueEndless() {
      if (this.state !== 'victory') return false;
      this.run.endless = true;
      this.state = 'playing';
      this.waveState = 'intermission';
      this.intermissionT = 0.35;
      if (this.audio) this.audio.setDuck(1, false);
      this.sfx('resume');
      return true;
    }

    /* ============================================================
     *  ENEMY SPAWN / UPDATE
     * ============================================================ */
    _spawnEnemy(type, x, y, elite, fromPortal) {
      const cfg = D.ENEMIES[type];
      if (!cfg) return null;
      const wave = this.run.wave;
      const hs = 1 + 0.2 * (wave - 1) + 0.009 * (wave - 1) * (wave - 1);
      const sp = 1 + Math.min(0.32, 0.012 * (wave - 1));
      const ds = 1 + Math.min(0.95, 0.035 * (wave - 1));
      let hp = cfg.hp * hs * (elite ? 2.8 : 1);
      const r = cfg.r * (elite ? 1.24 : 1);
      const e = {
        id: this.nextId++, type, cfg, x, y, vx: 0, vy: 0, r, baseR: cfg.r,
        hp, maxHp: hp, speed: cfg.speed * sp * (elite ? 1.1 : 1), dmgMul: ds * (elite ? 1.25 : 1),
        touchDmg: cfg.touchDmg * ds * (elite ? 1.25 : 1),
        score: cfg.score * (elite ? 3.6 : 1), xp: cfg.xp * (elite ? 3.4 : 1),
        color: elite ? '#ffd166' : cfg.color, accent: elite ? '#fff2c4' : cfg.accent,
        elite: !!elite, eliteName: elite ? pick(ELITE_PREFIX) + ' · ' + cfg.name : '',
        angle: 0, age: 0, seed: rand(0, TAU), orbitDir: Math.random() < 0.5 ? -1 : 1,
        state: 'idle', stateT: rand(0.8, 1.8), fireTimer: rand(0.7, 1.9), aimT: 0,
        burstLeft: 0, burstT: 0, flash: 0, spawnT: 0.42, dead: false,
        burnT: 0, burnDps: 0, shockT: 0, shockAmp: 0, numT: 0,
        eliteBurstT: elite ? rand(1.6, 3.0) : 0, exploded: false,
        spinAngle: rand(0, TAU), aimAngle: 0, aimDur: 0.95, dashX: 0, dashY: 0, dashT: 0
      };
      // initial facing toward player
      if (this.player) e.angle = Math.atan2(this.player.y - e.y, this.player.x - e.x);
      this.enemies.push(e);
      if (fromPortal) {
        this.spawnShockwave(x, y, elite ? 58 : 42, 0.36, e.color, 2.2);
        this.spawnSparks(x, y, e.color, elite ? 9 : 5, 40, 160, 1.4, 2.8);
      }
      return e;
    }

    _updateEnemies(dt) {
      const arr = this.enemies;
      for (let i = 0; i < arr.length; i++) {
        const e = arr[i];
        if (!e || e.dead) continue;
        if (e.isBoss) { this._updateBoss(e, dt); continue; }
        this._updateEnemy(e, dt);
      }
      // remove dead after AI
      if (arr.some(e => e.dead)) this.enemies = arr.filter(e => !e.dead);
    }

    _updateEnemy(e, dt) {
      const p = this.player;
      if (!p) return;
      e.age += dt;
      if (e.flash > 0) e.flash = Math.max(0, e.flash - dt);
      if (e.numT > 0) e.numT -= dt;
      if (e.spawnT > 0) { e.spawnT -= dt; return; }
      if (e.shockT > 0) e.shockT -= dt;
      if (e.burnT > 0) {
        e.burnT -= dt;
        this._damageEnemy(e, e.burnDps * dt, { dot: true, canCrit: false, noText: true, noFx: true });
        if (e.dead) return;
        if (Math.random() < dt * 9) {
          this.addParticle({
            x: e.x + rand(-e.r * 0.5, e.r * 0.5), y: e.y + rand(-e.r * 0.5, e.r * 0.5),
            vx: rand(-20, 20), vy: rand(-80, -20), life: rand(0.25, 0.55), maxLife: 0.55,
            size: rand(1.6, 3), color: Math.random() < 0.5 ? '#ffb454' : '#ff6a3a', kind: 'ember', drag: 1.5, layer: 'front'
          });
        }
      }
      // elite periodic radial burst
      if (e.elite) {
        e.eliteBurstT -= dt;
        if (e.eliteBurstT <= 0) {
          e.eliteBurstT = rand(3.6, 4.6);
          const n = 8, off = rand(0, TAU);
          for (let k = 0; k < n; k++) {
            this._spawnEBullet(e.x, e.y, off + k * TAU / n, 185, {
              r: 5.5, dmg: 8 * e.dmgMul, color: '#ffd166', kind: 'orb', life: 6
            });
          }
          this.spawnShockwave(e.x, e.y, e.r + 34, 0.35, '#ffd166', 2);
          this.sfx('enemy_fire');
        }
      }

      const dx = p.x - e.x, dy = p.y - e.y;
      const d = Math.hypot(dx, dy) || 1;
      const toP = Math.atan2(dy, dx);
      const steer = (tvx, tvy, k) => {
        const f = Math.min(1, dt * k);
        e.vx += (tvx - e.vx) * f; e.vy += (tvy - e.vy) * f;
      };

      switch (e.type) {
        case 'scout': {
          e.angle = Math.atan2(e.vy, e.vx) || toP;
          const perp = toP + Math.PI / 2;
          const wob = Math.sin(e.age * 5.4 + e.seed) * 125 * e.orbitDir;
          steer(Math.cos(toP) * e.speed + Math.cos(perp) * wob, Math.sin(toP) * e.speed + Math.sin(perp) * wob, 4.4);
          e.x += e.vx * dt; e.y += e.vy * dt;
          e.angle = Math.atan2(e.vy, e.vx);
          // tiny engine trail
          if (Math.random() < dt * 24) this.addParticle({ x: e.x - Math.cos(e.angle) * 14, y: e.y - Math.sin(e.angle) * 14, vx: -Math.cos(e.angle) * 40, vy: -Math.sin(e.angle) * 40, life: 0.25, maxLife: 0.25, size: 2.2, color: e.color, kind: 'trail', drag: 2, layer: 'back' });
          if (d < e.r * 0.95 + p.hitR) {
            if (p.invuln <= 0 && p.dashT <= 0) this._hurtPlayer(e.touchDmg, e.x, e.y);
            this._killEnemy(e, { suicide: true });
            return;
          }
          break;
        }
        case 'gunner': {
          e.angle = toP;
          const radial = d < 360 ? -1 : d > 470 ? 1 : 0.05;
          const tangent = e.orbitDir;
          steer((dx / d * radial + -dy / d * tangent * 0.9) * e.speed,
                (dy / d * radial + dx / d * tangent * 0.9) * e.speed, 3.4);
          e.x += e.vx * dt; e.y += e.vy * dt;
          e.fireTimer -= dt;
          if (e.aimT > 0) {
            e.aimT -= dt;
            if (e.aimT <= 0) { e.burstLeft = 3; e.burstT = 0; }
          }
          if (e.burstLeft > 0) {
            e.burstT -= dt;
            if (e.burstT <= 0) {
              e.burstT = 0.13;
              e.burstLeft--;
              const a = Math.atan2(p.y - e.y, p.x - e.x) + rand(-0.05, 0.05);
              this._spawnEBullet(e.x + Math.cos(a) * e.r, e.y + Math.sin(a) * e.r, a, 310, {
                r: 6.2, dmg: 9 * e.dmgMul, color: '#ffb45a', kind: 'orb', life: 6
              });
              this.sfx('enemy_fire');
              if (e.burstLeft <= 0) e.fireTimer = rand(2.0, 2.7) / (e.elite ? 1.3 : 1);
            }
          } else if (e.fireTimer <= 0 && e.aimT <= 0) {
            e.aimT = 0.24;
          }
          break;
        }
        case 'weaver': {
          const radial = d < 260 ? -1 : d > 350 ? 1 : 0;
          const tangent = e.orbitDir;
          steer((dx / d * radial + -dy / d * tangent) * e.speed,
                (dy / d * radial + dx / d * tangent) * e.speed, 3.0);
          e.x += e.vx * dt; e.y += e.vy * dt;
          e.angle = toP;
          e.fireTimer -= dt;
          if (e.fireTimer <= 0) {
            e.fireTimer = rand(2.5, 3.1) / (e.elite ? 1.25 : 1);
            const base = Math.atan2(p.y - e.y, p.x - e.x);
            for (let k = -2; k <= 2; k++) {
              this._spawnEBullet(e.x, e.y, base + k * 0.24, 245, {
                r: 6, dmg: 8 * e.dmgMul, color: '#c18cff', kind: 'orb', life: 6
              });
            }
            this.spawnShockwave(e.x, e.y, e.r + 16, 0.3, '#c18cff', 1.6);
            this.sfx('enemy_fire');
          }
          break;
        }
        case 'bomber': {
          e.angle = e.age * 0.8 + e.seed;
          if (e.state !== 'arm') {
            steer(Math.cos(toP) * e.speed, Math.sin(toP) * e.speed, 1.8);
            e.x += e.vx * dt; e.y += e.vy * dt;
            if (d < 138) { e.state = 'arm'; e.stateT = 0.8; this.sfx('teleport'); }
          } else {
            e.stateT -= dt;
            e.vx *= Math.exp(-4 * dt); e.vy *= Math.exp(-4 * dt);
            e.x += e.vx * dt; e.y += e.vy * dt;
            if (e.stateT <= 0) { this._detonateBomber(e); return; }
          }
          break;
        }
        case 'spinner': {
          if (e.state === 'idle') { e.state = 'orbit'; e.stateT = rand(1.2, 2.0); }
          e.spinAngle += dt * (e.state === 'dash' ? 19 : e.state === 'wind' ? 11 : 3.2);
          e.stateT -= dt;
          if (e.state === 'orbit' || e.state === 'recover') {
            const radial = d < 290 ? -1 : d > 350 ? 1 : 0;
            steer((dx / d * radial + -dy / d * e.orbitDir * 1.05) * e.speed,
                  (dy / d * radial + dx / d * e.orbitDir * 1.05) * e.speed, 3.6);
            e.x += e.vx * dt; e.y += e.vy * dt;
            e.angle = toP;
            if (e.stateT <= 0) { e.state = 'wind'; e.stateT = 0.55; }
          } else if (e.state === 'wind') {
            e.vx *= Math.exp(-5 * dt); e.vy *= Math.exp(-5 * dt);
            e.x += e.vx * dt; e.y += e.vy * dt;
            e.angle = toP;
            if (e.stateT <= 0) {
              e.state = 'dash'; e.stateT = 0.55;
              e.dashX = Math.cos(toP); e.dashY = Math.sin(toP);
              e.vx = e.dashX * 760 * (e.speed / 205); e.vy = e.dashY * 760 * (e.speed / 205);
              this.sfx('teleport');
            }
          } else if (e.state === 'dash') {
            e.x += e.vx * dt; e.y += e.vy * dt;
            if (Math.random() < dt * 55) this.addParticle({ x: e.x + rand(-10, 10), y: e.y + rand(-10, 10), vx: rand(-40, 40), vy: rand(-40, 40), life: 0.28, maxLife: 0.28, size: rand(2, 4), color: e.color, kind: 'trail', drag: 2, layer: 'back' });
            if (e.stateT <= 0) { e.state = 'recover'; e.stateT = 0.55; e.vx *= 0.2; e.vy *= 0.2; }
          }
          if (e.state !== 'dash') e.angle = e.spinAngle;
          break;
        }
        case 'tank': {
          e.angle = toP;
          const radial = d > 380 ? 1 : d < 290 ? -0.55 : 0.15;
          steer(Math.cos(toP) * e.speed * radial, Math.sin(toP) * e.speed * radial, 1.5);
          e.x += e.vx * dt; e.y += e.vy * dt;
          e.fireTimer -= dt;
          if (e.fireTimer <= 0) {
            e.fireTimer = rand(2.6, 3.2);
            const base = Math.atan2(p.y - e.y, p.x - e.x);
            for (let k = -1; k <= 1; k++) {
              this._spawnEBullet(e.x + Math.cos(base) * e.r * 0.7, e.y + Math.sin(base) * e.r * 0.7, base + k * 0.26, 245, {
                r: 9.5, dmg: 13 * e.dmgMul, color: '#d08bff', kind: 'heavy', life: 6.5
              });
            }
            this.spawnShockwave(e.x, e.y, e.r + 28, 0.3, '#c18cff', 2);
            this.sfx('enemy_fire');
          }
          break;
        }
        case 'sniper': {
          e.angle = toP;
          if (e.state === 'idle') e.state = 'stalk';
          if (e.state === 'stalk') {
            const radial = d < 470 ? -1 : d > 560 ? 1 : 0;
            steer((dx / d * radial + -dy / d * e.orbitDir * 0.55) * e.speed,
                  (dy / d * radial + dx / d * e.orbitDir * 0.55) * e.speed, 2.4);
            e.x += e.vx * dt; e.y += e.vy * dt;
            e.fireTimer -= dt;
            if (e.fireTimer <= 0) {
              e.state = 'aim'; e.aimT = e.aimDur;
              e.aimAngle = Math.atan2(p.y - e.y, p.x - e.x);
              this.sfx('snipe_charge');
            }
          } else if (e.state === 'aim') {
            e.vx *= Math.exp(-4 * dt); e.vy *= Math.exp(-4 * dt);
            e.x += e.vx * dt; e.y += e.vy * dt;
            const wanted = Math.atan2(p.y - e.y, p.x - e.x);
            e.aimAngle += clamp(angDiff(e.aimAngle, wanted), -1.0 * dt, 1.0 * dt);
            e.angle = e.aimAngle;
            e.aimT -= dt;
            if (e.aimT <= 0) {
              this._spawnEBullet(e.x + Math.cos(e.aimAngle) * e.r, e.y + Math.sin(e.aimAngle) * e.r, e.aimAngle, 780, {
                r: 7, dmg: 14 * e.dmgMul, color: '#ff4d6d', kind: 'heavy', life: 3.5
              });
              e.state = 'stalk';
              e.fireTimer = rand(2.9, 3.6);
              e.vx -= Math.cos(e.aimAngle) * 120; e.vy -= Math.sin(e.aimAngle) * 120;
              this.spawnSparks(e.x + Math.cos(e.aimAngle) * e.r, e.y + Math.sin(e.aimAngle) * e.r, '#ff5a7a', 5, 60, 240, 1.5, 3);
              this.sfx('enemy_fire');
            }
          }
          break;
        }
      }

      // clamp inside the arena (non-boss)
      const margin = e.r * 0.65;
      if (e.x < margin) { e.x = margin; e.vx = Math.abs(e.vx) * 0.4; }
      if (e.x > W - margin) { e.x = W - margin; e.vx = -Math.abs(e.vx) * 0.4; }
      if (e.y < margin + 40) { e.y = margin + 40; e.vy = Math.abs(e.vy) * 0.4; }
      if (e.y > H - margin - 20) { e.y = H - margin - 20; e.vy = -Math.abs(e.vy) * 0.4; }

      // melee contact for non-suicide types
      if (!e.dead && e.type !== 'scout' && e.type !== 'bomber') {
        const dd = Math.hypot(p.x - e.x, p.y - e.y);
        if (dd < e.r * 0.78 + p.hitR) {
          const applied = (p.invuln <= 0 && p.dashT <= 0) ? this._hurtPlayer(e.touchDmg, e.x, e.y) : false;
          if (applied) {
            const nx = (p.x - e.x) / (dd || 1), ny = (p.y - e.y) / (dd || 1);
            p.vx += nx * 360; p.vy += ny * 300;
            e.vx -= nx * 90; e.vy -= ny * 90;
          }
        }
      }
    }

    _detonateBomber(e) {
      if (e.dead || e.exploded) return;
      const p = this.player;
      const R = 135 * (e.elite ? 1.2 : 1);
      const dmg = 16 * e.dmgMul;
      if (p.alive && dist(p.x, p.y, e.x, e.y) < R + p.hitR) this._hurtPlayer(dmg, e.x, e.y);
      this.spawnExplosionFx(e.x, e.y, '#ff6b4a', 1.9, { quiet: false });
      this.spawnShockwave(e.x, e.y, R, 0.48, '#ff7a55', 4);
      this.shake = Math.max(this.shake, 11);
      this.hitStop = Math.max(this.hitStop, 0.025);
      this.sfx('explode');
      e.exploded = true;
      this._killEnemy(e, { suicide: true, silentFx: true, noDrop: false });
    }

    /* ============================================================
     *  ENEMY PROJECTILES
     * ============================================================ */
    _spawnEBullet(x, y, angle, speed, opts) {
      if (this.eBullets.length > 680) return null;
      opts = opts || {};
      const b = {
        x, y, vx: Math.cos(angle) * speed, vy: Math.sin(angle) * speed,
        r: opts.r || 6, dmg: opts.dmg || 8, color: opts.color || '#ff5f8f',
        kind: opts.kind || 'orb', life: opts.life || 7, age: 0, dead: false
      };
      this.eBullets.push(b);
      return b;
    }

    _updateEnemyBullets(dt) {
      const p = this.player;
      const arr = this.eBullets;
      for (let i = 0; i < arr.length; i++) {
        const b = arr[i];
        if (b.dead) continue;
        b.age += dt; b.life -= dt;
        b.x += b.vx * dt; b.y += b.vy * dt;
        if (b.life <= 0 || b.x < -70 || b.x > W + 70 || b.y < -70 || b.y > H + 70) { b.dead = true; continue; }
        if (p.alive && p.invuln <= 0 && p.dashT <= 0) {
          const rr = b.r * 0.82 + p.hitR;
          const dx = p.x - b.x, dy = p.y - b.y;
          if (dx * dx + dy * dy < rr * rr) {
            b.dead = true;
            this._hurtPlayer(b.dmg, b.x, b.y);
            this.spawnSparks(b.x, b.y, b.color, 5, 60, 220, 1.5, 2.8);
          }
        }
      }
      if (arr.some(b => b.dead)) this.eBullets = arr.filter(b => !b.dead);
    }

    clearEnemyBullets(fx) {
      if (fx) {
        for (const b of this.eBullets) {
          if (b.dead) continue;
          this.addParticle({
            x: b.x, y: b.y, vx: rand(-40, 40), vy: rand(-60, 10),
            life: rand(0.2, 0.45), maxLife: 0.45, size: rand(1.6, 3),
            color: b.color, kind: 'spark', drag: 2, layer: 'front'
          });
        }
      }
      this.eBullets = [];
    }

    /* ============================================================
     *  PLAYER PROJECTILES / MISSILES
     * ============================================================ */
    _updatePlayerBullets(dt) {
      const arr = this.pBullets, enemies = this.enemies, run = this.run;
      for (let i = 0; i < arr.length; i++) {
        const b = arr[i];
        if (b.dead) continue;
        b.x += b.vx * dt; b.y += b.vy * dt;
        b.life -= dt;
        if (b.life <= 0 || b.x < -50 || b.x > W + 50 || b.y < -50 || b.y > H + 50) { b.dead = true; continue; }
        for (let j = 0; j < enemies.length; j++) {
          const e = enemies[j];
          if (!e || e.dead || e.spawnT > 0.05) continue;
          if (b.hit.includes(e.id)) continue;
          const rr = e.r * 0.9 + b.r;
          const dx = e.x - b.x, dy = e.y - b.y;
          if (dx * dx + dy * dy > rr * rr) continue;
          // ----- hit! -----
          b.hit.push(e.id);
          const ex = e.x, ey = e.y, eid = e.id, er = e.r;
          this._damageEnemy(e, b.damage, { canCrit: true, source: b.kind });
          // knockback
          if (b.knock && !e.dead && !e.isBoss) {
            const sp = Math.hypot(b.vx, b.vy) || 1;
            e.vx += b.vx / sp * b.knock; e.vy += b.vy / sp * b.knock;
          }
          // bullet rider effects
          if (b.kind === 'scatter' && b.burnFactor && !e.dead) {
            e.burnT = 2.5;
            e.burnDps = Math.max(e.burnDps || 0, b.damage * b.burnFactor);
          }
          if (b.boom) {
            this.spawnShockwave(ex, ey, 52, 0.24, '#ffb454', 1.8);
            this._explodeAt(ex, ey, 50, b.damage * 0.35, {
              color: '#ffb454', excludeId: eid, canCrit: false, quiet: true, source: 'boom'
            });
          }
          if (b.chain) {
            // rail superconductor: arc to nearest other enemy
            let nxt = null, nd = Infinity;
            for (const o of enemies) {
              if (!o || o.dead || o.id === eid || o.spawnT > 0.05) continue;
              const d = dist(ex, ey, o.x, o.y);
              if (d < 160 + o.r && d < nd) { nd = d; nxt = o; }
            }
            if (nxt) {
              this.addArc(ex, ey, nxt.x, nxt.y, '#a997ff', 2.6, 0.16);
              this._damageEnemy(nxt, b.damage * 0.35, { canCrit: false, source: 'discharge' });
            }
          }
          // small hit sparks
          const hs = 3;
          for (let k = 0; k < hs; k++) {
            const a = Math.atan2(-b.vy, -b.vx) + rand(-0.9, 0.9);
            this.addParticle({
              x: b.x, y: b.y, vx: Math.cos(a) * rand(60, 240), vy: Math.sin(a) * rand(60, 240),
              life: rand(0.14, 0.3), maxLife: 0.3, size: rand(1.3, 2.6),
              color: Math.random() < 0.5 ? b.color : '#ffffff', kind: 'spark', drag: 3, layer: 'front'
            });
          }
          // pierce handling
          if (b.pierce > 0) {
            b.pierce--;
            // rail continues through; adjust hit point so trail looks right
          } else {
            b.dead = true;
            break;
          }
        }
      }
      if (arr.some(b => b.dead)) this.pBullets = arr.filter(b => !b.dead);
    }

    _updateMissiles(dt) {
      const arr = this.missiles, enemies = this.enemies;
      for (let i = 0; i < arr.length; i++) {
        const m = arr[i];
        if (m.dead) continue;
        m.life -= dt;
        // acquire / update target
        let tgt = null;
        for (const e of enemies) { if (e.id === m.targetId && !e.dead && e.spawnT <= 0.1) { tgt = e; break; } }
        if (!tgt) {
          tgt = this._pickMissileTarget(m.x, m.y);
          m.targetId = tgt ? tgt.id : 0;
        }
        if (tgt) {
          const want = Math.atan2(tgt.y - m.y, tgt.x - m.x);
          m.angle += clamp(angDiff(m.angle, want), -m.turn * dt, m.turn * dt);
        }
        m.speed = Math.min(m.maxSpeed, m.speed + m.accel * dt);
        m.vx = Math.cos(m.angle) * m.speed; m.vy = Math.sin(m.angle) * m.speed;
        m.x += m.vx * dt; m.y += m.vy * dt;
        m.trailT -= dt;
        if (m.trailT <= 0) {
          m.trailT = 0.028;
          this.addParticle({
            x: m.x - Math.cos(m.angle) * 10 + rand(-2, 2), y: m.y - Math.sin(m.angle) * 10 + rand(-2, 2),
            vx: -m.vx * 0.12 + rand(-18, 18), vy: -m.vy * 0.12 + rand(-18, 18),
            life: rand(0.22, 0.42), maxLife: 0.42, size: rand(2.4, 4.2),
            color: Math.random() < 0.5 ? m.color2 : '#ffffff', kind: 'trail', drag: 2.2, layer: 'back'
          });
          this.addParticle({
            x: m.x, y: m.y, vx: rand(-12, 12), vy: rand(-24, 6),
            life: rand(0.3, 0.55), maxLife: 0.55, size: rand(5, 8), grow: 18,
            color: '#394066', kind: 'smoke', drag: 1.2, layer: 'back'
          });
        }
        let boom = false;
        if (tgt) {
          const dd = Math.hypot(tgt.x - m.x, tgt.y - m.y);
          if (dd < tgt.r + 10) {
            this._damageEnemy(tgt, m.impDmg, { canCrit: true, source: 'missile' });
            this._explodeAt(m.x, m.y, m.radius, m.expDmg, { color: m.color2, canCrit: false, source: 'missile' });
            boom = true;
          }
        }
        if (!boom && m.life <= 0) {
          this._explodeAt(m.x, m.y, m.radius, m.expDmg, { color: m.color2, canCrit: false, source: 'missile' });
          boom = true;
        }
        if (!boom && (m.x < -30 || m.x > W + 30 || m.y < -30 || m.y > H + 30)) { m.dead = true; continue; }
        if (boom) {
          m.dead = true;
          this.explodeAtFx(m.x, m.y, m.color2, 1.15);
        }
      }
      if (arr.some(m => m.dead)) this.missiles = arr.filter(m => !m.dead);
    }

    explodeAtFx(x, y, color, scale) {
      this.spawnExplosionFx(x, y, color, scale, { quiet: false });
      this.shake = Math.max(this.shake, 2.2 * scale);
    }

    _explodeAt(x, y, radius, dmg, opts) {
      opts = opts || {};
      for (const e of this.enemies) {
        if (!e || e.dead || e.spawnT > 0.05) continue;
        if (opts.excludeId && e.id === opts.excludeId) continue;
        if (dist(x, y, e.x, e.y) < radius + e.r * 0.55) {
          this._damageEnemy(e, dmg, { canCrit: !!opts.canCrit, source: opts.source || 'aoe', noFx: !!opts.quiet });
        }
      }
      if (!opts.quiet) {
        this.spawnExplosionFx(x, y, opts.color || '#ffd27a', 1.0 + radius / 110, { quiet: false });
      }
    }

    /* ============================================================
     *  orbs / pickups / hazards
     * ============================================================ */
    _spawnOrb(x, y, value, kind) {
      const a = rand(0, TAU), sp = rand(70, 210);
      this.orbs.push({
        x, y, vx: Math.cos(a) * sp, vy: Math.sin(a) * sp, value, kind,
        age: 0, pull: 0, phase: rand(0, TAU), dead: false
      });
    }

    _updateOrbs(dt) {
      const p = this.player, run = this.run;
      if (!p.alive) return;
      for (let i = this.orbs.length - 1; i >= 0; i--) {
        const o = this.orbs[i];
        o.age += dt;
        const dx = p.x - o.x, dy = p.y - o.y;
        const d = Math.hypot(dx, dy) || 1;
        const homing = o.age > 2.4 || d < run.stats.pickup;
        if (homing) {
          o.pull = Math.min(1600, (o.pull || 0) + 1500 * dt);
          const step = Math.min(d, Math.max(120, o.pull) * dt);
          o.x += dx / d * step; o.y += dy / d * step;
        } else {
          o.x += o.vx * dt; o.y += o.vy * dt;
          const f = Math.exp(-3.4 * dt);
          o.vx *= f; o.vy *= f;
        }
        if (d < 27) {
          this.orbs.splice(i, 1);
          if (o.kind === 'heal') {
            const before = p.hull;
            p.hull = Math.min(p.maxHull, p.hull + o.value);
            this.addFloatText(p.x, p.y - 38, '+' + Math.round(p.hull - before), '#7cffc4', 17, false, -40);
            this.spawnShockwave(p.x, p.y, 40, 0.3, '#7cffc4', 2);
            this.sfx('heal');
          } else {
            this.spawnSparks(o.x, o.y, '#8cecff', 3, 30, 110, 1.2, 2.2);
            this.sfx('pickup');
            this.gainXP(o.value);
            if (this.state !== 'playing') break;
          }
        }
      }
    }

    _updateHazards(dt) {
      const p = this.player;
      for (let i = this.hazards.length - 1; i >= 0; i--) {
        const h = this.hazards[i];
        h.age += dt; h.delay -= dt;
        if (h.delay <= 0) {
          this.hazards.splice(i, 1);
          this.spawnExplosionFx(h.x, h.y, h.color, 1.55, { quiet: false });
          this.spawnShockwave(h.x, h.y, h.r, 0.42, h.color, 3.5);
          this.shake = Math.max(this.shake, 6);
          this.sfx('meteor_boom');
          if (p.alive && dist(p.x, p.y, h.x, h.y) < h.r + p.hitR) this._hurtPlayer(h.dmg, h.x, h.y);
        }
      }
    }

    /* ============================================================
     *  DAMAGE, DEATH & REWARDS
     * ============================================================ */
    _damageEnemy(e, amount, opts) {
      opts = opts || {};
      if (!e || e.dead) return 0;
      if (e.isBoss && e.invuln > 0) return 0;
      if (e.spawnT > 0.05) return 0;
      const run = this.run, p = this.player;
      let dmg = amount;
      let crit = false;
      if (!opts.dot && run.stats.execute && e.hp / e.maxHp < 0.35) dmg *= (1 + run.stats.execute);
      if (e.shockT > 0) dmg *= (1 + (e.shockAmp || 0));
      if (opts.canCrit && !e.isBoss) {
        if (Math.random() < run.stats.critChance) { dmg *= run.stats.critMult; crit = true; }
      } else if (opts.canCrit && e.isBoss) {
        if (Math.random() < run.stats.critChance * 0.65) { dmg *= run.stats.critMult; crit = true; }
      }
      if (dmg <= 0) return 0;
      e.hp -= dmg;
      if (!opts.noFx) e.flash = Math.max(e.flash || 0, opts.dot ? 0.035 : 0.085);
      // floating damage number (throttled per enemy)
      if (!opts.noText && (e.numT <= 0 || crit || e.isBoss)) {
        e.numT = 0.085;
        const txt = crit ? Math.round(dmg) + '!' : Math.round(dmg).toString();
        this.addFloatText(
          e.x + rand(-e.r * 0.35, e.r * 0.35), e.y - e.r * 0.55 - rand(0, 8),
          txt, crit ? '#ffe27a' : '#eaf7ff', crit ? 23 : (e.isBoss ? 17 : 15), crit, -46
        );
      }
      if (!opts.noFx) {
        this.sfx(crit ? 'crit' : 'hit');
        if (!opts.dot && Math.random() < 0.5) {
          this.spawnSparks(e.x - (e.vx || 0) * 0.02, e.y - (e.vy || 0) * 0.02, crit ? '#ffe27a' : e.color, crit ? 4 : 2, 50, 220, 1.3, 2.6);
        }
      }
      if (e.hp <= 0) {
        e.hp = 0;
        this._killEnemy(e, {});
      }
      return dmg;
    }
    // Public alias used by some helpers
    damageEnemy(e, amount, opts) { return this._damageEnemy(e, amount, opts); }

    _killEnemy(e, opts) {
      opts = opts || {};
      if (e.dead) return;
      e.dead = true;
      if (e.isBoss) { this._killBoss(e, opts); return; }
      const run = this.run, p = this.player;
      if (!opts.noScore) {
        const mult = this._comboMult(run.combo);
        run.score += Math.round(e.score * mult);
        run.kills++;
        run.combo++;
        run.comboTimer = 3.2;
        if (run.combo > run.maxCombo) run.maxCombo = run.combo;
      }
      if (run.stats.lifesteal > 0 && p.alive) {
        p.hull = Math.min(p.maxHull, p.hull + run.stats.lifesteal);
      }
      if (!opts.noDrop) {
        const n = e.elite ? 4 : Math.min(3, 1 + Math.floor(e.xp / 22));
        for (let i = 0; i < n; i++) this._spawnOrb(e.x + rand(-8, 8), e.y + rand(-8, 8), e.xp / n, 'xp');
        if (e.elite || Math.random() < 0.035) {
          this._spawnOrb(e.x + rand(-12, 12), e.y + rand(-12, 12), e.elite ? 22 : 12, 'heal');
        }
      }
      if (!opts.silentFx) {
        const scale = e.elite ? 1.7 : e.type === 'tank' ? 1.4 : (e.type === 'bomber' ? 1.25 : 0.88);
        this.spawnExplosionFx(e.x, e.y, e.color, scale, { quiet: e.type === 'scout' && !e.elite });
        this.shake = Math.max(this.shake, e.elite ? 5.5 : (e.type === 'tank' ? 4.2 : 1.6));
        this.sfx('kill');
        if (e.elite || e.type === 'tank') this.sfx('explode');
        if (e.elite) this.spawnShockwave(e.x, e.y, 85, 0.45, '#ffd166', 3);
      }
      if (this.hooks.onEnemyKilled) this.hooks.onEnemyKilled(e);
    }

    _killBoss(e, opts) {
      const run = this.run, p = this.player;
      this.boss = null;
      this.clearEnemyBullets(true);
      this.hazards = [];
      this.screenFlash = 0.75;
      this.shake = 28;
      this.hitStop = 0.12;
      const mult = this._comboMult(run.combo);
      run.score += Math.round(e.score * mult);
      run.kills++;
      run.combo += 8;
      run.comboTimer = 4.2;
      if (run.combo > run.maxCombo) run.maxCombo = run.combo;
      // big staged detonation
      this.epicBoom = { x: e.x, y: e.y, t: 1.15, next: 0, color: e.color, accent: e.accent, size: e.r };
      this.spawnExplosionFx(e.x, e.y, e.glow, 3.6, { quiet: false });
      this.spawnExplosionFx(e.x - e.r * 0.5, e.y + 10, e.accent, 2.2, { quiet: false });
      this.spawnShockwave(e.x, e.y, 380, 0.9, e.glow, 6);
      this.spawnShockwave(e.x, e.y, 260, 0.65, '#ffffff', 2.5);
      this.sfx('boss_explode');
      // xp shower + repair drops
      const n = 12;
      for (let i = 0; i < n; i++) {
        const a = i / n * TAU + rand(-0.2, 0.2);
        this.orbs.push({
          x: e.x + Math.cos(a) * rand(10, e.r), y: e.y + Math.sin(a) * rand(10, e.r),
          vx: Math.cos(a) * rand(120, 310), vy: Math.sin(a) * rand(120, 310),
          value: e.xp / n, kind: 'xp', age: 0, pull: 0, phase: rand(0, TAU), dead: false
        });
      }
      for (let i = 0; i < 2; i++) this._spawnOrb(e.x + rand(-30, 30), e.y + rand(-30, 30), 18, 'heal');
      if (p.alive) { p.invuln = Math.max(p.invuln, 0.9); }
      if (this.hooks.onBossDefeated) this.hooks.onBossDefeated({ name: e.name, bonus: Math.round(e.score * mult) });
    }

    _hurtPlayer(amount, sx, sy) {
      const p = this.player;
      if (!p || !p.alive || this.state !== 'playing') return false;
      if (p.invuln > 0 || p.dashT > 0) return false;
      let dmg = Math.max(1, Math.round(amount));
      let absorbed = false;
      if (p.shield > 0) {
        const s = Math.min(p.shield, dmg);
        p.shield -= s; dmg -= s; absorbed = true;
        p.shieldTimer = 0; p.shieldBreakFx = 0.35;
        this.spawnShockwave(p.x, p.y, 56, 0.32, '#7fdcff', 3);
        this.spawnSparks(p.x, p.y, '#8fe7ff', 10, 80, 280, 1.5, 3);
        if (dmg <= 0) {
          this.sfx('shield_hit');
          this.shake = Math.max(this.shake, 4);
          this.hurtFlash = Math.max(this.hurtFlash, 0.2);
          p.invuln = 0.38; p.hurtInvuln = 0.38;
          return true;
        }
        this.sfx('shield_break');
        this.spawnShockwave(p.x, p.y, 72, 0.42, '#b5f1ff', 2.5);
      }
      p.hull -= dmg;
      p.shieldTimer = 0;
      p.invuln = 0.8; p.hurtInvuln = 0.8;
      p.hitFlash = 0.22;
      this.hurtFlash = 1;
      this.shake = Math.max(this.shake, 12);
      this.hitStop = Math.max(this.hitStop, 0.035);
      this.run.combo = 0; this.run.comboTimer = 0;
      this.sfx('hurt');
      this.spawnSparks(p.x, p.y, '#ff6b6b', 12, 80, 320, 1.8, 3.4);
      this.addFloatText(p.x, p.y - 44, '-' + dmg, '#ff7a7a', 19, false, -42);
      if (p.hull <= 0) { p.hull = 0; this._die(); }
      return true;
    }

    _die() {
      const p = this.player;
      if (this.state !== 'playing') return;
      p.alive = false;
      this.state = 'dying';
      this.deathT = 1.32;
      this.input.mouseDown = false;
      this.shake = 26;
      this.screenFlash = 0.6;
      this.hitStop = 0.06;
      this.run.combo = 0;
      this.clearEnemyBullets(false);
      this.spawnExplosionFx(p.x, p.y, '#ffffff', 3.2, { quiet: false });
      this.spawnExplosionFx(p.x, p.y, this.weapon.color, 2.6, { quiet: false });
      this.spawnShockwave(p.x, p.y, 300, 0.9, this.weapon.color2, 5);
      this.sfx('explode');
      this.epicBoom = { x: p.x, y: p.y, t: 0.9, next: 0.02, color: this.weapon.color, accent: this.weapon.color2, size: 60 };
    }

    /* ============================================================
     *  BOSS ENCOUNTERS
     * ============================================================ */
    _spawnBoss(kind, tier, x, y) {
      const def = D.BOSSES.find(b => b.id === kind) || D.BOSSES[0];
      const cycle = 1 + 0.55 * Math.max(0, Math.floor((tier - 1) / 3));
      const hp = Math.round(def.hp * cycle);
      const bx = x || 800, by = y || 215;
      const e = {
        id: this.nextId++, isBoss: true, type: 'boss', kind: def.id, def, name: def.name, en: def.en,
        x: bx, y: by, vx: 0, vy: 0, r: def.r, hp, maxHp: hp,
        score: Math.round(4200 * cycle), xp: Math.round(190 + 55 * tier),
        color: def.color, accent: def.accent, glow: def.glow,
        age: 0, phase: 1, nextPhase: 0, invuln: 1.1, spawnT: 0.95,
        transitionT: 0, transitionDur: 1.7, patternIdx: 0, patternName: '',
        patternTime: 0, patternDur: 0, patTimer: 0,
        spiralAngle: rand(0, TAU), ringAngle: rand(0, TAU),
        laser: null, laserDir: Math.random() < 0.5 ? 1 : -1,
        dead: false, flash: 0, burnT: 0, burnDps: 0, shockT: 0, shockAmp: 0,
        numT: 0, dmgMul: 1 + 0.045 * Math.max(0, tier - 1), elite: false,
        spawnDone: false, sputterT: 0
      };
      this.enemies.push(e);
      this.boss = e;
      this.screenFlash = 0.42;
      this.shake = Math.max(this.shake, 11);
      this.spawnShockwave(bx, by, e.r * 2.4, 0.75, e.glow, 4.5);
      this.spawnShockwave(bx, by, e.r * 1.6, 0.55, '#ffffff', 2);
      this.sfx('boss_warn');
      if (this.hooks.onBossIntro) {
        this.hooks.onBossIntro({
          name: def.name, en: def.en, title: def.title, quote: def.quote,
          color: def.color, accent: def.accent, phase: 1, phases: def.phases
        });
      }
      // boss-wave escort squad (arrives a little later)
      const addN = Math.min(2 + tier, 5);
      for (let i = 0; i < addN; i++) {
        const type = this._pickTypeForWave(this.run.wave);
        const pt = this._pickSpawnPoint(300);
        const cfg = D.ENEMIES[type];
        this.portals.push({
          x: pt.x, y: pt.y, delay: 2.4 + i * 0.48, total: 2.4 + i * 0.48,
          kind: 'enemy', type, elite: false, color: cfg.color, radius: 36
        });
      }
      return e;
    }

    _setBossPattern(e, idx) {
      const phase = e.phase;
      const list = BOSS_PATTERNS[e.kind] && BOSS_PATTERNS[e.kind][phase];
      if (!list || !list.length) { e.patternName = 'fan'; e.patternDur = 4; e.patternTime = 0; e.patTimer = 0.5; return; }
      const pat = list[((idx % list.length) + list.length) % list.length];
      e.patternIdx = idx;
      e.patternName = pat.name;
      e.patternDur = pat.dur;
      e.patternTime = 0;
      e.patTimer = pat.name === 'summon' ? 0.15 : (pat.name === 'spiral' ? 0.35 : 0.42);
      e.laser = null;
      if (pat.name === 'laser' || pat.name === 'cross') {
        const p = this.player;
        const aimed = Math.atan2(p.y - e.y, p.x - e.x);
        const cross = pat.name === 'cross';
        const count = cross ? 4 : (e.kind === 'sovereign' ? 3 : 2);
        e.laser = {
          t: 0, tele: 0.92, active: cross ? 2.35 : 2.15,
          angle: aimed + (cross ? Math.PI / 4 : 0.18), count,
          width: cross ? 11 : (e.kind === 'sovereign' ? 13 : 12),
          sweep: (e.kind === 'sovereign' ? 0.32 : (cross ? 0.36 : 0.25)) * e.laserDir,
          dir: e.laserDir, dmg: (cross ? 17 : 20) * e.dmgMul
        };
        e.laserDir *= -1;
        this.sfx('laser_charge');
      }
    }

    _bossShot(e, angle, speed, opts) {
      const ox = e.x + Math.cos(angle) * (e.r * 0.52 + 6);
      const oy = e.y + Math.sin(angle) * (e.r * 0.52 + 6);
      return this._spawnEBullet(ox, oy, angle, speed, opts);
    }

    _runBossPattern(e, dt) {
      const p = this.player;
      const phase = e.phase;
      switch (e.patternName) {
        case 'fan': {
          e.patTimer -= dt;
          if (e.patTimer > 0) break;
          let count, arc, interval, speed, br, dmg;
          if (e.kind === 'prism') {
            count = 5 + (phase - 1); arc = 0.92 + 0.1 * (phase - 1);
            interval = 1.02 - 0.1 * (phase - 1); speed = 288; br = 6.3; dmg = 9;
          } else if (e.kind === 'leviathan') {
            count = 6 + phase; arc = 1.3;
            interval = 1.12 - 0.09 * phase; speed = 252; br = 7.8; dmg = 10;
          } else {
            count = 6 + phase; arc = 1.15 + 0.08 * phase;
            interval = 0.94 - 0.08 * phase; speed = 292; br = 6.5; dmg = 10;
          }
          e.patTimer += interval;
          const base = Math.atan2(p.y - e.y, p.x - e.x);
          for (let i = 0; i < count; i++) {
            const a = base + (count === 1 ? 0 : (i / (count - 1) - 0.5) * arc);
            this._bossShot(e, a, speed, {
              r: br, dmg: dmg * e.dmgMul, color: i % 2 ? e.accent : e.color, kind: 'orb', life: 7
            });
          }
          // phase-3 encores: an extra, slower fan to close gaps
          if ((e.kind === 'prism' && phase === 3) || (e.kind === 'sovereign' && phase >= 2) ||
              (e.kind === 'leviathan' && phase >= 2)) {
            const c2 = Math.max(3, count - 2);
            for (let i = 0; i < c2; i++) {
              const a = base + (i / (c2 - 1) - 0.5) * arc * 1.16 + rand(-0.03, 0.03);
              this._bossShot(e, a, speed * 0.82, {
                r: br * 0.86, dmg: dmg * 0.85 * e.dmgMul, color: e.color, kind: 'orb', life: 7
              });
            }
          }
          this.sfx('enemy_fire');
          break;
        }
        case 'ring': {
          e.patTimer -= dt;
          if (e.patTimer > 0) break;
          let count, interval, speed, br, dmg;
          if (e.kind === 'prism') {
            count = 14 + phase * 2; interval = 1.08 - 0.07 * (phase - 1); speed = 216; br = 6.2; dmg = 8.5;
          } else if (e.kind === 'leviathan') {
            count = 18 + phase * 2; interval = 1.38 - 0.08 * (phase - 1); speed = 195; br = 7.2; dmg = 9;
          } else {
            count = 16 + phase * 3; interval = 1.02 - 0.07 * (phase - 1); speed = 225; br = 6.2; dmg = 9;
          }
          e.patTimer += interval;
          e.ringAngle += 0.21 + 0.07 * phase;
          for (let i = 0; i < count; i++) {
            const a = e.ringAngle + i * TAU / count;
            this._bossShot(e, a, speed, {
              r: br, dmg: dmg * e.dmgMul, color: i % 4 === 0 ? e.accent : e.color, kind: 'orb', life: 7.5
            });
          }
          if (e.kind === 'sovereign' && phase === 3) {
            const c2 = Math.floor(count * 0.7);
            for (let i = 0; i < c2; i++) {
              const a = -e.ringAngle * 0.7 + i * TAU / c2;
              this._bossShot(e, a, speed * 0.7, {
                r: br * 0.85, dmg: dmg * 0.75 * e.dmgMul, color: e.accent, kind: 'orb', life: 8
              });
            }
          }
          this.sfx('enemy_fire');
          break;
        }
        case 'spiral': {
          e.patTimer -= dt;
          let tick, arms, speed, br, dmg;
          if (e.kind === 'prism') {
            tick = 0.12 - 0.012 * (phase - 1); arms = 3 + (phase === 3 ? 1 : 0);
            speed = 192 + 9 * phase; br = 5.5; dmg = 8;
          } else if (e.kind === 'leviathan') {
            tick = 0.13 - 0.011 * (phase - 1); arms = 4;
            speed = 176 + 8 * phase; br = 6.2; dmg = 8.5;
          } else {
            tick = 0.112 - 0.011 * (phase - 1); arms = 4 + (phase === 3 ? 1 : 0);
            speed = 196 + 9 * phase; br = 5.7; dmg = 8.5;
          }
          let guard = 0;
          while (e.patTimer <= 0 && guard++ < 4) {
            e.patTimer += tick;
            for (let k = 0; k < arms; k++) {
              const a = e.spiralAngle + k * TAU / arms;
              this._bossShot(e, a, speed, {
                r: br, dmg: dmg * e.dmgMul, color: k % 2 ? e.accent : e.color, kind: 'orb', life: 8
              });
            }
            e.spiralAngle += 0.165 + 0.025 * phase;
          }
          break;
        }
        case 'summon': {
          e.patTimer -= dt;
          if (e.patTimer > 0) break;
          e.patTimer = 99;
          if (this.portals.length > 7 || this.enemies.length > 30) break;
          const n = 3 + (phase >= 2 ? 1 : 0) + (e.kind === 'sovereign' ? 1 : 0);
          const pool = e.kind === 'prism' ? ['scout', 'gunner'] :
            e.kind === 'leviathan' ? ['bomber', 'spinner', 'scout'] : ['spinner', 'gunner', 'sniper'];
          for (let i = 0; i < n; i++) {
            const type = pick(pool);
            const cfg = D.ENEMIES[type];
            const ang = (-1.05 + i * (2.1 / Math.max(1, n - 1))) + rand(-0.12, 0.12);
            const rr = rand(210, 320);
            const x = clamp(e.x + Math.cos(ang) * rr, 80, W - 80);
            const y = clamp(e.y + Math.abs(Math.sin(ang)) * rr * 0.72 + rand(20, 90), 120, H - 110);
            const delay = 0.55 + i * 0.14;
            this.portals.push({ x, y, delay, total: delay, kind: 'enemy', type, elite: false, color: cfg.color, radius: 36 });
          }
          this.spawnShockwave(e.x, e.y, e.r + 86, 0.45, e.accent, 2.5);
          this.sfx('summon');
          break;
        }
        case 'meteor': {
          e.patTimer -= dt;
          if (e.patTimer > 0) break;
          const interval = e.kind === 'sovereign' ? 0.4 : 0.47;
          e.patTimer += interval;
          const n = (e.kind === 'sovereign' && phase === 3) ? 2 : 1;
          for (let j = 0; j < n; j++) {
            const tx = clamp(p.x + rand(-125, 125) + (j ? rand(-95, 95) : 0), 74, W - 74);
            const ty = clamp(p.y + rand(-105, 105) + (j ? rand(-65, 65) : 0), 90, H - 82);
            this.hazards.push({
              x: tx, y: ty, r: e.kind === 'leviathan' ? 86 : 78,
              delay: 1.05, total: 1.05, dmg: 13 * e.dmgMul, color: e.color, age: 0
            });
          }
          this.sfx('meteor_warn');
          break;
        }
        case 'laser':
        case 'cross':
          // handled by _updateBossLaser
          break;
        default:
          break;
      }
    }

    _updateBossLaser(e, dt) {
      const l = e.laser, p = this.player;
      if (!l) return;
      const prev = l.t;
      l.t += dt;
      if (prev < l.tele && l.t >= l.tele) {
        this.sfx('laser_fire');
        this.shake = Math.max(this.shake, 5);
      }
      if (l.t >= l.tele + l.active) { e.laser = null; return; }
      if (l.t > l.tele) {
        l.angle += l.sweep * dt;
        if (p.alive && p.invuln <= 0 && p.dashT <= 0) {
          for (let k = 0; k < l.count; k++) {
            const a = l.angle + k * TAU / l.count;
            const dx = Math.cos(a), dy = Math.sin(a);
            const rx = p.x - e.x, ry = p.y - e.y;
            const proj = rx * dx + ry * dy;
            if (proj < e.r * 0.55 || proj > 1700) continue;
            const perp = Math.abs(rx * dy - ry * dx);
            if (perp < l.width * 0.5 + p.hitR) {
              this._hurtPlayer(l.dmg, e.x, e.y);
              break;
            }
          }
        }
      }
    }

    _beginBossPhase(e, target) {
      e.nextPhase = target;
      e.transitionT = e.transitionDur;
      e.invuln = e.transitionDur + 0.25;
      e.laser = null;
      e.patTimer = 99;
      this.clearEnemyBullets(true);
      // hazards from the previous phase expire harmlessly
      this.hazards = [];
      this.spawnExplosionFx(e.x, e.y, e.glow, 2.3, { quiet: false });
      this.spawnShockwave(e.x, e.y, e.r * 3.2, 0.78, e.glow, 5);
      this.spawnShockwave(e.x, e.y, e.r * 2.2, 0.56, '#ffffff', 2.2);
      this.shake = Math.max(this.shake, 18);
      this.hitStop = Math.max(this.hitStop, 0.065);
      this.screenFlash = 0.52;
      this.sfx('boss_phase');
      if (this.hooks.onBossPhase) {
        this.hooks.onBossPhase({
          name: e.name, en: e.en, phase: target, phaseName: e.def.phases[target - 1],
          color: e.glow, accent: e.accent, phases: e.def.phases
        });
      }
    }

    _hoverBoss(e, dt, transition) {
      const p = this.player;
      const sp = transition ? 0.7 : 1;
      const targetX = clamp(800 + Math.sin(e.age * (0.36 + 0.05 * e.phase)) * (175 + 46 * e.phase) + (p.x - 800) * 0.14, 250, 1350);
      const targetY = 222 + Math.sin(e.age * 0.78) * 22 + (e.phase === 3 ? 16 : 0);
      const k = Math.min(1, dt * 1.7 * sp);
      e.x += (targetX - e.x) * k;
      e.y += (targetY - e.y) * k;
    }

    _updateBoss(e, dt) {
      const p = this.player;
      e.age += dt;
      if (e.flash > 0) e.flash = Math.max(0, e.flash - dt);
      if (e.numT > 0) e.numT -= dt;
      if (e.spawnT > 0) {
        e.spawnT -= dt;
        if (e.spawnT <= 0) {
          e.invuln = 0;
          this._setBossPattern(e, 0);
        } else return;
      }
      if (e.shockT > 0) e.shockT -= dt;
      if (e.burnT > 0) {
        e.burnT -= dt;
        this._damageEnemy(e, e.burnDps * dt, { dot: true, canCrit: false, noText: true, noFx: true });
        if (e.dead) return;
      }
      // phase transition freeze
      if (e.transitionT > 0) {
        e.transitionT -= dt;
        this._hoverBoss(e, dt, true);
        if (e.transitionT <= 0) {
          e.phase = e.nextPhase;
          e.invuln = 0;
          e.patternIdx = 0;
          this._setBossPattern(e, 0);
          e.patTimer = 0.8;
          if (this.hooks.onBossPhaseReady) this.hooks.onBossPhaseReady({ name: e.name, phase: e.phase, phaseName: e.def.phases[e.phase - 1] });
        }
        return;
      }
      // phase thresholds
      const frac = e.hp / e.maxHp;
      let want = 0;
      if (frac <= 0.33) want = 3; else if (frac <= 0.66) want = 2;
      if (want > e.phase) { this._beginBossPhase(e, want); return; }

      this._hoverBoss(e, dt, false);
      e.patternTime += dt;
      this._runBossPattern(e, dt);
      if (e.laser) this._updateBossLaser(e, dt);
      if (!e.dead && e.transitionT <= 0 && e.patternTime >= e.patternDur) {
        e.laser = null;
        this._setBossPattern(e, e.patternIdx + 1);
      }
      // body contact
      const d = Math.hypot(p.x - e.x, p.y - e.y) || 1;
      if (d < e.r * 0.7 + p.hitR) {
        if (p.invuln <= 0 && p.dashT <= 0) this._hurtPlayer(18 * e.dmgMul, e.x, e.y);
        const nx = (p.x - e.x) / d, ny = (p.y - e.y) / d;
        p.x += nx * Math.max(0, e.r * 0.72 + p.hitR - d + 1);
        p.y += ny * Math.max(0, e.r * 0.72 + p.hitR - d + 1);
        p.vx += nx * 280; p.vy += ny * 280;
      }
    }

    _updateBossesExtra(dt) {
      for (const e of this.enemies) {
        if (!e || !e.isBoss || e.dead) continue;
        const frac = e.hp / e.maxHp;
        if (frac < 0.55) {
          const rate = 4 + (1 - frac) * 12;
          if (Math.random() < dt * rate) {
            const a = rand(0, TAU), rr = rand(e.r * 0.4, e.r * 0.95);
            this.addParticle({
              x: e.x + Math.cos(a) * rr, y: e.y + Math.sin(a) * rr,
              vx: rand(-24, 24), vy: rand(-70, -18),
              life: rand(0.5, 1.0), maxLife: 1.0, size: rand(8, 15), grow: 22,
              color: Math.random() < 0.35 ? e.glow : '#343a60', kind: 'smoke', drag: 1.0, layer: 'back'
            });
            if (frac < 0.35 && Math.random() < 0.6) {
              this.addParticle({
                x: e.x + Math.cos(a) * rr, y: e.y + Math.sin(a) * rr,
                vx: rand(-50, 50), vy: rand(-120, -30),
                life: rand(0.3, 0.7), maxLife: 0.7, size: rand(2, 4),
                color: e.accent, kind: 'ember', drag: 1.4, layer: 'front'
              });
            }
          }
        }
      }
    }

    /* ============================================================
     *  FX SPAWNERS
     * ============================================================ */
    spawnShockwave(x, y, maxR, life, color, width) {
      this.shockwaves.push({ x, y, maxR, life, maxLife: life, color: color || '#ffffff', width: width || 3 });
      if (this.shockwaves.length > 70) this.shockwaves.shift();
    }

    addParticle(o) {
      if (this.particles.length >= MAX_PARTICLES) return;
      o.maxLife = o.maxLife || o.life || 0.4;
      o.kind = o.kind || 'spark';
      o.layer = o.layer || 'front';
      o.drag = o.drag || 0;
      o.grav = o.grav || 0;
      o.rot = o.rot || 0;
      o.vr = o.vr || 0;
      o.grow = o.grow || 0;
      o.size = o.size || 2;
      o.color = o.color || '#ffffff';
      this.particles.push(o);
    }

    spawnSparks(x, y, color, count, sMin, sMax, zMin, zMax) {
      for (let i = 0; i < count; i++) {
        const a = rand(0, TAU), sp = rand(sMin, sMax);
        this.addParticle({
          x, y, vx: Math.cos(a) * sp, vy: Math.sin(a) * sp,
          life: rand(0.2, 0.55), maxLife: 0.55, size: rand(zMin, zMax),
          color: Math.random() < 0.25 ? '#fff7df' : color, kind: 'spark', drag: 2.8, layer: 'front'
        });
      }
    }

    spawnExplosionFx(x, y, color, scale, opts) {
      opts = opts || {};
      const quiet = !!opts.quiet;
      scale = scale || 1;
      color = color || '#ffb454';
      this.spawnShockwave(x, y, (quiet ? 26 : 50) * scale, 0.28 + 0.14 * scale, color, 1.6 + 1.5 * scale);
      if (!quiet) this.spawnShockwave(x, y, 82 * scale, 0.48 + 0.1 * scale, '#ffffff', 1.3);
      // core flash
      this.addParticle({ x, y, vx: 0, vy: 0, life: 0.16 + 0.04 * scale, maxLife: 0.2, size: 34 * scale, color: color, kind: 'flash', layer: 'back' });
      // sparks
      const n = quiet ? 4 : Math.round(9 * scale + 6);
      for (let i = 0; i < n; i++) {
        const a = rand(0, TAU), sp = rand(60, 300 + 170 * scale);
        this.addParticle({
          x, y, vx: Math.cos(a) * sp, vy: Math.sin(a) * sp,
          life: rand(0.28, 0.62 + 0.24 * scale), maxLife: 0.86,
          size: rand(1.6, 2.6 + 1.2 * scale) * (quiet ? 0.75 : 1),
          color: i % 3 === 0 ? '#fff4d6' : (i % 3 === 1 ? color : '#ffbf6b'),
          kind: 'spark', drag: 2.5, layer: 'front'
        });
      }
      if (!quiet) {
        // smoke puffs
        const sn = Math.round(3 * scale + 2);
        for (let i = 0; i < sn; i++) {
          const a = rand(0, TAU), sp = rand(12, 95 * scale);
          this.addParticle({
            x: x + rand(-8, 8) * scale, y: y + rand(-8, 8) * scale,
            vx: Math.cos(a) * sp, vy: Math.sin(a) * sp - rand(5, 28),
            life: rand(0.45, 0.95), maxLife: 0.95, size: rand(10, 16) * scale,
            grow: rand(20, 42) * scale, color: i % 3 === 0 ? '#3a2c4e' : '#2b3152',
            kind: 'smoke', drag: 1.7, layer: 'back'
          });
        }
        // shard debris for bigger blasts
        if (scale > 1.05) {
          const dn = Math.round(2 + scale * 2.5);
          for (let i = 0; i < dn; i++) {
            const a = rand(0, TAU), sp = rand(100, 310 + 80 * scale);
            this.addParticle({
              x, y, vx: Math.cos(a) * sp, vy: Math.sin(a) * sp,
              life: rand(0.5, 0.95), maxLife: 0.95, size: rand(4.5, 8.5) * Math.min(1.8, scale),
              color: i % 2 ? color : '#cfd7ee', kind: 'debris', drag: 1.4,
              rot: rand(0, TAU), vr: rand(-9, 9), layer: 'front'
            });
          }
        }
      }
    }

    addArc(x1, y1, x2, y2, color, width, life) {
      const dx = x2 - x1, dy = y2 - y1;
      const len = Math.hypot(dx, dy) || 1;
      const segs = clamp(Math.round(len / 24), 3, 14);
      const px = -dy / len, py = dx / len;
      const pts = [{ x: x1, y: y1 }];
      const amp = Math.min(18, Math.max(4, len * 0.055));
      for (let i = 1; i < segs; i++) {
        const t = i / segs;
        const off = rand(-amp, amp) * Math.sin(t * Math.PI);
        pts.push({ x: x1 + dx * t + px * off, y: y1 + dy * t + py * off });
      }
      pts.push({ x: x2, y: y2 });
      this.arcs.push({ points: pts, color: color || '#8cecff', width: width || 3, life: life || 0.15, maxLife: life || 0.15 });
      if (this.arcs.length > 48) this.arcs.shift();
    }

    addFloatText(x, y, text, color, size, crit, vy) {
      if (this.floats.length > 90) this.floats.shift();
      const life = crit ? 0.9 : 0.68;
      this.floats.push({
        x, y, text: String(text), color: color || '#ffffff', size: size || 15,
        crit: !!crit, vy: vy === undefined ? -46 : vy, life, maxLife: life
      });
    }

    /* ============================================================
     *  HUD SNAPSHOT
     * ============================================================ */
    getSnapshot() {
      const r = this.run, p = this.player, w = this.weapon;
      let modLevel = 0;
      if (r && r.weaponMods) Object.values(r.weaponMods).forEach(v => { modLevel += v; });
      let boss = null;
      if (this.boss && !this.boss.dead) {
        const b = this.boss;
        boss = {
          name: b.name, en: b.en, phase: b.phase, hp: Math.max(0, b.hp), maxHp: b.maxHp,
          color: b.glow, accent: b.accent, phases: b.def.phases,
          transitioning: b.transitionT > 0 || b.spawnT > 0
        };
      }
      return {
        state: this.state, clock: this.clock,
        weapon: Object.assign({}, w, { modLevel }),
        level: r ? r.level : 1,
        hull: p ? p.hull : 0, maxHull: p ? p.maxHull : 100,
        shield: p ? p.shield : 0, maxShield: p ? p.maxShield : 0,
        xp: r ? r.xp : 0, xpNext: r ? r.xpNext : 1,
        wave: r ? r.wave : 1, waveState: this.waveState,
        score: r ? r.score : 0, kills: r ? r.kills : 0, time: r ? r.time : 0,
        combo: r ? r.combo : 0, comboTimer: r ? r.comboTimer : 0, comboMult: this._comboMult(r ? r.combo : 0),
        maxCombo: r ? r.maxCombo : 0,
        dashReady: !!(p && p.alive && p.dashCd <= 0 && p.dashT <= 0),
        dashProgress: p ? clamp(1 - p.dashCd / p.dashMax, 0, 1) : 1,
        dashMax: p ? p.dashMax : 1.6,
        boss,
        hurtFlash: this.hurtFlash,
        lowHull: !!(p && p.alive && r && p.hull / p.maxHull < 0.35),
        upgrades: r ? r.upgrades : {}, weaponMods: r ? r.weaponMods : {},
        stats: r ? r.stats : null, drones: r ? r.drones : 0,
        enemiesLeft: this.enemies.length,
        intermission: this.waveState === 'intermission' ? this.intermissionT : 0
      };
    }

    /* ============================================================
     *  CANVAS RENDERING
     * ============================================================ */
    _glow(color) {
      color = color || '#ffffff';
      let g = this.glowCache[color];
      if (g) return g;
      const cv = document.createElement('canvas');
      cv.width = cv.height = 64;
      const x = cv.getContext('2d');
      const rgb = hexToRgb(color) || { r: 255, g: 255, b: 255 };
      const gr = x.createRadialGradient(32, 32, 0, 32, 32, 32);
      gr.addColorStop(0, 'rgba(' + rgb.r + ',' + rgb.g + ',' + rgb.b + ',1)');
      gr.addColorStop(0.15, 'rgba(' + rgb.r + ',' + rgb.g + ',' + rgb.b + ',.88)');
      gr.addColorStop(0.42, 'rgba(' + rgb.r + ',' + rgb.g + ',' + rgb.b + ',.34)');
      gr.addColorStop(0.75, 'rgba(' + rgb.r + ',' + rgb.g + ',' + rgb.b + ',.08)');
      gr.addColorStop(1, 'rgba(' + rgb.r + ',' + rgb.g + ',' + rgb.b + ',0)');
      x.fillStyle = gr;
      x.fillRect(0, 0, 64, 64);
      this.glowCache[color] = cv;
      return cv;
    }

    _glowDraw(x, y, size, color, alpha) {
      const c = this.ctx;
      const g = this._glow(color);
      c.globalAlpha = clamp(alpha === undefined ? 1 : alpha, 0, 1);
      c.drawImage(g, x - size, y - size, size * 2, size * 2);
      c.globalAlpha = 1;
    }

    render(now) {
      const c = this.ctx;
      c.setTransform(this.ratio, 0, 0, this.ratio, 0, 0);
      c.globalAlpha = 1;
      c.globalCompositeOperation = 'source-over';
      c.fillStyle = '#040612';
      c.fillRect(0, 0, W, H);
      this.drawBackground(now);
      if (this.state === 'menu') {
        this.drawMenuScene(now);
        return;
      }
      const sh = this.shake;
      const shx = sh > 0.05 ? (Math.random() * 2 - 1) * sh * 0.55 : 0;
      const shy = sh > 0.05 ? (Math.random() * 2 - 1) * sh * 0.55 : 0;
      c.save();
      c.translate(shx, shy);
      this.drawPortals();
      this.drawHazards();
      this.drawShockwaves();
      this.drawParticles('back');
      this.drawEnemies(now);
      if (this.player) this.drawPlayer(now);
      this.drawDrones(now);
      this.drawOrbs(now);
      this.drawBossLasers(now);
      this.drawMissiles(now);
      this.drawPlayerBullets(now);
      this.drawEnemyBullets(now);
      this.drawArcs();
      this.drawParticles('front');
      this.drawFloats();
      if (this.state === 'playing') this.drawCursor(now);
      c.restore();
      if (this.screenFlash > 0.01) {
        c.save();
        c.globalCompositeOperation = 'lighter';
        c.fillStyle = 'rgba(190,232,255,' + (Math.min(1, this.screenFlash) * 0.52) + ')';
        c.fillRect(0, 0, W, H);
        c.restore();
      }
    }

    /* ---------------- background ---------------- */
    drawBackground(now) {
      const c = this.ctx, t = this.clock;
      const menu = this.state === 'menu';
      const p = this.player;
      const px = p ? p.x : 800, py = p ? p.y : 450;
      c.fillStyle = this.bgGrad;
      c.fillRect(0, 0, W, H);

      c.save();
      c.globalCompositeOperation = 'screen';
      const ox = -(((t * 2.4 + px * 0.018) % 1900) + 1900) % 1900;
      const oy = -70 + (py - 450) * 0.018;
      c.globalAlpha = menu ? 0.9 : 0.72;
      c.drawImage(this.nebA, ox, oy, 1900, 1040);
      c.drawImage(this.nebA, ox + 1900, oy, 1900, 1040);
      const ox2 = -(((t * 1.1 - px * 0.013) % 1900) + 1900) % 1900 - 260;
      const oy2 = -100 - (py - 450) * 0.012;
      c.globalAlpha = menu ? 0.8 : 0.6;
      c.drawImage(this.nebB, ox2, oy2, 1900, 1040);
      c.drawImage(this.nebB, ox2 + 1900, oy2, 1900, 1040);
      c.restore();

      this.drawStars(px, py, 0, 0);
      this.drawPlanet(menu, px, py);
      this.drawStars(px, py, 1, 2);

      c.save();
      c.globalCompositeOperation = 'lighter';
      c.lineCap = 'round';
      for (const s of this.shootingStars) {
        const a = clamp(s.life / s.maxLife, 0, 1);
        const n = Math.hypot(s.vx, s.vy) || 1;
        const ux = s.vx / n, uy = s.vy / n;
        const L = s.len * (0.4 + a * 0.8);
        const g = c.createLinearGradient(s.x, s.y, s.x - ux * L, s.y - uy * L);
        g.addColorStop(0, 'rgba(255,255,255,' + (0.95 * a) + ')');
        g.addColorStop(0.25, 'rgba(150,215,255,' + (0.55 * a) + ')');
        g.addColorStop(1, 'rgba(120,170,255,0)');
        c.strokeStyle = g;
        c.lineWidth = 1.6 + a * 0.8;
        c.beginPath();
        c.moveTo(s.x, s.y);
        c.lineTo(s.x - ux * L, s.y - uy * L);
        c.stroke();
        this._glowDraw(s.x, s.y, 7, '#c8ecff', 0.8 * a);
      }
      c.restore();
    }

    drawStars(px, py, fromLayer, toLayer) {
      const c = this.ctx, t = this.clock;
      const layers = [this.starsFar, this.starsMid, this.starsNear];
      const drifts = [3, 7, 13];
      const pars = [0.018, 0.035, 0.065];
      for (let li = fromLayer; li <= toLayer; li++) {
        const arr = layers[li];
        c.save();
        if (li === 2) c.globalCompositeOperation = 'lighter';
        for (const s of arr) {
          const x = ((s.x - t * drifts[li] - (px - 800) * pars[li]) % 1640 + 1640) % 1640 - 20;
          const y = ((s.y - (py - 450) * pars[li] * 0.6) % 940 + 940) % 940 - 20;
          const tw = 0.64 + 0.36 * Math.sin(t * s.tw + s.ph);
          const a = clamp(s.a * tw, 0, 1);
          if (li === 2 && s.big) {
            const col = s.hue < 0.52 ? '#a7d7ff' : (s.hue < 0.8 ? '#c7adff' : '#ffdcb4');
            this._glowDraw(x, y, s.s * 5.5, col, a * 0.55);
            c.fillStyle = 'rgba(255,255,255,' + a + ')';
            c.beginPath(); c.arc(x, y, s.s * 0.62, 0, TAU); c.fill();
          } else {
            const col = s.hue < 0.55 ? '184,220,255' : (s.hue < 0.82 ? '205,184,255' : '255,224,190');
            c.fillStyle = 'rgba(' + col + ',' + a + ')';
            c.beginPath(); c.arc(x, y, s.s * 0.62, 0, TAU); c.fill();
          }
        }
        c.restore();
      }
    }

    drawPlanet(isMenu, px, py) {
      const c = this.ctx;
      const size = isMenu ? 720 : 560;
      let cx = isMenu ? 1350 : 1415;
      let cy = isMenu ? 245 : 35;
      cx -= (px - 800) * (isMenu ? 0.002 : 0.012);
      cy -= (py - 450) * 0.01;
      c.save();
      c.globalAlpha = isMenu ? 1 : 0.54;
      c.drawImage(this.planet, cx - size / 2, cy - size / 2, size, size);
      c.restore();
    }

    /* ---------------- attract-mode hero scene ---------------- */
    drawMenuScene(now) {
      const c = this.ctx, t = this.clock;
      const w = this.weapon;
      const cx = 1032 + Math.sin(t * 0.34) * 22;
      const cy = 452 + Math.sin(t * 0.77) * 10;

      // holographic dais behind the ship
      c.save();
      c.translate(cx, cy + 18);
      c.globalCompositeOperation = 'lighter';
      c.strokeStyle = rgba(w.color, 0.2);
      c.lineWidth = 1.2;
      c.setLineDash([22, 14, 4, 14]);
      c.lineDashOffset = -t * 24;
      c.beginPath(); c.arc(0, 0, 188, 0, TAU); c.stroke();
      c.strokeStyle = rgba(w.color2, 0.16);
      c.setLineDash([3, 12]);
      c.lineDashOffset = t * 15;
      c.beginPath(); c.arc(0, 0, 158, 0, TAU); c.stroke();
      c.setLineDash([]);
      c.strokeStyle = rgba(w.color, 0.24);
      c.lineWidth = 1;
      for (let i = 0; i < 48; i++) {
        const a = i * TAU / 48;
        const long = i % 4 === 0;
        c.beginPath();
        c.moveTo(Math.cos(a) * 196, Math.sin(a) * 196);
        c.lineTo(Math.cos(a) * (long ? 216 : 206), Math.sin(a) * (long ? 216 : 206));
        c.stroke();
      }
      c.restore();

      // floating energy motes
      c.save();
      c.globalCompositeOperation = 'lighter';
      for (let i = 0; i < 30; i++) {
        const ang = i * 2.399 + t * 0.16 * (i % 3 ? 1 : -1);
        const rad = 74 + ((i * 37) % 148);
        const mx = cx + Math.cos(ang) * rad;
        const my = cy + Math.sin(ang) * rad * 0.55 + Math.sin(t * 0.8 + i) * 9;
        const al = 0.2 + 0.38 * (0.5 + 0.5 * Math.sin(t * 1.2 + i * 2.1));
        this._glowDraw(mx, my, 4 + (i % 3) * 2.4, i % 2 ? w.color : w.color2, al);
      }
      c.restore();

      // two holo drones orbiting the craft
      c.save();
      c.globalCompositeOperation = 'lighter';
      for (let j = 0; j < 2; j++) {
        const a = t * (j === 0 ? 0.45 : -0.3) + j * 2.4;
        const nx = cx + Math.cos(a) * (150 + j * 24);
        const ny = cy + Math.sin(a) * (150 + j * 24) * 0.5;
        this._glowDraw(nx, ny, 16, j ? w.color2 : w.color, 0.5);
        c.save();
        c.translate(nx, ny);
        c.rotate(a + Math.PI / 2);
        c.strokeStyle = rgba(j ? w.color2 : w.color, 0.9);
        c.lineWidth = 1.5;
        c.beginPath(); c.moveTo(8, 0); c.lineTo(0, -6); c.lineTo(-8, 0); c.lineTo(0, 6); c.closePath(); c.stroke();
        c.restore();
      }
      c.restore();

      // hero interceptor
      const fake = {
        x: cx, y: cy, angle: -0.075 + Math.sin(t * 0.46) * 0.035,
        thrust: 0.62 + Math.sin(t * 2.3) * 0.05, seed: 0, muzzleFlash: 0
      };
      this._drawShip(fake, 2.08, { color: w.color, color2: w.color2, menu: true });

      // holo target brackets
      c.save();
      c.translate(cx, cy);
      c.strokeStyle = rgba(w.color, 0.28);
      c.lineWidth = 1.2;
      for (let k = 0; k < 4; k++) {
        c.save();
        c.rotate(k * TAU / 4 + 0.78);
        c.beginPath();
        c.moveTo(232, -22); c.lineTo(232, -8); c.lineTo(246, -8);
        c.stroke();
        c.restore();
      }
      c.restore();

      // designation label
      c.save();
      c.textAlign = 'center';
      c.font = '600 13px Bahnschrift, "Segoe UI", sans-serif';
      c.fillStyle = 'rgba(184,220,250,.58)';
      c.fillText('NF-07  //  NIGHTFALCON', cx, cy + 112);
      c.fillStyle = rgba(w.color, 0.7);
      c.fillRect(cx - 116, cy + 124, 232, 1);
      c.fillRect(cx - 116, cy + 120, 1, 8);
      c.fillRect(cx + 115, cy + 120, 1, 8);
      c.font = '600 11px Bahnschrift, "Segoe UI", sans-serif';
      c.fillStyle = 'rgba(150,185,220,.45)';
      c.fillText('HOLO-LINK STABLE  ·  ' + w.en + ' ARMED', cx, cy + 142);
      c.restore();
    }

    /* ---------------- player ship ---------------- */
    _drawShip(p, scale, opts) {
      opts = opts || {};
      const c = this.ctx;
      const accent = opts.color || this.weapon.color || '#52e6ff';
      const accent2 = opts.color2 || this.weapon.color2 || '#9d7dff';
      c.save();
      c.translate(p.x, p.y);
      c.rotate(p.angle);
      c.scale(scale, scale);

      if (opts.ghost) {
        c.globalCompositeOperation = 'lighter';
        c.globalAlpha = opts.alpha || 0.3;
        c.fillStyle = accent;
        c.beginPath();
        c.moveTo(36, 0); c.lineTo(10, -12); c.lineTo(-14, -24); c.lineTo(-8, -6);
        c.lineTo(-30, -8); c.lineTo(-20, 0); c.lineTo(-30, 8); c.lineTo(-8, 6);
        c.lineTo(-14, 24); c.lineTo(10, 12); c.closePath();
        c.fill();
        c.strokeStyle = accent; c.lineWidth = 1.2; c.stroke();
        c.restore();
        return;
      }

      const thrust = opts.menu ? (p.thrust || 0.6) : clamp(p.thrust || 0, 0, 1);
      const flick = 0.84 + Math.sin(this.clock * 46 + (p.seed || 0)) * 0.1 + Math.random() * 0.08;
      const flame = 11 + thrust * 30 * flick;

      // engine exhaust
      c.save();
      c.globalCompositeOperation = 'lighter';
      for (const sy of [-10, 10]) {
        this._glowDraw(-35 - flame * 0.55, sy, 16 + flame * 0.42, accent2, 0.85);
        this._glowDraw(-34 - flame * 0.28, sy, 9 + flame * 0.26, accent, 0.95);
        const grd = c.createLinearGradient(-31, 0, -34 - flame * 1.32, 0);
        grd.addColorStop(0, 'rgba(255,255,255,.92)');
        grd.addColorStop(0.22, rgba(accent2, 0.88));
        grd.addColorStop(0.58, rgba(accent, 0.36));
        grd.addColorStop(1, rgba(accent, 0));
        c.fillStyle = grd;
        c.beginPath();
        c.moveTo(-31, sy - 4);
        c.quadraticCurveTo(-31 - flame * 0.7, sy - 2.5, -34 - flame * 1.2, sy);
        c.quadraticCurveTo(-31 - flame * 0.7, sy + 2.5, -31, sy + 4);
        c.closePath();
        c.fill();
      }
      c.restore();

      // rear fins & nacelles
      for (const sign of [-1, 1]) {
        c.fillStyle = '#111a34';
        c.strokeStyle = 'rgba(160,205,255,.36)';
        c.lineWidth = 0.8;
        c.beginPath();
        c.moveTo(-8, sign * 7); c.lineTo(-22, sign * 26); c.lineTo(-36, sign * 24);
        c.lineTo(-28, sign * 10); c.lineTo(-12, sign * 6); c.closePath();
        c.fill(); c.stroke();

        c.fillStyle = '#0d1429';
        c.beginPath();
        c.moveTo(-8, sign * 9); c.lineTo(-31, sign * 9); c.lineTo(-35, sign * 6);
        c.lineTo(-35, sign * 14); c.lineTo(-29, sign * 16); c.lineTo(-8, sign * 13); c.closePath();
        c.fill(); c.stroke();
        c.fillStyle = rgba(accent, 0.92);
        c.fillRect(-34.5, sign * 11 - 1.2, 2.5, 2.4);
        c.strokeStyle = rgba(accent, 0.9);
        c.lineWidth = 1.5;
        c.lineCap = 'round';
        c.beginPath();
        c.moveTo(-10, sign * 8.5); c.lineTo(-21, sign * 21); c.lineTo(-31, sign * 22.5);
        c.stroke();
        c.strokeStyle = rgba(accent2, 0.65);
        c.lineWidth = 1;
        c.beginPath();
        c.moveTo(-4, sign * 9.5); c.lineTo(-12, sign * 17);
        c.stroke();
      }

      // fuselage
      const grad = c.createLinearGradient(0, -22, 0, 22);
      grad.addColorStop(0, '#43598a');
      grad.addColorStop(0.36, '#263860');
      grad.addColorStop(0.5, '#121b37');
      grad.addColorStop(0.66, '#1d2c51');
      grad.addColorStop(1, '#344777');
      c.fillStyle = grad;
      c.strokeStyle = 'rgba(185,225,255,.62)';
      c.lineWidth = 1;
      c.beginPath();
      c.moveTo(42, 0); c.lineTo(25, -5.5); c.lineTo(9, -10.5); c.lineTo(-8, -10);
      c.lineTo(-25, -12); c.lineTo(-36, -7); c.lineTo(-27, -2.5); c.lineTo(-35, 0);
      c.lineTo(-27, 2.5); c.lineTo(-36, 7); c.lineTo(-25, 12); c.lineTo(-8, 10);
      c.lineTo(9, 10.5); c.lineTo(25, 5.5); c.closePath();
      c.fill(); c.stroke();

      c.strokeStyle = 'rgba(220,240,255,.45)';
      c.lineWidth = 0.8;
      c.beginPath();
      c.moveTo(34, -1.5); c.lineTo(14, -4);
      c.moveTo(34, 1.5); c.lineTo(14, 4);
      c.stroke();
      c.strokeStyle = 'rgba(10,18,38,.6)';
      c.beginPath();
      c.moveTo(-12, -9); c.lineTo(-12, 9);
      c.moveTo(4, -9); c.lineTo(2, -3);
      c.moveTo(4, 9); c.lineTo(2, 3);
      c.stroke();

      // canopy
      const cg = c.createLinearGradient(0, -6, 0, 6);
      cg.addColorStop(0, '#e8fcff');
      cg.addColorStop(0.32, accent);
      cg.addColorStop(0.72, '#2869c8');
      cg.addColorStop(1, '#0b1b46');
      c.fillStyle = cg;
      c.strokeStyle = 'rgba(255,255,255,.8)';
      c.lineWidth = 0.9;
      c.beginPath();
      c.moveTo(31, 0);
      c.bezierCurveTo(24, -5.5, 11, -6, 2, 0);
      c.bezierCurveTo(11, 6, 24, 5.5, 31, 0);
      c.closePath();
      c.fill(); c.stroke();
      c.strokeStyle = 'rgba(255,255,255,.7)';
      c.lineWidth = 0.8;
      c.beginPath();
      c.moveTo(13, -3);
      c.quadraticCurveTo(19, -4.2, 23, -2.2);
      c.stroke();

      // nose gun & reactor
      c.fillStyle = '#0a1126';
      c.beginPath(); c.moveTo(42, 0); c.lineTo(36, -1.7); c.lineTo(36, 1.7); c.closePath(); c.fill();
      c.fillStyle = '#0c1630';
      c.beginPath(); c.arc(2, 0, 4.4, 0, TAU); c.fill();
      c.strokeStyle = rgba(accent, 0.9);
      c.lineWidth = 1;
      c.beginPath(); c.arc(2, 0, 4.4, 0, TAU); c.stroke();

      c.save();
      c.globalCompositeOperation = 'lighter';
      for (const sign of [-1, 1]) this._glowDraw(-31, sign * 23, 4.6, accent, 0.9);
      this._glowDraw(2, 0, 6 + (p.muzzleFlash > 0 ? 7 : 0), accent, 0.9);
      if (p.muzzleFlash > 0 && !opts.menu) {
        const a = clamp(p.muzzleFlash / 0.07, 0, 1);
        this._glowDraw(46 + Math.random() * 5, 0, 14 * a + 6, accent, 0.9 * a);
        this._glowDraw(45, 0, 7, '#ffffff', 0.9 * a);
      }
      c.restore();
      c.restore();
    }

    _drawShield(p) {
      if (p.maxShield <= 0) return;
      const ratio = clamp(p.shield / p.maxShield, 0, 1);
      if (ratio <= 0.001 && p.shieldBreakFx <= 0) return;
      const c = this.ctx;
      const r = 43 + (p.shieldBreakFx > 0 ? (1 - p.shieldBreakFx / 0.35) * 7 : 0);
      c.save();
      c.translate(p.x, p.y);
      c.globalCompositeOperation = 'lighter';
      const alpha = 0.2 + ratio * 0.22 + (p.shieldBreakFx > 0 ? p.shieldBreakFx * 0.9 : 0);
      const grd = c.createRadialGradient(0, 0, r * 0.5, 0, 0, r);
      grd.addColorStop(0, 'rgba(90,200,255,0)');
      grd.addColorStop(0.8, 'rgba(90,200,255,' + (0.1 * ratio) + ')');
      grd.addColorStop(1, 'rgba(130,230,255,' + alpha + ')');
      c.fillStyle = grd;
      c.beginPath(); c.arc(0, 0, r, 0, TAU); c.fill();
      c.strokeStyle = 'rgba(150,235,255,' + clamp(alpha + 0.16, 0, 1) + ')';
      c.lineWidth = 1.6;
      c.setLineDash([18, 10, 4, 10]);
      c.lineDashOffset = -this.clock * 40;
      c.beginPath(); c.arc(0, 0, r, 0, TAU); c.stroke();
      c.setLineDash([]);
      c.strokeStyle = 'rgba(180,240,255,' + (alpha * 0.55) + ')';
      c.lineWidth = 1;
      for (let k = 0; k < 3; k++) {
        const a = this.clock * 0.5 + k * TAU / 3;
        c.beginPath(); c.arc(0, 0, r - 5, a, a + 0.55); c.stroke();
      }
      c.restore();
    }

    drawPlayer(now) {
      const p = this.player;
      if (!p || !p.alive) return;
      const c = this.ctx;
      if (p.ghosts.length) {
        for (const g of p.ghosts) {
          const a = g.life / g.maxLife;
          this._drawShip({ x: g.x, y: g.y, angle: g.angle }, 0.96, { ghost: true, alpha: 0.26 * a, color: this.weapon.color });
        }
      }
      this._drawShield(p);
      c.save();
      if (p.hurtInvuln > 0 && p.invuln > 0) {
        c.globalAlpha = 0.56 + 0.44 * (0.5 + 0.5 * Math.sin(this.clock * 42));
      }
      this._drawShip(p, 0.96);
      c.restore();
      if (p.hitFlash > 0) {
        const a = clamp(p.hitFlash / 0.22, 0, 1);
        c.save();
        c.globalCompositeOperation = 'lighter';
        this._glowDraw(p.x, p.y, 46, '#ff6b6b', 0.62 * a);
        c.restore();
      }
      if (p.hull / p.maxHull < 0.35) {
        c.save();
        c.globalCompositeOperation = 'lighter';
        this._glowDraw(p.x, p.y, 50 + Math.sin(this.clock * 6) * 6, '#ff5a5a', 0.12 + 0.05 * Math.sin(this.clock * 7));
        c.restore();
      }
    }

    drawDrones(now) {
      if (!this.drones.length) return;
      const c = this.ctx;
      const ang = this.player ? this.player.angle : 0;
      c.save();
      c.globalCompositeOperation = 'lighter';
      for (const d of this.drones) this._glowDraw(d.x, d.y, 16, '#8ef1ff', 0.55);
      c.restore();
      for (const d of this.drones) {
        c.save();
        c.translate(d.x, d.y);
        c.rotate(ang + Math.sin(this.clock * 3 + d.i) * 0.12);
        c.fillStyle = '#e8fbff';
        c.strokeStyle = '#58dff5';
        c.lineWidth = 1.1;
        c.beginPath();
        c.moveTo(10, 0); c.lineTo(2, -6); c.lineTo(-8, -5); c.lineTo(-5, 0);
        c.lineTo(-8, 5); c.lineTo(2, 6); c.closePath();
        c.fill(); c.stroke();
        c.fillStyle = '#2f7fa8';
        c.beginPath(); c.ellipse(1, 0, 3.6, 2.2, 0, 0, TAU); c.fill();
        c.fillStyle = rgba(this.weapon.color, 0.9);
        c.beginPath(); c.arc(-7, 0, 1.3, 0, TAU); c.fill();
        c.restore();
      }
    }

    /* ---------------- enemies ---------------- */
    drawEnemies(now) {
      for (const e of this.enemies) {
        if (!e || e.dead) continue;
        if (e.isBoss) this._drawBoss(e, now);
        else this._drawEnemy(e, now);
      }
    }

    _drawEnemy(e, now) {
      const c = this.ctx;
      const t = this.clock;

      // sniper aim sight
      if (e.type === 'sniper' && e.state === 'aim') {
        const prog = clamp(1 - e.aimT / e.aimDur, 0, 1);
        const ex = e.x + Math.cos(e.aimAngle) * e.r * 0.6;
        const ey = e.y + Math.sin(e.aimAngle) * e.r * 0.6;
        const L = 1400;
        c.save();
        c.globalCompositeOperation = 'lighter';
        const g = c.createLinearGradient(ex, ey, ex + Math.cos(e.aimAngle) * L, ey + Math.sin(e.aimAngle) * L);
        g.addColorStop(0, 'rgba(255,80,115,' + (0.3 + 0.55 * prog) + ')');
        g.addColorStop(0.7, 'rgba(255,60,100,' + (0.12 + 0.2 * prog) + ')');
        g.addColorStop(1, 'rgba(255,60,100,0)');
        c.strokeStyle = g;
        c.lineWidth = 1.2 + 1.8 * prog;
        c.setLineDash([12, 10]);
        c.lineDashOffset = -t * 160;
        c.beginPath(); c.moveTo(ex, ey); c.lineTo(ex + Math.cos(e.aimAngle) * L, ey + Math.sin(e.aimAngle) * L); c.stroke();
        c.setLineDash([]);
        this._glowDraw(ex, ey, 8 + 6 * prog, '#ff4d6d', 0.75);
        c.restore();
      }
      // spinner dash wind-up line
      if (e.type === 'spinner' && e.state === 'wind') {
        const prog = clamp(1 - e.stateT / 0.55, 0, 1);
        c.save();
        c.globalCompositeOperation = 'lighter';
        c.strokeStyle = 'rgba(210,255,110,' + (0.2 + 0.5 * prog) + ')';
        c.lineWidth = 1.6;
        c.setLineDash([8, 9]);
        c.lineDashOffset = -t * 120;
        c.beginPath(); c.moveTo(e.x, e.y); c.lineTo(e.x + Math.cos(e.angle) * 520, e.y + Math.sin(e.angle) * 520); c.stroke();
        c.restore();
      }
      // bomber fuse warning
      if (e.type === 'bomber' && e.state === 'arm') {
        const prog = clamp(1 - e.stateT / 0.8, 0, 1);
        const R = 135 * (e.elite ? 1.2 : 1);
        c.save();
        c.translate(e.x, e.y);
        c.globalCompositeOperation = 'lighter';
        c.fillStyle = rgba('#ff5a45', 0.06 + 0.15 * prog);
        c.beginPath(); c.arc(0, 0, R, 0, TAU); c.fill();
        c.strokeStyle = rgba('#ff8a5a', 0.3 + 0.55 * prog);
        c.lineWidth = 2.4;
        c.setLineDash([12, 9]);
        c.lineDashOffset = t * 70;
        c.beginPath(); c.arc(0, 0, R, 0, TAU); c.stroke();
        c.setLineDash([]);
        c.restore();
      }
      // elite halo
      if (e.elite) {
        c.save();
        c.globalCompositeOperation = 'lighter';
        this._glowDraw(e.x, e.y, e.r * 2.1, '#ffd166', 0.18 + 0.07 * Math.sin(t * 4 + e.seed));
        c.translate(e.x, e.y);
        c.rotate(t * 0.7);
        c.strokeStyle = 'rgba(255,209,102,.62)';
        c.lineWidth = 1.8;
        c.setLineDash([10, 8]);
        c.beginPath(); c.arc(0, 0, e.r + 9, 0, TAU); c.stroke();
        c.setLineDash([]);
        c.fillStyle = 'rgba(255,231,168,.9)';
        for (let k = 0; k < 4; k++) {
          c.save(); c.rotate(k * TAU / 4);
          c.beginPath(); c.moveTo(e.r + 14, 0); c.lineTo(e.r + 19, -3.5); c.lineTo(e.r + 24, 0); c.lineTo(e.r + 19, 3.5); c.closePath(); c.fill();
          c.restore();
        }
        c.restore();
      }

      c.save();
      c.translate(e.x, e.y);
      let sc = e.r / e.baseR;
      if (e.spawnT > 0) {
        const ap = clamp(1 - e.spawnT / 0.42, 0, 1);
        sc *= 1 - Math.pow(1 - ap, 3);
        c.globalAlpha = clamp(ap * 1.4 + 0.1, 0, 1);
      }
      c.rotate(e.angle);
      c.save();
      c.scale(sc, sc);
      this._enemyArt(c, e);
      c.restore();
      if (e.flash > 0) {
        c.save();
        c.globalCompositeOperation = 'lighter';
        this._glowDraw(0, 0, e.r * 1.6, '#ffffff', Math.min(0.9, e.flash * 7));
        c.restore();
      }
      c.restore();

      if (e.elite) {
        c.save();
        c.textAlign = 'center';
        c.font = '700 12px Bahnschrift, "Microsoft YaHei", sans-serif';
        c.lineWidth = 3;
        c.strokeStyle = 'rgba(4,6,14,.82)';
        c.fillStyle = '#ffe1a0';
        c.strokeText(e.eliteName, e.x, e.y - e.r - 18);
        c.fillText(e.eliteName, e.x, e.y - e.r - 18);
        c.restore();
      }
    }

    _enemyArt(c, e) {
      switch (e.type) {
        case 'scout': {
          const ef = 0.65 + 0.35 * Math.sin(e.age * 18 + e.seed);
          c.save(); c.globalCompositeOperation = 'lighter'; this._glowDraw(-15, 0, 10, e.color, 0.45 + 0.25 * ef); c.restore();
          const wf = 2.5 + Math.sin(e.age * 22 + e.seed) * 1.2;
          c.fillStyle = '#1a1234';
          c.strokeStyle = rgba(e.accent, 0.55);
          c.lineWidth = 0.8;
          for (const sign of [-1, 1]) {
            c.beginPath();
            c.moveTo(6, sign * 5); c.lineTo(-2, sign * (9 + wf)); c.lineTo(-13, sign * 7); c.lineTo(-6, sign * 2);
            c.closePath(); c.fill(); c.stroke();
          }
          c.strokeStyle = rgba(e.accent, 0.8);
          c.lineWidth = 1.2;
          c.beginPath();
          c.moveTo(13, -4); c.lineTo(22, -8);
          c.moveTo(13, 4); c.lineTo(22, 8);
          c.stroke();
          const g = c.createLinearGradient(-14, -8, 14, 8);
          g.addColorStop(0, '#4d2e77'); g.addColorStop(0.5, '#261b4b'); g.addColorStop(1, '#120b24');
          c.fillStyle = g;
          c.strokeStyle = e.accent;
          c.lineWidth = 1.1;
          c.beginPath();
          c.moveTo(20, 0); c.lineTo(6, -6); c.lineTo(-8, -11); c.lineTo(-4, -4);
          c.lineTo(-15, -2); c.lineTo(-15, 2); c.lineTo(-4, 4); c.lineTo(-8, 11);
          c.lineTo(6, 6); c.closePath();
          c.fill(); c.stroke();
          c.strokeStyle = rgba(e.color, 0.6);
          c.lineWidth = 0.9;
          c.beginPath();
          c.moveTo(2, -5); c.lineTo(-5, -7);
          c.moveTo(2, 5); c.lineTo(-5, 7);
          c.stroke();
          c.save(); c.globalCompositeOperation = 'lighter'; this._glowDraw(8, 0, 5.5, e.color, 0.95); c.restore();
          c.fillStyle = '#ffffff';
          c.beginPath(); c.arc(8, 0, 1.7, 0, TAU); c.fill();
          break;
        }
        case 'gunner': {
          const aimGlow = (e.aimT > 0 || e.burstLeft > 0) ? 1 : 0.25;
          c.save(); c.globalCompositeOperation = 'lighter';
          this._glowDraw(-12, 0, 13, e.color, 0.4);
          for (const sy of [-15, 15]) this._glowDraw(19, sy, 5 + 3 * aimGlow, '#ffd27a', 0.22 + 0.6 * aimGlow);
          c.restore();
          for (const sy of [-15, 15]) {
            c.fillStyle = '#2a1b1c';
            c.strokeStyle = 'rgba(255,180,110,.55)';
            c.lineWidth = 0.9;
            c.beginPath(); c.rect(-6, sy - 2.1, 23, 4.2); c.fill(); c.stroke();
            c.fillStyle = '#ffd27a';
            c.fillRect(15, sy - 1, 2.8, 2);
          }
          const g = c.createLinearGradient(-15, -15, 12, 15);
          g.addColorStop(0, '#734534'); g.addColorStop(0.45, '#3b2335'); g.addColorStop(1, '#190f22');
          c.fillStyle = g;
          c.strokeStyle = e.accent;
          c.lineWidth = 1.3;
          c.beginPath();
          c.moveTo(21, 0); c.lineTo(8, -11); c.lineTo(-11, -16); c.lineTo(-19, -8);
          c.lineTo(-13, 0); c.lineTo(-19, 8); c.lineTo(-11, 16); c.lineTo(8, 11); c.closePath();
          c.fill(); c.stroke();
          c.strokeStyle = rgba(e.color, 0.55);
          c.lineWidth = 1;
          c.beginPath();
          c.moveTo(7, -10); c.lineTo(-2, -7); c.lineTo(-2, 7); c.lineTo(7, 10);
          c.moveTo(-11, -15); c.lineTo(-7, -5);
          c.moveTo(-11, 15); c.lineTo(-7, 5);
          c.stroke();
          const cg = c.createRadialGradient(0, -1, 1, 0, 0, 7);
          cg.addColorStop(0, '#fff7df'); cg.addColorStop(0.35, '#ffd27a'); cg.addColorStop(0.7, '#ff7a35'); cg.addColorStop(1, 'rgba(80,25,10,0)');
          c.fillStyle = cg;
          c.beginPath(); c.arc(0, 0, 7, 0, TAU); c.fill();
          c.strokeStyle = rgba(e.color, 0.8);
          c.lineWidth = 1;
          c.beginPath(); c.arc(0, 0, 8.5, 0.3, 2.7); c.stroke();
          c.fillStyle = '#1a0d15'; c.beginPath(); c.arc(12, 0, 2.4, 0, TAU); c.fill();
          c.fillStyle = e.accent; c.beginPath(); c.arc(12, 0, 1.1, 0, TAU); c.fill();
          break;
        }
        case 'weaver': {
          c.save(); c.globalCompositeOperation = 'lighter'; this._glowDraw(0, 0, 28, e.color, 0.25); c.restore();
          c.save();
          c.rotate(e.age * 0.55);
          for (let k = 0; k < 4; k++) {
            c.save();
            c.rotate(k * TAU / 4);
            const pg = c.createLinearGradient(8, 0, 27, 0);
            pg.addColorStop(0, '#35205f'); pg.addColorStop(0.65, '#8244d8'); pg.addColorStop(1, '#dca4ff');
            c.fillStyle = pg;
            c.strokeStyle = rgba(e.accent, 0.75);
            c.lineWidth = 1;
            c.beginPath();
            c.moveTo(7, -3); c.quadraticCurveTo(17, -14, 27, -4); c.quadraticCurveTo(30, 0, 27, 4);
            c.quadraticCurveTo(17, 14, 7, 3); c.closePath();
            c.fill(); c.stroke();
            c.strokeStyle = rgba(e.color, 0.6); c.lineWidth = 0.8;
            c.beginPath(); c.moveTo(10, 0); c.lineTo(24, 0); c.stroke();
            c.save(); c.globalCompositeOperation = 'lighter'; this._glowDraw(26, 0, 4, e.accent, 0.8); c.restore();
            c.restore();
          }
          c.restore();
          c.save();
          c.rotate(-e.age * 0.8);
          c.strokeStyle = rgba(e.accent, 0.55);
          c.lineWidth = 1.2;
          c.setLineDash([7, 5]);
          c.beginPath(); c.arc(0, 0, 13, 0, TAU); c.stroke();
          c.restore();
          const cg = c.createRadialGradient(-2, -2, 1, 0, 0, 10);
          cg.addColorStop(0, '#f5e8ff'); cg.addColorStop(0.35, '#bb7cff'); cg.addColorStop(0.75, '#5a2aa8'); cg.addColorStop(1, '#1d0d3f');
          c.fillStyle = cg;
          c.beginPath(); c.arc(0, 0, 10, 0, TAU); c.fill();
          c.strokeStyle = e.accent; c.lineWidth = 1.2; c.stroke();
          c.fillStyle = '#160a2e'; c.beginPath(); c.ellipse(4, 0, 4.6, 2.4, 0, 0, TAU); c.fill();
          c.fillStyle = '#ffffff'; c.beginPath(); c.ellipse(5, 0, 1.4, 1.7, 0, 0, TAU); c.fill();
          break;
        }
        case 'bomber': {
          const armed = e.state === 'arm';
          const pulse = 0.5 + 0.5 * Math.sin(e.age * (armed ? 26 : 6) + e.seed);
          c.save(); c.globalCompositeOperation = 'lighter'; this._glowDraw(0, 0, 26 + 7 * pulse, e.color, 0.25 + 0.25 * pulse); c.restore();
          for (let k = 0; k < 8; k++) {
            c.save();
            c.rotate(k * TAU / 8 + (k % 2) * 0.18);
            c.fillStyle = k % 2 ? '#5c1d24' : '#401720';
            c.strokeStyle = rgba(e.accent, 0.55);
            c.lineWidth = 0.9;
            c.beginPath(); c.moveTo(13, -4.2); c.lineTo(25, 0); c.lineTo(13, 4.2); c.lineTo(16, 0); c.closePath();
            c.fill(); c.stroke();
            c.restore();
          }
          const g = c.createRadialGradient(-5, -6, 2, 0, 0, 18);
          g.addColorStop(0, '#8a3a3f'); g.addColorStop(0.5, '#3f1726'); g.addColorStop(1, '#170a16');
          c.fillStyle = g;
          c.beginPath(); c.arc(0, 0, 16, 0, TAU); c.fill();
          c.strokeStyle = e.accent; c.lineWidth = 1.4; c.stroke();
          c.strokeStyle = rgba(e.color, 0.55); c.lineWidth = 1;
          for (let k = 0; k < 4; k++) {
            c.beginPath(); c.arc(0, 0, 11.5, k * TAU / 4 + 0.2, k * TAU / 4 + 0.95); c.stroke();
          }
          const cg = c.createRadialGradient(0, 0, 0.5, 0, 0, 8);
          cg.addColorStop(0, '#fff7df');
          cg.addColorStop(0.35, armed ? '#ffe07a' : '#ffb454');
          cg.addColorStop(0.7, e.color);
          cg.addColorStop(1, rgba(e.color, 0));
          c.fillStyle = cg;
          c.beginPath(); c.arc(0, 0, 7 + 2.5 * pulse, 0, TAU); c.fill();
          c.fillStyle = '#ffe9c2'; c.beginPath(); c.arc(0, 0, 2.6 + 1.2 * pulse, 0, TAU); c.fill();
          break;
        }
        case 'spinner': {
          c.save(); c.globalCompositeOperation = 'lighter';
          this._glowDraw(0, 0, 22, e.color, 0.2 + 0.2 * (e.state === 'dash' ? 1 : 0.4));
          c.restore();
          for (let k = 0; k < 3; k++) {
            c.save();
            c.rotate(k * TAU / 3);
            const g = c.createLinearGradient(4, 0, 27, 0);
            g.addColorStop(0, '#3e5a25'); g.addColorStop(0.65, '#9ad33c'); g.addColorStop(1, '#e8ffb5');
            c.fillStyle = g;
            c.strokeStyle = rgba(e.accent, 0.7);
            c.lineWidth = 1;
            c.beginPath();
            c.moveTo(5, -5); c.quadraticCurveTo(18, -18, 27, -7); c.quadraticCurveTo(24, -2, 22, 4);
            c.quadraticCurveTo(14, -3, 6, 2); c.closePath();
            c.fill(); c.stroke();
            c.restore();
          }
          c.strokeStyle = rgba(e.color, 0.7);
          c.lineWidth = 1.4;
          c.setLineDash([6, 5]);
          c.beginPath(); c.arc(0, 0, 12, 0, TAU); c.stroke();
          c.setLineDash([]);
          const cg = c.createRadialGradient(0, 0, 0.5, 0, 0, 8);
          cg.addColorStop(0, '#ffffff'); cg.addColorStop(0.4, '#d8ff8a'); cg.addColorStop(1, '#5f9c22');
          c.fillStyle = cg;
          c.beginPath(); c.arc(0, 0, 7, 0, TAU); c.fill();
          c.strokeStyle = e.accent; c.lineWidth = 1; c.stroke();
          break;
        }
        case 'tank': {
          c.save(); c.globalCompositeOperation = 'lighter'; this._glowDraw(-34, 0, 22, e.color, 0.3); c.restore();
          c.fillStyle = '#20143c';
          c.strokeStyle = 'rgba(160,110,255,.55)';
          c.lineWidth = 1.1;
          c.beginPath();
          c.moveTo(-31, -25); c.lineTo(-40, -11); c.lineTo(-40, 11); c.lineTo(-31, 25);
          c.lineTo(-24, 23); c.lineTo(-24, -23); c.closePath();
          c.fill(); c.stroke();
          for (const sign of [-1, 1]) {
            c.fillStyle = '#2a1a4f';
            c.strokeStyle = rgba(e.accent, 0.55);
            c.beginPath();
            c.moveTo(24, sign * 13); c.lineTo(26, sign * 33); c.lineTo(-8, sign * 38);
            c.lineTo(-16, sign * 25); c.lineTo(-6, sign * 19); c.closePath();
            c.fill(); c.stroke();
            c.fillStyle = '#3b2666';
            c.beginPath(); c.arc(-4, sign * 30, 7.5, 0, TAU); c.fill();
            c.strokeStyle = rgba(e.color, 0.75); c.stroke();
            c.fillStyle = '#120a24';
            c.fillRect(-5, sign * 30 - 2.2, 19, 4.4);
            c.strokeStyle = rgba(e.accent, 0.6);
            c.strokeRect(-5, sign * 30 - 2.2, 19, 4.4);
            c.fillStyle = rgba(e.color, 0.9);
            c.fillRect(11, sign * 30 - 1.4, 3.2, 2.8);
          }
          const g = c.createLinearGradient(-30, -30, 28, 30);
          g.addColorStop(0, '#51338a'); g.addColorStop(0.35, '#2e1d5a'); g.addColorStop(0.7, '#1a103b'); g.addColorStop(1, '#3c226d');
          c.fillStyle = g;
          c.strokeStyle = e.accent;
          c.lineWidth = 1.6;
          c.beginPath();
          c.moveTo(36, 0); c.lineTo(24, -20); c.lineTo(2, -29); c.lineTo(-28, -22);
          c.lineTo(-37, 0); c.lineTo(-28, 22); c.lineTo(2, 29); c.lineTo(24, 20); c.closePath();
          c.fill(); c.stroke();
          c.strokeStyle = rgba(e.color, 0.55);
          c.lineWidth = 1.1;
          c.beginPath();
          c.moveTo(22, -17); c.lineTo(6, -10); c.lineTo(6, 10); c.lineTo(22, 17);
          c.moveTo(-24, -19); c.lineTo(-12, -8); c.lineTo(-12, 8); c.lineTo(-24, 19);
          c.stroke();
          c.fillStyle = rgba(e.accent, 0.55);
          for (const pt of [[14, -15], [14, 15], [18, -11], [18, 11], [-19, -16], [-19, 16], [-6, -21], [-6, 21]]) {
            c.beginPath(); c.arc(pt[0], pt[1], 1.3, 0, TAU); c.fill();
          }
          c.fillStyle = '#0f0822';
          c.beginPath(); c.arc(4, 0, 12, 0, TAU); c.fill();
          c.strokeStyle = rgba(e.color, 0.8); c.lineWidth = 1.5; c.stroke();
          c.save();
          c.rotate(e.age * 1.2);
          c.strokeStyle = e.accent; c.lineWidth = 1.4; c.setLineDash([7, 6]);
          c.beginPath(); c.arc(4, 0, 15, 0, TAU); c.stroke();
          c.restore();
          c.fillStyle = '#18102e';
          c.strokeStyle = rgba(e.accent, 0.65);
          c.beginPath();
          c.moveTo(10, -5); c.lineTo(36, -3.2); c.lineTo(36, 3.2); c.lineTo(10, 5); c.closePath();
          c.fill(); c.stroke();
          const fglow = clamp(1 - e.fireTimer * 1.2, 0, 1);
          c.save(); c.globalCompositeOperation = 'lighter';
          this._glowDraw(35, 0, 7 + 5 * fglow, e.color, 0.5 + 0.5 * fglow);
          c.restore();
          const cg = c.createRadialGradient(4, -1, 0.5, 4, 0, 8);
          cg.addColorStop(0, '#ffffff'); cg.addColorStop(0.3, e.accent); cg.addColorStop(0.7, e.color); cg.addColorStop(1, rgba(e.color, 0));
          c.fillStyle = cg;
          c.beginPath(); c.arc(4, 0, 8, 0, TAU); c.fill();
          break;
        }
        case 'sniper': {
          c.save(); c.globalCompositeOperation = 'lighter';
          this._glowDraw(-14, 0, 11, e.color, 0.45);
          this._glowDraw(34, 0, 7, '#ff4d6d', 0.25 + 0.45 * (e.state === 'aim' ? 1 : 0));
          c.restore();
          c.strokeStyle = 'rgba(255,120,145,.75)';
          c.lineWidth = 2;
          c.beginPath();
          c.moveTo(9, -4); c.lineTo(44, -4);
          c.moveTo(9, 4); c.lineTo(44, 4);
          c.stroke();
          c.strokeStyle = 'rgba(255,220,230,.55)';
          c.lineWidth = 0.8;
          c.beginPath(); c.moveTo(12, 0); c.lineTo(46, 0); c.stroke();
          c.fillStyle = '#1a0c1a';
          c.fillRect(42, -5, 4, 10);
          const g = c.createLinearGradient(-20, -12, 16, 12);
          g.addColorStop(0, '#732b47'); g.addColorStop(0.45, '#3a142c'); g.addColorStop(1, '#160a19');
          c.fillStyle = g;
          c.strokeStyle = e.accent;
          c.lineWidth = 1.2;
          c.beginPath();
          c.moveTo(17, 0); c.lineTo(5, -8); c.lineTo(-13, -12); c.lineTo(-22, -6);
          c.lineTo(-14, 0); c.lineTo(-22, 6); c.lineTo(-13, 12); c.lineTo(5, 8); c.closePath();
          c.fill(); c.stroke();
          c.fillStyle = rgba(e.color, 0.45);
          c.beginPath();
          c.moveTo(-12, -9); c.lineTo(-21, -17); c.lineTo(-15, -7); c.closePath();
          c.moveTo(-12, 9); c.lineTo(-21, 17); c.lineTo(-15, 7); c.closePath();
          c.fill();
          c.fillStyle = '#120812';
          c.beginPath(); c.arc(1, 0, 5.6, 0, TAU); c.fill();
          c.strokeStyle = rgba(e.color, 0.85); c.lineWidth = 1.3; c.stroke();
          c.save(); c.globalCompositeOperation = 'lighter'; this._glowDraw(1, 0, 5.5, '#ff4d6d', 0.9); c.restore();
          c.fillStyle = '#ffffff'; c.beginPath(); c.arc(1, 0, 1.6, 0, TAU); c.fill();
          c.strokeStyle = rgba(e.accent, 0.6); c.lineWidth = 1;
          c.beginPath();
          c.moveTo(-8, -9); c.lineTo(-1, -6);
          c.moveTo(-8, 9); c.lineTo(-1, 6);
          c.stroke();
          break;
        }
      }
    }

    /* ---------------- bosses ---------------- */
    _drawBoss(e, now) {
      const c = this.ctx, t = e.age;
      c.save();
      c.translate(e.x, e.y);
      let sc = 1;
      if (e.spawnT > 0) {
        const ap = clamp(1 - e.spawnT / 0.95, 0, 1);
        sc = 1 - Math.pow(1 - ap, 3);
        c.globalAlpha = clamp(ap * 1.5, 0.05, 1);
      }
      c.save();
      c.scale(sc, sc);
      c.save();
      c.globalCompositeOperation = 'lighter';
      this._glowDraw(0, 0, e.r * 1.95 + Math.sin(t * 2) * 10, e.glow, 0.2 + 0.07 * Math.sin(t * 1.6));
      c.restore();
      if (e.kind === 'prism') this._drawPrismBoss(c, e, t);
      else if (e.kind === 'leviathan') this._drawLeviathanBoss(c, e, t);
      else this._drawSovereignBoss(c, e, t);
      if (e.flash > 0) {
        c.save();
        c.globalCompositeOperation = 'lighter';
        this._glowDraw(0, 0, e.r * 1.55, '#ffffff', Math.min(0.82, e.flash * 6));
        c.restore();
      }
      if (e.transitionT > 0) {
        const prog = 1 - e.transitionT / e.transitionDur;
        c.save();
        c.globalCompositeOperation = 'lighter';
        c.strokeStyle = rgba(e.accent, 0.62 * (1 - prog * 0.45));
        c.lineWidth = 3;
        c.setLineDash([18, 10]);
        c.lineDashOffset = -t * 90;
        c.beginPath(); c.arc(0, 0, e.r + 28 + Math.sin(prog * Math.PI) * 16, 0, TAU); c.stroke();
        c.setLineDash([]);
        c.restore();
      }
      c.restore();
      c.restore();
    }

    _drawPrismBoss(c, e, t) {
      const u = e.r / 88;
      c.save();
      c.scale(u, u);
      c.save();
      c.globalCompositeOperation = 'lighter';
      c.rotate(t * 0.26);
      c.strokeStyle = rgba(e.accent, 0.42);
      c.lineWidth = 2;
      c.setLineDash([36, 22, 8, 22]);
      c.beginPath(); c.arc(0, 0, 128, 0, TAU); c.stroke();
      c.rotate(-t * 0.56);
      c.strokeStyle = rgba(e.color, 0.42);
      c.lineWidth = 1.5;
      c.setLineDash([14, 14]);
      c.beginPath(); c.arc(0, 0, 105, 0, TAU); c.stroke();
      c.restore();
      for (let k = 0; k < 3; k++) {
        const a = t * 0.5 + k * TAU / 3;
        const px = Math.cos(a) * 136, py = Math.sin(a) * 136;
        c.save();
        c.translate(px, py);
        c.rotate(a + Math.PI / 2);
        c.globalCompositeOperation = 'lighter';
        this._glowDraw(0, 0, 18, e.color, 0.55);
        c.globalCompositeOperation = 'source-over';
        c.fillStyle = '#ffd58a';
        c.strokeStyle = e.color;
        c.lineWidth = 1.3;
        c.beginPath(); c.moveTo(0, -15); c.lineTo(8, 0); c.lineTo(0, 15); c.lineTo(-8, 0); c.closePath(); c.fill(); c.stroke();
        c.restore();
      }
      for (const sign of [-1, 1]) {
        c.fillStyle = '#2a1d4a';
        c.strokeStyle = rgba(e.color, 0.85);
        c.lineWidth = 2;
        c.beginPath();
        c.moveTo(sign * 62, -28); c.lineTo(sign * 120, -54); c.lineTo(sign * 102, -6); c.lineTo(sign * 72, 18); c.closePath();
        c.fill(); c.stroke();
        c.strokeStyle = rgba(e.accent, 0.7);
        c.lineWidth = 1.5;
        c.beginPath(); c.moveTo(sign * 72, -24); c.lineTo(sign * 112, -44); c.stroke();
        c.save(); c.globalCompositeOperation = 'lighter';
        this._glowDraw(sign * 114, -49, 12, e.accent, 0.55 + 0.2 * Math.sin(t * 3 + sign));
        c.restore();
      }
      const sg = c.createLinearGradient(0, -118, 0, -88);
      sg.addColorStop(0, '#fff0c2'); sg.addColorStop(0.5, e.color); sg.addColorStop(1, '#6d3a17');
      c.fillStyle = sg;
      c.strokeStyle = e.color;
      c.lineWidth = 1.6;
      c.beginPath(); c.moveTo(0, -90); c.lineTo(-17, -122); c.lineTo(0, -109); c.lineTo(17, -122); c.closePath();
      c.fill(); c.stroke();
      const g = c.createLinearGradient(-45, -88, 50, 88);
      g.addColorStop(0, '#3b2c6d'); g.addColorStop(0.35, '#1d1542'); g.addColorStop(0.7, '#130e2e'); g.addColorStop(1, '#2b1d57');
      c.fillStyle = g;
      c.strokeStyle = e.color;
      c.lineWidth = 2.2;
      c.beginPath();
      c.moveTo(0, -90); c.lineTo(68, -28); c.lineTo(48, 52); c.lineTo(0, 88);
      c.lineTo(-48, 52); c.lineTo(-68, -28); c.closePath();
      c.fill(); c.stroke();
      c.strokeStyle = rgba(e.accent, 0.35);
      c.lineWidth = 1.2;
      c.beginPath();
      c.moveTo(0, -90); c.lineTo(0, 88);
      c.moveTo(-68, -28); c.lineTo(0, -8); c.lineTo(68, -28);
      c.moveTo(-48, 52); c.lineTo(0, 34); c.lineTo(48, 52);
      c.stroke();
      c.strokeStyle = rgba(e.color, 0.5);
      c.beginPath();
      c.moveTo(0, -90); c.lineTo(0, -2);
      c.moveTo(-68, -28); c.lineTo(-48, 52);
      c.moveTo(68, -28); c.lineTo(48, 52);
      c.stroke();
      c.fillStyle = '#080818';
      c.beginPath(); c.arc(0, 12, 36, 0, TAU); c.fill();
      c.strokeStyle = rgba(e.accent, 0.8);
      c.lineWidth = 2;
      c.stroke();
      const eg = c.createRadialGradient(-4, 8, 2, 0, 12, 27);
      eg.addColorStop(0, '#ffffff'); eg.addColorStop(0.2, e.accent); eg.addColorStop(0.62, '#2c6fff'); eg.addColorStop(1, '#0b0d2c');
      c.fillStyle = eg;
      c.beginPath(); c.arc(0, 12, 25, 0, TAU); c.fill();
      c.fillStyle = '#060814';
      c.beginPath(); c.ellipse(0, 12, 6.5, 16, 0, 0, TAU); c.fill();
      c.fillStyle = 'rgba(255,255,255,.9)';
      c.beginPath(); c.arc(-8, 4, 3.2, 0, TAU); c.fill();
      c.save();
      c.globalCompositeOperation = 'lighter';
      c.translate(0, 12);
      c.rotate(t * 0.9);
      c.strokeStyle = rgba(e.accent, 0.75);
      c.lineWidth = 1.6;
      c.setLineDash([10, 8]);
      c.beginPath(); c.arc(0, 0, 39, 0, TAU); c.stroke();
      c.restore();
      c.fillStyle = rgba(e.color, 0.32);
      c.strokeStyle = rgba(e.color, 0.75);
      c.lineWidth = 1.2;
      for (const sign of [-1, 1]) {
        c.beginPath(); c.moveTo(sign * 40, 52); c.lineTo(sign * 64, 38); c.lineTo(sign * 58, 70); c.lineTo(sign * 30, 78); c.closePath();
        c.fill(); c.stroke();
      }
      c.restore();
    }

    _drawLeviathanBoss(c, e, t) {
      const u = e.r / 108;
      c.save();
      c.scale(u, u);
      // tentacles
      for (let i = 0; i < 4; i++) {
        const bx = (i - 1.5) * 44;
        const sway = Math.sin(t * 1.5 + i * 1.3) * 18;
        const sway2 = Math.sin(t * 1.8 + i * 1.3 + 1) * 26;
        const tx = bx * 1.28 + sway2, ty = 166 + Math.sin(t * 2 + i) * 8;
        c.strokeStyle = '#281952';
        c.lineWidth = 15;
        c.lineCap = 'round';
        c.beginPath();
        c.moveTo(bx * 0.6, 62);
        c.bezierCurveTo(bx * 1.18 + sway, 102, bx * 0.86 + sway2, 136, tx, ty);
        c.stroke();
        c.strokeStyle = rgba(e.accent, 0.55);
        c.lineWidth = 1.8;
        c.beginPath();
        c.moveTo(bx * 0.6, 62);
        c.bezierCurveTo(bx * 1.18 + sway, 102, bx * 0.86 + sway2, 136, tx, ty);
        c.stroke();
        c.save(); c.globalCompositeOperation = 'lighter';
        this._glowDraw(tx, ty, 10, e.accent, 0.7);
        c.restore();
      }
      // orbital rings
      c.save();
      c.globalCompositeOperation = 'lighter';
      c.rotate(-t * 0.22);
      c.strokeStyle = rgba(e.accent, 0.4);
      c.lineWidth = 2;
      c.setLineDash([44, 26, 10, 24]);
      c.beginPath(); c.arc(0, 0, 158, 0, TAU); c.stroke();
      c.rotate(t * 0.44);
      c.strokeStyle = rgba(e.color, 0.38);
      c.lineWidth = 1.5;
      c.setLineDash([12, 16]);
      c.beginPath(); c.arc(0, 0, 132, 0, TAU); c.stroke();
      c.restore();
      // orbiting pods
      for (let k = 0; k < 5; k++) {
        const a = t * 0.36 + k * TAU / 5;
        const px = Math.cos(a) * 162, py = Math.sin(a) * 162;
        c.save();
        c.globalCompositeOperation = 'lighter';
        this._glowDraw(px, py, 18, k % 2 ? e.accent : e.color, 0.6);
        c.globalCompositeOperation = 'source-over';
        c.fillStyle = '#301a62';
        c.strokeStyle = rgba(e.accent, 0.8);
        c.lineWidth = 1.5;
        c.beginPath(); c.arc(px, py, 7, 0, TAU); c.fill(); c.stroke();
        c.restore();
      }
      // horns
      for (const sign of [-1, 1]) {
        c.fillStyle = '#2c1958';
        c.strokeStyle = rgba(e.color, 0.86);
        c.lineWidth = 2;
        c.beginPath();
        c.moveTo(sign * 80, -46); c.lineTo(sign * 146, -102); c.lineTo(sign * 120, -62);
        c.lineTo(sign * 112, -96); c.lineTo(sign * 94, -26); c.closePath();
        c.fill(); c.stroke();
        c.save(); c.globalCompositeOperation = 'lighter';
        this._glowDraw(sign * 138, -92, 12, e.accent, 0.6);
        c.restore();
      }
      // organic hull
      const g = c.createRadialGradient(-28, -36, 10, 0, 0, 112);
      g.addColorStop(0, '#7446b6'); g.addColorStop(0.45, '#3f247d'); g.addColorStop(0.8, '#211244'); g.addColorStop(1, '#0e0922');
      c.fillStyle = g;
      c.strokeStyle = e.color;
      c.lineWidth = 2.4;
      c.beginPath(); c.arc(0, 0, 102, 0, TAU); c.fill(); c.stroke();
      c.strokeStyle = rgba(e.accent, 0.34);
      c.lineWidth = 1.4;
      for (const sign of [-1, 1]) {
        c.beginPath();
        c.arc(sign * 40, -8, 86, sign > 0 ? -0.9 : Math.PI - 0.9, sign > 0 ? 1.0 : Math.PI + 1.0);
        c.stroke();
      }
      c.beginPath(); c.arc(0, 14, 78, Math.PI * 0.12, Math.PI * 0.88); c.stroke();
      // crown of small eyes
      for (let k = 0; k < 5; k++) {
        const a = Math.PI * (1.12 + k * 0.19) + Math.sin(t * 2 + k) * 0.03;
        const px = Math.cos(a) * 68, py = Math.sin(a) * 68;
        c.save();
        c.globalCompositeOperation = 'lighter';
        this._glowDraw(px, py, 12, k === 2 ? '#ffffff' : e.accent, 0.55 + 0.25 * Math.sin(t * 3 + k * 1.8));
        c.restore();
        c.fillStyle = '#ffe7ff';
        c.beginPath(); c.ellipse(px, py, 5.5, 3.4, a + Math.PI / 2, 0, TAU); c.fill();
        c.fillStyle = '#2a0f48';
        c.beginPath(); c.ellipse(px, py, 1.6, 2.6, a + Math.PI / 2, 0, TAU); c.fill();
      }
      // maw
      c.fillStyle = '#05030d';
      c.beginPath(); c.arc(0, 14, 58, 0, TAU); c.fill();
      c.strokeStyle = rgba(e.color, 0.9);
      c.lineWidth = 2.5;
      c.stroke();
      c.save();
      c.rotate(t * 0.11);
      c.translate(0, 0);
      for (let k = 0; k < 12; k++) {
        c.save();
        c.rotate(k * TAU / 12);
        const tg = c.createLinearGradient(44, 0, 64, 0);
        tg.addColorStop(0, '#f4e8ff'); tg.addColorStop(0.65, '#c6a8ef'); tg.addColorStop(1, '#603d94');
        c.fillStyle = tg;
        c.strokeStyle = '#4b2d7e';
        c.lineWidth = 0.9;
        c.beginPath();
        c.moveTo(65, -8); c.lineTo(43, 0); c.lineTo(65, 8); c.closePath();
        c.translate(0, 14);
        c.fill(); c.stroke();
        c.restore();
      }
      c.restore();
      // singularity core
      c.save();
      c.translate(0, 14);
      c.globalCompositeOperation = 'lighter';
      this._glowDraw(0, 0, 44 + Math.sin(t * 3) * 5, e.accent, 0.55);
      const cg = c.createRadialGradient(0, 0, 0.5, 0, 0, 30);
      cg.addColorStop(0, '#ffffff'); cg.addColorStop(0.22, '#ffbfe0'); cg.addColorStop(0.55, e.color);
      cg.addColorStop(0.82, '#5a1c95'); cg.addColorStop(1, 'rgba(24,8,52,0)');
      c.fillStyle = cg;
      c.beginPath(); c.arc(0, 0, 30, 0, TAU); c.fill();
      c.globalCompositeOperation = 'source-over';
      c.fillStyle = '#0a0518';
      c.beginPath(); c.arc(0, 0, 10, 0, TAU); c.fill();
      c.strokeStyle = rgba(e.accent, 0.75);
      c.lineWidth = 1.5;
      c.beginPath(); c.arc(0, 0, 17, t * 2, t * 2 + 2.2); c.stroke();
      c.restore();
      // side fins
      for (const sign of [-1, 1]) {
        c.fillStyle = rgba(e.color, 0.25);
        c.strokeStyle = rgba(e.color, 0.7);
        c.lineWidth = 1.4;
        c.beginPath();
        c.moveTo(sign * 96, 20); c.lineTo(sign * 132, 52); c.lineTo(sign * 104, 82); c.lineTo(sign * 80, 56); c.closePath();
        c.fill(); c.stroke();
      }
      c.restore();
    }

    _drawSovereignBoss(c, e, t) {
      const u = e.r / 122;
      c.save();
      c.scale(u, u);
      // regal rings
      c.save();
      c.globalCompositeOperation = 'lighter';
      c.rotate(t * 0.24);
      c.strokeStyle = rgba(e.accent, 0.46);
      c.lineWidth = 2.2;
      c.setLineDash([54, 26, 9, 22]);
      c.beginPath(); c.arc(0, 0, 178, 0, TAU); c.stroke();
      c.rotate(-t * 0.5);
      c.strokeStyle = rgba(e.color, 0.48);
      c.lineWidth = 1.6;
      c.setLineDash([16, 14]);
      c.beginPath(); c.arc(0, 0, 148, 0, TAU); c.stroke();
      c.restore();
      // orbiting crown blades
      for (let k = 0; k < 6; k++) {
        const a = -t * 0.32 + k * TAU / 6;
        c.save();
        c.translate(Math.cos(a) * 192, Math.sin(a) * 192);
        c.rotate(a + Math.PI / 2);
        c.save(); c.globalCompositeOperation = 'lighter'; this._glowDraw(0, 0, 20, k % 2 ? e.accent : e.color, 0.55); c.restore();
        const bg = c.createLinearGradient(0, -20, 0, 20);
        bg.addColorStop(0, '#ffe6a8'); bg.addColorStop(0.5, '#d48a35'); bg.addColorStop(1, '#4c1d1e');
        c.fillStyle = bg;
        c.strokeStyle = e.accent;
        c.lineWidth = 1.4;
        c.beginPath(); c.moveTo(0, -22); c.lineTo(9, 0); c.lineTo(0, 22); c.lineTo(-9, 0); c.closePath();
        c.fill(); c.stroke();
        c.restore();
      }
      // sweeping wing plates
      for (const sign of [-1, 1]) {
        const wg = c.createLinearGradient(sign * 58, -30, sign * 150, 60);
        wg.addColorStop(0, '#3d1a3a'); wg.addColorStop(0.55, '#1c0d26'); wg.addColorStop(1, '#5a1c2c');
        c.fillStyle = wg;
        c.strokeStyle = rgba(e.accent, 0.72);
        c.lineWidth = 2;
        c.beginPath();
        c.moveTo(sign * 58, -32); c.lineTo(sign * 150, -8); c.lineTo(sign * 118, 44); c.lineTo(sign * 138, 70); c.lineTo(sign * 74, 58); c.lineTo(sign * 52, 20); c.closePath();
        c.fill(); c.stroke();
        c.strokeStyle = rgba(e.color, 0.65);
        c.lineWidth = 1.4;
        c.beginPath();
        c.moveTo(sign * 70, -18); c.lineTo(sign * 134, -2);
        c.moveTo(sign * 72, 40); c.lineTo(sign * 118, 56);
        c.stroke();
        c.save(); c.globalCompositeOperation = 'lighter';
        this._glowDraw(sign * 142, -6, 14, e.accent, 0.55 + 0.2 * Math.sin(t * 3 + sign));
        c.restore();
      }
      // crown horns
      for (const sign of [-1, 1]) {
        const hg = c.createLinearGradient(sign * 30, -92, sign * 82, -145);
        hg.addColorStop(0, '#6f3d24'); hg.addColorStop(0.5, e.accent); hg.addColorStop(1, '#fff2c8');
        c.fillStyle = hg;
        c.strokeStyle = e.color;
        c.lineWidth = 1.8;
        c.beginPath();
        c.moveTo(sign * 38, -90); c.lineTo(sign * 84, -148); c.lineTo(sign * 66, -98); c.lineTo(sign * 58, -76); c.closePath();
        c.fill(); c.stroke();
      }
      const cg0 = c.createLinearGradient(0, -164, 0, -108);
      cg0.addColorStop(0, '#fff4cd'); cg0.addColorStop(0.45, e.accent); cg0.addColorStop(1, '#6b2a1c');
      c.fillStyle = cg0;
      c.strokeStyle = e.color;
      c.lineWidth = 1.8;
      c.beginPath(); c.moveTo(0, -114); c.lineTo(-19, -168); c.lineTo(0, -146); c.lineTo(19, -168); c.closePath();
      c.fill(); c.stroke();
      // obsidian body
      const g = c.createLinearGradient(-60, -112, 64, 114);
      g.addColorStop(0, '#451c3d'); g.addColorStop(0.32, '#25122d'); g.addColorStop(0.68, '#130b1d'); g.addColorStop(1, '#3a122c');
      c.fillStyle = g;
      c.strokeStyle = e.accent;
      c.lineWidth = 2.6;
      c.beginPath();
      c.moveTo(0, -114); c.lineTo(60, -72); c.lineTo(82, -8); c.lineTo(58, 74);
      c.lineTo(0, 116); c.lineTo(-58, 74); c.lineTo(-82, -8); c.lineTo(-60, -72); c.closePath();
      c.fill(); c.stroke();
      c.strokeStyle = rgba(e.color, 0.42);
      c.lineWidth = 1.3;
      c.beginPath();
      c.moveTo(0, -114); c.lineTo(0, 116);
      c.moveTo(-60, -72); c.lineTo(0, -44); c.lineTo(60, -72);
      c.moveTo(-82, -8); c.lineTo(0, 10); c.lineTo(82, -8);
      c.moveTo(-58, 74); c.lineTo(0, 58); c.lineTo(58, 74);
      c.stroke();
      // rune ticks
      c.strokeStyle = rgba(e.accent, 0.55);
      c.lineWidth = 1.5;
      for (const sign of [-1, 1]) {
        c.beginPath();
        c.moveTo(sign * 44, -58); c.lineTo(sign * 60, -48);
        c.moveTo(sign * 50, -6); c.lineTo(sign * 68, -2);
        c.moveTo(sign * 40, 52); c.lineTo(sign * 54, 46);
        c.stroke();
      }
      // third eye
      c.save();
      c.translate(0, -62);
      c.fillStyle = '#0d0716';
      c.beginPath(); c.moveTo(-18, 0); c.lineTo(0, -11); c.lineTo(18, 0); c.lineTo(0, 11); c.closePath(); c.fill();
      c.strokeStyle = rgba(e.accent, 0.85); c.lineWidth = 1.5; c.stroke();
      c.save(); c.globalCompositeOperation = 'lighter'; this._glowDraw(0, 0, 17, e.color, 0.7 + 0.2 * Math.sin(t * 3)); c.restore();
      c.fillStyle = '#ffdf9d';
      c.beginPath(); c.ellipse(0, 0, 7.5, 3.2, 0, 0, TAU); c.fill();
      c.fillStyle = '#2a0c13';
      c.beginPath(); c.ellipse(0, 0, 1.6, 3.2, 0, 0, TAU); c.fill();
      c.restore();
      // singularity heart
      c.save();
      c.translate(0, 22);
      c.globalCompositeOperation = 'lighter';
      this._glowDraw(0, 0, 66 + Math.sin(t * 2.4) * 6, e.glow, 0.5);
      c.strokeStyle = rgba(e.accent, 0.85);
      c.lineWidth = 3;
      c.beginPath(); c.ellipse(0, 0, 46, 46, 0, 0, TAU); c.stroke();
      c.save();
      c.rotate(t * 1.2);
      c.strokeStyle = rgba(e.color, 0.8);
      c.lineWidth = 2.2;
      c.beginPath(); c.arc(0, 0, 52, 0, 1.1); c.stroke();
      c.beginPath(); c.arc(0, 0, 52, Math.PI, Math.PI + 1.3); c.stroke();
      c.restore();
      c.save();
      c.rotate(t * 0.55);
      c.strokeStyle = rgba('#ffe8b0', 0.7);
      c.lineWidth = 1.6;
      c.setLineDash([7, 11]);
      c.beginPath(); c.arc(0, 0, 62, 0, TAU); c.stroke();
      c.restore();
      c.globalCompositeOperation = 'source-over';
      c.fillStyle = '#09050f';
      c.beginPath(); c.arc(0, 0, 21, 0, TAU); c.fill();
      c.strokeStyle = '#ffd98a';
      c.lineWidth = 2;
      c.beginPath(); c.arc(0, 0, 21, t * 1.8, t * 1.8 + 1.7); c.stroke();
      c.strokeStyle = rgba(e.color, 0.85);
      c.beginPath(); c.arc(0, 0, 21, t * 1.8 + Math.PI, t * 1.8 + Math.PI + 1.4); c.stroke();
      c.fillStyle = 'rgba(255,245,220,.95)';
      c.beginPath(); c.arc(0, 0, 4.5, 0, TAU); c.fill();
      c.restore();
      // orbiting launch nodes
      for (let k = 0; k < 3; k++) {
        const a = -t * 0.8 + k * TAU / 3 + 0.4;
        const px = Math.cos(a) * 70, py = 22 + Math.sin(a) * 70;
        c.save(); c.globalCompositeOperation = 'lighter'; this._glowDraw(px, py, 13, k % 2 ? e.color : e.accent, 0.75); c.restore();
        c.fillStyle = '#1c0c24'; c.beginPath(); c.arc(px, py, 6.5, 0, TAU); c.fill();
        c.strokeStyle = rgba(e.accent, 0.85); c.lineWidth = 1.5; c.stroke();
      }
      c.restore();
    }

    drawBossLasers(now) {
      const c = this.ctx, t = this.clock;
      for (const e of this.enemies) {
        if (!e || !e.isBoss || e.dead || !e.laser) continue;
        const l = e.laser;
        const active = l.t >= l.tele;
        const fade = active ? clamp((l.tele + l.active - l.t) / 0.22, 0, 1) : 1;
        c.save();
        c.translate(e.x, e.y);
        c.globalCompositeOperation = 'lighter';
        c.lineCap = 'round';
        for (let k = 0; k < l.count; k++) {
          c.save();
          c.rotate(l.angle + k * TAU / l.count);
          if (!active) {
            const prog = clamp(l.t / l.tele, 0, 1);
            const start = e.r * 0.56;
            c.globalAlpha = 0.18 + 0.45 * prog;
            c.strokeStyle = e.accent;
            c.lineWidth = 1.4 + 1.8 * prog;
            c.setLineDash([14, 12]);
            c.lineDashOffset = -t * 140;
            c.beginPath(); c.moveTo(start, 0); c.lineTo(1800, 0); c.stroke();
            c.setLineDash([]);
            const g = c.createRadialGradient(start, 0, 0, start, 0, 44 + 34 * prog);
            g.addColorStop(0, rgba(e.accent, 0.55 + 0.35 * prog));
            g.addColorStop(1, rgba(e.accent, 0));
            c.fillStyle = g;
            c.beginPath(); c.arc(start, 0, 44 + 34 * prog, 0, TAU); c.fill();
          } else {
            const start = e.r * 0.52;
            c.globalAlpha = fade;
            c.strokeStyle = rgba(e.color, 0.24);
            c.lineWidth = l.width * 3.6;
            c.beginPath(); c.moveTo(start, 0); c.lineTo(1800, 0); c.stroke();
            c.strokeStyle = rgba(e.color, 0.72);
            c.lineWidth = l.width * 1.25;
            c.beginPath(); c.moveTo(start, 0); c.lineTo(1800, 0); c.stroke();
            c.strokeStyle = rgba(e.accent, 0.95);
            c.lineWidth = l.width * 0.55;
            c.beginPath(); c.moveTo(start, 0); c.lineTo(1800, 0); c.stroke();
            c.strokeStyle = 'rgba(255,255,255,.95)';
            c.lineWidth = Math.max(1.6, l.width * 0.2);
            c.beginPath(); c.moveTo(start, 0); c.lineTo(1800, 0); c.stroke();
            for (let j = 0; j < 6; j++) {
              const dd = start + ((j * 250 + t * 900) % 1600);
              this._glowDraw(dd, 0, 20, '#ffffff', 0.45 * fade);
            }
          }
          c.restore();
        }
        c.restore();
      }
    }

    /* ---------------- projectiles ---------------- */
    drawPlayerBullets(now) {
      const arr = this.pBullets;
      if (!arr.length) return;
      const c = this.ctx;
      c.save();
      c.globalCompositeOperation = 'lighter';
      c.lineCap = 'round';
      for (const b of arr) {
        const sp = Math.hypot(b.vx, b.vy) || 1;
        const ux = b.vx / sp, uy = b.vy / sp;
        if (b.kind === 'pulse' || b.kind === 'drone') {
          const len = 14 + b.r * 2.2;
          this._glowDraw(b.x, b.y, b.r * 3.8, b.color, 0.55);
          c.globalAlpha = 0.32;
          c.strokeStyle = b.color;
          c.lineWidth = b.r * 2.8;
          c.beginPath(); c.moveTo(b.x - ux * len, b.y - uy * len); c.lineTo(b.x + ux * 4, b.y + uy * 4); c.stroke();
          c.globalAlpha = 0.95;
          c.strokeStyle = '#f2fcff';
          c.lineWidth = b.r * 0.85;
          c.beginPath(); c.moveTo(b.x - ux * len * 0.72, b.y - uy * len * 0.72); c.lineTo(b.x + ux * 4, b.y + uy * 4); c.stroke();
        } else if (b.kind === 'scatter') {
          const len = 12;
          this._glowDraw(b.x, b.y, b.r * 3.4, '#ffb454', 0.55);
          c.globalAlpha = 0.55;
          c.strokeStyle = '#ff9a45';
          c.lineWidth = b.r * 1.6;
          c.beginPath(); c.moveTo(b.x - ux * len, b.y - uy * len); c.lineTo(b.x + ux * 3, b.y + uy * 3); c.stroke();
          c.globalAlpha = 0.95;
          c.strokeStyle = '#fff5df';
          c.lineWidth = b.r * 0.8;
          c.beginPath(); c.moveTo(b.x - ux * len * 0.7, b.y - uy * len * 0.7); c.lineTo(b.x + ux * 3, b.y + uy * 3); c.stroke();
        } else if (b.kind === 'rail') {
          const len = 96 + b.r * 3.2;
          this._glowDraw(b.x, b.y, b.r * 3.4, b.color2, 0.62);
          this._glowDraw(b.x, b.y, b.r * 2.0, b.color, 0.72);
          c.globalAlpha = 0.34;
          c.strokeStyle = b.color2;
          c.lineWidth = b.r * 2.3;
          c.beginPath(); c.moveTo(b.x - ux * len, b.y - uy * len); c.lineTo(b.x + ux * 6, b.y + uy * 6); c.stroke();
          c.globalAlpha = 0.82;
          c.strokeStyle = b.color;
          c.lineWidth = b.r * 0.9;
          c.beginPath(); c.moveTo(b.x - ux * len * 0.72, b.y - uy * len * 0.72); c.lineTo(b.x + ux * 6, b.y + uy * 6); c.stroke();
          c.globalAlpha = 0.95;
          c.strokeStyle = '#ffffff';
          c.lineWidth = b.r * 0.34;
          c.beginPath(); c.moveTo(b.x - ux * len * 0.5, b.y - uy * len * 0.5); c.lineTo(b.x + ux * 6, b.y + uy * 6); c.stroke();
        }
      }
      c.restore();
    }

    drawMissiles(now) {
      if (!this.missiles.length) return;
      const c = this.ctx;
      for (const m of this.missiles) {
        c.save();
        c.translate(m.x, m.y);
        c.rotate(m.angle);
        c.globalCompositeOperation = 'lighter';
        this._glowDraw(-8, 0, 11, m.color2, 0.75);
        this._glowDraw(-18 - Math.random() * 5, 0, 7, m.color, 0.55);
        c.globalCompositeOperation = 'source-over';
        c.fillStyle = '#2e6e5a';
        c.beginPath(); c.moveTo(-7, -3.5); c.lineTo(-12, -6.5); c.lineTo(-8, -2); c.closePath(); c.fill();
        c.beginPath(); c.moveTo(-7, 3.5); c.lineTo(-12, 6.5); c.lineTo(-8, 2); c.closePath(); c.fill();
        const g = c.createLinearGradient(0, -4, 0, 4);
        g.addColorStop(0, '#f0fff8'); g.addColorStop(0.5, '#9ff2bf'); g.addColorStop(1, '#3a8a67');
        c.fillStyle = g;
        c.strokeStyle = '#e6fff2';
        c.lineWidth = 0.8;
        c.beginPath();
        c.moveTo(11, 0); c.lineTo(4, -3.2); c.lineTo(-8, -3); c.lineTo(-6, 0); c.lineTo(-8, 3); c.lineTo(4, 3.2); c.closePath();
        c.fill(); c.stroke();
        c.fillStyle = '#0e3a2c';
        c.beginPath(); c.ellipse(2, 0, 2.8, 1.6, 0, 0, TAU); c.fill();
        c.restore();
      }
    }

    drawEnemyBullets(now) {
      const arr = this.eBullets;
      if (!arr.length) return;
      const c = this.ctx;
      c.save();
      c.globalCompositeOperation = 'lighter';
      for (const b of arr) this._glowDraw(b.x, b.y, b.r * 3.1, b.color, 0.55);
      c.restore();
      c.save();
      for (const b of arr) {
        c.fillStyle = b.color;
        c.beginPath(); c.arc(b.x, b.y, b.r, 0, TAU); c.fill();
        c.fillStyle = 'rgba(255,255,255,.94)';
        c.beginPath(); c.arc(b.x - b.r * 0.12, b.y - b.r * 0.12, b.r * 0.42, 0, TAU); c.fill();
        if (b.kind === 'heavy') {
          c.strokeStyle = rgba(b.color, 0.68);
          c.lineWidth = 1.4;
          c.beginPath(); c.arc(b.x, b.y, b.r + 3.2, 0, TAU); c.stroke();
        }
      }
      c.restore();
    }

    drawArcs() {
      if (!this.arcs.length) return;
      const c = this.ctx;
      c.save();
      c.globalCompositeOperation = 'lighter';
      c.lineJoin = 'round';
      c.lineCap = 'round';
      for (const a of this.arcs) {
        const t = clamp(a.life / a.maxLife, 0, 1);
        const path = () => {
          c.beginPath();
          c.moveTo(a.points[0].x, a.points[0].y);
          for (let i = 1; i < a.points.length; i++) c.lineTo(a.points[i].x, a.points[i].y);
        };
        c.globalAlpha = 0.28 * t;
        c.strokeStyle = a.color;
        c.lineWidth = a.width * 3.4;
        path(); c.stroke();
        c.globalAlpha = 0.92 * t;
        c.lineWidth = a.width;
        path(); c.stroke();
        c.globalAlpha = 0.92 * t;
        c.strokeStyle = '#ffffff';
        c.lineWidth = Math.max(0.8, a.width * 0.36);
        path(); c.stroke();
      }
      c.restore();
    }

    /* ---------------- misc world objects ---------------- */
    drawPortals() {
      if (!this.portals.length) return;
      const c = this.ctx, t = this.clock;
      for (const p of this.portals) {
        const prog = clamp(1 - p.delay / p.total, 0, 1);
        const rad = p.radius || 36;
        const boss = p.kind === 'boss';
        c.save();
        c.translate(p.x, p.y);
        c.globalCompositeOperation = 'lighter';
        this._glowDraw(0, 0, rad * (boss ? 2.2 : 1.9) * (0.7 + prog * 0.6), p.color, 0.15 + 0.3 * prog);
        c.strokeStyle = p.color;
        c.globalAlpha = 0.35 + 0.55 * prog;
        c.lineWidth = boss ? 3 : 1.8;
        c.setLineDash(boss ? [16, 12] : [7, 8]);
        c.lineDashOffset = -t * 70;
        c.beginPath(); c.arc(0, 0, rad * (boss ? 1.0 : 0.92) * (1.15 - 0.35 * prog), 0, TAU); c.stroke();
        c.setLineDash([]);
        c.save();
        c.rotate(t * (boss ? 0.6 : 2) + p.x * 0.01);
        for (let k = 0; k < 3; k++) {
          c.strokeStyle = rgba(p.color, 0.3 + 0.5 * prog);
          c.lineWidth = 2;
          c.beginPath(); c.arc(0, 0, rad * 0.55, k * TAU / 3, k * TAU / 3 + 1.3); c.stroke();
        }
        c.restore();
        this._glowDraw(0, 0, rad * 0.52 * (0.3 + 0.7 * prog), p.color, 0.9 * prog + 0.12);
        if (boss) {
          c.strokeStyle = 'rgba(255,225,160,.8)';
          c.lineWidth = 2;
          c.globalAlpha = 0.35 + 0.55 * prog;
          for (let k = 0; k < 4; k++) {
            c.save();
            c.rotate(k * TAU / 4);
            c.beginPath(); c.moveTo(rad * 1.24, 0); c.lineTo(rad * 1.36, -13); c.lineTo(rad * 1.36, 13); c.closePath(); c.stroke();
            c.restore();
          }
        }
        c.restore();
      }
    }

    drawHazards() {
      if (!this.hazards.length) return;
      const c = this.ctx, t = this.clock;
      for (const h of this.hazards) {
        const prog = clamp(1 - h.delay / h.total, 0, 1);
        c.save();
        c.translate(h.x, h.y);
        c.globalCompositeOperation = 'lighter';
        this._glowDraw(0, 0, h.r * 1.15, h.color, 0.06 + 0.14 * prog);
        c.fillStyle = rgba(h.color, 0.06 + 0.16 * prog);
        c.beginPath(); c.arc(0, 0, h.r * prog, 0, TAU); c.fill();
        c.strokeStyle = rgba(h.color, 0.3 + 0.55 * prog);
        c.lineWidth = 2.2;
        c.setLineDash([10, 8]);
        c.lineDashOffset = t * 46;
        c.beginPath(); c.arc(0, 0, h.r, 0, TAU); c.stroke();
        c.setLineDash([]);
        c.strokeStyle = rgba(h.color, 0.45 + 0.45 * prog);
        c.lineWidth = 2;
        c.beginPath(); c.arc(0, 0, h.r * (0.52 + 0.36 * prog), 0, TAU); c.stroke();
        c.save();
        c.rotate(t * 0.8);
        c.strokeStyle = rgba('#ffdca8', 0.45 + 0.45 * prog);
        c.lineWidth = 1.8;
        for (let k = 0; k < 4; k++) {
          c.save();
          c.rotate(k * TAU / 4);
          c.beginPath(); c.moveTo(h.r * 0.62, 0); c.lineTo(h.r * 1.16, 0); c.stroke();
          c.restore();
        }
        c.restore();
        this._glowDraw(0, 0, 14 + 8 * prog, '#ffe0a8', 0.35 + 0.45 * prog);
        c.restore();
      }
    }

    drawOrbs(now) {
      if (!this.orbs.length) return;
      const c = this.ctx, t = this.clock;
      c.save();
      c.globalCompositeOperation = 'lighter';
      for (const o of this.orbs) {
        const pulse = 0.82 + 0.18 * Math.sin(t * 5 + o.phase);
        if (o.kind === 'heal') {
          this._glowDraw(o.x, o.y, 21 * pulse, '#72ffbd', 0.62);
          c.fillStyle = '#7cffc4';
          c.fillRect(o.x - 2, o.y - 7, 4, 14);
          c.fillRect(o.x - 7, o.y - 2, 14, 4);
          c.fillStyle = '#f0fff8';
          c.fillRect(o.x - 1, o.y - 4.5, 2, 9);
          c.fillRect(o.x - 4.5, o.y - 1, 9, 2);
        } else {
          const col = o.value >= 24 ? '#c6a0ff' : '#7fe9ff';
          const size = clamp(4.2 + Math.log2(1 + o.value) * 1.45, 4.6, 10) * pulse;
          this._glowDraw(o.x, o.y, size * 2.2, col, 0.64);
          c.fillStyle = col;
          c.beginPath(); c.arc(o.x, o.y, size * 0.52, 0, TAU); c.fill();
          c.fillStyle = 'rgba(255,255,255,.92)';
          c.beginPath(); c.arc(o.x - size * 0.1, o.y - size * 0.1, size * 0.22, 0, TAU); c.fill();
        }
      }
      c.restore();
    }

    /* ---------------- particles, rings, text, cursor ---------------- */
    drawShockwaves() {
      if (!this.shockwaves.length) return;
      const c = this.ctx;
      c.save();
      c.globalCompositeOperation = 'lighter';
      for (const s of this.shockwaves) {
        const pr = 1 - clamp(s.life / s.maxLife, 0, 1);
        const r = s.maxR * (1 - Math.pow(1 - pr, 2.2));
        const a = clamp(s.life / s.maxLife, 0, 1);
        c.globalAlpha = a;
        c.strokeStyle = s.color;
        c.lineWidth = Math.max(0.5, s.width * a);
        c.beginPath(); c.arc(s.x, s.y, Math.max(0.5, r), 0, TAU); c.stroke();
        if (s.maxR > 45) {
          c.globalAlpha = a * 0.32;
          c.lineWidth = Math.max(0.5, s.width * 0.5 * a);
          c.beginPath(); c.arc(s.x, s.y, Math.max(0.5, r * 0.8), 0, TAU); c.stroke();
        }
      }
      c.restore();
    }

    drawParticles(layer) {
      const arr = this.particles;
      if (!arr.length) return;
      const c = this.ctx;
      // smoke puffs (dark, soft, source-over)
      c.save();
      for (const p of arr) {
        if (p.layer !== layer || p.kind !== 'smoke') continue;
        const lt = clamp(p.life / p.maxLife, 0, 1);
        c.globalAlpha = (layer === 'back' ? 0.42 : 0.2) * lt;
        const g = this._glow(p.color);
        c.drawImage(g, p.x - p.size * 1.6, p.y - p.size * 1.6, p.size * 3.2, p.size * 3.2);
      }
      c.restore();
      // additive particles
      c.save();
      c.globalCompositeOperation = 'lighter';
      for (const p of arr) {
        if (p.layer !== layer) continue;
        if (p.kind === 'smoke' || p.kind === 'debris') continue;
        const lt = clamp(p.life / p.maxLife, 0, 1);
        if (p.kind === 'flash') {
          this._glowDraw(p.x, p.y, p.size * (1.4 + lt * 0.8), p.color, lt * 0.55);
          continue;
        }
        if (p.kind === 'spark') {
          this._glowDraw(p.x, p.y, p.size * 2.7, p.color, Math.min(1, 0.25 + 0.75 * lt));
          c.globalAlpha = 0.62 * lt;
          c.strokeStyle = p.color;
          c.lineWidth = Math.max(0.8, p.size * 0.72);
          c.lineCap = 'round';
          c.beginPath();
          c.moveTo(p.x - p.vx * 0.02, p.y - p.vy * 0.02);
          c.lineTo(p.x, p.y);
          c.stroke();
          c.globalAlpha = 1;
        } else {
          this._glowDraw(p.x, p.y, p.size * (p.kind === 'ember' ? 2.2 : 2.8), p.color, Math.min(1, 0.22 + 0.72 * lt));
          c.globalAlpha = 0.4 * lt;
          c.strokeStyle = p.color;
          c.lineWidth = Math.max(0.8, p.size * 0.55);
          c.beginPath();
          c.moveTo(p.x - p.vx * 0.016, p.y - p.vy * 0.016);
          c.lineTo(p.x, p.y);
          c.stroke();
          c.globalAlpha = 1;
        }
      }
      c.restore();
      // debris shards
      c.save();
      for (const p of arr) {
        if (p.layer !== layer || p.kind !== 'debris') continue;
        const lt = clamp(p.life / p.maxLife, 0, 1);
        c.save();
        c.translate(p.x, p.y);
        c.rotate(p.rot);
        c.globalAlpha = Math.min(1, lt * 1.6);
        c.fillStyle = p.color;
        c.beginPath();
        c.moveTo(p.size, 0); c.lineTo(-p.size * 0.6, p.size * 0.62); c.lineTo(-p.size * 0.32, -p.size * 0.55);
        c.closePath();
        c.fill();
        c.restore();
      }
      c.restore();
    }

    drawFloats() {
      if (!this.floats.length) return;
      const c = this.ctx;
      c.save();
      c.textAlign = 'center';
      c.textBaseline = 'middle';
      for (const f of this.floats) {
        const lt = clamp(f.life / f.maxLife, 0, 1);
        const pop = f.crit ? 1 + 0.25 * Math.sin(Math.min(1, (1 - lt) * 4) * Math.PI) : 1;
        c.globalAlpha = Math.min(1, lt * 1.6);
        c.font = (f.crit ? '700 ' : '600 ') + Math.round(f.size * pop) + 'px Bahnschrift, "Microsoft YaHei", sans-serif';
        c.lineWidth = 3.5;
        c.strokeStyle = 'rgba(3,5,14,.82)';
        c.strokeText(f.text, f.x, f.y);
        c.fillStyle = f.color;
        c.fillText(f.text, f.x, f.y);
      }
      c.restore();
    }

    drawCursor(now) {
      const c = this.ctx, m = this.input.mouse, t = this.clock;
      let hover = null;
      for (const e of this.enemies) {
        if (!e || e.dead) continue;
        if (Math.hypot(m.x - e.x, m.y - e.y) < e.r + 8) { hover = e; break; }
      }
      const col = hover ? '#ffd27a' : this.weapon.color;
      c.save();
      c.translate(m.x, m.y);
      c.globalCompositeOperation = 'lighter';
      this._glowDraw(0, 0, 9, col, 0.36);
      c.strokeStyle = rgba(col, 0.86);
      c.lineWidth = 1.5;
      c.save();
      c.rotate(t * 1.1);
      for (let k = 0; k < 4; k++) {
        c.beginPath(); c.arc(0, 0, 17, k * TAU / 4 + 0.2, k * TAU / 4 + 0.54); c.stroke();
      }
      c.restore();
      c.strokeStyle = rgba(col, 0.42);
      c.lineWidth = 1;
      c.setLineDash([3, 6]);
      c.beginPath(); c.arc(0, 0, 11, 0, TAU); c.stroke();
      c.setLineDash([]);
      c.strokeStyle = rgba(col, 0.82);
      c.lineWidth = 1.2;
      for (let k = 0; k < 4; k++) {
        c.save(); c.rotate(k * TAU / 4);
        c.beginPath(); c.moveTo(21, 0); c.lineTo(27, 0); c.stroke();
        c.restore();
      }
      c.fillStyle = '#ffffff';
      c.beginPath(); c.arc(0, 0, 1.9, 0, TAU); c.fill();
      if (hover) {
        const r = clamp(hover.r + 12, 22, 66);
        c.save();
        c.rotate(t * 0.5);
        c.strokeStyle = 'rgba(255,210,122,.85)';
        c.lineWidth = 1.6;
        for (let k = 0; k < 4; k++) {
          c.save(); c.rotate(k * TAU / 4 + Math.PI / 4);
          c.beginPath(); c.arc(0, 0, r, -0.28, 0.28); c.stroke();
          c.restore();
        }
        c.restore();
      }
      c.restore();
    }
  }

  window.AstraGame = AstraGame;
})();
