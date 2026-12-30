/* ============================================================
 *  ASTRA ABYSS · 星渊协议
 *  main.js — UI shell, input, screens, HUD & game loop
 * ============================================================ */
(function () {
  'use strict';

  const D = window.AstraData;
  const $ = (sel, root) => (root || document).querySelector(sel);
  const $$ = (sel, root) => Array.from((root || document).querySelectorAll(sel));
  const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
  const pad2 = (n) => String(n).padStart(2, '0');
  const fmt = (n) => Math.round(Number(n) || 0).toLocaleString('en-US');
  const esc = (s) => String(s == null ? '' : s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const mmss = (sec) => {
    const s = Math.max(0, Math.floor(sec || 0));
    return pad2(Math.floor(s / 60)) + ':' + pad2(s % 60);
  };
  const ROMAN = ['I', 'II', 'III', 'IV', 'V'];

  /* ---------------- persistent records ---------------- */
  const store = {
    get(key, fallback) {
      try {
        const v = localStorage.getItem(key);
        if (v === null) return fallback;
        const n = parseInt(v, 10);
        return Number.isFinite(n) ? n : fallback;
      } catch (e) { return fallback; }
    },
    set(key, value) {
      try { localStorage.setItem(key, String(value)); } catch (e) { /* ignore */ }
    }
  };
  const KEY_SCORE = 'astra_abyss_highscore_v1';
  const KEY_WAVE = 'astra_abyss_bestwave_v1';
  const KEY_RUNS = 'astra_abyss_runs_v1';
  const KEY_LOADOUT = 'astra_abyss_loadout_v1';

  let bestScore = store.get(KEY_SCORE, 0);
  let bestWave = store.get(KEY_WAVE, 0);
  let totalRuns = store.get(KEY_RUNS, 0);

  /* ---------------- DOM references ---------------- */
  const stage = $('#stage');
  const canvas = $('#game-canvas');
  const menu = $('#menu');
  const hud = $('#hud');
  const howto = $('#howto');
  const levelup = $('#levelup');
  const pauseEl = $('#pause');
  const gameoverEl = $('#gameover');
  const victoryEl = $('#victory');

  const fxLow = $('#fx-low');
  const fxHurt = $('#fx-hurt');

  const weaponCardsEl = $('#weapon-cards');
  const lvCardsEl = $('#lv-cards');
  const lvLevelEl = $('#lv-level');
  const lvPendingEl = $('#lv-pending');
  const pzUpgradesEl = $('#pz-upgrades');

  const el = {
    startSubWeapon: $('#start-sub-weapon'),
    dockCount: $('#dock-count'),
    menuHighscore: $('#menu-highscore'),
    menuBestwave: $('#menu-bestwave'),
    menuRuns: $('#menu-runs'),
    menuRecordTag: $('#menu-record-tag'),
    menuSpecWeapon: $('#menu-spec-weapon'),
    xpFill: $('#hud-xp-fill'),
    hullText: $('#hud-hull-text'),
    hullFill: $('#hud-hull-fill'),
    shieldRow: $('#hud-shield-row'),
    shieldText: $('#hud-shield-text'),
    shieldBar: $('#hud-shield-bar'),
    shieldFill: $('#hud-shield-fill'),
    wave: $('#hud-wave'),
    time: $('#hud-time'),
    kills: $('#hud-kills'),
    bossHud: $('#hud-boss'),
    bossPhaseLabel: $('#hud-boss-phase-label'),
    bossName: $('#hud-boss-name'),
    bossEn: $('#hud-boss-en'),
    bossFill: $('#hud-boss-fill'),
    bossPhaseName: $('#hud-boss-phase-name'),
    bossPips: $('#hud-boss-pips'),
    bossHp: $('#hud-boss-hp'),
    wavechip: $('#hud-wavechip'),
    chipWave: $('#hud-chip-wave'),
    chipSub: $('#hud-chip-sub'),
    score: $('#hud-score'),
    best: $('#hud-best'),
    weaponIcon: $('#hud-weapon-icon'),
    weaponName: $('#hud-weapon-name'),
    weaponRole: $('#hud-weapon-role'),
    weaponEn: $('#hud-weapon-en'),
    level: $('#hud-level'),
    modlevel: $('#hud-modlevel'),
    statDmg: $('#hud-stat-dmg'),
    statRate: $('#hud-stat-rate'),
    statCrit: $('#hud-stat-crit'),
    comboBadge: $('#hud-combo-badge'),
    combo: $('#hud-combo'),
    comboMult: $('#hud-combo-mult'),
    dash: $('#hud-dash'),
    dashRing: $('#hud-dash-ring'),
    dashState: $('#hud-dash-state'),
    waveBanner: $('#wave-banner'),
    waveToast: $('#wave-toast'),
    bossIntro: $('#boss-intro'),
    biTitle: $('#bi-title'),
    biName: $('#bi-name'),
    biEn: $('#bi-en'),
    biQuote: $('#bi-quote'),
    biPips: $('#bi-pips'),
    bossPhase: $('#boss-phase'),
    bpKicker: $('#bp-kicker'),
    bpMain: $('#bp-main'),
    bpSub: $('#bp-sub'),
    pzUpcount: $('#pz-upcount'),
    pzWeaponIcon: $('#pz-weapon-icon'),
    pzWeaponName: $('#pz-weapon-name'),
    pzWeaponEn: $('#pz-weapon-en'),
    pzWeaponRole: $('#pz-weapon-role'),
    pzModlevel: $('#pz-modlevel'),
    pzLevel: $('#pz-level'),
    pzWave: $('#pz-wave'),
    pzTime: $('#pz-time'),
    pzScore: $('#pz-score'),
    pzHull: $('#pz-hull'),
    pzDmg: $('#pz-dmg'),
    pzCrit: $('#pz-crit')
  };

  /* ---------------- audio + game ---------------- */
  const audio = new window.AstraAudio();
  const game = new window.AstraGame(canvas);
  game.bindAudio(audio);

  let selectedWeapon = 'pulse';
  try {
    const saved = localStorage.getItem(KEY_LOADOUT);
    if (saved && D.WEAPONS[saved]) selectedWeapon = saved;
  } catch (e) { /* ignore */ }
  game.setPreviewWeapon(selectedWeapon);

  let levelLock = false;
  let howtoOpen = false;
  let bannerTimer = 0;
  let toastTimer = 0;
  let bossIntroTimer = 0;
  let bossPhaseTimer = 0;
  let audioReady = false;

  function ensureAudio() {
    if (!audioReady) {
      audioReady = true;
      try { audio.init(); } catch (e) { /* ignore */ }
    } else if (audio.ctx && audio.ctx.state === 'suspended') {
      try { audio.ctx.resume(); } catch (e) { /* ignore */ }
    }
    syncAudioUI();
  }

  function sfx(name) {
    try { audio.play(name); } catch (e) { /* ignore */ }
  }

  /* ---------------- stage scaling ---------------- */
  function fitStage() {
    const s = Math.max(0.15, Math.min(window.innerWidth / 1600, window.innerHeight / 900));
    document.documentElement.style.setProperty('--stage-scale', String(s));
    stage.style.setProperty('--stage-scale', String(s));
  }

  /* ---------------- audio toggles ---------------- */
  function syncAudioUI() {
    $$('[data-toggle]').forEach((btn) => {
      const kind = btn.getAttribute('data-toggle');
      const on = kind === 'sfx' ? audio.sfxOn : (kind === 'music' ? audio.musicOn : true);
      btn.setAttribute('aria-pressed', on ? 'true' : 'false');
      const stateEl = btn.querySelector('.tg-state');
      if (stateEl) stateEl.textContent = on ? 'ON' : 'OFF';
    });
  }

  function toggleAudio(kind) {
    ensureAudio();
    if (kind === 'sfx') {
      audio.setSfx(!audio.sfxOn);
      if (audio.sfxOn) sfx('click');
    } else if (kind === 'music') {
      audio.setMusic(!audio.musicOn);
      if (audio.musicOn) sfx('click');
    }
    syncAudioUI();
  }

  /* ---------------- weapon cards ---------------- */
  function iconSvg(key, cls) {
    return '<svg class="ic' + (cls ? ' ' + cls : '') + '" viewBox="0 0 24 24" aria-hidden="true"><use href="#ic-' + key + '"></use></svg>';
  }

  function renderWeaponCards() {
    weaponCardsEl.innerHTML = D.WEAPON_ORDER.map((id, i) => {
      const w = D.WEAPONS[id];
      const labels = [['power', '火力'], ['rate', '射速'], ['range', '射程'], ['control', '操控']];
      return '<button type="button" class="weapon-card" data-weapon="' + id + '" aria-pressed="false" ' +
        'style="--accent:' + w.color + ';--accent2:' + w.color2 + '">' +
        '<span class="wc-index">' + pad2(i + 1) + '</span>' +
        '<span class="wc-check" aria-hidden="true">' + iconSvg('check') + '</span>' +
        '<span class="wc-top">' +
          '<span class="wc-icon" aria-hidden="true">' + iconSvg(w.id) + '</span>' +
          '<span class="wc-head">' +
            '<b class="wc-name">' + esc(w.name) + '</b>' +
            '<small class="wc-en">' + esc(w.en) + '</small>' +
            '<span class="wc-role">' + esc(w.role) + '</span>' +
          '</span>' +
        '</span>' +
        '<p class="wc-desc">' + esc(w.desc) + '</p>' +
        '<span class="wc-bars">' + labels.map(([k, label]) =>
          '<span class="wc-bar"><em>' + label + '</em><i><b style="width:' + (w.bars[k] * 20) + '%"></b></i></span>'
        ).join('') + '</span>' +
      '</button>';
    }).join('');
  }

  function syncWeaponCards() {
    $$('.weapon-card', weaponCardsEl).forEach((card) => {
      const on = card.getAttribute('data-weapon') === selectedWeapon;
      card.classList.toggle('is-selected', on);
      card.classList.toggle('selected', on);
      card.setAttribute('aria-pressed', on ? 'true' : 'false');
    });
    const idx = Math.max(0, D.WEAPON_ORDER.indexOf(selectedWeapon));
    const w = D.WEAPONS[selectedWeapon];
    el.dockCount.textContent = pad2(idx + 1) + ' / ' + pad2(D.WEAPON_ORDER.length);
    el.startSubWeapon.textContent = w.name;
    el.menuSpecWeapon.textContent = w.en;
  }

  function selectWeapon(id, sound) {
    if (!D.WEAPONS[id]) return;
    selectedWeapon = id;
    game.setPreviewWeapon(id);
    syncWeaponCards();
    store.set(KEY_LOADOUT, id);
    if (sound) sfx('click');
  }

  function cycleWeapon(dir) {
    const i = D.WEAPON_ORDER.indexOf(selectedWeapon);
    const next = D.WEAPON_ORDER[(i + dir + D.WEAPON_ORDER.length) % D.WEAPON_ORDER.length];
    selectWeapon(next, true);
  }

  /* ---------------- record UI ---------------- */
  function syncRecordUI() {
    el.menuHighscore.textContent = fmt(bestScore);
    el.menuBestwave.textContent = pad2(bestWave);
    el.menuRuns.textContent = String(totalRuns);
    el.menuRecordTag.textContent = bestScore > 0 ? 'RECORD LOCKED' : 'STANDBY';
    el.menuRecordTag.classList.toggle('has-record', bestScore > 0);
    el.best.textContent = fmt(bestScore);
  }

  /* ---------------- generic helpers ---------------- */
  function setHidden(node, hidden) {
    if (!node) return;
    if (hidden) {
      if (!node.classList.contains('hidden')) node.classList.add('hidden');
    } else if (node.classList.contains('hidden')) {
      node.classList.remove('hidden');
    }
  }

  function replayClass(node, cls, ms, slot) {
    if (!node) return;
    node.classList.remove(cls);
    void node.offsetWidth;
    node.classList.add(cls);
    if (slot) {
      if (slot.timer) clearTimeout(slot.timer);
      slot.timer = setTimeout(() => node.classList.remove(cls), ms);
    }
  }

  function setFill(node, ratio) {
    if (!node) return;
    const r = clamp(ratio, 0, 1);
    // Inline width + transform:none works with either CSS scaling convention.
    node.style.width = (r * 100).toFixed(2) + '%';
    node.style.transform = 'none';
  }

  function clearInput() {
    if (game.input) {
      game.input.keys.clear();
      game.input.mouseDown = false;
    }
  }

  function blurFocus() {
    const a = document.activeElement;
    if (a && a !== document.body && typeof a.blur === 'function') a.blur();
  }

  /* ---------------- level-up ---------------- */
  function renderLevelCards(choices, weapon) {
    const run = game.run;
    lvCardsEl.innerHTML = choices.map((card, i) => {
      const rar = D.RARITIES[card.rarity] || D.RARITIES.common;
      const prev = (run && run.upgrades && run.upgrades[card.id]) || 0;
      const next = prev + 1;
      const maxPips = Math.min(5, card.max || 1);
      let pips = '';
      if (card.max && card.max <= 5) {
        for (let k = 0; k < maxPips; k++) {
          pips += '<i class="' + (k < prev ? 'on' : (k === prev ? 'next' : '')) + '"></i>';
        }
      } else {
        pips = '<i class="on"></i><i class="next"></i>';
      }
      const rankTxt = prev > 0 ? 'Lv.' + prev + ' <em>→</em> Lv.' + Math.min(card.max || 99, next) : '<b>NEW</b> MODULE';
      const iconKey = D.WEAPONS[card.icon] ? card.icon : card.icon;
      return '<button type="button" class="upgrade-card rarity-' + card.rarity + '" data-index="' + i + '" ' +
        'style="--rarity:' + rar.color + ';--rcolor:' + rar.color + ';--accent:' + rar.color + '">' +
        '<span class="uc-top">' +
          '<span class="uc-rarity"><i></i>' + rar.label + ' <em>// ' + rar.en + '</em></span>' +
          '<span class="uc-tag">' + esc(card.tag || '模块') + '</span>' +
          '<span class="uc-key"><kbd>' + (i + 1) + '</kbd></span>' +
        '</span>' +
        '<span class="uc-icon" aria-hidden="true">' + iconSvg(iconKey) + '</span>' +
        '<span class="uc-body">' +
          '<span class="uc-name">' + esc(card.name) + '</span>' +
          '<span class="uc-en">' + esc(card.en) + '</span>' +
          '<span class="uc-line"></span>' +
          '<span class="uc-desc">' + (card.desc || '') + '</span>' +
          '<span class="uc-rank"><span class="uc-pips">' + pips + '</span><span class="uc-rank-txt">' + rankTxt + '</span></span>' +
        '</span>' +
        '<span class="uc-foot"><span class="uc-cta">选择强化 ' + iconSvg('arrow-right') + '</span><span class="uc-hint">INSTALL MODULE</span></span>' +
      '</button>';
    }).join('');
  }

  function chooseLevel(index) {
    if (levelLock || game.state !== 'levelup') return;
    const card = lvCardsEl.querySelector('.upgrade-card[data-index="' + index + '"]');
    if (!card) return;
    levelLock = true;
    card.classList.add('chosen');
    sfx('select');
    setTimeout(() => {
      const ok = game.chooseUpgrade(index);
      if (!ok) levelLock = false;
    }, 170);
  }

  /* ---------------- pause summary ---------------- */
  function fillPauseSummary(snap) {
    if (!snap || !snap.weapon) return;
    const w = snap.weapon;
    el.pzWeaponIcon.setAttribute('href', '#ic-' + w.id);
    el.pzWeaponName.textContent = w.name;
    el.pzWeaponEn.textContent = w.en;
    el.pzWeaponRole.textContent = w.role;
    el.pzModlevel.textContent = 'Lv.' + (w.modLevel || 0);
    el.pzLevel.textContent = pad2(snap.level);
    el.pzWave.textContent = pad2(snap.wave);
    el.pzTime.textContent = mmss(snap.time);
    el.pzScore.textContent = fmt(snap.score);
    el.pzHull.textContent = Math.ceil(snap.hull) + ' / ' + Math.round(snap.maxHull);
    el.pzDmg.textContent = '×' + ((snap.stats && snap.stats.damage) || 1).toFixed(2);
    el.pzCrit.textContent = Math.round(((snap.stats && snap.stats.critChance) || 0.06) * 100) + '%';
    $$('.pz-weapon').forEach((n) => n.style.setProperty('--accent', w.color));

    const chips = [];
    const mods = snap.weaponMods || {};
    const ups = snap.upgrades || {};
    Object.keys(ups).forEach((id) => {
      const def = D.UPGRADE_MAP[id];
      if (!def || !ups[id]) return;
      const rar = D.RARITIES[def.rarity] || D.RARITIES.common;
      chips.push({ def, rank: ups[id], color: def.weapon ? w.color : rar.color });
    });
    // weapon mods are also in upgrades, avoid double-adding if data lacked a map entry
    Object.keys(mods).forEach((id) => {
      if (D.UPGRADE_MAP[id]) return;
      chips.push({ def: { name: id, en: '' }, rank: mods[id], color: w.color });
    });
    // weapon-specific modules first, then general by rarity
    const order = { common: 0, rare: 1, epic: 2, legend: 3 };
    chips.sort((a, b) => {
      const aw = a.def.weapon ? 0 : 1, bw = b.def.weapon ? 0 : 1;
      if (aw !== bw) return aw - bw;
      return (order[a.def.rarity] || 0) - (order[b.def.rarity] || 0);
    });
    el.pzUpcount.textContent = chips.length + ' MODULE' + (chips.length === 1 ? '' : 'S');
    if (!chips.length) {
      pzUpgradesEl.innerHTML = '<div class="pz-empty">尚未装载强化模块 <em>// NO MODULES INSTALLED</em></div>';
    } else {
      pzUpgradesEl.innerHTML = chips.map((c) =>
        '<span class="upgrade-chip" style="--accent:' + c.color + '">' +
          '<i class="chip-dot"></i>' +
          '<span class="chip-name">' + esc(c.def.name) + '</span>' +
          '<b class="chip-rank">×' + c.rank + '</b>' +
        '</span>'
      ).join('');
    }
  }

  /* ---------------- end screens ---------------- */
  function endStat(label, en, value, accent) {
    return '<div class="stat-cell' + (accent ? ' stat-cell-accent' : '') + '">' +
      '<span class="sc-k">' + label + ' <em>// ' + en + '</em></span>' +
      '<b class="sc-v">' + value + '</b>' +
    '</div>';
  }

  function buildEndScreen(isVictory, snap) {
    const score = Math.round(snap.score || 0);
    const prevBest = bestScore;
    const isRecord = score > prevBest;
    if (score > bestScore) { bestScore = score; store.set(KEY_SCORE, bestScore); }
    if (snap.wave > bestWave) { bestWave = snap.wave; store.set(KEY_WAVE, bestWave); }
    syncRecordUI();

    const weapon = snap.weapon || D.WEAPONS[selectedWeapon];
    const statsHTML =
      endStat('最终得分', 'FINAL SCORE', fmt(score), true) +
      endStat('抵达波次', 'WAVE REACHED', pad2(snap.wave) + (isVictory ? ' / 15' : '')) +
      endStat('击杀数', 'ELIMINATIONS', fmt(snap.kills)) +
      endStat('存活时间', 'SURVIVAL TIME', mmss(snap.time)) +
      endStat('机体等级', 'LEVEL', pad2(snap.level)) +
      endStat('最高连杀', 'MAX COMBO', String(snap.maxCombo || 0));

    const recordHTML = isRecord
      ? '<div class="end-record"><span class="er-glow"></span>' + iconSvg('trophy') +
        '<span class="er-cn">新纪录</span><span class="er-en">NEW RECORD</span></div>'
      : '<div class="end-best">历史最高 <b>' + fmt(bestScore) + '</b> <em>// PERSONAL BEST</em></div>';

    const quote = isVictory
      ? '「深渊退潮，群星重新发光。你的呼号已被写入星图。」'
      : '「信号中断于星区 7G。但每一次坠毁，都会留下更精准的航线。」';

    const actions = isVictory
      ? '<button type="button" class="btn btn-primary end-btn" data-action="continue-endless"><span class="btn-shine" aria-hidden="true"></span><span class="bg-body"><span class="bg-main">继续深入</span><span class="bg-sub">CONTINUE INTO THE ABYSS</span></span>' + iconSvg('arrow-right') + '</button>' +
        '<button type="button" class="btn btn-ghost end-btn" data-action="to-menu"><span class="bg-body"><span class="bg-main">返回主菜单</span><span class="bg-sub">MAIN MENU</span></span></button>'
      : '<button type="button" class="btn btn-primary end-btn" data-action="restart-run"><span class="btn-shine" aria-hidden="true"></span><span class="bg-body"><span class="bg-main">再次出击</span><span class="bg-sub">REDEPLOY · SAME LOADOUT</span></span><span class="bs-key"><kbd>ENTER</kbd></span></button>' +
        '<button type="button" class="btn btn-secondary end-btn" data-action="change-loadout"><span class="bg-body"><span class="bg-main">更换配置</span><span class="bg-sub">CHANGE LOADOUT</span></span></button>' +
        '<button type="button" class="btn btn-ghost end-btn" data-action="to-menu"><span class="bg-body"><span class="bg-main">返回主菜单</span><span class="bg-sub">MAIN MENU</span></span></button>';

    const html =
      '<div class="end-panel ' + (isVictory ? 'victory-panel' : 'gameover-panel') + '" style="--accent:' + weapon.color + ';--accent2:' + weapon.color2 + '">' +
        '<div class="end-glow" aria-hidden="true"></div>' +
        '<div class="end-head">' +
          '<div class="end-kicker"><span class="ek-line"></span>' + (isVictory ? 'SECTOR CLEARED // 最终捷报' : 'SIGNAL LOST // 作战失败') + '<span class="ek-line"></span></div>' +
          '<div class="end-emblem" aria-hidden="true">' + iconSvg(isVictory ? 'trophy' : 'skull') + '</div>' +
          '<h2 class="end-title">' + (isVictory ? '星区已净化' : '机体信号丢失') + '</h2>' +
          '<div class="end-en">' + (isVictory ? 'ABYSS SOVEREIGN DESTROYED' : 'VANGUARD-07 OFFLINE') + '</div>' +
          '<p class="end-quote">' + quote + '</p>' +
        '</div>' +
        recordHTML +
        '<div class="end-stats">' + statsHTML + '</div>' +
        '<div class="end-loadout"><span class="el-k">出击武装 <em>// LOADOUT</em></span>' + iconSvg(weapon.id) + '<b>' + esc(weapon.name) + '</b><span class="el-en">' + esc(weapon.en) + '</span><span class="el-div">·</span><span>改装 Lv.' + (weapon.modLevel || 0) + '</span></div>' +
        '<div class="end-actions">' + actions + '</div>' +
        '<div class="end-foot"><span>ASTRA ABYSS // VANGUARD PROGRAM</span><span>SECTOR 7G · AFTER-ACTION REPORT</span></div>' +
      '</div>';

    const target = isVictory ? victoryEl : gameoverEl;
    target.innerHTML = html;
    setHidden(gameoverEl, !isVictory ? false : true);
    setHidden(victoryEl, isVictory ? false : true);
    setHidden(hud, true);
    setHidden(levelup, true);
    setHidden(pauseEl, true);
    blurFocus();
    if (isRecord) {
      setTimeout(() => { if (game.state === (isVictory ? 'victory' : 'gameover')) sfx('new_record'); }, 500);
    }
  }

  function formatEventBonus(bonus) {
    return '+' + fmt(bonus);
  }

  /* ---------------- flow functions ---------------- */
  function syncStage() {
    const st = game.state;
    stage.className = 'state-' + st + (st === 'playing' ? ' playing' : '') + (snapshotLow ? ' low-hull' : '');
  }
  let snapshotLow = false;

  function closeAllOverlays() {
    setHidden(howto, true); howtoOpen = false;
    setHidden(levelup, true);
    setHidden(pauseEl, true);
    setHidden(gameoverEl, true);
    setHidden(victoryEl, true);
    levelup.classList.remove('active');
  }

  function startRun(weaponId) {
    ensureAudio();
    const id = D.WEAPONS[weaponId] ? weaponId : selectedWeapon;
    selectedWeapon = id;
    game.setPreviewWeapon(id);
    syncWeaponCards();
    closeAllOverlays();
    levelLock = false;
    totalRuns += 1;
    store.set(KEY_RUNS, totalRuns);
    syncRecordUI();
    clearInput();
    blurFocus();
    audio.setDuck(1, false);
    game.startRun(id);
    if (game.state === 'playing') sfx('select');
  }

  function goMenu() {
    closeAllOverlays();
    clearInput();
    blurFocus();
    game.enterMenu();
    syncRecordUI();
    syncWeaponCards();
    sfx('click');
  }

  function pauseGame() {
    if (game.state !== 'playing') return;
    game.pause();
    clearInput();
    blurFocus();
    fillPauseSummary(game.getSnapshot());
    setHidden(pauseEl, false);
    sfx('pause');
  }

  function resumeGame() {
    if (game.state !== 'paused') return;
    setHidden(pauseEl, true);
    clearInput();
    blurFocus();
    game.resume();
    sfx('resume');
  }

  function restartFromPause() {
    const id = game.weaponId || selectedWeapon;
    startRun(id);
  }

  function continueEndless() {
    if (game.state !== 'victory') return;
    setHidden(victoryEl, true);
    clearInput();
    blurFocus();
    game.continueEndless();
    sfx('select');
  }

  function openHowto() {
    ensureAudio();
    howtoOpen = true;
    setHidden(howto, false);
    sfx('click');
  }
  function closeHowto() {
    howtoOpen = false;
    setHidden(howto, true);
    sfx('click');
  }

  /* ---------------- hooks ---------------- */
  game.setHooks({
    onLevelUp(payload) {
      setHidden(pauseEl, true);
      setHidden(gameoverEl, true);
      setHidden(victoryEl, true);
      setHidden(levelup, false);
      clearInput();
      levelLock = false;
      lvLevelEl.textContent = pad2(payload.level);
      if (payload.pending > 1) {
        lvPendingEl.textContent = '连续强化 ×' + payload.pending;
        setHidden(lvPendingEl, false);
      } else {
        setHidden(lvPendingEl, true);
      }
      renderLevelCards(payload.choices, payload.weapon);
      void lvCardsEl.offsetWidth;
    },
    onLevelUpEnd() {
      setHidden(levelup, true);
      levelLock = false;
      clearInput();
      blurFocus();
    },
    onGameOver(snap) {
      buildEndScreen(false, snap);
    },
    onVictory(snap) {
      buildEndScreen(true, snap);
    },
    onWaveBanner(info) {
      const nstr = pad2(info.wave);
      const boss = !!info.boss;
      el.waveBanner.classList.toggle('wb-alert', boss);
      el.waveBanner.innerHTML =
        '<div class="wb-line"></div>' +
        '<div class="wb-kicker">' + (boss ? '⚠ BOSS SIGNAL // 首领波次' : 'SECTOR 7G // HOSTILE SIGNAL') + '</div>' +
        '<div class="wb-main"><span class="wb-en">WAVE</span> <span class="wb-num">' + nstr + '</span></div>' +
        '<div class="wb-sub">' + esc(info.sub || '') + '</div>' +
        '<div class="wb-line"></div>';
      if (!el.waveBanner._timerRef) el.waveBanner._timerRef = { timer: 0 };
      replayClass(el.waveBanner, 'show', 2700, el.waveBanner._timerRef);
    },
    onWaveClear(info) {
      el.waveToast.innerHTML =
        '<span class="wt-kicker">WAVE ' + pad2(info.wave) + ' CLEAR</span>' +
        '<b class="wt-bonus">+' + fmt(info.bonus) + '</b>' +
        '<span class="wt-sub">区域肃清 · 奖励入账</span>';
      if (!el.waveToast._timerRef) el.waveToast._timerRef = { timer: 0 };
      replayClass(el.waveToast, 'show', 1700, el.waveToast._timerRef);
    },
    onBossIntro(info) {
      // the boss cinematic takes over from the wave banner
      if (el.waveBanner._timerRef) clearTimeout(el.waveBanner._timerRef.timer);
      if (el.waveToast._timerRef) clearTimeout(el.waveToast._timerRef.timer);
      el.waveBanner.classList.remove('show');
      el.waveToast.classList.remove('show');
      el.bossIntro.style.setProperty('--boss-color', info.color || '#ffb454');
      el.bossIntro.style.setProperty('--boss-accent', info.accent || '#67e8ff');
      el.biTitle.textContent = info.title || '第一阶段 · 星环哨兵';
      el.biName.textContent = info.name || '';
      el.biEn.textContent = info.en || '';
      el.biQuote.textContent = info.quote || '';
      el.biPips.innerHTML = '<i class="on"></i><i></i><i></i>';
      if (!el.bossIntro._timerRef) el.bossIntro._timerRef = { timer: 0 };
      replayClass(el.bossIntro, 'show', 3000, el.bossIntro._timerRef);
    },
    onBossPhase(info) {
      const phase = info.phase || 2;
      el.bossPhase.style.setProperty('--boss-color', info.color || '#ffb454');
      el.bossPhase.style.setProperty('--boss-accent', info.accent || '#67e8ff');
      el.bpKicker.textContent = (info.name || '首领') + ' // ' + (info.en || '');
      el.bpMain.innerHTML = 'PHASE ' + (ROMAN[phase - 1] || phase) + ' <em>//</em> ' + esc(info.phaseName || '');
      el.bpSub.textContent = 'PHASE TRANSITION · 形态重组中';
      if (!el.bossPhase._timerRef) el.bossPhase._timerRef = { timer: 0 };
      replayClass(el.bossPhase, 'show', 2400, el.bossPhase._timerRef);
    },
    onBossPhaseReady(info) {
      // keep the boss HUD's phase data fresh; banner handles the drama
    },
    onBossDefeated(info) {
      // lightweight acknowledgement while the wave-clear toast arrives
      if (info && info.name) {
        // no dedicated overlay here; canvas explosion + clear toast carry the moment
      }
    }
  });

  /* ---------------- mouse / pointer input ---------------- */
  function updateMouseFromEvent(e) {
    const r = canvas.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) return;
    game.input.mouse.x = clamp((e.clientX - r.left) / r.width * 1600, 0, 1600);
    game.input.mouse.y = clamp((e.clientY - r.top) / r.height * 900, 0, 900);
  }

  window.addEventListener('pointermove', (e) => {
    updateMouseFromEvent(e);
  }, { passive: true });

  canvas.addEventListener('pointerdown', (e) => {
    if (e.button !== 0) return;
    ensureAudio();
    updateMouseFromEvent(e);
    if (game.state === 'playing') {
      game.input.mouseDown = true;
      e.preventDefault();
    }
  });

  window.addEventListener('pointerup', (e) => {
    if (e.button === 0) game.input.mouseDown = false;
  });
  window.addEventListener('pointercancel', () => { game.input.mouseDown = false; });
  window.addEventListener('contextmenu', (e) => {
    if (stage.contains(e.target)) e.preventDefault();
  });

  window.addEventListener('pointerdown', (e) => {
    ensureAudio();
    const btn = e.target.closest ? e.target.closest('button, .weapon-card') : null;
    if (btn && !btn.disabled) sfx('click');
  }, true);

  stage.addEventListener('pointerover', (e) => {
    const t = e.target.closest ? e.target.closest('button, .weapon-card') : null;
    if (t) sfx('hover');
  });

  /* ---------------- click actions (event delegation) ---------------- */
  stage.addEventListener('click', (e) => {
    const weaponBtn = e.target.closest ? e.target.closest('.weapon-card') : null;
    if (weaponBtn && weaponCardsEl.contains(weaponBtn)) {
      selectWeapon(weaponBtn.getAttribute('data-weapon'), false);
      return;
    }
    const upBtn = e.target.closest ? e.target.closest('.upgrade-card') : null;
    if (upBtn && lvCardsEl.contains(upBtn)) {
      chooseLevel(parseInt(upBtn.getAttribute('data-index'), 10));
      return;
    }
    const toggle = e.target.closest ? e.target.closest('[data-toggle]') : null;
    if (toggle) {
      toggleAudio(toggle.getAttribute('data-toggle'));
      return;
    }
    const actEl = e.target.closest ? e.target.closest('[data-action]') : null;
    if (!actEl) return;
    const action = actEl.getAttribute('data-action');
    blurFocus();
    switch (action) {
      case 'start': startRun(selectedWeapon); break;
      case 'howto': openHowto(); break;
      case 'close-howto': closeHowto(); break;
      case 'pause': pauseGame(); break;
      case 'resume': resumeGame(); break;
      case 'restart': restartFromPause(); break;
      case 'menu': goMenu(); break;
      case 'continue-endless': continueEndless(); break;
      case 'restart-run': startRun(selectedWeapon); break;
      case 'change-loadout': goMenu(); break;
      case 'to-menu': goMenu(); break;
    }
  });

  howto.addEventListener('click', (e) => {
    if (e.target === howto) closeHowto();
  });

  /* ---------------- keyboard ---------------- */
  const MOVE_CODES = ['KeyW', 'KeyA', 'KeyS', 'KeyD', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'];

  window.addEventListener('keydown', (e) => {
    ensureAudio();
    const code = e.code;

    if (howtoOpen) {
      if (code === 'Escape' || code === 'Enter') {
        e.preventDefault();
        closeHowto();
      }
      return;
    }

    const st = game.state;

    if (st === 'menu') {
      const digit = /^(Digit|Numpad)([1-5])$/.exec(code);
      if (digit) {
        e.preventDefault();
        selectWeapon(D.WEAPON_ORDER[parseInt(digit[2], 10) - 1], true);
        return;
      }
      if (code === 'KeyA' || code === 'ArrowLeft') { e.preventDefault(); cycleWeapon(-1); return; }
      if (code === 'KeyD' || code === 'ArrowRight') { e.preventDefault(); cycleWeapon(1); return; }
      if (code === 'Enter' && !e.repeat) {
        e.preventDefault();
        startRun(selectedWeapon);
      }
      return;
    }

    if (st === 'levelup') {
      const d = /^(Digit|Numpad)([1-3])$/.exec(code);
      if (d) {
        e.preventDefault();
        if (!e.repeat) chooseLevel(parseInt(d[2], 10) - 1);
      } else if (code === 'Space') {
        e.preventDefault();
      }
      return;
    }

    if (st === 'gameover' || st === 'victory') {
      if (code === 'Enter' && !e.repeat && st === 'gameover') {
        e.preventDefault();
        startRun(selectedWeapon);
      }
      return;
    }

    if (code === 'Escape' || code === 'KeyP') {
      if (st === 'playing') {
        e.preventDefault();
        pauseGame();
      } else if (st === 'paused') {
        e.preventDefault();
        resumeGame();
      }
      return;
    }

    if (st === 'paused') return;

    if (st === 'playing') {
      if (code === 'Space') {
        e.preventDefault();
        if (!e.repeat) game.tryDash();
        return;
      }
      if (MOVE_CODES.includes(code)) {
        e.preventDefault();
        game.input.keys.add(code);
      }
    }
  });

  window.addEventListener('keyup', (e) => {
    game.input.keys.delete(e.code);
  });

  function loseFocus() {
    clearInput();
    if (game.state === 'playing') pauseGame();
  }
  window.addEventListener('blur', loseFocus);
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) loseFocus();
  });

  window.addEventListener('resize', fitStage);

  /* ---------------- HUD update (cached) ---------------- */
  const cache = {};
  function setText(node, key, value) {
    if (!node) return;
    if (cache[key] === value) return;
    cache[key] = value;
    node.textContent = value;
  }
  function setAttr(node, key, attr, value) {
    if (!node) return;
    if (cache[key] === value) return;
    cache[key] = value;
    node.setAttribute(attr, value);
  }
  function setClass(node, key, cls, on) {
    if (!node) return;
    const k = key + ':' + cls;
    if (cache[k] === on) return;
    cache[k] = on;
    node.classList.toggle(cls, on);
  }

  let bossPhaseLabelCache = '';

  function updateHud(now) {
    const snap = game.getSnapshot();
    const st = snap.state;

    setHidden(menu, st !== 'menu');
    const hudVisible = st === 'playing' || st === 'paused' || st === 'levelup' || st === 'dying';
    setHidden(hud, !hudVisible);
    setHidden(pauseEl, st !== 'paused');
    setHidden(levelup, st !== 'levelup');
    setHidden(gameoverEl, st !== 'gameover');
    setHidden(victoryEl, st !== 'victory');
    if (howtoOpen && st !== 'menu') closeHowto();

    snapshotLow = !!snap.lowHull && (st === 'playing' || st === 'levelup');
    stage.className = 'state-' + st + (st === 'playing' ? ' playing' : '') + (snapshotLow ? ' low-hull' : '');

    // combat glare overlays
    if (fxHurt) fxHurt.style.opacity = String(clamp(snap.hurtFlash || 0, 0, 1) * 0.82);
    setClass(fxLow, 'fxlow', 'active', snapshotLow);

    if (!hudVisible) return;

    // bars
    setFill(el.xpFill, snap.xp / Math.max(1, snap.xpNext));
    setFill(el.hullFill, snap.hull / Math.max(1, snap.maxHull));
    setText(el.hullText, 'hullText', Math.ceil(Math.max(0, snap.hull)) + ' / ' + Math.round(snap.maxHull));
    const hasShield = snap.maxShield > 0;
    setHidden(el.shieldRow, !hasShield);
    setHidden(el.shieldBar, !hasShield);
    if (hasShield) {
      setText(el.shieldText, 'shieldText', Math.ceil(Math.max(0, snap.shield)) + ' / ' + Math.round(snap.maxShield));
      setFill(el.shieldFill, snap.shield / Math.max(1, snap.maxShield));
    }
    setText(el.wave, 'wave', pad2(snap.wave));
    setText(el.time, 'time', mmss(snap.time));
    setText(el.kills, 'kills', String(snap.kills));
    setText(el.score, 'score', fmt(snap.score));
    setText(el.best, 'best', fmt(bestScore));
    setText(el.level, 'level', pad2(snap.level));
    setText(el.modlevel, 'modlevel', 'Lv.' + (snap.weapon.modLevel || 0));
    setAttr(el.weaponIcon, 'weaponIcon', 'href', '#ic-' + snap.weapon.id);
    setText(el.weaponName, 'weaponName', snap.weapon.name);
    setText(el.weaponRole, 'weaponRole', snap.weapon.role);
    setText(el.weaponEn, 'weaponEn', snap.weapon.en);
    setText(el.statDmg, 'statDmg', '×' + (snap.stats ? snap.stats.damage : 1).toFixed(2));
    setText(el.statRate, 'statRate', '×' + (snap.stats ? snap.stats.fireRate : 1).toFixed(2));
    setText(el.statCrit, 'statCrit', Math.round((snap.stats ? snap.stats.critChance : 0.06) * 100) + '%');
    setClass(el.hudPanel, 'hudpanel', 'low', snapshotLow);

    // boss HUD / wave chip
    const boss = snap.boss;
    setHidden(el.bossHud, !boss);
    setHidden(el.wavechip, !!boss);
    if (boss) {
      const frac = clamp(boss.hp / Math.max(1, boss.maxHp), 0, 1);
      setFill(el.bossFill, frac);
      setText(el.bossName, 'bossName', boss.name);
      setText(el.bossEn, 'bossEn', boss.en);
      setText(el.bossHp, 'bossHp', fmt(Math.max(0, boss.hp)) + ' / ' + fmt(boss.maxHp));
      const phase = clamp(boss.phase || 1, 1, 3);
      const pLabel = 'PHASE ' + (ROMAN[phase - 1] || phase) + ' / III';
      setText(el.bossPhaseLabel, 'bossPhaseLabel', pLabel);
      setText(el.bossPhaseName, 'bossPhaseName', (boss.phases && boss.phases[phase - 1]) || '');
      const pipKey = boss.name + '|' + phase;
      if (cache.bossPips !== pipKey) {
        cache.bossPips = pipKey;
        $$('i', el.bossPips).forEach((p, i) => {
          p.classList.toggle('on', i === phase - 1);
          p.classList.toggle('done', i < phase - 1);
          p.classList.toggle('active', i === phase - 1);
        });
      }
      const bossStyle = boss.color + '|' + boss.accent;
      if (cache.bossStyle !== bossStyle) {
        cache.bossStyle = bossStyle;
        el.bossHud.style.setProperty('--boss-color', boss.color || '#ffb454');
        el.bossHud.style.setProperty('--boss-accent', boss.accent || '#67e8ff');
        el.bossHud.style.setProperty('--accent', boss.color || '#ffb454');
      }
      setClass(el.bossHud, 'bosshud', 'transitioning', !!boss.transitioning);
      setClass(el.bossHud, 'bosshud', 'phase-shift', !!boss.transitioning);
    } else {
      cache.bossPips = 'none';
      setText(el.chipWave, 'chipWave', pad2(snap.wave));
      const sub = snap.waveState === 'intermission' ? 'SECTOR 7G · 区域肃清' : 'SECTOR 7G · 作战中';
      setText(el.chipSub, 'chipSub', sub);
    }

    // combo
    const comboOn = snap.combo >= 2;
    setHidden(el.comboBadge, !comboOn);
    if (comboOn) {
      setText(el.combo, 'combo', String(snap.combo));
      setText(el.comboMult, 'comboMult', '×' + (snap.comboMult || 1).toFixed(2));
      const ratio = clamp((snap.comboTimer || 0) / 3.2, 0, 1);
      if (cache.comboRatio !== ratio.toFixed(2)) {
        cache.comboRatio = ratio.toFixed(2);
        el.comboBadge.style.setProperty('--combo-ratio', cache.comboRatio);
        el.comboBadge.classList.toggle('hot', snap.combo >= 12);
      }
    }

    // dash
    const dashP = clamp(snap.dashProgress == null ? 1 : snap.dashProgress, 0, 1);
    if (cache.dashP !== dashP.toFixed(3)) {
      cache.dashP = dashP.toFixed(3);
      if (el.dashRing) {
        const C = 2 * Math.PI * 27;
        el.dashRing.style.strokeDasharray = C.toFixed(2);
        el.dashRing.style.strokeDashoffset = (C * (1 - dashP)).toFixed(2);
        el.dashRing.style.transform = 'rotate(-90deg)';
        el.dashRing.style.transformOrigin = '32px 32px';
      }
      el.dash.style.setProperty('--dash-progress', String(dashP));
    }
    setText(el.dashState, 'dashState', snap.dashReady ? 'READY' : ('CHARGE ' + (snap.dashProgress >= 1 ? '0.0' : ((1 - dashP) * (snap.dashMax || 1.6)).toFixed(1)) + 's'));
    setClass(el.dash, 'dash', 'ready', !!snap.dashReady);

    // update menu record if state changes outside explicit hooks
    if (st === 'menu' && cache.menuRecordVersion !== bestScore + ':' + bestWave + ':' + totalRuns) {
      cache.menuRecordVersion = bestScore + ':' + bestWave + ':' + totalRuns;
      syncRecordUI();
    }
  }
  const hudPanel = null; // (placeholder kept for readability; panel classes are styled via #hud)
  el.hudPanel = $('#hud .hull-panel');

  /* ---------------- boot ---------------- */
  function boot() {
    fitStage();
    renderWeaponCards();
    syncWeaponCards();
    syncRecordUI();
    syncAudioUI();
    game.enterMenu();
    game.input.mouse.x = 800;
    game.input.mouse.y = 430;

    let last = performance.now();
    function frame(now) {
      requestAnimationFrame(frame);
      const dt = Math.min(0.05, Math.max(0, (now - last) / 1000));
      last = now;
      try {
        game.update(dt);
        game.render(now);
        updateHud(now);
      } catch (err) {
        // surface unexpected runtime failures in the console without killing the loop
        if (!window.__astraErrorLogged) {
          window.__astraErrorLogged = true;
          console.error('[ASTRA ABYSS] runtime error:', err);
        }
      }
    }
    requestAnimationFrame(frame);
  }

  window.__ASTRA__ = {
    game, audio,
    startRun, pauseGame, resumeGame, restartRun: restartFromPause,
    chooseUpgrade: chooseLevel, selectWeapon, goMenu, continueEndless,
    get bestScore() { return bestScore; }
  };

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
  else boot();
})();
