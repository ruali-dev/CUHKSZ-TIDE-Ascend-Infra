/* ============================================================
 *  ASTRA ABYSS · 星渊协议
 *  data.js — weapons, upgrade cards, enemy & boss definitions
 * ============================================================ */
(function () {
  'use strict';

  const RARITIES = {
    common: { key: 'common', label: '常规', en: 'COMMON', color: '#8cb6d8', weight: 56 },
    rare:   { key: 'rare',   label: '稀有', en: 'RARE',   color: '#54e2ff', weight: 29 },
    epic:   { key: 'epic',   label: '史诗', en: 'EPIC',   color: '#c493ff', weight: 12 },
    legend: { key: 'legend', label: '传奇', en: 'LEGEND', color: '#ffcf70', weight: 3 }
  };

  const WEAPON_ORDER = ['pulse', 'scatter', 'rail', 'arc', 'swarm'];

  const WEAPONS = {
    pulse: {
      id: 'pulse', name: '脉冲加农炮', en: 'PULSE CANNON', role: '均衡 · 连射',
      color: '#52e6ff', color2: '#9d7dff',
      desc: '高射速脉冲能量弹，弹道稳定、手感顺滑，适合任何战局。',
      bars: { power: 3, rate: 5, range: 4, control: 5 }
    },
    scatter: {
      id: 'scatter', name: '裂变霰射炮', en: 'FISSION SCATTER', role: '近战 · 爆发',
      color: '#ffb454', color2: '#ff6657',
      desc: '近距离喷射灼热弹丸，贴身作战可打出毁灭性爆发。',
      bars: { power: 5, rate: 2, range: 2, control: 3 }
    },
    rail: {
      id: 'rail', name: '轨道磁矛', en: 'ORBITAL LANCE', role: '远程 · 穿透',
      color: '#b78dff', color2: '#5bc8ff',
      desc: '蓄能轨道长矛贯穿整条战线，对重甲与首领造成致命打击。',
      bars: { power: 5, rate: 2, range: 5, control: 3 }
    },
    arc: {
      id: 'arc', name: '链式电弧', en: 'ARC TESLA', role: '连锁 · 控制',
      color: '#6fdcff', color2: '#c28bff',
      desc: '释放自动索敌的链式电弧，在敌群之间跳跃并施加感电。',
      bars: { power: 3, rate: 4, range: 4, control: 4 }
    },
    swarm: {
      id: 'swarm', name: '蜂群导弹', en: 'HIVE SWARM', role: '追踪 · 范围',
      color: '#88f0a8', color2: '#ffd166',
      desc: '发射自动追踪的蜂群导弹，以范围爆炸清空密集敌群。',
      bars: { power: 4, rate: 2, range: 5, control: 5 }
    }
  };

  /* Each card's apply() mutates the run / player directly. */
  const U = [];

  /* ---------------- GENERAL UPGRADES ---------------- */
  U.push(
    { id: 'dmg_core', name: '高能弹头', en: 'HE CATALYST', tag: '火力', rarity: 'common', max: 5, icon: 'damage',
      desc: '所有伤害 <b>+15%</b>。', apply(run) { run.stats.damage *= 1.15; } },

    { id: 'rate_core', name: '超频回路', en: 'OVERCLOCK LOOP', tag: '火力', rarity: 'common', max: 5, icon: 'rate',
      desc: '全武器射速 <b>+12%</b>。', apply(run) { run.stats.fireRate *= 1.12; } },

    { id: 'armor_core', name: '纳米装甲', en: 'NANO PLATING', tag: '生存', rarity: 'common', max: 5, icon: 'armor',
      desc: '最大装甲 <b>+25</b>，并立即修复 25 点装甲。', apply(run, p) { p.maxHull += 25; p.hull = Math.min(p.maxHull, p.hull + 25); } },

    { id: 'thruster_core', name: '离子推进器', en: 'ION THRUSTERS', tag: '机动', rarity: 'common', max: 4, icon: 'speed',
      desc: '飞船移动速度 <b>+9%</b>。', apply(run) { run.stats.speed *= 1.09; } },

    { id: 'magnet_core', name: '引力回收器', en: 'TRACTOR ARRAY', tag: '辅助', rarity: 'common', max: 3, icon: 'magnet',
      desc: '拾取范围 <b>+40%</b>，经验获取 <b>+10%</b>。', apply(run) { run.stats.pickup *= 1.4; run.stats.xpMult *= 1.10; } },

    { id: 'dash_core', name: '矢量喷口', en: 'VECTOR NOZZLE', tag: '机动', rarity: 'common', max: 4, icon: 'dash',
      desc: '相位冲刺冷却 <b>-14%</b>，冲刺无敌时间 <b>+0.05 秒</b>。', apply(run) { run.stats.dashCdMult *= 0.86; run.stats.dashInvuln += 0.05; } },

    { id: 'size_core', name: '重弹扩容', en: 'HEAVY ROUNDS', tag: '火力', rarity: 'common', max: 3, icon: 'size',
      desc: '弹体体积 <b>+14%</b>，所有伤害 <b>+6%</b>。', apply(run) { run.stats.size *= 1.14; run.stats.damage *= 1.06; } },

    { id: 'crit_core', name: '精准火控', en: 'TARGETING AI', tag: '火力', rarity: 'rare', max: 5, icon: 'crit',
      desc: '暴击率 <b>+7%</b>。', apply(run) { run.stats.critChance += 0.07; } },

    { id: 'critdmg_core', name: '致命校准', en: 'LETHAL CALIBRATION', tag: '火力', rarity: 'rare', max: 4, icon: 'critdmg',
      desc: '暴击伤害 <b>+25%</b>。', apply(run) { run.stats.critMult += 0.25; } },

    { id: 'shield_core', name: '相位护盾', en: 'PHASE BARRIER', tag: '生存', rarity: 'rare', max: 4, icon: 'shield',
      desc: '获得 <b>+22</b> 护盾上限；脱战 4.5 秒后自动回充，回充速度 <b>+1.2/秒</b>。',
      apply(run, p) { p.maxShield += 22; run.stats.shieldRegen += 1.2; run.stats.shieldDelay = 4.5; p.shield = p.maxShield; p.shieldBreakFx = 0.4; } },

    { id: 'vamp_core', name: '汲取纳米', en: 'LEECH NANITES', tag: '生存', rarity: 'rare', max: 3, icon: 'heal',
      desc: '每次击杀修复 <b>2</b> 点装甲。', apply(run) { run.stats.lifesteal += 2; } },

    { id: 'xp_core', name: '星能汲取', en: 'STARLIGHT SIPHON', tag: '辅助', rarity: 'rare', max: 4, icon: 'xp',
      desc: '经验获取 <b>+18%</b>。', apply(run) { run.stats.xpMult *= 1.18; } },

    { id: 'nova_core', name: '相位震爆', en: 'PHASE NOVA', tag: '模块', rarity: 'rare', max: 2, icon: 'nova',
      desc: '冲刺终点释放相位震爆，对周围敌人造成 <b>28 × 等级</b> 点伤害并击退。',
      apply(run, p, rank) { run.dashNova = rank; } },

    { id: 'execute_core', name: '处决协议', en: 'EXECUTION PROTOCOL', tag: '火力', rarity: 'epic', max: 2, icon: 'execute',
      desc: '对装甲低于 <b>35%</b> 的敌人造成 <b>+30%</b> 伤害。',
      apply(run) { run.stats.execute = (run.stats.execute || 0) + 0.30; } },

    { id: 'drone_core', name: '僚机无人机', en: 'WINGMAN DRONE', tag: '模块', rarity: 'epic', max: 2, icon: 'drone',
      desc: '部署一台环绕作战的无人机，自动射击最近的敌人。',
      apply(run, p, rank) { run.drones = rank; } },

    { id: 'berserk_core', name: '背水一战', en: 'LAST STAND', tag: '生存', rarity: 'epic', max: 1, icon: 'berserk',
      desc: '装甲低于 <b>40%</b> 时，伤害 <b>+30%</b>、射速 <b>+20%</b>。',
      apply(run) { run.berserk = true; } },

    { id: 'glass_core', name: '玻璃大炮', en: 'GLASS CANNON', tag: '火力', rarity: 'epic', max: 1, icon: 'glass',
      desc: '所有伤害 <b>+35%</b>，但最大装甲 <b>-25</b>。',
      apply(run, p) { run.stats.damage *= 1.35; p.maxHull = Math.max(50, p.maxHull - 25); p.hull = Math.min(p.hull, p.maxHull); } }
  );

  /* ---------------- WEAPON-SPECIFIC ROUTES ---------------- */
  U.push(
    /* PULSE */
    { id: 'pulse_cap', weapon: 'pulse', name: '超频电容', en: 'CAPACITOR BANK', tag: '脉冲专精', rarity: 'common', max: 3, icon: 'pulse',
      desc: '脉冲射速 <b>+15%</b>，弹速 <b>+10%</b>。', apply(run, p, rank) { run.weaponMods[this.id] = rank; } },
    { id: 'pulse_lens', weapon: 'pulse', name: '聚焦透镜', en: 'FOCUS LENS', tag: '脉冲专精', rarity: 'common', max: 3, icon: 'pulse',
      desc: '脉冲伤害 <b>+24%</b>，弹体 <b>+10%</b>。', apply(run, p, rank) { run.weaponMods[this.id] = rank; } },
    { id: 'pulse_pierce', weapon: 'pulse', name: '相位穿透', en: 'PHASE ROUNDS', tag: '脉冲专精', rarity: 'rare', max: 2, icon: 'pulse',
      desc: '脉冲弹 <b>+1</b> 穿透，射程 <b>+25%</b>。', apply(run, p, rank) { run.weaponMods[this.id] = rank; } },
    { id: 'pulse_twin', weapon: 'pulse', name: '双联炮管', en: 'TWIN BARREL', tag: '脉冲专精', rarity: 'epic', max: 1, icon: 'pulse',
      desc: '每次射击额外发射 <b>1</b> 枚脉冲弹，形成交叉火力。', apply(run, p, rank) { run.weaponMods[this.id] = rank; } },

    /* SCATTER */
    { id: 'scatter_feed', weapon: 'scatter', name: '双膛供弹', en: 'DUAL FEED', tag: '霰射专精', rarity: 'rare', max: 2, icon: 'scatter',
      desc: '每次射击额外喷射 <b>2</b> 枚弹丸。', apply(run, p, rank) { run.weaponMods[this.id] = rank; } },
    { id: 'scatter_burn', weapon: 'scatter', name: '炽热弹丸', en: 'INCENDIARY SHELLS', tag: '霰射专精', rarity: 'rare', max: 2, icon: 'scatter',
      desc: '弹丸点燃目标，2.5 秒内追加 <b>40%</b> 弹丸伤害（每级 +15%）。', apply(run, p, rank) { run.weaponMods[this.id] = rank; } },
    { id: 'scatter_choke', weapon: 'scatter', name: '收束弹膛', en: 'CHOKE BORE', tag: '霰射专精', rarity: 'common', max: 2, icon: 'scatter',
      desc: '散布 <b>-22%</b>，射程 <b>+30%</b>，伤害 <b>+10%</b>。', apply(run, p, rank) { run.weaponMods[this.id] = rank; } },
    { id: 'scatter_boom', weapon: 'scatter', name: '裂变弹片', en: 'FISSION SHARDS', tag: '霰射专精', rarity: 'epic', max: 1, icon: 'scatter',
      desc: '弹丸命中时引发小范围爆炸，对周围敌人造成 <b>35%</b> 弹丸伤害。', apply(run, p, rank) { run.weaponMods[this.id] = rank; } },

    /* RAIL */
    { id: 'rail_coil', weapon: 'rail', name: '磁轨线圈', en: 'MAG COIL', tag: '磁矛专精', rarity: 'common', max: 3, icon: 'rail',
      desc: '磁矛射速 <b>+18%</b>，弹速 <b>+15%</b>。', apply(run, p, rank) { run.weaponMods[this.id] = rank; } },
    { id: 'rail_slug', weapon: 'rail', name: '破甲弹芯', en: 'AP SLUG', tag: '磁矛专精', rarity: 'rare', max: 3, icon: 'rail',
      desc: '磁矛伤害 <b>+30%</b>，穿透 <b>+1</b>。', apply(run, p, rank) { run.weaponMods[this.id] = rank; } },
    { id: 'rail_focus', weapon: 'rail', name: '弱点扫描', en: 'WEAKPOINT SCAN', tag: '磁矛专精', rarity: 'rare', max: 3, icon: 'rail',
      desc: '暴击率 <b>+10%</b>，暴击伤害 <b>+20%</b>。', apply(run, p, rank) { run.weaponMods[this.id] = rank; run.stats.critChance += 0.10; run.stats.critMult += 0.20; } },
    { id: 'rail_chain', weapon: 'rail', name: '超导放电', en: 'SUPERCONDUCTOR', tag: '磁矛专精', rarity: 'epic', max: 1, icon: 'rail',
      desc: '磁矛命中时向附近敌人释放电弧，造成 <b>35%</b> 连锁伤害。', apply(run, p, rank) { run.weaponMods[this.id] = rank; } },

    /* ARC */
    { id: 'arc_coil', weapon: 'arc', name: '高压线圈', en: 'HV COIL', tag: '电弧专精', rarity: 'rare', max: 2, icon: 'arc',
      desc: '链式电弧额外跳跃 <b>+1</b> 个目标。', apply(run, p, rank) { run.weaponMods[this.id] = rank; } },
    { id: 'arc_conduit', weapon: 'arc', name: '传导增幅', en: 'CONDUIT AMP', tag: '电弧专精', rarity: 'common', max: 3, icon: 'arc',
      desc: '电弧伤害 <b>+20%</b>，每次跳跃的伤害衰减减少 <b>6%</b>。', apply(run, p, rank) { run.weaponMods[this.id] = rank; } },
    { id: 'arc_focus', weapon: 'arc', name: '聚弧透镜', en: 'ARC FOCUSER', tag: '电弧专精', rarity: 'common', max: 3, icon: 'arc',
      desc: '电弧射速 <b>+20%</b>，索敌射程 <b>+18%</b>。', apply(run, p, rank) { run.weaponMods[this.id] = rank; } },
    { id: 'arc_mark', weapon: 'arc', name: '感电标记', en: 'STATIC BRAND', tag: '电弧专精', rarity: 'epic', max: 1, icon: 'arc',
      desc: '被电弧命中的敌人感电 3 秒，期间承受的所有伤害 <b>+18%</b>。', apply(run, p, rank) { run.weaponMods[this.id] = rank; } },

    /* SWARM */
    { id: 'swarm_queen', weapon: 'swarm', name: '蜂后指令', en: 'HIVE COMMAND', tag: '蜂群专精', rarity: 'rare', max: 2, icon: 'swarm',
      desc: '每次齐射额外发射 <b>1</b> 枚追踪导弹。', apply(run, p, rank) { run.weaponMods[this.id] = rank; } },
    { id: 'swarm_cluster', weapon: 'swarm', name: '集束战斗部', en: 'CLUSTER WARHEAD', tag: '蜂群专精', rarity: 'common', max: 3, icon: 'swarm',
      desc: '爆炸半径 <b>+22%</b>，爆炸伤害 <b>+25%</b>。', apply(run, p, rank) { run.weaponMods[this.id] = rank; } },
    { id: 'swarm_fuel', weapon: 'swarm', name: '燃料催化', en: 'FUEL CATALYST', tag: '蜂群专精', rarity: 'common', max: 3, icon: 'swarm',
      desc: '蜂群射速 <b>+16%</b>，导弹速度 <b>+20%</b>。', apply(run, p, rank) { run.weaponMods[this.id] = rank; } },
    { id: 'swarm_track', weapon: 'swarm', name: '猎杀算法', en: 'SEEKER AI', tag: '蜂群专精', rarity: 'rare', max: 3, icon: 'swarm',
      desc: '导弹伤害 <b>+25%</b>，追踪转向速度大幅提升。', apply(run, p, rank) { run.weaponMods[this.id] = rank; } }
  );

  const UPGRADE_MAP = {};
  U.forEach(u => { UPGRADE_MAP[u.id] = u; });

  /* ---------------- ENEMIES ---------------- */
  const ENEMIES = {
    scout: {
      type: 'scout', name: '蜂刺', en: 'STINGER', hp: 20, speed: 250, r: 15, touchDmg: 8,
      score: 50, xp: 10, color: '#ff6aa8', accent: '#ffd0e4', shape: 'scout'
    },
    gunner: {
      type: 'gunner', name: '弩炮', en: 'BALLISTA', hp: 46, speed: 132, r: 21, touchDmg: 10,
      score: 100, xp: 16, color: '#ff9a4d', accent: '#ffe2ad', shape: 'gunner'
    },
    weaver: {
      type: 'weaver', name: '织网者', en: 'WEAVER', hp: 60, speed: 118, r: 24, touchDmg: 10,
      score: 130, xp: 19, color: '#b26cff', accent: '#ecd4ff', shape: 'weaver'
    },
    bomber: {
      type: 'bomber', name: '孢子雷', en: 'SPORE MINE', hp: 58, speed: 88, r: 25, touchDmg: 0,
      score: 120, xp: 17, color: '#ff5947', accent: '#ffca7a', shape: 'bomber'
    },
    spinner: {
      type: 'spinner', name: '旋刃', en: 'RIPPER', hp: 72, speed: 205, r: 25, touchDmg: 14,
      score: 150, xp: 21, color: '#b6ff52', accent: '#f1ffd0', shape: 'spinner'
    },
    tank: {
      type: 'tank', name: '重甲兽', en: 'BULWARK', hp: 168, speed: 60, r: 39, touchDmg: 16,
      score: 240, xp: 34, color: '#9b54ff', accent: '#ff9a62', shape: 'tank'
    },
    sniper: {
      type: 'sniper', name: '猎隼', en: 'FALCON', hp: 62, speed: 104, r: 22, touchDmg: 10,
      score: 160, xp: 22, color: '#ff416b', accent: '#ffd4de', shape: 'sniper'
    }
  };

  /* Enemy archetypes per wave entry: [type, weight] */
  const WAVE_TABLES = {
    1: [['scout', 1]],
    2: [['scout', 62], ['gunner', 38]],
    3: [['scout', 34], ['gunner', 30], ['weaver', 21], ['bomber', 15]],
    4: [['scout', 24], ['gunner', 25], ['weaver', 21], ['bomber', 15], ['spinner', 15]],
    5: [['scout', 24], ['gunner', 25], ['weaver', 21], ['bomber', 15], ['spinner', 15]],
    6: [['scout', 18], ['gunner', 20], ['weaver', 17], ['bomber', 13], ['spinner', 15], ['tank', 8], ['sniper', 9]],
    8: [['scout', 16], ['gunner', 19], ['weaver', 18], ['bomber', 13], ['spinner', 15], ['tank', 10], ['sniper', 9]],
    11: [['scout', 14], ['gunner', 18], ['weaver', 18], ['bomber', 13], ['spinner', 15], ['tank', 12], ['sniper', 10]]
  };

  /* ---------------- BOSSES ---------------- */
  const BOSSES = [
    {
      id: 'prism', name: '棱镜监视者', en: 'PRISM WARDEN', title: '第一阶段 · 星环哨兵',
      hp: 1550, r: 88, color: '#ffb454', accent: '#67e8ff', glow: '#ff9c3d',
      quote: '「光谱校准完成。入侵者，将被折射为尘埃。」',
      phases: ['折射扇面', '棱镜裂变', '超载光轮']
    },
    {
      id: 'leviathan', name: '虚空利维坦', en: 'VOID LEVIATHAN', title: '第二阶段 · 深渊巨兽',
      hp: 4300, r: 108, color: '#b57cff', accent: '#ff5a9d', glow: '#a35cff',
      quote: '「它从星图的空白处游来，吞噬整片星区。」',
      phases: ['星潮涌动', '深渊漩涡', '灭世潮汐']
    },
    {
      id: 'sovereign', name: '星渊主宰', en: 'ABYSS SOVEREIGN', title: '终阶目标 · 星渊核心',
      hp: 8800, r: 122, color: '#ff425f', accent: '#ffd36b', glow: '#ff3858',
      quote: '「万星寂灭之处，吾即深渊本身。」',
      phases: ['王权辐射', '万象坍缩', '终焉奇点']
    }
  ];

  window.AstraData = {
    RARITIES, WEAPONS, WEAPON_ORDER, UPGRADES: U, UPGRADE_MAP,
    ENEMIES, WAVE_TABLES, BOSSES
  };
})();
