import '@fontsource-variable/manrope/wght.css';
import '@fontsource/instrument-serif/400.css';
import '@fontsource/instrument-serif/400-italic.css';
import '@fontsource-variable/jetbrains-mono/wght.css';
import './style.css';

import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js';

import { blackHoleVertex, blackHoleFragment } from './shaders/blackhole.js';
import { gradeVertex, gradeFragment } from './shaders/grade.js';

/* ------------------------------------------------------------------ */
/*  DOM                                                               */
/* ------------------------------------------------------------------ */

const $ = (selector) => document.querySelector(selector);
const canvas = $('#scene');
const frame = $('#ui-frame');
const loader = $('#loader');
const loaderPct = $('#loader-pct');
const loaderFill = $('#loader-fill');
const fatal = $('#fatal');
const toast = $('#immersion-toast');
const controlsList = $('#controls-list');
const readoutRs = $('#readout-rs');
const readoutDist = $('#readout-dist');
const readoutFps = $('#readout-fps');
const autoOrbitBtn = $('#auto-orbit');
const resetViewBtn = $('#reset-view');
const resetParamsBtn = $('#reset-params');
const toggleUiBtn = $('#toggle-ui');

/* ------------------------------------------------------------------ */
/*  Parameters                                                        */
/* ------------------------------------------------------------------ */

const BASE_MASS = 4.3; // 10^6 M_sun — Sgr A* reference value
const BASE_DISTANCE = 16.2; // in Schwarzschild radii
const FOV_DEG = 48;
const RIN_GLSL = 2.58;
const DEFAULTS = {
  mass: 4.3,
  radius: 9.8,
  luminosity: 1.0,
  temperature: 6200,
  turbulence: 0.7,
};

const PARAMS = [
  {
    key: 'mass',
    label: '黑洞质量',
    en: 'MASS',
    min: 2.0,
    max: 8.0,
    step: 0.05,
    format: (v) => `${v.toFixed(2)} <small>×10⁶ M☉</small>`,
  },
  {
    key: 'radius',
    label: '吸积盘半径',
    en: 'DISK RADIUS',
    min: 6.0,
    max: 13.5,
    step: 0.1,
    format: (v) => `${v.toFixed(1)} <small>Rₛ</small>`,
  },
  {
    key: 'luminosity',
    label: '吸积盘光度',
    en: 'LUMINOSITY',
    min: 0.35,
    max: 1.8,
    step: 0.01,
    format: (v) => `${v.toFixed(2)}<small>×</small>`,
  },
  {
    key: 'temperature',
    label: '辐射色温',
    en: 'TEMPERATURE',
    min: 4200,
    max: 9600,
    step: 50,
    format: (v) => `${Math.round(v).toLocaleString('en-US')} <small>K</small>`,
  },
  {
    key: 'turbulence',
    label: '湍流速度',
    en: 'TURBULENCE',
    min: 0.0,
    max: 1.5,
    step: 0.01,
    format: (v) => v.toFixed(2),
  },
];

const params = { ...DEFAULTS };

const prefersReducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const query = new URLSearchParams(window.location.search);
const adaptiveQuality = query.get('quality') !== 'high' && query.get('quality') !== 'ultra';

const view = {
  yaw: 0.42,
  pitch: 0.115,
  zoom: 1.0,
  targetYaw: 0.42,
  targetPitch: 0.115,
  targetZoom: 1.0,
  autoOrbit: !prefersReducedMotion,
  inertiaYaw: 0,
  inertiaPitch: 0,
  velYaw: 0,
  velPitch: 0,
  dragging: false,
  pinch: false,
  pinchDist: 0,
  pinchZoom: 1,
  moved: false,
  dragDistance: 0,
  downT: 0,
  lastMoveT: 0,
  lastInteraction: performance.now(),
};

const clamp = (value, min, max) => Math.min(max, Math.max(min, value));
const lerp = (a, b, t) => a + (b - a) * t;

/* ------------------------------------------------------------------ */
/*  Renderer                                                          */
/* ------------------------------------------------------------------ */

let renderer;
try {
  renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: false,
    alpha: false,
    depth: false,
    stencil: false,
    powerPreference: 'high-performance',
  });
} catch (error) {
  showFatal();
  throw error;
}

function showFatal(message) {
  if (fatal) {
    if (message) {
      const title = fatal.querySelector('h2');
      const copy = fatal.querySelector('p:last-child');
      if (title) title.textContent = '图形上下文已丢失';
      if (copy) copy.textContent = 'WebGL 渲染上下文被系统回收。请刷新页面，重新进入事件视界。';
    }
    fatal.hidden = false;
  }
  if (loader) loader.classList.add('is-done');
  if (frame) frame.style.display = 'none';
}

canvas.addEventListener('webglcontextlost', (event) => {
  event.preventDefault();
  showFatal('context');
});
canvas.addEventListener('webglcontextrestored', () => {
  window.location.reload();
});

renderer.setClearColor(0x020305, 1);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
const BASE_EXPOSURE = 0.94;
renderer.toneMappingExposure = BASE_EXPOSURE;

const scene = new THREE.Scene();
const screenCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);

const uniforms = {
  uCamPos: { value: new THREE.Vector3(0, 2.2, 13.8) },
  uCamRight: { value: new THREE.Vector3(1, 0, 0) },
  uCamUp: { value: new THREE.Vector3(0, 1, 0) },
  uCamFwd: { value: new THREE.Vector3(0, 0, -1) },
  uAspect: { value: 16 / 9 },
  uTanHalfFov: { value: Math.tan(THREE.MathUtils.degToRad(FOV_DEG * 0.5)) },
  uTime: { value: 0 },
  uOuter: { value: params.radius },
  uBright: { value: params.luminosity },
  uTemp: { value: params.temperature / 6200 },
  uTurb: { value: params.turbulence },
  uQuality: { value: 1.0 },
  uLift: { value: 0.0 },
};

const blackHoleMaterial = new THREE.ShaderMaterial({
  vertexShader: blackHoleVertex,
  fragmentShader: blackHoleFragment,
  uniforms,
  depthTest: false,
  depthWrite: false,
  toneMapped: false,
});

const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), blackHoleMaterial);
quad.frustumCulled = false;
scene.add(quad);

const composer = new EffectComposer(renderer);
composer.addPass(new RenderPass(scene, screenCamera));

const bloomPass = new UnrealBloomPass(new THREE.Vector2(1, 1), 0.29, 0.43, 0.80);
composer.addPass(bloomPass);
composer.addPass(new OutputPass());

const gradePass = new ShaderPass({
  vertexShader: gradeVertex,
  fragmentShader: gradeFragment,
  uniforms: {
    tDiffuse: { value: null },
    uResolution: { value: new THREE.Vector2(1, 1) },
    uTime: { value: 0 },
    uAberration: { value: 0.86 },
  },
});
composer.addPass(gradePass);

/* ------------------------------------------------------------------ */
/*  Layout & quality                                                  */
/* ------------------------------------------------------------------ */

let aspect = 16 / 9;
let viewportWidth = 1;
let viewportHeight = 1;
let qualityScale = 1.0;
let lastFrameTime = performance.now();
let simTime = 0;
let fps = 60;

function applyResolution() {
  viewportWidth = Math.max(1, window.innerWidth);
  viewportHeight = Math.max(1, window.innerHeight);
  aspect = viewportWidth / viewportHeight;

  const baseDpr = Math.min(window.devicePixelRatio || 1, 1.5);
  const dpr = Math.max(0.5, baseDpr * qualityScale);

  renderer.setPixelRatio(dpr);
  renderer.setSize(viewportWidth, viewportHeight, false);

  composer.setPixelRatio(dpr);
  composer.setSize(viewportWidth, viewportHeight);

  uniforms.uAspect.value = aspect;
  gradePass.material.uniforms.uResolution.value.set(viewportWidth * dpr, viewportHeight * dpr);
  uniforms.uQuality.value = qualityScale;
}

let resizeQueued = false;
function queueResize() {
  if (resizeQueued) return;
  resizeQueued = true;
  requestAnimationFrame(() => {
    resizeQueued = false;
    applyResolution();
  });
}
window.addEventListener('resize', queueResize, { passive: true });
window.addEventListener('orientationchange', queueResize, { passive: true });

/* ------------------------------------------------------------------ */
/*  UI construction & syncing                                         */
/* ------------------------------------------------------------------ */

const controlInputs = new Map();
const controlOutputs = new Map();

function buildControls() {
  const fragment = document.createDocumentFragment();

  PARAMS.forEach((cfg) => {
    const control = document.createElement('div');
    control.className = 'control';

    const head = document.createElement('div');
    head.className = 'control__head';

    const label = document.createElement('label');
    label.htmlFor = `param-${cfg.key}`;
    label.innerHTML = `${cfg.label}<span>${cfg.en}</span>`;

    const output = document.createElement('output');
    output.htmlFor = `param-${cfg.key}`;
    output.id = `param-${cfg.key}-value`;

    const input = document.createElement('input');
    input.type = 'range';
    input.id = `param-${cfg.key}`;
    input.min = String(cfg.min);
    input.max = String(cfg.max);
    input.step = String(cfg.step);
    input.value = String(params[cfg.key]);
    input.setAttribute('aria-label', cfg.label);

    input.addEventListener('input', () => {
      params[cfg.key] = parseFloat(input.value);
      view.lastInteraction = performance.now();
      syncParams();
    });
    input.addEventListener('pointerdown', () => {
      view.lastInteraction = performance.now();
    });

    head.append(label, output);
    control.append(head, input);
    fragment.append(control);

    controlInputs.set(cfg.key, input);
    controlOutputs.set(cfg.key, output);
  });

  controlsList.append(fragment);
}

function paintRange(input, cfg) {
  const value = parseFloat(input.value);
  const fill = ((value - cfg.min) / (cfg.max - cfg.min)) * 100;
  input.style.setProperty('--fill', `${clamp(fill, 0, 100)}%`);
}

let lastDistanceShown = -1;

function updateDistanceReadout(distance) {
  if (Math.abs(distance - lastDistanceShown) < 0.04) return;
  lastDistanceShown = distance;
  if (readoutDist) readoutDist.innerHTML = `${distance.toFixed(1)} R<sub>s</sub>`;
}

function currentObserverDistance() {
  const rsNorm = params.mass / BASE_MASS;
  const baseDist = BASE_DISTANCE / Math.pow(rsNorm, 0.36);
  const layoutZoom = aspect < 1.18 ? 1 + (1.18 - aspect) * 2.4 : 1;
  return baseDist * layoutZoom * view.zoom;
}

// Colour temperature is mapped through a hand-tuned curve: the cool end
// reaches deep ember tones while the hot end stops short of washing out.
function temperatureToShader(kelvin) {
  const n = clamp((kelvin - 4200) / (9600 - 4200), 0, 1);
  if (n < 0.37) return lerp(0.68, 1.0, n / 0.37);
  return lerp(1.0, 1.28, (n - 0.37) / 0.63);
}

function syncParams() {
  PARAMS.forEach((cfg) => {
    const input = controlInputs.get(cfg.key);
    const output = controlOutputs.get(cfg.key);
    if (input) {
      input.value = String(params[cfg.key]);
      paintRange(input, cfg);
    }
    if (output) output.innerHTML = cfg.format(params[cfg.key]);
  });

  const brightness = Math.pow(params.luminosity, 0.58);
  uniforms.uOuter.value = params.radius;
  uniforms.uBright.value = brightness;
  uniforms.uTemp.value = temperatureToShader(params.temperature);
  uniforms.uTurb.value = params.turbulence;

  // Gentle auto-exposure: extreme luminosity / colour-temperature settings
  // stay dramatic without turning the entire frame into a white card.
  const tempComp = Math.pow(6200 / params.temperature, 0.13);
  renderer.toneMappingExposure = clamp(
    (BASE_EXPOSURE * tempComp) / Math.pow(brightness, 0.3),
    0.58,
    1.55
  );

  if (readoutRs) {
    readoutRs.innerHTML = `${(params.mass * 2.95).toFixed(1)} ×10<sup>6</sup> km`;
  }
  lastDistanceShown = -1;
  updateDistanceReadout(currentObserverDistance());
}

function updateAutoOrbitUI() {
  autoOrbitBtn.setAttribute('aria-checked', String(view.autoOrbit));
}

function pulseElement(element) {
  if (!element) return;
  element.style.transition = 'none';
  element.style.transform = 'rotate(0deg)';
  // Force a style flush so the same animation can restart.
  void element.offsetWidth;
  element.style.transition = 'transform 0.62s cubic-bezier(0.3, 0.7, 0.2, 1)';
  element.style.transform = 'rotate(-360deg)';
  window.setTimeout(() => {
    element.style.transition = 'none';
    element.style.transform = 'rotate(0deg)';
  }, 650);
}

/* ------------------------------------------------------------------ */
/*  Immersive mode                                                    */
/* ------------------------------------------------------------------ */

let toastTimer = 0;
let idleTimer = 0;

function showToast() {
  toast.classList.add('show');
  window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => toast.classList.remove('show'), 4200);
}

function scheduleIdleCursor() {
  window.clearTimeout(idleTimer);
  document.body.classList.remove('is-idle');
  if (document.body.classList.contains('immersive')) {
    idleTimer = window.setTimeout(() => {
      if (document.body.classList.contains('immersive')) document.body.classList.add('is-idle');
    }, 1900);
  }
}

function setImmersive(enabled) {
  const isOn = Boolean(enabled);
  document.body.classList.toggle('immersive', isOn);

  if (isOn) {
    if (document.activeElement && frame.contains(document.activeElement)) {
      document.activeElement.blur();
    }
    showToast();
    scheduleIdleCursor();
  } else {
    toast.classList.remove('show');
    window.clearTimeout(toastTimer);
    window.clearTimeout(idleTimer);
    document.body.classList.remove('is-idle');
    view.lastInteraction = performance.now();
  }

  toggleUiBtn.setAttribute('aria-label', isOn ? '退出沉浸模式，显示界面' : '进入沉浸模式，隐藏界面');
  toggleUiBtn.setAttribute('aria-pressed', String(isOn));
}

function toggleImmersive() {
  setImmersive(!document.body.classList.contains('immersive'));
}

toast.addEventListener('click', () => {
  if (document.body.classList.contains('immersive')) setImmersive(false);
});

/* ------------------------------------------------------------------ */
/*  Pointer / wheel / keyboard controls                               */
/* ------------------------------------------------------------------ */

const pointers = new Map();

function pointerDistance() {
  if (pointers.size < 2) return 0;
  const [a, b] = [...pointers.values()];
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function markInteraction() {
  view.lastInteraction = performance.now();
  if (document.body.classList.contains('immersive')) scheduleIdleCursor();
}

function onPointerDown(event) {
  if (event.pointerType === 'mouse' && event.button !== 0) return;
  event.preventDefault();

  try {
    canvas.setPointerCapture(event.pointerId);
  } catch {
    /* pointer capture is best-effort */
  }

  pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
  view.lastInteraction = performance.now();

  if (pointers.size === 1) {
    view.dragging = true;
    view.pinch = false;
    view.inertiaYaw = 0;
    view.inertiaPitch = 0;
    view.velYaw = 0;
    view.velPitch = 0;
    view.dragDistance = 0;
    view.moved = false;
    view.downT = performance.now();
    view.lastMoveT = performance.now();
    canvas.classList.add('is-dragging');
  } else if (pointers.size === 2) {
    view.pinch = true;
    view.dragging = false;
    view.pinchDist = pointerDistance();
    view.pinchZoom = view.targetZoom;
    canvas.classList.remove('is-dragging');
  }
}

function onPointerMove(event) {
  const previous = pointers.get(event.pointerId);
  if (!previous) return;

  pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
  view.lastInteraction = performance.now();

  if (pointers.size === 2 && view.pinch) {
    const distance = pointerDistance();
    if (view.pinchDist > 0 && distance > 0) {
      view.targetZoom = clamp(view.pinchZoom * (view.pinchDist / distance), 0.42, 2.2);
    }
    return;
  }

  if (pointers.size === 1 && view.dragging) {
    const dx = event.clientX - previous.x;
    const dy = event.clientY - previous.y;
    view.dragDistance += Math.hypot(dx, dy);
    if (view.dragDistance > 4) view.moved = true;

    view.targetYaw -= dx * 0.0042;
    view.targetPitch = clamp(view.targetPitch + dy * 0.0031, -1.22, 1.22);

    const now = performance.now();
    const dtm = Math.max((now - view.lastMoveT) / 1000, 0.008);
    view.lastMoveT = now;

    const targetVelYaw = clamp((-dx * 0.0042) / dtm, -2.2, 2.2);
    const targetVelPitch = clamp((dy * 0.0031) / dtm, -1.6, 1.6);
    view.velYaw = lerp(view.velYaw, targetVelYaw, 0.28);
    view.velPitch = lerp(view.velPitch, targetVelPitch, 0.28);
  }
}

function releasePointer(event) {
  if (!pointers.has(event.pointerId)) return;

  const wasSingle = pointers.size === 1;
  pointers.delete(event.pointerId);

  try {
    canvas.releasePointerCapture(event.pointerId);
  } catch {
    /* ignore */
  }

  if (pointers.size === 0) {
    view.dragging = false;
    view.pinch = false;
    canvas.classList.remove('is-dragging');

    if (wasSingle && view.moved) {
      view.inertiaYaw = clamp(view.velYaw * 0.7, -1.9, 1.9);
      view.inertiaPitch = clamp(view.velPitch * 0.55, -1.0, 1.0);
    } else {
      view.inertiaYaw = 0;
      view.inertiaPitch = 0;
    }

    const now = performance.now();
    const isTap = wasSingle && !view.moved && now - view.downT < 320;
    if (isTap && document.body.classList.contains('immersive')) showToast();

    view.lastInteraction = now;
  } else if (pointers.size === 1) {
    // One finger lifted after a pinch: keep dragging with the remaining one.
    view.pinch = false;
    view.dragging = true;
    view.velYaw = 0;
    view.velPitch = 0;
    view.lastMoveT = performance.now();
    view.dragDistance = 10;
    view.moved = true;
    canvas.classList.add('is-dragging');
  }
}

function cancelPointers() {
  pointers.clear();
  view.dragging = false;
  view.pinch = false;
  view.inertiaYaw = 0;
  view.inertiaPitch = 0;
  canvas.classList.remove('is-dragging');
}

canvas.addEventListener('pointerdown', onPointerDown);
canvas.addEventListener('pointermove', onPointerMove);
canvas.addEventListener('pointerup', releasePointer);
canvas.addEventListener('pointercancel', releasePointer);
canvas.addEventListener('contextmenu', (event) => event.preventDefault());
window.addEventListener('blur', cancelPointers);

canvas.addEventListener(
  'wheel',
  (event) => {
    event.preventDefault();
    const delta = event.deltaMode === 1 ? event.deltaY * 18 : event.deltaMode === 2 ? event.deltaY * 400 : event.deltaY;
    view.targetZoom = clamp(view.targetZoom * Math.exp(delta * 0.00105), 0.42, 2.2);
    view.lastInteraction = performance.now();
  },
  { passive: false }
);

window.addEventListener('pointermove', markInteraction, { passive: true });
window.addEventListener('pointerdown', markInteraction, { passive: true });
window.addEventListener('wheel', markInteraction, { passive: true });

window.addEventListener('keydown', (event) => {
  if (event.metaKey || event.ctrlKey || event.altKey) return;

  if (event.code === 'KeyH') {
    event.preventDefault();
    toggleImmersive();
    return;
  }
  if (event.code === 'Escape') {
    if (document.body.classList.contains('immersive')) {
      event.preventDefault();
      setImmersive(false);
    } else if (document.activeElement && frame.contains(document.activeElement)) {
      document.activeElement.blur();
    }
    return;
  }
  if (event.code === 'KeyR') {
    event.preventDefault();
    resetView();
  }
});

function resetView() {
  view.targetYaw = 0.42;
  view.targetPitch = 0.115;
  view.targetZoom = 1.0;
  view.inertiaYaw = 0;
  view.inertiaPitch = 0;
  view.velYaw = 0;
  view.velPitch = 0;
  view.lastInteraction = performance.now();
  pulseElement(resetViewBtn);
}

function resetParams() {
  Object.assign(params, DEFAULTS);
  syncParams();
  pulseElement(resetParamsBtn);
}

resetViewBtn.addEventListener('click', resetView);
resetParamsBtn.addEventListener('click', resetParams);
toggleUiBtn.addEventListener('click', toggleImmersive);
autoOrbitBtn.addEventListener('click', () => {
  view.autoOrbit = !view.autoOrbit;
  updateAutoOrbitUI();
  view.lastInteraction = performance.now();
});
$('#brand-link').addEventListener('click', (event) => {
  event.preventDefault();
  resetView();
});

/* ------------------------------------------------------------------ */
/*  Camera                                                            */
/* ------------------------------------------------------------------ */

function updateCamera(now, dt) {
  const idle = now - view.lastInteraction > 3500;

  if (!view.dragging) {
    if (Math.abs(view.inertiaYaw) > 0.0005 || Math.abs(view.inertiaPitch) > 0.0005) {
      view.targetYaw += view.inertiaYaw * dt;
      view.targetPitch = clamp(view.targetPitch + view.inertiaPitch * dt, -1.22, 1.22);
      const decay = Math.exp(-dt * 3.3);
      view.inertiaYaw *= decay;
      view.inertiaPitch *= decay;
    } else {
      view.inertiaYaw = 0;
      view.inertiaPitch = 0;
    }

    if (view.autoOrbit && idle) {
      view.targetYaw += dt * 0.017;
    }
  }

  const smoothing = 1 - Math.exp(-dt * 7.5);
  const zoomSmoothing = 1 - Math.exp(-dt * 5.8);
  view.yaw += (view.targetYaw - view.yaw) * smoothing;
  view.pitch += (view.targetPitch - view.pitch) * smoothing;
  view.zoom += (view.targetZoom - view.zoom) * zoomSmoothing;

  const rsNorm = params.mass / BASE_MASS;
  const baseDist = BASE_DISTANCE / Math.pow(rsNorm, 0.36);
  const layoutZoom = aspect < 1.18 ? 1 + (1.18 - aspect) * 2.4 : 1;
  const distance = baseDist * layoutZoom * view.zoom;

  const cp = Math.cos(view.pitch);
  const sp = Math.sin(view.pitch);
  const px = distance * cp * Math.sin(view.yaw);
  const py = distance * sp;
  const pz = distance * cp * Math.cos(view.yaw);

  // Forward = towards the singularity; right/up form a stable camera basis.
  const fwdX = -px / distance;
  const fwdY = -py / distance;
  const fwdZ = -pz / distance;

  let rightX = -fwdZ;
  let rightZ = fwdX;
  const rightLen = Math.hypot(rightX, rightZ) || 1;
  rightX /= rightLen;
  rightZ /= rightLen;

  // up = right × forward
  const upX = -rightZ * fwdY;
  const upY = rightZ * fwdX - rightX * fwdZ;
  const upZ = rightX * fwdY;

  uniforms.uCamPos.value.set(px, py, pz);
  uniforms.uCamFwd.value.set(fwdX, fwdY, fwdZ);
  uniforms.uCamRight.value.set(rightX, 0, rightZ);
  uniforms.uCamUp.value.set(upX, upY, upZ);

  // Nudge the singularity up a touch on narrow screens so the bottom sheet
  // does not sit on top of the shadow.
  uniforms.uLift.value = aspect < 0.86 ? 0.065 : 0.0;

  updateDistanceReadout(distance);
}

/* ------------------------------------------------------------------ */
/*  Loader                                                            */
/* ------------------------------------------------------------------ */

let firstFrameRendered = false;
let fontsReady = false;
let loaderProgress = 0;
let loaderFinished = false;
const loaderStart = performance.now();

document.fonts.ready.then(() => {
  fontsReady = true;
});
// Font loading is nice-to-have; never trap the user behind it.
window.setTimeout(() => {
  fontsReady = true;
}, 2200);

function finishLoader() {
  if (loaderFinished) return;
  loaderFinished = true;
  loaderPct.textContent = '100';
  loaderFill.style.width = '100%';
  document.body.classList.add('loaded');
  loader.classList.add('is-done');
  window.setTimeout(() => {
    if (loader && loader.parentNode) loader.parentNode.removeChild(loader);
  }, 1100);
}

function updateLoader(now, dt) {
  if (loaderFinished) return;

  const elapsed = now - loaderStart;
  const ready = firstFrameRendered && fontsReady;
  const target = ready ? 100 : Math.min(90, (elapsed / 1500) * 90);

  loaderProgress += (target - loaderProgress) * (1 - Math.exp(-dt * 7.5));
  const shown = clamp(Math.floor(loaderProgress), 0, 100);
  loaderPct.textContent = String(shown).padStart(2, '0');
  loaderFill.style.width = `${shown}%`;

  if (ready && loaderProgress > 98.4 && elapsed > 1250) {
    finishLoader();
  }
}

/* ------------------------------------------------------------------ */
/*  Performance governor                                              */
/* ------------------------------------------------------------------ */

let fpsAccum = 0;
let fpsFrames = 0;
let slowStrikes = 0;
let fastStrikes = 0;

function trackPerformance(now, rawDt) {
  fpsAccum += rawDt;
  fpsFrames += 1;

  if (fpsAccum < 0.7) return;

  fps = fpsFrames / fpsAccum;
  fpsAccum = 0;
  fpsFrames = 0;
  if (readoutFps) readoutFps.textContent = `${Math.round(fps)} FPS`;

  if (!adaptiveQuality || document.hidden || now - loaderStart < 3800) return;

  if (fps < 33) {
    slowStrikes += 1;
    fastStrikes = 0;
  } else if (fps > 56) {
    fastStrikes += 1;
    slowStrikes = 0;
  } else {
    slowStrikes = 0;
    fastStrikes = 0;
  }

  if (slowStrikes >= 2 && qualityScale > 0.64) {
    qualityScale = Math.max(0.64, qualityScale - 0.12);
    slowStrikes = 0;
    fastStrikes = 0;
    applyResolution();
  } else if (fastStrikes >= 5 && qualityScale < 1.0) {
    qualityScale = Math.min(1.0, qualityScale + 0.08);
    fastStrikes = 0;
    applyResolution();
  }
}

/* ------------------------------------------------------------------ */
/*  Main loop                                                         */
/* ------------------------------------------------------------------ */

function tick(now) {
  window.requestAnimationFrame(tick);

  const rawDt = Math.max(0.001, (now - lastFrameTime) / 1000);
  lastFrameTime = now;
  const dt = Math.min(rawDt, 0.05);

  simTime += dt;
  uniforms.uTime.value = simTime;
  gradePass.material.uniforms.uTime.value = simTime;

  updateCamera(now, dt);
  composer.render();
  firstFrameRendered = true;

  updateLoader(now, dt);
  trackPerformance(now, rawDt);
}

/* ------------------------------------------------------------------ */
/*  Boot                                                              */
/* ------------------------------------------------------------------ */

buildControls();
updateAutoOrbitUI();
applyResolution();
syncParams();
lastFrameTime = performance.now();
window.requestAnimationFrame(tick);
