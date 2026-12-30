/**
 * Schwarzschild black hole — real-time ray marcher.
 *
 * Units: Schwarzschild radius r_s = 1.  The camera and all disk radii are
 * expressed in those units.  Null geodesics are integrated in pseudo-
 * Cartesian coordinates with the exact Schwarzschild "force"
 *
 *     d²x/dλ² = -3/2 · h² · x / r⁵,      h = |x × dx/dλ|
 *
 * which reproduces the 4GM/(c²b) light deflection and the photon sphere at
 * r = 1.5 r_s.  A velocity-Verlet / leapfrog step keeps |v| conserved and is
 * accurate enough for multiple photon orbits near the critical curve.
 */

export const blackHoleVertex = /* glsl */ `
  varying vec2 vUv;

  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

export const blackHoleFragment = /* glsl */ `
  precision highp float;

  varying vec2 vUv;

  uniform vec3  uCamPos;
  uniform vec3  uCamRight;
  uniform vec3  uCamUp;
  uniform vec3  uCamFwd;
  uniform float uAspect;
  uniform float uTanHalfFov;
  uniform float uTime;
  uniform float uOuter;
  uniform float uBright;
  uniform float uTemp;
  uniform float uTurb;
  uniform float uQuality;
  uniform float uLift;

  #define PI 3.14159265359
  #define STEPS 256
  #define RIN 2.58
  #define BCRIT 2.5980762

  /* ------------------------------------------------------------------ */
  /*  Hash & noise                                                       */
  /* ------------------------------------------------------------------ */

  float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
  }

  float hash13(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
  }

  float noise2(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = hash12(i);
    float b = hash12(i + vec2(1.0, 0.0));
    float c = hash12(i + vec2(0.0, 1.0));
    float d = hash12(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
  }

  float fbm2(vec2 p) {
    float value = 0.0;
    float amp = 0.52;
    mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
    for (int i = 0; i < 4; i++) {
      value += amp * noise2(p);
      p = rot * p * 2.03 + vec2(13.7, 7.1);
      amp *= 0.5;
    }
    return value;
  }

  float noise3(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);

    float n000 = hash13(i + vec3(0.0, 0.0, 0.0));
    float n100 = hash13(i + vec3(1.0, 0.0, 0.0));
    float n010 = hash13(i + vec3(0.0, 1.0, 0.0));
    float n110 = hash13(i + vec3(1.0, 1.0, 0.0));
    float n001 = hash13(i + vec3(0.0, 0.0, 1.0));
    float n101 = hash13(i + vec3(1.0, 0.0, 1.0));
    float n011 = hash13(i + vec3(0.0, 1.0, 1.0));
    float n111 = hash13(i + vec3(1.0, 1.0, 1.0));

    float nx00 = mix(n000, n100, f.x);
    float nx10 = mix(n010, n110, f.x);
    float nx01 = mix(n001, n101, f.x);
    float nx11 = mix(n011, n111, f.x);
    return mix(mix(nx00, nx10, f.y), mix(nx01, nx11, f.y), f.z);
  }

  float fbm3(vec3 p) {
    float value = 0.0;
    float amp = 0.52;
    for (int i = 0; i < 4; i++) {
      value += amp * noise3(p);
      p = p * 2.04 + vec3(11.3, 5.7, 8.9);
      amp *= 0.5;
    }
    return value;
  }

  /* ------------------------------------------------------------------ */
  /*  Deep-space background (evaluated with the LENSED escape direction) */
  /* ------------------------------------------------------------------ */

  vec2 cubeUV(vec3 d, out float face) {
    vec3 a = abs(d);
    if (a.x >= a.y && a.x >= a.z) {
      face = d.x > 0.0 ? 0.0 : 1.0;
      return vec2(d.y, d.z) / a.x * 0.5 + 0.5;
    }
    if (a.y >= a.z) {
      face = d.y > 0.0 ? 2.0 : 3.0;
      return vec2(d.x, d.z) / a.y * 0.5 + 0.5;
    }
    face = d.z > 0.0 ? 4.0 : 5.0;
    return vec2(d.x, d.y) / a.z * 0.5 + 0.5;
  }

  vec3 starLayer(vec3 dir, float density, float size, float seed) {
    float face;
    vec2 uv = cubeUV(dir, face);
    vec2 g = uv * density;
    vec2 cell = floor(g);
    vec2 f = fract(g);

    vec3 acc = vec3(0.0);

    // Current cell plus its four direct neighbours.  Star centres are padded
    // away from the cell edge so five lookup cells are sufficient.
    for (int i = 0; i < 5; i++) {
      vec2 nb;
      if (i == 0) nb = vec2(0.0, 0.0);
      else if (i == 1) nb = vec2(1.0, 0.0);
      else if (i == 2) nb = vec2(-1.0, 0.0);
      else if (i == 3) nb = vec2(0.0, 1.0);
      else nb = vec2(0.0, -1.0);

      vec2 id = cell + nb + vec2(face * 41.7 + seed * 13.3, face * 11.9 + seed * 7.7);
      float rnd = hash12(id);
      float present = step(0.80, rnd);

      vec2 jitter = vec2(hash12(id + vec2(3.7, 9.1)), hash12(id + vec2(13.3, 4.7)));
      vec2 sp = nb + vec2(0.22) + 0.56 * jitter;
      vec2 dv = f - sp;
      float d2 = dot(dv, dv);

      float r2 = hash12(id + vec2(21.7, 5.3));
      float bright = 0.10 + 2.7 * pow(r2, 7.0);
      float rad = size * (0.55 + 0.85 * pow(r2, 2.0));

      float core = exp(-d2 / (rad * rad * 0.55));
      float halo = exp(-d2 / (rad * rad * 8.0)) * 0.09;

      vec3 tint = mix(vec3(0.64, 0.79, 1.0), vec3(1.0, 0.80, 0.57), hash12(id + vec2(7.1, 2.3)));
      acc += tint * (core + halo) * bright * present;
    }

    return acc;
  }

  vec3 background(vec3 d) {
    vec3 col = vec3(0.0011, 0.0016, 0.0036);

    // A tilted galactic band with cool dust and warm stellar nurseries.
    vec3 bn = normalize(vec3(0.34, 0.80, -0.50));
    float band = exp(-pow(dot(d, bn) * 2.7, 2.0));

    float n1 = fbm3(d * 2.55 + vec3(4.1, 1.3, 7.7));
    float n2 = fbm3(d * 6.2 + vec3(1.7, 8.4, 2.2));
    float cloud = smoothstep(0.36, 0.77, n1 * 0.72 + n2 * 0.28);
    float dust = fbm3(d * 4.4 + vec3(9.2, 3.1, 5.8));

    vec3 cool = vec3(0.020, 0.048, 0.108);
    vec3 warm = vec3(0.112, 0.043, 0.020);
    vec3 neb = mix(cool, warm, smoothstep(0.40, 0.73, n2));
    neb *= band * cloud;
    neb *= 0.52 + 0.72 * smoothstep(0.30, 0.68, dust);
    col += neb * 0.74;

    // Barely-there blue veil, keeps the void from reading as flat black.
    float veil = pow(0.5 + 0.5 * dot(d, normalize(vec3(0.8, 0.12, 0.58))), 2.4);
    col += vec3(0.006, 0.012, 0.024) * veil;

    // Three star layers: bright anchors, mid field, distant dust of stars.
    col += starLayer(d, 21.0, 0.024, 1.0) * 1.42;
    col += starLayer(d, 47.0, 0.027, 2.0) * 0.98;
    col += starLayer(d, 98.0, 0.031, 3.0) * 0.66;

    return col;
  }

  /* ------------------------------------------------------------------ */
  /*  Accretion disk — sampled whenever a geodesic crosses y = 0          */
  /* ------------------------------------------------------------------ */

  // Sparse, twinkling hot clumps carried in the disk's sheared frame.
  // Because they live in the same ray-traced medium, they are lensed and
  // Doppler-boosted exactly like the gas around them.
  vec3 sparkField(vec2 q) {
    vec3 sum = vec3(0.0);
    for (int k = 0; k < 2; k++) {
      float fk = float(k);
      float scale = mix(4.6, 9.4, fk);
      vec2 g = q * scale + vec2(17.3 * fk + 1.1, -9.7 * fk + 3.3);
      vec2 cell = floor(g);
      vec2 f = fract(g);
      vec2 id = cell + vec2(31.7 * fk + 5.1, 12.9 * fk + 7.7);

      float rnd = hash12(id + vec2(1.3, 6.9));
      float present = smoothstep(0.67, 0.86, rnd);
      vec2 sp = vec2(0.23) + 0.54 * vec2(
        hash12(id + vec2(3.1, 7.7)),
        hash12(id + vec2(8.3, 2.9))
      );
      vec2 dv = f - sp;
      float d2 = dot(dv, dv);

      float size = mix(0.085, 0.108, fk);
      float core = exp(-d2 / (size * size));
      float halo = exp(-d2 / (size * size * 7.0)) * 0.15;
      float r2 = hash12(id + vec2(19.3, 4.1));
      float bright = 0.32 + 1.9 * pow(r2, 4.0);
      float twinkle = 0.72 + 0.28 * sin(uTime * (2.2 + 3.0 * r2) + rnd * 43.0);

      vec3 tint = mix(
        vec3(1.0, 0.58, 0.28),
        vec3(1.0, 0.93, 0.82),
        smoothstep(0.3, 0.9, hash12(id + vec2(7.7, 1.9)))
      );
      sum += tint * (core + halo) * bright * twinkle * present;
    }
    return sum;
  }

  vec4 sampleDisk(vec3 hit, vec3 rayDir) {
    float r = length(hit.xz);
    if (r < RIN * 0.94 || r > uOuter * 1.01) return vec4(0.0);

    float env = smoothstep(RIN, RIN + 0.58, r) * (1.0 - smoothstep(uOuter * 0.70, uOuter, r));
    if (env < 0.001) return vec4(0.0);

    float theta = atan(hit.z, hit.x);

    // Differential Keplerian shear: inner orbits sweep round much faster.
    float speed = mix(0.55, 2.45, uTurb);
    float spin = uTime * speed / pow(max(r, 1.8), 1.5);
    float ang = theta - spin - 1.2 * log(max(r, 1.0));

    // Rotating/shirring coordinates turn fbm into trailing spiral filaments.
    vec2 q = vec2(cos(ang), sin(ang)) * r;
    float n1 = fbm2(q * 0.72 + vec2(3.1, 8.4));
    float n2 = fbm2(q * 2.55 + vec2(-1.7, 4.9) + n1 * 0.8);
    float n3 = fbm2(q * 7.8 + vec2(n2 * 0.9, -n1 * 0.7) + vec2(11.3, 2.1));

    float cloud = smoothstep(0.24, 0.78, n1 * 0.60 + n2 * 0.40);
    float streak = smoothstep(0.33, 0.72, n3 * 0.55 + n2 * 0.45);
    float rings = 0.56 + 0.44 * sin(r * 5.3 - 1.7 * sin(ang * 2.0 + n1 * 3.0) + n1 * 5.0);

    float density = env * (0.17 + 0.96 * cloud) * (0.34 + 0.92 * streak);
    density *= mix(0.72, 1.08, rings);
    density *= mix(0.84, 1.27, uTurb);
    vec3 sparks = sparkField(q);

    // Temperature falls off roughly as r^-3/4 and is stirred by turbulence.
    float t = pow(RIN / max(r, RIN), 0.86) * (0.90 + 0.28 * cloud) * uTemp;

    vec3 cEmber = vec3(0.56, 0.10, 0.018);
    vec3 cCopper = vec3(1.00, 0.36, 0.075);
    vec3 cAmber = vec3(1.00, 0.68, 0.32);
    vec3 cIvory = vec3(1.00, 0.93, 0.80);
    vec3 cBlue = vec3(0.72, 0.84, 1.00);

    vec3 col = mix(cEmber, cCopper, smoothstep(0.04, 0.42, t));
    col = mix(col, cAmber, smoothstep(0.34, 0.74, t));
    col = mix(col, cIvory, smoothstep(0.68, 1.05, t));
    col = mix(col, cBlue, smoothstep(1.02, 1.42, t));

    // Relativistic Doppler beaming + gravitational redshift.  The approaching
    // side (left or right, depending on camera yaw) burns hotter and bluer.
    float rSafe = max(r, 1.5);
    float beta = clamp(
      sqrt(0.5 / rSafe) / sqrt(max(1.0 - 1.0 / rSafe, 0.08)),
      0.0,
      0.68
    );
    float gamma = inversesqrt(1.0 - beta * beta);
    vec3 velDir = normalize(vec3(-hit.z, 0.0, hit.x));
    float dop = 1.0 / (gamma * (1.0 - beta * dot(velDir, -rayDir)));
    float grav = sqrt(max(1.0 - 1.0 / max(r, 1.2), 0.06));
    float shift = clamp(dop * grav, 0.45, 1.85);

    float beam = pow(shift, 2.7);
    beam = mix(1.0, beam, 0.84);

    if (shift > 1.0) {
      col = mix(col, vec3(0.72, 0.85, 1.0), clamp((shift - 1.0) * 1.05, 0.0, 0.46));
    } else {
      col = mix(col, vec3(1.0, 0.34, 0.07), clamp((1.0 - shift) * 0.92, 0.0, 0.40));
    }

    float radialBoost = pow(RIN / max(r, RIN), 1.55);
    vec3 emitted = col * beam * uBright * (0.34 + radialBoost * 1.30);
    emitted *= density * 1.22;

    vec3 sparkCol = mix(
      vec3(1.05, 0.74, 0.50),
      vec3(0.90, 0.96, 1.08),
      clamp((shift - 0.72) * 0.8, 0.0, 1.0)
    );
    emitted += sparks * sparkCol * env * uBright * (0.42 + 0.38 * min(shift, 1.6));

    float alpha = clamp(density * 0.94, 0.0, 0.96);
    return vec4(emitted, alpha);
  }

  vec3 geodesicAccel(vec3 p, float h2) {
    float r2 = dot(p, p);
    float inv = inversesqrt(r2);
    float inv2 = inv * inv;
    return -1.5 * h2 * p * (inv2 * inv2 * inv);
  }

  /* ------------------------------------------------------------------ */
  /*  Main                                                               */
  /* ------------------------------------------------------------------ */

  void main() {
    vec2 uv = vUv * 2.0 - 1.0;
    uv.x *= uAspect;
    uv.y -= uLift;

    vec3 rd = normalize(
      uCamFwd + uCamRight * (uv.x * uTanHalfFov) + uCamUp * (uv.y * uTanHalfFov)
    );
    vec3 ro = uCamPos;

    float b = length(cross(ro, rd));
    float h2 = b * b;

    vec3 p = ro;
    vec3 v = rd;
    vec3 prevP = p;
    vec3 acc = geodesicAccel(p, h2);

    vec3 col = vec3(0.0);
    float trans = 1.0;
    bool captured = false;
    float escapeR2 = max(42.0, dot(ro, ro) * 5.0);

    // Quality lets the performance governor trade a little accuracy for fps.
    float stepScale = mix(0.088, 0.060, uQuality);

    for (int i = 0; i < STEPS; i++) {
      float r = length(p);
      float dt = clamp(stepScale * r, 0.020, 0.92);

      // Leapfrog / velocity-Verlet: kick, drift, kick.
      v += 0.5 * acc * dt;
      vec3 pn = p + v * dt;

      // Thin-disk crossing.  Interpolate the exact y = 0 point inside the step.
      if (prevP.y * pn.y < 0.0) {
        float tt = prevP.y / (prevP.y - pn.y);
        vec3 hit = mix(prevP, pn, tt);
        vec3 rayDir = normalize(v);
        vec4 disk = sampleDisk(hit, rayDir);
        if (disk.a > 0.0) {
          col += trans * disk.rgb;
          trans *= (1.0 - disk.a);
        }
      }

      float rn2 = dot(pn, pn);
      if (rn2 < 1.0) {
        captured = true;
        p = pn;
        break;
      }

      acc = geodesicAccel(pn, h2);
      v += 0.5 * acc * dt;

      prevP = p;
      p = pn;

      if (rn2 > escapeR2 && dot(p, v) > 0.0) break;
      if (trans < 0.018) break;
    }

    // The lensed sky.  A captured ray never reaches infinity.
    if (!captured && trans > 0.002) {
      vec3 sky = background(normalize(v));
      col += sky * trans;
    }

    // Photon ring: add a thin, slightly asymmetric glow pinned to the
    // Schwarzschild critical impact parameter b = 3√3/2 r_s.
    float bw = b > BCRIT ? 0.050 : 0.026;
    float ring = exp(-abs(b - BCRIT) / bw);
    ring += 0.22 * exp(-pow((b - BCRIT) / 0.16, 2.0));
    float ringMod = 0.88 + 0.12 * sin(uTime * 0.35 + atan(rd.y, rd.x) * 2.0);
    vec3 ringCol = vec3(1.0, 0.77, 0.53);
    col += ringCol * ring * (0.46 * uBright * ringMod);

    gl_FragColor = vec4(col, 1.0);
  }
`;
