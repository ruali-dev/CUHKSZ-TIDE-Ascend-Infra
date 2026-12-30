export const gradeVertex = /* glsl */ `
  varying vec2 vUv;

  void main() {
    vUv = uv;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

export const gradeFragment = /* glsl */ `
  precision highp float;

  uniform sampler2D tDiffuse;
  uniform vec2 uResolution;
  uniform float uTime;
  uniform float uAberration;

  varying vec2 vUv;

  float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
  }

  void main() {
    vec2 uv = vUv;
    vec2 c = uv - 0.5;
    float r2 = dot(c, c);

    // Subtle anamorphic lens fringing, stronger toward the frame edge.
    vec2 fringe = c * (0.0009 + r2 * 0.0042) * uAberration;
    vec3 col;
    col.r = texture2D(tDiffuse, uv + fringe).r;
    col.g = texture2D(tDiffuse, uv).g;
    col.b = texture2D(tDiffuse, uv - fringe).b;

    // Gentle film print grade: warm highlights, cool lifted shadows.
    float luma = dot(col, vec3(0.299, 0.587, 0.114));
    col *= vec3(1.016, 1.004, 0.986);
    col += vec3(0.0012, 0.0020, 0.0042) * (1.0 - luma);

    // Optical vignette.
    float vig = smoothstep(0.93, 0.24, length(c * vec2(1.0, 1.08)));
    col *= mix(0.66, 1.0, vig);

    // Fine, animated film grain — also acts as dither on the dark gradients.
    vec2 grainCoord = gl_FragCoord.xy + vec2(uTime * 163.7, uTime * 91.3);
    float grain = hash12(floor(grainCoord)) - 0.5;
    col += grain * 0.028 * (1.0 - 0.58 * luma);

    gl_FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
  }
`;
