/* ============================================================================
   lens instrument
   A Schwarzschild lens rendered per pixel, with its Jacobian.
   The map is one-dimensional (screen angle -> sky angle), so the whole
   geodesic problem collapses to a lookup table built on the CPU; the GPU
   only warps and samples it. Folds are where det J changes sign; sheets are
   where the map is many-to-one.
   ========================================================================= */

const { sqrt, abs, sin, cos, tan, asin, acos, atan2, asinh, sinh, exp, log, min, max,
        floor, ceil, round, sign, pow, PI } = Math;

const BC = 3 * sqrt(3);          /* critical impact parameter, M = 1 */
const PHI_MAX = 16 * PI;
const DPHI = 0.01;
const LUT_N = 2048;

/* ------------------------------------------------------------------ geodesic */

function thetaCrit(r0) {
  const s = (BC * sqrt(max(0, 1 - 2 / r0))) / r0;
  return asin(min(1, s));
}

/* u'' = -u + 3u^2  (u = 1/r, M = 1), integrated in the orbital plane.
   Returns the total swept angle phi, or captured. */
export function tracePhi(r0, theta, visit) {
  const u0 = 1 / r0;
  const s = sqrt(1 - 2 * u0);
  if (theta > PI - 1e-7) return { phi: 0, captured: false };
  let u = u0;
  let du = (u0 * s) / tan(theta);
  let phi = 0;
  const steps = ceil(PHI_MAX / DPHI);
  for (let i = 0; i < steps; i++) {
    if (visit) visit(phi, 1 / u);
    const k1u = du,        k1d = -u + 3 * u * u;
    const k2u = du + 0.5 * DPHI * k1d, k2d = -(u + 0.5 * DPHI * k1u) + 3 * pow(u + 0.5 * DPHI * k1u, 2);
    const k3u = du + 0.5 * DPHI * k2d, k3d = -(u + 0.5 * DPHI * k2u) + 3 * pow(u + 0.5 * DPHI * k2u, 2);
    const k4u = du + DPHI * k3d,       k4d = -(u + DPHI * k3u) + 3 * pow(u + DPHI * k3u, 2);
    const un = u + (DPHI / 6) * (k1u + 2 * k2u + 2 * k3u + k4u);
    const dun = du + (DPHI / 6) * (k1d + 2 * k2d + 2 * k3d + k4d);
    const uprev = u;
    u = un; du = dun;
    const phiPrev = phi;
    phi += DPHI;
    if (!isFinite(u)) return { phi, captured: false };
    if (u <= 1e-9) {
      const f = uprev / (uprev - u);
      return { phi: phiPrev + DPHI * f, captured: false };
    }
    if (u >= 0.5) return { phi, captured: true };
  }
  return { phi, captured: false, capped: true };
}

/* ----------------------------------------------------------------------- lut */
/* entries are uniform in a = asinh((theta - theta_c)/w), the coordinate in which
   the fold set is evenly spaced. */

export function buildLut(r0) {
  const tc = thetaCrit(r0);
  const w = max(2e-3, 0.02 * tc);
  const a0 = asinh((0 - tc) / w);
  const a1 = asinh((PI - tc) / w);
  const data = new Float32Array(LUT_N * 4);
  const thetas = new Float32Array(LUT_N);
  let folds = 0;
  let prevSign = 0;

  for (let i = 0; i < LUT_N; i++) {
    const a = a0 + ((a1 - a0) * i) / (LUT_N - 1);
    const theta = tc + w * sinh(a);
    thetas[i] = theta;
    const b = (r0 * sin(theta)) / sqrt(1 - 2 / r0);
    const captured = theta < PI / 2 && b < BC;

    let beta, detj, sheet;
    if (captured) {
      beta = 0; detj = 0; sheet = -1;
    } else {
      const h = max(1e-7, theta * 1e-4);
      const t1 = tracePhi(r0, theta);
      const t2 = tracePhi(r0, min(PI, theta + h));
      const phi = t1.phi;
      const beta2 = t2.phi - PI;
      beta = phi - PI;
      const dbdt = (beta2 - beta) / (min(PI, theta + h) - theta);
      const sB = sin(beta), sT = sin(theta);
      detj = (abs(sT) > 1e-9 ? sB / sT : 1) * dbdt;
      sheet = min(15, floor(phi / PI));
    }

    const sg = sign(detj);
    const isFold = !captured && prevSign !== 0 && sg !== 0 && sg !== prevSign;
    if (isFold) folds++;
    if (!captured) prevSign = sg;

    data[i * 4 + 0] = beta;
    data[i * 4 + 1] = detj;
    data[i * 4 + 2] = sheet;
    data[i * 4 + 3] = isFold ? 1 : (captured ? -1 : 0);
  }
  return { data, thetas, tc, w, a0, a1, folds, r0 };
}

/* ------------------------------------------------------------------- camera */

const state = {
  yaw: 0,
  pitch: 0.26,
  r0: 30,
  fold: false,
  sheet: false,
  lut: null,
  pointer: null,
  dirty: true,
};

let BAND = [0, 0, -1];

function camPos() {
  const cp = cos(state.pitch);
  return [state.r0 * cp * cos(state.yaw), state.r0 * sin(state.pitch), state.r0 * cp * sin(state.yaw)];
}

function basis() {
  const p = camPos();
  const len = sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
  const axis = [-p[0] / len, -p[1] / len, -p[2] / len];      /* camera -> hole */
  let up = [0, 1, 0];
  let right = [
    axis[1] * up[2] - axis[2] * up[1],
    axis[2] * up[0] - axis[0] * up[2],
    axis[0] * up[1] - axis[1] * up[0],
  ];
  let rl = sqrt(right[0] * right[0] + right[1] * right[1] + right[2] * right[2]);
  if (rl < 1e-6) { right = [1, 0, 0]; rl = 1; }
  right = [right[0] / rl, right[1] / rl, right[2] / rl];
  const upv = [
    right[1] * axis[2] - right[2] * axis[1],
    right[2] * axis[0] - right[0] * axis[2],
    right[0] * axis[1] - right[1] * axis[0],
  ];
  return { pos: p, axis, right, up: upv };
}

/* ---------------------------------------------------------------- shaders */

const VERT = `#version 300 es
void main(){
  vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;

const FRAG = `#version 300 es
precision highp float;
uniform vec2 uRes;
uniform vec3 uAxis, uRight, uUp, uBand;
uniform float uTan, uAspect;
uniform sampler2D uLut;
uniform int uN;
uniform float uA0, uA1, uW, uTc;
uniform int uFold, uSheet;
out vec4 fragColor;

const vec3 FOLD = vec3(1.0, 0.30, 0.56);
const vec3 SHADOW = vec3(0.004, 0.006, 0.014);

float hash13(vec3 p){
  p = fract(p * 0.1031);
  p += dot(p, p.yzx + 33.33);
  return fract((p.x + p.y) * p.z);
}

float noise(vec3 p){
  vec3 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  float a = mix(hash13(i), hash13(i + vec3(1,0,0)), f.x);
  float b = mix(hash13(i + vec3(0,1,0)), hash13(i + vec3(1,1,0)), f.x);
  float c = mix(hash13(i + vec3(0,0,1)), hash13(i + vec3(1,0,1)), f.x);
  float d = mix(hash13(i + vec3(0,1,1)), hash13(i + vec3(1,1,1)), f.x);
  return mix(mix(a, b, f.y), mix(c, d, f.y), f.z);
}

float fbm(vec3 p){
  float s = 0.0, a = 0.5;
  for (int i = 0; i < 3; i++){ s += a * noise(p); p *= 2.07; a *= 0.5; }
  return s;
}

float starLayer(vec3 d, float S, float cut){
  vec3 p = d * S;
  vec3 i = floor(p);
  float h = hash13(i);
  if (h < cut) return 0.0;
  vec3 c = vec3(hash13(i + 1.7), hash13(i + 3.1), hash13(i + 5.3)) - 0.5;
  float r = length(fract(p) - 0.5 - c * 0.5);
  return smoothstep(0.16, 0.0, r) * (0.35 + 0.65 * hash13(i + 9.1));
}

vec3 sky(vec3 d){
  float b = dot(d, uBand);
  float band = exp(-(b * b) / 0.055);
  float n = fbm(d * 2.3);
  vec3 col = mix(vec3(0.006, 0.009, 0.020), vec3(0.05, 0.085, 0.155), band * (0.35 + 0.95 * n));
  col += vec3(0.02, 0.055, 0.075) * pow(max(0.0, n - 0.42), 2.0) * 2.2;
  float s = starLayer(d, 84.0, 0.88) * 1.15 + starLayer(d, 168.0, 0.78) * 0.5;
  s *= 0.55 + 1.6 * band;
  col += vec3(0.86, 0.93, 1.0) * s;
  return col;
}

vec3 sheetColor(float s){
  if (s < 0.5) return vec3(0.30, 0.38, 0.50);
  if (s < 1.5) return vec3(0.31, 0.89, 0.77);
  if (s < 2.5) return vec3(0.61, 0.55, 1.00);
  if (s < 3.5) return vec3(1.00, 0.30, 0.56);
  if (s < 4.5) return vec3(1.00, 0.62, 0.36);
  return vec3(0.92, 0.95, 1.00);
}

void main(){
  vec2 p = (gl_FragCoord.xy / uRes) * 2.0 - 1.0;
  vec3 d = normalize(uAxis + uRight * (p.x * uTan * uAspect) + uUp * (p.y * uTan));
  float ct = clamp(dot(d, uAxis), -1.0, 1.0);
  float th = acos(ct);
  float st = sqrt(max(0.0, 1.0 - ct * ct));
  vec3 tang = st > 1e-6 ? (d - ct * uAxis) / st : uRight;

  float a = asinh((th - uTc) / uW);
  float x = (a - uA0) / (uA1 - uA0);
  float idx = clamp(x, 0.0, 1.0) * float(uN - 1);
  int i0 = int(floor(idx));
  int i1 = min(i0 + 1, uN - 1);
  float f = idx - float(i0);
  vec4 L0 = texelFetch(uLut, ivec2(i0, 0), 0);
  vec4 L1 = texelFetch(uLut, ivec2(i1, 0), 0);

  bool captured = L0.a < -0.5;
  float beta = mix(L0.r, L1.r, f);
  float detj = mix(L0.g, L1.g, f);
  float sheet = mix(L0.b, L1.b, f);

  vec3 col;
  if (captured){
    col = SHADOW;
  } else {
    vec3 outDir = cos(beta) * uAxis + sin(beta) * tang;
    col = sky(outDir);
  }

  /* the detector: a fold is a sign change of det J between neighbouring samples */
  bool ring = (L0.a > 0.5) || (L1.a > 0.5);
  float mag = abs(detj);
  float soft = captured ? 0.0 : 1.0 - smoothstep(-2.5, 1.5, log(max(mag, 1e-12)));

  if (uFold == 1 && !captured){
    col = mix(col, FOLD, 0.10 * soft);
    if (ring) col = mix(col, FOLD, 0.85);
  }
  if (uSheet == 1 && !captured){
    vec3 sc = sheetColor(floor(sheet + 0.5));
    col = col * mix(vec3(1.0), sc * 2.1, 0.70) + sc * 0.016;
    if (ring) col = mix(col, vec3(0.92, 0.95, 1.0), 0.14);
  }

  /* vignette so the instrument reads as a lens, not a wallpaper */
  float r2 = dot(p, p);
  col *= 1.0 - 0.28 * smoothstep(0.4, 1.9, r2);
  col = pow(max(col, 0.0), vec3(0.92));
  fragColor = vec4(col, 1.0);
}`;

/* ------------------------------------------------------------------ webgl */

function initGL(canvas) {
  const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, powerPreference: 'high-performance' });
  if (!gl) return null;

  const compile = (type, src) => {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      console.error(gl.getShaderInfoLog(sh));
      return null;
    }
    return sh;
  };
  const vs = compile(gl.VERTEX_SHADER, VERT);
  const fs = compile(gl.FRAGMENT_SHADER, FRAG);
  if (!vs || !fs) return null;
  const prog = gl.createProgram();
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    console.error(gl.getProgramInfoLog(prog));
    return null;
  }
  gl.useProgram(prog);

  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.activeTexture(gl.TEXTURE0);

  const U = {};
  ['uRes', 'uAxis', 'uRight', 'uUp', 'uBand', 'uTan', 'uAspect', 'uLut', 'uN',
   'uA0', 'uA1', 'uW', 'uTc', 'uFold', 'uSheet'].forEach((n) => { U[n] = gl.getUniformLocation(prog, n); });

  return { gl, tex, U, prog };
}

/* ------------------------------------------------------------------- paint */

const FOV = 62 * PI / 180;

function render(glc, canvas) {
  const { gl, tex, U } = glc;
  const lut = state.lut;
  const b = basis();

  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, LUT_N, 1, 0, gl.RGBA, gl.FLOAT, lut.data);
  gl.uniform1i(U.uLut, 0);
  gl.uniform2f(U.uRes, canvas.width, canvas.height);
  gl.uniform3f(U.uAxis, b.axis[0], b.axis[1], b.axis[2]);
  gl.uniform3f(U.uRight, b.right[0], b.right[1], b.right[2]);
  gl.uniform3f(U.uUp, b.up[0], b.up[1], b.up[2]);
  gl.uniform3f(U.uBand, BAND[0], BAND[1], BAND[2]);
  gl.uniform1f(U.uTan, tan(FOV / 2));
  gl.uniform1f(U.uAspect, canvas.width / canvas.height);
  gl.uniform1i(U.uN, LUT_N);
  gl.uniform1f(U.uA0, lut.a0);
  gl.uniform1f(U.uA1, lut.a1);
  gl.uniform1f(U.uW, lut.w);
  gl.uniform1f(U.uTc, lut.tc);
  gl.uniform1i(U.uFold, state.fold ? 1 : 0);
  gl.uniform1i(U.uSheet, state.sheet ? 1 : 0);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
}

/* ---------------------------------------------------------------- fallback */

function paintFallback(canvas) {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const w = canvas.width, h = canvas.height;
  const lut = state.lut;
  const img = ctx.createImageData(w, h);
  const cx = w / 2, cy = h / 2;
  const R = min(w, h) * 0.46;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const dx = (x - cx) / R, dy = (y - cy) / R;
      const th = atan2(sqrt(dx * dx + dy * dy), 1 / tan(FOV / 2));
      const i = min(LUT_N - 1, max(0, round((asinh((th - lut.tc) / lut.w) - lut.a0) / (lut.a1 - lut.a0) * (LUT_N - 1))));
      const cap = lut.data[i * 4 + 3] < -0.5;
      const s = lut.data[i * 4 + 2];
      const c = cap ? [4, 6, 14] : s < 0.5 ? [60, 80, 110] : s < 1.5 ? [40, 200, 170]
        : s < 2.5 ? [140, 130, 240] : s < 3.5 ? [240, 80, 140] : [235, 240, 255];
      const k = (y * w + x) * 4;
      img.data[k] = c[0]; img.data[k + 1] = c[1]; img.data[k + 2] = c[2]; img.data[k + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}

/* ------------------------------------------------------------------ atlas */

function paintAtlas(canvas) {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const lut = state.lut;
  const dpr = min(window.devicePixelRatio || 1, 2);
  const W = canvas.clientWidth, H = canvas.clientHeight;
  canvas.width = W * dpr; canvas.height = H * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);

  let bmax = -1e9, bmin = 1e9, xc = 1;
  for (let i = 0; i < LUT_N; i++) {
    if (lut.data[i * 4 + 3] < -0.5) continue;
    xc = min(xc, i / (LUT_N - 1));
    bmax = max(bmax, lut.data[i * 4]);
    bmin = min(bmin, lut.data[i * 4]);
  }
  if (bmax < bmin) return;

  const pad = { l: 58, r: 18, t: 22, b: 36 };
  const iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;
  const yMax = (ceil(bmax / PI) + 0.32) * PI;
  const yMin = bmin - 0.45;
  const X = (x) => pad.l + x * iw;
  const Y = (b) => pad.t + (1 - (b - yMin) / (yMax - yMin)) * ih;

  ctx.font = '10px "IBM Plex Mono", ui-monospace, monospace';
  ctx.textBaseline = 'middle';

  /* the shadow: screen angles that fall in */
  if (xc > 0.004) {
    ctx.fillStyle = 'rgba(255,255,255,.022)';
    ctx.fillRect(pad.l, pad.t, X(xc) - pad.l, ih);
    ctx.strokeStyle = 'rgba(255,77,143,.30)';
    ctx.setLineDash([3, 4]);
    ctx.beginPath(); ctx.moveTo(X(xc), pad.t); ctx.lineTo(X(xc), pad.t + ih); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = 'rgba(255,77,143,.6)';
    ctx.fillText('shadow', pad.l + 8, pad.t + 14);
  }

  /* sheet bands between fold crossings */
  const marks = [];
  let prev = null;
  for (let i = 0; i < LUT_N; i++) {
    if (lut.data[i * 4 + 3] < 0.5) continue;
    const x = i / (LUT_N - 1);
    marks.push({ x, b: lut.data[i * 4], s: floor(lut.data[i * 4 + 2] + 0.5) });
    if (prev !== null) {
      const w = X(x) - X(prev.x);
      ctx.fillStyle = sheetCss(prev.s, 0.075);
      ctx.fillRect(X(prev.x), pad.t, w, ih);
      if (w > 58) {
        ctx.fillStyle = sheetCss(prev.s, 0.62);
        ctx.textAlign = 'center';
        ctx.fillText('sheet ' + prev.s, X(prev.x) + w / 2, pad.t + ih - 14);
        ctx.textAlign = 'left';
      }
    }
    prev = { x, s: lut.data[i * 4 + 2] };
  }

  /* beta = k pi guides */
  for (let k = -1; k <= ceil(yMax / PI); k++) {
    const b = k * PI;
    if (b < yMin || b > yMax) continue;
    ctx.strokeStyle = k === 0 ? 'rgba(255,77,143,.30)' : 'rgba(124,139,156,.16)';
    ctx.setLineDash(k === 0 ? [] : [3, 5]);
    ctx.beginPath(); ctx.moveTo(pad.l, Y(b)); ctx.lineTo(W - pad.r, Y(b)); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = k === 0 ? 'rgba(255,77,143,.8)' : 'rgba(124,139,156,.65)';
    ctx.fillText(k === 0 ? 'β = 0' : (k === 1 ? 'β = π' : 'β = ' + k + 'π'), 8, Y(b));
  }

  /* the curve */
  ctx.strokeStyle = 'rgba(79,227,196,.95)';
  ctx.lineWidth = 1.7;
  ctx.lineJoin = 'round';
  ctx.beginPath();
  let started = false;
  for (let i = 0; i < LUT_N; i++) {
    if (lut.data[i * 4 + 3] < -0.5) { started = false; continue; }
    const x = X(i / (LUT_N - 1)), y = Y(lut.data[i * 4]);
    if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
  }
  ctx.stroke();

  /* fold dots sit on the curve, at the crossing itself */
  marks.forEach((m) => {
    ctx.fillStyle = 'rgba(255,77,143,.95)';
    ctx.beginPath(); ctx.arc(X(m.x), Y(m.b), 3, 0, 2 * PI); ctx.fill();
    ctx.strokeStyle = 'rgba(255,77,143,.28)';
    ctx.beginPath(); ctx.moveTo(X(m.x), Y(m.b)); ctx.lineTo(X(m.x), pad.t + ih); ctx.stroke();
  });
  marks.forEach((m, n) => {
    if (n > 5) return;
    ctx.fillStyle = 'rgba(255,77,143,.7)';
    ctx.textAlign = 'center';
    ctx.fillText('f' + (n + 1), X(m.x), pad.t + ih + 12);
    ctx.textAlign = 'left';
  });

  /* theta ticks */
  [0.2, 0.3, 0.5, 1.0].forEach((th) => {
    if (W < 480 || th <= lut.tc || th > PI) return;
    const x = X((asinh((th - lut.tc) / lut.w) - lut.a0) / (lut.a1 - lut.a0));
    ctx.strokeStyle = 'rgba(124,139,156,.35)';
    ctx.beginPath(); ctx.moveTo(x, pad.t + ih); ctx.lineTo(x, pad.t + ih + 4); ctx.stroke();
    ctx.fillStyle = 'rgba(124,139,156,.6)';
    ctx.textAlign = 'center';
    ctx.fillText(th === 1 ? '1' : String(th), x, pad.t + ih + 24);
    ctx.textAlign = 'left';
  });
  ctx.fillStyle = 'rgba(124,139,156,.5)';
  ctx.textAlign = 'right';
  ctx.fillText('θ, warped →', W - pad.r, pad.t + 12);
  ctx.textAlign = 'left';

  /* pointer marker, shared with the 3D view */
  const pt = state.pointer;
  if (pt && pt.x >= 0 && pt.x <= 1) {
    const i = min(LUT_N - 1, max(0, round(pt.x * (LUT_N - 1))));
    const b = lut.data[i * 4];
    const cap = lut.data[i * 4 + 3] < -0.5;
    ctx.strokeStyle = 'rgba(232,239,246,.3)';
    ctx.beginPath(); ctx.moveTo(X(pt.x), pad.t); ctx.lineTo(X(pt.x), pad.t + ih); ctx.stroke();
    ctx.fillStyle = cap ? 'rgba(255,77,143,.9)' : '#E8EFF6';
    ctx.beginPath(); ctx.arc(X(pt.x), cap ? pad.t + ih : Y(b), 3, 0, 2 * PI); ctx.fill();
  }
  canvas.dataset.folds = String(lut.folds);
}

function sheetCss(s, a) {
  const c = s < 0 ? [76, 96, 128] : s < 1 ? [79, 227, 196] : s < 2 ? [155, 140, 255]
    : s < 3 ? [255, 77, 143] : s < 4 ? [255, 158, 92] : [235, 240, 255];
  return 'rgba(' + c[0] + ',' + c[1] + ',' + c[2] + ',' + a + ')';
}

/* ------------------------------------------------------------------ wiring */

export function mount() {
  const canvas = document.getElementById('view');
  const atlas = document.getElementById('atlas');
  if (!canvas || !atlas) return;

  state.lut = buildLut(state.r0);
  BAND = basis().right;

  const glc = initGL(canvas);
  const dpr = min(window.devicePixelRatio || 1, 1.6);

  const resize = () => {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    canvas.width = max(2, round(w * dpr));
    canvas.height = max(2, round(h * dpr));
    state.dirty = true;
  };
  resize();
  addEventListener('resize', () => { resize(); paintAtlas(atlas); }, { passive: true });

  const frame = () => {
    if (state.dirty) {
      state.dirty = false;
      if (glc) render(glc, canvas); else paintFallback(canvas);
      paintAtlas(atlas);
      syncReadouts();
    }
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);

  /* ---- drag to orbit, wheel to move the camera */
  let dragging = false, lastX = 0, lastY = 0;
  canvas.addEventListener('pointerdown', (e) => {
    dragging = true; lastX = e.clientX; lastY = e.clientY;
    canvas.setPointerCapture(e.pointerId);
    canvas.classList.add('is-dragging');
  });
  canvas.addEventListener('pointermove', (e) => {
    if (dragging) {
      state.yaw -= (e.clientX - lastX) * 0.006;
      state.pitch = max(-1.35, min(1.35, state.pitch + (e.clientY - lastY) * 0.006));
      lastX = e.clientX; lastY = e.clientY;
      state.dirty = true;
    }
    probeAt(e);
  });
  const stop = () => { dragging = false; canvas.classList.remove('is-dragging'); };
  canvas.addEventListener('pointerup', stop);
  canvas.addEventListener('pointercancel', stop);
  canvas.addEventListener('pointerleave', () => { state.pointer = null; state.dirty = true; });

  canvas.addEventListener('wheel', (e) => {
    if (!e.shiftKey) return;
    e.preventDefault();
    state.r0 = max(3.3, min(160, state.r0 * exp(e.deltaY * 0.0012)));
    state.lut = buildLut(state.r0);
    state.dirty = true;
    const slider = document.getElementById('r0');
    if (slider) slider.value = String(state.r0);
  }, { passive: false });

  /* ---- readouts */
  function probeAt(e) { probeFrom(e.clientX, e.clientY); }

  function probeFrom(cx, cy) {
    const rect = canvas.getBoundingClientRect();
    const px = ((cx - rect.left) / rect.width) * 2 - 1;
    const py = 1 - ((cy - rect.top) / rect.height) * 2;
    const b = basis();
    const aspect = rect.width / rect.height;
    const t = tan(FOV / 2);
    const d = [
      b.axis[0] + b.right[0] * px * t * aspect + b.up[0] * py * t,
      b.axis[1] + b.right[1] * px * t * aspect + b.up[1] * py * t,
      b.axis[2] + b.right[2] * px * t * aspect + b.up[2] * py * t,
    ];
    const dl = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    const th = acos(max(-1, min(1, (d[0] * b.axis[0] + d[1] * b.axis[1] + d[2] * b.axis[2]) / dl)));
    state.pointer = {
      theta: th,
      x: (asinh((th - state.lut.tc) / state.lut.w) - state.lut.a0) / (state.lut.a1 - state.lut.a0),
    };
    state.dirty = true;
  }

  function syncReadouts() {
    const lut = state.lut;
    const set = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
    set('ro-folds', String(lut.folds));
    set('ro-r0', lut.r0.toFixed(1));
    set('ro-tc', (lut.tc * 180 / PI).toFixed(2) + '°');
    const p = state.pointer;
    if (p) {
      const i = min(LUT_N - 1, max(0, round(p.x * (LUT_N - 1))));
      const beta = lut.data[i * 4];
      const detj = lut.data[i * 4 + 1];
      const sheet = lut.data[i * 4 + 2];
      const cap = lut.data[i * 4 + 3] < -0.5;
      set('ro-theta', p.theta.toFixed(3) + ' rad');
      set('ro-b', cap ? '< b_c' : (abs(sin(p.theta)) > 1e-6
        ? ((lut.r0 * sin(p.theta) / sqrt(1 - 2 / lut.r0)) / BC).toFixed(3) + ' b_c' : '—'));
      set('ro-beta', cap ? '—' : beta.toFixed(2) + ' rad');
      set('ro-detj', cap ? '—' : (abs(detj) < 1e-9 ? '0' : detj.toExponential(2)));
      set('ro-sheet', cap ? 'horizon' : (sheet < 0 ? '—' : String(sheet)));
    }
  }

  /* ---- toggles + slider */
  const bind = (id, key) => {
    const el = document.getElementById(id);
    if (!el) return;
    const paint = () => el.setAttribute('aria-pressed', String(!!state[key]));
    paint();
    el.addEventListener('click', () => { state[key] = !state[key]; paint(); state.dirty = true; });
  };
  bind('t-fold', 'fold');
  bind('t-sheet', 'sheet');

  const slider = document.getElementById('r0');
  if (slider) {
    slider.value = String(state.r0);
    slider.addEventListener('input', () => {
      state.r0 = Number(slider.value);
      state.lut = buildLut(state.r0);
      state.dirty = true;
    });
  }

  const reset = document.getElementById('reset-view');
  if (reset) {
    reset.addEventListener('click', () => {
      state.yaw = 0; state.pitch = 0.26; state.r0 = 30;
      if (slider) slider.value = '30';
      state.lut = buildLut(state.r0);
      state.dirty = true;
    });
  }

  const r0 = canvas.getBoundingClientRect();
  probeFrom(r0.left + r0.width * 0.62, r0.top + r0.height * 0.5);
  paintAtlas(atlas);
  syncReadouts();
  window.__lens = state;
}

/* ------------------------------------------------------------------ chrome */
/* progress line, active nav, copy buttons, counters. No dependencies. */

export function chrome() {
  const root = document.documentElement;
  root.classList.remove('no-js');

  const bar = document.querySelector('.progress-line');
  if (bar) {
    const onScroll = () => {
      const max = root.scrollHeight - innerHeight;
      bar.style.transform = 'scaleX(' + (max > 0 ? scrollY / max : 0) + ')';
    };
    addEventListener('scroll', onScroll, { passive: true });
    addEventListener('resize', onScroll);
    onScroll();
  }

  const links = [...document.querySelectorAll('.nav a[href^="#"]')];
  const sections = links.map((a) => document.querySelector(a.getAttribute('href'))).filter(Boolean);
  if (sections.length && 'IntersectionObserver' in window) {
    const seen = new Map();
    const io = new IntersectionObserver((entries) => {
      entries.forEach((e) => seen.set(e.target.id, e.isIntersecting));
      const active = sections.find((s) => seen.get(s.id));
      links.forEach((a) => {
        const on = !!active && a.getAttribute('href') === '#' + active.id;
        a.classList.toggle('is-on', on);
        if (on) a.setAttribute('aria-current', 'true'); else a.removeAttribute('aria-current');
      });
    }, { rootMargin: '-15% 0px -70% 0px' });
    sections.forEach((s) => io.observe(s));
  }

  document.querySelectorAll('.copy').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const t = document.getElementById(btn.dataset.copy);
      if (!t) return;
      const text = t.innerText.trim();
      try { await navigator.clipboard.writeText(text); }
      catch {
        const ta = document.createElement('textarea');
        ta.value = text; ta.style.position = 'fixed'; ta.style.opacity = '0';
        document.body.appendChild(ta); ta.select(); document.execCommand('copy'); ta.remove();
      }
      const was = btn.textContent;
      btn.textContent = 'copied';
      btn.classList.add('is-done');
      setTimeout(() => { btn.textContent = was; btn.classList.remove('is-done'); }, 1400);
    });
  });

  const fmt = (n) => Math.round(n).toLocaleString('en-US').replace(/,/g, ' ');
  const counters = [...document.querySelectorAll('[data-count]')];
  const run = (el) => {
    const target = Number(el.dataset.count);
    const t0 = performance.now();
    const dur = 900;
    const tick = (t) => {
      const k = Math.min(1, (t - t0) / dur);
      el.textContent = fmt(target * (1 - pow(1 - k, 3)));
      if (k < 1) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  };
  if (counters.length && 'IntersectionObserver' in window) {
    const io = new IntersectionObserver((entries) => {
      entries.forEach((e) => {
        if (e.isIntersecting) { run(e.target); io.unobserve(e.target); }
      });
    }, { threshold: 0.6 });
    counters.forEach((c) => io.observe(c));
  } else counters.forEach(run);
}
