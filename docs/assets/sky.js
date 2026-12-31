/* Schwarzschild lensing sky — WebGL2 fragment shader, no libraries.
 *
 * Units: G = c = M = 1, so r_h = 2, r_ph = 3, b_c = 3*sqrt(3) = 5.19615.
 * Screen radius is measured in units of b_c, so r = 1 is the edge of the shadow.
 *
 * The map is the same physics the Python library integrates, evaluated in the
 * small-angle form the strong-deflection limit allows:
 *
 *   alpha(r) = max( 0.7698 / r ,  -ln(r - 1) - 0.4003 )      r = b / b_c
 *
 *   weak field  alpha -> 4M/b          (recast in b_c units: 0.7698/r)
 *   critical    alpha -> -ln(b/b_c - 1) - 0.4003   (Bozza 2002)
 *
 * A source at sky radius, seen from the camera, is displaced outward by alpha:
 * sky(r) = r + alpha(r). Because alpha diverges as r -> 1, the whole sky is
 * compressed into the annulus just outside the shadow - which is exactly what
 * the photon ring is, and why it shows up here without drawing anything.
 */

const VERT = `#version 300 es
in vec2 p;
void main() { gl_Position = vec4(p, 0.0, 1.0); }
`;

const FRAG = `#version 300 es
precision highp float;

uniform vec2  uRes;
uniform float uTime;
uniform vec2  uParallax;

out vec4 frag;

float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

float noise(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  float a = hash21(i);
  float b = hash21(i + vec2(1.0, 0.0));
  float c = hash21(i + vec2(0.0, 1.0));
  float d = hash21(i + vec2(1.0, 1.0));
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

float fbm(vec2 p) {
  float v = 0.0, a = 0.5;
  for (int i = 0; i < 4; i++) { v += a * noise(p); p *= 2.03; a *= 0.5; }
  return v;
}

/* deflection in radians; r is the impact parameter in units of b_c */
float deflection(float r) {
  float weak   = 0.7698 / max(r, 1e-3);
  float strong = -log(max(r - 1.0, 1e-4)) - 0.4003;
  return clamp(max(weak, strong), 0.0, 3.2);
}

vec3 sky(vec2 q, float lod) {
  float t = uTime * 0.012;

  float cloud = fbm(q * 0.55 + vec2(t, -t * 0.7));
  float dust  = fbm(q * 1.45 - vec2(t * 1.6, 0.0));

  vec3 col = mix(vec3(0.012, 0.016, 0.026), vec3(0.055, 0.140, 0.175),
                 smoothstep(0.34, 0.86, cloud));
  col += vec3(0.135, 0.062, 0.020) * smoothstep(0.52, 1.0, dust) * 0.85;

  // three star layers, brighter and sparser as the scale drops
  for (int k = 0; k < 3; k++) {
    float sc = 7.0 * pow(2.35, float(k));
    vec2 g = q * sc + float(k) * 31.7;
    vec2 cell = floor(g);
    float h = hash21(cell);
    if (h > 0.887) {
      vec2 c = cell + vec2(hash21(cell + 1.37), hash21(cell + 7.71));
      float d = length(g - c);
      float mag = (h - 0.887) / 0.113;
      float core = smoothstep(0.055 + 0.075 * mag, 0.0, d);
      float halo = smoothstep(0.55, 0.0, d) * 0.16;
      vec3 tint = mix(vec3(0.72, 0.82, 1.0), vec3(1.0, 0.86, 0.70), hash21(cell + 3.1));
      col += tint * (core * 2.2 + halo) * mag * lod;
    }
  }
  return col;
}

void main() {
  vec2 uv = (gl_FragCoord.xy - 0.5 * uRes) / min(uRes.x, uRes.y);

  // 1 unit = b_c; the shadow then sits at r = 1.
  // The hole is deliberately off-centre: the left third of the frame is type.
  float scale = 0.205;
  vec2  centre = vec2(0.235, 0.045);
  vec2  q = (uv - centre) / scale;

  float r = length(q);

  vec3 col = vec3(0.0);

  if (r > 1.0) {
    float alpha = deflection(r);
    float rs = r + alpha;

    // the sky slides with the pointer and wheels slowly on its own: a camera
    // in orbit, not a hole that drifts
    vec2 dir = normalize(q);
    float spin = uTime * 0.021;
    mat2 R = mat2(cos(spin), -sin(spin), sin(spin), cos(spin));
    vec2 sample_at = R * (dir * rs) + uParallax * 0.55;

    // stars fade where the map is compressed, or the ring turns into aliasing
    float lod = exp(-alpha * 0.16);

    col = sky(sample_at, lod);

    // chromatic split, small enough to read as a prism and not a filter
    float ar = deflection(max(r - 0.004, 1.0001));
    float ab = deflection(r + 0.004);
    col.r += sky(R * (dir * (r + ar)) + uParallax * 0.55, lod).r * 0.10;
    col.b += sky(R * (dir * (r + ab)) + uParallax * 0.55, lod).b * 0.10;
  }

  // the shadow, with a softened lip so it does not alias at the ring
  float inside = smoothstep(1.0, 0.982, r);
  col *= (1.0 - inside);

  // photon ring: the compressed sky, drawn as the light it would be
  float ang = atan(q.y, q.x);
  float grain = fbm(vec2(ang * 2.6, 4.1) + vec2(uTime * 0.02, 0.0));
  float ring  = exp(-pow((r - 1.0) / 0.0075, 2.0)) * (0.45 + 0.75 * grain);
  float inner = exp(-pow((r - 1.0) / 0.055, 2.0));
  col += vec3(1.0, 0.74, 0.38) * ring * 1.25;
  col += vec3(0.95, 0.58, 0.26) * inner * 0.13;

  // horizon, faintly lit by the ring above it
  col += vec3(0.06, 0.05, 0.045) * inside;

  col = pow(col, vec3(0.92));
  frag = vec4(col, 1.0);
}
`;

export function createSky(canvas) {
  const gl = canvas.getContext("webgl2", {
    antialias: false,
    alpha: false,
    powerPreference: "high-performance",
    preserveDrawingBuffer: false,
  });
  if (!gl) return null;

  const compile = (type, src) => {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
      throw new Error(gl.getShaderInfoLog(s) || "shader compile failed");
    }
    return s;
  };

  let program;
  try {
    program = gl.createProgram();
    gl.attachShader(program, compile(gl.VERTEX_SHADER, VERT));
    gl.attachShader(program, compile(gl.FRAGMENT_SHADER, FRAG));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error("link failed");
  } catch (err) {
    console.warn("lensing shader unavailable:", err.message);
    return null;
  }

  gl.useProgram(program);

  const buf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  const loc = gl.getAttribLocation(program, "p");
  gl.enableVertexAttribArray(loc);
  gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);

  const uRes = gl.getUniformLocation(program, "uRes");
  const uTime = gl.getUniformLocation(program, "uTime");
  const uParallax = gl.getUniformLocation(program, "uParallax");

  const px = { x: 0, y: 0 };
  const smooth = { x: 0, y: 0 };

  function resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(canvas.clientWidth * dpr));
    const h = Math.max(1, Math.round(canvas.clientHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
      gl.viewport(0, 0, w, h);
    }
  }

  function frame(t) {
    resize();
    smooth.x += (px.x - smooth.x) * 0.045;
    smooth.y += (px.y - smooth.y) * 0.045;
    gl.uniform2f(uRes, canvas.width, canvas.height);
    gl.uniform1f(uTime, t / 1000);
    gl.uniform2f(uParallax, smooth.x, smooth.y);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  function pointer(nx, ny) {
    px.x = nx;
    px.y = ny;
  }

  return { frame, pointer };
}
