/* The same null geodesics the Python library integrates, in the browser.
 *
 *   x'' = -3 M h^2 x / r^5 ,   h = |x cross v| = b   (conserved)
 *
 * M = 1, so r_h = 2, r_ph = 3, b_c = 3*sqrt(3). RK4 on (x, v), exactly the
 * scheme prt.integrate_rk4 uses, so what moves on this page is the library's
 * equation and not a lookalike animation.
 */

export const M = 1;
export const R_HORIZON = 2 * M;
export const R_PHOTON = 3 * M;
export const B_CRIT = 3 * Math.sqrt(3) * M;

const CAPTURED = 1;
const ESCAPED = 2;

function accel(x, y, h2, out) {
  const r2 = x * x + y * y;
  const r = Math.sqrt(r2);
  // -3 h^2 x / r^5 = -(3 h^2 / r^5) x
  const k = (-3 * h2) / (r2 * r2 * r);
  out[0] = k * x;
  out[1] = k * y;
}

const _a = [0, 0], _a2 = [0, 0], _a3 = [0, 0], _a4 = [0, 0];

/** RK4 one step of (x, v) under x'' = a(x). Writes into sx/sy/svx/svy. */
function rk4(s, dt, h2) {
  const { x, y, vx, vy } = s;
  accel(x, y, h2, _a);

  const x1 = x + 0.5 * dt * vx, y1 = y + 0.5 * dt * vy;
  const vx1 = vx + 0.5 * dt * _a[0], vy1 = vy + 0.5 * dt * _a[1];
  accel(x1, y1, h2, _a2);

  const x2 = x + 0.5 * dt * vx1, y2 = y + 0.5 * dt * vy1;
  const vx2 = vx + 0.5 * dt * _a2[0], vy2 = vy + 0.5 * dt * _a2[1];
  accel(x2, y2, h2, _a3);

  const x3 = x + dt * vx2, y3 = y + dt * vy2;
  const vx3 = vx + dt * _a3[0], vy3 = vy + dt * _a3[1];
  accel(x3, y3, h2, _a4);

  s.x = x + (dt / 6) * (vx + 2 * vx1 + 2 * vx2 + vx3);
  s.y = y + (dt / 6) * (vy + 2 * vy1 + 2 * vy2 + vy3);
  s.vx = vx + (dt / 6) * (_a[0] + 2 * _a2[0] + 2 * _a3[0] + _a4[0]);
  s.vy = vy + (dt / 6) * (_a[1] + 2 * _a2[1] + 2 * _a3[1] + _a4[1]);
}

/** Trace one ray from x = (-D, b) along +x. Returns the sampled path. */
export function trace(b, { dt = 0.12, D = 26, steps = 620 } = {}) {
  const s = { x: -D, y: b, vx: 1, vy: 0 };
  const h2 = b * b; // |x x v| with x = (-D, b), v = (1, 0)
  const xs = new Float32Array(steps + 1);
  const ys = new Float32Array(steps + 1);
  xs[0] = s.x;
  ys[0] = s.y;
  let n = 0;
  let status = 0;

  for (let i = 0; i < steps; i++) {
    rk4(s, dt, h2);
    n = i + 1;
    xs[n] = s.x;
    ys[n] = s.y;
    const r = Math.hypot(s.x, s.y);
    if (r <= R_HORIZON) { status = CAPTURED; break; }
    // it can leave on either side after swinging round the hole
    if (i > 8 && r > D * 1.55 && r > 6) { status = ESCAPED; break; }
  }

  return { xs, ys, n, status, b };
}

/* ------------------------------------------------------------------ canvas */

function fit(ctx, cv, wx, wy, ax = 0.66, ay = 0.42) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = cv.clientWidth, h = cv.clientHeight;
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
    cv.width = Math.round(w * dpr);
    cv.height = Math.round(h * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const s = Math.min(w / (2 * wx), h / (2 * wy));
  ctx.translate(w * ax, h * ay);
  ctx.scale(s, -s); // y up
  return { scale: s, w, h, dpr };
}

const AMBER = "#e0a44b";
const TEAL = "#62c9d6";

/** The 60-ray lockstep scene, precomputed once, revealed step by step. */
export function createBundle(canvas) {
  const ctx = canvas.getContext("2d");
  const D = 16;
  const rays = [];
  const N = 60;
  for (let i = 0; i < N; i++) {
    // 30 inside b_c, 30 outside, packed near the critical value where it matters
    const b = i < N / 2
      ? 2.6 + (B_CRIT - 2.68) * (i / (N / 2 - 1))
      : B_CRIT + 0.02 + (9.0 - B_CRIT) * ((i - N / 2) / (N / 2 - 1));
    rays.push(trace(b, { D, dt: 0.075, steps: 900 }));
  }
  const longest = rays.reduce((m, r) => Math.max(m, r.n), 0);

  let progress = 0;
  let playing = true;
  const SPEED = longest / 210; // ~3.5 s to full extent, then it holds and restarts

  function geo() {
    return fit(ctx, canvas, D + 2.5, 11.0);
  }

  function frame() {
    const { w, h, scale } = geo();
    ctx.clearRect(0, 0, w, h);
    const px = 1 / scale; // one CSS pixel, in world units

    // guides first, so the rays read as the subject. The dashed circle is
    // stroked inside a save/restore: dash state is sticky and will bead the rays.
    ctx.save();
    ctx.beginPath();
    ctx.arc(0, 0, B_CRIT, 0, Math.PI * 2);
    ctx.setLineDash([4 * px, 7 * px]);
    ctx.strokeStyle = "rgba(236,231,221,0.22)";
    ctx.lineWidth = px;
    ctx.stroke();
    ctx.restore();

    ctx.save();
    ctx.beginPath();
    ctx.arc(0, 0, R_PHOTON, 0, Math.PI * 2);
    ctx.strokeStyle = "rgba(98,201,214,0.26)";
    ctx.lineWidth = px;
    ctx.stroke();
    ctx.restore();

    ctx.setLineDash([]);

    const p = Math.min(progress | 0, longest);
    ctx.lineCap = "round";
    const CHUNKS = 5;
    for (const ray of rays) {
      const upto = Math.min(p, ray.n);
      if (upto < 1) continue;
      const captured = ray.status === CAPTURED;
      const base = captured ? [224, 164, 75] : [98, 201, 214];

      // the trail fades behind the head: an incoming bundle of 60 parallel rays
      // is otherwise a solid slab of ink over the sky
      const step = Math.max(1, Math.ceil(upto / CHUNKS));
      for (let c = 0; c < CHUNKS; c++) {
        const a = c === 0 ? 0 : c * step;
        const b = Math.min(upto, (c + 1) * step);
        if (b - a < 2) continue;
        const fade = 0.10 + 0.5 * ((c + 1) / CHUNKS);
        ctx.beginPath();
        ctx.moveTo(ray.xs[a], ray.ys[a]);
        for (let i = a + 1; i <= b; i++) ctx.lineTo(ray.xs[i], ray.ys[i]);
        ctx.strokeStyle = `rgba(${base[0]},${base[1]},${base[2]},${fade})`;
        ctx.lineWidth = 0.85 * px;
        ctx.stroke();
      }

      if (upto === p && p < ray.n) {
        ctx.beginPath();
        ctx.arc(ray.xs[upto], ray.ys[upto], 1.9 * px, 0, Math.PI * 2);
        ctx.fillStyle = captured ? AMBER : TEAL;
        ctx.fill();
      }
    }

    // the horizon last: whatever reaches it disappears behind it
    ctx.beginPath();
    ctx.arc(0, 0, R_HORIZON, 0, Math.PI * 2);
    ctx.fillStyle = "#05060a";
    ctx.fill();
    ctx.strokeStyle = "rgba(236,231,221,0.55)";
    ctx.lineWidth = 1.2 * px;
    ctx.stroke();

    if (playing) {
      progress += SPEED;
      if (progress > longest + 90) progress = 0;
    }
    return {
      active: rays.filter((r) => p < r.n).length,
      step: p,
      captured: rays.filter((r) => r.status === CAPTURED).length,
    };
  }

  return {
    frame,
    toggle() { playing = !playing; return playing; },
    get playing() { return playing; },
    reset() { progress = 0; },
  };
}

/** The lens map, in the same units the shader uses: r = b / b_c. */
function lensAlpha(r) {
  if (r <= 1) return 0;
  const weak = 0.7698 / Math.max(r, 1e-3);
  const strong = -Math.log(Math.max(r - 1, 1e-4)) - 0.4003;
  return Math.min(Math.max(weak, strong), 3.2);
}

/** Rays just outside the critical impact parameter: they wind round r = 3.
 *
 *  This is the photon ring being made, not drawn: each ray is integrated, and the
 *  ones nearest b_c go round twice or three times before they get away. Nothing
 *  here is a shader trick - it is the same RK4 as the lockstep scene, zoomed in
 *  on the handful of impact parameters where the winding number climbs.
 */
export function createWinding(canvas) {
  const ctx = canvas.getContext("2d");
  const D = 13;
  const N = 150;
  const rays = [];

  for (let i = 0; i < N; i++) {
    // b_c (1 + k), k logarithmic: dense exactly where the winding lives
    const k = 1.6e-3 * Math.pow(10, (i / (N - 1)) * 2.05);
    const b = B_CRIT * (1 + k);
    rays.push(trace(b, { D, dt: 0.018, steps: 4200 }));
  }
  const longest = rays.reduce((m, r) => Math.max(m, r.n), 0);

  // the loop restarts with the fan already inside the frame: no dead air
  const LEAD = 120;
  let progress = LEAD;
  let playing = true;
  const SPEED = longest / 300;

  function frame() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cw = canvas.clientWidth, ch = canvas.clientHeight;
    if (canvas.width !== Math.round(cw * dpr) || canvas.height !== Math.round(ch * dpr)) {
      canvas.width = Math.round(cw * dpr);
      canvas.height = Math.round(ch * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cw, ch);

    const span = 11;                       // world half-width: the winding region
    const scale = Math.min(cw / (2 * span), ch / (2 * span));
    ctx.translate(cw * 0.66, ch * 0.42);
    ctx.scale(scale, -scale);
    const px = 1 / scale;

    // photon sphere and horizon
    ctx.beginPath();
    ctx.arc(0, 0, R_PHOTON, 0, Math.PI * 2);
    ctx.strokeStyle = "rgba(236,231,221,0.22)";
    ctx.setLineDash([4 * px, 8 * px]);
    ctx.lineWidth = px;
    ctx.stroke();
    ctx.setLineDash([]);

    const p = Math.min(progress | 0, longest);
    ctx.lineCap = "round";
    for (let i = 0; i < rays.length; i++) {
      const ray = rays[i];
      const upto = Math.min(p, ray.n);
      if (upto < 2) continue;
      // colour by how deep into the critical region the ray lives
      const t = i / (rays.length - 1);
      const r = Math.round(224 + (98 - 224) * t);
      const g = Math.round(164 + (201 - 164) * t);
      const bl = Math.round(75 + (214 - 75) * t);
      ctx.beginPath();
      ctx.moveTo(ray.xs[0], ray.ys[0]);
      for (let j = 1; j <= upto; j++) ctx.lineTo(ray.xs[j], ray.ys[j]);
      ctx.strokeStyle = `rgba(${r},${g},${bl},${0.20 + 0.45 * t})`;
      ctx.lineWidth = 1.0 * px;
      ctx.stroke();
    }

    ctx.beginPath();
    ctx.arc(0, 0, R_HORIZON, 0, Math.PI * 2);
    ctx.fillStyle = "#05060a";
    ctx.fill();
    ctx.strokeStyle = "rgba(236,231,221,0.5)";
    ctx.lineWidth = 1.2 * px;
    ctx.stroke();

    if (playing) {
      progress += SPEED;
      if (progress > longest + 60) progress = LEAD;
    }
    const active = rays.filter((rr) => p < rr.n).length;
    return { active, total: rays.length, step: p };
  }

  return {
    frame,
    toggle() { playing = !playing; return playing; },
    get playing() { return playing; },
    reset() { progress = 0; },
  };
}

/** One draggable ray: its path, and the map it belongs to.
 *
 *  The right-hand panel is the object the chapter is named after: the exit angle
 *  as a function of impact parameter, i.e. screen angle to sky angle. It is
 *  computed by tracing, not by a formula - 80 rays through the same RK4 kernel -
 *  and it diverges as b -> b_c, which is the photon ring.
 */
export function createRayProbe(canvas) {
  const ctx = canvas.getContext("2d");
  const D = 16;
  const opts = { D, dt: 0.05, steps: 2800 };
  const LO = 1.02, HI = 3.0;   // in units of b_c
  let b = 1.15 * B_CRIT;

  // one lookup table of the map, computed at load
  const N = 84;
  const table = [];
  for (let i = 0; i < N; i++) {
    const ratio = LO + (HI - LO) * (i / (N - 1));
    const t = trace(ratio * B_CRIT, opts);
    const n = t.n;
    const dx = t.xs[n] - t.xs[n - 1], dy = t.ys[n] - t.ys[n - 1];
    table.push({
      ratio,
      ang: t.status === CAPTURED ? null : Math.atan2(dy, dx),
      status: t.status,
    });
  }
  let lo = 0, hi = 0;
  for (const row of table) if (row.ang !== null) { lo = Math.min(lo, row.ang); hi = Math.max(hi, row.ang); }

  let probe = null;
  const recompute = () => { probe = trace(b, opts); };
  recompute();

  function frame() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cw = canvas.clientWidth, ch = canvas.clientHeight;
    if (canvas.width !== Math.round(cw * dpr) || canvas.height !== Math.round(ch * dpr)) {
      canvas.width = Math.round(cw * dpr);
      canvas.height = Math.round(ch * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cw, ch);

    const split = cw * 0.5;
    const ray = probe;

    /* ---------------- left: the path ---------------- */
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, split - 10, ch);
    ctx.clip();
    const s = Math.min((split - 20) / (2 * D), (ch - 20) / 24);
    ctx.translate(split / 2 - 5, ch / 2);
    ctx.scale(s, -s);

    ctx.beginPath();
    ctx.arc(0, 0, B_CRIT, 0, Math.PI * 2);
    ctx.setLineDash([3 / s, 6 / s]);
    ctx.strokeStyle = "rgba(236,231,221,0.20)";
    ctx.lineWidth = 1 / s;
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.beginPath();
    ctx.moveTo(ray.xs[0], ray.ys[0]);
    for (let i = 1; i <= ray.n; i++) ctx.lineTo(ray.xs[i], ray.ys[i]);
    ctx.strokeStyle = ray.status === CAPTURED ? AMBER : TEAL;
    ctx.lineWidth = 1.7 / s;
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(0, 0, R_HORIZON, 0, Math.PI * 2);
    ctx.fillStyle = "#08090d";
    ctx.fill();
    ctx.strokeStyle = "rgba(236,231,221,0.5)";
    ctx.lineWidth = 1.1 / s;
    ctx.stroke();
    ctx.restore();

    /* ---------------- right: exit angle vs b ---------------- */
    const x0 = split + 14, x1 = cw - 10;
    const top = 20, bot = ch - 22;
    const yOf = (a) => top + ((a - hi) / ((lo - hi) || 1)) * (bot - top);
    const xOf = (ratio) => x0 + ((ratio - LO) / (HI - LO)) * (x1 - x0);

    // zero line
    ctx.beginPath();
    ctx.moveTo(x0, yOf(0));
    ctx.lineTo(x1, yOf(0));
    ctx.strokeStyle = "rgba(236,231,221,0.16)";
    ctx.lineWidth = 1;
    ctx.stroke();

    // the critical curve: where the map diverges
    ctx.beginPath();
    ctx.moveTo(xOf(1.0), top);
    ctx.lineTo(xOf(1.0), bot);
    ctx.setLineDash([2, 5]);
    ctx.strokeStyle = "rgba(224,164,75,0.45)";
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.beginPath();
    let started = false;
    for (const row of table) {
      if (row.ang === null) continue;
      const px = xOf(row.ratio), py = yOf(row.ang);
      if (!started) { ctx.moveTo(px, py); started = true; } else ctx.lineTo(px, py);
    }
    ctx.strokeStyle = "rgba(98,201,214,0.9)";
    ctx.lineWidth = 1.5;
    ctx.stroke();

    // where the dragged ray sits on the map
    const n = probe.n;
    const dx = probe.xs[n] - probe.xs[n - 1], dy = probe.ys[n] - probe.ys[n - 1];
    const ang = Math.atan2(dy, dx);
    const ratio = b / B_CRIT;
    if (probe.status !== CAPTURED && ratio <= HI) {
      ctx.beginPath();
      ctx.arc(xOf(ratio), yOf(ang), 4, 0, Math.PI * 2);
      ctx.fillStyle = AMBER;
      ctx.fill();
      ctx.beginPath();
      ctx.arc(xOf(ratio), yOf(ang), 8, 0, Math.PI * 2);
      ctx.strokeStyle = "rgba(224,164,75,0.4)";
      ctx.lineWidth = 1;
      ctx.stroke();
    }

    ctx.font = "10px 'JetBrains Mono', ui-monospace, monospace";
    ctx.fillStyle = "rgba(236,231,221,0.45)";
    ctx.fillText("exit angle (rad)", x0 + 2, top - 6);
    ctx.fillText("b / b_c", x1 - 34, bot + 14);
    ctx.fillText("1.0", xOf(1.0) - 6, bot + 14);
    ctx.fillText("3.0", x1 - 12, bot + 14);
    ctx.fillText("0", x0 - 4, yOf(0) - 4);

    return { b, ratio, status: probe.status, ang };
  }

  function setB(v) { b = v; recompute(); }
  return { frame, setB, get b() { return b; } };
}
