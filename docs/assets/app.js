import { createSky } from "./sky.js";
import { createBundle, createWinding, createRayProbe, B_CRIT } from "./sim.js";

document.documentElement.classList.remove("no-js");

const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

/* ---------------------------------------------------------------- hero scenes */

const stage = document.querySelector(".stage");
const skyCanvas = document.getElementById("sky");
const raysCanvas = document.getElementById("rays");
const windCanvas = document.getElementById("wind");
const hudScene = document.getElementById("hud-scene");
const hudLive = document.getElementById("hud-live");
const tabs = [...document.querySelectorAll("[data-scene]")];

const sky = skyCanvas ? createSky(skyCanvas) : null;
const bundle = raysCanvas ? createBundle(raysCanvas) : null;
const winding = windCanvas ? createWinding(windCanvas) : null;

let scene = "sky";
let paused = reduced;

function setScene(name) {
  scene = name;
  if (stage) stage.dataset.scene = name;
  tabs.forEach((t) => {
    const on = t.dataset.scene === name;
    t.setAttribute("aria-selected", on ? "true" : "false");
    t.tabIndex = on ? 0 : -1;
  });
  if (hudScene) {
    hudScene.textContent = {
      sky: "α(r) = max(4M/b, −ln(b/b_c − 1) − 0.4003)",
      bundle: "RK4 · x″ = −3M h²x / r⁵ · 60 rays",
      wind: "b = b_c(1 + k) · k from 1.6e-3 to 0.20",
    }[name];
  }
}

tabs.forEach((t) => {
  t.addEventListener("click", () => setScene(t.dataset.scene));
  t.addEventListener("keydown", (e) => {
    const i = tabs.indexOf(t);
    if (e.key === "ArrowRight") { tabs[(i + 1) % tabs.length].focus(); tabs[(i + 1) % tabs.length].click(); }
    if (e.key === "ArrowLeft") { tabs[(i - 1 + tabs.length) % tabs.length].focus(); tabs[(i - 1 + tabs.length) % tabs.length].click(); }
  });
});

const pauseBtn = document.getElementById("pause");
if (pauseBtn) {
  const sync = () => {
    pauseBtn.textContent = paused ? "Play" : "Pause";
    pauseBtn.setAttribute("aria-pressed", String(paused));
  };
  pauseBtn.addEventListener("click", () => {
    paused = !paused;
    if (bundle) bundle.toggle();
    if (winding) winding.toggle();
    sync();
  });
  if (reduced) { if (bundle) bundle.toggle(); if (winding) winding.toggle(); sync(); }
}

/* pointer parallax: the sky slides, the hole does not */
if (skyCanvas) {
  window.addEventListener("pointermove", (e) => {
    const nx = (e.clientX / window.innerWidth) * 2 - 1;
    const ny = -((e.clientY / window.innerHeight) * 2 - 1);
    sky.pointer(nx * 0.22, ny * 0.22);
  }, { passive: true });
}

/* hero stops painting when it is off screen */
let heroVisible = true;
if (stage && "IntersectionObserver" in window) {
  new IntersectionObserver(([e]) => { heroVisible = e.isIntersecting; }, { threshold: 0 })
    .observe(stage);
}

let last = 0;
function loop(t) {
  const dt = Math.min(64, t - last || 16);
  last = t;
  if (heroVisible) {
    // the lensed sky stays behind the line work: the rays fly over the sky they
    // came from, at a lower voice
    // frozen at t = 0 for reduced-motion readers: the sky holds still
    if (sky) sky.frame(reduced ? 0 : t);
    if (scene === "bundle" && bundle) {
      const s = bundle.frame();
      if (hudLive && !paused) {
        hudLive.textContent = `step ${s.step} · active ${s.active}/60 · ${s.captured} fall in`;
      }
    }
    if (scene === "winding" && winding) {
      const s = winding.frame();
      if (hudLive && !paused) {
        hudLive.textContent = `step ${s.step | 0} · ${s.active}/${s.total} still winding`;
      }
    }
  }
  requestAnimationFrame(loop);
}
if (stage) {
  setScene("sky");
  requestAnimationFrame(loop);
}

/* ------------------------------------------------------------- the ray probe */

const probeCanvas = document.getElementById("probe");
const probeRange = document.getElementById("probe-b");
const readB = document.getElementById("read-b");
const readStatus = document.getElementById("read-status");
const readAngle = document.getElementById("read-angle");

if (probeCanvas) {
  const probe = createRayProbe(probeCanvas);

  const paint = () => {
    const s = probe.frame();
    if (readB) readB.textContent = `${s.b.toFixed(3)}  (${s.ratio.toFixed(2)} b_c)`;
    if (readStatus) {
      readStatus.textContent = s.status === 1 ? "falls in" : "escapes";
      readStatus.dataset.state = s.status === 1 ? "in" : "out";
    }
    if (readAngle) {
      readAngle.textContent = s.status === 1
        ? "no exit angle"
        : `β = ${s.ang.toFixed(2)} rad`;
      readAngle.dataset.state = s.status === 1 ? "in" : "out";
    }
  };

  const setB = (v) => { probe.setB(v); paint(); };

  if (probeRange) {
    probeRange.value = String(1.15 * B_CRIT);
    probeRange.addEventListener("input", () => setB(parseFloat(probeRange.value)));
  }

  // drag anywhere on the plot to move the ray
  let dragging = false;
  const fromPointer = (e) => {
    const r = probeCanvas.getBoundingClientRect();
    const frac = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width));
    const v = 2.7 + frac * (9.0 - 2.7);
    if (probeRange) probeRange.value = String(v);
    setB(v);
  };
  probeCanvas.addEventListener("pointerdown", (e) => {
    dragging = true;
    probeCanvas.setPointerCapture(e.pointerId);
    fromPointer(e);
  });
  probeCanvas.addEventListener("pointermove", (e) => { if (dragging) fromPointer(e); });
  probeCanvas.addEventListener("pointerup", () => { dragging = false; });

  paint();
  let probeVisible = false;
  new IntersectionObserver(([e]) => {
    probeVisible = e.isIntersecting;
    if (probeVisible) paint();
  }, { threshold: 0 }).observe(probeCanvas);
}

/* --------------------------------------------------------------- scroll chrome */

const bar = document.querySelector(".progress-line");
if (bar) {
  const onScroll = () => {
    const max = document.documentElement.scrollHeight - window.innerHeight;
    bar.style.transform = `scaleX(${max > 0 ? window.scrollY / max : 0})`;
  };
  addEventListener("scroll", onScroll, { passive: true });
  addEventListener("resize", onScroll);
  onScroll();
}

const links = [...document.querySelectorAll(".nav a[href^='#']")];
const sections = links
  .map((a) => document.querySelector(a.getAttribute("href")))
  .filter(Boolean);

if (sections.length && "IntersectionObserver" in window) {
  const seen = new Map();
  const io = new IntersectionObserver(
    (entries) => {
      entries.forEach((e) => seen.set(e.target.id, e.isIntersecting));
      const active = sections.find((s) => seen.get(s.id));
      links.forEach((a) => {
        const on = active && a.getAttribute("href") === `#${active.id}`;
        a.classList.toggle("is-active", !!on);
        if (on) a.setAttribute("aria-current", "true");
        else a.removeAttribute("aria-current");
      });
    },
    { rootMargin: "-20% 0px -60% 0px" }
  );
  sections.forEach((s) => io.observe(s));
}

/* -------------------------------------------------------------------- reveals */

const revealables = document.querySelectorAll("[data-reveal]");
if (reduced || !("IntersectionObserver" in window)) {
  revealables.forEach((el) => el.classList.add("is-in"));
} else {
  const io = new IntersectionObserver(
    (entries) => {
      entries.forEach((e) => {
        if (!e.isIntersecting) return;
        const el = e.target;
        el.style.transitionDelay = `${Number(el.dataset.reveal || 0)}ms`;
        el.classList.add("is-in");
        io.unobserve(el);
      });
    },
    { rootMargin: "0px 0px -10% 0px", threshold: 0.06 }
  );
  revealables.forEach((el) => io.observe(el));
}

/* ------------------------------------------------------------------- counters */

const counters = document.querySelectorAll("[data-count]");
const format = (n) => n.toLocaleString("en-US").replace(/,/g, " ");

function runCounter(el) {
  const target = parseFloat(el.dataset.count);
  const decimals = Number(el.dataset.decimals || 0);
  const suffix = el.dataset.suffix || "";
  if (reduced) { el.textContent = target.toFixed(decimals) + suffix; return; }
  const t0 = performance.now();
  const dur = 1100;
  const tick = (now) => {
    const k = Math.min(1, (now - t0) / dur);
    const eased = 1 - Math.pow(1 - k, 3);
    const v = target * eased;
    el.textContent = (decimals ? v.toFixed(decimals) : format(Math.round(v))) + suffix;
    if (k < 1) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

if (counters.length) {
  const io = new IntersectionObserver((entries) => {
    entries.forEach((e) => {
      if (!e.isIntersecting) return;
      runCounter(e.target);
      io.unobserve(e.target);
    });
  }, { threshold: 0.5 });
  counters.forEach((c) => io.observe(c));
}

/* ------------------------------------------------------------------- copy */

document.querySelectorAll(".copy").forEach((button) => {
  button.addEventListener("click", async () => {
    const target = document.getElementById(button.dataset.copy);
    if (!target) return;
    const text = target.innerText.trim();
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      ta.remove();
    }
    const was = button.textContent;
    button.textContent = "copied";
    button.classList.add("is-done");
    setTimeout(() => { button.textContent = was; button.classList.remove("is-done"); }, 1500);
  });
});

/* ------------------------------------------------------------------ magnetic */

if (!reduced && matchMedia("(pointer: fine)").matches) {
  document.querySelectorAll("[data-magnetic]").forEach((el) => {
    const strength = 7;
    el.addEventListener("pointermove", (e) => {
      const r = el.getBoundingClientRect();
      const dx = (e.clientX - (r.left + r.width / 2)) / (r.width / 2);
      const dy = (e.clientY - (r.top + r.height / 2)) / (r.height / 2);
      el.style.transform = `translate(${dx * strength}px, ${dy * strength}px)`;
    });
    el.addEventListener("pointerleave", () => { el.style.transform = ""; });
  });
}
