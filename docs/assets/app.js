/* photon-ring — project page behaviour.
   Three things only: reveal on scroll, copy buttons, and a pause control for the
   teaser (a GIF cannot be paused, so pausing swaps in a poster frame). */

document.documentElement.classList.remove("no-js");

const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

/* ------------------------------------------------------------------ reveal */

const revealables = document.querySelectorAll(".reveal");

if (reduceMotion || !("IntersectionObserver" in window)) {
  revealables.forEach((el) => el.classList.add("is-in"));
} else {
  const io = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        const el = entry.target;
        const delay = Number(el.dataset.delay || 0);
        window.setTimeout(() => el.classList.add("is-in"), delay);
        io.unobserve(el);
      });
    },
    { rootMargin: "0px 0px -12% 0px", threshold: 0.08 }
  );
  revealables.forEach((el, i) => {
    if (el.closest(".stats")) el.dataset.delay = i * 70;
    io.observe(el);
  });
}

/* -------------------------------------------------------------------- copy */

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
    const previous = button.textContent;
    button.textContent = "copied";
    button.classList.add("is-done");
    window.setTimeout(() => {
      button.textContent = previous;
      button.classList.remove("is-done");
    }, 1600);
  });
});

/* ------------------------------------------------------------------ teaser */

const teaser = document.querySelector(".teaser__img");
const toggle = document.querySelector(".teaser__toggle");

if (teaser && toggle && teaser.dataset.poster) {
  toggle.hidden = false;
  const label = toggle.querySelector(".teaser__toggle-text");
  let playing = true;

  // Reduced motion: start on the poster frame and let the reader opt in.
  if (reduceMotion) {
    teaser.src = teaser.dataset.poster;
    playing = false;
    toggle.setAttribute("aria-pressed", "true");
    label.textContent = "Play";
  }

  toggle.addEventListener("click", () => {
    playing = !playing;
    // Re-assigning the src is what restarts a GIF from its first frame.
    teaser.src = playing ? teaser.dataset.poster.replace("-poster", "") : teaser.dataset.poster;
    toggle.setAttribute("aria-pressed", playing ? "false" : "true");
    label.textContent = playing ? "Pause" : "Play";
  });
}
