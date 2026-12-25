// Tooltip for the main figure. Values come from curves.json (averages only).
const colors = {"LightGBM": "s1", "Cost model": "s2", "User's failure rate": "s3"};
const percent = v => `${Math.round(v * 100)}%`;
async function load() {
  const reply = await fetch("curves.json");
  if (!reply.ok) throw new Error(`curves.json: ${reply.status}`);
  return reply.json();
}

load().then(data => {
  const figure = document.querySelector("figure"), tip = document.getElementById("tip");
  for (const svg of figure.querySelectorAll(".panel")) {
    const area = svg.querySelector("rect"), cross = svg.querySelector(".cross");
    const left = +svg.dataset.left, side = +svg.dataset.side, panel = data[svg.dataset.panel];
    let at = +area.getAttribute("aria-valuenow");
    const show = i => {
      at = Math.max(0, Math.min(100, i));
      const x = left + side * at / 100, box = svg.getBoundingClientRect(), outer = figure.getBoundingClientRect(), scale = box.width / 400;
      cross.setAttribute("transform", `translate(${x} 0)`);
      cross.style.visibility = "visible";
      tip.replaceChildren(`Reviewed: ${at}% of ${svg.dataset.panel === "jobs" ? "jobs" : "GPU-hours"}`);
      for (const [name, color] of Object.entries(colors)) {
        const row = document.createElement("div"), key = document.createElement("i"), value = document.createElement("strong");
        key.style.background = `var(--${color})`;
        value.textContent = percent(panel[name][at]);
        row.append(key, value, ` ${name}`);
        tip.append(row);
      }
      area.setAttribute("aria-valuenow", at);
      area.setAttribute("aria-valuetext", tip.textContent);
      tip.hidden = false;
      const spot = box.left - outer.left + x * scale;
      tip.style.left = `${spot + 14 + tip.offsetWidth > outer.width ? Math.max(0, spot - tip.offsetWidth - 14) : spot + 14}px`;
      tip.style.top = `${box.top - outer.top + 50 * scale}px`;
    };
    const hide = () => { tip.hidden = true; cross.style.visibility = "hidden"; };
    area.addEventListener("pointermove", e => {
      const box = svg.getBoundingClientRect();
      show(Math.round(((e.clientX - box.left) * 400 / box.width - left) / side * 100));
    });
    area.addEventListener("pointerleave", hide);
    area.addEventListener("focus", () => show(at));
    area.addEventListener("blur", hide);
    area.addEventListener("keydown", e => {
      const step = {ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1}[e.key];
      if (step) { e.preventDefault(); show(at + step); }
    });
  }
}).catch(error => console.error(error));

// Show the swipe hint only above tables that do not fit.
const hints = () => document.querySelectorAll(".swipe").forEach(hint => {
  const box = hint.nextElementSibling;
  hint.hidden = box.scrollWidth <= box.clientWidth;
});
hints();
addEventListener("resize", hints);
