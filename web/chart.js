// Tooltip for the main figure. Values come from curves.json (averages only).
const colors = {"LightGBM": "s1", "Cost model": "s2", "User's failure rate": "s3"};
const percent = v => `${Math.round(v * 100)}%`;
async function load() {
  const reply = await fetch("curves.json");
  if (!reply.ok) throw new Error(`curves.json: ${reply.status}`);
  return reply.json();
}

load().then(data => {
  const svg = document.querySelector("figure svg"), tip = document.getElementById("tip");
  for (const group of svg.querySelectorAll(".hover")) {
    const area = group.querySelector("rect"), cross = group.querySelector(".cross");
    const left = +group.dataset.left, side = +group.dataset.side, panel = data[group.dataset.panel];
    let at = +area.getAttribute("aria-valuenow");
    const show = i => {
      at = Math.max(0, Math.min(100, i));
      const x = left + side * at / 100, box = svg.getBoundingClientRect(), scale = box.width / 840;
      cross.setAttribute("transform", `translate(${x} 0)`);
      cross.style.visibility = "visible";
      tip.replaceChildren(`Reviewed: ${at}% of ${group.dataset.panel === "jobs" ? "jobs" : "GPU-hours"}`);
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
      const spot = x * scale + 14;
      tip.style.left = `${spot + tip.offsetWidth > box.width ? Math.max(0, x * scale - tip.offsetWidth - 14) : spot}px`;
      tip.style.top = `${90 * scale}px`;
    };
    const hide = () => { tip.hidden = true; cross.style.visibility = "hidden"; };
    area.addEventListener("pointermove", e => {
      const box = svg.getBoundingClientRect();
      show(Math.round(((e.clientX - box.left) * 840 / box.width - left) / side * 100));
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
