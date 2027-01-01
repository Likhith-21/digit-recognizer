import { loadModel, prepare, predict } from "./model.js";
const $ = (id) => document.getElementById(id);
const SIZE = 450, PEN = 32;

// Drawing and prediction
const pad = $("pad"), ctx = pad.getContext("2d", { willReadFrequently: true });
const seen = $("seen").getContext("2d");
let model, last = null, pointer = null, blank = true;
ctx.strokeStyle = ctx.fillStyle = "#14213D";
ctx.lineWidth = PEN; ctx.lineCap = ctx.lineJoin = "round";
const boxes = Array.from({ length: 10 }, (_, d) => {
  const li = document.createElement("li");
  li.innerHTML = `<span>${d}</span>`;
  $("boxes").append(li);
  return li;
});
const point = (e) => {
  const r = pad.getBoundingClientRect();
  return [((e.clientX - r.left) / r.width) * SIZE, ((e.clientY - r.top) / r.height) * SIZE];
};
function read() {
  if (!model || blank) return;
  const rgba = ctx.getImageData(0, 0, SIZE, SIZE).data, gray = new Uint8Array(SIZE * SIZE);
  for (let i = 0; i < gray.length; i++) gray[i] = rgba[i * 4 + 3];
  const input = prepare(gray, SIZE);
  if (!input) return;
  const img = seen.createImageData(28, 28);
  input.forEach((v, i) => img.data.set([20, 33, 61, v * 255], i * 4));
  seen.putImageData(img, 0, 0);
  const p = predict(model, input), best = p.indexOf(Math.max(...p));
  boxes.forEach((b, d) => {
    b.style.setProperty("--p", p[d].toFixed(3));
    b.classList.toggle("win", d === best);
    b.classList.toggle("dark", d === best && p[d] > 0.6);
  });
  const pct = p[best] * 100;
  $("answer").innerHTML = `<strong>I read a ${best}</strong><br>${pct > 99.9 ? "over 99.9" : pct.toFixed(1)}% confident`;
}
pad.addEventListener("pointerdown", (e) => {
  if (pointer !== null || e.button) return;
  pointer = e.pointerId; pad.setPointerCapture(pointer);
  last = point(e); blank = false; $("hint").hidden = true; $("hint").style.display = "none"; $("clear").disabled = false;
  ctx.beginPath(); ctx.arc(...last, PEN / 2, 0, 7); ctx.fill();
});
pad.addEventListener("pointermove", (e) => {
  if (e.pointerId !== pointer) return;
  const now = point(e);
  ctx.beginPath(); ctx.moveTo(...last); ctx.lineTo(...now); ctx.stroke();
  last = now;
});
const lift = (e) => { if (e.pointerId === pointer) { pointer = null; read(); } };
pad.addEventListener("pointerup", lift);
pad.addEventListener("pointercancel", lift);
$("clear").addEventListener("click", () => {
  ctx.clearRect(0, 0, SIZE, SIZE); seen.clearRect(0, 0, 28, 28); blank = true;
  $("hint").style.display = ""; $("clear").disabled = true;
  boxes.forEach((b) => { b.style.setProperty("--p", 0); b.className = ""; });
  $("answer").textContent = "Ready to read";
});
loadModel().then((m) => { model = m; $("answer").textContent = "Ready to read"; read(); })
  .catch(() => { $("answer").textContent = "The network did not load. Check your connection and reload the page."; });

// Mistakes gallery
const COLS = 14, ROWS = 16, FIRST = innerWidth < 860 ? 30 : 45;
let wrong = [], digit = null, all = false;
function gallery() {
  const list = wrong.map((m, i) => [...m, i]).filter((m) => digit === null || m[0] === digit);
  const shown = all ? list : list.slice(0, FIRST);
  $("grid").replaceChildren(...shown.map(([truth, guess, pct, i]) => {
    const li = document.createElement("li"), b = document.createElement("button");
    b.type = "button"; b.setAttribute("aria-pressed", "false");
    b.setAttribute("aria-label", `A ${truth} read as ${guess}`);
    b.innerHTML = `<i style="background-position:${((i % COLS) / (COLS - 1)) * 100}% ${(Math.floor(i / COLS) / (ROWS - 1)) * 100}%"></i><b>${guess}</b>`;
    b.onclick = () => {
      $("grid").querySelectorAll("[aria-pressed=true]").forEach((x) => x.setAttribute("aria-pressed", "false"));
      b.setAttribute("aria-pressed", "true");
      $("detail").innerHTML = `The label says <strong>${truth}</strong>. The network read <strong>${guess}</strong> and was ${pct >= 100 ? "almost 100" : pct}% confident.`;
    };
    li.append(b); return li;
  }));
  $("more").hidden = shown.length === list.length;
  $("more").textContent = `Show all ${list.length}`;
  $("detail").textContent = digit === null ? "Select a digit to see what happened." : `${list.length} mistakes where the label says ${digit}. Select one to see what happened.`;
}
["All", ...Array(10).keys()].forEach((v) => {
  const b = document.createElement("button");
  b.type = "button"; b.textContent = v; b.setAttribute("aria-pressed", v === "All");
  b.onclick = () => {
    digit = v === "All" ? null : v; all = false;
    [...$("filter").children].forEach((x) => x.setAttribute("aria-pressed", x === b));
    gallery();
  };
  $("filter").append(b);
});
$("more").onclick = () => { all = true; gallery(); };
fetch("misreads.json").then((r) => r.json()).then((d) => { wrong = d; gallery(); })
  .catch(() => { $("detail").textContent = "The mistakes did not load. Reload the page to try again."; });

// Loss chart, values from the training log in the notebook
const train = [0.2294, 0.0971, 0.0674, 0.0525, 0.0385, 0.0358, 0.0276, 0.0273, 0.0214, 0.0209];
const valid = [0.1166, 0.1179, 0.095, 0.0983, 0.0995, 0.1065, 0.1178, 0.1131, 0.11, 0.1121];
const W = innerWidth < 860 ? 380 : 560, H = 300, L = 44, R = 88, T = 12, B = 44;
const X = (i) => L + (i * (W - L - R)) / 9, Y = (v) => T + (1 - v / 0.25) * (H - T - B);
const path = (a) => "M" + a.map((v, i) => `${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join("L");
$("chart").innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Line chart. Training loss falls from 0.229 to 0.021 over ten epochs. Validation loss is lowest at epoch 3, 0.095, and ends at 0.112.">
${[0, 0.05, 0.1, 0.15, 0.2, 0.25].map((v) => `<line x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}" stroke="#DDE6E1"/><text x="${L - 8}" y="${Y(v) + 5}" text-anchor="end">${v.toFixed(2)}</text>`).join("")}
${train.map((_, i) => `<text x="${X(i)}" y="${H - B + 20}" text-anchor="middle">${i + 1}</text>`).join("")}
<text x="${(L + W - R) / 2}" y="${H - 4}" text-anchor="middle">Epoch</text>
<line id="cross" y1="${T}" y2="${H - B}" stroke="#14213D" visibility="hidden"/>
<path d="${path(train)}" fill="none" stroke="#1C8A55" stroke-width="2"/><path d="${path(valid)}" fill="none" stroke="#2B57D6" stroke-width="2"/>
<circle cx="${X(2)}" cy="${Y(0.095)}" r="5" fill="#2B57D6" stroke="#fff" stroke-width="2"/>
<text class="key" x="${X(9) + 8}" y="${Y(valid[9]) + 5}">Validation</text><text class="key" x="${X(9) + 8}" y="${Y(train[9]) + 5}">Training</text></svg>`;
const tip = document.createElement("div"); tip.className = "tip"; tip.hidden = true; $("chart").append(tip);
const svg = $("chart").firstElementChild;
const over = (e) => {
  const r = svg.getBoundingClientRect(), k = r.width / W;
  const i = Math.max(0, Math.min(9, Math.round((((e.clientX - r.left) / k - L) / (W - L - R)) * 9)));
  $("cross").setAttribute("x1", X(i)); $("cross").setAttribute("x2", X(i)); $("cross").setAttribute("visibility", "visible");
  tip.hidden = false; tip.innerHTML = `Epoch ${i + 1}<br>Validation ${valid[i].toFixed(3)}<br>Training ${train[i].toFixed(3)}`;
  const x = X(i) * k; tip.style.left = (x + 12 + tip.offsetWidth > r.width ? x - 12 - tip.offsetWidth : x + 12) + "px";
};
svg.addEventListener("pointermove", over); svg.addEventListener("pointerdown", over);
svg.addEventListener("pointerleave", () => { tip.hidden = true; $("cross").setAttribute("visibility", "hidden"); });
$("chart-table").innerHTML = `<table><thead><tr><th scope="col">Epoch</th><th scope="col" class="n">Training</th><th scope="col" class="n">Validation</th></tr></thead><tbody>${train.map((v, i) => `<tr><th scope="row">${i + 1}</th><td class="n">${v.toFixed(4)}</td><td class="n">${valid[i].toFixed(4)}</td></tr>`).join("")}</tbody></table>`;
