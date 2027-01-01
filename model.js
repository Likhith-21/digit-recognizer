// Runs mnist_model.keras in the browser. weights.bin holds the trained weights
// as little-endian int16, one scale per tensor, in the order kernel, bias.
const LAYERS = [
  { in: 784, out: 256, k: 2.7698626581695862e-05, b: 5.6546023188275285e-06 },
  { in: 256, out: 128, k: 1.8170270777773112e-05, b: 7.981200724316295e-06 },
  { in: 128, out: 64, k: 1.7495722204330377e-05, b: 8.491319931636099e-06 },
  { in: 64, out: 10, k: 2.5642577384132892e-05, b: 8.992961738840677e-06 },
];
export async function loadModel(url = "weights.bin") {
  const res = await fetch(url);
  if (!res.ok) throw new Error("weights " + res.status);
  return parseModel(await res.arrayBuffer());
}
export function parseModel(buffer) {
  const raw = new Int16Array(buffer);
  let at = 0;
  const take = (n, s) => Float32Array.from(raw.subarray(at, (at += n)), (v) => v * s);
  return LAYERS.map((l) => ({ ...l, W: take(l.in * l.out, l.k), B: take(l.out, l.b) }));
}
export function predict(model, pixels) {
  let x = pixels;
  model.forEach((l, n) => {
    const y = Float32Array.from(l.B);
    for (let i = 0; i < l.in; i++) {
      const v = x[i];
      if (v) for (let j = 0, o = i * l.out; j < l.out; j++) y[j] += v * l.W[o + j];
    }
    if (n < model.length - 1) for (let j = 0; j < l.out; j++) if (y[j] < 0) y[j] = 0;
    x = y;
  });
  const max = Math.max(...x);
  const e = Array.from(x, (v) => Math.exp(v - max));
  const sum = e.reduce((a, b) => a + b);
  return e.map((v) => v / sum);
}
const sinc = (t) => (t === 0 ? 1 : Math.sin(Math.PI * t) / (Math.PI * t));
// One Lanczos pass along x, returned transposed so two passes do both axes.
function pass(src, w, h, out) {
  const scale = w / out, f = Math.max(scale, 1), reach = 3 * f;
  const dst = new Float32Array(out * h);
  for (let i = 0; i < out; i++) {
    const c = (i + 0.5) * scale;
    const a = Math.max(0, Math.floor(c - reach + 0.5)), z = Math.min(w, Math.floor(c + reach + 0.5));
    const k = [];
    let sum = 0;
    for (let s = a; s < z; s++) {
      const t = (s + 0.5 - c) / f;
      const v = Math.abs(t) < 3 ? sinc(t) * sinc(t / 3) : 0;
      k.push(v); sum += v;
    }
    for (let r = 0; r < h; r++) {
      let t = 0;
      for (let s = a; s < z; s++) t += src[r * w + s] * k[s - a];
      dst[i * h + r] = Math.min(255, Math.max(0, Math.round(t / sum)));
    }
  }
  return dst;
}
// Crop to the drawing, fit within 20 x 20, place on 28 x 28 with the centre of
// mass in the middle (how MNIST was made), scale to 0..1. Returns null if blank.
// digit_recognizer.py centres the bounding box instead, which reads 7s poorly.
export function prepare(gray, size) {
  let x0 = size, y0 = size, x1 = -1, y1 = -1;
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) if (gray[y * size + x]) {
    if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
  }
  if (x1 < 0) return null;
  const w = x1 - x0 + 1, h = y1 - y0 + 1;
  let crop = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) crop[y * w + x] = gray[(y + y0) * size + x + x0];
  const s = Math.min(1, 20 / Math.max(w, h));
  const nw = Math.max(1, Math.round(w * s)), nh = Math.max(1, Math.round(h * s));
  if (s < 1) crop = pass(pass(crop, w, h, nw), h, nw, nh);
  let m = 0, mx = 0, my = 0;
  for (let y = 0; y < nh; y++) for (let x = 0; x < nw; x++) { const v = crop[y * nw + x]; m += v; mx += v * x; my += v * y; }
  const place = (c, n) => Math.min(28 - n, Math.max(0, Math.round(13.5 - c / m)));
  const out = new Float32Array(784), ox = place(mx, nw), oy = place(my, nh);
  for (let y = 0; y < nh; y++) for (let x = 0; x < nw; x++) out[(y + oy) * 28 + x + ox] = crop[y * nw + x] / 255;
  return out;
}
