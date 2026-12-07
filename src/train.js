// HarvestHawk — in-browser training and testing of a CPU-friendly ear instance-segmentation model.
// Model: lightweight U-Net (depthwise-separable) predicting 2 maps: ear foreground and ear boundary.
// Instances are decoded bottom-up: (foreground minus boundary) -> connected components -> grown back over the foreground.
// The network is fully convolutional, so it trains on crops and runs on whole images of any size.
const HH = window.HH;
const $ = (id) => document.getElementById(id);
const TF_URL = 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js';
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
let tf = null;

const T = { // training / test settings (all documented in the Docs tab)
  source: 'session', valFrac: 0.15, scale: 0.5, crop: 256, width: 16, epochs: 20, batch: 8, lr: 0.002, aug: 0.6, earBias: 0.7,
  thrFg: 0.5, thrB: 0.5, minArea: 6, backend: 'webgl', testGsd: 1.5, seed: 1
};
const S_ = { samples: [], train: [], val: [], model: null, cfg: null, hist: [], stop: false, busy: false, tests: [], trainGsd: null, cls: 'wheat' };

// ------------------------------------------------------------ utilities
function rng(a) { return () => { a |= 0; a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
const sleep = (ms) => new Promise(r => setTimeout(r, ms));
function status(id, t) { const el = $(id); if (el) el.textContent = t; }
function loadScript(src) { return new Promise((res, rej) => { const s = document.createElement('script'); s.src = src; s.onload = res; s.onerror = () => rej(new Error('Could not load ' + src)); document.head.appendChild(s); }); }
async function ensureTF() {
  if (tf) return tf;
  status('trStatus', 'Loading TensorFlow.js…');
  if (!window.tf) await loadScript(TF_URL);
  tf = window.tf;
  try { await tf.setBackend(T.backend); } catch { await tf.setBackend('cpu'); }
  await tf.ready(); status('trStatus', `TensorFlow.js ready (${tf.getBackend()} backend).`); $('tfInfo').textContent = `TensorFlow.js ${tf.version.tfjs} · ${tf.getBackend()}`;
  return tf;
}
async function blobToBitmap(b) { return await createImageBitmap(b); }
function bitmapRGB(bmp, W, H, smooth = true) { const c = new OffscreenCanvas(W, H); const g = c.getContext('2d', { willReadFrequently: true }); g.imageSmoothingEnabled = smooth; g.imageSmoothingQuality = 'high'; g.drawImage(bmp, 0, 0, W, H); return g.getImageData(0, 0, W, H).data; }
function rgbaToRGB(d) { const o = new Uint8Array(d.length / 4 * 3); for (let i = 0, j = 0; i < d.length; i += 4, j += 3) { o[j] = d[i]; o[j + 1] = d[i + 1]; o[j + 2] = d[i + 2]; } return o; }
function idsNearest(bmp, W, H) { // full-res read, then nearest-neighbour downsample (never blend ids)
  const w0 = bmp.width, h0 = bmp.height; const d = bitmapRGB(bmp, w0, h0, false); const out = new Uint32Array(W * H);
  for (let y = 0; y < H; y++) { const sy = Math.min(h0 - 1, Math.floor((y + 0.5) * h0 / H)); for (let x = 0; x < W; x++) { const sx = Math.min(w0 - 1, Math.floor((x + 0.5) * w0 / W)); const i = (sy * w0 + sx) * 4; out[y * W + x] = d[i] | (d[i + 1] << 8) | (d[i + 2] << 16); } }
  return out;
}
const PALETTE = () => Object.values(HH.LABELS).map(l => l.rgb);
function gtFromMask(bmp, W, H) { // accepts semantic (palette colours) or instance (any colours) masks
  const ids = idsNearest(bmp, W, H); const pal = new Set(PALETTE().map(c => c[0] | (c[1] << 8) | (c[2] << 16)));
  const uniq = new Set(); for (const v of ids) if (v) { uniq.add(v); if (uniq.size > 6) break; }
  const semantic = [...uniq].every(v => pal.has(v)) || uniq.size <= 1;
  if (!semantic) return { ids, semantic: false };
  const fg = new Uint8Array(W * H); for (let i = 0; i < ids.length; i++) fg[i] = ids[i] ? 1 : 0;
  return { ids: components(fg, W, H, 8).lab, semantic: true }; // touching ears merge in semantic masks — noted in metrics
}

// ------------------------------------------------------------ data
async function sampleFrom(rgbBlob, insBlob, name, gsd) {
  const im = await blobToBitmap(rgbBlob), ins = await blobToBitmap(insBlob);
  const W = Math.max(16, Math.round(im.width * T.scale)), H = Math.max(16, Math.round(im.height * T.scale));
  const rgb = rgbaToRGB(bitmapRGB(im, W, H, true)); const ids = idsNearest(ins, W, H); im.close && im.close(); ins.close && ins.close();
  let n = 0; const seen = new Set(); for (const v of ids) if (v && !seen.has(v)) { seen.add(v); n++; }
  return { name, W, H, rgb, ids, ears: n, gsd };
}
async function loadSessionData() {
  const ds = HH.dataset; if (!ds.length) throw new Error('No captured images in this session. Fly a survey in the Simulator tab, or load a dataset .zip.');
  const out = []; for (let i = 0; i < ds.length; i++) { const r = ds[i]; status('dataStatus', `Decoding ${i + 1} / ${ds.length}…`); out.push(await sampleFrom(r.rgb, r.ins, r.name, r.meta.camera.gsd_ground_mm)); if (i % 4 === 3) await sleep(0); }
  return out;
}
async function loadZipData(file) {
  const zip = await window.JSZip.loadAsync(file); const imgs = Object.keys(zip.files).filter(k => /^images\/.+\.png$/i.test(k)); if (!imgs.length) throw new Error('No images/ folder in this zip. Use a HarvestHawk dataset .zip.');
  const out = [];
  for (let i = 0; i < imgs.length; i++) {
    const k = imgs[i]; const base = k.slice(7, -4); const insF = zip.file(`instances/${base}.png`); if (!insF) continue;
    status('dataStatus', `Decoding ${i + 1} / ${imgs.length}…`);
    let gsd = null; const mf = zip.file(`meta/${base}.json`); if (mf) { try { gsd = JSON.parse(await mf.async('string')).camera?.gsd_ground_mm ?? null; } catch { } }
    out.push(await sampleFrom(await zip.file(k).async('blob'), await insF.async('blob'), base, gsd)); if (i % 4 === 3) await sleep(0);
  }
  return out;
}
function splitData() {
  const r = rng(T.seed * 97 + 5); const idx = S_.samples.map((_, i) => i); for (let i = idx.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
  const nVal = Math.max(1, Math.round(idx.length * T.valFrac)); S_.val = idx.slice(0, nVal).map(i => S_.samples[i]); S_.train = idx.slice(nVal).map(i => S_.samples[i]);
  if (!S_.train.length) { S_.train = S_.val; }
  const g = S_.samples.map(s => s.gsd).filter(x => x).sort((a, b) => a - b); S_.trainGsd = g.length ? g[g.length >> 1] : null;
  const ears = S_.samples.reduce((s, x) => s + x.ears, 0);
  status('dataStatus', `${S_.samples.length} images (${S_.train.length} train / ${S_.val.length} validation) · ${ears.toLocaleString()} ears · working size ${S_.samples[0].W}×${S_.samples[0].H} px${S_.trainGsd ? ` · ground resolution ${(S_.trainGsd / T.scale).toFixed(2)} mm/px after scaling` : ''}`);
  drawDataPreview();
}
function drawDataPreview() {
  const c = $('dataPrev'); const g = c.getContext('2d'); const n = Math.min(6, S_.samples.length); const side = 120; c.width = side * n; c.height = side; g.clearRect(0, 0, c.width, c.height);
  for (let k = 0; k < n; k++) { const s = S_.samples[Math.floor(k * S_.samples.length / n)]; const img = new ImageData(s.W, s.H); for (let i = 0, j = 0; j < s.ids.length; i += 3, j++) { const on = s.ids[j] !== 0; img.data[j * 4] = on ? 247 : s.rgb[i]; img.data[j * 4 + 1] = on ? 199 : s.rgb[i + 1]; img.data[j * 4 + 2] = on ? 3 : s.rgb[i + 2]; img.data[j * 4 + 3] = 255; } const oc = new OffscreenCanvas(s.W, s.H); oc.getContext('2d').putImageData(img, 0, 0); g.drawImage(oc, k * side, 0, side, side); }
}

// ------------------------------------------------------------ targets & augmentation
function targetsFor(ids, W, H) { // [fg, boundary]
  const t = new Float32Array(W * H * 2);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const i = y * W + x, v = ids[i]; if (!v) continue; t[i * 2] = 1;
    if ((x > 0 && ids[i - 1] !== v) || (x < W - 1 && ids[i + 1] !== v) || (y > 0 && ids[i - W] !== v) || (y < H - 1 && ids[i + W] !== v)) t[i * 2 + 1] = 1;
  }
  return t;
}
function makeBatch(r, n, C) {
  const X = new Float32Array(n * C * C * 3), Y = new Float32Array(n * C * C * 2); const a = T.aug;
  for (let b = 0; b < n; b++) {
    const s = S_.train[Math.floor(r() * S_.train.length)];
    let cx, cy; // crop centre: biased towards ears so the model sees enough positives
    if (r() < T.earBias && s.ears) { for (let tries = 0; tries < 20; tries++) { const p = Math.floor(r() * s.ids.length); if (s.ids[p]) { cx = p % s.W; cy = (p / s.W) | 0; break; } } }
    if (cx == null) { cx = Math.floor(r() * s.W); cy = Math.floor(r() * s.H); }
    const x0 = clamp(cx - (C >> 1) + Math.round((r() - 0.5) * C * 0.6), 0, Math.max(0, s.W - C)), y0 = clamp(cy - (C >> 1) + Math.round((r() - 0.5) * C * 0.6), 0, Math.max(0, s.H - C));
    const flipX = r() < 0.5, flipY = r() < 0.5, rot = r() < 0.5;
    const br = 1 + (r() - 0.5) * 0.5 * a, ct = 1 + (r() - 0.5) * 0.5 * a, sat = 1 + (r() - 0.5) * 0.6 * a, tint = [1 + (r() - 0.5) * 0.12 * a, 1 + (r() - 0.5) * 0.12 * a, 1 + (r() - 0.5) * 0.12 * a], noise = 0.03 * a * r();
    const sub = new Uint32Array(C * C); const tgt0 = new Uint32Array(C * C);
    for (let y = 0; y < C; y++) for (let x = 0; x < C; x++) {
      let u = x, v = y; if (rot) [u, v] = [v, u]; if (flipX) u = C - 1 - u; if (flipY) v = C - 1 - v;
      const sx = x0 + u, sy = y0 + v; const o = (b * C * C + y * C + x);
      if (sx >= s.W || sy >= s.H) { tgt0[y * C + x] = 0; continue; }
      const si = sy * s.W + sx; let R = s.rgb[si * 3] / 255, G = s.rgb[si * 3 + 1] / 255, B = s.rgb[si * 3 + 2] / 255;
      const L = 0.299 * R + 0.587 * G + 0.114 * B; R = L + (R - L) * sat; G = L + (G - L) * sat; B = L + (B - L) * sat;
      R = ((R * tint[0] - 0.5) * ct + 0.5) * br; G = ((G * tint[1] - 0.5) * ct + 0.5) * br; B = ((B * tint[2] - 0.5) * ct + 0.5) * br;
      if (noise) { R += (r() - 0.5) * noise; G += (r() - 0.5) * noise; B += (r() - 0.5) * noise; }
      X[o * 3] = clamp(R, 0, 1); X[o * 3 + 1] = clamp(G, 0, 1); X[o * 3 + 2] = clamp(B, 0, 1); tgt0[y * C + x] = s.ids[si];
    }
    const t = targetsFor(tgt0, C, C); Y.set(t, b * C * C * 2);
  }
  return { x: tf.tensor4d(X, [n, C, C, 3]), y: tf.tensor4d(Y, [n, C, C, 2]) };
}

// ------------------------------------------------------------ model
function buildModel(w) {
  const L = tf.layers; const inp = tf.input({ shape: [null, null, 3] });
  const bn = () => L.batchNormalization({ momentum: 0.9 });
  const cbr = (x, f, s = 1) => L.reLU().apply(bn().apply(L.conv2d({ filters: f, kernelSize: 3, strides: s, padding: 'same', useBias: false }).apply(x)));
  const sep = (x, f) => L.reLU().apply(bn().apply(L.separableConv2d({ filters: f, kernelSize: 3, padding: 'same', useBias: false }).apply(x)));
  const up = (x) => L.upSampling2d({ size: [2, 2], interpolation: 'bilinear' }).apply(x);
  const f1 = w, f2 = Math.round(w * 1.5), f3 = w * 2, f4 = w * 3;
  const e1 = sep(cbr(inp, f1), f1);
  const e2 = sep(cbr(e1, f2, 2), f2);
  const e3 = sep(cbr(e2, f3, 2), f3);
  const e4 = sep(sep(cbr(e3, f4, 2), f4), f4);
  const d3 = sep(L.concatenate().apply([up(e4), e3]), f3);
  const d2 = sep(L.concatenate().apply([up(d3), e2]), f2);
  const d1 = sep(L.concatenate().apply([up(d2), e1]), f1);
  const out = L.conv2d({ filters: 2, kernelSize: 1, activation: 'sigmoid', biasInitializer: tf.initializers.constant({ value: -2 }), name: 'ear_fg_boundary' }).apply(d1); // prior ≈ 12 % ear pixels
  return tf.model({ inputs: inp, outputs: out, name: 'harvesthawk_ear_unet' });
}
function lossFn(yt, yp) {
  return tf.tidy(() => {
    const eps = 1e-6; const p = yp.clipByValue(eps, 1 - eps);
    const [tF, tB] = tf.split(yt, 2, 3); const [pF, pB] = tf.split(p, 2, 3);
    const bceF = tF.mul(pF.log()).add(tf.scalar(1).sub(tF).mul(tf.scalar(1).sub(pF).log())).neg().mean();
    const inter = tF.mul(pF).sum([1, 2, 3]), den = tF.sum([1, 2, 3]).add(pF.sum([1, 2, 3]));
    const dice = tf.scalar(1).sub(inter.mul(2).add(1).div(den.add(1))).mean();
    const bceB = tB.mul(pB.log()).mul(4).add(tf.scalar(1).sub(tB).mul(tf.scalar(1).sub(pB).log())).neg().mean();
    return bceF.add(dice).add(bceB.mul(0.5));
  });
}
function paramCount(m) { return m.countParams(); }

// ------------------------------------------------------------ inference & decoding
function components(mask, W, H, conn = 4) { // connected components labelling (iterative flood fill)
  const lab = new Int32Array(W * H); let n = 0; const st = new Int32Array(W * H);
  for (let i = 0; i < mask.length; i++) {
    if (!mask[i] || lab[i]) continue; n++; let sp = 0; st[sp++] = i; lab[i] = n;
    while (sp) { const p = st[--sp]; const x = p % W, y = (p / W) | 0;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) { if (!dx && !dy) continue; if (conn === 4 && dx && dy) continue; const nx = x + dx, ny = y + dy; if (nx < 0 || ny < 0 || nx >= W || ny >= H) continue; const q = ny * W + nx; if (mask[q] && !lab[q]) { lab[q] = n; st[sp++] = q; } } }
  }
  return { lab, n };
}
function decode(prob, W, H) {
  const fg = new Uint8Array(W * H), core = new Uint8Array(W * H);
  for (let i = 0; i < W * H; i++) { const f = prob[i * 2] > T.thrFg; fg[i] = f; core[i] = f && prob[i * 2 + 1] < T.thrB; }
  const { lab, n } = components(core, W, H, 4);
  const area = new Int32Array(n + 1); for (const v of lab) if (v) area[v]++;
  for (let i = 0; i < lab.length; i++) if (lab[i] && area[lab[i]] < Math.max(2, T.minArea * 0.4)) lab[i] = 0;
  // grow cores over the foreground (multi-source BFS)
  let q = []; for (let i = 0; i < lab.length; i++) if (lab[i]) q.push(i);
  for (let it = 0; it < 6 && q.length; it++) { const nq = []; for (const p of q) { const x = p % W, y = (p / W) | 0; for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) { const nx = x + dx, ny = y + dy; if (nx < 0 || ny < 0 || nx >= W || ny >= H) continue; const r = ny * W + nx; if (fg[r] && !lab[r]) { lab[r] = lab[p]; nq.push(r); } } } q = nq; }
  // leftover foreground blobs become their own instances
  const rest = new Uint8Array(W * H); let any = false; for (let i = 0; i < W * H; i++) if (fg[i] && !lab[i]) { rest[i] = 1; any = true; }
  let next = n; if (any) { const c2 = components(rest, W, H, 4); for (let i = 0; i < W * H; i++) if (c2.lab[i]) lab[i] = n + c2.lab[i]; next = n + c2.n; }
  // relabel compactly and drop tiny instances
  const a2 = new Int32Array(next + 1); for (const v of lab) if (v) a2[v]++; const map = new Int32Array(next + 1); let k = 0; for (let v = 1; v <= next; v++) if (a2[v] >= T.minArea) map[v] = ++k;
  for (let i = 0; i < lab.length; i++) lab[i] = lab[i] ? map[lab[i]] : 0;
  return { lab, n: k };
}
async function predict(model, rgb, W, H) {
  const Wp = Math.ceil(W / 8) * 8, Hp = Math.ceil(H / 8) * 8; const x = new Float32Array(Wp * Hp * 3);
  for (let y = 0; y < H; y++) for (let xx = 0; xx < W; xx++) { const s = (y * W + xx) * 3, d = (y * Wp + xx) * 3; x[d] = rgb[s] / 255; x[d + 1] = rgb[s + 1] / 255; x[d + 2] = rgb[s + 2] / 255; }
  const t0 = performance.now();
  const out = tf.tidy(() => model.predict(tf.tensor4d(x, [1, Hp, Wp, 3])));
  const data = await out.data(); out.dispose(); const ms = performance.now() - t0;
  const prob = new Float32Array(W * H * 2); for (let y = 0; y < H; y++) for (let xx = 0; xx < W; xx++) { const s = (y * Wp + xx) * 2, d = (y * W + xx) * 2; prob[d] = data[s]; prob[d + 1] = data[s + 1]; }
  return { prob, ms };
}

// ------------------------------------------------------------ metrics
function metrics(predLab, nPred, gtIds, W, H) {
  // pixel-level
  let tp = 0, fp = 0, fn = 0; for (let i = 0; i < W * H; i++) { const p = predLab[i] > 0, g = gtIds[i] > 0; if (p && g) tp++; else if (p) fp++; else if (g) fn++; }
  const empty = tp + fp + fn === 0; // no ears in truth or prediction: scores undefined (not 0)
  const iou = empty ? NaN : tp / (tp + fp + fn), dice = empty ? NaN : 2 * tp / (2 * tp + fp + fn);
  // instance-level: IoU >= 0.5 matching (unique by construction)
  const gMap = new Map(); let gi = 0; const gl = new Int32Array(W * H); for (let i = 0; i < W * H; i++) { const v = gtIds[i]; if (!v) continue; let k = gMap.get(v); if (!k) { k = ++gi; gMap.set(v, k); } gl[i] = k; }
  const gA = new Int32Array(gi + 1), pA = new Int32Array(nPred + 1); const inter = new Map();
  for (let i = 0; i < W * H; i++) { const g = gl[i], p = predLab[i]; if (g) gA[g]++; if (p) pA[p]++; if (g && p) { const key = p * 100003 + g; inter.set(key, (inter.get(key) || 0) + 1); } }
  let TP = 0, sumIoU = 0; for (const [key, n] of inter) { const p = Math.floor(key / 100003), g = key % 100003; const u = n / (pA[p] + gA[g] - n); if (u >= 0.5) { TP++; sumIoU += u; } }
  const FP = nPred - TP, FN = gi - TP; const P = nPred ? TP / nPred : NaN, R = gi ? TP / gi : NaN, F1 = (nPred + gi) ? 2 * TP / (nPred + gi) : NaN;
  const SQ = TP ? sumIoU / TP : 0, RQ = (nPred + gi) ? TP / (TP + 0.5 * FP + 0.5 * FN) : NaN;
  return { iou, dice, P, R, F1, PQ: SQ * RQ, nPred, nGt: gi, countErr: nPred - gi };
}
function aggregate(list) {
  const m = (k) => { const v = list.map(x => x[k]).filter(x => !isNaN(x)); return v.length ? v.reduce((s, x) => s + x, 0) / v.length : NaN; };
  const mae = list.reduce((s, x) => s + Math.abs(x.countErr), 0) / Math.max(1, list.length), rmse = Math.sqrt(list.reduce((s, x) => s + x.countErr ** 2, 0) / Math.max(1, list.length));
  const gts = list.map(x => x.nGt), mean = gts.reduce((s, x) => s + x, 0) / Math.max(1, gts.length); const ssr = list.reduce((s, x) => s + x.countErr ** 2, 0), sst = gts.reduce((s, x) => s + (x - mean) ** 2, 0);
  return { iou: m('iou'), dice: m('dice'), P: m('P'), R: m('R'), F1: m('F1'), PQ: m('PQ'), mae, rmse, r2: sst > 0 ? 1 - ssr / sst : NaN, n: list.length };
}
async function validate(model, max = 16) {
  const list = []; const vs = S_.val.slice(0, max);
  for (const s of vs) { const { prob } = await predict(model, s.rgb, s.W, s.H); const { lab, n } = decode(prob, s.W, s.H); list.push(metrics(lab, n, s.ids, s.W, s.H)); }
  return aggregate(list);
}

// ------------------------------------------------------------ training
async function train() {
  if (S_.busy) return; if (!S_.samples.length) { status('trStatus', 'Load training data first (step 1).'); return; }
  await ensureTF(); S_.busy = true; S_.stop = false; setBusyUI(true);
  try {
    if (!S_.model || $('trFresh').checked) { S_.model && S_.model.dispose(); S_.model = buildModel(T.width); S_.hist = []; }
    const model = S_.model; const opt = tf.train.adam(T.lr); model.compile({ optimizer: opt, loss: lossFn });
    status('modelInfo', `${paramCount(model).toLocaleString()} parameters · ${(paramCount(model) * 4 / 1024).toFixed(0)} KiB (float32)`);
    const r = rng(T.seed * 131 + S_.hist.length); const C = Math.min(T.crop, ...S_.train.map(s => Math.max(s.W, s.H))) & ~7;
    const steps = Math.max(8, Math.round(S_.train.length * Math.max(1, (S_.train[0].W * S_.train[0].H) / (C * C)) / T.batch));
    let best = -1, bestW = null; const ep0 = S_.hist.length;
    for (let ep = 0; ep < T.epochs && !S_.stop; ep++) {
      const lr = T.lr * 0.5 * (1 + Math.cos(Math.PI * ep / T.epochs)); opt.learningRate = lr; let lsum = 0; const t0 = performance.now();
      for (let st = 0; st < steps && !S_.stop; st++) {
        const { x, y } = makeBatch(r, T.batch, C); const l = await model.trainOnBatch(x, y); x.dispose(); y.dispose(); lsum += l;
        status('trStatus', `Epoch ${ep0 + ep + 1} · step ${st + 1}/${steps} · loss ${(lsum / (st + 1)).toFixed(3)} · ${((performance.now() - t0) / (st + 1)).toFixed(0)} ms/step · ${tf.getBackend()}`);
        if (st % 2 === 0) await tf.nextFrame();
      }
      const v = await validate(model); S_.hist.push({ loss: lsum / steps, ...v, lr });
      if ((v.F1 || 0) + (v.iou || 0) > best) { best = (v.F1 || 0) + (v.iou || 0); bestW && bestW.forEach(t => t.dispose()); bestW = model.getWeights().map(t => t.clone()); }
      drawTrainChart(); renderValTable();
    }
    if (bestW) { model.setWeights(bestW); bestW.forEach(t => t.dispose()); }
    S_.cfg = { inputScale: T.scale, trainGsdMM: S_.trainGsd, crop: C, width: T.width, thrFg: T.thrFg, thrB: T.thrB, minArea: T.minArea, labelClass: S_.cls, params: paramCount(model), created: new Date().toISOString(), val: S_.hist.at(-1) };
    status('trStatus', S_.stop ? 'Stopped — best weights so far kept.' : `Done. Best validation weights restored (F1 ${(S_.hist.reduce((m, h) => Math.max(m, h.F1 || 0), 0) * 100).toFixed(1)} %).`);
    await renderValSamples();
  } catch (e) { console.error(e); status('trStatus', 'Training failed: ' + e.message); }
  S_.busy = false; setBusyUI(false);
}
function setBusyUI(b) { $('trRun').disabled = b; $('trStop').disabled = !b; $('teRun').disabled = b || !S_.model; $('mdSave').disabled = b || !S_.model; $('mdBench').disabled = b || !S_.model; }
function drawTrainChart() {
  const c = $('trChart'); const dpr = Math.min(2, devicePixelRatio || 1); const W = c.clientWidth, H = c.clientHeight; c.width = W * dpr; c.height = H * dpr; const g = c.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
  const h = S_.hist; g.font = '11px Inter, system-ui, sans-serif'; g.fillStyle = 'rgba(232,234,223,.6)';
  if (!h.length) { g.fillText('Loss and validation scores appear here after the first epoch.', 10, H / 2); return; }
  const L = 34, R = 10, T_ = 10, B = 22; const xs = (i) => L + (W - L - R) * (h.length === 1 ? 0.5 : i / (h.length - 1)); const lmax = Math.max(...h.map(x => x.loss)) * 1.1;
  g.strokeStyle = 'rgba(255,255,255,.08)'; for (let k = 0; k <= 4; k++) { const y = T_ + (H - T_ - B) * k / 4; g.beginPath(); g.moveTo(L, y); g.lineTo(W - R, y); g.stroke(); g.fillText((1 - k / 4).toFixed(2), 4, y + 4); }
  const line = (key, col, sc = 1) => { g.strokeStyle = col; g.lineWidth = 2; g.beginPath(); h.forEach((x, i) => { const y = T_ + (H - T_ - B) * (1 - clamp(x[key] / sc, 0, 1)); i ? g.lineTo(xs(i), y) : g.moveTo(xs(i), y); }); g.stroke(); h.forEach((x, i) => { g.fillStyle = col; g.beginPath(); g.arc(xs(i), T_ + (H - T_ - B) * (1 - clamp(x[key] / sc, 0, 1)), 2.5, 0, 7); g.fill(); }); };
  line('loss', '#ef8a5a', lmax); line('iou', '#6aa5e0'); line('F1', '#9fcf6a'); line('PQ', '#e2c46b');
  g.fillStyle = 'rgba(232,234,223,.7)'; g.fillText(`epoch 1 … ${h.length}`, L, H - 6);
}
function pct(x) { return isNaN(x) ? '–' : (x * 100).toFixed(1) + ' %'; }
function renderValTable() {
  const v = S_.hist.at(-1); if (!v) return;
  $('valTable').innerHTML = `<tr><th>Pixel IoU</th><th>Dice</th><th>Precision</th><th>Recall</th><th>F1 (IoU≥0.5)</th><th>PQ</th><th>Count MAE</th></tr><tr><td>${pct(v.iou)}</td><td>${pct(v.dice)}</td><td>${pct(v.P)}</td><td>${pct(v.R)}</td><td>${pct(v.F1)}</td><td>${pct(v.PQ)}</td><td>${v.mae.toFixed(1)}</td></tr>`;
}
function overlay(rgb, W, H, lab, n, gt) { // instance colours + outlines (+ green GT outline if given)
  const img = new ImageData(W, H); const col = []; const r = rng(7); for (let k = 0; k <= n; k++) col.push([80 + r() * 175, 80 + r() * 175, 80 + r() * 175]);
  for (let i = 0; i < W * H; i++) {
    let R = rgb[i * 3], G = rgb[i * 3 + 1], B = rgb[i * 3 + 2]; const l = lab[i];
    if (l) { const c = col[l]; const x = i % W, y = (i / W) | 0; const edge = (x > 0 && lab[i - 1] !== l) || (x < W - 1 && lab[i + 1] !== l) || (y > 0 && lab[i - W] !== l) || (y < H - 1 && lab[i + W] !== l); if (edge) { R = 255; G = 240; B = 60; } else { R = R * 0.45 + c[0] * 0.55; G = G * 0.45 + c[1] * 0.55; B = B * 0.45 + c[2] * 0.55; } }
    else if (gt && gt[i]) { const x = i % W, y = (i / W) | 0; const v = gt[i]; const edge = (x > 0 && gt[i - 1] !== v) || (x < W - 1 && gt[i + 1] !== v) || (y > 0 && gt[i - W] !== v) || (y < H - 1 && gt[i + W] !== v); if (edge) { R = 60; G = 255; B = 120; } }
    img.data[i * 4] = R; img.data[i * 4 + 1] = G; img.data[i * 4 + 2] = B; img.data[i * 4 + 3] = 255;
  }
  const c = document.createElement('canvas'); c.width = W; c.height = H; c.getContext('2d').putImageData(img, 0, 0); return c;
}
async function renderValSamples() {
  const host = $('valGallery'); host.innerHTML = ''; if (!S_.model) return;
  for (const s of S_.val.slice(0, 4)) { const { prob } = await predict(S_.model, s.rgb, s.W, s.H); const { lab, n } = decode(prob, s.W, s.H); const m = metrics(lab, n, s.ids, s.W, s.H); host.appendChild(card(overlay(s.rgb, s.W, s.H, lab, n, s.ids), s.name, `${n} predicted · ${m.nGt} true · F1 ${pct(m.F1)}`)); }
}
function card(canvas, title, sub) { const f = document.createElement('figure'); f.className = 'res'; canvas.className = 'resimg'; const c = document.createElement('figcaption'); const b = document.createElement('b'); b.textContent = title; const s = document.createElement('span'); s.textContent = sub; c.append(b, s); f.append(canvas, c); return f; }

// ------------------------------------------------------------ testing on real images
const testFiles = { imgs: [], masks: new Map() };
const baseName = (n) => n.replace(/\.[^.]+$/, '');
async function runTest() {
  if (!S_.model) { status('teStatus', 'Train or load a model first.'); return; } if (!testFiles.imgs.length) { status('teStatus', 'Add test images first.'); return; }
  await ensureTF(); S_.busy = true; setBusyUI(true); const host = $('teGallery'); host.innerHTML = ''; S_.tests = [];
  const cfg = S_.cfg || {}; const scale = (cfg.inputScale || T.scale) * (cfg.trainGsdMM ? T.testGsd / cfg.trainGsdMM : 1);
  try {
    for (let i = 0; i < testFiles.imgs.length; i++) {
      const f = testFiles.imgs[i]; status('teStatus', `Predicting ${i + 1} / ${testFiles.imgs.length} (scale ${scale.toFixed(2)})…`); await tf.nextFrame();
      const bmp = await createImageBitmap(f); const W = Math.max(16, Math.round(bmp.width * scale)), H = Math.max(16, Math.round(bmp.height * scale));
      const rgb = rgbaToRGB(bitmapRGB(bmp, W, H, true)); const { prob, ms } = await predict(S_.model, rgb, W, H); const { lab, n } = decode(prob, W, H);
      let gt = null, m = null; const mf = testFiles.masks.get(baseName(f.name)); if (mf) { const mb = await createImageBitmap(mf); const g = gtFromMask(mb, W, H); gt = g.ids; m = metrics(lab, n, gt, W, H); m.semantic = g.semantic; }
      const rec = { name: f.name, W, H, w0: bmp.width, h0: bmp.height, lab, n, ms, m }; S_.tests.push(rec);
      host.appendChild(card(overlay(rgb, W, H, lab, n, gt), f.name, `${n} ears${m ? ` · ${m.nGt} true · F1 ${pct(m.F1)} · IoU ${pct(m.iou)}` : ''} · ${ms.toFixed(0)} ms`));
    }
    const withGt = S_.tests.filter(t => t.m); const tot = S_.tests.reduce((s, t) => s + t.n, 0);
    let html = `<tr><th>Images</th><th>Ears predicted</th><th>Mean per image</th><th>Mean inference</th></tr><tr><td>${S_.tests.length}</td><td>${tot}</td><td>${(tot / S_.tests.length).toFixed(1)}</td><td>${(S_.tests.reduce((s, t) => s + t.ms, 0) / S_.tests.length).toFixed(0)} ms</td></tr>`;
    if (withGt.length) { const a = aggregate(withGt.map(t => t.m)); html += `<tr><th>Pixel IoU</th><th>Dice</th><th>F1 (IoU≥0.5)</th><th>Count MAE · RMSE · R²</th></tr><tr><td>${pct(a.iou)}</td><td>${pct(a.dice)}</td><td>${pct(a.F1)} (P ${pct(a.P)}, R ${pct(a.R)})</td><td>${a.mae.toFixed(1)} · ${a.rmse.toFixed(1)} · ${isNaN(a.r2) ? '–' : a.r2.toFixed(2)}</td></tr>`; if (withGt.some(t => t.m.semantic)) html += `<tr><td colspan="4" class="note">Ground truth given as semantic masks: true instances were taken as connected regions, so touching ears count as one — instance scores are a lower bound.</td></tr>`; }
    $('teTable').innerHTML = html; $('teSave').disabled = false; const emptyGt = withGt.length && withGt.every(t => t.m.nGt === 0); status('teStatus', `Done${withGt.length ? ` — ${withGt.length} image(s) scored against your masks${emptyGt ? ' (note: these masks contain no labelled ears, so accuracy cannot be measured — only false positives are counted)' : ''}` : ' — add masks with the same file names to get accuracy scores'}.`);
  } catch (e) { console.error(e); status('teStatus', 'Testing failed: ' + e.message); }
  S_.busy = false; setBusyUI(false);
}
async function savePredictions() {
  if (!S_.tests.length) return; const zip = new window.JSZip(); const cls = HH.LABELS[S_.cls] || HH.LABELS.wheat; const rows = [];
  for (const t of S_.tests) {
    // upscale labels back to the original image size (nearest), write in the HarvestHawk / label_classes.json format
    const W = t.w0, H = t.h0; const sem = new ImageData(W, H), ins = new ImageData(W, H);
    for (let y = 0; y < H; y++) { const sy = Math.min(t.H - 1, Math.floor(y * t.H / H)); for (let x = 0; x < W; x++) { const sx = Math.min(t.W - 1, Math.floor(x * t.W / W)); const l = t.lab[sy * t.W + sx]; const o = (y * W + x) * 4; sem.data[o + 3] = ins.data[o + 3] = 255; if (l) { sem.data[o] = cls.rgb[0]; sem.data[o + 1] = cls.rgb[1]; sem.data[o + 2] = cls.rgb[2]; ins.data[o] = l & 255; ins.data[o + 1] = (l >> 8) & 255; ins.data[o + 2] = (l >> 16) & 255; } } }
    const toPng = async (im) => { const c = new OffscreenCanvas(W, H); c.getContext('2d').putImageData(im, 0, 0); return await c.convertToBlob({ type: 'image/png' }); };
    const b = baseName(t.name); zip.file(`masks/${b}.png`, await toPng(sem)); zip.file(`instances/${b}.png`, await toPng(ins));
    rows.push({ file: t.name, ears: t.n, inference_ms: Math.round(t.ms), ...(t.m ? { true_ears: t.m.nGt, count_error: t.m.countErr, pixel_iou: +t.m.iou.toFixed(4), dice: +t.m.dice.toFixed(4), precision: +t.m.P.toFixed(4), recall: +t.m.R.toFixed(4), f1: +t.m.F1.toFixed(4), pq: +t.m.PQ.toFixed(4) } : {}) });
  }
  const keys = [...new Set(rows.flatMap(r => Object.keys(r)))]; zip.file('predictions.csv', keys.join(',') + '\n' + rows.map(r => keys.map(k => r[k] ?? '').join(',')).join('\n') + '\n');
  zip.file('model_config.json', JSON.stringify(S_.cfg || {}, null, 1));
  const blob = await zip.generateAsync({ type: 'blob', compression: 'DEFLATE' }); await HH.saveFile('harvesthawk_predictions.zip', blob);
}

// ------------------------------------------------------------ export / import / benchmark
async function saveModel() {
  if (!S_.model) return; const zip = new window.JSZip();
  await S_.model.save(tf.io.withSaveHandler(async (art) => {
    zip.file('model.json', JSON.stringify({ format: 'layers-model', generatedBy: 'HarvestHawk', convertedBy: null, modelTopology: art.modelTopology, weightsManifest: [{ paths: ['weights.bin'], weights: art.weightSpecs }] }));
    zip.file('weights.bin', art.weightData); return { modelArtifactsInfo: { dateSaved: new Date(), modelTopologyType: 'JSON' } };
  }));
  zip.file('harvesthawk_model.json', JSON.stringify(S_.cfg || {}, null, 1));
  zip.file('README_inference.md', `# HarvestHawk ear-segmentation model\n\nTensorFlow.js layers model (\`model.json\` + \`weights.bin\`). Input: RGB in [0,1], any size divisible by 8, resized by \`inputScale\` × (your_gsd_mm / trainGsdMM) — see harvesthawk_model.json. Output: 2 channels (ear foreground, ear boundary), sigmoid.\n\nDecoding: core = (fg > thrFg) & (boundary < thrB); connected components (4-neighbour) on core; grow each component over fg for up to 6 px; leftover fg blobs become instances; drop instances smaller than minArea px.\n\n## Python / CPU deployment\n\n\`\`\`bash\npip install tensorflowjs tf2onnx onnxruntime\ntensorflowjs_converter --input_format=tfjs_layers_model --output_format=keras model.json ear_unet.h5\npython -m tf2onnx.convert --keras ear_unet.h5 --output ear_unet.onnx --opset 17\n\`\`\`\n\nThen run \`ear_unet.onnx\` with onnxruntime (CPUExecutionProvider), input NHWC float32.\n`);
  const blob = await zip.generateAsync({ type: 'blob', compression: 'DEFLATE' }); await HH.saveFile('harvesthawk_model.zip', blob);
}
async function loadModel(file) {
  await ensureTF(); const zip = await window.JSZip.loadAsync(file); const mj = JSON.parse(await zip.file('model.json').async('string')); const w = await zip.file('weights.bin').async('arraybuffer');
  S_.model && S_.model.dispose(); S_.model = await tf.loadLayersModel(tf.io.fromMemory(mj.modelTopology, mj.weightsManifest[0].weights, w));
  const cf = zip.file('harvesthawk_model.json'); S_.cfg = cf ? JSON.parse(await cf.async('string')) : { inputScale: T.scale };
  if (S_.cfg.thrFg != null) { T.thrFg = S_.cfg.thrFg; T.thrB = S_.cfg.thrB; T.minArea = S_.cfg.minArea; T.scale = S_.cfg.inputScale; syncInputs(); }
  status('modelInfo', `Loaded model · ${S_.model.countParams().toLocaleString()} parameters`); setBusyUI(false);
}
async function benchmark() {
  if (!S_.model) return; const prev = tf.getBackend(); const size = 512; status('benchOut', 'Benchmarking on CPU…');
  try { await tf.setBackend('cpu'); const x = tf.zeros([1, size, size, 3]); S_.model.predict(x).dispose(); const t0 = performance.now(); for (let i = 0; i < 3; i++) { const y = S_.model.predict(x); await y.data(); y.dispose(); } x.dispose(); const ms = (performance.now() - t0) / 3; status('benchOut', `CPU (TF.js, single thread): ${ms.toFixed(0)} ms per ${size}×${size} image. Native ONNX Runtime is typically several times faster.`); }
  catch (e) { status('benchOut', 'Benchmark failed: ' + e.message); }
  await tf.setBackend(prev);
}

// ------------------------------------------------------------ UI wiring
function syncInputs() { for (const [id, key] of BIND) { const el = $(id); if (!el) continue; if (el.type === 'checkbox') el.checked = T[key]; else el.value = T[key]; el.dispatchEvent(new Event('input')); } }
const BIND = [['trValFrac', 'valFrac'], ['trScale', 'scale'], ['trCrop', 'crop'], ['trWidth', 'width'], ['trEpochs', 'epochs'], ['trBatch', 'batch'], ['trLr', 'lr'], ['trAug', 'aug'], ['trEarBias', 'earBias'], ['trThrFg', 'thrFg'], ['trThrB', 'thrB'], ['trMinA', 'minArea'], ['teGsd', 'testGsd'], ['trBackend', 'backend']];
const FMT = { valFrac: v => Math.round(v * 100) + ' %', scale: v => '×' + (+v).toFixed(2), crop: v => v + ' px', width: v => v + ' base filters', epochs: v => v, batch: v => v, lr: v => (+v).toExponential(1), aug: v => Math.round(v * 100) + ' %', earBias: v => Math.round(v * 100) + ' %', thrFg: v => (+v).toFixed(2), thrB: v => (+v).toFixed(2), minArea: v => v + ' px', testGsd: v => (+v).toFixed(1) + ' mm/px', backend: v => v };
function bind() {
  for (const [id, key] of BIND) { const el = $(id); if (!el) continue; const out = el.parentElement.querySelector('output'); el.value = T[key]; const upd = () => { const v = el.tagName === 'SELECT' ? el.value : +el.value; T[key] = v; if (out) out.textContent = FMT[key](v); }; upd(); el.addEventListener(el.tagName === 'SELECT' ? 'change' : 'input', upd); }
  $('trBackend').addEventListener('change', async () => { if (tf) { try { await tf.setBackend(T.backend); } catch { } $('tfInfo').textContent = `TensorFlow.js ${tf.version.tfjs} · ${tf.getBackend()}`; } });
  const lab = $('trClass'); for (const [k, l] of Object.entries(HH.LABELS)) { const o = document.createElement('option'); o.value = k; o.textContent = l.name; lab.appendChild(o); } lab.onchange = () => { S_.cls = lab.value; };
  $('dataSession').onclick = async () => { try { S_.samples = await loadSessionData(); splitData(); } catch (e) { status('dataStatus', e.message); } };
  $('dataZip').onchange = async (e) => { const f = e.target.files[0]; e.target.value = ''; if (!f) return; try { S_.samples = await loadZipData(f); splitData(); } catch (err) { status('dataStatus', 'Could not read zip: ' + err.message); } };
  $('trRun').onclick = train; $('trStop').onclick = () => { S_.stop = true; };
  $('teImgs').onchange = (e) => { testFiles.imgs.push(...[...e.target.files].filter(f => f.type.startsWith('image/'))); e.target.value = ''; status('teCount', `${testFiles.imgs.length} image(s) · ${testFiles.masks.size} mask(s)`); };
  $('teMasks').onchange = (e) => { for (const f of e.target.files) testFiles.masks.set(baseName(f.name), f); e.target.value = ''; status('teCount', `${testFiles.imgs.length} image(s) · ${testFiles.masks.size} mask(s)`); };
  $('teClear').onclick = () => { testFiles.imgs = []; testFiles.masks.clear(); $('teGallery').innerHTML = ''; $('teTable').innerHTML = ''; status('teCount', 'No test images'); };
  $('teRun').onclick = runTest; $('teSave').onclick = savePredictions; $('mdSave').onclick = saveModel; $('mdBench').onclick = benchmark;
  $('mdLoad').onchange = async (e) => { const f = e.target.files[0]; e.target.value = ''; if (f) { try { await loadModel(f); } catch (err) { status('modelInfo', 'Could not load model: ' + err.message); } } };
  $('teGsdFromMatch').onclick = () => { T.testGsd = HH.view.matchGsd; syncInputs(); };
  new ResizeObserver(drawTrainChart).observe($('trChart')); drawTrainChart(); setBusyUI(false);
  HH.onTab = (t) => { if (t === 'train') { ensureTF().catch(e => status('trStatus', e.message)); if (HH.dataset.length && !S_.samples.length) status('dataStatus', `${HH.dataset.length} images captured in this session — click “Use this session's captures”.`); } };
}
bind();
window.__train = { T, S_, train, runTest, loadSessionData, splitData, decode, metrics };
