// HarvestHawk — in-browser training and testing of a CPU-friendly ear instance-segmentation model.
// Model: lightweight U-Net (depthwise-separable) predicting 2 maps: ear foreground and ear boundary.
// Instances are decoded bottom-up: (foreground minus boundary) -> connected components -> grown back over the foreground.
// The network is fully convolutional, so it trains on crops and runs on whole images of any size.
const HH = window.HH;
const $ = (id) => document.getElementById(id);
const TF_URL = 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js';
let tf = null; // only a flag on the page: TensorFlow.js runs in the worker
/*SEGCOMMON*/

const T = { // training / test settings (all documented in the Docs tab)
  source: 'session', valFrac: 0.15, scale: 0.5, crop: 256, width: 16, epochs: 20, batch: 8, lr: 0.002, aug: 0.6, earBias: 0.7,
  thrFg: 0.5, thrB: 0.5, minArea: 6, backend: 'webgl', testGsd: 1.5, seed: 1
};
const S_ = { samples: [], train: [], val: [], model: null, cfg: null, hist: [], stop: false, busy: false, tests: [], trainGsd: null, cls: 'wheat' };

// ------------------------------------------------------------ utilities
const sleep = (ms) => new Promise(r => setTimeout(r, ms));
function status(id, t) { const el = $(id); if (el) el.textContent = t; }
function loadScript(src) { return new Promise((res, rej) => { const s = document.createElement('script'); s.src = src; s.onload = res; s.onerror = () => rej(new Error('Could not load ' + src)); document.head.appendChild(s); }); }
// ------------------------------------------------------------ training worker
let worker = null, wReady = null, wSeq = 0; const wWait = new Map();
function workerSrc() { return document.getElementById('hhWorkerSrc').textContent; }
function onWorker(e) {
  const m = e.data;
  if (m.id != null && wWait.has(m.id)) { const { res, rej } = wWait.get(m.id); wWait.delete(m.id); m.type === 'error' ? rej(new Error(m.message)) : res(m); return; }
  switch (m.type) {
    case 'status': status('trStatus', m.text); break;
    case 'params': status('modelInfo', `${m.params.toLocaleString()} parameters · ${(m.params * 4 / 1024).toFixed(0)} KiB (float32)`); break;
    case 'epoch': S_.hist = m.hist; drawTrainChart(); renderValTable(); break;
    case 'ready': $('tfInfo').textContent = `TensorFlow.js ${m.version} · ${m.backend} backend, running in a background worker`; $('trBackend').value = m.backend === 'cpu' ? 'cpu' : 'webgl'; status('trStatus', `Ready (${m.backend} backend).`); break;
    case 'done': onTrainDone(m); break;
    case 'error': status(m.cmd === 'train' ? 'trStatus' : 'teStatus', `${m.cmd === 'train' ? 'Training' : 'Worker'} failed: ${m.message}`); if (m.cmd === 'train') { S_.busy = false; setBusyUI(false); } break;
  }
}
function call(msg, transfer) { const id = ++wSeq; return new Promise((res, rej) => { wWait.set(id, { res, rej }); worker.postMessage({ ...msg, id }, transfer || []); }); }
async function ensureTF() {
  if (wReady) return wReady;
  status('trStatus', 'Starting the training worker and loading TensorFlow.js…');
  worker = new Worker(URL.createObjectURL(new Blob([workerSrc()], { type: 'text/javascript' })));
  worker.onmessage = onWorker; worker.onerror = (e) => status('trStatus', 'Worker error: ' + (e.message || 'could not start'));
  wReady = new Promise((res, rej) => {
    const h = (e) => { if (e.data.type === 'ready') { worker.removeEventListener('message', h); tf = e.data; res(e.data); } else if (e.data.type === 'error' && e.data.cmd === 'init') { worker.removeEventListener('message', h); wReady = null; rej(new Error(e.data.message)); } };
    worker.addEventListener('message', h); worker.postMessage({ cmd: 'init', url: TF_URL, backend: T.backend });
  });
  const r = await wReady; $('tfInfo').textContent = `TensorFlow.js ${r.version} · ${r.backend} backend, running in a background worker`; $('trBackend').value = r.backend === 'cpu' ? 'cpu' : 'webgl';
  status('trStatus', `Ready (${r.backend} backend, background worker).`); return r;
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
  drawDataPreview(); dataSent = false;
}
function drawDataPreview() {
  const c = $('dataPrev'); const g = c.getContext('2d'); const n = Math.min(6, S_.samples.length); const side = 120; c.width = side * n; c.height = side; g.clearRect(0, 0, c.width, c.height);
  for (let k = 0; k < n; k++) { const s = S_.samples[Math.floor(k * S_.samples.length / n)]; const img = new ImageData(s.W, s.H); for (let i = 0, j = 0; j < s.ids.length; i += 3, j++) { const on = s.ids[j] !== 0; img.data[j * 4] = on ? 247 : s.rgb[i]; img.data[j * 4 + 1] = on ? 199 : s.rgb[i + 1]; img.data[j * 4 + 2] = on ? 3 : s.rgb[i + 2]; img.data[j * 4 + 3] = 255; } const oc = new OffscreenCanvas(s.W, s.H); oc.getContext('2d').putImageData(img, 0, 0); g.drawImage(oc, k * side, 0, side, side); }
}

// ------------------------------------------------------------ targets & augmentation
// ------------------------------------------------------------ inference & decoding
// ------------------------------------------------------------ training
let dataSent = false;
async function train() {
  if (S_.busy) return; if (!S_.samples.length) { status('trStatus', 'Load training data first (step 1).'); return; }
  try { await ensureTF(); } catch (e) { status('trStatus', 'Could not start TensorFlow.js: ' + e.message); return; }
  S_.busy = true; S_.stop = false; setBusyUI(true);
  if (!dataSent) { status('trStatus', 'Sending data to the training worker…'); const strip = (s) => ({ name: s.name, W: s.W, H: s.H, rgb: s.rgb, ids: s.ids, ears: s.ears }); worker.postMessage({ cmd: 'data', train: S_.train.map(strip), val: S_.val.map(strip) }); dataSent = true; }
  const fresh = $('trFresh').checked; if (fresh) { S_.hist = []; drawTrainChart(); }
  worker.postMessage({ cmd: 'train', T: { ...T }, fresh });
}
async function onTrainDone(m) {
  S_.hasModel = true; S_.cfg = { ...m.cfg, trainGsdMM: S_.trainGsd, labelClass: S_.cls }; S_.hist = m.hist; drawTrainChart(); renderValTable();
  status('trStatus', m.stopped ? 'Stopped — best weights so far kept.' : `Done. Best validation weights restored (F1 ${(S_.hist.reduce((a, h) => Math.max(a, h.F1 || 0), 0) * 100).toFixed(1)} %).`);
  const host = $('valGallery'); host.innerHTML = '';
  for (const p of m.valPreds) { const s = S_.val.find(v => v.name === p.name); if (s) host.appendChild(card(overlay(s.rgb, s.W, s.H, p.lab, p.n, s.ids), s.name, `${p.n} predicted · ${p.m.nGt} true · F1 ${pct(p.m.F1)}`)); }
  S_.busy = false; setBusyUI(false);
}
function setBusyUI(b) { $('trRun').disabled = b; $('trStop').disabled = !b; $('teRun').disabled = b || !S_.hasModel; $('mdSave').disabled = b || !S_.hasModel; $('mdBench').disabled = b || !S_.hasModel; }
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
function card(canvas, title, sub) { const f = document.createElement('figure'); f.className = 'res'; canvas.className = 'resimg'; const c = document.createElement('figcaption'); const b = document.createElement('b'); b.textContent = title; const s = document.createElement('span'); s.textContent = sub; c.append(b, s); f.append(canvas, c); return f; }

// ------------------------------------------------------------ testing on real images
const testFiles = { imgs: [], masks: new Map() };
const baseName = (n) => n.replace(/\.[^.]+$/, '');
async function runTest() {
  if (!S_.hasModel) { status('teStatus', 'Train or load a model first.'); return; } if (!testFiles.imgs.length) { status('teStatus', 'Add test images first.'); return; }
  await ensureTF(); S_.busy = true; setBusyUI(true); const host = $('teGallery'); host.innerHTML = ''; S_.tests = [];
  const cfg = S_.cfg || {}; const scale = (cfg.inputScale || T.scale) * (cfg.trainGsdMM ? T.testGsd / cfg.trainGsdMM : 1);
  try {
    for (let i = 0; i < testFiles.imgs.length; i++) {
      const f = testFiles.imgs[i]; status('teStatus', `Predicting ${i + 1} / ${testFiles.imgs.length} (scale ${scale.toFixed(2)})…`); await new Promise(r => setTimeout(r, 0));
      const bmp = await createImageBitmap(f); const W = Math.max(16, Math.round(bmp.width * scale)), H = Math.max(16, Math.round(bmp.height * scale));
      const rgb = rgbaToRGB(bitmapRGB(bmp, W, H, true));
      let gt = null, sem = false; const mf = testFiles.masks.get(baseName(f.name)); if (mf) { const mb = await createImageBitmap(mf); const g = gtFromMask(mb, W, H); gt = g.ids; sem = g.semantic; }
      const r = await call({ cmd: 'predict', rgb, W, H, gt, T: { thrFg: T.thrFg, thrB: T.thrB, minArea: T.minArea } }); const lab = r.lab, n = r.n, ms = r.ms; const m = r.m; if (m) m.semantic = sem;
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
  if (!S_.hasModel) return; const r = await call({ cmd: 'save' }); const zip = new window.JSZip();
  zip.file('model.json', JSON.stringify({ format: 'layers-model', generatedBy: 'HarvestHawk', convertedBy: null, modelTopology: r.topology, weightsManifest: [{ paths: ['weights.bin'], weights: r.weightSpecs }] }));
  zip.file('weights.bin', r.weightData); zip.file('harvesthawk_model.json', JSON.stringify(S_.cfg || {}, null, 1));
  zip.file('README_inference.md', `# HarvestHawk ear-segmentation model\n\nTensorFlow.js layers model (\`model.json\` + \`weights.bin\`). Input: RGB in [0,1], any size divisible by 8, resized by \`inputScale\` × (your_gsd_mm / trainGsdMM) — see harvesthawk_model.json. Output: 2 channels (ear foreground, ear boundary), sigmoid.\n\nDecoding: core = (fg > thrFg) & (boundary < thrB); connected components (4-neighbour) on core; grow each component over fg for up to 6 px; leftover fg blobs become instances; drop instances smaller than minArea px.\n\n## Python / CPU deployment\n\n\`\`\`bash\npip install tensorflowjs tf2onnx onnxruntime\ntensorflowjs_converter --input_format=tfjs_layers_model --output_format=keras model.json ear_unet.h5\npython -m tf2onnx.convert --keras ear_unet.h5 --output ear_unet.onnx --opset 17\n\`\`\`\n\nThen run \`ear_unet.onnx\` with onnxruntime (CPUExecutionProvider), input NHWC float32.\n`);
  const blob = await zip.generateAsync({ type: 'blob', compression: 'DEFLATE' }); await HH.saveFile('harvesthawk_model.zip', blob);
}
async function loadModel(file) {
  await ensureTF(); const zip = await window.JSZip.loadAsync(file); const mj = JSON.parse(await zip.file('model.json').async('string')); const w = await zip.file('weights.bin').async('arraybuffer');
  const r = await call({ cmd: 'load', topology: mj.modelTopology, weightSpecs: mj.weightsManifest[0].weights, weightData: w }, [w]);
  S_.hasModel = true; const cf = zip.file('harvesthawk_model.json'); S_.cfg = cf ? JSON.parse(await cf.async('string')) : { inputScale: T.scale };
  if (S_.cfg.thrFg != null) { T.thrFg = S_.cfg.thrFg; T.thrB = S_.cfg.thrB; T.minArea = S_.cfg.minArea; T.scale = S_.cfg.inputScale; syncInputs(); }
  status('modelInfo', `Loaded model · ${r.params.toLocaleString()} parameters`); setBusyUI(false);
}
async function benchmark() {
  if (!S_.hasModel) return; status('benchOut', 'Benchmarking on CPU…');
  try { const r = await call({ cmd: 'bench' }); status('benchOut', `CPU (TF.js, single thread): ${r.ms.toFixed(0)} ms per 512×512 image. Native ONNX Runtime is typically several times faster.`); } catch (e) { status('benchOut', 'Benchmark failed: ' + e.message); }
}

// ------------------------------------------------------------ UI wiring
function syncInputs() { for (const [id, key] of BIND) { const el = $(id); if (!el) continue; if (el.type === 'checkbox') el.checked = T[key]; else el.value = T[key]; el.dispatchEvent(new Event('input')); } }
const BIND = [['trValFrac', 'valFrac'], ['trScale', 'scale'], ['trCrop', 'crop'], ['trWidth', 'width'], ['trEpochs', 'epochs'], ['trBatch', 'batch'], ['trLr', 'lr'], ['trAug', 'aug'], ['trEarBias', 'earBias'], ['trThrFg', 'thrFg'], ['trThrB', 'thrB'], ['trMinA', 'minArea'], ['teGsd', 'testGsd'], ['trBackend', 'backend']];
const FMT = { valFrac: v => Math.round(v * 100) + ' %', scale: v => '×' + (+v).toFixed(2), crop: v => v + ' px', width: v => v + ' base filters', epochs: v => v, batch: v => v, lr: v => (+v).toExponential(1), aug: v => Math.round(v * 100) + ' %', earBias: v => Math.round(v * 100) + ' %', thrFg: v => (+v).toFixed(2), thrB: v => (+v).toFixed(2), minArea: v => v + ' px', testGsd: v => (+v).toFixed(1) + ' mm/px', backend: v => v };
function bind() {
  for (const [id, key] of BIND) { const el = $(id); if (!el) continue; const out = el.parentElement.querySelector('output'); el.value = T[key]; const upd = () => { const v = el.tagName === 'SELECT' ? el.value : +el.value; T[key] = v; if (out) out.textContent = FMT[key](v); }; upd(); el.addEventListener(el.tagName === 'SELECT' ? 'change' : 'input', upd); }
  $('trBackend').addEventListener('change', async () => { if (!worker || S_.busy) return; worker.postMessage({ cmd: 'backend', url: TF_URL, backend: T.backend }); });
  const lab = $('trClass'); for (const [k, l] of Object.entries(HH.LABELS)) { const o = document.createElement('option'); o.value = k; o.textContent = l.name; lab.appendChild(o); } lab.onchange = () => { S_.cls = lab.value; };
  $('dataSession').onclick = async () => { try { S_.samples = await loadSessionData(); splitData(); } catch (e) { status('dataStatus', e.message); } };
  $('dataZip').onchange = async (e) => { const f = e.target.files[0]; e.target.value = ''; if (!f) return; try { S_.samples = await loadZipData(f); splitData(); } catch (err) { status('dataStatus', 'Could not read zip: ' + err.message); } };
  $('trRun').onclick = train; $('trStop').onclick = () => { if (worker) worker.postMessage({ cmd: 'stop' }); status('trStatus', 'Stopping after the current step…'); };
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
window.__train = { T, S_, train, runTest, loadSessionData, splitData, ensureTF };
