// HarvestHawk — in-browser training and testing of a CPU-friendly ear instance-segmentation model.
// Model: lightweight U-Net (depthwise-separable) predicting 2 maps: ear foreground and ear boundary.
// Instances are decoded bottom-up: (foreground minus boundary) -> connected components -> grown back over the foreground.
// The network is fully convolutional, so it trains on crops and runs on whole images of any size.
const HH = window.HH;
const $ = (id) => document.getElementById(id);
const TF_URL = 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js';
const GPU_URL = 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-backend-webgpu@4.22.0/dist/tf-backend-webgpu.min.js';
const EAR_TARGET = 10; // target ear size (sqrt of pixel area) at working scale ≈ 7 px wide
// drone camera presets: ground resolution in mm/px per metre of altitude
const CAMS = HH.CAMS; // shared with the Simulator (app.js)
let tf = null; // only a flag on the page: TensorFlow.js runs in the worker
/*SEGCOMMON*/

const T = { // training / test settings (all documented in the Docs tab)
  source: 'session', valFrac: 0.15, scale: 0.5, crop: 256, width: 16, epochs: 20, batch: 8, lr: 0.002, aug: 0.6, earBias: 0.7,
  thrFg: 0.5, thrB: 0.5, minArea: 6, backend: 'auto', model: 'unet', yoloInit: 'coco', yoloSize: 'l', gsdMode: 'auto', arch: 'conv', scaleJit: 0.5, maxSteps: 150, autoScale: true, testGsd: 1.5, testMode: 'sweep', cam: 'mavic3', alt: 4, seed: 1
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
    case 'epoch': S_.hist = m.hist; drawTrainChart(); renderValTable(); if (m.preview) renderPreview(m.preview); break;
    case 'ready': showBackend(m); break;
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
    worker.addEventListener('message', h); worker.postMessage({ cmd: 'init', url: TF_URL, gpuUrl: GPU_URL, backend: T.backend });
  });
  const r = await wReady; showBackend(r); return r;
}
const BK_NAME = { webgpu: 'WebGPU (graphics card, fastest)', webgl: 'WebGL (graphics card)', cpu: 'CPU (slow)' };
function showBackend(r) {
  const el = $('tfInfo'); el.textContent = `TensorFlow.js ${r.version} · ${BK_NAME[r.backend] || r.backend} backend, running in a background worker.`; el.classList.toggle('warnline', r.backend === 'cpu');
  const w = $('trWarn'); if (w) { w.hidden = r.backend !== 'cpu'; }
  status('trStatus', `Ready (${r.backend} backend).`);
}
async function blobToBitmap(b) {
  if (!b || !b.size) throw new Error('empty file');
  try { return await createImageBitmap(b); }
  catch (e) {
    const url = URL.createObjectURL(b);
    try { const im = new Image(); im.src = url; await im.decode(); return await createImageBitmap(im); }
    catch { throw new Error('could not be decoded (' + (b.type || 'unknown type') + ', ' + (b.size / 1024).toFixed(0) + ' kB) — use PNG or JPEG'); }
    finally { URL.revokeObjectURL(url); }
  }
}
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
// Every image is resampled to one common ear-plane resolution (S_.refGsd, mm/px at canopy height) before the working
// scale is applied, so photos from different flight altitudes show ears at the same pixel size — exactly what is done
// to test photos (see modelGsd).
function gsdOfMeta(m) { const c = m && m.camera; if (!c) return { gsd: null }; return { gsd: c.gsd_canopy_mm ?? c.gsd_ground_mm ?? null, kind: c.gsd_canopy_mm != null ? 'canopy' : 'ground', ground: c.gsd_ground_mm ?? null, h: c.canopy_height_m ?? null }; }
function setRefGsd(list) { const g = list.map(x => x.gsd).filter(x => x > 0).sort((a, b) => a - b); S_.refGsd = g.length ? g[g.length >> 1] : null;
  S_.gsdKind = list.length && list.every(x => x.kind === 'canopy') ? 'canopy' : 'ground';
  const rr = list.filter(x => x.kind === 'canopy' && x.ground > 0).map(x => x.gsd / x.ground).sort((a, b) => a - b); S_.canopyRatio = rr.length ? rr[rr.length >> 1] : 1;
  const hh = list.map(x => x.h).filter(x => x != null).sort((a, b) => a - b); S_.canopyH = hh.length ? hh[hh.length >> 1] : null;
  const alts = new Set(list.map(x => x.gsd ? Math.round(Math.log(x.gsd) * 8) : 0)); S_.multiRes = alts.size > 1; }
async function sampleFrom(rgbBlob, insBlob, name, gsd) {
  const im = await blobToBitmap(rgbBlob), ins = await blobToBitmap(insBlob);
  const f = gsd > 0 && S_.refGsd > 0 ? clamp(gsd / S_.refGsd, 0.25, 4) : 1;
  const W = Math.max(16, Math.round(im.width * T.scale * f)), H = Math.max(16, Math.round(im.height * T.scale * f));
  const rgb = rgbaToRGB(bitmapRGB(im, W, H, true)); const ids = idsNearest(ins, W, H); im.close && im.close(); ins.close && ins.close();
  const cnt = new Map(); for (const v of ids) if (v) cnt.set(v, (cnt.get(v) || 0) + 1);
  const sizes = [...cnt.values()].filter(a => a >= 3).map(Math.sqrt);
  return { name, W, H, rgb, ids, ears: cnt.size, gsd, earSize: median(sizes) };
}
function median(a) { if (!a.length) return NaN; const b = [...a].sort((x, y) => x - y); return b[b.length >> 1]; }
function medEar(samples) { return median(samples.map(s => s.earSize).filter(x => x > 0)); }
// pick the working scale so the median ear is about EAR_TARGET px (sqrt-area) — big enough to segment, small enough to train fast
async function chooseScale(getBlobs, n) {
  if (!T.autoScale || !n) return;
  const k = Math.min(n, 6); const old = T.scale; T.scale = 1; const probe = [];
  for (let i = 0; i < k; i++) { try { const [a, b, g] = await getBlobs(Math.floor(i * n / k)); probe.push(await sampleFrom(a, b, 'probe', g)); } catch { } }
  const e = medEar(probe); T.scale = isFinite(e) ? clamp(Math.round(EAR_TARGET / e * 20) / 20, 0.25, 1) : old; syncInputs();
}
// the browser only decodes a random subset (enough for in-browser training and the stats);
// the remote GPU always receives the full dataset
const BROWSER_MAX = 600;
function pickSubset(n) { if (n <= BROWSER_MAX) return [...Array(n).keys()]; const r = rng(T.seed * 31 + 7), idx = [...Array(n).keys()]; for (let i = n - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; } return idx.slice(0, BROWSER_MAX).sort((a, b) => a - b); }
async function loadSessionData() {
  S_.skipped = [];
  if (HH.storeReady && HH.storeReady()) { status('dataStatus', 'Loading saved captures…'); await HH.storeReady(); }
  const ds = HH.dataset.slice(); if (!ds.length) throw new Error('No captured images in this session. Fly a survey in the Simulator tab, or load a dataset .zip.');
  const gm = ds.map(r => gsdOfMeta(r.meta)); setRefGsd(gm);
  status('dataStatus', 'Measuring ear size to pick the working scale…'); await chooseScale(async i => { const P = await HH.recParts(ds[i]); if (!P) throw new Error('capture files missing'); return [P.rgb, P.ins, gm[i].gsd]; }, ds.length);
  S_.dsTotal = ds.length; const pick = pickSubset(ds.length);
  const out = []; for (let q = 0; q < pick.length; q++) { const i = pick[q], r = ds[i]; status('dataStatus', `Decoding ${q + 1} / ${pick.length}…`); try { const P = await HH.recParts(r); if (!P) throw new Error('capture files no longer in browser storage'); out.push(await sampleFrom(P.rgb, P.ins, r.name, gm[i].gsd)); } catch (e) { (S_.skipped = S_.skipped || []).push(r.name); console.warn('skipped', r.name, e); } if (i % 4 === 3) await sleep(0); }
  return out;
}
async function loadZipData(file) {
  S_.skipped = [];
  // accepts the HarvestHawk layout at the top of the zip or inside one folder (as macOS "Compress" makes it), PNG or JPEG
  const zip = await window.JSZip.loadAsync(file);
  const ims = Object.keys(zip.files).filter(k => !/(^|\/)__MACOSX\//.test(k) && !/(^|\/)\./.test(k.split('/').pop())).map(k => /^(.*?)images\/([^/]+)\.(png|jpe?g)$/i.exec(k)).filter(Boolean);
  if (!ims.length) throw new Error('No images/ folder in this zip. Expected images/, instances/ (and optionally meta/) — see the format note when you click Load dataset .zip.');
  const root = ims[0][1]; const P = ims.filter(m => m[1] === root).map(m => ({ k: m[0], base: m[2] })).filter(o => zip.file(`${root}instances/${o.base}.png`));
  if (!P.length) throw new Error(`Found ${ims.length} images but no instance masks: each images/NAME.png needs instances/NAME.png (24-bit ids, 0 = background).`);
  const pairs = P.map(o => o.k), baseOf = new Map(P.map(o => [o.k, o.base]));
  const out = [];
  status('dataStatus', 'Reading flight metadata…');
  const gm = []; for (const k of pairs) { const mf = zip.file(`${root}meta/${baseOf.get(k)}.json`); let m = null; if (mf) { try { m = JSON.parse(await mf.async('string')); } catch { } } gm.push(gsdOfMeta(m)); } setRefGsd(gm);
  status('dataStatus', 'Measuring ear size to pick the working scale…');
  await chooseScale(async i => { const k = pairs[i], base = baseOf.get(k); return [await zip.file(k).async('blob'), await zip.file(`${root}instances/${base}.png`).async('blob'), gm[i].gsd]; }, pairs.length);
  S_.dsTotal = pairs.length; const pick = pickSubset(pairs.length);
  for (let q = 0; q < pick.length; q++) {
    const k = pairs[pick[q]]; const base = baseOf.get(k); const insF = zip.file(`${root}instances/${base}.png`); const i = q;
    status('dataStatus', `Decoding ${q + 1} / ${pick.length}…`);
    const gsd = gm[pairs.indexOf(k)].gsd;
    try { out.push(await sampleFrom(await zip.file(k).async('blob'), await insF.async('blob'), base, gsd)); } catch (e) { (S_.skipped = S_.skipped || []).push(base); console.warn('skipped', base, e); } if (i % 4 === 3) await sleep(0);
  }
  return out;
}
function splitData() {
  const r = rng(T.seed * 97 + 5); const idx = S_.samples.map((_, i) => i); for (let i = idx.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
  const nVal = Math.max(1, Math.round(idx.length * T.valFrac)); S_.val = idx.slice(0, nVal).map(i => S_.samples[i]); S_.train = idx.slice(nVal).map(i => S_.samples[i]);
  if (!S_.train.length) { S_.train = S_.val; }
  const g = S_.samples.map(s => s.gsd).filter(x => x).sort((a, b) => a - b); S_.trainGsd = S_.refGsd || (g.length ? g[g.length >> 1] : null);
  const ears = S_.samples.reduce((s, x) => s + x.ears, 0); S_.earSize = medEar(S_.samples); S_.dataScale = T.scale;
  if (!S_.samples.length) throw new Error('none of the images could be decoded' + (S_.skipped && S_.skipped.length ? ` (e.g. ${S_.skipped[0]})` : ''));
  const tot = S_.dsTotal || S_.samples.length, sub = tot > S_.samples.length ? ` · ${tot.toLocaleString()} images in total — the remote GPU trains on all of them; this browser uses a random ${S_.samples.length}` : '';
  status('dataStatus', `${S_.samples.length} images (${S_.train.length} train / ${S_.val.length} validation)${sub}${S_.skipped && S_.skipped.length ? ` · skipped ${S_.skipped.length} unreadable image(s), e.g. ${S_.skipped[0]}` : ''} · ${ears.toLocaleString()} ears · working size ${S_.samples[0].W}×${S_.samples[0].H} px (scale ×${T.scale.toFixed(2)})${S_.trainGsd ? ` · ${S_.gsdKind === 'canopy' ? 'ear-plane' : 'ground'} resolution ${(S_.trainGsd / T.scale).toFixed(2)} mm/px after scaling${S_.multiRes ? ' (images from different flight altitudes resampled to this common resolution)' : ''}` : ''} · median ear ${isFinite(S_.earSize) ? S_.earSize.toFixed(1) : '?'} px${S_.earSize < 6 ? ' — small: raise the working scale' : ''}`);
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
  if (S_.busy) return; if (isYolo()) { status('trStatus', T.model === 'heads' ? 'The head model needs no training to be used — go to Test (step 4). To fine-tune it, use Train on remote GPU below.' : 'YOLO26-seg trains on the remote GPU: use Train on remote GPU below.'); return; } if (!S_.samples.length) { status('trStatus', 'Load training data first (step 1).'); return; }
  try { await ensureTF(); } catch (e) { status('trStatus', 'Could not start TensorFlow.js: ' + e.message); return; }
  S_.busy = true; S_.stop = false; setBusyUI(true);
  if (!dataSent) { status('trStatus', 'Sending data to the training worker…'); const strip = (s) => ({ name: s.name, W: s.W, H: s.H, rgb: s.rgb, ids: s.ids, ears: s.ears }); worker.postMessage({ cmd: 'data', train: S_.train.map(strip), val: S_.val.map(strip) }); dataSent = true; }
  const fresh = $('trFresh').checked; if (fresh) { S_.hist = []; drawTrainChart(); $('trPrev').innerHTML = ''; }
  const TT = { ...T, scale: S_.dataScale || T.scale };
  if (tf && tf.backend === 'cpu') { // CPU: keep each step small so progress is visible; the remote GPU is the real fix
    Object.assign(TT, { crop: Math.min(TT.crop, 128), batch: Math.min(TT.batch, 4), maxSteps: Math.min(TT.maxSteps, 40), arch: 'conv' });
    status('trStatus', 'CPU backend: training with 128 px crops, batch 4, 40 steps per epoch so it stays usable. For real speed, use the Remote GPU below. The first step can take up to a minute…');
  }
  worker.postMessage({ cmd: 'train', T: TT, fresh });
}
async function onTrainDone(m) {
  setTimeout(() => modelZipBlob().then(b => keepModel(b, { kind: 'unet', label: 'U-Net trained in this browser' })).catch(() => { }), 0);
  S_.hasModel = true; S_.cfg = { ...m.cfg, inputScale: S_.dataScale || m.cfg.inputScale, trainGsdMM: S_.trainGsd, gsdKind: S_.gsdKind, canopyRatio: S_.canopyRatio, canopyH: S_.canopyH, earPx: S_.earSize, labelClass: S_.cls }; applyModelSettings(); modelUI(); S_.hist = m.hist; drawTrainChart(); renderValTable();
  status('trStatus', m.stopped ? 'Stopped — best weights so far kept.' : `Done. Best validation weights restored (F1 ${(S_.hist.reduce((a, h) => Math.max(a, h.F1 || 0), 0) * 100).toFixed(1)} %).`);
  const host = $('valGallery'); host.innerHTML = '';
  for (const p of m.valPreds) { const s = S_.val.find(v => v.name === p.name); if (s) host.appendChild(card(overlay(s.rgb, s.W, s.H, p.lab, p.n, s.ids), s.name, `${p.n} predicted · ${p.m.nGt} true · F1 ${pct(p.m.F1)}`)); }
  S_.busy = false; setBusyUI(false);
}
function setBusyUI(b) { $('trRun').disabled = b || isYolo(); $('trStop').disabled = !b; $('teRun').disabled = !!S_.testing || !testFiles.imgs.length; // while the GPU trains, the browser is free: the model (or the best so far) can be downloaded at any time
  const remote = RG.ok && (RG.polling || isYolo()); $('mdSave').disabled = (b && !remote) || !(S_.hasModel || remote);
  $('mdSave').textContent = isYolo() ? (RG.polling ? 'Download best model so far (.zip)' : 'Download model (.zip)') : 'Download model (.zip)'; $('mdBench').disabled = b || !S_.hasModel || isYolo();
  $('benchOut').textContent = isYolo() ? 'YOLO models download as a .zip with best.pt (Ultralytics) and best.onnx (finished models) plus the settings HarvestHawk uses; the ONNX runs on CPUs with onnxruntime.' : 'The model downloads as TensorFlow.js files with settings and a guide to convert it to ONNX for CPU devices.'; }
function drawTrainChart() {
  const c = $('trChart'); const dpr = Math.min(2, devicePixelRatio || 1); const W = c.clientWidth, H = c.clientHeight; c.width = W * dpr; c.height = H * dpr; const g = c.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
  const h = S_.hist; g.font = '11px Inter, system-ui, sans-serif'; g.fillStyle = 'rgba(232,234,223,.6)';
  if (!h.length) { g.fillText('Loss and validation scores appear here after the first epoch.', 10, H / 2); return; }
  const L = 34, R = 10, T_ = 10, B = 22; const xs = (i) => L + (W - L - R) * (h.length === 1 ? 0.5 : i / (h.length - 1)); const lmax = Math.max(...h.map(x => x.loss)) * 1.1;
  g.strokeStyle = 'rgba(255,255,255,.08)'; for (let k = 0; k <= 4; k++) { const y = T_ + (H - T_ - B) * k / 4; g.beginPath(); g.moveTo(L, y); g.lineTo(W - R, y); g.stroke(); g.fillText((1 - k / 4).toFixed(2), 4, y + 4); }
  const line = (key, col, sc = 1) => { if (h.some(x => x[key] == null || isNaN(x[key]))) return; g.strokeStyle = col; g.lineWidth = 2; g.beginPath(); h.forEach((x, i) => { const y = T_ + (H - T_ - B) * (1 - clamp(x[key] / sc, 0, 1)); i ? g.lineTo(xs(i), y) : g.moveTo(xs(i), y); }); g.stroke(); h.forEach((x, i) => { g.fillStyle = col; g.beginPath(); g.arc(xs(i), T_ + (H - T_ - B) * (1 - clamp(x[key] / sc, 0, 1)), 2.5, 0, 7); g.fill(); }); };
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
// validation examples after every epoch: image · predicted ears · ground truth · ear-probability heat map
const INFERNO = [[0, 0, 4], [40, 11, 84], [101, 21, 110], [159, 42, 99], [212, 72, 66], [245, 125, 21], [250, 193, 39], [252, 255, 164]];
function heatCanvas(heat, W, H) {
  const img = new ImageData(W, H);
  for (let i = 0; i < W * H; i++) { const h = clamp(heat[i], 0, 1) * 7, k = Math.min(6, Math.floor(h)), f = h - k; for (let c = 0; c < 3; c++) img.data[i * 4 + c] = INFERNO[k][c] * (1 - f) + INFERNO[k + 1][c] * f; img.data[i * 4 + 3] = 255; }
  const cv = document.createElement('canvas'); cv.width = W; cv.height = H; cv.getContext('2d').putImageData(img, 0, 0); return cv;
}
function imgEl(src) { const i = new Image(); i.src = src; return i; }
function renderPreview(pv) {
  const host = $('trPrev'); if (!host || !pv) return; const rows = [];
  if (pv.local) for (const it of pv.local) {
    const plain = document.createElement('canvas'); plain.width = it.W; plain.height = it.H; const im = new ImageData(it.W, it.H); for (let i = 0; i < it.W * it.H; i++) { im.data[i * 4] = it.rgb[i * 3]; im.data[i * 4 + 1] = it.rgb[i * 3 + 1]; im.data[i * 4 + 2] = it.rgb[i * 3 + 2]; im.data[i * 4 + 3] = 255; } plain.getContext('2d').putImageData(im, 0, 0);
    let nGt = new Set(it.gt).size - (it.gt.includes(0) ? 1 : 0);
    rows.push([plain, overlay(it.rgb, it.W, it.H, it.lab, it.n, null), overlay(it.rgb, it.W, it.H, new Uint32Array(it.W * it.H), 0, it.gt), heatCanvas(it.heat, it.W, it.H), it.n, nGt]);
  }
  if (pv.items) for (const it of pv.items) rows.push([imgEl(it.image), imgEl(it.pred), imgEl(it.gt), imgEl(it.heat), it.nPred, it.nGt]);
  if (!rows.length) return;
  host.innerHTML = `<p class="note">Validation examples after epoch ${pv.epoch} — predicted ears (one colour each), ground truth (green) and the ear-probability heat map.</p>`;
  for (const [a, b, c, d, nP, nG] of rows) {
    const row = document.createElement('div'); row.className = 'prevrow';
    for (const [el, t] of [[a, 'Image'], [b, `Prediction · ${nP} ears`], [c, `Ground truth · ${nG} ears`], [d, 'Heat map']]) { const f = document.createElement('figure'); el.className = 'previmg'; el.title = 'Click to enlarge'; el.onclick = () => el.classList.toggle('zoom'); const cap = document.createElement('figcaption'); cap.textContent = t; f.append(el, cap); row.appendChild(f); }
    host.appendChild(row);
  }
}
async function rgPreview() { try { const pv = await (await rgFetch('/preview', { signal: AbortSignal.timeout(20000) })).json(); if (pv.items && pv.items.length && pv.epoch !== RG.prevEpoch) { RG.prevEpoch = pv.epoch; renderPreview(pv); } } catch { } }
// best weights so far from the GPU, so testing works mid-training (and immediately after Stop)
async function rgSnapshot(quiet) {
  try {
    status('rgInfo', 'Fetching the best model so far…');
    const b = await (await rgFetch('/model?partial=1', { signal: AbortSignal.timeout(120000) })).blob(); const busy = S_.busy; S_.busy = false;
    await loadModel(new File([b], isYolo() ? 'harvesthawk_model_yolo.zip' : 'harvesthawk_model_torch.zip')); S_.busy = busy; setBusyUI(busy);
    if (!quiet) status('rgInfo', `Best model so far loaded (epoch ${S_.hist.length}) — test it in step 4; training continues.`);
  } catch (e) { if (!quiet) status('rgInfo', 'No model yet: ' + e.message); }
}
function card(canvas, title, sub) { const f = document.createElement('figure'); f.className = 'res'; canvas.className = 'resimg'; const c = document.createElement('figcaption'); const b = document.createElement('b'); b.textContent = title; const s = document.createElement('span'); s.textContent = sub; c.append(b, s); f.append(canvas, c); return f; }

// ------------------------------------------------------------ testing on real images
const testFiles = { imgs: [], masks: new Map() };
const baseName = (n) => n.replace(/\.[^.]+$/, '');
async function predictAt(bmp, scale, gtFile) {
  const W = Math.max(16, Math.round(bmp.width * scale)), H = Math.max(16, Math.round(bmp.height * scale));
  const rgb = rgbaToRGB(bitmapRGB(bmp, W, H, true));
  let gt = null, sem = false; if (gtFile) { const mb = await blobToBitmap(gtFile); const g = gtFromMask(mb, W, H); gt = g.ids; sem = g.semantic; }
  let r;
  if ((S_.cfg || {}).kind === 'yolo') {
    let done = false;
    if (RG.ok && !S_.yoloRemote && !S_.yoloOnnx && S_.yoloBlob && S_.yoloUploaded !== S_.yoloBlob) { await rgFetch('/loadmodel', { method: 'POST', body: S_.yoloBlob }, 1); S_.yoloUploaded = S_.yoloBlob; }   // a loaded zip without ONNX: put it on the GPU first
    if (RG.ok && (S_.yoloRemote || !S_.yoloOnnx)) { try {   // on the GPU (the model there is the one in use: see modelForTest)
      const res = await rgFetch(`/predict?w=${W}&h=${H}&conf=${T.thrFg}&minArea=${T.minArea}`, { method: 'POST', body: rgb }, 1);
      const lab = new Uint32Array(new Int32Array(await res.arrayBuffer())); const n = +res.headers.get('X-HH-N');
      r = { lab, n, ms: +res.headers.get('X-HH-Ms'), conf: +res.headers.get('X-HH-Conf'), m: gt ? metrics(lab, n, gt, W, H) : null }; done = true;
    } catch (e) { if (!S_.yoloOnnx) throw new Error('the GPU did not answer (' + e.message + ') and this model has no best.onnx to run here'); } }
    if (!done) {   // in this browser from best.onnx — no GPU needed
      if (!S_.yoloOnnx) throw new Error('this YOLO model needs the remote GPU (connect it in step 2) — or test with the HarvestHawk head model');
      if (!S_.yoloLocal) S_.yoloLocal = await HH.seg.create(S_.yoloOnnx, S_.cfg.imgsz);
      const c = document.createElement('canvas'); c.width = W; c.height = H; c.getContext('2d').drawImage(bmp, 0, 0, W, H);
      const t0 = performance.now(); const o = await HH.seg.onImage(c, W, H, T.thrFg, null, S_.yoloLocal, T.minArea);
      r = { lab: o.lab, n: o.n, ms: performance.now() - t0, m: gt ? metrics(o.lab, o.n, gt, W, H) : null };
    }
  } else r = await call({ cmd: 'predict', rgb, W, H, gt, T: { thrFg: T.thrFg, thrB: T.thrB, minArea: T.minArea } });
  if (r.m) r.m.semantic = sem;
  const cnt = new Map(); for (const v of r.lab) if (v) cnt.set(v, (cnt.get(v) || 0) + 1);
  return { W, H, rgb, gt, lab: r.lab, n: r.n, ms: r.ms, m: r.m, conf: r.conf, size: median([...cnt.values()].map(Math.sqrt)), scale };
}
// score a scale without ground truth: confident ear pixels, and predicted ears close to the size the model was trained on
// Run test always uses the best model available right now: the newest best-so-far weights of a remote run in
// progress, a finished remote model not yet downloaded, the model loaded here, or the weights of a run in this browser.
// YOLO models stay on the GPU (only their settings come to the browser — no 50–150 MB download before testing);
// U-Net models from the GPU are small and downloaded with progress
async function rgUseYolo(partial, id) {
  const cfg = await (await rgFetch('/model/use' + (partial ? '?partial=1' : id ? '?id=' + encodeURIComponent(id) : ''), { signal: AbortSignal.timeout(180000) }, 1)).json();
  S_.cfg = cfg; S_.hasModel = true; S_.yoloBlob = null; S_.yoloOnnx = null; S_.yoloLocal = null; S_.yoloRemote = true; S_.modelId = partial ? 'current' : (cfg.modelId || id || ''); applyModelSettings(); modelUI();
  status('modelInfo', `${cfg.model || 'YOLO'} model ${partial ? '(best so far) ' : ''}ready on the remote GPU — Save downloads it.`); return cfg;
}
async function rgDownload(path, label, el = 'teStatus') {
  const r = await rgFetch(path); const total = +r.headers.get('Content-Length') || 0; const rd = r.body.getReader(); const parts = []; let got = 0, last = Date.now();
  for (;;) { const t = setTimeout(() => rd.cancel('stalled'), 60000); const { done, value } = await rd.read(); clearTimeout(t); if (done) break; parts.push(value); got += value.length; if (Date.now() - last > 400) { last = Date.now(); status(el, `${label} ${Math.round(got / 1e6)}${total ? ' / ' + Math.round(total / 1e6) : ''} MB…`); } }
  return new Blob(parts);
}
// the best model available right now, wherever it is: the run in progress or kept runs on the GPU (best validation score
// of the chosen model type), else the model in this browser (also restored after a reload); null -> head model
async function modelForTest() {
  const kind = isYolo() ? 'yolo' : 'unet';
  if (RG.ok) { try {
    const L = await (await rgFetch('/models', { signal: AbortSignal.timeout(20000) }, 1)).json(); const cur = L.current || {};
    // validation scores of runs on different (matched) datasets are not comparable: use the run in progress, else the
    // model in use, else the newest kept run
    const kept = (L.models || []).filter(m => m.kind === kind); const best = kept.find(m => m.id === S_.modelId) || newest(kept);
    const curOk = cur.state === 'running' && (cur.kind === 'yolo') === (kind === 'yolo') && cur.epochs > 0;
    if (curOk) {
      if (kind === 'yolo') { if (S_.modelId !== 'current' || RG.lastCurEpoch !== cur.epochs) { status('teStatus', 'Using the best model so far on the GPU…'); await rgUseYolo(true); RG.lastCurEpoch = cur.epochs; } return `best model so far (GPU, epoch ${cur.epochs}, mAP50 ${pct(cur.score)})`; }
      await rgSnapshot(true); if (S_.hasModel) return `best model so far (GPU, epoch ${cur.epochs})`;
    }
    if (best) {
      if (S_.modelId !== best.id || !S_.hasModel) {
        if (kind === 'yolo') { status('teStatus', 'Loading the kept model on the GPU…'); await rgUseYolo(false, best.id); }
        else { const b = await rgDownload('/model?id=' + best.id, 'Downloading the kept model'); await loadModel(new File([b], 'harvesthawk_model_torch.zip')); S_.modelId = best.id; }
      }
      return `kept model ${best.id} (GPU, ${kind === 'yolo' ? 'mAP50' : 'IoU'} ${pct(best.score)} on its simulated validation set, ${best.epochs} epochs)`;
    }
  } catch (e) { status('teStatus', 'GPU not reachable (' + e.message + ') — using the model in this browser…'); S_.yoloRemote = false; } }
  if (!S_.hasModel) await restoreModel();
  if (S_.hasModel) { if ((S_.cfg || {}).kind === 'yolo' && !S_.yoloOnnx && !RG.ok) return null; return S_.busy && !RG.polling ? 'current weights of the training in this browser' : 'model in this browser'; }
  if (S_.busy && !RG.polling && S_.hist.length) { S_.cfg = { kind: 'tfjs', inputScale: S_.dataScale || T.scale, trainGsdMM: S_.trainGsd, gsdKind: S_.gsdKind, canopyRatio: S_.canopyRatio, canopyH: S_.canopyH, earPx: S_.earSize, thrFg: T.thrFg, thrB: T.thrB, minArea: T.minArea, labelClass: S_.cls, partial: true }; S_.hasModel = true; return 'current weights of the training in this browser'; }
  return null;
}
// real photos labelled by the head model, added to the browser training data
async function addRealPseudo() {
  if (!HH.heads || !HH.heads.ready()) { status('dataRealNote', 'No head model in this browser yet.'); return; }
  const photos = HH.heads.photos(); if (!photos.length) { status('dataRealNote', 'First upload your photos in Simulator → Match my real images and run Analyse & match (that also sets their ground resolution).'); return; }
  if (!S_.samples.length) { status('dataRealNote', 'Load the simulated training data first (above), then add the real photos.'); return; }
  try {
    const items = await HH.heads.pseudo(photos, 0.5, 4, (k, n) => status('dataRealNote', `Labelling your photos with the head model… tile ${k} (${n})`));
    let add = 0, heads = 0; for (const it of items) { if (!it.heads) continue; S_.samples.push(Object.assign(await sampleFrom(it.rgb, it.ins, it.name, it.gsd), { real: true })); add++; heads += it.heads; }
    S_.realAdded = (S_.realAdded || 0) + add; splitData();
    status('dataRealNote', `Added ${add} real photo tiles with ${heads} heads labelled by the head model (confidence ≥ 0.5). Unlabelled heads count as background, so keep the simulated data as the bulk of training.`);
  } catch (e) { console.error(e); status('dataRealNote', 'Could not label the photos: ' + e.message); }
}
async function runTest() {
  S_.testSkipped = [];
  if (!testFiles.imgs.length) { status('teStatus', 'Add test images first.'); return; }
  S_.testing = true; setBusyUI(S_.busy); status('teStatus', 'Getting the best model…');
  const src = await modelForTest().catch(() => null);
  if (src === null) { S_.testing = false; setBusyUI(S_.busy); status('teStatus', 'No trained model yet — train one (step 3) or load one (step 5).'); return; }
  if ((S_.cfg || {}).kind !== 'yolo') { try { await ensureTF(); } catch (e) { S_.testing = false; setBusyUI(S_.busy); status('teStatus', 'Could not start TensorFlow.js (check the connection and reload): ' + e.message); return; } }
  setBusyUI(S_.busy); S_.testSrc = src; const host = $('teGallery'); host.innerHTML = ''; S_.tests = [];
  const cfg = S_.cfg || {};
  try {
    for (let i = 0; i < testFiles.imgs.length; i++) {
      const f = testFiles.imgs[i]; let bmp; try { bmp = await blobToBitmap(f); } catch (e) { S_.testSkipped = (S_.testSkipped || []).concat(f.name); host.appendChild(card(document.createElement('canvas'), f.name, 'skipped: ' + e.message)); continue; } const gtFile = testFiles.masks.get(baseName(f.name));
      // same pipeline as training: the model's working scale, corrected for this image's ground resolution
      const g = await testGsd(f, cfg); const mg = modelGsd(g, cfg); let sc = (cfg.inputScale || T.scale) * (cfg.trainGsdMM ? mg / cfg.trainGsdMM : 1);
      sc = clamp(sc, 0.05, 2); while (bmp.width * sc * bmp.height * sc > 9e6) sc *= 0.9;
      const gtxt = cfg.gsdKind === 'canopy' ? `${mg.toFixed(2)} mm/px at the ears (${g.gsd.toFixed(2)} ground; ${g.src})` : `${g.gsd.toFixed(2)} mm/px (${g.src})`;
      status('teStatus', `Predicting ${i + 1} / ${testFiles.imgs.length} (${gtxt} → scale ×${sc.toFixed(2)})…`); await new Promise(r => setTimeout(r, 0));
      const p = await predictAt(bmp, sc, gtFile); const m = p.m; const tried = [gtxt];
      const rec = { name: f.name, file: f, W: p.W, H: p.H, w0: bmp.width, h0: bmp.height, lab: p.lab, n: p.n, ms: p.ms, m, scale: p.scale }; S_.tests.push(rec);
      host.appendChild(card(overlay(p.rgb, p.W, p.H, p.lab, p.n, p.gt), f.name, `${p.n} ears at ×${p.scale.toFixed(2)}${m ? ` · ${m.nGt} true · F1 ${pct(m.F1)} · IoU ${pct(m.iou)}` : ''} · ${p.ms.toFixed(0)} ms · ${tried[0]}`));
    }
    if (!S_.tests.length) throw new Error('none of the test images could be decoded — use PNG or JPEG files');
    const withGt = S_.tests.filter(t => t.m); const tot = S_.tests.reduce((s, t) => s + t.n, 0);
    let html = `<tr><th>Images</th><th>Ears predicted</th><th>Mean per image</th><th>Mean inference</th></tr><tr><td>${S_.tests.length}</td><td>${tot}</td><td>${(tot / S_.tests.length).toFixed(1)}</td><td>${(S_.tests.reduce((s, t) => s + t.ms, 0) / S_.tests.length).toFixed(0)} ms</td></tr>`;
    if (withGt.length) { const a = aggregate(withGt.map(t => t.m)); html += `<tr><th>Pixel IoU</th><th>Dice</th><th>F1 (IoU≥0.5)</th><th>Count MAE · RMSE · R²</th></tr><tr><td>${pct(a.iou)}</td><td>${pct(a.dice)}</td><td>${pct(a.F1)} (P ${pct(a.P)}, R ${pct(a.R)})</td><td>${a.mae.toFixed(1)} · ${a.rmse.toFixed(1)} · ${isNaN(a.r2) ? '–' : a.r2.toFixed(2)}</td></tr>`; if (withGt.some(t => t.m.semantic)) html += `<tr><td colspan="4" class="note">Ground truth given as semantic masks: true instances were taken as connected regions, so touching ears count as one — instance scores are a lower bound.</td></tr>`; }
    $('teTable').innerHTML = html; $('teSave').disabled = false; const emptyGt = withGt.length && withGt.every(t => t.m.nGt === 0); status('teStatus', `${S_.testSrc ? `Used the ${S_.testSrc}. ` : ''}${S_.testSkipped.length ? `Skipped ${S_.testSkipped.length} unreadable file(s). ` : ''}Done${withGt.length ? ` — ${withGt.length} image(s) scored against your masks${emptyGt ? ' (note: these masks contain no labelled ears, so accuracy cannot be measured — only false positives are counted)' : ''}` : ' — add masks with the same file names to get accuracy scores'}.`);
  } catch (e) { console.error(e); status('teStatus', 'Testing failed: ' + e.message); }
  S_.testing = false; setBusyUI(S_.busy);
}
// Outline of one instance in a label raster (Moore-neighbour tracing, 8-connected), then Douglas–Peucker simplified.
function traceInstance(lab, W, H, id, start) {
  const dx = [1, 1, 0, -1, -1, -1, 0, 1], dy = [0, 1, 1, 1, 0, -1, -1, -1];
  const inside = (x, y) => x >= 0 && y >= 0 && x < W && y < H && lab[y * W + x] === id;
  let x = start % W, y = (start / W) | 0, dir = 6; const x0 = x, y0 = y, pts = [[x, y]];
  for (let n = 0; n < 4 * (W + H) * 4; n++) {
    let moved = false;
    for (let k = 0; k < 8; k++) { const d = (dir + 6 + k) % 8, nx = x + dx[d], ny = y + dy[d]; if (inside(nx, ny)) { x = nx; y = ny; dir = d; moved = true; break; } }
    if (!moved || (x === x0 && y === y0)) break; pts.push([x, y]);
  }
  return pts;
}
function simplify(pts, eps) {
  if (pts.length < 4) return pts;
  const keep = new Uint8Array(pts.length); keep[0] = keep[pts.length - 1] = 1; const st = [[0, pts.length - 1]];
  while (st.length) { const [a, b] = st.pop(); const [ax, ay] = pts[a], [bx, by] = pts[b]; const L = Math.hypot(bx - ax, by - ay) || 1; let m = -1, md = 0;
    for (let i = a + 1; i < b; i++) { const d = Math.abs((bx - ax) * (ay - pts[i][1]) - (ax - pts[i][0]) * (by - ay)) / L; if (d > md) { md = d; m = i; } }
    if (md > eps && m > 0) { keep[m] = 1; st.push([a, m], [m, b]); } }
  return pts.filter((_, i) => keep[i]);
}
// instance outlines in original-image pixels: [{ id, poly: [[x, y], …], area, bbox }]
function instancePolygons(t) {
  const first = new Map(), area = new Map();
  for (let i = 0; i < t.lab.length; i++) { const l = t.lab[i]; if (!l) continue; if (!first.has(l)) first.set(l, i); area.set(l, (area.get(l) || 0) + 1); }
  const sx = t.w0 / t.W, sy = t.h0 / t.H, out = [];
  for (const [id, st] of first) {
    const raw = traceInstance(t.lab, t.W, t.H, id, st); if (raw.length < 3) continue;
    // the trace runs through boundary pixel centres: push each vertex half a pixel outwards so the polygon covers the pixels
    const sp = simplify(raw, 0.7), mx = sp.reduce((a, q) => a + q[0], 0) / sp.length, my = sp.reduce((a, q) => a + q[1], 0) / sp.length;
    const poly = sp.map(([x, y]) => { const l = Math.hypot(x - mx, y - my) || 1; return [+(clamp((x + 0.5 + 0.5 * (x - mx) / l) * sx, 0, t.w0)).toFixed(1), +(clamp((y + 0.5 + 0.5 * (y - my) / l) * sy, 0, t.h0)).toFixed(1)]; }); if (poly.length < 3) continue;
    const xs = poly.map(p => p[0]), ys = poly.map(p => p[1]), x0 = Math.min(...xs), y0 = Math.min(...ys);
    out.push({ id, poly, area: Math.round(area.get(id) * sx * sy), bbox: [x0, y0, +(Math.max(...xs) - x0).toFixed(1), +(Math.max(...ys) - y0).toFixed(1)] });
  }
  return out;
}
// The segmented dataset: your images with their labels in the common formats (YOLO-seg, COCO, PNG masks), plus overlays.
async function savePredictions() {
  if (!S_.tests.length) return; const zip = new window.JSZip(); const cls = HH.LABELS[S_.cls] || HH.LABELS.wheat; const rows = [];
  const coco = { info: { description: 'HarvestHawk auto-segmentation', date_created: new Date().toISOString(), model: S_.cfg ? S_.cfg.kind : null }, categories: [{ id: 1, name: cls.name, supercategory: 'ear' }], images: [], annotations: [] };
  let aid = 1; status('teStatus', 'Packing the segmented dataset…');
  for (let ti = 0; ti < S_.tests.length; ti++) { const t = S_.tests[ti];
    // upscale labels back to the original image size (nearest), write in the HarvestHawk / label_classes.json format
    const W = t.w0, H = t.h0; const sem = new ImageData(W, H), ins = new ImageData(W, H);
    for (let y = 0; y < H; y++) { const sy = Math.min(t.H - 1, Math.floor(y * t.H / H)); for (let x = 0; x < W; x++) { const sx = Math.min(t.W - 1, Math.floor(x * t.W / W)); const l = t.lab[sy * t.W + sx]; const o = (y * W + x) * 4; sem.data[o + 3] = ins.data[o + 3] = 255; if (l) { sem.data[o] = cls.rgb[0]; sem.data[o + 1] = cls.rgb[1]; sem.data[o + 2] = cls.rgb[2]; ins.data[o] = l & 255; ins.data[o + 1] = (l >> 8) & 255; ins.data[o + 2] = (l >> 16) & 255; } } }
    const toPng = async (im) => { const c = new OffscreenCanvas(W, H); c.getContext('2d').putImageData(im, 0, 0); return await c.convertToBlob({ type: 'image/png' }); };
    const b = baseName(t.name).replace(/[\\/:*?"<>|]/g, '_'), ext = (t.name.match(/\.[^.]+$/) || ['.png'])[0].toLowerCase();
    zip.file(`masks/${b}.png`, await toPng(sem)); zip.file(`instances/${b}.png`, await toPng(ins));
    const polys = instancePolygons(t);
    zip.file(`labels/${b}.txt`, polys.map(p => '0 ' + p.poly.map(([x, y]) => `${(x / W).toFixed(5)} ${(y / H).toFixed(5)}`).join(' ')).join('\n') + (polys.length ? '\n' : ''));
    coco.images.push({ id: ti + 1, file_name: `images/${b}${ext}`, width: W, height: H });
    for (const p of polys) coco.annotations.push({ id: aid++, image_id: ti + 1, category_id: 1, segmentation: [p.poly.flat()], area: p.area, bbox: p.bbox, iscrowd: 0 });
    if (t.file) {
      zip.file(`images/${b}${ext}`, t.file);
      try {   // overlay for a quick visual check: each ear filled in its own colour with a yellow outline
        const bm = await createImageBitmap(t.file), c = new OffscreenCanvas(W, H), g = c.getContext('2d'); g.drawImage(bm, 0, 0, W, H); bm.close && bm.close();
        g.lineWidth = Math.max(1.5, W / 500); g.strokeStyle = '#ffd84a';
        for (const p of polys) { g.beginPath(); p.poly.forEach(([x, y], k) => k ? g.lineTo(x, y) : g.moveTo(x, y)); g.closePath(); g.fillStyle = `hsla(${(p.id * 137.5) % 360},80%,60%,0.35)`; g.fill(); g.stroke(); }
        zip.file(`overlays/${b}.jpg`, await c.convertToBlob({ type: 'image/jpeg', quality: 0.88 }));
      } catch (e) { console.warn('overlay', e); }
    }
    rows.push({ file: t.name, ears: t.n, inference_ms: Math.round(t.ms), ...(t.m ? { true_ears: t.m.nGt, count_error: t.m.countErr, pixel_iou: +t.m.iou.toFixed(4), dice: +t.m.dice.toFixed(4), precision: +t.m.P.toFixed(4), recall: +t.m.R.toFixed(4), f1: +t.m.F1.toFixed(4), pq: +t.m.PQ.toFixed(4) } : {}) });
    status('teStatus', `Packing the segmented dataset · ${ti + 1} / ${S_.tests.length}…`); await new Promise(r => setTimeout(r, 0));
  }
  const keys = [...new Set(rows.flatMap(r => Object.keys(r)))]; zip.file('predictions.csv', keys.join(',') + '\n' + rows.map(r => keys.map(k => r[k] ?? '').join(',')).join('\n') + '\n');
  zip.file('annotations_coco.json', JSON.stringify(coco));
  zip.file('data.yaml', `# YOLO segmentation dataset (Ultralytics)\npath: .\ntrain: images\nval: images\nnames:\n  0: ${cls.name}\n`);
  zip.file('model_config.json', JSON.stringify(S_.cfg || {}, null, 1));
  zip.file('README.txt', `HarvestHawk auto-segmentation of your images (${S_.tests.length} images, ${coco.annotations.length} ${cls.name} ears).\n\nimages/      your original images\nlabels/      YOLO segmentation labels (one .txt per image: class 0 then the polygon, x y normalised to 0-1) — see data.yaml\nannotations_coco.json  the same polygons in COCO format (bbox, area, segmentation in pixels)\nmasks/       semantic masks: ear pixels in the class colour (${cls.rgb.join(',')}) on black\ninstances/   instance masks: id = R + 256*G + 65536*B (0 = background). Ids are small, so these PNGs look black in an image viewer.\noverlays/    JPEG previews: each ear filled in its own colour with a yellow outline\npredictions.csv  ears per image (and accuracy, where you gave ground-truth masks)\nmodel_config.json  the model settings used\n\nThese are model predictions, not hand labels: check the overlays before training on them.\n`);
  const blob = await zip.generateAsync({ type: 'blob', compression: 'DEFLATE', compressionOptions: { level: 4 } }); status('teStatus', `Packed ${S_.tests.length} images · ${coco.annotations.length} ears (${(blob.size / 1e6).toFixed(1)} MB) — saving…`);
  if (await HH.saveFile('harvesthawk_segmented_dataset.zip', blob)) status('teStatus', `Saved harvesthawk_segmented_dataset.zip: images, YOLO-seg labels, COCO, masks and overlays for ${S_.tests.length} images.`);
}

// ------------------------------------------------------------ export / import / benchmark
// The last model trained, stopped, downloaded or loaded is kept in this browser (origin-private file system) and comes
// back after a reload — testing never depends on the GPU still running or the tab having stayed open.
async function modelDir() { return (await navigator.storage.getDirectory()).getDirectoryHandle('hh_models', { create: true }); }
async function keepModel(blob, info = {}) {
  try { const d = await modelDir(); const w = await (await d.getFileHandle('last.zip', { create: true })).createWritable(); await w.write(blob); await w.close();
    const j = await (await d.getFileHandle('last.json', { create: true })).createWritable(); await j.write(JSON.stringify(Object.assign({ saved: Date.now() }, info))); await j.close(); } catch (e) { console.warn('could not keep the model in this browser', e); }
}
async function restoreModel() {
  if (S_.hasModel) return; try { const d = await modelDir(); const f = await (await d.getFileHandle('last.zip')).getFile(); if (f.size < 1000) return;
    const info = JSON.parse(await (await (await d.getFileHandle('last.json')).getFile()).text()); await loadModel(f, { keep: false, quiet: true });
    status('modelInfo', `Your last model is loaded (${info.label || (S_.cfg && S_.cfg.kind === 'yolo' ? 'YOLO' : 'U-Net')}, ${new Date(info.saved).toLocaleString()}).`); } catch { }
}
const README_INF = () => `# HarvestHawk ear-segmentation model\n\nTensorFlow.js layers model (\`model.json\` + \`weights.bin\`). Input: RGB in [0,1], any size divisible by 8, resized by \`inputScale\` × (your_gsd_mm / trainGsdMM; if gsdKind is \"canopy\", your_gsd_mm is at the ears: ground GSD × (altitude − canopy height) / altitude) — see harvesthawk_model.json. Output: 2 channels (ear foreground, ear boundary), sigmoid.\n\nDecoding: core = (fg > thrFg) & (boundary < thrB); connected components (4-neighbour) on core; grow each component over fg for up to 6 px; leftover fg blobs become instances; drop instances smaller than minArea px.\n\n## Python / CPU deployment\n\n\`\`\`bash\npip install tensorflowjs tf2onnx onnxruntime\ntensorflowjs_converter --input_format=tfjs_layers_model --output_format=keras model.json ear_unet.h5\npython -m tf2onnx.convert --keras ear_unet.h5 --output ear_unet.onnx --opset 17\n\`\`\`\n\nThen run \`ear_unet.onnx\` with onnxruntime (CPUExecutionProvider), input NHWC float32.\n`;
async function modelZipBlob() {
  const r = await call({ cmd: 'save' }); const zip = new window.JSZip();
  zip.file('model.json', JSON.stringify({ format: 'layers-model', generatedBy: 'HarvestHawk', convertedBy: null, modelTopology: r.topology, weightsManifest: [{ paths: ['weights.bin'], weights: r.weightSpecs }] }));
  zip.file('weights.bin', r.weightData); zip.file('harvesthawk_model.json', JSON.stringify(S_.cfg || {}, null, 1));
  zip.file('README_inference.md', README_INF());
  return zip.generateAsync({ type: 'blob', compression: 'DEFLATE' });
}
async function saveModel() {
  if (!S_.hasModel && RG.ok && RG.polling && isYolo()) { try { await rgUseYolo(true); } catch (e) { status('modelInfo', 'No model yet: ' + e.message); return; } }
  if (!S_.hasModel) await restoreModel();
  if (!S_.hasModel) { status('modelInfo', 'No model yet — train one, or load a model .zip.'); return; } if ((S_.cfg || {}).kind === 'yolo') { if (S_.yoloRemote && RG.ok && (S_.modelId === 'current' || !S_.yoloBlob)) { try { S_.yoloBlob = await rgDownload(S_.modelId && S_.modelId !== 'current' ? '/model?id=' + encodeURIComponent(S_.modelId) : '/model?partial=1', 'Downloading the model', 'modelInfo'); status('modelInfo', 'Model downloaded.'); } catch (e) { status('modelInfo', 'Download failed: ' + e.message); return; } } if (S_.yoloBlob) await HH.saveFile('harvesthawk_model_yolo.zip', S_.yoloBlob); return; } const blob = await modelZipBlob(); await HH.saveFile('harvesthawk_model.zip', blob);
}
async function loadModel(file, o = {}) {
  const zip = await window.JSZip.loadAsync(file); const cf = zip.file('harvesthawk_model.json'); const cfg = cf ? JSON.parse(await cf.async('string')) : { inputScale: T.scale };
  if (cfg.kind === 'yolo') { // YOLO: runs in this browser from its best.onnx (WebGPU/CPU), or on the remote GPU from best.pt
    S_.yoloBlob = file; S_.cfg = cfg; S_.hasModel = true; S_.yoloRemote = false; S_.yoloLocal = null;
    const ox = zip.file('best.onnx'); S_.yoloOnnx = ox ? await ox.async('uint8array') : null;
    const where = S_.yoloOnnx ? 'runs in this browser' + (RG.ok ? ' (and on the GPU when connected)' : '') : RG.ok ? 'runs on the remote GPU' : 'needs the remote GPU (this zip has no best.onnx)';
    if (o.keep !== false) keepModel(file, { kind: 'yolo', label: cfg.model || 'YOLO' });
    if (!o.quiet) status('modelInfo', `Loaded ${cfg.model || 'YOLO'} model (${cfg.images || '?'} training images) · ${where}`); applyModelSettings(); modelUI(); setBusyUI(S_.busy); return;
  }
  await ensureTF(); S_.yoloBlob = null; S_.yoloOnnx = null; S_.yoloRemote = false;
  const w = await zip.file('weights.bin').async('arraybuffer'); let r;
  if (zip.file('weights_manifest.json')) { const man = JSON.parse(await zip.file('weights_manifest.json').async('string')); r = await call({ cmd: 'loadNamed', manifest: man, width: cfg.width, arch: cfg.arch, weightData: w }, [w]); }
  else { const mj = JSON.parse(await zip.file('model.json').async('string')); r = await call({ cmd: 'load', topology: mj.modelTopology, weightSpecs: mj.weightsManifest[0].weights, weightData: w }, [w]); }
  S_.hasModel = true; S_.cfg = cfg; if (cfg.inputScale) { T.scale = cfg.inputScale; syncInputs(); } applyModelSettings(); modelUI();
  if (o.keep !== false) keepModel(file, { kind: 'unet', label: 'U-Net' });
  if (!o.quiet) status('modelInfo', `Loaded model · ${r.params.toLocaleString()} parameters`); setBusyUI(S_.busy);
}
async function benchmark() {
  if ((S_.cfg || {}).kind === 'yolo') { status('modelInfo', 'Benchmark is for the U-Net in this browser. For YOLO, the per-image GPU time is shown in the test results; best.onnx in the model zip runs on CPUs with onnxruntime.'); return; }
  if (!S_.hasModel) return; status('benchOut', 'Benchmarking on CPU…');
  try { const r = await call({ cmd: 'bench' }); status('benchOut', `CPU (TF.js, single thread): ${r.ms.toFixed(0)} ms per 512×512 image. Native ONNX Runtime is typically several times faster.`); } catch (e) { status('benchOut', 'Benchmark failed: ' + e.message); }
}

// ------------------------------------------------------------ UI wiring
function syncInputs() { S_.syncing = true; try { syncInputs_(); } finally { S_.syncing = false; } }
function syncInputs_() { for (const [id, key] of BIND) { const el = $(id); if (!el) continue; if (el.type === 'checkbox') el.checked = T[key]; else el.value = T[key]; el.dispatchEvent(new Event('input')); } }
const BIND = [['trValFrac', 'valFrac'], ['trScale', 'scale'], ['trCrop', 'crop'], ['trWidth', 'width'], ['trEpochs', 'epochs'], ['trBatch', 'batch'], ['trLr', 'lr'], ['trAug', 'aug'], ['trEarBias', 'earBias'], ['trThrFg', 'thrFg'], ['trThrB', 'thrB'], ['trMinA', 'minArea'], ['trBackend', 'backend'], ['trArch', 'arch'], ['trScaleJit', 'scaleJit'], ['trMaxSteps', 'maxSteps'], ['trAutoScale', 'autoScale'], ['trModel', 'model'], ['trYoloSize', 'yoloSize']];
const FMT = { valFrac: v => Math.round(v * 100) + ' %', scale: v => '×' + (+v).toFixed(2), crop: v => v + ' px', width: v => v + ' base filters', epochs: v => v, batch: v => v, lr: v => (+v).toExponential(1), aug: v => Math.round(v * 100) + ' %', earBias: v => Math.round(v * 100) + ' %', thrFg: v => (+v).toFixed(2), thrB: v => (+v).toFixed(2), minArea: v => v + ' px', testGsd: v => (+v).toFixed(2) + ' mm/px', backend: v => v, arch: v => v, scaleJit: v => '±' + Math.round(v * 100) + ' %', maxSteps: v => v + ' steps', autoScale: v => v, gsdMode: v => v, cam: v => v, alt: v => (+v).toFixed(1) + ' m', model: v => v, yoloSize: v => v, yoloInit: v => v };
// ---------------- remote GPU (tools/colab_gpu.ipynb · tools/gpu_server.py)
const RG = { url: '', key: '', ok: false, polling: false, logLen: 0, via: false };   // via: through the local helper's relay
try { RG.url = localStorage.getItem('hh_rg_url') || ''; } catch { }
// Network errors (tunnel hiccup, Colab restart with a new address) are retried with back-off; with the local helper
// running, a replaced tunnel address is picked up automatically. HTTP errors are not retried.
const IN_PREVIEW = /(^|\.)claude\.ai$|claudeusercontent|anthropic/i.test(location.hostname);
async function rgRefreshUrl() { if (!AG.ok) return false; try { const st = await agFetch('/state'); if (st.state === 'up' && st.url && st.url !== RG.url) { RG.url = st.url; $('rgUrl').value = st.url; try { localStorage.setItem('hh_rg_url', RG.url); } catch { } return true; } } catch { } return false; }
async function rgCanRelay() { if (!AG.ok || !AG.relay) return false; try { const st = await agFetch('/state'); return st.state === 'up' && !!st.url && st.url.replace(/\/+$/, '') === RG.url; } catch { return false; } }
async function rgFetch(path, opt = {}, retries = 0) {
  for (let k = 0; ; k++) {
    let r; try { r = await fetch((RG.via ? AGENT + '/tunnel' : RG.url) + path, { ...opt, headers: { ...(opt.headers || {}), 'X-HH-Key': RG.key } }); if (RG.via && r.status === 502) throw new TypeError('relay: ' + ((await r.clone().json().catch(() => ({}))).error || 'tunnel unreachable')); }
    catch (e) {
      // this computer cannot reach the tunnel (often a stale DNS entry for the new trycloudflare name): go through the helper
      if (!RG.via && e && e.name !== 'TimeoutError' && e.name !== 'AbortError' && await rgCanRelay()) { RG.via = true; k--; continue; }
      if (RG.via && e && e.name !== 'TimeoutError') RG.via = false;   // relay failed too: the next attempt tries directly again
      if (e && e.name === 'TimeoutError') { if (k < retries) { await sleep(2000 * 2 ** k); continue; } throw new Error(`the GPU server at ${RG.url} did not answer in time`); }
      if (k < retries) { await rgRefreshUrl(); await sleep(2000 * 2 ** k); continue; }
      throw new Error(IN_PREVIEW ? 'this preview blocks connections to outside servers — open your deployed HarvestHawk site (e.g. https://harvest-hawk.atkhan.info) and train from there'
        : `cannot reach the GPU server at ${RG.url} (${(e && e.message) || 'network error'}). Usually the Colab runtime stopped (idle/session limit) or was restarted with a new trycloudflare address: re-run the Colab cell (or Start Colab GPU), paste the new address and click Connect.`);
    }
    if (!r.ok) { let m = r.status + ''; try { m = (await r.json()).error || m; } catch { } const err = new Error(m); err.status = r.status; throw err; }
    return r;
  }
}
// local helper (tools/hh_gpu.py install) that starts/stops the Colab runtime via Google's Colab CLI
const AGENT = 'http://127.0.0.1:8767'; const AG = { ok: false, state: 'off', polling: false };
async function agFetch(path, opt = {}) {
  const ctl = new AbortController(); const t = setTimeout(() => ctl.abort(), 4000);
  try { const r = await fetch(AGENT + path, { ...opt, signal: ctl.signal }); const j = await r.json().catch(() => ({})); if (!r.ok) throw new Error(j.error || r.status); return j; }
  finally { clearTimeout(t); }
}
const AG_HELP = 'One-time setup on this computer: <code>uv tool install google-colab-cli</code>, <code>colab sessions</code> (sign in), then in the HarvestHawk folder <code>python3 tools/hh_gpu.py install --site ' + location.origin + '</code>. Use Chrome and allow “local network access” if asked. <a href="#doc-gpu" onclick="event.preventDefault();document.getElementById(\'rgGuide\').click()">Setup guide</a>';
async function agCheck() {
  try { const h = await agFetch('/hello'); AG.ok = true; AG.relay = !!h.relay; $('agInfo').textContent = h.colab ? 'GPU helper ready on this computer.' : 'GPU helper running, but the Colab CLI is missing: uv tool install google-colab-cli'; const st = await agFetch('/state'); agShow(st); if (st.state === 'starting') agPoll(); }
  catch (e) { AG.ok = false; $('agInfo').innerHTML = /claude\.ai|claudeusercontent/.test(location.host) ? 'The claude.ai preview cannot reach this computer — open your deployed HarvestHawk site to use the GPU.' : (/not allowed/.test(e.message) ? e.message + '. ' : 'GPU helper not found. ') + AG_HELP; }
  agUI();
}
function agShow(st) { AG.state = st.state; AG.session = !!st.session; if (st.key) { RG.key = st.key; $('rgKey').value = st.key; } if (st.msg) status('rgInfo', st.msg); agUI(); }
function agUI() { $('agStart').disabled = !AG.ok || AG.state === 'starting' || (AG.state === 'up' && RG.ok); $('agStart').textContent = (AG.state === 'up' && !RG.ok) || (AG.state === 'off' && AG.session) ? 'Reconnect' : 'Start Colab GPU'; $('agStop').disabled = !AG.ok || AG.state === 'starting' || (AG.state === 'off' && !AG.session && !RG.ok); }
async function agStart() {
  try { await agFetch('/up', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ gpu: $('agGpu').value }) }); AG.state = 'starting'; agUI(); agPoll(); }
  catch (e) { status('rgInfo', 'Could not start: ' + e.message); }
}
async function agPoll() {
  if (AG.polling) return; AG.polling = true; const t0 = Date.now();
  while (AG.polling) {
    await sleep(3000); let st; try { st = await agFetch('/state'); } catch (e) { status('rgInfo', 'Lost the GPU helper: ' + e.message); break; }
    if (st.state === 'starting') { status('rgInfo', `${st.msg} (${Math.round((Date.now() - t0) / 1000)} s)`); continue; }
    agShow(st);
    if (st.state === 'up' && st.url) { $('rgUrl').value = st.url; for (let k = 0; k < 30 && !RG.ok && AG.state === 'up'; k++) { await rgConnect(); if (!RG.ok && AG.state === 'up') { status('rgInfo', `Waiting for the tunnel to come online… (${k + 1}/30)`); await sleep(4000); } }
    if (!RG.ok && AG.state === 'up') status('rgInfo', AG.relay ? 'The GPU is running but its tunnel does not answer (directly or through the helper). Click Reconnect in a minute; if it persists, Release and Start again.' : 'The GPU is running but this computer cannot reach its tunnel. Update the helper (git pull in the HarvestHawk folder, then python3 tools/hh_gpu.py install) — it then relays around this — and click Reconnect.'); }
    break;
  }
  AG.polling = false; agUI();
}
async function agStop() {
  if (RG.polling && !confirm('Training is running on the GPU. Release it anyway? The model will be lost.')) return;
  status('rgInfo', 'Releasing the GPU…'); $('agStop').disabled = true; AG.polling = false;
  const ctl = new AbortController(); const t = setTimeout(() => ctl.abort(), 60000);
  try { const r = await fetch(AGENT + '/down', { method: 'POST', signal: ctl.signal }); const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.error || 'HTTP ' + r.status);
    RG.ok = false; RG.polling = false; AG.state = 'off'; AG.session = false; status('rgInfo', j.msg || 'GPU released — no more Colab compute used.');
  } catch (e) { status('rgInfo', 'Release failed: ' + e.message + ' — stop it in Colab: colab.research.google.com → Runtime → Manage sessions.'); }
  finally { clearTimeout(t); rgUI(); agUI(); }
}
function rgUI() { const sn = $('trSnap'); if (sn) sn.disabled = !RG.polling; $('rgTrain').disabled = !RG.ok || S_.busy; $('rgStop').disabled = !RG.ok || !RG.polling; $('rgLock').textContent = RG.ok ? '🔓' : '🔒'; if (AG) agUI(); }
async function rgConnect() {
  RG.url = $('rgUrl').value.trim().replace(/\/+$/, ''); RG.key = $('rgKey').value; RG.ok = false; RG.via = false; rgUI();
  if (!/^(https:\/\/|http:\/\/(localhost|127\.0\.0\.1)[:/])/.test(RG.url + '/')) { status('rgInfo', 'Paste the https://….trycloudflare.com address printed by the Colab notebook.'); return; }
  if (!RG.key) { status('rgInfo', 'No access key — start the GPU with Start Colab GPU, or open the link the Colab notebook prints.'); return; }
  status('rgInfo', 'Connecting…');
  try { const j = await (await rgFetch('/ping')).json(); RG.ok = true; try { localStorage.setItem('hh_rg_url', RG.url); } catch { }
    status('rgInfo', `Connected${RG.via ? ' (through the helper)' : ''}: ${j.name}${j.memory_gb ? ` (${j.memory_gb} GB)` : ''} · PyTorch ${j.torch}${j.device === 'cpu' ? ' — no GPU on this runtime: in Colab choose Runtime → Change runtime type → GPU' : ''}${j.state === 'running' ? ' · a job is running, following it' : ''}`);
    if (j.state === 'running' && !RG.polling) rgPoll();
    rgHeadsInfo();
  } catch (e) { status('rgInfo', 'Not connected: ' + e.message); }
  rgUI();
}
// The GPU fetches the published head model from this site by itself; if it could not (network, Cloudflare), the
// browser fetches it from its own site and uploads it — same file, no user action.
async function rgEnsureHeads() {
  let h = await (await rgFetch('/heads/info', {}, 1)).json().catch(() => ({}));
  if (h.available) return h;
  const man = await (await fetch('models/heads.json', { cache: 'no-cache' })).json().catch(() => null);
  if (!man || !man.pt) throw new Error('no head model is published with this site');
  const base = new URL('models/heads.json', location.href), CH = 16 << 20; const buf = new Uint8Array(man.pt.bytes); let o = 0;
  for (const p of man.pt.parts) { status('rgHeads', `Head model for the GPU: getting it from this site ${Math.round(o / 1e6)} / ${Math.round(man.pt.bytes / 1e6)} MB…`); const b = new Uint8Array(await (await fetch(new URL(p, base))).arrayBuffer()); buf.set(b, o); o += b.length; }
  if (o !== man.pt.bytes) throw new Error('incomplete head model download');
  const parts = Math.ceil(o / CH); let last = null;
  for (let i = 0; i < parts; i++) { status('rgHeads', `Head model for the GPU: uploading ${Math.round(Math.min(o, (i + 1) * CH) / 1e6)} / ${Math.round(o / 1e6)} MB…`); last = await rgFetch(`/heads/upload?part=${i}&parts=${parts}&offset=${i * CH}`, { method: 'POST', body: buf.subarray(i * CH, Math.min(o, (i + 1) * CH)) }, 4); }
  h = await last.json(); if (!h.available) throw new Error(h.error || 'the GPU did not accept the head model'); return h;
}
async function rgHeadsInfo() {
  try { const h = await rgEnsureHeads(); status('rgHeads', `Head model on the GPU: ready (${h.classes ? h.classes.join(', ') : 'head'}, ${h.imgsz || 1024} px) — choose “HarvestHawk head model” as the model to fine-tune it.`); }
  catch (e) { status('rgHeads', 'Head model on the GPU: ' + e.message); }
}
async function rgUploadZip(blob) {
  // 16 MB chunks with their byte offset: a retried chunk overwrites instead of duplicating (server truncates to offset)
  const CH = 16 << 20, parts = Math.max(1, Math.ceil(blob.size / CH)); const t0 = performance.now();
  for (let i = 0; i < parts; i++) {
    await rgFetch(`/upload?part=${i}&parts=${parts}&offset=${i * CH}`, { method: 'POST', body: blob.slice(i * CH, (i + 1) * CH) }, 5);
    const done = Math.min(blob.size, (i + 1) * CH) / 1e6, sec = (performance.now() - t0) / 1000;
    status('rgInfo', `Uploading dataset ${done.toFixed(0)} / ${(blob.size / 1e6).toFixed(0)} MB (${(done / sec).toFixed(1)} MB/s, ~${Math.round((blob.size / 1e6 - done) / Math.max(0.01, done / sec) / 60)} min left)…`);
  }
}
// session captures: sent file by file, 6 in parallel, no repacking; the server skips files it already has,
// so retraining on the same captures uploads nothing and an interrupted upload resumes
async function rgUploadSession() {
  const files = []; let h = 2166136261 >>> 0; const mix = (str) => { for (let i = 0; i < str.length; i++) h = Math.imul(h ^ str.charCodeAt(i), 16777619) >>> 0; };
  if (HH.storeReady && HH.storeReady()) await HH.storeReady();
  const lost = [], names = new Set();
  for (const r of HH.dataset.slice()) {
    const P = await HH.recParts(r); if (!P) { lost.push(r); continue; }
    let nm = r.name; for (let k = 2; names.has(nm); k++) nm = `${r.name}_${k}`; names.add(nm);
    const meta = JSON.stringify(r.meta);
    files.push([`images/${nm}.png`, P.rgb], [`instances/${nm}.png`, P.ins], [`meta/${nm}.json`, new Blob([meta], { type: 'application/json' })]);
    mix(nm + ':' + P.rgb.size + ':' + P.ins.size);
  }
  if (lost.length) HH.dropLost(lost); if (!files.length) throw new Error('no captures with their files in browser storage — fly a survey again');
  const id = h.toString(16) + '-' + files.length;
  status('rgInfo', 'Checking which captures the GPU already has…');
  const { missing } = await (await rgFetch('/ds/begin', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ id, files: files.map(f => f[0]) }) }, 3)).json();
  const need = new Set(missing); const todo = files.filter(f => need.has(f[0])); if (!todo.length) { status('rgInfo', 'The GPU already has this dataset — skipping upload.'); return; }
  const total = todo.reduce((a, f) => a + f[1].size, 0); let sent = 0, k = 0; const t0 = performance.now();
  const worker = async () => {
    while (k < todo.length) {
      const [path, blob] = todo[k++];
      for (let tries = 0; ; tries++) {
        try { await rgFetch(`/ds/file?id=${id}&path=${encodeURIComponent(path)}`, { method: 'POST', body: blob }, 2); break; }
        catch (e) { if (tries >= 4) throw e; await sleep(2000 * (tries + 1)); }
      }
      sent += blob.size; const sec = (performance.now() - t0) / 1000, rate = sent / 1e6 / sec;
      status('rgInfo', `Uploading captures ${(sent / 1e6).toFixed(0)} / ${(total / 1e6).toFixed(0)} MB (${rate.toFixed(1)} MB/s, ~${Math.max(0, Math.round((total - sent) / 1e6 / Math.max(0.01, rate) / 60))} min left)${missing.length < files.length ? ' · resuming' : ''}…`);
    }
  };
  await Promise.all(Array.from({ length: 6 }, worker));
  await rgFetch('/ds/done', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' }, 3);
}
async function rgTrain() {
  if (!RG.ok || S_.busy) return;
  const zipF = S_.zipFile; if (!zipF && !HH.dataset.length) { status('rgInfo', 'Load training data first (step 1): a dataset .zip or this session’s captures.'); return; }
  S_.busy = true; setBusyUI(true); rgUI(); let source = 'zip'; RG.prevEpoch = 0; $('trPrev').innerHTML = '';
  try {
    // check the server is still there before uploading (Colab runtimes stop when idle; tunnels get new addresses)
    status('rgInfo', 'Checking the GPU server…'); const pj = await (await rgFetch('/ping', {}, 2)).json();
    if (pj.state === 'running') { status('rgInfo', 'A training job is already running on the GPU — following it.'); S_.busy = false; rgPoll(); return; }
    if (T.model === 'heads') await rgEnsureHeads().catch(e => { throw new Error('could not put the head model on the GPU: ' + e.message); });
    if (!zipF && !HH.dataset.reduce((n, r) => n + (r.nAnn ?? (r.anns ? r.anns.length : 0)), 0)) throw new Error('the training images contain no labelled ears (dates before heading?) — run Analyse & match again, or fly the campaign at a later stage');
    if (zipF) await rgUploadZip(zipF); else { await rgUploadSession(); source = 'files'; }
    const settings = { source, model: isYolo() ? 'yolo' : T.model, size: T.yoloSize, init: T.model === 'heads' ? 'heads' : '', width: T.width, epochs: T.epochs, steps: Math.max(T.maxSteps, 300), batch: isYolo() ? Math.max(T.batch, 8) : Math.max(T.batch, 16), crop: T.crop, lr: T.lr, aug: T.aug, scale_jit: T.scaleJit, ear_bias: T.earBias, val: T.valFrac, label: S_.cls, seed: T.seed, scale: isYolo() ? (T.yoloScale || 0) : T.autoScale ? 0 : T.scale };
    try { await rgFetch('/train', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ settings }) }, 2); }
    catch (e) { if (!/already training/.test(e.message)) throw e; } // a retried start whose first reply was lost
    S_.hist = []; drawTrainChart(); RG.logLen = 0; RG.prevEpoch = 0; $('trPrev').innerHTML = ''; status('rgInfo', 'Training on the remote GPU…'); rgPoll();
  } catch (e) { if (!e.status) RG.ok = false; status('rgInfo', 'Remote training failed: ' + e.message); S_.busy = false; setBusyUI(false); rgUI(); }
}
// after a run finished or was stopped: use the model of that run (YOLO stays on the GPU — settings only —
// and is copied to this browser in the background; a U-Net is downloaded and loaded)
const newest = (ms) => ms.reduce((a, m) => !a || (m.created || 0) > (a.created || 0) ? m : a, null);
async function rgAfterRun() {
  try {
    const L = await (await rgFetch('/models', {}, 2)).json(); const kind = isYolo() ? 'yolo' : 'unet'; const best = newest((L.models || []).filter(m => m.kind === kind));   // the run that just ended
    if (!best) { status('rgInfo', 'The run ended without a model to keep.'); return; }
    if (kind === 'yolo') { await rgUseYolo(false, best.id); status('rgInfo', `Finished — YOLO model (mask mAP50 ${pct(best.score)}) is ready on the GPU; copying it to this browser…`);
      rgDownload('/model?id=' + best.id, 'Copying the model to this browser', 'rgInfo').then(b => { S_.yoloBlob = b; keepModel(b, { kind: 'yolo', label: 'YOLO (GPU, mAP50 ' + pct(best.score) + ')' });
        JSZip.loadAsync(b).then(z => z.file('best.onnx') ? z.file('best.onnx').async('uint8array') : null).then(x => { if (x) { S_.yoloOnnx = x; S_.yoloLocal = null; } }); status('rgInfo', `Finished — the model is ready on the GPU and kept in this browser (it also runs here without the GPU).`); }).catch(e => status('rgInfo', 'Finished — model ready on the GPU (copy to this browser failed: ' + e.message + '; use Download model).'));
    } else { const b = await rgDownload('/model?id=' + best.id, 'Downloading the model', 'rgInfo'); await loadModel(new File([b], 'harvesthawk_model_torch.zip')); status('rgInfo', `Finished — model loaded (IoU ${pct(best.score)}) and kept in this browser.`); }
  } catch (e) { status('rgInfo', 'Finished, but the model could not be fetched: ' + e.message + ' — Test will retry.'); }
}
async function rgPoll() {
  RG.polling = true; S_.busy = true; setBusyUI(true); rgUI(); let errs = 0;
  while (RG.polling) {
    await sleep(3000);
    try {
      const j = await (await rgFetch('/status?since=' + RG.logLen, { signal: AbortSignal.timeout(20000) })).json(); errs = 0;
      RG.logLen = j.logLen; const last = j.log.at(-1); if (last) status('trStatus', 'Remote GPU · ' + last.slice(9));
      const nh = j.hist.filter(h => h.epoch <= h.epochs); const grew = nh.length !== S_.hist.length; S_.hist = nh.map(h => ({ loss: h.loss, iou: h.iou, F1: h.F1, PQ: h.PQ })); drawTrainChart(); if (grew || !RG.prevEpoch) rgPreview();
      if (j.state === 'done') { RG.polling = false; S_.busy = false; await rgAfterRun(); break; }
      if (j.state === 'error' || j.state === 'idle') { status('rgInfo', j.state === 'error' ? 'Remote training failed: ' + j.error : 'The server has no running job.'); break; }
    } catch (e) {
      // training keeps running on Colab; the tunnel may have been replaced — ask the helper for the current address and keep trying for 15 min
      errs++; let moved = false;
      if (AG.ok) { try { const st = await agFetch('/state'); if (st.state === 'up' && st.url && st.url !== RG.url) { RG.url = st.url; $('rgUrl').value = st.url; try { localStorage.setItem('hh_rg_url', RG.url); } catch { } moved = true; } else if (st.state === 'off') { status('rgInfo', 'The Colab runtime ended: ' + (st.msg || '') + ' Start the GPU again and retrain (the run was lost with the runtime).'); break; } } catch { } }
      status('rgInfo', moved ? 'Tunnel replaced — reconnected to the running job…' : `Connection to the GPU interrupted — retrying (${Math.round(errs * 3 / 60 * 10) / 10} min); training continues on Colab…`);
      if (moved) errs = 0;
      if (errs * 3 > 900) { status('rgInfo', 'Lost the GPU server for 15 minutes: ' + e.message + ' — click Start Colab GPU to reconnect; a finished model can still be downloaded.'); break; }
    }
  }
  RG.polling = false; S_.busy = false; setBusyUI(false); rgUI();
}
// ---------------- model choice, automatic test settings
// 'heads' = HarvestHawk's pretrained head model (YOLO11m-seg on real wheat heads): used as is in this browser, or
// fine-tuned on the remote GPU (YOLO training with the head model as start weights)
function isYolo() { return T.model === 'yolo' || T.model === 'heads'; }
function modelUI() {
  const y = isYolo(); $('trYoloRow').hidden = T.model !== 'yolo'; document.querySelectorAll('.unet-only').forEach(el => el.hidden = y); $('trRun').disabled = y || S_.busy;
  $('trModelNote').textContent = T.model === 'heads' ? 'Pretrained on real wheat heads: use it as is (Test, step 4 — runs in this browser, no training needed), or fine-tune it on your simulated data with Train on remote GPU.' : y ? 'YOLO26-seg (Ultralytics, COCO-pretrained, fine-tuned here) trains and tests on the remote GPU. Images are scaled so the median ear is about 32 px. Licence: AGPL-3.0.' : 'Small U-Net (≈0.1 M parameters) for CPUs and edge devices; trains here or on the remote GPU and tests in this browser.';
  const ky = (S_.cfg || {}).kind === 'yolo';
  $('thrFgLbl').textContent = ky ? 'Confidence threshold' : 'Ear threshold'; $('thrBRow').hidden = ky;
  $('lgB').textContent = y ? 'Mask mAP50' : 'Pixel IoU'; $('lgY').textContent = y ? 'Mask mAP50-95' : 'Panoptic quality'; $('lgG').hidden = y;
}
// Testing reuses the training pipeline: the model's own scale and thresholds always apply.
// The only thing that can differ is the ground resolution of the real images.
function applyModelSettings() {
  const c = S_.cfg || {}; if (!S_.hasModel) { testAutoNote(); return; }
  if (c.kind === 'yolo') { T.thrFg = c.conf ?? 0.25; T.minArea = c.minArea ?? 4; }
  else if (c.thrFg != null) { T.thrFg = c.thrFg; T.thrB = c.thrB; T.minArea = c.minArea; }
  syncInputs(); testAutoNote();
}
// ground resolution of one test image: DJI metadata (altitude + camera) → else the training flight plan
async function testGsd(file, cfg) { // -> { gsd: ground mm/px, alt?, canopy?: ear-plane mm/px, src }
  // always automatic, and the same order and altitude convention as the Simulator's matching, so a photo is seen at
  // the ear-plane resolution the training data was made for: metadata → value decided when matching → training plan
  // same order as the Simulator's matching: metadata → value decided when matching (entered or estimated) → training plan
  let md = null; try { const bm = await createImageBitmap(file); md = await HH.imageMeta(file, bm.width, bm.height); bm.close(); } catch { }
  if (md && md.gsd) return { gsd: md.gsd, alt: md.alt, src: md.src };
  const m = HH.REAL_GSD.get(file.name); if (m) return { gsd: m.gsd, alt: m.alt, canopy: m.canopy, src: 'as matched in Simulator — ' + m.src.split(' (')[0] };
  if (HH.view.realGsd) return { gsd: HH.view.realGsd, alt: HH.view.realAlt, src: `your matched images (${HH.view.realGsdSrc})` };
  if (cfg.trainGsdMM) return cfg.gsdKind === 'canopy' ? { gsd: cfg.trainGsdMM / (cfg.canopyRatio || 1), canopy: cfg.trainGsdMM, src: 'training flight plan' } : { gsd: cfg.trainGsdMM, src: 'training flight plan' };
  return { gsd: T.testGsd, src: 'default' };
}
// resolution in the model's terms: at the ears (canopy height) for models trained on ear-plane resolution
function modelGsd(g, cfg) {
  if (cfg.gsdKind !== 'canopy') return g.gsd; if (g.canopy > 0) return g.canopy;
  const h = HH.view.realCanopyH ?? cfg.canopyH; if (g.alt > 0 && h != null) return g.gsd * Math.max(0.05, g.alt - h) / g.alt;
  return g.gsd * (cfg.canopyRatio || 1);
}
function testAutoNote() {
  const c = S_.cfg || {}, el = $('teAuto'); if (!el) return;
  if (!S_.hasModel) { el.textContent = 'Train or load a model first — its scale and thresholds are applied here automatically.'; return; }
  const plan = c.trainGsdMM ? `${c.trainGsdMM.toFixed(2)} mm/px` : 'unknown';
  el.textContent = `Ground resolution per image, automatically: from the photo’s metadata, else as found for it in Simulator → Match my real images${HH.view.realGsd ? ` (${HH.view.realGsd.toFixed(2)} mm/px ground, ${HH.view.realGsdSrc})` : ''}, else the training flight plan (${plan}). Each photo is then scaled to the model's ear-plane resolution (model scale ×${(c.inputScale || 1).toFixed(2)}), exactly as in training.`;
}
// ---------------- automatic pipeline: match → matched training data → train → segment, every setting chosen from the data
const AUTO = { busy: false, stop: false, now: null, done: new Set() };
const AUTO_ORDER = ['gpu', 'match', 'data', 'train', 'seg'];
function autoStep(k) { if (AUTO.now) AUTO.done.add(AUTO.now); AUTO.now = k; autoStepsUI(); }
function autoStepsUI() { document.querySelectorAll('#autoSteps li').forEach(li => { li.className = AUTO.done.has(li.dataset.k) ? 'done' : li.dataset.k === AUTO.now && AUTO.busy ? 'now' : ''; }); }
function autoSay(t) { status('autoStatus', t); const m = $('mStatus'); if (m) m.textContent = t; }
function autoUI() { $('autoGo').disabled = AUTO.busy; $('autoStop').disabled = !AUTO.busy; const ma = $('mAuto'); if (ma) ma.disabled = AUTO.busy || !HH.realImgs.length; HH.autoBusy = AUTO.busy; autoStepsUI(); }
function autoCheck() { if (AUTO.stop) throw new Error('stopped'); }
const labelOf = (crop) => /barley/.test(crop) ? 'barley' : /rye/.test(crop) ? 'rye' : /triticale/.test(crop) ? 'triticale' : 'wheat';
// Settings from the data and the hardware. The training images are already at the photos' ear-plane resolution, so
// scale jitter stays small (larger when that resolution was only estimated from the images, ±25 %).
async function autoConfig(nImages) {
  const lbl = labelOf(HH.view.matchCrop || ''); S_.cls = lbl; $('trClass').value = lbl;
  const est = HH.view.realGsdSrc === 'estimated';
  Object.assign(T, { valFrac: nImages >= 1000 ? 0.1 : 0.15, aug: 0.5, scaleJit: est ? 0.35 : 0.2, autoScale: true, seed: 1 });
  let mem = 0, gname = '';
  if (RG.ok) { try { const pj = await (await rgFetch('/ping', { signal: AbortSignal.timeout(20000) }, 1)).json(); mem = pj.memory_gb || 0; gname = pj.name || 'GPU'; } catch { } }
  let note;
  if (RG.ok && mem > 0) {
    // YOLO26-L on 20 GB+ cards (L4, A100, H100), Medium on a 16 GB T4; batch halves itself if the GPU runs out of memory
    T.model = 'yolo'; T.yoloSize = mem >= 20 ? 'l' : 'm'; T.batch = mem >= 70 ? 32 : mem >= 38 ? 24 : mem >= 20 ? 16 : 8;
    // simulated validation mAP plateaus within a few epochs; long runs outlive Colab sessions (≈9 min/epoch seen for YOLO-L)
    T.epochs = nImages <= 1500 ? 40 : nImages <= 3000 ? 30 : 20;
    note = `Chosen automatically: YOLO26-${T.yoloSize.toUpperCase()} on ${gname} (${mem} GB) · ${nImages.toLocaleString()} images · ${T.epochs} epochs · batch ${T.batch} · validation ${Math.round(T.valFrac * 100)} % · scale jitter ±${Math.round(T.scaleJit * 100)} % · class ${lbl}.`;
  } else {
    Object.assign(T, { model: 'unet', epochs: 30, batch: 8, arch: 'conv', width: 16, crop: 256, maxSteps: 150, lr: 0.002, earBias: 0.7, backend: 'auto' });
    note = `Chosen automatically: Lite U-Net in this browser (no GPU connected) · up to ${BROWSER_MAX} images · ${T.epochs} epochs · class ${lbl}. Connect a Colab GPU for YOLO26-L, which gives much cleaner masks.`;
  }
  const fr = $('trFresh'); if (fr) fr.checked = true;
  syncInputs(); modelUI(); $('autoCfgNote').textContent = note; return note;
}
async function autoRun() {
  if (AUTO.busy) return;
  const imgs = HH.realImgs;
  if (!imgs.length) { HH.setTab('sim'); autoSay('Upload the photos you want segmented under Match my real images first.'); return; }
  AUTO.busy = true; AUTO.stop = false; AUTO.now = null; AUTO.done.clear(); autoUI();
  let mirror = null; const cfg0 = S_.cfg;
  try {
    // 1. the Colab GPU takes a few minutes to start: start it first, it gets ready while the data is generated
    autoStep('gpu');
    if (RG.ok) autoSay('Remote GPU connected.');
    else if (AG.ok) { autoSay('Starting the Colab GPU in the background…'); await agStart(); }
    else autoSay('No GPU helper on this computer — training will run in this browser.');
    // 2. match (skipped when these photos and crop were already matched)
    autoStep('match'); autoCheck();
    const sig = imgs.map(r => r.name).join('|') + '|' + HH.view.matchCrop;
    if (HH.view.matchSig !== sig) { autoSay('Matching the simulation to your photos…'); HH.setTab('sim'); await HH.runMatch(); if (HH.view.matchSig !== sig) throw new Error('matching did not finish: ' + ($('mStatus').textContent || 'see Match my real images')); }
    // 3. training data for exactly this match; captures from an earlier match would mix in the wrong conditions
    autoStep('data'); autoCheck();
    // match just run (or run earlier in this session): its start-fresh / add-to-existing choice stands; otherwise ask now
    let choice = HH.view.dataChoice && HH.view.dataChoice.sig === sig ? HH.view.dataChoice.mode : null;
    if (!choice && HH.dataset.length) { choice = await HH.askDataMode(sig); if (!choice) throw new Error('cancelled'); HH.view.dataChoice = { sig, mode: choice }; if (choice === 'fresh') await HH.clearDataset(); }
    const enough = HH.dataset.length >= 0.8 * Math.min(HH.view.campTarget, HH.matchedPlan().total);
    const dc = HH.view.dataChoice;
    if (HH.view.dataSig === sig && enough && !(dc && dc.mode === 'append' && !dc.used)) autoSay(`Reusing the ${HH.dataset.length.toLocaleString()} training images already generated for these photos.`);
    else {
      HH.view.fast = true; const df = $('dFast'); if (df) df.checked = true; HH.setTab('sim');
      const plan = HH.matchedPlan(); autoSay(`Generating ≈ ${plan.total.toLocaleString()} matched training images…`);
      mirror = setInterval(() => { const t = ($('misProg') || {}).textContent; if (t && !AUTO.stop) autoSay('Generating matched training images · ' + t); }, 700);
      await HH.runMatchedCampaign(); clearInterval(mirror); mirror = null; autoCheck();
      if (!HH.dataset.length) throw new Error('no training images were generated');
      HH.view.dataSig = sig; if (HH.view.dataChoice) HH.view.dataChoice.used = true;
    }
    // 4. train with settings chosen from the data and the hardware
    autoStep('train'); HH.setTab('train');
    for (let k = 0; !RG.ok && AG.ok && (AG.state === 'starting' || AG.polling) && k < 300; k++) { autoCheck(); autoSay('Waiting for the Colab GPU to come online…'); await sleep(3000); }
    const n = HH.dataset.length; autoSay(await autoConfig(n));
    mirror = setInterval(() => { const t = $('trStatus').textContent; if (t && !AUTO.stop) autoSay('Training · ' + t); }, 1000);
    if (isYolo()) {
      S_.zipFile = null; await rgTrain(); await sleep(500);
      while (RG.polling || S_.busy) { if (AUTO.stop) { try { await rgFetch('/stop', { method: 'POST' }); } catch { } } await sleep(2000); }
      for (let k = 0; k < 30 && S_.cfg === cfg0; k++) await sleep(1000);   // rgAfterRun loads the model's settings
      if (S_.cfg === cfg0 || !S_.hasModel) throw new Error('remote training ended without a model: ' + ($('rgInfo').textContent || ''));
    } else {
      autoSay('Loading the training images into this browser…'); S_.samples = await loadSessionData(); S_.zipFile = null; splitData(); autoCheck();
      await train(); await sleep(300);
      while (S_.busy) { if (AUTO.stop && worker) worker.postMessage({ cmd: 'stop' }); await sleep(1000); }
      if (!S_.hasModel) throw new Error('training ended without a model: ' + ($('trStatus').textContent || ''));
    }
    clearInterval(mirror); mirror = null; autoCheck();
    // 5. segment the matched photos with the new model
    autoStep('seg'); autoSay('Segmenting your photos…');
    testFiles.imgs = await Promise.all(imgs.map(async r => { const b = await (await fetch(r.url)).blob(); return new File([b], r.name, { type: b.type || 'image/jpeg' }); }));
    status('teCount', `${testFiles.imgs.length} image(s) · ${testFiles.masks.size} mask(s)`); setBusyUI(S_.busy);
    await runTest();
    if (!S_.tests.length) throw new Error($('teStatus').textContent || 'segmentation failed');
    AUTO.done.add('seg'); AUTO.now = null;
    const tot = S_.tests.reduce((a, t) => a + t.n, 0);
    autoSay(`Done: ${tot.toLocaleString()} ears segmented in ${S_.tests.length} photo${S_.tests.length > 1 ? 's' : ''}. Check the overlays in step 4, then Download masks (.zip).`);
    $('teGallery').scrollIntoView({ behavior: 'smooth', block: 'start' });
  } catch (e) { console.error(e); autoSay(AUTO.stop ? 'Auto-segment stopped.' : 'Auto-segment stopped: ' + e.message); }
  finally { if (mirror) clearInterval(mirror); AUTO.busy = false; AUTO.stop = false; autoUI(); }
}
function autoStopRun() { if (!AUTO.busy) return; AUTO.stop = true; if (HH.D) HH.D.abort = true; if (!isYolo() && S_.busy && worker) worker.postMessage({ cmd: 'stop' }); autoSay('Stopping…'); }
function bind() {
  for (const [id, key] of BIND) { const el = $(id); if (!el) continue; const out = el.parentElement.querySelector('output'); if (el.type === 'checkbox') el.checked = !!T[key]; else el.value = T[key]; const upd = () => { const v = el.type === 'checkbox' ? el.checked : el.tagName === 'SELECT' ? el.value : +el.value; T[key] = v; if (out) out.textContent = FMT[key](v); }; upd(); el.addEventListener(el.tagName === 'SELECT' || el.type === 'checkbox' ? 'change' : 'input', upd); }
  $('trBackend').addEventListener('change', async () => { if (!worker || S_.busy) return; worker.postMessage({ cmd: 'backend', url: TF_URL, gpuUrl: GPU_URL, backend: T.backend }); });
  const lab = $('trClass'); for (const [k, l] of Object.entries(HH.LABELS)) { const o = document.createElement('option'); o.value = k; o.textContent = l.name.charAt(0).toUpperCase() + l.name.slice(1); lab.appendChild(o); } lab.onchange = () => { S_.cls = lab.value; };
  $('dataSession').onclick = async () => { try { S_.samples = await loadSessionData(); S_.zipFile = null; splitData(); } catch (e) { status('dataStatus', e.message); } };
  $('dataZip').onchange = async (e) => { const f = e.target.files[0]; e.target.value = ''; if (!f) return; try { S_.samples = await loadZipData(f); S_.zipFile = f; splitData(); } catch (err) { status('dataStatus', 'Could not read zip: ' + err.message); } };
  $('trRun').onclick = train; $('trStop').onclick = () => { if (worker) worker.postMessage({ cmd: 'stop' }); status('trStatus', 'Stopping after the current step…'); };
  $('teImgs').onchange = (e) => { for (const f of [...e.target.files].filter(f => f.type.startsWith('image/'))) { const k = testFiles.imgs.findIndex(g => g.name === f.name); if (k >= 0) testFiles.imgs[k] = f; else testFiles.imgs.push(f); } e.target.value = ''; setBusyUI(S_.busy); status('teCount', `${testFiles.imgs.length} image(s) · ${testFiles.masks.size} mask(s)`); };
  $('teMasks').onchange = (e) => { for (const f of e.target.files) testFiles.masks.set(baseName(f.name), f); e.target.value = ''; status('teCount', `${testFiles.imgs.length} image(s) · ${testFiles.masks.size} mask(s)`); };
  $('teClear').onclick = () => { testFiles.imgs = []; testFiles.masks.clear(); setBusyUI(S_.busy); $('teGallery').innerHTML = ''; $('teTable').innerHTML = ''; status('teCount', 'No test images'); };
  const hg = /[#&]gpu=(https:\/\/[a-z0-9.-]+\.trycloudflare\.com)/i.exec('#' + (window.__hhGpu || '') + location.hash); // from tools/hh_gpu.py --site
  const hk = /[#&]key=([A-Za-z0-9_-]{16,})/.exec('#' + (window.__hhGpu || '') + location.hash);
  if (hg) { RG.url = hg[1]; try { localStorage.setItem('hh_rg_url', RG.url); } catch { }
    if (hk) { RG.key = hk[1]; setTimeout(() => { $('rgUrl').value = RG.url; $('rgKey').value = RG.key; rgConnect(); try { history.replaceState(null, '', location.pathname + '#train'); } catch { } }, 300); }   // link from the notebook / hh_gpu.py: connect by itself
    else status('rgInfo', 'GPU address received — enter its access key under Connect manually.'); }
  $('rgUrl').value = RG.url; $('rgConnect').onclick = rgConnect; $('rgKey').onkeydown = (e) => { if (e.key === 'Enter') (AG.ok ? agStart() : rgConnect()); };
  $('rgGuide').onclick = (e) => { e.preventDefault(); HH.setTab('docs'); setTimeout(() => { const d = document.getElementById('doc-gpu'); if (d) d.scrollIntoView({ block: 'start' }); }, 80); };
  $('agStart').onclick = agStart; $('agStop').onclick = agStop; agCheck();
  $('rgTrain').onclick = rgTrain; $('trSnap').onclick = rgSnapshot; $('rgStop').onclick = async () => { try { await rgFetch('/stop', { method: 'POST' }); status('rgInfo', 'Stopping after the current step — the best weights so far will be downloaded…'); } catch (e) { status('rgInfo', e.message); } };
  rgUI();
  HH.rgFetch = rgFetch; HH.rgReady = () => RG.ok;
  HH.gpuLikely = () => RG.ok || AG.ok; HH.autoRun = autoRun; $('autoGo').onclick = autoRun; $('autoStop').onclick = autoStopRun; autoUI();
  $('dataReal').onclick = addRealPseudo; setInterval(() => { const ok = !!(HH.heads && HH.heads.ready()); $('dataReal').disabled = !ok || S_.busy; }, 1500);
  $('trModel').addEventListener('change', () => { if (isYolo() && T.epochs < 40) { T.epochs = 60; syncInputs(); } modelUI(); });
  $('thrReset').onclick = (e) => { e.preventDefault(); applyModelSettings(); };
  modelUI(); testAutoNote();
  $('teRun').onclick = runTest; $('teSave').onclick = savePredictions; $('mdSave').onclick = saveModel; $('mdBench').onclick = benchmark;
  $('mdLoad').onchange = async (e) => { const f = e.target.files[0]; e.target.value = ''; if (f) { try { await loadModel(f); } catch (err) { status('modelInfo', 'Could not load model: ' + err.message); } } };
  new ResizeObserver(drawTrainChart).observe($('trChart')); drawTrainChart(); setBusyUI(false);
  HH.onTab = (t) => { if (t === 'train') { ensureTF().catch(e => status('trStatus', e.message)); if (HH.dataset.length && !S_.samples.length) status('dataStatus', `${HH.dataset.length} images captured in this session — click “Use this session's captures”.`); } };
}
bind();
window.__train = { T, S_, train, runTest, loadSessionData, splitData, ensureTF, call: (m, t) => call(m, t) };
