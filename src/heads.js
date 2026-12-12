// ================================================================ your head-segmentation model in the browser
// A YOLO-seg ONNX export (tools/export_head_model.py, or "Get from remote GPU") runs with ONNX Runtime Web (WebGPU,
// else WebAssembly) on the uploaded field photos. Every head it finds is measured at the ear plane (length, width,
// shape, colour, texture, density); the same measurements are taken on the simulator's own ear masks in renders at the
// same resolution, and the simulator is adjusted until both agree. Real head crops become a texture atlas that the
// simulated heads are painted with. Loaded once, the model is kept in this browser (origin-private file system).
const ORT_URL = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
const HEADM = { session: null, imgsz: 1024, nc: 1, names: ['head'], name: null, ep: null, mb: 0, inName: null };
function loadScript(src) { return new Promise((res, rej) => { const s = document.createElement('script'); s.src = src; s.onload = res; s.onerror = () => rej(new Error('could not load ' + src)); document.head.appendChild(s); }); }
async function ensureOrt() { if (!window.ort) { await loadScript(ORT_URL + 'ort.webgpu.min.js'); window.ort.env.wasm.wasmPaths = ORT_URL; window.ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1; } return window.ort; }
function onnxMeta(bytes) { // Ultralytics writes imgsz / names into metadata_props (end of the file)
  const tail = new TextDecoder('latin1').decode(bytes.subarray(Math.max(0, bytes.length - 262144))); const out = {};
  const im = /imgsz[\s\S]{1,6}\[(\d+),\s*(\d+)\]/.exec(tail); if (im) out.imgsz = +im[1];
  const nm = /names[\s\S]{1,6}(\{[^}]{0,4000}\})/.exec(tail); if (nm) { const v = [...nm[1].matchAll(/\d+:\s*'([^']*)'/g)].map(m => m[1]); if (v.length) out.names = v; }
  return out;
}
async function headStore(op, bytes) { // origin-private file system: survives reloads, never leaves the computer
  try { const root = await navigator.storage.getDirectory();
    if (op === 'src') { if (bytes === undefined) { try { return await (await (await root.getFileHandle('hh_heads.src')).getFile()).text(); } catch { return ''; } } const fh = await root.getFileHandle('hh_heads.src', { create: true }); const w = await fh.createWritable(); await w.write(bytes); await w.close(); return true; }
    if (op === 'get') { const fh = await root.getFileHandle('hh_heads.onnx'); return new Uint8Array(await (await fh.getFile()).arrayBuffer()); }
    if (op === 'put') { const fh = await root.getFileHandle('hh_heads.onnx', { create: true }); const w = await fh.createWritable(); await w.write(bytes); await w.close(); return true; }
    if (op === 'del') { await root.removeEntry('hh_heads.onnx'); return true; }
  } catch { return null; }
}
async function loadHeadModel(bytes, name, persist = true, src = 'user') {
  const ort = await ensureOrt(); const meta = onnxMeta(bytes); let session = null, ep = null;
  for (const eps of (navigator.gpu ? [['webgpu'], ['wasm']] : [['wasm']])) { try { session = await ort.InferenceSession.create(bytes, { executionProviders: eps, graphOptimizationLevel: 'all' }); ep = eps[0]; break; } catch (e) { console.warn('head model on', eps[0], 'failed:', e); } }
  if (!session) throw new Error('ONNX Runtime could not open this model');
  if (session.outputNames.length < 2) throw new Error('not a YOLO segmentation export (needs 2 outputs: detections and mask prototypes)');
  Object.assign(HEADM, { session, ep, name, mb: bytes.length / 1e6, imgsz: meta.imgsz || 1024, names: meta.names || ['head'], nc: (meta.names || ['head']).length, inName: session.inputNames[0] });
  HEADM.src = src; if (persist) { await headStore('put', bytes); await headStore('src', src + '|' + name); } headUI(); return HEADM;
}
// a small light in the header: red while the page is still getting ready, green once the scene and the head model are
// loaded (details in its tooltip only)
function readyUI() {
  const d = $('readyDot'); if (!d) return; const scene = !!window.__sceneReady, head = !!HEADM.session;
  const ok = scene && head; d.classList.toggle('ok', ok);
  const t = ok ? 'Ready' : !scene ? 'Loading the simulator…' : HEADM.missing ? 'Head model not available' : /could not/.test(($('mHeadInfo') || {}).textContent || '') ? 'Head model could not be loaded — reload the page' : 'Loading the head model…';
  d.title = t; d.setAttribute('aria-label', t);
}
// any YOLO-seg ONNX (e.g. best.onnx of a YOLO model trained here) as a model object for headsOnImage
async function createSegModel(bytes, imgsz) {
  const ort = await ensureOrt(); const meta = onnxMeta(bytes); let session = null, ep = null;
  for (const eps of (navigator.gpu ? [['webgpu'], ['wasm']] : [['wasm']])) { try { session = await ort.InferenceSession.create(bytes, { executionProviders: eps, graphOptimizationLevel: 'all' }); ep = eps[0]; break; } catch (e) { console.warn('model on', eps[0], 'failed:', e); } }
  if (!session || session.outputNames.length < 2) throw new Error('this ONNX file is not a YOLO segmentation model');
  return { session, ep, imgsz: imgsz || meta.imgsz || 640, inName: session.inputNames[0] };
}
function headUI(msg) {
  const el = $('mHeadInfo'); setTimeout(readyUI, 0); if (!el) return;
  el.textContent = msg || (HEADM.session ? `Head model: ready · ${HEADM.names.join(', ')} · ${HEADM.imgsz} px · ${HEADM.ep === 'webgpu' ? 'runs on your GPU (WebGPU)' : 'runs on the CPU (WebAssembly — slower)'}${HEADM.license || HEADM.credit ? ' · ' + [HEADM.license, HEADM.credit].filter(Boolean).join(' · ') : ''}` : HEADM.missing ? 'Head model: not published with this site yet — matching uses colour and texture statistics only.' : 'Head model: loading…');
}
// ---- inference on one square tile (RGBA, side ≤ imgsz; smaller tiles are padded, never rescaled)
async function headsInTile(rgba, side, conf = 0.3, iouT = 0.6, M = HEADM) {
  const S = M.imgsz, ort = window.ort, x = new Float32Array(3 * S * S).fill(114 / 255);
  for (let y = 0; y < side; y++) for (let xx = 0; xx < side; xx++) { const i = (y * side + xx) * 4, o = y * S + xx; x[o] = rgba[i] / 255; x[S * S + o] = rgba[i + 1] / 255; x[2 * S * S + o] = rgba[i + 2] / 255; }
  const out = await M.session.run({ [M.inName]: new ort.Tensor('float32', x, [1, 3, S, S]) });
  const ts = Object.values(out); const det = ts.find(t => t.dims.length === 3), pro = ts.find(t => t.dims.length === 4);
  const C = det.dims[1], A = det.dims[2], nc = C - 4 - pro.dims[1], D = det.data, P = pro.data, np = pro.dims[1], ph = pro.dims[2], pw = pro.dims[3];
  let cand = [];
  for (let a = 0; a < A; a++) { let sc = 0; for (let c = 0; c < nc; c++) sc = Math.max(sc, D[(4 + c) * A + a]); if (sc < conf) continue;
    const cx = D[a], cy = D[A + a], w = D[2 * A + a], h = D[3 * A + a]; cand.push({ sc, a, x0: cx - w / 2, y0: cy - h / 2, x1: cx + w / 2, y1: cy + h / 2 }); }
  cand.sort((p, q) => q.sc - p.sc); const keep = [];
  const iou = (p, q) => { const ix = Math.max(0, Math.min(p.x1, q.x1) - Math.max(p.x0, q.x0)), iy = Math.max(0, Math.min(p.y1, q.y1) - Math.max(p.y0, q.y0)), I = ix * iy; return I / ((p.x1 - p.x0) * (p.y1 - p.y0) + (q.x1 - q.x0) * (q.y1 - q.y0) - I + 1e-9); };
  for (const c of cand) { if (keep.length >= 800) break; if (keep.every(k => iou(k, c) < iouT)) keep.push(c); }
  // masks: prototype logits inside the box (at 1/4 resolution), bilinearly upsampled to full resolution, > 0
  const sx = pw / S, sy = ph / S, inst = [];
  for (const k of keep) {
    const bx0 = clamp(Math.ceil(k.x0), 0, side - 1), by0 = clamp(Math.ceil(k.y0), 0, side - 1), bx1 = clamp(Math.ceil(k.x1) - 1, 0, side - 1), by1 = clamp(Math.ceil(k.y1) - 1, 0, side - 1); if (bx1 < bx0 || by1 < by0) continue; // pixels with x0 ≤ x < x1, as Ultralytics crops
    const co = new Float32Array(np); for (let j = 0; j < np; j++) co[j] = D[(4 + nc + j) * A + k.a];
    const px0 = Math.max(0, Math.floor(bx0 * sx) - 1), py0 = Math.max(0, Math.floor(by0 * sy) - 1), px1 = Math.min(pw - 1, Math.ceil(bx1 * sx) + 1), py1 = Math.min(ph - 1, Math.ceil(by1 * sy) + 1), lw = px1 - px0 + 1;
    const lg = new Float32Array(lw * (py1 - py0 + 1)); for (let yy = py0; yy <= py1; yy++) for (let xx = px0; xx <= px1; xx++) { let v = 0; const o = yy * pw + xx; for (let j = 0; j < np; j++) v += co[j] * P[j * ph * pw + o]; lg[(yy - py0) * lw + xx - px0] = v; }
    const pix = [];
    for (let yy = by0; yy <= by1; yy++) for (let xx = bx0; xx <= bx1; xx++) { const fx = clamp((xx + 0.5) * sx - 0.5 - px0, 0, lw - 1), fy = clamp((yy + 0.5) * sy - 0.5 - py0, 0, py1 - py0); const ix = Math.floor(fx), iy = Math.floor(fy), ax = fx - ix, ay = fy - iy, ix1 = Math.min(lw - 1, ix + 1), iy1 = Math.min(py1 - py0, iy + 1);
      const v = (1 - ay) * ((1 - ax) * lg[iy * lw + ix] + ax * lg[iy * lw + ix1]) + ay * ((1 - ax) * lg[iy1 * lw + ix] + ax * lg[iy1 * lw + ix1]); if (v > 0) pix.push(yy * side + xx); }
    if (pix.length >= 6) inst.push({ score: k.sc, pix, edge: bx0 <= 1 || by0 <= 1 || bx1 >= side - 2 || by1 >= side - 2 });
  }
  return inst;
}
// ---- per-head measurements (pixel lists in a side×side tile) — identical for real detections and simulator masks
function headStats(pix, side, rgba, gsd) {
  let mx = 0, my = 0; for (const q of pix) { mx += q % side; my += (q / side) | 0; } mx /= pix.length; my /= pix.length;
  let sxx = 0, syy = 0, sxy = 0; for (const q of pix) { const dx = q % side - mx, dy = ((q / side) | 0) - my; sxx += dx * dx; syy += dy * dy; sxy += dx * dy; }
  const th = 0.5 * Math.atan2(2 * sxy, sxx - syy), ux = Math.cos(th), uy = Math.sin(th);
  let lo = Infinity, hi = -Infinity; const across = []; let r = 0, g = 0, b = 0, l1 = 0, l2 = 0;
  for (const q of pix) { const dx = q % side - mx, dy = ((q / side) | 0) - my, a = dx * ux + dy * uy; if (a < lo) lo = a; if (a > hi) hi = a; across.push(Math.abs(-dx * uy + dy * ux));
    const R = rgba[q * 4], G = rgba[q * 4 + 1], B = rgba[q * 4 + 2]; r += R; g += G; b += B; const L = 0.299 * R + 0.587 * G + 0.114 * B; l1 += L; l2 += L * L; }
  const n = pix.length, Lpx = hi - lo + 1, Wpx = n / Lpx; across.sort((p, q) => p - q); const half = across[Math.floor(0.95 * (n - 1))] + 0.5;
  const lm = l1 / n; return { n, cx: mx, cy: my, th, lo, hi, half, L: Lpx * gsd, W: Wpx * gsd, AR: Lpx / Math.max(1, Wpx), area: n * gsd * gsd, rgb: [r / n, g / n, b / n], tex: Math.sqrt(Math.max(0, l2 / n - lm * lm)) / Math.max(1, lm) };
}
const ATLAS = { cols: 8, rows: 16, tw: 128, th: 32 }, srgb2lin = (c) => { c /= 255; return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4); };
// rotate a head to its long axis and resample into one atlas tile; colours stored as linear ratio to the head mean (×0.5)
function headTile(rgba, side, pix, st, out, ox, oy, W) {
  const inM = new Uint8Array(side * side); for (const q of pix) inM[q] = 1; const ux = Math.cos(st.th), uy = Math.sin(st.th), ml = st.rgb.map(srgb2lin);
  for (let j = 0; j < ATLAS.th; j++) for (let i = 0; i < ATLAS.tw; i++) {
    const a = st.lo + (i + 0.5) / ATLAS.tw * (st.hi - st.lo), c = ((j + 0.5) / ATLAS.th - 0.5) * 2 * st.half; const x = st.cx + a * ux - c * uy, y = st.cy + a * uy + c * ux;
    const xi = Math.round(x), yi = Math.round(y), o = ((oy + j) * W + ox + i) * 4; let v = [0.5, 0.5, 0.5];
    if (xi >= 0 && yi >= 0 && xi < side && yi < side && inM[yi * side + xi]) { const q = (yi * side + xi) * 4; v = [0, 1, 2].map(k => clamp(srgb2lin(rgba[q + k]) / Math.max(1e-3, ml[k]) * 0.5, 0, 1)); }
    out[o] = v[0] * 255; out[o + 1] = v[1] * 255; out[o + 2] = v[2] * 255; out[o + 3] = 255;
  }
}
function tilesOf(r, S) { // native-resolution tiles from the middle of a photo (two side by side when it is wide enough)
  const side = Math.min(S, r.w, r.h), sy = Math.round((r.h - side) / 2);
  return r.w >= 2 * side ? [{ sx: Math.round(r.w / 2 - side), sy, side }, { sx: Math.round(r.w / 2), sy, side }] : [{ sx: Math.round((r.w - side) / 2), sy, side }];
}
function median(a) { const v = a.filter(Number.isFinite).sort((p, q) => p - q); return v.length ? v[v.length >> 1] : NaN; }
function summarize(stats, areaM2) {
  const full = stats.filter(s => !s.edge); const mArea = median(full.map(s => s.area)); const ok = full.filter(s => s.area > 0.25 * mArea);
  const all = stats.filter(s => s.area > 0.25 * mArea);
  return { n: all.length, density: all.length / Math.max(1e-6, areaM2), L: median(ok.map(s => s.L)), W: median(ok.map(s => s.W)), AR: median(ok.map(s => s.AR)), tex: median(ok.map(s => s.tex)),
    rgb: [0, 1, 2].map(k => median(ok.map(s => s.rgb[k]))), cover: all.reduce((a, s) => a + s.area, 0) / Math.max(1e-6, areaM2) / 1e6, nSized: ok.length };
}
// real photos -> head statistics + atlas
async function analyseRealHeads(imgs, status) {
  const S = HEADM.imgsz, stats = []; let areaM2 = 0; const crops = []; let t = 0; const todo = imgs.flatMap(r => tilesOf(r, S).map(tl => [r, tl])).slice(0, 16);
  for (const [r, tl] of todo) {
    status(`Head model: photo tile ${++t} / ${todo.length}…`); await wait(0);
    const rgba = patchData(r.img, tl.sx, tl.sy, tl.side); const gsd = r.gsd.canopy; const inst = await headsInTile(rgba, tl.side);
    areaM2 += (tl.side * gsd / 1000) ** 2;
    for (const k of inst) { const st = headStats(k.pix, tl.side, rgba, gsd); st.edge = k.edge; st.score = k.score; stats.push(st); if (!k.edge && k.score > 0.6) crops.push({ st, pix: k.pix, rgba, side: tl.side }); }
  }
  const sum = summarize(stats, areaM2);
  // atlas from the most confident, fully visible heads of typical size
  const good = crops.filter(c => c.st.area > 0.5 * sum.L * sum.W * 0.7 && c.st.AR > 1.6).sort((p, q) => q.st.score - p.st.score).slice(0, ATLAS.cols * ATLAS.rows);
  let atlas = null; if (good.length >= 6) { const W = ATLAS.cols * ATLAS.tw, H = ATLAS.rows * ATLAS.th, d = new Uint8ClampedArray(W * H * 4); good.forEach((c, i) => headTile(c.rgba, c.side, c.pix, c.st, d, (i % ATLAS.cols) * ATLAS.tw, Math.floor(i / ATLAS.cols) * ATLAS.th, W)); atlas = { data: d, W, H, n: good.length }; }
  return { sum, atlas, tiles: todo.length };
}
// simulator: render at the same ear-plane resolution, measure its own ear masks (and what your model finds there)
async function analyseSimHeads(ref, g, canopyGsd, hc, withModel) {
  const gCal = canopyGsd * CAL_ALT / Math.max(0.5, CAL_ALT - hc); const px = clamp(Math.floor(Math.min(ref.Lx, ref.Lz) * 0.95 * 1000 / gCal), 128, HEADM.session ? HEADM.imgsz : 1024);
  const stats = []; let areaM2 = 0, found = 0, gtN = 0, matched = 0, imgs = [];
  for (const k of [0, 1]) {
    gIdx = g; ref.dirty = true; ref.lod = 0; buildPlot(ref); applyLOD(ref, 0, true);
    const cam = calibCamera(ref, gCal, px, k); const restore = hideForCapture(); const c = renderRGB(cam, px, px); const ids = renderMaskPixels(cam, px, px, canopyGsd); restore();
    const rgba = c.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, px, px).data.slice(); imgs.push(rgba); areaM2 += (px * canopyGsd / 1000) ** 2;
    const by = new Map(); for (let q = 0; q < ids.length; q++) { const v = ids[q]; if (!v) continue; let a = by.get(v); if (!a) by.set(v, a = []); a.push(q); }
    const gt = []; for (const pix of by.values()) { if (pix.length < 6) continue; const st = headStats(pix, px, rgba, canopyGsd); let x0 = px, y0 = px, x1 = 0, y1 = 0; for (const q of pix) { const x = q % px, y = (q / px) | 0; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; } st.edge = x0 <= 1 || y0 <= 1 || x1 >= px - 2 || y1 >= px - 2; stats.push(st); gt.push(new Set(pix)); }
    if (withModel && HEADM.session) { // realism check: share of simulated heads your model finds (mask IoU ≥ 0.5)
      const det = await headsInTile(rgba, px); found += det.length; const mA = median(stats.map(s => s.area)) / (canopyGsd * canopyGsd);
      const big = gt.filter(s => s.size > 0.25 * mA); gtN += big.length; const used = new Set();
      for (const s of big) { for (let j = 0; j < det.length; j++) { if (used.has(j)) continue; let I = 0; for (const q of det[j].pix) if (s.has(q)) I++; if (I / (s.size + det[j].pix.length - I) >= 0.5) { used.add(j); matched++; break; } } }
    }
  }
  return { sum: summarize(stats, areaM2), recall: gtN ? matched / gtN : null, precision: found ? matched / found : null, px };
}
// head atlas texture used by the head shader (uniforms in U, see HEAD_FRAG)
function setHeadAtlas(atlas) {
  if (U.uHeadAtlas.value && U.uHeadAtlas.value.isTexture && U.uHeadAtlas.value !== DEFAULT_ATLAS) U.uHeadAtlas.value.dispose();
  if (!atlas) { U.uHeadAtlas.value = DEFAULT_ATLAS; U.uAtlasOn.value = 0; return; }
  const tex = new THREE.DataTexture(atlas.data, atlas.W, atlas.H, THREE.RGBAFormat); tex.colorSpace = THREE.NoColorSpace; tex.flipY = false;
  tex.magFilter = THREE.LinearFilter; tex.minFilter = THREE.LinearMipmapLinearFilter; tex.generateMipmaps = true; tex.anisotropy = 4; tex.needsUpdate = true;
  U.uHeadAtlas.value = tex; U.uAtlasN.value = atlas.n; U.uAtlasGrid.value.set(ATLAS.cols, ATLAS.rows); U.uAtlasOn.value = 1;
}
// HarvestHawk's own head model, published with the site (tools/publish_head_model.py writes /models/heads.json and the
// parts). Downloaded in the background after the page has loaded, kept in this browser, and replaced only when the
// published version changes — never over a model the user loaded themselves.
const HEAD_MANIFEST = 'models/heads.json';
async function autoHeadModel() {
  let man = null; try { const r = await fetch(HEAD_MANIFEST, { cache: 'no-cache' }); if (r.ok) man = await r.json(); } catch { }
  const onnx = man && (man.onnx || (Array.isArray(man.parts) ? man : null));
  if (!onnx || !onnx.parts || !onnx.parts.length) { if (!HEADM.session) { HEADM.missing = true; headUI(); } return; }
  const cur = await headStore('src') || ''; const want = 'site:' + man.version; HEADM.license = man.license || ''; HEADM.credit = man.credit || '';
  if (cur.startsWith(want + '|') && HEADM.session) { headUI(); return; } // this version is already loaded
  try {
    const chunks = []; let got = 0; const total = onnx.bytes || 0; const base = new URL(HEAD_MANIFEST, location.href);
    for (const p of onnx.parts) { const r = await fetch(new URL(p, base)); if (!r.ok) throw new Error(p + ': HTTP ' + r.status); const b = new Uint8Array(await r.arrayBuffer()); chunks.push(b); got += b.length; headUI(`Head model: downloading ${Math.round(got / 1e6)}${total ? ' / ' + Math.round(total / 1e6) : ''} MB (first visit only)…`); }
    const bytes = new Uint8Array(got); let o = 0; for (const c of chunks) { bytes.set(c, o); o += c.length; }
    if (total && bytes.length !== total) throw new Error('incomplete download');
    headUI('Head model: starting…'); await loadHeadModel(bytes, onnx.name || man.name || 'heads.onnx', true, want);
  } catch (e) { console.warn('head model download failed', e); headUI('Head model: could not load (' + e.message + ') — reload the page to retry.'); }
}
// full image, native resolution: tiles with overlap; an instance belongs to the tile whose core holds its centroid
// Instances are painted best-first; a detection only counts if at least minArea of its pixels are still free
// (overlapped or hidden duplicates are not counted) — the same rule as the GPU predictor.
async function headsOnImage(src, W, H, conf = 0.3, onTile, M = HEADM, minArea = 6) {
  const S = M.imgsz, ov = Math.min(128, Math.floor(S / 8)), step = S - 2 * ov; const lab = new Uint32Array(W * H); let n = 0; const t0 = performance.now();
  const c = document.createElement('canvas'); c.width = W; c.height = H; const g = c.getContext('2d', { willReadFrequently: true }); g.drawImage(src, 0, 0, W, H);
  const xs = [], ys = []; for (let x = 0; ; x += step) { xs.push(Math.min(x, Math.max(0, W - S))); if (x + S >= W) break; } for (let y = 0; ; y += step) { ys.push(Math.min(y, Math.max(0, H - S))); if (y + S >= H) break; }
  const tot = xs.length * ys.length; let k = 0;
  for (const ty of ys) for (const tx of xs) {
    const tw = Math.min(S, W - tx), th = Math.min(S, H - ty), side = Math.max(tw, th); onTile && onTile(++k, tot);
    const rgba = new Uint8ClampedArray(side * side * 4); const d = g.getImageData(tx, ty, tw, th).data; for (let y = 0; y < th; y++) rgba.set(d.subarray(y * tw * 4, (y + 1) * tw * 4), y * side * 4);
    const inst = await headsInTile(rgba, side, conf, 0.6, M);
    const cx0 = tx === xs[0] ? 0 : tx + ov, cx1 = tx === xs.at(-1) ? W : tx + S - ov, cy0 = ty === ys[0] ? 0 : ty + ov, cy1 = ty === ys.at(-1) ? H : ty + S - ov;
    for (const it of inst) { let mx = 0, my = 0; for (const q of it.pix) { mx += q % side; my += (q / side) | 0; } mx = tx + mx / it.pix.length; my = ty + my / it.pix.length; if (mx < cx0 || mx >= cx1 || my < cy0 || my >= cy1) continue;
      const free = []; for (const q of it.pix) { const x = tx + q % side, y = ty + ((q / side) | 0); if (x < W && y < H && !lab[y * W + x]) free.push(y * W + x); }
      if (free.length < Math.max(1, minArea)) continue; n++; for (const o of free) lab[o] = n; }
  }
  return { lab, n, ms: performance.now() - t0, tiles: tot };
}
// training samples from real photos, labelled by the head model (confident heads only): RGB + instance PNG per tile
async function pseudoLabelled(imgs, conf = 0.5, maxTilesPerPhoto = 4, onStep) {
  const S = HEADM.imgsz, out = []; let i = 0;
  for (const r of imgs) {
    const tl = tilesOf(r, S).slice(0, maxTilesPerPhoto);
    for (const t of tl) { onStep && onStep(++i, r.name); const rgba = patchData(r.img, t.sx, t.sy, t.side); const inst = await headsInTile(rgba, t.side, conf);
      const ins = new Uint8ClampedArray(t.side * t.side * 4); for (let q = 0; q < t.side * t.side; q++) ins[q * 4 + 3] = 255; inst.forEach((it, j) => { const v = j + 1; for (const q of it.pix) { ins[q * 4] = v & 255; ins[q * 4 + 1] = (v >> 8) & 255; ins[q * 4 + 2] = (v >> 16) & 255; } });
      const png = async (d) => { const c = new OffscreenCanvas(t.side, t.side); c.getContext('2d').putImageData(new ImageData(d, t.side, t.side), 0, 0); return c.convertToBlob({ type: 'image/png' }); };
      out.push({ name: `real_${r.name.replace(/\.[^.]+$/, '')}_${t.sx}_${t.sy}`, rgb: await png(rgba), ins: await png(ins), gsd: r.gsd ? r.gsd.canopy : null, heads: inst.length }); }
  }
  return out;
}
// the site's head model is part of HarvestHawk: it always loads when the page opens (from this browser's copy when
// the published version has not changed)
function bindHeads() {
  view.headUse = true; headUI();
  (async () => {
    const b = await headStore('get'); const src = (await headStore('src')) || '';
    if (b && b.length > 1e5 && src.startsWith('site:')) { try { await loadHeadModel(b, src.split('|')[1] || 'heads.onnx', false, src.split('|')[0]); } catch (e) { console.warn(e); } }
    await autoHeadModel();
  })();
  window.HH = Object.assign(window.HH || {}, { seg: { create: createSegModel, onImage: headsOnImage }, heads: { ready: () => !!HEADM.session, failed: () => !!HEADM.missing || /could not/.test(($('mHeadInfo') || {}).textContent || ''), status: () => ($('mHeadInfo') || {}).textContent || '', info: () => ({ name: HEADM.name, imgsz: HEADM.imgsz, ep: HEADM.ep, src: HEADM.src }), onImage: headsOnImage, pseudo: pseudoLabelled, photos: () => realImgs.filter(r => r.gsd) } });
}
