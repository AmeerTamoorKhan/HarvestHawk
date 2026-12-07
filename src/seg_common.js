// ---- shared segmentation helpers (inlined into both the page script and the training worker)
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
function rng(a) { return () => { a |= 0; a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
function components(mask, W, H, conn = 4) { // connected components labelling (iterative flood fill)
  const lab = new Int32Array(W * H); let n = 0; const st = new Int32Array(W * H);
  for (let i = 0; i < mask.length; i++) {
    if (!mask[i] || lab[i]) continue; n++; let sp = 0; st[sp++] = i; lab[i] = n;
    while (sp) { const p = st[--sp]; const x = p % W, y = (p / W) | 0;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) { if (!dx && !dy) continue; if (conn === 4 && dx && dy) continue; const nx = x + dx, ny = y + dy; if (nx < 0 || ny < 0 || nx >= W || ny >= H) continue; const q = ny * W + nx; if (mask[q] && !lab[q]) { lab[q] = n; st[sp++] = q; } } }
  }
  return { lab, n };
}
function decode(prob, W, H, T) {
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
