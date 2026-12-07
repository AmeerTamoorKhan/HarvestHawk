// HarvestHawk training worker: TensorFlow.js runs here so the page never freezes.
/*SEGCOMMON*/
let tf = null;
const W_ = { train: [], val: [], model: null, hist: [], stop: false, T: null, cfg: null };
const post = (m, tr) => self.postMessage(m, tr || []);
const yieldNow = () => new Promise(r => setTimeout(r, 0));
async function initTF(url, backend) {
  if (!tf) { importScripts(url); tf = self.tf; }
  let ok = false; if (backend === 'webgl') { try { ok = await tf.setBackend('webgl'); } catch { ok = false; } }
  if (!ok) await tf.setBackend('cpu');
  await tf.ready(); return tf.getBackend();
}
function targetsFor(ids, W, H) { // [fg, boundary]
  const t = new Float32Array(W * H * 2);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const i = y * W + x, v = ids[i]; if (!v) continue; t[i * 2] = 1;
    if ((x > 0 && ids[i - 1] !== v) || (x < W - 1 && ids[i + 1] !== v) || (y > 0 && ids[i - W] !== v) || (y < H - 1 && ids[i + W] !== v)) t[i * 2 + 1] = 1;
  }
  return t;
}
function makeBatch(r, n, C) { const T = W_.T;
  const X = new Float32Array(n * C * C * 3), Y = new Float32Array(n * C * C * 2); const a = T.aug;
  for (let b = 0; b < n; b++) {
    const s = W_.train[Math.floor(r() * W_.train.length)];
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
async function predict(model, rgb, W, H) {
  const Wp = Math.ceil(W / 8) * 8, Hp = Math.ceil(H / 8) * 8; const x = new Float32Array(Wp * Hp * 3);
  for (let y = 0; y < H; y++) for (let xx = 0; xx < W; xx++) { const s = (y * W + xx) * 3, d = (y * Wp + xx) * 3; x[d] = rgb[s] / 255; x[d + 1] = rgb[s + 1] / 255; x[d + 2] = rgb[s + 2] / 255; }
  const t0 = performance.now();
  const out = tf.tidy(() => model.predict(tf.tensor4d(x, [1, Hp, Wp, 3])));
  const data = await out.data(); out.dispose(); const ms = performance.now() - t0;
  const prob = new Float32Array(W * H * 2); for (let y = 0; y < H; y++) for (let xx = 0; xx < W; xx++) { const s = (y * Wp + xx) * 2, d = (y * W + xx) * 2; prob[d] = data[s]; prob[d + 1] = data[s + 1]; }
  return { prob, ms };
}

async function validate(model, T, max = 16) {
  const list = [];
  for (const s of W_.val.slice(0, max)) { const { prob } = await predict(model, s.rgb, s.W, s.H); const { lab, n } = decode(prob, s.W, s.H, T); list.push(metrics(lab, n, s.ids, s.W, s.H)); await yieldNow(); }
  return aggregate(list);
}
async function train(T, fresh) {
  W_.T = T; W_.stop = false;
  if (!W_.model || fresh) { W_.model && W_.model.dispose(); W_.model = buildModel(T.width); W_.hist = []; }
  const model = W_.model; const opt = tf.train.adam(T.lr); model.compile({ optimizer: opt, loss: lossFn });
  post({ type: 'params', params: model.countParams() });
  const r = rng(T.seed * 131 + W_.hist.length); const C = Math.min(T.crop, ...W_.train.map(s => Math.max(s.W, s.H))) & ~7;
  const steps = Math.max(8, Math.round(W_.train.length * Math.max(1, (W_.train[0].W * W_.train[0].H) / (C * C)) / T.batch));
  let best = -1, bestW = null; const ep0 = W_.hist.length;
  post({ type: 'status', text: `Compiling the network on ${tf.getBackend()} (first step can take a few seconds)…` });
  for (let ep = 0; ep < T.epochs && !W_.stop; ep++) {
    opt.learningRate = T.lr * 0.5 * (1 + Math.cos(Math.PI * ep / T.epochs)); let lsum = 0; const t0 = performance.now();
    for (let st = 0; st < steps && !W_.stop; st++) {
      const { x, y } = makeBatch(r, T.batch, C); const l = await model.trainOnBatch(x, y); x.dispose(); y.dispose(); lsum += l;
      post({ type: 'status', text: `Epoch ${ep0 + ep + 1} · step ${st + 1}/${steps} · loss ${(lsum / (st + 1)).toFixed(3)} · ${((performance.now() - t0) / (st + 1)).toFixed(0)} ms/step · ${tf.getBackend()}` });
      await yieldNow();
    }
    post({ type: 'status', text: `Epoch ${ep0 + ep + 1}: validating…` });
    const v = await validate(model, T); const h = { loss: lsum / steps, ...v, lr: opt.learningRate }; W_.hist.push(h); post({ type: 'epoch', hist: W_.hist });
    const score = (v.F1 || 0) + (v.iou || 0); if (score > best) { best = score; bestW && bestW.forEach(t => t.dispose()); bestW = model.getWeights().map(t => t.clone()); }
  }
  if (bestW) { model.setWeights(bestW); bestW.forEach(t => t.dispose()); }
  W_.cfg = { inputScale: T.scale, crop: C, width: T.width, thrFg: T.thrFg, thrB: T.thrB, minArea: T.minArea, params: model.countParams(), created: new Date().toISOString(), val: W_.hist.at(-1) || null };
  const valPreds = [];
  for (const s of W_.val.slice(0, 4)) { const { prob } = await predict(model, s.rgb, s.W, s.H); const { lab, n } = decode(prob, s.W, s.H, T); valPreds.push({ name: s.name, lab, n, m: metrics(lab, n, s.ids, s.W, s.H) }); }
  post({ type: 'done', stopped: W_.stop, cfg: W_.cfg, hist: W_.hist, valPreds });
}
self.onmessage = async (e) => {
  const m = e.data;
  try {
    switch (m.cmd) {
      case 'init': { const b = await initTF(m.url, m.backend); post({ type: 'ready', backend: b, version: tf.version.tfjs }); break; }
      case 'backend': { const b = await initTF(m.url, m.backend); post({ type: 'ready', backend: b, version: tf.version.tfjs }); break; }
      case 'data': W_.train = m.train; W_.val = m.val; post({ type: 'dataOk', n: m.train.length + m.val.length }); break;
      case 'train': await train(m.T, m.fresh); break;
      case 'stop': W_.stop = true; break;
      case 'predict': { if (!W_.model) throw new Error('No model'); const { prob, ms } = await predict(W_.model, m.rgb, m.W, m.H); const { lab, n } = decode(prob, m.W, m.H, m.T); const met = m.gt ? metrics(lab, n, m.gt, m.W, m.H) : null; post({ type: 'pred', id: m.id, lab, n, ms, m: met }, [lab.buffer]); break; }
      case 'save': { if (!W_.model) throw new Error('No model'); await W_.model.save(tf.io.withSaveHandler(async (art) => { post({ type: 'saved', id: m.id, topology: art.modelTopology, weightSpecs: art.weightSpecs, weightData: art.weightData }, [art.weightData]); return { modelArtifactsInfo: { dateSaved: new Date(), modelTopologyType: 'JSON' } }; })); break; }
      case 'load': { W_.model && W_.model.dispose(); W_.model = await tf.loadLayersModel(tf.io.fromMemory(m.topology, m.weightSpecs, m.weightData)); W_.hist = []; post({ type: 'loaded', id: m.id, params: W_.model.countParams() }); break; }
      case 'bench': { if (!W_.model) throw new Error('No model'); const prev = tf.getBackend(); await tf.setBackend('cpu'); const x = tf.zeros([1, 512, 512, 3]); W_.model.predict(x).dispose(); const t0 = performance.now(); for (let i = 0; i < 3; i++) { const y = W_.model.predict(x); await y.data(); y.dispose(); } x.dispose(); const ms = (performance.now() - t0) / 3; await tf.setBackend(prev); post({ type: 'bench', id: m.id, ms }); break; }
    }
  } catch (err) { post({ type: 'error', id: m.id, cmd: m.cmd, message: String(err && err.message || err) }); }
};
