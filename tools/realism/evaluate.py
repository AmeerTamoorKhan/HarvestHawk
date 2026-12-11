"""Sim-vs-real gap report.  python3 evaluate.py SIMDIR [sets...]
1. hand-crafted statistics (colour of ears / leaves / soil, contrast, shadows, ear size & density, texture, noise)
2. head-model feature space (YOLO11m-seg trained on real heads): Frechet distance + real-vs-sim classifier accuracy
   (50 % = the classifier cannot tell them apart)
3. head-model detection on sim vs real (recall/precision of the user's real-trained model against the labels)"""
import sys, os, json, pickle, hashlib
import numpy as np, cv2, onnxruntime as ort
from scipy import linalg
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
sys.path.insert(0, os.path.dirname(__file__))
from stats import REAL_SETS, real_items, sim_items, set_stats, img_stats, lab_hist

KEYS = ['ear_L', 'ear_a', 'ear_b', 'ear_sat', 'ear_Lstd', 'ear_minus_bg_L', 'bg_L', 'bg_Lstd', 'bg_a', 'bg_b', 'leaf_L', 'leaf_a', 'leaf_b',
        'frac_dark', 'frac_soil', 'frac_sen', 'L_p5', 'L_p95', 'box_long_med', 'box_long_p90', 'box_short_med', 'box_aspect_med', 'n_per_mp', 'ear_cover',
        'grad', 'noise', 'sharp']
HERE = os.path.dirname(os.path.abspath(__file__)); FEAT = os.path.join(HERE, 'heads_feat.onnx')
def feat_model():  # the published head model with two backbone/neck feature maps added as outputs
    if os.path.exists(FEAT): return FEAT
    import onnx; models = os.path.join(HERE, '..', '..', 'dist', 'models'); meta = json.load(open(os.path.join(models, 'heads.json')))
    raw = b''.join(open(os.path.join(models, p), 'rb').read() for p in meta['onnx']['parts']); m = onnx.load_from_string(raw)
    for nm in ['/model.10/cv2/act/Mul_output_0', '/model.16/cv2/act/Mul_output_0']: m.graph.output.append(onnx.helper.make_tensor_value_info(nm, onnx.TensorProto.FLOAT, None))
    onnx.save(m, FEAT); return FEAT
_S = None
def sess():
    global _S
    if _S is None:
        so = ort.SessionOptions(); so.intra_op_num_threads = 2
        _S = ort.InferenceSession(feat_model(), so, providers=['CPUExecutionProvider'])
    return _S
CACHE = os.path.join(HERE, 'feat_cache.pkl')
cache = pickle.load(open(CACHE, 'rb')) if os.path.exists(CACHE) else {}

def run_model(im):
    key = hashlib.md5(im.tobytes()).hexdigest()
    if key in cache: return cache[key]
    H, W = im.shape[:2]; x = np.full((1024, 1024, 3), 114, np.uint8); x[:H, :W] = im[..., ::-1]
    o = sess().run(None, {'images': x.transpose(2, 0, 1)[None].astype(np.float32) / 255})
    det, f10, f16 = o[0][0], o[2][0], o[3][0]
    # features only over the image area (not the grey padding)
    h10, w10 = max(1, H * 32 // 1024), max(1, W * 32 // 1024); h16, w16 = max(1, H * 128 // 1024), max(1, W * 128 // 1024)
    a, b = f10[:, :h10, :w10].reshape(512, -1), f16[:, :h16, :w16].reshape(256, -1)
    feat = np.concatenate([a.mean(1), a.std(1), b.mean(1), b.std(1)]).astype(np.float32)
    sc = det[4]; keep = sc > 0.25; bx = det[:4, keep].T; sc = sc[keep]
    bx = np.stack([bx[:, 0] - bx[:, 2] / 2, bx[:, 1] - bx[:, 3] / 2, bx[:, 0] + bx[:, 2] / 2, bx[:, 1] + bx[:, 3] / 2], 1) if len(bx) else np.zeros((0, 4))
    idx = cv2.dnn.NMSBoxes([list(map(float, [b_[0], b_[1], b_[2] - b_[0], b_[3] - b_[1]])) for b_ in bx], sc.tolist(), 0.25, 0.6) if len(bx) else []
    idx = np.array(idx).reshape(-1); res = (feat, bx[idx] if len(idx) else np.zeros((0, 4)), sc[idx] if len(idx) else np.zeros(0))
    cache[key] = res; return res

def iou(a, b):
    ix = np.maximum(0, np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]))
    iy = np.maximum(0, np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]))
    I = ix * iy; A = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); B = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return I / (A[:, None] + B[None] - I + 1e-9)

def det_metrics(items, preds, thr=0.3, conf=0.4):
    tp = fp = fn = 0; scores = []
    for it, (_, pb, ps) in zip(items, preds):
        gt = it[2]; pb = pb[ps >= conf]; ps = ps[ps >= conf]
        if len(gt) == 0: fp += len(pb); continue
        if len(pb) == 0: fn += len(gt); continue
        M = iou(pb, gt); used = set(); t = 0
        for i in np.argsort(-ps):
            j = int(np.argmax(M[i]))
            if M[i, j] >= thr and j not in used: used.add(j); t += 1
        tp += t; fp += len(pb) - t; fn += len(gt) - t
        scores += list(ps)
    P = tp / max(1, tp + fp); R = tp / max(1, tp + fn)
    return dict(P=P, R=R, F1=2 * P * R / max(1e-9, P + R), conf=float(np.mean(scores)) if scores else 0.0, n_pred=(tp + fp) / len(items))

def frechet(a, b):
    m1, m2 = a.mean(0), b.mean(0); c1, c2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    cs = linalg.sqrtm(c1.dot(c2) + np.eye(len(c1)) * 1e-6)
    return float(((m1 - m2) ** 2).sum() + np.trace(c1 + c2 - 2 * cs.real))

def domain_acc(fr, fs):
    X = np.vstack([fr, fs]); y = np.r_[np.zeros(len(fr)), np.ones(len(fs))]
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000))
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    return float(cross_val_score(clf, X, y, cv=cv).mean())

def hist_sim(h1, h2):  # histogram intersection in [0,1]
    return float(np.minimum(h1, h2).sum())

def evaluate(simdir, sets, nreal=40):
    report = {}
    for ds in sets:
        sd = f'{simdir}/{ds}'
        if not os.path.isdir(sd): continue
        R = real_items(ds, nreal, seed=1); Sm = sim_items(sd)
        rs, rrows = set_stats(R); ss, srows = set_stats(Sm)
        gaps = {}
        for k in KEYS:
            rv = np.array([r.get(k, np.nan) for r in rrows], float); sd_ = np.nanstd(rv) + 1e-6
            gaps[k] = (rs.get(k, np.nan), ss.get(k, np.nan), (ss.get(k, np.nan) - rs.get(k, np.nan)) / sd_)
        spec_r = np.array([[r[f'spec{i}'] for i in range(12)] for r in rrows]).mean(0); spec_s = np.array([[r[f'spec{i}'] for i in range(12)] for r in srows]).mean(0)
        fr = [run_model(it[1]) for it in R]; fs = [run_model(it[1]) for it in Sm]
        Fr = np.array([f[0] for f in fr]); Fs = np.array([f[0] for f in fs])
        both = np.vstack([Fr, Fs]); mu, sg = both.mean(0), both.std(0) + 1e-6
        rep = dict(gaps=gaps, spec_r=spec_r.tolist(), spec_s=spec_s.tolist(),
                   hist_ear=hist_sim(lab_hist(R, 'ear'), lab_hist(Sm, 'ear')), hist_bg=hist_sim(lab_hist(R, 'bg'), lab_hist(Sm, 'bg')),
                   domain_acc=domain_acc(Fr, Fs), fd=frechet(PCA(Fr, Fs)[0], PCA(Fr, Fs)[1]),
                   det_real=det_metrics(R, fr), det_sim=det_metrics(Sm, fs))
        report[ds] = rep
        pickle.dump(cache, open(CACHE, 'wb'))
    return report

def PCA(a, b, k=32):
    X = np.vstack([a, b]); mu = X.mean(0); sd = X.std(0) + 1e-6; Z = (X - mu) / sd
    U, S, Vt = np.linalg.svd(Z, full_matrices=False); P = Z @ Vt[:k].T
    return P[:len(a)], P[len(a):]

def show(report, title=''):
    print(f'==== {title}')
    for ds, r in report.items():
        d = r['det_real']; e = r['det_sim']
        print(f"\n## {ds}\n domain-classifier acc {r['domain_acc']*100:.0f}% (50 = indistinguishable) | FD(PCA32) {r['fd']:.1f} | Lab-hist overlap ear {r['hist_ear']:.2f} bg {r['hist_bg']:.2f}")
        print(f" head model on REAL: P {d['P']:.2f} R {d['R']:.2f} F1 {d['F1']:.2f} conf {d['conf']:.2f} | on SIM: P {e['P']:.2f} R {e['R']:.2f} F1 {e['F1']:.2f} conf {e['conf']:.2f}")
        big = sorted(r['gaps'].items(), key=lambda kv: -abs(kv[1][2]) if np.isfinite(kv[1][2]) else 0)
        print('  ' + ' | '.join(f"{k}: real {a:.1f} sim {b:.1f} ({z:+.1f}σ)" for k, (a, b, z) in big[:12]))

if __name__ == '__main__':
    simdir = sys.argv[1]; sets = sys.argv[2:] or REAL_SETS
    rep = evaluate(simdir, sets)
    json.dump(rep, open(f'{simdir}/report.json', 'w'), indent=1, default=float)
    show(rep, simdir)
