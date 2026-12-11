"""Image statistics shared by real and simulated sets. Boxes are pixel (x1,y1,x2,y2)."""
import glob, os, json, sys
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__))
from decode import ROOT, img_for, boxes as dec_boxes

REAL_SETS = ['barley_ibis', 'spring_barley_4m_8m_100', 'spring_wheat_4m_8m_100', 'winter_rye_4m_8m_640_100', 'winter_triticale_4m_8m_640_100', 'winter_wheat_4m_8m_640_100']

def real_items(ds, n=None, seed=0):
    fs = sorted(glob.glob(f'{ROOT}/masks/{ds}/*.txt'))
    if n and n < len(fs): fs = list(np.random.default_rng(seed).choice(fs, n, replace=False))
    out = []
    for f in fs:
        p = img_for(f)
        if not p: continue
        im = cv2.imread(p); H, W = im.shape[:2]
        bx = [(x1 * W, y1 * H, x2 * W, y2 * H) for c, x1, y1, x2, y2 in dec_boxes(f)]
        out.append((p, im, np.array(bx, float).reshape(-1, 4)))
    return out

def sim_items(d):
    out = []
    for p in sorted(glob.glob(f'{d}/[0-9][0-9][0-9].png')):
        im = cv2.imread(p); ins = cv2.imread(p[:-4] + '_ins.png', cv2.IMREAD_COLOR)
        ids = ins[..., 2].astype(np.int64) | (ins[..., 1].astype(np.int64) << 8) | (ins[..., 0].astype(np.int64) << 16)
        bx = []
        for v in np.unique(ids):
            if v == 0: continue
            ys, xs = np.nonzero(ids == v); bx.append((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
        out.append((p, im, np.array(bx, float).reshape(-1, 4), ids))
    return out

def noise_sigma(g):
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    H, W = g.shape; c = cv2.filter2D(g.astype(np.float32), -1, k)[1:-1, 1:-1]
    return float(np.sqrt(np.pi / 2) * np.abs(c).sum() / (6 * (W - 2) * (H - 2)))

def spectrum(g, nb=12):
    N = min(g.shape); g = g[:N, :N].astype(np.float32); g = (g - g.mean()) * np.outer(np.hanning(N), np.hanning(N))
    P = np.abs(np.fft.fftshift(np.fft.fft2(g))) ** 2; yy, xx = np.indices(P.shape) - N // 2; r = np.hypot(xx, yy) / N
    edges = np.geomspace(1 / 64, 0.5, nb + 1); s = np.array([P[(r >= a) & (r < b)].mean() for a, b in zip(edges[:-1], edges[1:])])
    s = np.log10(s + 1e-9); return s - s.mean()

def img_stats(im, bx):
    H, W = im.shape[:2]; lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, A, B = lab[..., 0] * 100 / 255, lab[..., 1] - 128, lab[..., 2] - 128
    f = im.astype(np.float32) / 255; b, g, r = f[..., 0], f[..., 1], f[..., 2]; s = r + g + b + 1e-6
    exg = (2 * g - r - b) / s
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV).astype(np.float32); hue, sat, val = hsv[..., 0] * 2, hsv[..., 1] / 255, hsv[..., 2] / 255
    core = np.zeros((H, W), np.uint8); anyb = np.zeros((H, W), np.uint8)
    for x1, y1, x2, y2 in bx.astype(int):
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2; ax, ay = max(1, int((x2 - x1) * 0.22)), max(1, int((y2 - y1) * 0.22))
        cv2.ellipse(core, (cx, cy), (ax, ay), 0, 0, 360, 1, -1); cv2.rectangle(anyb, (x1, y1), (x2, y2), 1, -1)
    bgm = cv2.dilate(anyb, np.ones((5, 5), np.uint8)) == 0; cm = core > 0
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    soil = (exg < 0.02) & (sat < 0.55) & (val < 0.7) & ((hue < 50) | (hue > 300) | (sat < 0.18))
    dark = val < 0.12
    sen = (exg < 0.05) & (hue >= 30) & (hue < 65) & (sat > 0.25) & (val > 0.3)
    veg = (exg > 0.05) & ~dark
    st = {}
    def m(x, mask, k):
        v = x[mask]; st[k] = float(v.mean()) if v.size > 30 else np.nan
    for nm, x in (('L', L), ('a', A), ('b', B), ('exg', exg), ('sat', sat)):
        m(x, cm, 'ear_' + nm); m(x, bgm, 'bg_' + nm)
    st['ear_Lstd'] = float(L[cm].std()) if cm.sum() > 30 else np.nan
    st['bg_Lstd'] = float(L[bgm].std()); st['L_p5'] = float(np.percentile(L, 5)); st['L_p95'] = float(np.percentile(L, 95))
    st['ear_minus_bg_L'] = st['ear_L'] - st['bg_L'] if cm.sum() > 30 else np.nan
    for nm, x in (('soil', soil), ('dark', dark), ('sen', sen), ('veg', veg)): st['frac_' + nm] = float((x & bgm).sum() / max(1, bgm.sum()))
    if (veg & bgm).sum() > 50:
        st['leaf_L'] = float(L[veg & bgm].mean()); st['leaf_a'] = float(A[veg & bgm].mean()); st['leaf_b'] = float(B[veg & bgm].mean())
    if (soil & bgm).sum() > 200:
        st['soil_L'] = float(L[soil & bgm].mean()); st['soil_a'] = float(A[soil & bgm].mean()); st['soil_b'] = float(B[soil & bgm].mean())
    st['sharp'] = float(cv2.Laplacian(gray, cv2.CV_32F).var()); st['noise'] = noise_sigma(gray)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0); gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1); st['grad'] = float(np.hypot(gx, gy).mean())
    sp = spectrum(gray);
    for i, v in enumerate(sp): st[f'spec{i}'] = float(v)
    if len(bx):
        w = bx[:, 2] - bx[:, 0]; h = bx[:, 3] - bx[:, 1]; Lg, Sh = np.maximum(w, h), np.minimum(w, h)
        st['n_per_mp'] = len(bx) / (H * W) * 1e6 * (640 * 640 / 1e6)  # ears per 640x640
        st['box_long_med'] = float(np.median(Lg)); st['box_long_p90'] = float(np.percentile(Lg, 90)); st['box_short_med'] = float(np.median(Sh))
        st['box_aspect_med'] = float(np.median(Lg / np.maximum(Sh, 1))); st['ear_cover'] = float(anyb.mean())
    else:
        st['n_per_mp'] = 0
    return st

def set_stats(items):
    rows = [img_stats(it[1], it[2]) for it in items]
    keys = sorted(set().union(*rows))
    return {k: float(np.nanmean([r.get(k, np.nan) for r in rows])) for k in keys}, rows

def lab_hist(items, which='ear', bins=(8, 12, 12)):
    """joint L,a,b histogram of ear-core or background pixels for distribution distance"""
    acc = []
    for it in items:
        im, bx = it[1], it[2]; H, W = im.shape[:2]; lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
        msk = np.zeros((H, W), np.uint8)
        for x1, y1, x2, y2 in bx.astype(int):
            if which == 'ear': cv2.ellipse(msk, ((x1 + x2) // 2, (y1 + y2) // 2), (max(1, int((x2 - x1) * .22)), max(1, int((y2 - y1) * .22))), 0, 0, 360, 1, -1)
            else: cv2.rectangle(msk, (x1, y1), (x2, y2), 1, -1)
        if which != 'ear': msk = (cv2.dilate(msk, np.ones((5, 5), np.uint8)) == 0).astype(np.uint8)
        acc.append(lab[msk > 0])
    p = np.concatenate(acc).astype(np.float32)
    h, _ = np.histogramdd(p, bins=bins, range=((0, 256), (88, 168), (88, 168)))
    return h / max(1, h.sum())

if __name__ == '__main__':
    res = {}
    for ds in REAL_SETS:
        items = real_items(ds, 40); s, _ = set_stats(items)
        sizes = [it[1].shape[0] for it in items]; s['img_px'] = float(np.median(sizes)); res[ds] = s
        print(ds, len(items), {k: round(v, 2) for k, v in s.items() if not k.startswith('spec')})
    json.dump(res, open('real_stats.json', 'w'), indent=1)
