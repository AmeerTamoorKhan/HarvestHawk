"""Fit camera degradation (blur sigma, unsharp amount, noise sigma, JPEG quality) so raw sim renders match the real
set's pixel-level statistics: Immerkaer noise, log Laplacian variance, gradient energy and the power spectrum."""
import sys, glob, json, itertools, numpy as np, cv2
from stats import real_items, noise_sigma, spectrum
def feats(im):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    return np.r_[noise_sigma(g), np.log10(cv2.Laplacian(g, cv2.CV_32F).var() + 1), np.hypot(gx, gy).mean() / 50, spectrum(g)[6:] ]
def degrade(im, blur, sharp, noise, jpeg, rng):
    f = im.astype(np.float32)
    if blur > 0.05: f = cv2.GaussianBlur(f, (0, 0), blur)
    if sharp > 0.02: k = np.array([0.27, 0.46, 0.27], np.float32); b = cv2.sepFilter2D(f, -1, k, k); f = f + sharp * (f - b)
    if noise > 0.05: f = f + rng.normal(0, noise * 0.6, f.shape[:2])[..., None] + rng.normal(0, noise * 0.55, f.shape)
    f = np.clip(f, 0, 255).astype(np.uint8)
    if 0 < jpeg < 100: f = cv2.imdecode(cv2.imencode('.jpg', f, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg)])[1], 1)
    return f
if __name__ == '__main__':
    simdir, ds = sys.argv[1], sys.argv[2]
    R = np.array([feats(it[1]) for it in real_items(ds, 30, seed=2)]); mu, sd = R.mean(0), R.std(0) + 1e-3
    S = [cv2.imread(f) for f in sorted(glob.glob(f'{simdir}/{ds}/[0-9][0-9][0-9].png'))[:8]]
    best = None; rng = np.random.default_rng(0)
    for blur, sharp, noise, jpeg in itertools.product([0.5, 0.7, 0.9, 1.1], [0.6, 1.0, 1.5, 2.0], [1.5, 3.0, 4.5, 6.0], [85, 93]):
        F = np.array([feats(degrade(im, blur, sharp, noise, jpeg, rng)) for im in S]).mean(0)
        err = float((((F - mu) / sd) ** 2).sum())
        if best is None or err < best[0]: best = (err, dict(blur=blur, sharp=sharp, noise=noise, jpeg=jpeg))
    print(json.dumps({ds: best[1], 'err': round(best[0], 2)}))
