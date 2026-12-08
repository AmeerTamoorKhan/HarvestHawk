"""Per-epoch validation previews for the HarvestHawk GPU trainers.

panels(rgb, pred_lab, gt_ids, heat) -> dict of small JPEG data URLs:
  image       the validation image
  pred        predicted ears, one colour each, with outlines
  gt          ground-truth ears (green outlines)
  heat        ear probability / confidence heat map
"""
import base64, io
import numpy as np
from PIL import Image

MAX_SIDE = 640   # previews are sent at full working resolution (up to 640 px)
_CM = np.array([[0, 0, 4], [40, 11, 84], [101, 21, 110], [159, 42, 99], [212, 72, 66], [245, 125, 21], [250, 193, 39], [252, 255, 164]], float)  # inferno


def _url(a):
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    b = io.BytesIO(); im.save(b, 'JPEG', quality=93, subsampling=0)
    return 'data:image/jpeg;base64,' + base64.b64encode(b.getvalue()).decode()


def _edges(lab):
    e = np.zeros(lab.shape, bool)
    e[1:, :] |= lab[1:, :] != lab[:-1, :]; e[:-1, :] |= lab[1:, :] != lab[:-1, :]
    e[:, 1:] |= lab[:, 1:] != lab[:, :-1]; e[:, :-1] |= lab[:, 1:] != lab[:, :-1]
    return e & (lab > 0)


def _fit(rgb, pred, gt, heat):
    """resample to a crisp display size: photo smoothly, labels without blending, so outlines stay 1 px sharp"""
    H, W = pred.shape; k = MAX_SIDE / max(H, W)
    if abs(k - 1) < 0.05: return rgb, pred, gt, heat
    w, h = max(1, round(W * k)), max(1, round(H * k))
    up = lambda a: np.asarray(Image.fromarray(a.astype(np.int32)).resize((w, h), Image.NEAREST))
    return (np.asarray(Image.fromarray(rgb.astype(np.uint8)).resize((w, h), Image.LANCZOS)), up(pred), up(gt),
            np.asarray(Image.fromarray(heat.astype(np.float32)).resize((w, h), Image.BILINEAR)))


def panels(rgb, pred, gt, heat):
    nP = int(len(np.unique(pred)) - (1 if (pred == 0).any() else 0)); nG = int(len(np.unique(gt)) - (1 if (gt == 0).any() else 0))
    rgb, pred, gt, heat = _fit(rgb, pred, gt, heat)
    rgb = rgb.astype(np.float32)
    # predicted ears: random colour per instance, blended, yellow outline
    rnd = np.random.default_rng(7).uniform(80, 255, (int(pred.max()) + 1, 3)); rnd[0] = 0
    p = rgb.copy(); m = pred > 0
    p[m] = p[m] * 0.45 + rnd[pred[m]] * 0.55; p[_edges(pred)] = (255, 230, 0)
    g = rgb.copy(); gm = gt > 0
    g[gm] = g[gm] * 0.62 + np.array([40, 220, 90]) * 0.38; g[_edges(gt)] = (60, 255, 110)
    h = np.clip(heat, 0, 1) * (len(_CM) - 1); i0 = np.floor(h).astype(int).clip(0, len(_CM) - 2); f = (h - i0)[..., None]
    hm = _CM[i0] * (1 - f) + _CM[i0 + 1] * f
    return dict(image=_url(rgb), pred=_url(p), gt=_url(g), heat=_url(hm), nPred=nP, nGt=nG)
