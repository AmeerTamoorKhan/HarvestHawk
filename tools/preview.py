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

MAX_SIDE = 320
_CM = np.array([[0, 0, 4], [40, 11, 84], [101, 21, 110], [159, 42, 99], [212, 72, 66], [245, 125, 21], [250, 193, 39], [252, 255, 164]], float)  # inferno


def _url(a):
    im = Image.fromarray(a.astype(np.uint8))
    if max(im.size) > MAX_SIDE:
        s = MAX_SIDE / max(im.size); im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.NEAREST)
    b = io.BytesIO(); im.save(b, 'JPEG', quality=85)
    return 'data:image/jpeg;base64,' + base64.b64encode(b.getvalue()).decode()


def _edges(lab):
    e = np.zeros(lab.shape, bool)
    e[1:, :] |= lab[1:, :] != lab[:-1, :]; e[:-1, :] |= lab[1:, :] != lab[:-1, :]
    e[:, 1:] |= lab[:, 1:] != lab[:, :-1]; e[:, :-1] |= lab[:, 1:] != lab[:, :-1]
    return e & (lab > 0)


def panels(rgb, pred, gt, heat):
    rgb = rgb.astype(np.float32)
    # predicted ears: random colour per instance, blended, yellow outline
    rnd = np.random.default_rng(7).uniform(80, 255, (int(pred.max()) + 1, 3)); rnd[0] = 0
    p = rgb.copy(); m = pred > 0
    p[m] = p[m] * 0.45 + rnd[pred[m]] * 0.55; p[_edges(pred)] = (255, 230, 0)
    g = rgb.copy(); gm = gt > 0
    g[gm] = g[gm] * 0.6 + np.array([40, 230, 90]) * 0.4; g[_edges(gt)] = (40, 255, 90)
    h = np.clip(heat, 0, 1) * (len(_CM) - 1); i0 = np.floor(h).astype(int).clip(0, len(_CM) - 2); f = (h - i0)[..., None]
    hm = _CM[i0] * (1 - f) + _CM[i0 + 1] * f
    return dict(image=_url(rgb), pred=_url(p), gt=_url(g), heat=_url(hm), nPred=int(len(np.unique(pred)) - (1 if (pred == 0).any() else 0)),
                nGt=int(len(np.unique(gt)) - (1 if (gt == 0).any() else 0)))
