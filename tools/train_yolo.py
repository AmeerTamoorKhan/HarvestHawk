#!/usr/bin/env python3
"""HarvestHawk · state-of-the-art ear instance segmentation with Ultralytics YOLO26-seg (GPU).

Converts HarvestHawk dataset .zip files (images/ + instances/ + meta/) into a YOLO segmentation
dataset at an automatic working scale (median ear ~ EAR_TARGET px), fine-tunes a COCO-pretrained
YOLO26-seg model, and packages the result for the HarvestHawk Test step:

  harvesthawk_model_yolo.zip
     best.pt                 PyTorch weights (Ultralytics)
     best.onnx               ONNX export for CPU / edge deployment
     harvesthawk_model.json  scale, image size, thresholds and training resolution, applied
                             automatically when HarvestHawk tests real images

Usage (normally started from HarvestHawk -> Remote GPU):
  pip install ultralytics
  python train_yolo.py harvesthawk_dataset.zip --size s --epochs 60

Licence note: Ultralytics YOLO is AGPL-3.0 (or an Ultralytics Enterprise licence).
"""
import argparse, io, json, math, os, random, shutil, time, zipfile
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')  # less fragmentation on long runs
import numpy as np
from PIL import Image

EAR_TARGET = 16.0        # median ear sqrt(area) in px at working scale; YOLO's finest stride is 8
MAX_IMGSZ = 1280


def read_pairs(path):
    z = zipfile.ZipFile(path); names = set(z.namelist())
    for k in sorted(n for n in names if n.startswith('images/') and n.lower().endswith('.png')):
        base = k[7:-4]; ins = f'instances/{base}.png'
        if ins not in names: continue
        gsd = None
        if f'meta/{base}.json' in names:
            try: gsd = json.loads(z.read(f'meta/{base}.json'))['camera']['gsd_ground_mm']
            except Exception: pass
        rgb = Image.open(io.BytesIO(z.read(k))).convert('RGB')
        m = np.asarray(Image.open(io.BytesIO(z.read(ins))).convert('RGB')).astype(np.uint32)
        yield base, rgb, m[..., 0] | (m[..., 1] << 8) | (m[..., 2] << 16), gsd


def ear_size(ids):
    _, c = np.unique(ids[ids > 0], return_counts=True); c = c[c >= 3]
    return float(np.median(np.sqrt(c))) if len(c) else float('nan')


def polygons(ids):
    import cv2
    out = []
    for v in np.unique(ids):
        if v == 0: continue
        m = (ids == v).astype(np.uint8)
        if m.sum() < 4: continue
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cs: continue
        c = max(cs, key=cv2.contourArea)
        if len(c) < 3:
            x, y, w, h = cv2.boundingRect(c); c = np.array([[[x, y]], [[x + w, y]], [[x + w, y + h]], [[x, y + h]]])
        out.append(c.reshape(-1, 2))
    return out


def build_dataset(zips, root, scale=0.0, val=0.15, seed=1, log=print):
    shutil.rmtree(root, ignore_errors=True)
    items = [p for z in zips for p in read_pairs(z)]
    if not items: raise ValueError('No images/ + instances/ pairs found in the dataset.')
    e0 = np.nanmedian([ear_size(ids) for _, _, ids, _ in items[:12]])
    if not scale: scale = float(np.clip(round(EAR_TARGET / e0 * 20) / 20, 0.25, 2.0))
    random.Random(seed).shuffle(items); nv = max(1, round(len(items) * val))
    sizes, ears, gsds = [], [], []
    for i, (base, rgb, ids, gsd) in enumerate(items):
        split = 'val' if i < nv else 'train'
        W, H = rgb.size; w, h = max(32, round(W * scale)), max(32, round(H * scale))
        im = rgb.resize((w, h), Image.BILINEAR)
        ys = np.minimum(H - 1, ((np.arange(h) + .5) * H / h).astype(int)); xs = np.minimum(W - 1, ((np.arange(w) + .5) * W / w).astype(int))
        lab = ids[ys][:, xs]
        os.makedirs(f'{root}/images/{split}', exist_ok=True); os.makedirs(f'{root}/labels/{split}', exist_ok=True)
        im.save(f'{root}/images/{split}/{base}.png')
        with open(f'{root}/labels/{split}/{base}.txt', 'w') as f:
            for p in polygons(lab):
                f.write('0 ' + ' '.join(f'{x / w:.5f} {y / h:.5f}' for x, y in p) + '\n')
        sizes.append(max(w, h)); ears.append(ear_size(lab))
        if gsd: gsds.append(gsd)
    with open(f'{root}/data.yaml', 'w') as f:
        f.write(f'path: {root}\ntrain: images/train\nval: images/val\nnames:\n  0: ear\n')
    imgsz = int(min(MAX_IMGSZ, math.ceil(max(sizes) / 32) * 32))
    info = dict(scale=scale, imgsz=imgsz, earPx=float(np.nanmedian(ears)), n=len(items), nVal=nv,
                trainGsdMM=(sorted(gsds)[len(gsds) // 2] if gsds else None))
    log(f"{len(items)} images ({len(items) - nv} train / {nv} val) · scale x{scale:.2f} · image size {imgsz} · median ear {info['earPx']:.1f} px")
    return info


def run(A, log=print, stop=lambda: False, on_epoch=None):
    from ultralytics import YOLO
    import torch
    root = os.path.join(A.out, 'yolo_ds'); os.makedirs(A.out, exist_ok=True)
    info = build_dataset(A.zips, root, A.scale, A.val, A.seed, log)
    weights = f'yolo26{A.size}-seg.pt'
    try:
        model = YOLO(weights)
    except Exception as e:
        log(f'{weights} unavailable ({e}); using yolo11{A.size}-seg.pt'); weights = f'yolo11{A.size}-seg.pt'; model = YOLO(weights)
    log(f'model {weights} · GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU)"}')
    t0 = time.time()

    def on_fit_epoch_end(tr):
        m = tr.metrics or {}; ep = tr.epoch + 1; el = time.time() - t0
        if ep > A.epochs: return   # final validation pass re-fires this callback
        tl = getattr(tr, 'tloss', None)
        try: loss = float(sum(float(v) for v in tl.values())) if isinstance(tl, dict) else float(tl.sum())
        except Exception: loss = float('nan')
        h = dict(epoch=ep, epochs=A.epochs, loss=loss, iou=float(m.get('metrics/mAP50(M)', 0)), F1=None,
                 PQ=float(m.get('metrics/mAP50-95(M)', 0)), minutes=el / 60, left=el / ep * (A.epochs - ep) / 60)
        if on_epoch: on_epoch(h)
        log(f"epoch {ep}/{A.epochs} · loss {loss:.3f} · mask mAP50 {h['iou'] * 100:.1f} % · mAP50-95 {h['PQ'] * 100:.1f} % · {el / 60:.1f} min, ~{h['left']:.1f} min left")
        if stop(): tr.stop = True; log('stopping — keeping the best weights so far')

    model.add_callback('on_fit_epoch_end', on_fit_epoch_end)
    # Memory: dense scenes (a 4-image mosaic can hold ~1000 ears) need the compact mask format:
    # overlap_mask=True keeps ONE index map per image instead of one full-size mask per ear, and
    # mask_ratio=4 stores targets at the prototype-mask resolution the loss uses anyway.
    batch = A.batch
    while True:
        try:
            model.train(data=f'{root}/data.yaml', epochs=A.epochs, imgsz=info['imgsz'], batch=batch, device=0 if torch.cuda.is_available() else 'cpu',
                        project=A.out, name='run', exist_ok=True, plots=False, verbose=False, workers=A.workers, seed=A.seed,
                        patience=max(10, A.epochs // 3), overlap_mask=True, mask_ratio=4, max_det=1000, close_mosaic=max(1, A.epochs // 10),
                        degrees=90, flipud=0.5, fliplr=0.5, scale=A.scale_jit, hsv_h=0.02, hsv_s=0.5 * A.aug + 0.2, hsv_v=0.3 * A.aug + 0.1, cache='ram')
            break
        except torch.OutOfMemoryError:
            if batch <= 2 or stop(): raise
            batch //= 2; t0 = time.time()
            import gc; gc.collect(); torch.cuda.empty_cache()
            log(f'GPU memory full — restarting with batch {batch}')
            model = YOLO(weights); model.add_callback('on_fit_epoch_end', on_fit_epoch_end)
    best = os.path.join(A.out, 'run', 'weights', 'best.pt')
    if not os.path.exists(best): raise RuntimeError('training produced no weights')
    m = YOLO(best)
    onnx = None
    try: onnx = m.export(format='onnx', imgsz=info['imgsz'], dynamic=True, simplify=True, opset=17, max_det=1000)
    except Exception as e: log(f'ONNX export skipped: {e}')
    cfg = dict(kind='yolo', model=weights.replace('.pt', ''), inputScale=info['scale'], imgsz=info['imgsz'], earPx=info['earPx'],
               trainGsdMM=info['trainGsdMM'], conf=0.25, iou=0.6, maxDet=1000, minArea=4, labelClass=A.label,
               created=time.strftime('%Y-%m-%dT%H:%M:%S'), images=info['n'])
    zp = os.path.join(A.out, 'harvesthawk_model_yolo.zip')
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
        z.write(best, 'best.pt'); z.writestr('harvesthawk_model.json', json.dumps(cfg, indent=1))
        if onnx and os.path.exists(onnx): z.write(onnx, 'best.onnx')
    log('wrote ' + zp)
    return zp


class Predictor:
    """keeps a YOLO model in GPU memory and returns an instance label map for one RGB image"""
    def __init__(self, path, cfg):
        from ultralytics import YOLO
        self.m, self.cfg = YOLO(path), cfg

    def __call__(self, rgb, conf=None, iou=None, min_area=None):
        import torch
        c = self.cfg; H, W = rgb.shape[:2]
        imgsz = int(min(MAX_IMGSZ * 2, math.ceil(max(H, W) / 32) * 32))
        t0 = time.time()
        r = self.m.predict(rgb[..., ::-1].copy(), imgsz=imgsz, conf=conf or c.get('conf', .25), iou=iou or c.get('iou', .6),
                           max_det=c.get('maxDet', 1000), retina_masks=True, verbose=False)[0]
        lab = np.zeros((H, W), np.int32); n = 0; scores = []
        if r.masks is not None and len(r.masks):
            ms = r.masks.data.cpu().numpy() > .5; sc = r.boxes.conf.cpu().numpy()
            for k in np.argsort(-sc):
                px = ms[k] & (lab == 0)
                if px.sum() < (min_area or c.get('minArea', 4)): continue
                n += 1; lab[px] = n; scores.append(float(sc[k]))
        ms_ = (time.time() - t0) * 1000
        return lab, n, (float(np.mean(scores)) if scores else 0.0), ms_


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('zips', nargs='+'); ap.add_argument('--out', default='.')
    ap.add_argument('--size', default='s', choices=['n', 's', 'm', 'l', 'x'], help='YOLO26-seg model size')
    ap.add_argument('--epochs', type=int, default=60); ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--scale', type=float, default=0.0, help='working scale (0 = auto: median ear ~16 px)')
    ap.add_argument('--aug', type=float, default=0.6); ap.add_argument('--scale-jit', type=float, default=0.5)
    ap.add_argument('--val', type=float, default=0.15); ap.add_argument('--label', default='wheat')
    ap.add_argument('--seed', type=int, default=1); ap.add_argument('--workers', type=int, default=min(8, os.cpu_count() or 2))
    return ap


if __name__ == '__main__':
    run(build_parser().parse_args(), log=lambda m: print(m, flush=True))
