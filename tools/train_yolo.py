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
import argparse, io, json, math, os, random, re, shutil, time, zipfile
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')  # less fragmentation on long runs
import numpy as np
from PIL import Image

EAR_TARGET = 32.0        # median ear sqrt(area) in px at working scale. YOLO-seg predicts masks on a 1/4-resolution
                         # prototype grid: at 16 px an ear was ~4 grid cells across, giving blocky, broken-up masks
MAX_IMGSZ = 1280


# ---------------------------------------------------------------- dataset sources: .zip files or extracted folders
class Source:
    """images/ + instances/ (+ meta/) inside a .zip or a folder"""
    def __init__(self, path):
        self.path = path; self.zip = None
        if os.path.isdir(path):
            names = {os.path.relpath(os.path.join(r, f), path).replace(os.sep, '/') for r, _, fs in os.walk(path) for f in fs}
        else:
            self.zip = zipfile.ZipFile(path); names = set(self.zip.namelist())
        # the layout may sit inside one folder (macOS "Compress"); images may be PNG or JPEG
        names = {n for n in names if '__MACOSX/' not in n}
        m = next((re.match(r'^(.*?)images/[^/]+\.(png|jpe?g)$', n, re.I) for n in sorted(names) if re.match(r'^(.*?)images/[^/]+\.(png|jpe?g)$', n, re.I)), None)
        self.root = m.group(1) if m else ''
        names = {n[len(self.root):] for n in names if n.startswith(self.root)}
        self.img = {}
        for n in names:
            mm = re.match(r'^images/([^/]+)\.(png|jpe?g)$', n, re.I)
            if mm and f'instances/{mm.group(1)}.png' in names: self.img[mm.group(1)] = n
        self.bases = sorted(self.img)
        self.meta = {n[5:-5] for n in names if n.startswith('meta/') and n.endswith('.json')}

    def read(self, name):
        name = self.root + name
        if self.zip is None:
            with open(os.path.join(self.path, name), 'rb') as f: return f.read()
        return self.zip.read(name)

    def load(self, base):
        rgb = Image.open(io.BytesIO(self.read(self.img.get(base, f'images/{base}.png')))).convert('RGB')
        m = np.asarray(Image.open(io.BytesIO(self.read(f'instances/{base}.png'))).convert('RGB')).astype(np.uint32)
        return rgb, m[..., 0] | (m[..., 1] << 8) | (m[..., 2] << 16), self.gsd(base)['gsd']

    def gsd(self, base):
        """ear-plane resolution (gsd_canopy_mm) when the meta has it, else ground resolution"""
        out = dict(gsd=None, ground=None, h=None, kind='ground')
        if base in self.meta:
            try:
                cam = json.loads(self.read(f'meta/{base}.json'))['camera']
                out.update(ground=cam.get('gsd_ground_mm'), h=cam.get('canopy_height_m'), gsd=cam.get('gsd_canopy_mm') or cam.get('gsd_ground_mm'),
                           kind='canopy' if cam.get('gsd_canopy_mm') else 'ground')
            except Exception: pass
        return out


def ear_size(ids):
    _, c = np.unique(ids[ids > 0], return_counts=True); c = c[c >= 3]
    return float(np.median(np.sqrt(c))) if len(c) else float('nan')


def polygons(ids):
    """one outline per ear; linear in image size (each ear is processed inside its own bounding box)"""
    import cv2
    from scipy import ndimage
    _, lab = np.unique(ids, return_inverse=True); lab = lab.reshape(ids.shape).astype(np.int32)
    if ids.flat[0] != 0 and not (ids == 0).any(): lab += 1   # no background pixel at all: keep labels > 0
    out = []
    for k, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None or not ids[sl][lab[sl] == k].any(): continue
        m = (lab[sl] == k).astype(np.uint8)
        if m.sum() < 4: continue
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=(sl[1].start, sl[0].start))
        if not cs: continue
        c = max(cs, key=cv2.contourArea).reshape(-1, 2)
        if len(c) < 3:
            x0, y0 = c.min(0); x1, y1 = c.max(0) + 1; c = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        out.append(c)
    return out


_W = {}
def _init(srcs, root, scale, ref):
    _W.update(srcs=[Source(p) for p in srcs], root=root, scale=scale, ref=ref)


def _convert(task):
    si, base, split = task
    try:
        rgb, ids, gsd = _W['srcs'][si].load(base)
    except Exception as e:
        return ('skip', base, str(e))
    root = _W['root']; ref = _W['ref']
    scale = _W['scale'] * (float(np.clip(gsd / ref, 0.25, 4.0)) if gsd and ref else 1.0)  # common ear-plane resolution
    W, H = rgb.size; w, h = max(32, round(W * scale)), max(32, round(H * scale))
    if (w, h) != (W, H):
        rgb = rgb.resize((w, h), Image.BILINEAR)
        ys = np.minimum(H - 1, ((np.arange(h) + .5) * H / h).astype(int)); xs = np.minimum(W - 1, ((np.arange(w) + .5) * W / w).astype(int))
        ids = ids[ys][:, xs]
    # images resampled up for a common ear-plane resolution can exceed the training size: tile them instead of letting
    # YOLO shrink them (which would undo the resolution matching)
    nx, ny = math.ceil(w / MAX_IMGSZ), math.ceil(h / MAX_IMGSZ); out = []
    for ty in range(ny):
        for tx in range(nx):
            x0, x1 = tx * w // nx, (tx + 1) * w // nx; y0, y1 = ty * h // ny, (ty + 1) * h // ny
            name = f'{si}_{base}' + (f'_t{ty}{tx}' if nx * ny > 1 else '')
            t_ids = ids[y0:y1, x0:x1]; tw, th = x1 - x0, y1 - y0
            rgb.crop((x0, y0, x1, y1)).save(f'{root}/images/{split}/{name}.jpg', quality=95)
            with open(f'{root}/labels/{split}/{name}.txt', 'w') as f:
                for p in polygons(t_ids):
                    f.write('0 ' + ' '.join(f'{x / tw:.5f} {y / th:.5f}' for x, y in p) + '\n')
            out.append((max(tw, th), ear_size(t_ids), gsd, split))
    return out


def build_dataset(srcs, root, scale=0.0, val=0.15, seed=1, log=print):
    from multiprocessing import get_context
    shutil.rmtree(root, ignore_errors=True)
    S = [Source(p) for p in srcs]
    tasks = [(si, b) for si, s_ in enumerate(S) for b in s_.bases]
    if not tasks: raise ValueError('No images/ + instances/ pairs found in the dataset.')
    gm = {(si, b): S[si].gsd(b) for si, b in tasks}
    gl = sorted(g['gsd'] for g in gm.values() if g['gsd']); ref = gl[len(gl) // 2] if gl else None
    norm = lambda g: float(np.clip(g / ref, 0.25, 4.0)) if g and ref else 1.0
    rr = sorted(g['gsd'] / g['ground'] for g in gm.values() if g['kind'] == 'canopy' and g['ground']); hh = sorted(g['h'] for g in gm.values() if g['h'] is not None)
    gsd_info = dict(gsdKind='canopy' if gm and all(g['kind'] == 'canopy' for g in gm.values()) else 'ground', canopyRatio=rr[len(rr) // 2] if rr else 1.0, canopyH=hh[len(hh) // 2] if hh else None)
    # ear size from a spread of images; images without ears (e.g. early dates, bare soil) are skipped, more are probed
    # until 12 with ears are found
    probe, tried, failed = [], 0, []
    for si, b in tasks[:: max(1, len(tasks) // 120)]:
        try: e = ear_size(S[si].load(b)[1]); tried += 1
        except Exception as ex: failed.append(f'{b}: {ex}'); continue
        if np.isfinite(e): probe.append(e * norm(gm[(si, b)]['gsd']))
        if len(probe) >= 12: break
    if not scale:
        if not probe:
            raise ValueError(f'no ears in the training masks: {tried} of the images checked have no labelled ears'
                             + (f' and {len(failed)} could not be read (e.g. {failed[0]})' if failed else '')
                             + ' — generate data at a growth stage with ears (BBCH ≥ 51), or check instances/*.png (24-bit ids, 0 = background)')
        e0 = float(np.median(probe)); scale = float(np.clip(round(EAR_TARGET / e0 * 20) / 20, 0.25, 2.0))
        log(f'median ear {e0:.1f} px in {len(probe)} probed images → working scale x{scale:.2f}')
    random.Random(seed).shuffle(tasks); nv = max(1, round(len(tasks) * val))
    for sp in ('train', 'val'):
        os.makedirs(f'{root}/images/{sp}', exist_ok=True); os.makedirs(f'{root}/labels/{sp}', exist_ok=True)
    jobs = [(si, b, 'val' if i < nv else 'train') for i, (si, b) in enumerate(tasks)]
    n_proc = max(1, min(16, os.cpu_count() or 2)); res = []; t0 = time.time()
    log(f'converting {len(jobs)} images to YOLO format on {n_proc} CPU cores (scale x{scale:.2f})…')
    with get_context('fork').Pool(n_proc, initializer=_init, initargs=(srcs, root, scale, ref)) as pool:
        skipped = []
        for k, r in enumerate(pool.imap_unordered(_convert, jobs, chunksize=8), 1):
            if r[0] == 'skip': skipped.append(r[1]); continue
            res.extend(r)
            if k % 250 == 0 or k == len(jobs):
                el = time.time() - t0; log(f'converted {k}/{len(jobs)} · {el:.0f} s, ~{el / k * (len(jobs) - k):.0f} s left')
    if skipped: log(f'skipped {len(skipped)} unreadable image(s), e.g. {skipped[0]}')
    if not res: raise ValueError('none of the images could be read')
    with open(f'{root}/data.yaml', 'w') as f:
        f.write(f'path: {root}\ntrain: images/train\nval: images/val\nnames:\n  0: ear\n')
    sizes = [r[0] for r in res]; gsds = sorted(r[2] for r in res if r[2])
    imgsz = int(min(MAX_IMGSZ, math.ceil(max(sizes) / 32) * 32))
    nv = sum(1 for r in res if r[3] == 'val')  # counted in tiles
    ep = [r[1] for r in res if np.isfinite(r[1])]
    info = dict(scale=scale, imgsz=imgsz, earPx=float(np.median(ep)) if ep else 0.0, n=len(res), nVal=nv,
                trainGsdMM=ref, **gsd_info)
    log(f"{len(res)} training images/tiles ({len(res) - nv} train / {nv} val) · image size {imgsz} · median ear {info['earPx']:.1f} px")
    return info


def run(A, log=print, stop=lambda: False, on_epoch=None, on_preview=None):
    from ultralytics import YOLO
    import torch
    root = os.path.join(A.out, 'yolo_ds'); os.makedirs(A.out, exist_ok=True)
    info = build_dataset(A.zips, root, A.scale, A.val, A.seed, log)
    def make_cfg(model_name):
        return dict(kind='yolo', model=model_name, inputScale=info['scale'], imgsz=info['imgsz'], earPx=info['earPx'],
                    trainGsdMM=info['trainGsdMM'], gsdKind=info['gsdKind'], canopyRatio=info['canopyRatio'], canopyH=info['canopyH'], conf=0.25, iou=0.6, maxDet=1000, minArea=4, labelClass=A.label,
                    created=time.strftime('%Y-%m-%dT%H:%M:%S'), images=info['n'])
    if getattr(A, 'init', ''):
        if not os.path.exists(A.init): raise FileNotFoundError(f'start weights not found: {A.init}')
        weights = A.init; model = YOLO(weights)
        if getattr(model, 'task', 'segment') != 'segment': raise ValueError(f'{A.init} is a {model.task} model; a segmentation (-seg) model is needed')
        log(f'starting from your weights {os.path.basename(A.init)} ({len(model.names)} class(es): {", ".join(map(str, model.names.values()))})')
    else:
        weights = f'yolo26{A.size}-seg.pt'
        try:
            model = YOLO(weights)
        except Exception as e:
            log(f'{weights} unavailable ({e}); using yolo11{A.size}-seg.pt'); weights = f'yolo11{A.size}-seg.pt'; model = YOLO(weights)
    json.dump(make_cfg(os.path.basename(weights).replace('.pt', '')), open(os.path.join(A.out, 'cfg.json'), 'w'))
    _nl = lambda f: sum(1 for _ in open(f'{root}/labels/val/{os.path.splitext(f)[0]}.txt')) if os.path.exists(f'{root}/labels/val/{os.path.splitext(f)[0]}.txt') else 0
    vals = sorted(os.listdir(f'{root}/images/val'), key=lambda f: -_nl(f))[:2]   # the two validation images with the most ears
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
        if on_preview is not None and vals:
            try: on_preview(ep, _yolo_preview(tr, root, vals))
            except Exception as e: log(f'preview failed: {e}')
        if stop(): tr.stop = True; log('stopping — keeping the best weights so far')

    model.add_callback('on_fit_epoch_end', on_fit_epoch_end)
    # Memory: dense scenes (a 4-image mosaic can hold ~1000 ears) need the compact mask format:
    # overlap_mask=True keeps ONE index map per image instead of one full-size mask per ear, and
    # mask_ratio=4 stores targets at the prototype-mask resolution the loss uses anyway.
    batch = A.batch
    cpu = not torch.cuda.is_available()
    if cpu: batch = min(batch, int(os.environ.get('HH_CPU_BATCH', 2))); log(f'no GPU: training on the CPU with batch {batch} (slow)')
    while True:
        try:
            model.train(data=f'{root}/data.yaml', epochs=A.epochs, imgsz=info['imgsz'], batch=batch, device=0 if torch.cuda.is_available() else 'cpu',
                        project=A.out, name='run', exist_ok=True, plots=False, verbose=False, workers=A.workers, seed=A.seed,
                        patience=max(5, A.epochs // 4), overlap_mask=True, mask_ratio=4, max_det=1000, close_mosaic=max(1, A.epochs // 10),
                        degrees=90, flipud=0.5, fliplr=0.5, scale=A.scale_jit, hsv_h=0.02, hsv_s=0.5 * A.aug + 0.2, hsv_v=0.3 * A.aug + 0.1, cache=False if cpu else 'ram')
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
    cfg = make_cfg(os.path.basename(weights).replace('.pt', ''))
    zp = os.path.join(A.out, 'harvesthawk_model_yolo.zip')
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
        z.write(best, 'best.pt'); z.writestr('harvesthawk_model.json', json.dumps(cfg, indent=1))
        if onnx and os.path.exists(onnx): z.write(onnx, 'best.onnx')
    log('wrote ' + zp)
    return zp


def _yolo_preview(tr, root, vals):
    """predict the first validation images with this epoch's weights (last.pt) and draw the panels"""
    import cv2, preview
    from ultralytics import YOLO
    last = os.path.join(str(tr.save_dir), 'weights', 'last.pt')
    if not os.path.exists(last): return []
    m = YOLO(last); out = []
    for v in vals:
        rgb = np.asarray(Image.open(f'{root}/images/val/{v}').convert('RGB')); H, W = rgb.shape[:2]
        r = m.predict(rgb[..., ::-1].copy(), imgsz=int(math.ceil(max(H, W) / 32) * 32), conf=.1, max_det=1000, retina_masks=True, verbose=False)[0]
        lab = np.zeros((H, W), np.int32); heat = np.zeros((H, W), np.float32)
        if r.masks is not None and len(r.masks):
            ms = r.masks.data.cpu().numpy() > .5; sc = r.boxes.conf.cpu().numpy(); n = 0
            for k in np.argsort(-sc):
                heat = np.maximum(heat, ms[k] * sc[k])
                if sc[k] < .25: continue
                px = ms[k] & (lab == 0)
                if px.sum() >= 4: n += 1; lab[px] = n
        gt = np.zeros((H, W), np.int32)
        lp = f'{root}/labels/val/{os.path.splitext(v)[0]}.txt'
        if os.path.exists(lp):
            for k, line in enumerate(open(lp), 1):
                xy = np.array(line.split()[1:], float).reshape(-1, 2) * (W, H)
                cv2.fillPoly(gt, [xy.round().astype(np.int32)], k)
        out.append(preview.panels(rgb, lab, gt, heat))
    del m
    return out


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
    ap.add_argument('--scale', type=float, default=0.0, help='working scale (0 = auto: median ear ~32 px)')
    ap.add_argument('--aug', type=float, default=0.6); ap.add_argument('--scale-jit', type=float, default=0.5)
    ap.add_argument('--val', type=float, default=0.15); ap.add_argument('--label', default='wheat')
    ap.add_argument('--seed', type=int, default=1); ap.add_argument('--workers', type=int, default=min(8, os.cpu_count() or 2))
    ap.add_argument('--init', default='', help='start from these YOLO-seg weights (e.g. your own head model best.pt) instead of COCO-pretrained YOLO26')
    return ap


if __name__ == '__main__':
    run(build_parser().parse_args(), log=lambda m: print(m, flush=True))
