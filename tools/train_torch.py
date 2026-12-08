#!/usr/bin/env python3
"""HarvestHawk ear-segmentation trainer (PyTorch, GPU or CPU).

Trains the same U-Net the browser trains, on a HarvestHawk dataset .zip, typically
10-50x faster than in the browser on a GPU: NVIDIA (CUDA) or Apple silicon M1-M4 (MPS,
used automatically on a Mac with the standard `pip install torch`; no CUDA needed). It writes:

  harvesthawk_model_torch.zip   load it in Train & test -> step 5 "Load model"
  ear_unet.onnx                 for CPU/edge deployment with onnxruntime (NCHW, RGB in [0,1])

Usage:
  pip install torch pillow numpy onnx            # onnx only needed for the .onnx export
  python train_torch.py harvesthawk_dataset.zip --epochs 30
  python train_torch.py a.zip b.zip --width 24 --epochs 40 --device cuda

Options mirror the Train & test tab; see the Docs tab ("Train & test -> Python trainer").
"""
import argparse, inspect, io, json, math, os, platform, random, time, zipfile
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image

EAR_TARGET = 10.0  # median ear size (sqrt of pixel area) at working scale


# ---------------------------------------------------------------- data
def read_zip(path):
    """HarvestHawk dataset: a .zip or an extracted folder with images/ + instances/ (+ meta/)"""
    if os.path.isdir(path):
        names = {os.path.relpath(os.path.join(r, f), path).replace(os.sep, '/') for r, _, fs in os.walk(path) for f in fs}
        def rd(n):
            with open(os.path.join(path, n), 'rb') as f: return f.read()
    else:
        z = zipfile.ZipFile(path); names = set(z.namelist()); rd = z.read
    out = []
    for k in sorted(n for n in names if n.startswith('images/') and n.lower().endswith('.png')):
        base = k[7:-4]
        ins = f'instances/{base}.png'
        if ins not in names:
            continue
        gsd = gsd_ground = h = None; kind = 'ground'
        mk = f'meta/{base}.json'
        if mk in names:
            try:
                cam = json.loads(rd(mk))['camera']; gsd_ground = cam.get('gsd_ground_mm'); h = cam.get('canopy_height_m')
                gsd = cam.get('gsd_canopy_mm') or gsd_ground; kind = 'canopy' if cam.get('gsd_canopy_mm') else 'ground'
            except Exception: pass
        try:
            rgb = np.asarray(Image.open(io.BytesIO(rd(k))).convert('RGB'))
            m = np.asarray(Image.open(io.BytesIO(rd(ins))).convert('RGB')).astype(np.uint32)
        except Exception as e:
            print(f'skipping unreadable {base}: {e}', flush=True); continue
        ids = m[..., 0] | (m[..., 1] << 8) | (m[..., 2] << 16)
        out.append(dict(name=base, rgb=rgb, ids=ids, gsd=gsd, gsd_ground=gsd_ground, h=h, kind=kind))
    return out


def ear_size(ids):
    v, c = np.unique(ids[ids > 0], return_counts=True)
    c = c[c >= 3]
    return float(np.median(np.sqrt(c))) if len(c) else float('nan')


def rescale(s, f):
    H, W = s['ids'].shape
    w, h = max(16, round(W * f)), max(16, round(H * f))
    rgb = np.asarray(Image.fromarray(s['rgb']).resize((w, h), Image.BILINEAR))
    ys = np.minimum(H - 1, ((np.arange(h) + 0.5) * H / h).astype(int))
    xs = np.minimum(W - 1, ((np.arange(w) + 0.5) * W / w).astype(int))
    return dict(s, rgb=rgb, ids=s['ids'][ys][:, xs])


def targets(ids):
    fg = ids > 0
    b = np.zeros_like(fg)
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        sh = np.roll(ids, (dy, dx), (0, 1))
        if dy == 1: sh[0] = ids[0]
        if dy == -1: sh[-1] = ids[-1]
        if dx == 1: sh[:, 0] = ids[:, 0]
        if dx == -1: sh[:, -1] = ids[:, -1]
        b |= fg & (sh != ids)
    return np.stack([fg, b]).astype(np.float32)


def sample(s, C, a, jit, ear_bias, rng):
    """random crop with scale jitter, flips/rot90 and photometric augmentation (matches the browser)."""
    H, W = s['ids'].shape
    z = math.exp((rng.random() * 2 - 1) * math.log(1 + jit))
    span = C * z
    fgi = s.get('_fg')
    if fgi is None:
        fgi = s['_fg'] = np.flatnonzero(s['ids'])
    if rng.random() < ear_bias and len(fgi):
        p = fgi[rng.randrange(len(fgi))]; cy, cx = divmod(int(p), W)
    else:
        cx, cy = rng.random() * W, rng.random() * H
    x0 = min(max(cx - span / 2 + (rng.random() - .5) * span * .6, 0), max(0, W - span))
    y0 = min(max(cy - span / 2 + (rng.random() - .5) * span * .6, 0), max(0, H - span))
    g = (np.arange(C) + 0.5) * z - 0.5
    fx, fy = np.clip(x0 + g, 0, W - 1), np.clip(y0 + g, 0, H - 1)
    ix, iy = np.floor(fx).astype(int), np.floor(fy).astype(int)
    ax, ay = (fx - ix)[None, :, None], (fy - iy)[:, None, None]
    ix1, iy1 = np.minimum(ix + 1, W - 1), np.minimum(iy + 1, H - 1)
    im = s['rgb'].astype(np.float32) / 255
    x = ((im[iy][:, ix] * (1 - ax) + im[iy][:, ix1] * ax) * (1 - ay) + (im[iy1][:, ix] * (1 - ax) + im[iy1][:, ix1] * ax) * ay)
    ids = s['ids'][np.rint(fy).astype(int)][:, np.rint(fx).astype(int)]
    if rng.random() < .5: x, ids = x.transpose(1, 0, 2), ids.T
    if rng.random() < .5: x, ids = x[:, ::-1], ids[:, ::-1]
    if rng.random() < .5: x, ids = x[::-1], ids[::-1]
    if rng.random() < .35 * a:  # 3x3 box blur
        p = np.pad(x, ((1, 1), (1, 1), (0, 0)), mode='edge')
        x = sum(p[dy:dy + C, dx:dx + C] for dy in range(3) for dx in range(3)) / 9
    r = lambda k: 1 + (rng.random() - .5) * k * a
    L = (x * [.299, .587, .114]).sum(2, keepdims=True)
    x = L + (x - L) * r(.8)
    x = ((x * [r(.2), r(.2), r(.2)] - .5) * r(.6) + .5) * r(.6)
    x = x + (np.random.rand(*x.shape) - .5) * .04 * a * rng.random()
    x = np.clip(x, 0, 1) ** math.exp((rng.random() - .5) * .5 * a)
    return np.ascontiguousarray(x.transpose(2, 0, 1), np.float32), targets(np.ascontiguousarray(ids))


class Crops(torch.utils.data.IterableDataset):
    """endless random training crops; module-level so DataLoader workers can pickle it (macOS/Windows use spawn)."""
    def __init__(s, tr, C, aug, jit, ear_bias, seed):
        super().__init__(); s.tr, s.C, s.aug, s.jit, s.eb, s.seed = tr, C, aug, jit, ear_bias, seed
    def __iter__(s):
        wi = torch.utils.data.get_worker_info(); rng = random.Random(s.seed * 7919 + (wi.id if wi else 0) + int(time.time() * 1e3))
        np.random.seed(rng.randrange(2 ** 31))
        while True: yield sample(s.tr[rng.randrange(len(s.tr))], s.C, s.aug, s.jit, s.eb, rng)


class GPUBatcher:
    """Builds augmented training batches directly on the training device (GPU): all images live
    in device memory, crops/zoom/flip/rotation are one grid_sample call, colour jitter, blur,
    noise and targets are tensor ops. Matches sample() / the browser augmentation."""
    def __init__(s, tr, C, aug, jit, ear_bias, dev, seed=1):
        s.C, s.aug, s.jit, s.eb, s.dev = C, aug, jit, ear_bias, dev
        s.g = torch.Generator(device='cpu').manual_seed(seed)
        Hm = max(t['ids'].shape[0] for t in tr); Wm = max(t['ids'].shape[1] for t in tr); N = len(tr)
        img = torch.zeros(N, 4, Hm, Wm, dtype=torch.uint8); ids = torch.zeros(N, 1, Hm, Wm, dtype=torch.float32)
        fg_idx, fg_off = [], [0]
        for i, t in enumerate(tr):
            H, W = t['ids'].shape
            img[i, :3, :H, :W] = torch.from_numpy(np.ascontiguousarray(t['rgb'].transpose(2, 0, 1))); img[i, 3, :H, :W] = 255
            ids[i, 0, :H, :W] = torch.from_numpy(t['ids'].astype(np.float32))  # ids < 2^24 are exact in float32
            f = np.flatnonzero(t['ids']); fg_idx.append(torch.from_numpy(f)); fg_off.append(fg_off[-1] + len(f))
        s.img, s.ids = img.to(dev), ids.to(dev)
        s.WH = torch.tensor([[t['ids'].shape[1], t['ids'].shape[0]] for t in tr], dtype=torch.float32)
        s.fg_idx = torch.cat(fg_idx) if fg_idx else torch.zeros(0, dtype=torch.long); s.fg_off = torch.tensor(fg_off)
        s.N, s.Hm, s.Wm = N, Hm, Wm
        u = torch.arange(C, dtype=torch.float32, device=dev) + 0.5
        s.u = u

    def rand(s, *shape): return torch.rand(*shape, generator=s.g)

    @torch.no_grad()
    def __call__(s, B):
        C, a, dev = s.C, s.aug, s.dev
        b = torch.randint(0, s.N, (B,), generator=s.g); W, H = s.WH[b, 0], s.WH[b, 1]
        z = torch.exp((s.rand(B) * 2 - 1) * math.log(1 + s.jit)); span = C * z
        cx, cy = s.rand(B) * W, s.rand(B) * H
        n_fg = s.fg_off[b + 1] - s.fg_off[b]; use = (s.rand(B) < s.eb) & (n_fg > 0)
        if use.any():
            k = s.fg_off[b] + (s.rand(B) * n_fg.clamp(min=1)).long().clamp(max=(n_fg - 1).clamp(min=0))
            p = s.fg_idx[k.clamp(max=max(0, len(s.fg_idx) - 1))].float() if len(s.fg_idx) else torch.zeros(B)
            cx = torch.where(use, p % W, cx); cy = torch.where(use, torch.div(p, W, rounding_mode='floor'), cy)
        x0 = (cx - span / 2 + (s.rand(B) - .5) * span * .6).clamp(min=0); x0 = torch.minimum(x0, (W - span).clamp(min=0))
        y0 = (cy - span / 2 + (s.rand(B) - .5) * span * .6).clamp(min=0); y0 = torch.minimum(y0, (H - span).clamp(min=0))
        # sampling grid in source pixels, then flips / transpose per sample
        uu = s.u.view(1, 1, C).expand(B, C, C); vv = s.u.view(1, C, 1).expand(B, C, C)
        rot = (s.rand(B) < .5).to(dev).view(B, 1, 1); fx_ = (s.rand(B) < .5).to(dev).view(B, 1, 1); fy_ = (s.rand(B) < .5).to(dev).view(B, 1, 1)
        uu, vv = torch.where(rot, vv, uu), torch.where(rot, uu, vv)
        uu = torch.where(fx_, C - uu, uu); vv = torch.where(fy_, C - vv, vv)
        zd, x0d, y0d = z.to(dev).view(B, 1, 1), x0.to(dev).view(B, 1, 1), y0.to(dev).view(B, 1, 1)
        sx, sy = x0d + uu * zd, y0d + vv * zd                      # continuous source coordinates (pixel edges)
        grid = torch.stack([sx / s.Wm * 2 - 1, sy / s.Hm * 2 - 1], -1)
        bd = b.to(dev)
        im = F.grid_sample(s.img[bd].float() / 255, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
        idm = F.grid_sample(s.ids[bd], grid, mode='nearest', padding_mode='zeros', align_corners=False)[:, 0]
        valid = (im[:, 3:4] > .5).float(); x = im[:, :3] * valid + .3 * (1 - valid)
        # photometric augmentation
        r = lambda k: (1 + (s.rand(B) - .5) * k * a).to(dev).view(B, 1, 1, 1)
        blur = (s.rand(B) < .35 * a).to(dev).view(B, 1, 1, 1)
        x = torch.where(blur, F.avg_pool2d(x, 3, 1, 1, count_include_pad=False), x)
        L = (x * torch.tensor([.299, .587, .114], device=dev).view(1, 3, 1, 1)).sum(1, keepdim=True)
        x = L + (x - L) * r(.8)
        tint = (1 + (s.rand(B, 3) - .5) * .2 * a).to(dev).view(B, 3, 1, 1)
        x = ((x * tint - .5) * r(.6) + .5) * r(.6)
        x = x + (torch.rand(x.shape, device=dev) - .5) * (.04 * a * s.rand(B)).to(dev).view(B, 1, 1, 1)
        x = x.clamp(0, 1) ** torch.exp((s.rand(B) - .5) * .5 * a).to(dev).view(B, 1, 1, 1)
        # targets: ear foreground + 4-neighbour instance boundary
        fg = idm > 0; pad = F.pad(idm.unsqueeze(1), (1, 1, 1, 1), mode='replicate')[:, 0]
        bnd = fg & ((pad[:, 1:-1, :-2] != idm) | (pad[:, 1:-1, 2:] != idm) | (pad[:, :-2, 1:-1] != idm) | (pad[:, 2:, 1:-1] != idm))
        return x.contiguous(), torch.stack([fg, bnd], 1).float()


# ---------------------------------------------------------------- model (mirrors buildModel() in the app, layer for layer)
class CBR(nn.Module):
    def __init__(s, i, o, stride=1):
        super().__init__(); s.stride = stride
        s.conv = nn.Conv2d(i, o, 3, stride, 1 if stride == 1 else 0, bias=False)
        s.bn = nn.BatchNorm2d(o, eps=1e-3, momentum=0.1)
    def forward(s, x):
        if s.stride == 2: x = F.pad(x, (0, 1, 0, 1))  # TF 'same' padding for stride 2
        return F.relu(s.bn(s.conv(x)))


def up2(x):  # TF.js upSampling2d bilinear (align_corners=False, no half-pixel centres)
    def ax(t, d):
        n = t.shape[d]; nxt = torch.cat([t.narrow(d, 1, n - 1), t.narrow(d, n - 1, 1)], d)
        return torch.stack([t, (t + nxt) / 2], d + 1).flatten(d, d + 1)
    return ax(ax(x, 2), 3)


class EarUNet(nn.Module):
    def __init__(s, w=16):
        super().__init__()
        f1, f2, f3, f4 = w, round(w * 1.5), w * 2, w * 3
        s.f = (f1, f2, f3, f4)
        L = [CBR(3, f1), CBR(f1, f1), CBR(f1, f2, 2), CBR(f2, f2), CBR(f2, f3, 2), CBR(f3, f3),
             CBR(f3, f4, 2), CBR(f4, f4), CBR(f4, f4), CBR(f4 + f3, f3), CBR(f3 + f2, f2), CBR(f2 + f1, f1)]
        s.L = nn.ModuleList(L)  # index n == layer 'conv{n}' / 'bn{n}' in the browser model
        s.out = nn.Conv2d(f1, 2, 1); nn.init.constant_(s.out.bias, -2.0)
    def forward(s, x):
        L = s.L
        e1 = L[1](L[0](x)); e2 = L[3](L[2](e1)); e3 = L[5](L[4](e2)); e4 = L[8](L[7](L[6](e3)))
        d3 = L[9](torch.cat([up2(e4), e3], 1)); d2 = L[10](torch.cat([up2(d3), e2], 1)); d1 = L[11](torch.cat([up2(d2), e1], 1))
        return torch.sigmoid(s.out(d1))


def loss_fn(p, t):
    p = p.clamp(1e-6, 1 - 1e-6); pF, pB = p[:, :1], p[:, 1:]; tF, tB = t[:, :1], t[:, 1:]
    bceF = -(tF * pF.log() + (1 - tF) * (1 - pF).log()).mean()
    inter = (tF * pF).sum((1, 2, 3)); den = tF.sum((1, 2, 3)) + pF.sum((1, 2, 3))
    dice = (1 - (2 * inter + 1) / (den + 1)).mean()
    bceB = -(4 * tB * pB.log() + (1 - tB) * (1 - pB).log()).mean()
    return bceF + dice + 0.5 * bceB


# ---------------------------------------------------------------- export
def export_tfjs(model, cfg, path):
    man, buf = [], []
    def add(layer, t, perm=None):
        a = t.detach().cpu().float()
        if perm: a = a.permute(*perm)
        a = a.contiguous().numpy(); man.append(dict(layer=layer, shape=list(a.shape))); buf.append(a.ravel())
    for n, m in enumerate(model.L):
        add(f'conv{n}', m.conv.weight, (2, 3, 1, 0))  # OIHW -> HWIO
        for t in (m.bn.weight, m.bn.bias, m.bn.running_mean, m.bn.running_var): add(f'bn{n}', t)
    add('ear_fg_boundary', model.out.weight, (2, 3, 1, 0)); add('ear_fg_boundary', model.out.bias)
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('weights.bin', np.concatenate(buf).astype('<f4').tobytes())
        z.writestr('weights_manifest.json', json.dumps(man))
        z.writestr('harvesthawk_model.json', json.dumps(cfg, indent=1))


def decode_count(prob, thr=0.5, thrb=0.5, min_area=6):
    """quick count for validation logging (the browser uses the full bottom-up decoder)."""
    from scipy import ndimage
    fg = prob[0] > thr; core = fg & (prob[1] < thrb)
    lab, n = ndimage.label(core)
    if n == 0: return 0
    sizes = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
    return int((sizes >= min_area).sum())


# ---------------------------------------------------------------- main
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('zips', nargs='+'); ap.add_argument('--out', default='.')
    ap.add_argument('--scale', type=float, default=0.0, help='working scale (0 = auto: median ear ~10 px)')
    ap.add_argument('--width', type=int, default=16); ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--steps', type=int, default=300, help='steps per epoch'); ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--crop', type=int, default=256); ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--aug', type=float, default=0.6); ap.add_argument('--scale-jit', type=float, default=0.5)
    ap.add_argument('--ear-bias', type=float, default=0.7); ap.add_argument('--val', type=float, default=0.15)
    ap.add_argument('--label', default='wheat'); ap.add_argument('--device', default='auto'); ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--workers', type=int, default=min(8, os.cpu_count() or 2))
    ap.add_argument('--loader', default='auto', choices=['auto', 'gpu', 'cpu'], help='where training batches are built: gpu = on the training device (fastest on a GPU), cpu = worker processes; auto picks gpu whenever training on a GPU')
    ap.add_argument('--no-amp', action='store_true', help='disable float16 mixed precision on CUDA')
    return ap


def run(A, log=print, stop=lambda: False, on_epoch=None, on_preview=None):
    """train; log(str) for messages, stop() -> True to end early (best weights kept), on_epoch(dict) per epoch."""
    random.seed(A.seed); np.random.seed(A.seed); torch.manual_seed(A.seed)
    os.makedirs(A.out, exist_ok=True)
    apple_mps = torch.backends.mps.is_available() and platform.machine() == 'arm64'  # MPS on Intel-Mac AMD GPUs is unreliable: opt in with --device mps
    dev = A.device if A.device != 'auto' else ('cuda' if torch.cuda.is_available() else 'mps' if apple_mps else 'cpu')
    if dev == 'cpu': torch.set_num_threads(os.cpu_count() or 4)

    data = [s for z in A.zips for s in read_zip(z)]
    if not data: raise ValueError('No images/ + instances/ pairs found — pass HarvestHawk dataset .zip files.')
    # one common ear-plane resolution for all flight altitudes (same as the browser trainer and the test step)
    gsds = sorted(s['gsd'] for s in data if s['gsd']); train_gsd = gsds[len(gsds) // 2] if gsds else None
    gsd_kind = 'canopy' if all(s['kind'] == 'canopy' for s in data) else 'ground'
    rr = sorted(s['gsd'] / s['gsd_ground'] for s in data if s['kind'] == 'canopy' and s['gsd_ground']); canopy_ratio = rr[len(rr) // 2] if rr else 1.0
    hh = sorted(s['h'] for s in data if s['h'] is not None); canopy_h = hh[len(hh) // 2] if hh else None
    norm = lambda s: float(np.clip(s['gsd'] / train_gsd, 0.25, 4.0)) if s['gsd'] and train_gsd else 1.0
    e0 = np.nanmedian([ear_size(s['ids']) * norm(s) for s in data[:12]])
    scale = A.scale or float(np.clip(round(EAR_TARGET / e0 * 20) / 20, 0.25, 1.0))
    data = [rescale(s, scale * norm(s)) if abs(scale * norm(s) - 1) > 1e-6 else s for s in data]
    ear_px = float(np.nanmedian([ear_size(s['ids']) for s in data]))
    random.shuffle(data); nv = max(1, round(len(data) * A.val)); val, tr = data[:nv], data[nv:] or data[:nv]
    log(f'{len(data)} images ({len(tr)} train / {len(val)} val) · scale x{scale:.2f} · median ear {ear_px:.1f} px · device {dev}')

    C = min(A.crop, *[max(s['ids'].shape) for s in tr]) & ~7
    if A.loader == 'gpu' or (A.loader == 'auto' and dev != 'cpu'):
        batcher = GPUBatcher(tr, C, A.aug, A.scale_jit, A.ear_bias, dev, A.seed); next_batch = lambda: batcher(A.batch)
        log(f'augmentation on {dev} ({batcher.img.numel() / 1e6:.0f} M bytes of images in device memory)')
    else:
        dl = iter(torch.utils.data.DataLoader(Crops(tr, C, A.aug, A.scale_jit, A.ear_bias, A.seed), batch_size=A.batch, num_workers=A.workers, pin_memory=dev == 'cuda', persistent_workers=A.workers > 0))
        next_batch = lambda: [t.to(dev, non_blocking=True) for t in next(dl)]
    amp = dev == 'cuda' and not A.no_amp
    scaler = torch.amp.GradScaler('cuda') if amp else None

    model = EarUNet(A.width).to(dev)
    log(f'{sum(p.numel() for p in model.parameters()):,} parameters')
    opt = torch.optim.AdamW(model.parameters(), lr=A.lr, weight_decay=1e-4)
    total = A.epochs * A.steps; sched = torch.optim.lr_scheduler.OneCycleLR(opt, A.lr, total_steps=total, pct_start=min(0.3, max(0.1, 3 / total)))
    best, best_state, t0 = -1, None, time.time()
    if dev == 'cuda': log(f'GPU: {torch.cuda.get_device_name(0)}')
    for ep in range(A.epochs):
        if stop(): log('stopped — keeping the best weights so far'); break
        model.train(); ls = 0
        for st in range(A.steps):
            if stop(): break
            x, y = next_batch()
            opt.zero_grad(set_to_none=True)
            if amp:
                with torch.autocast('cuda', dtype=torch.float16):
                    out = model(x)
                loss = loss_fn(out.float(), y); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            else:
                loss = loss_fn(model(x), y); loss.backward(); opt.step()
            sched.step(); ls += loss.detach()
        model.eval(); inter = uni = 0; cerr = []; prev = []
        pick = {id(x) for x in sorted(val, key=lambda t: -int((t['ids'] > 0).sum()))[:2]}  # the two validation images with the most ear pixels
        with torch.no_grad():
            for s in val:
                H, W = s['ids'].shape; Hp, Wp = -(-H // 8) * 8, -(-W // 8) * 8
                x = torch.zeros(1, 3, Hp, Wp); x[0, :, :H, :W] = torch.from_numpy(s['rgb'].transpose(2, 0, 1).astype(np.float32) / 255)
                p = model(x.to(dev))[0, :, :H, :W].cpu().numpy(); fg = p[0] > .5; gt = s['ids'] > 0
                inter += (fg & gt).sum(); uni += (fg | gt).sum()
                cerr.append(abs(decode_count(p) - len(np.unique(s['ids'][gt]))))
                if on_preview is not None and len(prev) < 2 and id(s) in pick:
                    from scipy import ndimage
                    lab, _ = ndimage.label(fg & (p[1] < .5)); prev.append((s['rgb'], lab, s['ids'], p[0]))
        iou = inter / max(1, uni); el = time.time() - t0
        ls = float(ls)
        if on_epoch: on_epoch(dict(epoch=ep + 1, epochs=A.epochs, loss=ls / A.steps, iou=float(iou), mae=float(np.mean(cerr)), minutes=el / 60, left=el / (ep + 1) * (A.epochs - ep - 1) / 60))
        log(f'epoch {ep + 1}/{A.epochs} · loss {ls / A.steps:.3f} · val IoU {iou * 100:.1f} % · count MAE {np.mean(cerr):.1f} · {el / 60:.1f} min, ~{el / (ep + 1) * (A.epochs - ep - 1) / 60:.1f} min left')
        if on_preview is not None and prev:
            try:
                import preview; on_preview(ep + 1, [preview.panels(*x) for x in prev])
            except Exception as e: log(f'preview failed: {e}')
        if iou > best:
            best, best_state = iou, {k: v.detach().clone() for k, v in model.state_dict().items()}
            try:  # best-so-far model, so testing works while training continues or after Stop
                m2 = EarUNet(A.width); m2.load_state_dict({k: v.cpu() for k, v in best_state.items()}); m2.eval()
                export_tfjs(m2, dict(kind='torch', arch='conv', width=A.width, inputScale=scale, crop=C, trainGsdMM=train_gsd, gsdKind=gsd_kind, canopyRatio=canopy_ratio, canopyH=canopy_h, earPx=ear_px, thrFg=0.5, thrB=0.5, minArea=6,
                                     labelClass=A.label, created=time.strftime('%Y-%m-%dT%H:%M:%S'), val=dict(iou=float(best)), epoch=ep + 1, partial=True),
                            os.path.join(A.out, 'best_partial.zip'))
            except Exception as e: log(f'snapshot failed: {e}')
    os.makedirs(A.out, exist_ok=True)
    if best_state is None: raise RuntimeError('stopped before the first epoch finished — nothing to save')
    model.load_state_dict(best_state); model.eval().cpu()

    os.makedirs(A.out, exist_ok=True)
    cfg = dict(kind='torch', arch='conv', width=A.width, inputScale=scale, crop=C, trainGsdMM=train_gsd, gsdKind=gsd_kind, canopyRatio=canopy_ratio, canopyH=canopy_h, earPx=ear_px,
               thrFg=0.5, thrB=0.5, minArea=6, labelClass=A.label, params=sum(p.numel() for p in model.parameters()),
               created=time.strftime('%Y-%m-%dT%H:%M:%S'), val=dict(iou=float(best)), scaleJit=A.scale_jit)
    zp = os.path.join(A.out, 'harvesthawk_model_torch.zip'); export_tfjs(model, cfg, zp); log('wrote ' + zp)
    try:
        op = os.path.join(A.out, 'ear_unet.onnx')
        torch.onnx.export(model, torch.zeros(1, 3, 256, 256), op, input_names=['rgb'], output_names=['ear_fg_boundary'],
                          dynamic_axes={'rgb': {2: 'h', 3: 'w'}, 'ear_fg_boundary': {2: 'h', 3: 'w'}}, opset_version=17,
                          **({'dynamo': False} if 'dynamo' in inspect.signature(torch.onnx.export).parameters else {}))
        log(f'wrote {op} (input NCHW RGB in [0,1], H and W divisible by 8)')
    except Exception as e:
        log(f'ONNX export skipped: {e}')
    return zp


def main():
    run(build_parser().parse_args(), log=lambda m: print(m, flush=True))


if __name__ == '__main__':
    main()
