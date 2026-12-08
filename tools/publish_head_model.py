#!/usr/bin/env python3
"""Publish your head-segmentation model with the HarvestHawk site. It is then part of HarvestHawk:

  * every visitor's browser loads it when the page opens (ONNX, kept in the browser, re-downloaded only when a new
    version is published) and uses it for head measurement in matching, for testing and to label real photos;
  * the Colab GPU server downloads the .pt and uses it as the start weights for YOLO training.

  pip install ultralytics onnx onnxslim
  python tools/publish_head_model.py best.pt --license "AGPL-3.0 (Ultralytics YOLO11)" --credit "GWHD (CC BY 4.0), PLEN drone images"
  git add dist/models && git commit -m "Publish head model" && git push      # Cloudflare redeploys

Both files are split into parts below Cloudflare's 25 MiB static-asset limit (dist/models/heads-<hash>.onnx.partN,
heads-<hash>.pt.partN); dist/models/heads.json lists them. Old parts are removed. --remove unpublishes.
"""
import argparse, glob, hashlib, json, os, shutil, sys, tempfile

PART = 20 << 20  # 20 MiB


def split(data, out, stem):
    parts = []
    for i in range(0, len(data), PART):
        fn = f'{stem}.part{i // PART}'
        with open(os.path.join(out, fn), 'wb') as f: f.write(data[i:i + PART])
        parts.append(fn)
    return parts


def publish(pt, out='dist/models', license='', credit='', imgsz=None):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import export_head_model
    from ultralytics import YOLO
    m = YOLO(pt)
    if m.task != 'segment': raise SystemExit(f'{pt} is a {m.task} model; a segmentation (-seg) model is needed')
    a = getattr(m.model, 'args', {}) or {}; isz = imgsz or (a.get('imgsz', 1024) if not isinstance(a.get('imgsz'), (list, tuple)) else a['imgsz'][0])
    with tempfile.TemporaryDirectory() as td:
        onnx = export_head_model.export(pt, os.path.join(td, 'heads.onnx'), imgsz=int(isz))
        od, pd = open(onnx, 'rb').read(), open(pt, 'rb').read()
    h = hashlib.sha256(od + pd).hexdigest()[:12]
    os.makedirs(out, exist_ok=True)
    for f in glob.glob(os.path.join(out, 'heads*')): os.remove(f)
    man = dict(version=h, name='heads.onnx', license=license, credit=credit, classes=list(map(str, m.names.values())), imgsz=int(isz),
               onnx=dict(name='heads.onnx', bytes=len(od), parts=split(od, out, f'heads-{h}.onnx')),
               pt=dict(name=os.path.basename(pt), bytes=len(pd), parts=split(pd, out, f'heads-{h}.pt')))
    json.dump(man, open(os.path.join(out, 'heads.json'), 'w'), indent=1)
    print(f'published version {h}: ONNX {len(od) / 1e6:.0f} MB ({len(man["onnx"]["parts"])} parts), .pt {len(pd) / 1e6:.0f} MB ({len(man["pt"]["parts"])} parts) -> {out}')
    return man


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('pt', nargs='?', help='your Ultralytics YOLO-seg weights (best.pt)'); ap.add_argument('--out', default='dist/models')
    ap.add_argument('--license', default=''); ap.add_argument('--credit', default=''); ap.add_argument('--imgsz', type=int)
    ap.add_argument('--remove', action='store_true', help='stop publishing a head model')
    a = ap.parse_args()
    if a.remove:
        for f in glob.glob(os.path.join(a.out, 'heads*')): os.remove(f)
        print('removed')
    elif a.pt: publish(a.pt, a.out, a.license, a.credit, a.imgsz)
    else: ap.error('give your best.pt (or --remove)')
