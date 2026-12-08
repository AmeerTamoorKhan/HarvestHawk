#!/usr/bin/env python3
"""Publish a head-segmentation model with the HarvestHawk site, so every visitor's browser loads it automatically.

  python tools/export_head_model.py best.pt                     # -> harvesthawk_heads.onnx (or "Save .onnx" in the app)
  python tools/publish_head_model.py harvesthawk_heads.onnx --license "AGPL-3.0 (Ultralytics YOLO11)" \
      --credit "Trained on GWHD (CC BY 4.0) and PLEN drone images"
  git add dist/models && git commit -m "Publish head model" && git push

The ONNX file is split into parts below Cloudflare's 25 MiB static-asset limit (dist/models/heads-<hash>.partN) and
dist/models/heads.json lists them. The browser downloads the parts in the background after the page has loaded, joins
them, keeps the model (origin-private file system) and downloads again only when the version (content hash) changes.
A model the user loaded themselves is never replaced. Old parts are removed. Remove the model again with --remove.
"""
import argparse, hashlib, json, os, glob

PART = 20 << 20  # 20 MiB


def publish(onnx, out='dist/models', license='', credit='', name=None):
    data = open(onnx, 'rb').read()
    if len(data) < 1 << 20: raise SystemExit(f'{onnx} is only {len(data)} bytes — not a model?')
    h = hashlib.sha256(data).hexdigest()[:12]
    os.makedirs(out, exist_ok=True)
    for f in glob.glob(os.path.join(out, 'heads-*.part*')): os.remove(f)
    parts = []
    for i in range(0, len(data), PART):
        fn = f'heads-{h}.part{i // PART}'
        with open(os.path.join(out, fn), 'wb') as f: f.write(data[i:i + PART])
        parts.append(fn)
    man = dict(version=h, name=name or os.path.basename(onnx), bytes=len(data), parts=parts, license=license, credit=credit)
    json.dump(man, open(os.path.join(out, 'heads.json'), 'w'), indent=1)
    print(f'{len(parts)} parts, {len(data) / 1e6:.1f} MB, version {h} -> {out}/heads.json')
    return man


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('onnx', nargs='?'); ap.add_argument('--out', default='dist/models')
    ap.add_argument('--license', default=''); ap.add_argument('--credit', default=''); ap.add_argument('--name')
    ap.add_argument('--remove', action='store_true', help='stop publishing a head model')
    a = ap.parse_args()
    if a.remove:
        for f in glob.glob(os.path.join(a.out, 'heads*')): os.remove(f)
        print('removed')
    elif a.onnx: publish(a.onnx, a.out, a.license, a.credit, a.name)
    else: ap.error('give the .onnx file (or --remove)')
