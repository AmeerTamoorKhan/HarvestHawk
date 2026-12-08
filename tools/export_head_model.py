#!/usr/bin/env python3
"""Export your own YOLO-seg head model (Ultralytics .pt) to ONNX for HarvestHawk's in-browser head analysis.

  pip install ultralytics onnx onnxslim
  python tools/export_head_model.py best.pt                # -> harvesthawk_heads.onnx (1024 px input)
  python tools/export_head_model.py best.pt --imgsz 1024 --out heads.onnx

Then in HarvestHawk -> Simulator -> Match my real images -> Head model -> "Load .onnx". The browser keeps it, so this
is needed once. Output layout (standard Ultralytics segment export, no NMS): output0 [1, 4+classes+32, anchors],
output1 [1, 32, imgsz/4, imgsz/4]; the image size and class names are stored in the ONNX metadata.
"""
import argparse, os, shutil


def export(pt, out='harvesthawk_heads.onnx', imgsz=1024, log=print):
    from ultralytics import YOLO
    d = os.path.dirname(os.path.abspath(out)); os.makedirs(d, exist_ok=True)
    tmp = os.path.join(d, '_hh_export.pt'); shutil.copyfile(pt, tmp)  # export next to the output, never into the source folder (e.g. Drive)
    m = YOLO(tmp)
    if m.task != 'segment': raise ValueError(f'{pt} is a {m.task} model; HarvestHawk needs a segmentation (-seg) model')
    log(f'exporting {os.path.basename(pt)} ({", ".join(map(str, m.names.values()))}) to ONNX at {imgsz} px…')
    f = m.export(format='onnx', imgsz=imgsz, dynamic=False, simplify=True, opset=17, nms=False, half=False)
    if os.path.abspath(f) != os.path.abspath(out): shutil.move(f, out)
    os.remove(tmp)
    log(f'wrote {out} ({os.path.getsize(out) / 1e6:.1f} MB)')
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('pt'); ap.add_argument('--imgsz', type=int, default=1024); ap.add_argument('--out', default='harvesthawk_heads.onnx')
    a = ap.parse_args(); export(a.pt, a.out, a.imgsz)
