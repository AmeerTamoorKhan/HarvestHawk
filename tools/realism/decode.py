import glob, os
import numpy as np
ROOT = os.environ.get('HH_REAL', os.path.join(os.getcwd(), 'halmtdh'))  # folder with imgs/<set>/ and masks/<set>/
def img_for(lbl):
    d=os.path.basename(os.path.dirname(lbl)); s=os.path.splitext(os.path.basename(lbl))[0]
    for ext in ('.png','.jpg','.JPG','.jpeg'):
        p=f'{ROOT}/imgs/{d}/{s}{ext}'
        if os.path.exists(p): return p
# The PLEN box labels store (x1 + x2/2, y1 + y2/2, x2, y2) normalised — not YOLO (cx, cy, w, h); values reach 1.5.
# mode='fix' decodes that layout (x1 = v1 - v3/2, x2 = v3); mode='yolo' reads standard YOLO for comparison.
def boxes(lbl, mode='fix'):
    out=[]
    for l in open(lbl):
        p=l.split()
        if len(p)!=5: continue
        c=int(p[0]); a,b,cc,dd=map(float,p[1:])
        if mode=='fix': x2,y2=cc,dd; x1=a-cc/2; y1=b-dd/2
        else: x1=a-cc/2; y1=b-dd/2; x2=a+cc/2; y2=b+dd/2
        out.append((c,x1,y1,x2,y2))
    return out
