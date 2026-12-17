#!/usr/bin/env python3
"""HarvestHawk remote GPU trainer: a small password-protected HTTP API around train_torch.run().

Run it on a GPU machine (Google Colab: open tools/colab_gpu.ipynb) and connect from
HarvestHawk -> Train & test -> "Remote GPU". The browser uploads the dataset in chunks,
starts training, polls progress and downloads the finished model.

  HH_PASSWORD=... python gpu_server.py --port 8765

Every request must send the header  X-HH-Key: <password>.  Wrong keys are delayed and
rate-limited. Only one training job runs at a time. Standard library only (plus torch etc.
for training).
"""
import argparse, hmac, json, os, re, shutil, sys, threading, time, traceback, types, zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_torch  # noqa: E402
import numpy as np  # noqa: E402

WORK = os.environ.get('HH_WORK', '/tmp/hh_gpu')
MAX_UPLOAD = 8 << 30  # 8 GB total per dataset
PASSWORD = os.environ.get('HH_PASSWORD', '')
STATE = dict(state='idle', log=[], hist=[], error=None, started=None, finished=None, model=None, params=None, preview=None, kind=None)
PRED = dict(p=None, cfg=None)  # YOLO model kept on the GPU for testing
# your own head-segmentation model (YOLO-seg .pt): start weights for YOLO training, exported to ONNX for the browser
HEADS = dict(pt=os.environ.get('HH_HEADS_PT') if os.path.exists(os.environ.get('HH_HEADS_PT', '') or '/nonexistent') else None, onnx=None, info=None)
LOCK_HEADS = threading.Lock()


def fetch_site_heads(site=None):
    """download the head model (.pt) published with the HarvestHawk site (tools/publish_head_model.py) -> path or None"""
    import urllib.request
    site = (site or os.environ.get('HH_SITE') or 'https://harvest-hawk.atkhan.info').rstrip('/')
    get = lambda u, t: urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'Mozilla/5.0 (HarvestHawk GPU server)', 'Accept': '*/*'}), timeout=t).read()  # Cloudflare rejects the default urllib agent
    try:
        man = json.loads(get(site + '/models/heads.json', 30))
        pt = man.get('pt')
        if not pt: return None
        dst = os.path.join(WORK, f"site_heads_{man['version']}.pt")
        if not os.path.exists(dst):
            os.makedirs(WORK, exist_ok=True); tmp = dst + '.part'
            with open(tmp, 'wb') as f:
                for part in pt['parts']: f.write(get(f'{site}/models/{part}', 180))
            if os.path.getsize(tmp) != pt['bytes']: os.remove(tmp); raise IOError('incomplete download')
            os.replace(tmp, dst)
        HEADS.update(pt=dst, onnx=None, info=None, src='site'); log(f'head model from {site} ({pt["bytes"] / 1e6:.0f} MB) ready as YOLO start weights')
        return dst
    except Exception as e:
        print('no published head model:', e, flush=True); HEADS['fetch_error'] = str(e); return None


def heads_info():
    if not HEADS['pt']: return dict(available=False, error=HEADS.get('fetch_error'))
    if HEADS['info'] is None:
        from ultralytics import YOLO
        m = YOLO(HEADS['pt'])
        if m.task != 'segment': HEADS['pt'] = None; raise ValueError(f'not a segmentation model (task {m.task})')
        a = getattr(m.model, 'args', {}) or {}
        HEADS['info'] = dict(available=True, name=os.path.basename(HEADS['pt']), classes=list(map(str, m.names.values())), imgsz=int(a.get('imgsz', 1024) if not isinstance(a.get('imgsz'), (list, tuple)) else a['imgsz'][0]))
    return HEADS['info']


def heads_onnx():
    with LOCK_HEADS:
        if HEADS['onnx'] and os.path.exists(HEADS['onnx']): return HEADS['onnx']
        import export_head_model
        HEADS['onnx'] = export_head_model.export(HEADS['pt'], os.path.join(WORK, 'harvesthawk_heads.onnx'), imgsz=heads_info()['imgsz'], log=log)
        return HEADS['onnx']
LOCK = threading.Lock()
STOP = threading.Event()
LOCK_GPU = threading.Lock()
FAILS = {}  # ip -> (count, last_time)


def gpu_info():
    import torch
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        return dict(device='cuda', name=p.name, memory_gb=round(p.total_memory / 2 ** 30, 1), torch=torch.__version__)
    return dict(device='cpu', name='no GPU (CPU only)', memory_gb=0, torch=torch.__version__)


def log(msg):
    with LOCK:
        STATE['log'].append(time.strftime('%H:%M:%S ') + msg); STATE['log'] = STATE['log'][-300:]
    print(msg, flush=True)


def load_predictor(zp):
    import train_yolo
    d = os.path.join(WORK, 'pred'); shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    with zipfile.ZipFile(zp) as z: z.extractall(d)
    cfg = json.load(open(os.path.join(d, 'harvesthawk_model.json')))
    if cfg.get('kind') != 'yolo': raise ValueError('not a YOLO model zip')
    PRED.update(p=train_yolo.Predictor(os.path.join(d, 'best.pt'), cfg), cfg=cfg)
    return cfg


# Every finished or stopped run is kept (out/ is wiped by the next run): WORK/models/<id>.zip + index.json with its
# kind and best validation score (mask mAP50 for YOLO, IoU for the U-Net), so the best model stays available across
# runs, stops, browser disconnects and server restarts on the same runtime.
REG_LOCK = threading.Lock()


def reg_path(): return os.path.join(WORK, 'models')


def reg_load():
    try: return json.load(open(os.path.join(reg_path(), 'index.json')))
    except Exception: return []


def reg_add(zp, kind, hist, settings):
    with REG_LOCK:
        os.makedirs(reg_path(), exist_ok=True); reg = reg_load()
        mid = time.strftime('%Y%m%d-%H%M%S') + f'-{kind}'; dst = os.path.join(reg_path(), mid + '.zip'); shutil.copyfile(zp, dst)
        score = max([float(h.get('iou') or 0) for h in hist] or [0])
        reg.append(dict(id=mid, kind=kind, score=score, epochs=len(hist), init=settings.get('init') or '', size=settings.get('size'), created=time.time(), bytes=os.path.getsize(dst)))
        reg = sorted(reg, key=lambda r: -r['score'])
        # per kind: the newest run (validation scores of runs on different matched datasets are not comparable, and the
        # newest is the one just asked for) plus the 2 best others
        keep = {}
        for k in {r['kind'] for r in reg}:
            rs = [r for r in reg if r['kind'] == k]; nw = max(rs, key=lambda r: r.get('created', 0))
            keep[k] = [nw] + [r for r in rs if r is not nw][:2]
        ids = {r['id'] for v in keep.values() for r in v}
        for r in reg:
            if r['id'] not in ids:
                try: os.remove(os.path.join(reg_path(), r['id'] + '.zip'))
                except OSError: pass
        reg = [r for r in reg if r['id'] in ids]
        json.dump(reg, open(os.path.join(reg_path(), 'index.json'), 'w'))
        return mid


def reg_best(kind=None):
    reg = [r for r in reg_load() if kind is None or r['kind'] == kind]
    return max(reg, key=lambda r: r['score']) if reg else None


def train_job(settings):
    try:
        src = os.path.join(WORK, 'ds') if settings.get('source') == 'files' else os.path.join(WORK, 'dataset.zip')
        if settings.get('model') == 'yolo':
            import train_yolo
            A = train_yolo.build_parser().parse_args([src, '--out', os.path.join(WORK, 'out')])
            if settings.get('init') == 'heads':
                if not HEADS['pt']: raise ValueError('no head model on the GPU — set its path or upload it first')
                settings = dict(settings, init=HEADS['pt'])
            elif settings.get('init'): settings = dict(settings, init='')
        else:
            A = train_torch.build_parser().parse_args([src, '--out', os.path.join(WORK, 'out')])
        for k, v in settings.items():  # only known numeric/string options from the browser
            k = k.replace('-', '_')
            if hasattr(A, k) and k not in ('zips', 'out', 'workers') and v is not None: setattr(A, k, (float if isinstance(getattr(A, k), (int, float)) and isinstance(v, float) else type(getattr(A, k)))(v))
        A.workers = min(8, os.cpu_count() or 2)
        def on_preview(ep, items):
            with LOCK: STATE['preview'] = dict(epoch=ep, items=items)
        def on_epoch(h):
            with LOCK:
                if h.get('epoch') == 1: STATE['hist'] = []   # a restart (e.g. smaller batch) begins a new curve
                STATE['hist'].append(h)
        if settings.get('model') == 'yolo':
            zp = train_yolo.run(A, log=log, stop=STOP.is_set, on_epoch=on_epoch, on_preview=on_preview); load_predictor(zp); log('model loaded on the GPU for testing')
        else:
            zp = train_torch.run(A, log=log, stop=STOP.is_set, on_epoch=on_epoch, on_preview=on_preview)
        with LOCK: hist = list(STATE['hist'])
        try: mid = reg_add(zp, 'yolo' if settings.get('model') == 'yolo' else 'unet', hist, settings); log(f'kept as model {mid}')
        except Exception as e: log(f'could not keep the model: {e}')
        with LOCK: STATE.update(state='done', model=zp, finished=time.time())
        log('finished' if not STOP.is_set() else 'stopped — best weights kept')
    except Exception as e:
        traceback.print_exc()
        with LOCK: STATE.update(state='error', error=str(e), finished=time.time())
        try:
            import gc, torch; gc.collect(); torch.cuda.empty_cache()   # give the GPU memory back for the next run
        except Exception: pass
        log('error: ' + str(e))


class H(BaseHTTPRequestHandler):
    server_version = 'HarvestHawkGPU/1'

    def log_message(self, *a): pass

    def cors(self):
        self.send_header('Access-Control-Allow-Origin', self.headers.get('Origin') or '*')
        self.send_header('Access-Control-Allow-Headers', 'X-HH-Key, Content-Type')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Max-Age', '600')
        self.send_header('Access-Control-Expose-Headers', 'X-HH-N, X-HH-Conf, X-HH-Ms')
        self.send_header('Vary', 'Origin')

    def reply(self, code, obj=None, body=None, ctype='application/json'):
        data = body if body is not None else json.dumps(obj).encode()
        self.send_response(code); self.cors()
        self.send_header('Content-Type', ctype); self.send_header('Content-Length', str(len(data))); self.send_header('Cache-Control', 'no-store')
        self.end_headers(); self.wfile.write(data)

    def authed(self):
        ip = self.headers.get('CF-Connecting-IP') or self.client_address[0]
        n, t = FAILS.get(ip, (0, 0))
        if n >= 10 and time.time() - t < 300:
            self.reply(429, dict(error='too many wrong passwords — wait 5 minutes')); return False
        key = self.headers.get('X-HH-Key', '')
        if PASSWORD and hmac.compare_digest(key.encode(), PASSWORD.encode()):
            FAILS.pop(ip, None); return True
        FAILS[ip] = (n + 1, time.time()); time.sleep(1.0)
        self.reply(401, dict(error='wrong password')); return False

    def do_OPTIONS(self):
        self.send_response(204); self.cors(); self.end_headers()

    def do_GET(self):
        u = urlparse(self.path)
        if u.path.startswith('/heads/'):
            if not self.authed(): return
            try:
                if u.path == '/heads/info': return self.reply(200, heads_info())
                if u.path == '/heads/onnx':
                    if not HEADS['pt']: return self.reply(409, dict(error='no head model on the GPU'))
                    with open(heads_onnx(), 'rb') as f: data = f.read()
                    return self.reply(200, body=data, ctype='application/octet-stream')
            except Exception as e:
                traceback.print_exc(); return self.reply(500, dict(error=str(e)))
        if not self.authed(): return
        if u.path == '/ping':
            return self.reply(200, dict(ok=True, **gpu_info(), state=STATE['state'], yolo=PRED['cfg']))
        if u.path == '/status':
            q = parse_qs(u.query); since = int(q.get('since', ['0'])[0])
            with LOCK:
                s = dict(state=STATE['state'], kind=STATE['kind'], hist=STATE['hist'], error=STATE['error'], log=STATE['log'][since:], logLen=len(STATE['log']),
                         elapsed=(STATE['finished'] or time.time()) - STATE['started'] if STATE['started'] else 0)
            return self.reply(200, s)
        if u.path == '/preview':
            with LOCK: pv = STATE['preview']
            return self.reply(200, pv or dict(epoch=0, items=[]))
        if u.path == '/model' and 'partial' in parse_qs(u.query) and STATE['state'] == 'running':
            out = os.path.join(WORK, 'out')
            try:
                if STATE['kind'] == 'yolo':
                    best = os.path.join(out, 'run', 'weights', 'best.pt'); cf = os.path.join(out, 'cfg.json')
                    if not os.path.exists(best): return self.reply(409, dict(error='no epoch finished yet'))
                    zp = os.path.join(WORK, 'partial_yolo.zip')
                    with zipfile.ZipFile(zp, 'w') as z:
                        z.write(best, 'best.pt'); c = json.load(open(cf)); c.update(partial=True, created=time.strftime('%Y-%m-%dT%H:%M:%S')); z.writestr('harvesthawk_model.json', json.dumps(c))
                    with LOCK_GPU: load_predictor(zp); PRED['src'] = 'partial'
                else:
                    zp = os.path.join(out, 'best_partial.zip')
                    if not os.path.exists(zp): return self.reply(409, dict(error='no epoch finished yet'))
                with open(zp, 'rb') as f: data = f.read()
                return self.reply(200, body=data, ctype='application/zip')
            except Exception as e:
                return self.reply(500, dict(error=f'snapshot failed: {e}'))
        q = parse_qs(u.query)
        if u.path == '/models':  # kept models + the run in progress, best first
            with LOCK: cur = dict(state=STATE['state'], kind=STATE['kind'], score=max([float(h.get('iou') or 0) for h in STATE['hist']] or [0]), epochs=len(STATE['hist']))
            return self.reply(200, dict(models=sorted(reg_load(), key=lambda r: -r['score']), current=cur))
        if u.path == '/model/use':  # YOLO: put the best (?partial=1) or finished model into the GPU predictor; return only its settings
            try:
                if 'partial' in q and STATE['state'] == 'running' and STATE['kind'] == 'yolo':
                    out = os.path.join(WORK, 'out'); best = os.path.join(out, 'run', 'weights', 'best.pt'); cf = os.path.join(out, 'cfg.json')
                    if not os.path.exists(best): return self.reply(409, dict(error='no epoch finished yet'))
                    zp = os.path.join(WORK, 'partial_yolo.zip')
                    with zipfile.ZipFile(zp, 'w') as z:
                        z.write(best, 'best.pt'); c = json.load(open(cf)); c.update(partial=True, created=time.strftime('%Y-%m-%dT%H:%M:%S')); z.writestr('harvesthawk_model.json', json.dumps(c))
                    with LOCK_GPU: cfg = load_predictor(zp); PRED['src'] = 'partial'
                    return self.reply(200, cfg)
                mid = q.get('id', [None])[0]; r = next((x for x in reg_load() if x['id'] == mid), None) if mid else reg_best('yolo')
                if r and r['kind'] == 'yolo':
                    zp = os.path.join(reg_path(), r['id'] + '.zip')
                    if not (PRED['cfg'] and PRED.get('src') == zp):
                        with LOCK_GPU: load_predictor(zp); PRED['src'] = zp
                    return self.reply(200, dict(PRED['cfg'], modelId=r['id'], score=r['score']))
                return self.reply(409, dict(error='no YOLO model on the GPU yet'))
            except Exception as e:
                traceback.print_exc(); return self.reply(500, dict(error=str(e)))
        if u.path == '/model':  # ?id=<kept model> | ?kind=yolo|unet (best kept of that kind) | (no args: best kept of the last run's kind)
            mid = q.get('id', [None])[0]; kind = q.get('kind', [None])[0] or (('yolo' if STATE['kind'] == 'yolo' else 'unet') if STATE['kind'] else None)
            r = next((x for x in reg_load() if x['id'] == mid), None) if mid else reg_best(kind)
            fp = os.path.join(reg_path(), r['id'] + '.zip') if r else (STATE['model'] if STATE['state'] == 'done' else None)
            if not fp or not os.path.exists(fp): return self.reply(409, dict(error='no finished model yet'))
            with open(fp, 'rb') as f: data = f.read()
            return self.reply(200, body=data, ctype='application/zip')
        self.reply(404, dict(error='not found'))

    def do_POST(self):
        u = urlparse(self.path); q = parse_qs(u.query)
        if not self.authed(): return
        n = int(self.headers.get('Content-Length') or 0)
        if u.path == '/ds/file':  # ?id=<dataset id>&path=images/x.png   body: file bytes
            rel = q['path'][0]
            if not re.fullmatch(r'(images|instances|meta)/[A-Za-z0-9_.\-]+\.(png|json)', rel): return self.reply(400, dict(error='bad path'))
            d = os.path.join(WORK, 'ds'); idf = os.path.join(d, '.id')
            if not os.path.exists(idf) or open(idf).read() != q['id'][0]: return self.reply(409, dict(error='call /ds/begin first'))
            fp = os.path.join(d, rel); os.makedirs(os.path.dirname(fp), exist_ok=True)
            with open(fp + '.part', 'wb') as f: f.write(self.rfile.read(n))
            os.replace(fp + '.part', fp); return self.reply(200, dict(ok=True))
        if u.path == '/upload':  # ?part=i&parts=N  (chunks in order; part 0 starts a new dataset)
            if STATE['state'] == 'running': return self.reply(409, dict(error='training is running — stop it first'))
            part, parts = int(q['part'][0]), int(q['parts'][0])
            os.makedirs(WORK, exist_ok=True); fp = os.path.join(WORK, 'dataset.zip.part')
            if part == 0 and os.path.exists(fp): os.remove(fp)
            size = os.path.getsize(fp) if os.path.exists(fp) else 0
            if 'offset' in q:  # resumable: a retried chunk replaces whatever of it arrived before
                off = int(q['offset'][0])
                if size < off: return self.reply(409, dict(error=f'upload gap: server has {size} bytes, chunk starts at {off} — restart the upload', size=size))
                if size > off:
                    with open(fp, 'r+b') as f: f.truncate(off)
                    size = off
            if size + n > MAX_UPLOAD: return self.reply(413, dict(error='dataset too large'))
            with open(fp, 'ab') as f:
                left = n
                while left:
                    b = self.rfile.read(min(left, 1 << 20))
                    if not b: break
                    f.write(b); left -= len(b)
            if part == parts - 1: os.replace(fp, os.path.join(WORK, 'dataset.zip'))
            return self.reply(200, dict(ok=True, received=part + 1, of=parts))
        if u.path == '/heads/upload':  # ?part&parts&offset — your .pt in chunks
            part, parts, off = int(q['part'][0]), int(q['parts'][0]), int(q.get('offset', ['0'])[0])
            os.makedirs(WORK, exist_ok=True); fp = os.path.join(WORK, 'heads.pt.part')
            if part == 0 and os.path.exists(fp): os.remove(fp)
            size = os.path.getsize(fp) if os.path.exists(fp) else 0
            if size < off: return self.reply(409, dict(error=f'upload gap at {size}'))
            if size > off:
                with open(fp, 'r+b') as f: f.truncate(off)
            if off + n > (1 << 30): return self.reply(413, dict(error='model file too large'))
            with open(fp, 'ab') as f: f.write(self.rfile.read(n))
            if part == parts - 1:
                dst = os.path.join(WORK, 'heads.pt'); os.replace(fp, dst)
                HEADS.update(pt=dst, onnx=None, info=None)
                try: return self.reply(200, heads_info())
                except Exception as e: HEADS['pt'] = None; return self.reply(400, dict(error=str(e)))
            return self.reply(200, dict(ok=True))
        if u.path == '/predict':  # ?w&h  body: raw RGB uint8  -> raw int32 label map (little-endian)
            if PRED['p'] is None: return self.reply(409, dict(error='no YOLO model on the GPU — train one or load it in step 5'))
            w, h = int(q['w'][0]), int(q['h'][0]); raw = self.rfile.read(n)
            if len(raw) != w * h * 3: return self.reply(400, dict(error='bad image size'))
            g = lambda k: float(q[k][0]) if k in q else None
            with LOCK_GPU:
                lab, cnt, conf, ms = PRED['p'](np.frombuffer(raw, np.uint8).reshape(h, w, 3), g('conf'), g('iou'), g('minArea'))
            body = lab.astype('<i4').tobytes()
            self.send_response(200); self.cors(); self.send_header('Content-Type', 'application/octet-stream'); self.send_header('Content-Length', str(len(body)))
            self.send_header('X-HH-N', str(cnt)); self.send_header('X-HH-Conf', f'{conf:.4f}'); self.send_header('X-HH-Ms', f'{ms:.1f}'); self.end_headers(); self.wfile.write(body); return
        if u.path == '/loadmodel':  # body: harvesthawk_model_yolo.zip
            fp = os.path.join(WORK, 'loaded_model.zip'); os.makedirs(WORK, exist_ok=True)
            with open(fp, 'wb') as f: f.write(self.rfile.read(n))
            try: cfg = load_predictor(fp)
            except Exception as e: return self.reply(400, dict(error=str(e)))
            return self.reply(200, dict(ok=True, cfg=cfg))
        body = json.loads(self.rfile.read(n) or b'{}') if n else {}
        if u.path == '/ds/begin':  # {id, files:[names]} -> files still missing (re-uploads resume; an identical dataset is skipped)
            if STATE['state'] == 'running': return self.reply(409, dict(error='training is running — stop it first'))
            d = os.path.join(WORK, 'ds'); idf = os.path.join(d, '.id')
            if not (os.path.exists(idf) and open(idf).read() == body['id']):
                shutil.rmtree(d, ignore_errors=True); os.makedirs(d); open(idf, 'w').write(body['id'])
            have = {os.path.relpath(os.path.join(r, f), d).replace(os.sep, '/') for r, _, fs in os.walk(d) for f in fs}
            missing = [f for f in body['files'] if f not in have]
            if not missing: open(os.path.join(d, '.complete'), 'w').write('1')
            elif os.path.exists(os.path.join(d, '.complete')): os.remove(os.path.join(d, '.complete'))
            return self.reply(200, dict(missing=missing))
        if u.path == '/heads/use':  # {path}: a .pt already on this machine (e.g. mounted Google Drive)
            pth = os.path.expanduser(str(body.get('path', '')))
            if not pth.endswith('.pt') or not os.path.isfile(pth): return self.reply(404, dict(error=f'no .pt file at {pth} (is Google Drive mounted in the Colab notebook?)'))
            HEADS.update(pt=pth, onnx=None, info=None)
            try: return self.reply(200, heads_info())
            except Exception as e: HEADS['pt'] = None; return self.reply(400, dict(error=str(e)))
        if u.path == '/ds/done':
            d = os.path.join(WORK, 'ds'); open(os.path.join(d, '.complete'), 'w').write('1'); return self.reply(200, dict(ok=True))
        if u.path == '/train':
            if STATE['state'] == 'running': return self.reply(409, dict(error='already training'))
            src_ok = os.path.exists(os.path.join(WORK, 'ds', '.complete')) if body.get('settings', {}).get('source') == 'files' else os.path.exists(os.path.join(WORK, 'dataset.zip'))
            if not src_ok: return self.reply(400, dict(error='upload a dataset first'))
            shutil.rmtree(os.path.join(WORK, 'out'), ignore_errors=True); STOP.clear()
            with LOCK: STATE.update(state='running', log=[], hist=[], error=None, started=time.time(), finished=None, model=None, preview=None, kind=body.get('settings', {}).get('model', 'unet'))
            threading.Thread(target=train_job, args=(body.get('settings', {}),), daemon=True).start()
            return self.reply(200, dict(ok=True))
        if u.path == '/stop':
            STOP.set(); return self.reply(200, dict(ok=True))
        self.reply(404, dict(error='not found'))


def serve(port=8765, password=None, background=False):
    global PASSWORD
    if password: PASSWORD = password
    if not PASSWORD: raise SystemExit('Set a password: HH_PASSWORD env var or serve(password=...)')
    httpd = ThreadingHTTPServer(('0.0.0.0', port), H)
    if not HEADS['pt']: threading.Thread(target=fetch_site_heads, daemon=True).start()
    print(f'HarvestHawk GPU server on port {port} · {gpu_info()["name"]}', flush=True)
    if background:
        threading.Thread(target=httpd.serve_forever, daemon=True).start(); return httpd
    httpd.serve_forever()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--port', type=int, default=8765); a = ap.parse_args()
    serve(a.port)
