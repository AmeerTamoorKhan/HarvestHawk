"""Headless HarvestHawk renderer: python3 harness.py OUTDIR spec.json
spec: {"jobs":[{"name":..,"crop":..,"bbch":..,"gsd":..,"alt":..,"n":..,"px":640,"q":{...},"view":{...}}]}
Writes OUTDIR/<name>/<i>.png (RGB) and <i>_ins.png (24-bit instance ids) + meta.json."""
import base64, json, os, subprocess, sys, time, pathlib
from playwright.sync_api import sync_playwright

REPO = pathlib.Path(__file__).resolve().parents[2]
THREE = pathlib.Path(os.environ.get('HH_THREE', pathlib.Path(__file__).resolve().parent / 'node_modules' / 'three'))  # npm i three@0.160.0
CHROME = os.environ.get('HH_CHROME', '/usr/bin/google-chrome')
PORT = 8765

def main(out, spec):
    subprocess.run([sys.executable, str(REPO / 'build.py')], check=True, capture_output=True)
    srv = subprocess.Popen([sys.executable, '-m', 'http.server', str(PORT), '-d', str(REPO / 'dist'), '-b', '127.0.0.1'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(0.8)
    try:
        with sync_playwright() as pw:
            br = pw.chromium.launch(executable_path=CHROME, args=['--disable-background-networking', '--disable-component-update', '--no-first-run', '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'])
            pg = br.new_page(viewport={'width': 800, 'height': 600})
            def route(r):
                u = r.request.url
                if 'cdn.jsdelivr.net/npm/three@0.160.0/' in u:
                    rel = u.split('three@0.160.0/')[1]; f = THREE / rel
                    if f.exists(): return r.fulfill(path=str(f), content_type='application/javascript')
                if u.startswith(f'http://127.0.0.1:{PORT}') and '/models/' not in u: return r.continue_()
                return r.abort()
            pg.route('**/*', route)
            pg.on('console', lambda m: m.type == 'error' and print('console:', m.text[:300], file=sys.stderr))
            pg.on('pageerror', lambda e: print('pageerror:', str(e)[:300], file=sys.stderr))
            pg.goto(f'http://127.0.0.1:{PORT}/index.html')
            pg.wait_for_function('window.__sceneReady === true && window.__fs', timeout=120000)
            pg.evaluate('window.__pause = true')
            for job in spec['jobs']:
                od = pathlib.Path(out) / job['name']; od.mkdir(parents=True, exist_ok=True); metas = []
                t0 = time.time()
                res = pg.evaluate('''async (job) => {
                  const F = window.__fs, S = F.view && window.CropSim; const p = F.plots[0];
                  Object.assign(F.view, job.view || {}); F.view.q = Object.assign({ blur: 0, noise: 0, jpeg: 0 }, job.q || {});
                  if (job.gcfg) Object.assign(F.gcfg, job.gcfg);
                  p.over.crop = job.crop; if (job.over) Object.assign(p.over, job.over); p.over.seedRate = job.seedRate || S.CROPS[job.crop].seedRate;
                  p.layout = F.buildLayout(p); F.simPlot(p);
                  // first day of the season where this plot reaches the requested BBCH
                  const days = p.sim.days; let i = days.findIndex(d => d.bbch >= job.bbch); if (i < 0) i = days.length - 1;
                  const g = p.sim.startGi + i; const out = [];
                  for (let k = 0; k < job.n; k++) { const s = await F.renderSample(p, g, job.gsd, job.px || 640, job.alt || 4, (job.seed || 0) * 1000 + k); out.push(s); }
                  return { out, g, day: days[i] && { bbch: days[i].bbch, height: days[i].height, spikes: days[i].spikes, weeds: days[i].weeds, date: String(days[i].date) } };
                }''', job)
                for k, s in enumerate(res['out']):
                    (od / f'{k:03d}.png').write_bytes(base64.b64decode(s['rgb'].split(',')[1]))
                    (od / f'{k:03d}_ins.png').write_bytes(base64.b64decode(s['ins'].split(',')[1]))
                    metas.append({k2: s[k2] for k2 in ('bbch', 'height', 'fov')})
                json.dump({'job': job, 'day': res['day'], 'samples': metas}, open(od / 'meta.json', 'w'), indent=1)
                print(f"{job['name']}: {job['n']} imgs in {time.time() - t0:.0f}s  day={res['day']}", flush=True)
            br.close()
    finally:
        srv.terminate()

if __name__ == '__main__':
    main(sys.argv[1], json.load(open(sys.argv[2])))
