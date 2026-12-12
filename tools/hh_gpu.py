#!/usr/bin/env python3
"""Start / stop a Colab GPU for HarvestHawk from your own computer — no notebook tab.

Uses Google's official Colab CLI (google-colab-cli, Linux + macOS):

  uv tool install google-colab-cli      # or: pip install google-colab-cli
  colab sessions                        # first run: sign in with the Google account that has the GPU quota

  python3 tools/hh_gpu.py up            # L4 by default;  --gpu L4 | A100 | H100 (needs the matching Colab plan)
  python3 tools/hh_gpu.py status
  python3 tools/hh_gpu.py down          # release the GPU (stops compute-unit use)

Or control everything from the website: install a background helper once (macOS login item)

  python3 tools/hh_gpu.py install --site https://<your HarvestHawk address>

then use Start Colab GPU / Train on remote GPU / Release GPU in Train & test.
  python3 tools/hh_gpu.py login         # once, if the helper reports that Colab needs a sign-in
  python3 tools/hh_gpu.py uninstall     # remove the helper

`up` provisions the runtime, installs the HarvestHawk GPU server on it, opens a Cloudflare
HTTPS tunnel and prints its address. With --site (or HH_SITE) it opens HarvestHawk with the
address and access key already filled in and connects by itself. Keep `up` running while you
train: it shows the training log and keeps the session in use. Ctrl-C asks whether to release
the GPU.

No password to type: every runtime gets a fresh random access key. The tunnel address is public,
so the GPU server still requires that key; it travels to the runtime over the CLI's authenticated
channel and to the browser in the link fragment (helper: over localhost, only to the HarvestHawk
site), never into the repository.
"""
import argparse, json, threading, os, re, secrets, shutil, subprocess, sys, time, urllib.request, webbrowser

SESSION = 'harvesthawk'
SITE = ['https://harvest-hawk.atkhan.info']
REPO = 'https://github.com/AmeerTamoorKhan/HarvestHawk'
DEFAULT_SITE = 'https://harvest-hawk.atkhan.info'

REMOTE = r'''
import os, re, subprocess, sys, threading, time
os.chdir('/content')
def sh(c): subprocess.run(c, shell=True, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
if not os.path.isdir('/content/HarvestHawk'):
    sh('git clone -q --depth 1 {repo} /content/HarvestHawk')
else:
    sh('cd /content/HarvestHawk && git pull -q')
sh('pip -q install scipy pillow onnx onnxslim "ultralytics>=8.4"')
os.environ['HH_SITE'] = {site!r}   # the GPU server fetches the published head model from here
if not os.path.exists('/usr/local/bin/cloudflared'):
    sh('wget -q -O /usr/local/bin/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && chmod +x /usr/local/bin/cloudflared')
sys.path.insert(0, '/content/HarvestHawk/tools')
import importlib
g = globals()
old = sys.modules.get('gpu_server')   # reload() keeps the module object, so this is what a running server uses
if old is not None and old.STATE['state'] == 'running':
    old.PASSWORD = {pw!r}                       # a job is running: keep that server and its code
else:
    if g.get('_hh_httpd'):
        g['_hh_httpd'].shutdown(); g['_hh_httpd'].server_close()
    import train_torch, train_yolo, preview, gpu_server
    importlib.reload(preview); importlib.reload(train_torch); importlib.reload(train_yolo); gpu_server = importlib.reload(gpu_server)   # pick up the code just pulled
    g['_hh_httpd'] = gpu_server.serve(8765, password={pw!r}, background=True)
import gpu_server
import urllib.request, urllib.error
def _alive(u):
    try:
        urllib.request.urlopen(urllib.request.Request(u + '/ping', headers={{'X-HH-Key': 'probe'}}), timeout=4); return True
    except urllib.error.HTTPError as e:
        return e.code in (401, 429)   # the server answered through the tunnel
    except Exception:
        return False
def _hh_ensure_tunnel():
    """(re)open the Cloudflare tunnel if it is missing, dead or unreachable; returns a status word"""
    g = globals()
    if g.get('_hh_url') and g['_hh_tun'].poll() is None and _alive(g['_hh_url']): return 'ok'
    if g.get('_hh_tun') and g['_hh_tun'].poll() is None: g['_hh_tun'].kill()
    tun = subprocess.Popen(['cloudflared', 'tunnel', '--no-autoupdate', '--url', 'http://localhost:8765'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    url = None; reg = False; t0 = time.time()
    for line in tun.stdout:   # wait for the address, then for cloudflared to register the tunnel at the edge
        m = re.search(r'https://[a-z0-9-]+\.trycloudflare\.com', line)
        if m and not url: url = m.group(0)
        if 'Registered tunnel connection' in line: reg = True
        if (url and reg) or time.time() - t0 > 60: break
    threading.Thread(target=lambda: [None for _ in tun.stdout], daemon=True).start()  # keep draining the pipe
    g['_hh_tun'], g['_hh_url'] = tun, url
    for _ in range(10):   # short end-to-end check (about 30 s at most)
        if url and _alive(url): return 'ok (new address)'
        time.sleep(2)
    return 'registered' if reg else 'not registered'
print('HH_TUNNEL', _hh_ensure_tunnel())
print('HH_GPU', gpu_server.gpu_info()['name'])
print('HH_URL', g['_hh_url'])
'''


KEEP = r"""
import sys, time
gs = sys.modules.get('gpu_server')
st = '?'
if '_hh_ensure_tunnel' in globals():
    st = _hh_ensure_tunnel()
print('HH_URL', globals().get('_hh_url'))
print('HH_TUNNEL', st)
t0 = time.time()
while gs is not None and gs.STATE['state'] == 'running' and time.time() - t0 < 170:
    time.sleep(5)
print('HH_STATE', gs.STATE['state'] if gs else 'none')
"""


# The background helper (a launchd login item) cannot always use the macOS Keychain, where the Colab CLI keeps
# its sign-in; it then falls back to an interactive sign-in nobody can answer. `hh_gpu.py login` (run once in
# Terminal) copies the sign-in to a private file; the helper hands it to the CLI and keeps the Keychain out of it.
TOKEN = os.path.expanduser('~/.config/harvesthawk/colab_token.json')
LEGACY = os.path.expanduser('~/.config/colab-cli/token.json')   # where the CLI reads a sign-in when the keyring fails


def colab_env():
    env = dict(os.environ)
    if os.path.exists(TOKEN):
        try:
            os.makedirs(os.path.dirname(LEGACY), exist_ok=True)
            shutil.copyfile(TOKEN, LEGACY); os.chmod(LEGACY, 0o600)   # the CLI deletes it after a Keychain read
            env['PYTHON_KEYRING_BACKEND'] = 'keyring.backends.fail.Keyring'
        except OSError: pass
    return env


def colab_python():
    """the Python interpreter the Colab CLI runs with (its shebang)"""
    col = shutil.which('colab')
    if not col: return None
    try:
        with open(os.path.realpath(col), 'rb') as f: first = f.readline().decode(errors='ignore').strip()
        if first.startswith('#!'):
            parts = first[2:].split()
            if os.path.basename(parts[0]) == 'env' and len(parts) > 1: return shutil.which(parts[-1])
            return parts[0]
    except OSError: pass
    return None


def export_token():
    """copy the CLI's sign-in from the Keychain to TOKEN (run interactively); returns True when done"""
    py = colab_python()
    if not py: return False
    r = subprocess.run([py, '-c', "import keyring,sys; t=keyring.get_password('google-colab-cli','oauth_token'); sys.stdout.write(t or '')"], capture_output=True, text=True)
    tok = r.stdout.strip()
    if not tok and os.path.exists(LEGACY):
        with open(LEGACY) as f: tok = f.read().strip()
    if not tok.startswith('{'): return False
    os.makedirs(os.path.dirname(TOKEN), exist_ok=True)
    fd = os.open(TOKEN, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, 'w') as f: f.write(tok)
    return True


def login(a):
    if not shutil.which('colab'): sys.exit('Install the Colab CLI first:  uv tool install google-colab-cli')
    print('Checking the Colab sign-in (sign in if asked; allow Keychain access if macOS asks)…', flush=True)
    subprocess.run(['colab', 'sessions'])
    if export_token():
        print(f'Sign-in copied for the background helper ({TOKEN}, readable only by you).')
    else:
        sys.exit('Could not read the Colab sign-in. Run  colab sessions  and sign in, then run this again.')


def colab(*args, stdin=None, check=True):
    r = subprocess.run(['colab', *args], input=stdin, text=True, capture_output=True, env=colab_env())
    if check and r.returncode:
        sys.exit(f'colab {" ".join(args)} failed:\n{r.stderr or r.stdout}')
    return r.stdout + r.stderr


def have_session():
    out = colab('sessions', check=False)
    return re.search(rf'\b{SESSION}\b', out) is not None


def get(url, key, path):
    req = urllib.request.Request(url + path, headers={'X-HH-Key': key})
    with urllib.request.urlopen(req, timeout=20) as r: return json.loads(r.read())


class Fail(Exception): pass


def provision(gpu_type, pw, log=print):
    """like _provision, but if Colab has no free GPU of the requested type, fall back to a T4"""
    try:
        return _provision(gpu_type, pw, log)
    except Fail as e:
        if gpu_type != 'T4' and re.search(r'Service Unavailable|unavailable|capacity|quota|not available', str(e), re.I) and 'sign' not in str(e):
            log(f'Colab has no free {gpu_type} right now — starting a T4 instead…')
            return _provision('T4', pw, log)
        raise


def _provision(gpu_type, pw, log=print):
    """start (or reuse) the Colab runtime, install the server, open the tunnel -> (gpu name, https url)"""
    if not shutil.which('colab'):
        raise Fail('Colab CLI not found. Install it:  uv tool install google-colab-cli')
    if have_session():
        log(f'Reusing Colab session "{SESSION}".')
    else:
        log(f'Provisioning a {gpu_type} runtime on Colab (can take a minute)…')
        # stream the CLI's own messages to the site; give up after 8 min (e.g. no GPU of that type free, or sign-in expired)
        pr = subprocess.Popen(['colab', 'new', '-s', SESSION, '--gpu', gpu_type], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=colab_env())
        lines, t0, signin = [], time.time(), []
        tb = re.compile(r'^(Traceback|File "|\^+$|raise |return |self\.|[A-Za-z_.]+Error\b|During handling)')
        def pump():
            for ln in pr.stdout:
                ln = ln.strip()
                if not ln or 'new version of Colab CLI' in ln or 'colab update' in ln or 'enable_update_check' in ln: continue
                if re.search(r'visit this URL|authorization code|Enter the authorization', ln, re.I): signin.append(ln)
                if tb.search(ln) or ln.startswith('accounts.google.com') or 'oauth2' in ln: continue   # tracebacks/URLs: not useful on the site
                lines.append(ln); log(f'Colab: {ln[:160]}')
        th = threading.Thread(target=pump, daemon=True); th.start()
        limit = 480 if gpu_type == 'T4' else 240
        while pr.poll() is None:
            if signin:
                pr.kill(); raise Fail('The Colab CLI needs you to sign in, which the background helper cannot do. In Terminal, in the HarvestHawk folder, run:  python3 tools/hh_gpu.py login   then click Start Colab GPU again.')
            if time.time() - t0 > limit:
                pr.kill(); raise Fail(f'Colab did not provide a {gpu_type} within {limit // 60} minutes — not available' + (f'. Last message: {lines[-1]}' if lines else ''))
            time.sleep(2)
        th.join(2)
        if pr.returncode:
            txt = ' '.join(lines[-6:])
            if signin or re.search(r'auth|login|token|credential|keyring|EOF', txt, re.I):
                raise Fail('Colab sign-in is not available to the background helper. In Terminal, in the HarvestHawk folder, run:  python3 tools/hh_gpu.py login   then click Start Colab GPU again.')
            raise Fail('Colab could not start the runtime: ' + txt[-600:])
    log('Installing the HarvestHawk GPU server and opening the tunnel…')
    r = subprocess.run(['colab', 'exec', '-s', SESSION], input=REMOTE.format(repo=REPO, pw=pw, site=SITE[0]), text=True, capture_output=True, env=colab_env())
    out = r.stdout + r.stderr
    gpu = re.search(r'HH_GPU (.+)', out); url = re.search(r'HH_URL (https://\S+)', out)
    if not url: raise Fail('Could not open the tunnel. Runtime output: ' + out[-800:])
    tn = re.search(r'HH_TUNNEL (.+)', out); log(f'tunnel {tn.group(1).strip() if tn else "?"}')
    return (gpu.group(1).strip() if gpu else '?'), url.group(1)


def up(a):
    pw = secrets.token_urlsafe(24); SITE[0] = (a.site or os.environ.get('HH_SITE') or DEFAULT_SITE).split(',')[0].rstrip('/')
    try:
        gname, url = provision(a.gpu, pw, log=lambda m: print(m, flush=True))
    except Fail as e:
        sys.exit(str(e))
    gpu = re.match('(.*)', gname)
    print('\n' + '=' * 64)
    print(f'GPU:     {gpu.group(1) if gpu else "?"}')
    print(f'Address: {url}')
    print('HarvestHawk opens connected (the access key is in the link).')
    print('=' * 64 + '\n', flush=True)
    site = a.site or os.environ.get('HH_SITE') or DEFAULT_SITE
    if site:
        webbrowser.open(site.rstrip('/') + '/#gpu=' + url + '&key=' + pw)
    # follow the server and keep the session in use until Ctrl-C
    seen = 0
    try:
        while True:
            time.sleep(15)
            try:
                s = get(url, pw, f'/status?since={seen}')
                seen = s['logLen']
                for line in s['log']: print('  ' + line, flush=True)
            except Exception as e:
                print(f'  (server not reachable: {e}; checking the runtime…)', flush=True)
                if not have_session(): sys.exit('The Colab runtime has ended. Run `hh_gpu.py up` again.')
    except KeyboardInterrupt:
        try:
            ans = input('\nRelease the GPU now? [Y/n] ').strip().lower()
        except EOFError:
            ans = 'y'
        if ans in ('', 'y', 'yes'):
            down(a)
        else:
            print(f'Runtime left running. Release it later with:  python3 tools/hh_gpu.py down')


def status(a):
    print(colab('status', '-s', SESSION, check=False))


def release():
    """stop the HarvestHawk Colab session; returns (ok, message)"""
    if not shutil.which('colab'): return False, 'Colab CLI not found'
    out = colab('stop', '-s', SESSION, check=False).strip()
    for _ in range(10):
        if not have_session(): return True, 'GPU released — no more Colab compute used.'
        time.sleep(2)
    return False, 'Colab did not confirm the release: ' + (out[-300:] or 'no output') + ' — check https://colab.research.google.com (Runtime → Manage sessions).'


def down(a):
    ok, msg = release(); print(msg)


# ------------------------------------------------------------------ local helper for the website
AGENT_PORT = 8767
AG = dict(state='off', gpu=None, url=None, msg='', key=None, session=False)
AG_LOCK = threading.Lock()


def training_running():
    """True if the HarvestHawk server on the runtime reports a running training job"""
    try:
        r = subprocess.run(['colab', 'exec', '-s', SESSION], input=KEEP, text=True, capture_output=True, timeout=120, env=colab_env())
        st = re.search(r'HH_STATE (\S+)', r.stdout + r.stderr); return bool(st and st.group(1) == 'running')
    except Exception: return False


def release_after_failure(log):
    """A failed start must not leave a Colab runtime using compute units. A provisioning attempt that was killed
    (timeout, no GPU, sign-in) can still register its runtime a little later, so look for it for about a minute."""
    for i in range(7):
        if have_session_safe():
            log('Start failed — releasing the Colab runtime so it does not use compute units…'); return release()
        if i < 6: time.sleep(10)
    return True, 'No Colab runtime was left running.'


def agent_job(gpu_type, key):
    def log(m):
        print(time.strftime('%H:%M:%S'), m, flush=True)
        with AG_LOCK: AG['msg'] = m
    try:
        name, url = provision(gpu_type, key, log)
        with AG_LOCK: tmsg = AG['msg']; AG.update(state='up', gpu=name, url=url, msg=f'{name} ready ({tmsg})', key=key, session=True)
        print(time.strftime('%H:%M:%S'), 'up', name, url, tmsg, flush=True)
    except Exception as e:
        print(time.strftime('%H:%M:%S'), 'error', e, flush=True)
        with AG_LOCK: AG.update(state='error', url=None, msg=f'{e} — checking the Colab runtime…')
        # keep a runtime only if it is still training (a restart that failed to reconnect must not kill a run)
        if have_session_safe() and training_running():
            with AG_LOCK: AG.update(state='error', session=True, msg=f'{e} — a training job is still running on the Colab GPU, so it was kept. Release GPU stops it.')
            return
        ok, rmsg = release_after_failure(log)
        with AG_LOCK: AG.update(state='off' if ok else 'error', session=not ok, gpu=None, url=None, key=None if ok else AG['key'], msg=f'{e} · {rmsg}')
        print(time.strftime('%H:%M:%S'), 'after failure:', rmsg, flush=True)


def keepalive():
    """while a runtime is up: keep its kernel active (busy-waits in 3-min cells during training,
    a short cell every 2 min otherwise) and repair / re-learn the tunnel address"""
    while True:
        time.sleep(5 if AG['state'] == 'up' else 30)
        if AG['state'] != 'up': continue
        try:
            r = subprocess.run(['colab', 'exec', '-s', SESSION], input=KEEP, text=True, capture_output=True, timeout=400, env=colab_env())
            out = r.stdout + r.stderr
            u = re.search(r'HH_URL (https://\S+)', out); st = re.search(r'HH_STATE (\S+)', out)
            if u and u.group(1) != AG['url']:
                with AG_LOCK: AG['url'] = u.group(1)
                print(time.strftime('%H:%M:%S'), 'tunnel replaced:', u.group(1), flush=True)
            if r.returncode and not have_session():
                with AG_LOCK: AG.update(state='off', url=None, gpu=None, key=None, session=False, msg='The Colab runtime ended (Colab session limit or it was released).')
                print(time.strftime('%H:%M:%S'), 'runtime ended', flush=True); continue
            if not (st and st.group(1) == 'running'): time.sleep(115)   # idle: light keep-alive every ~2 min
        except subprocess.TimeoutExpired:
            pass
        except Exception as e:
            print(time.strftime('%H:%M:%S'), 'keepalive error', e, flush=True); time.sleep(60)


# ---- tunnel relay: when this computer's DNS has cached a fresh trycloudflare name as "missing" (common on macOS),
# the browser cannot reach the tunnel. The helper then relays the site's requests to the tunnel, resolving the
# name itself over DNS-over-HTTPS (Cloudflare 1.1.1.1, else Google 8.8.8.8) and verifying the TLS certificate.
DNS = {}


def tls():
    import ssl
    ctx = ssl.create_default_context()
    try:
        import certifi; ctx.load_verify_locations(certifi.where())   # python.org builds on macOS ship without CA roots
    except Exception: pass
    return ctx


def resolve(host):
    import socket
    c = DNS.get(host)
    if c and time.time() - c[1] < 600: return c[0]
    ip = None
    try: ip = socket.getaddrinfo(host, 443, socket.AF_INET, socket.SOCK_STREAM)[0][4][0]
    except OSError: pass
    for q in ([] if ip else [f'https://1.1.1.1/dns-query?name={host}&type=A', f'https://8.8.8.8/resolve?name={host}&type=A']):
        try:
            with urllib.request.urlopen(urllib.request.Request(q, headers={'Accept': 'application/dns-json'}), timeout=8, context=tls()) as r:
                ans = [x['data'] for x in json.loads(r.read()).get('Answer', []) if x.get('type') == 1]
            if ans: ip = ans[0]; break
        except Exception: continue
    if not ip: raise OSError(f'cannot resolve {host}')
    DNS[host] = (ip, time.time()); return ip


def tunnel_conn(url, timeout=120):
    import http.client, socket, ssl
    from urllib.parse import urlsplit
    u = urlsplit(url); host = u.hostname
    if u.scheme == 'http': return http.client.HTTPConnection(host, u.port or 80, timeout=timeout)   # local tests
    class C(http.client.HTTPSConnection):
        def connect(self):
            sock = socket.create_connection((resolve(host), u.port or 443), self.timeout)
            self.sock = tls().wrap_socket(sock, server_hostname=host)   # certificate checked for the real name
    return C(host, u.port or 443, timeout=timeout)


def agent(a):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    allowed = {o.rstrip('/') for o in (a.site or os.environ.get('HH_SITE') or DEFAULT_SITE).split(',') if o}
    allowed = {re.match(r'https?://[^/]+', o).group(0) for o in allowed if re.match(r'https?://[^/]+', o)}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *x): pass
        def origin_ok(self):
            o = self.headers.get('Origin')
            return o is None or o == 'null' or o in allowed or re.match(r'https?://(localhost|127\.0\.0\.1)(:\d+)?$', o or '')
        def head(self, code, body=b'', ctype='application/json'):
            self.send_response(code)
            o = self.headers.get('Origin')
            if o and self.origin_ok():
                self.send_header('Access-Control-Allow-Origin', o); self.send_header('Vary', 'Origin')
                self.send_header('Access-Control-Allow-Headers', 'X-HH-Key, Content-Type'); self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
                self.send_header('Access-Control-Allow-Private-Network', 'true')
            self.send_header('Content-Type', ctype); self.send_header('Content-Length', str(len(body))); self.send_header('Cache-Control', 'no-store')
            self.end_headers(); self.wfile.write(body)
        def js(self, code, obj): self.head(code, json.dumps(obj).encode())
        def do_OPTIONS(self): self.head(204 if self.origin_ok() else 403)
        def relay(self, method):
            """forward /tunnel/<path> to the tunnel this helper opened (and nowhere else), streaming both ways"""
            with AG_LOCK: base = AG['url']
            if not base: return self.js(503, dict(error='no GPU tunnel is open — click Start Colab GPU'))
            path = self.path[len('/tunnel'):] or '/'
            n = int(self.headers.get('Content-Length') or 0)
            hdr = {k: self.headers[k] for k in ('X-HH-Key', 'Content-Type') if self.headers.get(k)}
            if n: hdr['Content-Length'] = str(n)
            try:
                c = tunnel_conn(base); c.putrequest(method, path, skip_accept_encoding=True)
                for k, v in hdr.items(): c.putheader(k, v)
                c.endheaders()
                left = n
                while left > 0:
                    b = self.rfile.read(min(left, 1 << 20))
                    if not b: break
                    c.send(b); left -= len(b)
                r = c.getresponse()
            except Exception as e:
                DNS.clear(); return self.js(502, dict(error=f'relay to the GPU tunnel failed: {e}'))
            self.send_response(r.status)
            o = self.headers.get('Origin')
            if o: self.send_header('Access-Control-Allow-Origin', o); self.send_header('Vary', 'Origin'); self.send_header('Access-Control-Allow-Private-Network', 'true')
            self.send_header('Access-Control-Expose-Headers', 'X-HH-N, X-HH-Conf, X-HH-Ms, Content-Length')
            for k in ('Content-Type', 'Content-Length', 'X-HH-N', 'X-HH-Conf', 'X-HH-Ms'):
                if r.getheader(k) is not None: self.send_header(k, r.getheader(k))
            self.send_header('Cache-Control', 'no-store'); self.end_headers()
            try:
                while True:
                    b = r.read(1 << 16)
                    if not b: break
                    self.wfile.write(b)   # HTTP/1.0: without a length the body ends when the connection closes
            except (BrokenPipeError, ConnectionResetError): pass
            finally: c.close()
        def do_GET(self):
            if not self.origin_ok(): return self.js(403, dict(error='this site is not allowed — reinstall the helper with --site <its address>'))
            if self.path.startswith('/tunnel/'): return self.relay('GET')
            if self.path == '/hello': return self.js(200, dict(ok=True, colab=bool(shutil.which('colab')), version=3, relay=True, signin=os.path.exists(TOKEN)))
            if self.path == '/state':   # the key goes only to the allowed HarvestHawk site(s) (CORS + Origin check above)
                with AG_LOCK: d = dict(AG)
                return self.js(200, d)
            self.js(404, dict(error='not found'))
        def do_POST(self):
            if not self.origin_ok(): return self.js(403, dict(error='site not allowed'))
            if self.path.startswith('/tunnel/'): return self.relay('POST')
            n = int(self.headers.get('Content-Length') or 0); body = json.loads(self.rfile.read(n) or b'{}') if n else {}
            if self.path == '/up':
                with AG_LOCK:
                    if AG['state'] == 'starting': return self.js(200, dict(ok=True))
                    key = AG['key'] if AG['state'] == 'up' and AG['key'] else secrets.token_urlsafe(24)   # fresh access key per runtime
                    AG.update(state='starting', msg='Starting…', url=None)
                threading.Thread(target=agent_job, args=(body.get('gpu', 'T4'), key), daemon=True).start()
                return self.js(200, dict(ok=True))
            if self.path == '/down':   # always allowed: releasing can only save compute
                ok, msg = release()
                with AG_LOCK: AG.update(state='off' if ok else AG['state'], url=None if ok else AG['url'], gpu=None if ok else AG['gpu'], msg=msg, key=None if ok else AG['key'], session=not ok)
                return self.js(200 if ok else 500, dict(ok=ok, msg=msg, error=None if ok else msg))
            self.js(404, dict(error='not found'))

    SITE[0] = sorted(allowed)[0] if allowed else DEFAULT_SITE
    if have_session_safe():
        AG.update(state='off', session=True, msg='A HarvestHawk Colab session is still running — Start reconnects it, Release stops it.')
    threading.Thread(target=keepalive, daemon=True).start()
    print(f'HarvestHawk GPU helper on http://127.0.0.1:{AGENT_PORT} · allowed sites: {", ".join(sorted(allowed)) or "(localhost only)"}', flush=True)
    ThreadingHTTPServer(('127.0.0.1', AGENT_PORT), H).serve_forever()


def have_session_safe():
    try: return shutil.which('colab') and have_session()
    except Exception: return False


PLIST = os.path.expanduser('~/Library/LaunchAgents/com.harvesthawk.gpu.plist')


def install(a):
    site = a.site or os.environ.get('HH_SITE') or DEFAULT_SITE
    if sys.platform != 'darwin': sys.exit('install sets up a macOS login item; on Linux run  hh_gpu.py agent --site …  (e.g. as a systemd user service).')
    col = shutil.which('colab')
    if not col: sys.exit('Install the Colab CLI first:  uv tool install google-colab-cli   then sign in once with  colab sessions')
    path = ':'.join(dict.fromkeys([os.path.dirname(col), os.path.dirname(sys.executable), '/usr/local/bin', '/opt/homebrew/bin', '/usr/bin', '/bin']))
    me = os.path.abspath(__file__); logf = os.path.expanduser('~/Library/Logs/harvesthawk-gpu.log')
    plist = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
 <key>Label</key><string>com.harvesthawk.gpu</string>
 <key>ProgramArguments</key><array><string>{sys.executable}</string><string>{me}</string><string>agent</string><string>--site</string><string>{site}</string></array>
 <key>EnvironmentVariables</key><dict><key>PATH</key><string>{path}</string></dict>
 <key>RunAtLoad</key><true/><key>KeepAlive</key><true/>
 <key>StandardOutPath</key><string>{logf}</string><key>StandardErrorPath</key><string>{logf}</string>
</dict></plist>"""
    print('Copying the Colab sign-in for the helper (allow Keychain access if macOS asks)…', flush=True)
    if not export_token(): print('Note: no Colab sign-in found yet. Run  colab sessions  to sign in, then  python3 tools/hh_gpu.py login')
    os.makedirs(os.path.dirname(PLIST), exist_ok=True)
    subprocess.run(['launchctl', 'unload', PLIST], capture_output=True)
    with open(PLIST, 'w') as f: f.write(plist)
    subprocess.run(['launchctl', 'load', PLIST], check=True)
    print(f'Installed. The helper now runs in the background and starts at login.\nOpen {site} → Train & test → Remote GPU → Start Colab GPU.\nLog: {logf}')


def uninstall(a):
    subprocess.run(['launchctl', 'unload', PLIST], capture_output=True)
    if os.path.exists(PLIST): os.remove(PLIST)
    print('Helper removed.')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['up', 'status', 'down', 'agent', 'install', 'uninstall', 'login'])
    ap.add_argument('--gpu', default='L4', choices=['T4', 'L4', 'G4', 'A100', 'H100'])
    ap.add_argument('--site', default=None, help='your HarvestHawk URL; opens it with the GPU address pre-filled')
    a = ap.parse_args()
    {'up': up, 'status': status, 'down': down, 'agent': agent, 'install': install, 'uninstall': uninstall, 'login': login}[a.cmd](a)


if __name__ == '__main__':
    main()
