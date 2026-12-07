#!/usr/bin/env python3
"""Start / stop a Colab GPU for HarvestHawk from your own computer — no notebook tab.

Uses Google's official Colab CLI (google-colab-cli, Linux + macOS):

  uv tool install google-colab-cli      # or: pip install google-colab-cli
  colab sessions                        # first run: sign in with the Google account that has the GPU quota

  python3 tools/hh_gpu.py up            # T4 by default;  --gpu L4 | A100 | H100 (needs the matching Colab plan)
  python3 tools/hh_gpu.py status
  python3 tools/hh_gpu.py down          # release the GPU (stops compute-unit use)

`up` provisions the runtime, installs the HarvestHawk GPU server on it, opens a Cloudflare
HTTPS tunnel and prints its address. With --site (or HH_SITE) it opens HarvestHawk with the
address already filled in; type the password and click Connect. Keep `up` running while you
train: it shows the training log and keeps the session in use. Ctrl-C asks whether to release
the GPU.

The password comes from HH_PASSWORD or is asked for (hidden); it is sent to the runtime over
the CLI's authenticated channel and never written to disk or the repository.
"""
import argparse, getpass, json, os, re, shutil, subprocess, sys, time, urllib.request, webbrowser

SESSION = 'harvesthawk'
REPO = 'https://github.com/AmeerTamoorKhan/HarvestHawk'

REMOTE = r'''
import os, re, subprocess, sys, threading, time
os.chdir('/content')
def sh(c): subprocess.run(c, shell=True, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
if not os.path.isdir('/content/HarvestHawk'):
    sh('git clone -q --depth 1 {repo} /content/HarvestHawk')
else:
    sh('cd /content/HarvestHawk && git pull -q')
sh('pip -q install scipy pillow onnx')
if not os.path.exists('/usr/local/bin/cloudflared'):
    sh('wget -q -O /usr/local/bin/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && chmod +x /usr/local/bin/cloudflared')
sys.path.insert(0, '/content/HarvestHawk/tools')
import importlib, gpu_server
gpu_server = importlib.reload(gpu_server)
g = globals()
if not g.get('_hh_httpd'):
    g['_hh_httpd'] = gpu_server.serve(8765, password={pw!r}, background=True)
else:
    gpu_server.PASSWORD = {pw!r}
if not g.get('_hh_url') or g['_hh_tun'].poll() is not None:
    tun = subprocess.Popen(['cloudflared', 'tunnel', '--no-autoupdate', '--url', 'http://localhost:8765'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    url = None; t0 = time.time()
    for line in tun.stdout:
        m = re.search(r'https://[a-z0-9-]+\.trycloudflare\.com', line)
        if m: url = m.group(0); break
        if time.time() - t0 > 90: break
    threading.Thread(target=lambda: [None for _ in tun.stdout], daemon=True).start()  # keep draining the pipe
    g['_hh_tun'], g['_hh_url'] = tun, url
print('HH_GPU', gpu_server.gpu_info()['name'])
print('HH_URL', g['_hh_url'])
'''


def colab(*args, stdin=None, check=True):
    r = subprocess.run(['colab', *args], input=stdin, text=True, capture_output=True)
    if check and r.returncode:
        sys.exit(f'colab {" ".join(args)} failed:\n{r.stderr or r.stdout}')
    return r.stdout + r.stderr


def have_session():
    out = colab('sessions', check=False)
    return re.search(rf'\b{SESSION}\b', out) is not None


def get(url, key, path):
    req = urllib.request.Request(url + path, headers={'X-HH-Key': key})
    with urllib.request.urlopen(req, timeout=20) as r: return json.loads(r.read())


def up(a):
    if not shutil.which('colab'):
        sys.exit('Colab CLI not found. Install it:  uv tool install google-colab-cli   (or: pip install google-colab-cli)')
    pw = os.environ.get('HH_PASSWORD') or getpass.getpass('HarvestHawk GPU password: ')
    if len(pw) < 8: sys.exit('Use a password of at least 8 characters.')
    if have_session():
        print(f'Reusing Colab session "{SESSION}".')
    else:
        print(f'Provisioning a {a.gpu} runtime on Colab (can take a minute)…', flush=True)
        colab('new', '-s', SESSION, '--gpu', a.gpu)
    print('Installing the HarvestHawk GPU server and opening the tunnel…', flush=True)
    out = colab('exec', '-s', SESSION, stdin=REMOTE.format(repo=REPO, pw=pw))
    gpu = re.search(r'HH_GPU (.+)', out); url = re.search(r'HH_URL (https://\S+)', out)
    if not url:
        colab_hint = out[-1500:]
        sys.exit('Could not open the tunnel. Runtime output:\n' + colab_hint)
    url = url.group(1)
    print('\n' + '=' * 64)
    print(f'GPU:     {gpu.group(1) if gpu else "?"}')
    print(f'Address: {url}')
    print('Paste it into HarvestHawk → Train & test → Remote GPU, enter the password, Connect.')
    print('=' * 64 + '\n', flush=True)
    site = a.site or os.environ.get('HH_SITE')
    if site:
        webbrowser.open(site.rstrip('/') + '/#gpu=' + url)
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


def down(a):
    print(colab('stop', '-s', SESSION, check=False).strip() or 'stopped'); print('GPU released.')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['up', 'status', 'down'])
    ap.add_argument('--gpu', default='T4', choices=['T4', 'L4', 'G4', 'A100', 'H100'])
    ap.add_argument('--site', default=None, help='your HarvestHawk URL; opens it with the GPU address pre-filled')
    a = ap.parse_args()
    {'up': up, 'status': status, 'down': down}[a.cmd](a)


if __name__ == '__main__':
    main()
