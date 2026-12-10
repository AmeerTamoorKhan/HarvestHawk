#!/usr/bin/env python3
"""Authenticated local provisioning helper for the isolated HarvestHawk preview.

No notebook, no tunnel, no OAuth-token copying. Uses the user's official Colab CLI.
Run setup once, then serve (or install a macOS login agent). Only sessions created
by this helper are managed. Stop requests are cooperative; CLI cleanup is verified.
"""
import argparse
import getpass
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import plistlib
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid

from gpu_agent import Gateway, DEFAULT_GATEWAY

ORIGIN = DEFAULT_GATEWAY
ALLOWED_ORIGINS = frozenset({ORIGIN, 'https://harvest-hawk.atkhan.info'})
PORT = 8768
SERVICE = "HarvestHawk-Gateway-V2"
ROOT = Path.home() / ".config" / "harvesthawk-v2"
RECORD = ROOT / "session.json"
PLIST = Path.home() / "Library" / "LaunchAgents" / "com.harvesthawk.gateway-v2.plist"
GPUS = {"T4", "L4", "A100", "H100"}
TOKEN_RE = re.compile(r"[0-9a-f]{64}")
NAME_RE = re.compile(r"hh-v2-[0-9a-f]{12}")


def keyring():
    import keyring as kr
    return kr


def secret(name):
    value = keyring().get_password(SERVICE, name)
    if not value or len(value) < 32:
        raise RuntimeError("Run hh_gateway_helper.py setup in Terminal first")
    return value


def setup():
    if sys.platform != "darwin":
        raise RuntimeError("This preview helper is for macOS")
    admin = getpass.getpass("Existing GPU_SESSION_ADMIN_TOKEN: ").strip()
    if not TOKEN_RE.fullmatch(admin):
        raise ValueError("Expected the existing 64-character provisioning secret")
    kr = keyring()
    kr.set_password(SERVICE, "admin", admin)
    if not kr.get_password(SERVICE, "browser"):
        kr.set_password(SERVICE, "browser", secrets.token_hex(32))
    print("Credentials saved to macOS Keychain. Google authentication remains with the official CLI.")
    copy_browser()


def copy_browser():
    subprocess.run(["pbcopy"], input=secret("browser"), text=True, check=True)
    print("Local helper access code copied. Paste it into the preview once; never share it.")


def cli_error(args, code, output):
    # Never relay subprocess output: it may contain Google authentication data.
    # Recognize only known categories and emit fixed, non-sensitive explanations.
    action=args[0] if args and args[0] in ("new","sessions","stop","exec") else "command"
    if action=="new":
        match=re.search(r"\bHTTP\s+(401|403|429|500|502|503|504)\b",output,re.I)
        if match:
            status=match.group(1)
            if status=="503":
                return "Google Colab HTTP 503: requested GPU temporarily unavailable or account entitlement not ready. Try another GPU or retry later."
            if status=="429":
                return "Google Colab HTTP 429: allocation rate or usage limit. Retry later."
            if status in ("401","403"):
                return "Google Colab HTTP "+status+": check account authorization or entitlement using colab sessions."
            return "Google Colab HTTP "+status+": backend allocation error. Retry later."
        if re.search(r"insufficient compute units|not enough compute units|compute units exhausted|no compute units",output,re.I):
            return "Google Colab: insufficient compute units for the requested GPU. Check your Colab plan."
        if re.search(r"not (?:logged|signed) in|authentication required|login required|keychain|credential store",output,re.I):
            return "Google Colab: authentication or credential-store access failed. Verify colab sessions in Terminal."
        if re.search(r"capacity.*unavailable|no available (?:gpu|accelerator)|accelerator.*unavailable",output,re.I):
            return "Google Colab: GPU capacity unavailable. Try another GPU or retry later."
    return "Colab CLI "+action+" failed (exit "+str(code)+"). Check colab sessions in Terminal."


def cli(*args, timeout=60):
    exe = shutil.which("colab") or str(Path.home()/".local/bin/colab")
    if not Path(exe).is_file():
        raise RuntimeError("Colab CLI is missing")
    # Use the CLI's own authentication and configuration. No credential exports.
    r = subprocess.run([exe, *args], stdin=subprocess.DEVNULL, capture_output=True,
                       text=True, timeout=timeout)
    if r.returncode:
        # CLI output may contain authentication material. Do not expose it to browsers/logs.
        raise RuntimeError(cli_error(args,r.returncode,(r.stdout or "")+"\n"+(r.stderr or "")))
    return r.stdout


def runtime_id(name, output):
    if not NAME_RE.fullmatch(name):
        raise ValueError("Invalid managed runtime name")
    for line in output.splitlines():
        m = re.match(r"^\s*\["+re.escape(name)+r"\]\s+([A-Za-z0-9_-]+)\s*\|", line)
        if m:
            return m.group(1)
    return None


def write_record(record):
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(ROOT, 0o700)
    temp = ROOT / ("session-" + secrets.token_hex(8))
    fd = os.open(temp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(record, f)
    os.replace(temp, RECORD)


def read_record():
    try:
        r = json.loads(RECORD.read_text())
        if not NAME_RE.fullmatch(r["name"]) or not TOKEN_RE.fullmatch(r["owner"]):
            raise ValueError()
        uuid.UUID(r["id"])
        return r
    except FileNotFoundError:
        return None
    except Exception:
        raise RuntimeError("Local session record invalid; inspect it in Terminal before allocating another GPU")


def owner_api(record):
    return Gateway(ORIGIN, record["owner"], record["id"])


def exec_command(exe, name):
    # CLI 0.8.x defaults to a short output-silence deadline. Training may be
    # legitimately silent; disable only that client deadline. Colab limits,
    # startup deadline, and the agent's bounded idle exit remain in force.
    return [exe, "exec", "-s", name, "--timeout", "0"]


def exec_diagnostics(stream, result):
    # Drain continuously. Never store raw output: traceback source lines may
    # contain the scoped agent credential supplied through stdin.
    for line in stream:
        lower = line.lower()
        if re.search(r"timed?\s*out|timeout|silence deadline", lower):
            result.add("CLI execution timeout reported")
        elif re.search(r"connection (?:was )?lost|websocket|connection reset|broken pipe", lower):
            result.add("CLI connection failure reported")
        elif "harvesthawk agent ended:" in lower:
            m = re.search(r"HarvestHawk agent ended:\s*([A-Za-z_][A-Za-z0-9_]{0,80})\s*$", line)
            if m:
                result.add("Agent exception: " + m.group(1))
        elif "harvesthawk agent exited normally" in lower:
            result.add("Agent reported normal exit")
    stream.close()


def remote_code(session, agent):
    # Only the scoped agent credential is transmitted through CLI stdin.
    # No admin token, browser token, OAuth token or command-line secret.
    return """import os, subprocess, sys
try:
    repo = '/content/HarvestHawk-v2-cli'
    if not os.path.isdir(repo):
        subprocess.run(['git','clone','--depth','1','-b','gpu-connectivity-v2','https://github.com/AmeerTamoorKhan/HarvestHawk.git',repo],check=True)
    else:
        subprocess.run(['git','-C',repo,'pull','--ff-only'],check=True)
    subprocess.run([sys.executable,'-m','pip','install','-q','scipy','pillow','onnx','onnxslim','ultralytics>=8.4'],check=True)
    sys.path.insert(0,repo+'/tools')
    from gpu_agent import run_registered
    run_registered(%r,%r,%r)
    print("HarvestHawk agent exited normally",flush=True)
except Exception as exc:
    print('HarvestHawk agent ended:',type(exc).__name__,flush=True)
    raise SystemExit(1)
""" % (ORIGIN, session, agent)


class Manager:
    def __init__(self):
        self.lock = threading.RLock()
        self.record = read_record()
        self.thread = None
        self.proc = None
        self.cancel = threading.Event()
        self.state = "recovered" if self.record else "off"
        self.message = "Saved managed session; reconnect or release it" if self.record else "Local helper ready"
        self.last_checked = 0

    def note(self, state, message):
        with self.lock:
            self.state, self.message = state, message
        print(state + ": " + message, flush=True)

    def snapshot(self):
        with self.lock:
            rec = dict(self.record) if self.record else None
            return {"state": self.state, "message": self.message,
                    "session": {k:rec[k] for k in ("id","owner","expires")} if rec else None,
                    "runtime": rec["name"] if rec else None, "gpu": rec.get("gpu") if rec else None}

    def start(self, gpu):
        if gpu not in GPUS:
            raise ValueError("Unsupported GPU")
        with self.lock:
            if self.thread and self.thread.is_alive():
                return
            if self.record and self.state not in ("released", "off"):
                raise RuntimeError("A managed runtime is recorded. Reconnect or release it before starting another.")
            self.cancel.clear()
            self.state, self.message = "starting", "Checking Colab and preparing secure pairing"
            self.thread = threading.Thread(target=self.worker,args=(gpu,),daemon=True)
            self.thread.start()

    def cleanup(self, rec):
        # Never stop any existing named or unnamed session outside this record.
        name = rec["name"]
        found = runtime_id(name, cli("sessions"))
        if found and rec.get("runtime_id") and found != rec["runtime_id"]:
            raise RuntimeError("Runtime identity changed; refusing to stop it")
        if found:
            cli("stop", "-s", name, timeout=90)
        for _ in range(8):
            if runtime_id(name, cli("sessions")) is None:
                return
            time.sleep(2)
        raise RuntimeError("Colab did not confirm runtime termination")

    def provision(self):
        admin = Gateway(ORIGIN, secret("admin"))
        created = admin.request("POST","/v2/sessions",{},attempts=1)
        owner = secrets.token_hex(32)
        Gateway(ORIGIN,owner,created["id"]).request("POST","/pair",{"pair":created["pair"],"owner":owner})
        return {**created,"owner":owner}

    def worker(self, gpu):
        rec = None
        process = None
        end_message = "Managed GPU released"
        ready = False
        failed = False
        diagnostics = set()
        reader = None
        try:
            # Unique name and verified absence before allocation. No implicit reuse.
            name = "hh-v2-" + secrets.token_hex(6)
            if runtime_id(name, cli("sessions")):
                raise RuntimeError("Managed name collision")
            created = self.provision()
            rec = {"name":name,"id":created["id"],"owner":created["owner"],"expires":created["expires"],"gpu":gpu,"runtime_id":None}
            write_record(rec)
            with self.lock:
                self.record = rec
            if self.cancel.is_set():
                return
            self.note("starting", "Requesting "+gpu+" through official Colab CLI")
            cli("new","-s",name,"--gpu",gpu,timeout=480)
            rec["runtime_id"] = runtime_id(name, cli("sessions"))
            if not rec["runtime_id"]:
                raise RuntimeError("Cannot verify newly allocated runtime")
            write_record(rec)
            if self.cancel.is_set():
                return
            self.note("starting","Installing dependencies and launching GPU agent")
            exe = shutil.which("colab") or str(Path.home()/".local/bin/colab")
            process = subprocess.Popen(exec_command(exe,name),stdin=subprocess.PIPE,
                                       stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,
                                       encoding="utf-8",errors="replace")
            reader = threading.Thread(target=exec_diagnostics,args=(process.stdout,diagnostics),daemon=True)
            reader.start()
            with self.lock:
                self.proc = process
            process.stdin.write(remote_code(rec["id"],created["agent"]))
            process.stdin.close()
            del created
            deadline = time.monotonic()+900
            release_sent = False
            release_deadline = None
            release_warned = False
            while process.poll() is None:
                if self.cancel.is_set() and release_deadline is None and not release_warned:
                    release_deadline = time.monotonic()+300
                    self.note("releasing","Waiting for agent to stop and save its model (up to 5 minutes)")
                if release_deadline and time.monotonic() > release_deadline:
                    # Do not destroy an active job just because stop is slow.
                    self.note("release_pending","Agent has not stopped; waiting for cooperative completion. Force-stop via CLI only if you accept losing progress.")
                    release_deadline = None
                    release_warned = True
                if self.cancel.is_set() and not release_sent:
                    try:
                        owner_api(rec).request("POST","/release",{},attempts=1)
                        release_sent = True
                    except Exception:
                        pass
                try:
                    state = owner_api(rec).request("GET","/status",attempts=1)
                    if state.get("online") and not ready and not self.cancel.is_set():
                        ready = True
                        self.note("ready","GPU agent connected; browser pairing is automatic")
                except Exception:
                    pass
                if not ready and time.monotonic() > deadline:
                    raise RuntimeError("Agent did not register within 15 minutes")
                time.sleep(5)
            if reader:
                reader.join(timeout=3)
            if process.returncode or "Agent reported normal exit" not in diagnostics:
                detail = "; ".join(sorted(diagnostics)) or "No recognized diagnostic"
                raise RuntimeError(f"Colab exec ended (exit {process.returncode}): {detail}")
        except Exception as e:
            failed = True
            end_message = str(e)
        finally:
            if process and process.poll() is None:
                process.terminate()
                try: process.wait(timeout=10)
                except subprocess.TimeoutExpired: process.kill(); process.wait()
            with self.lock:
                self.proc = None
            if rec:
                if ready or process is not None:
                    # Even a successful CLI exit is not proof an active remote job finished.
                    try:
                        state = owner_api(rec).request("GET","/status",attempts=1)
                        j = state.get("job") or {}
                        if j.get("state") in ("running","queued","uploading") or (failed and state.get("online")):
                            self.note("error",end_message + "; remote agent or job may still be running. Reconnect or request release.")
                            return
                    except Exception:
                        self.note("error",end_message + "; remote state unknown. Runtime left intact for safe recovery.")
                        return
                try:
                    self.cleanup(rec)
                    try: owner_api(rec).request("POST","/release",{},attempts=1)
                    except Exception: pass
                    self.note("released",end_message + " — runtime termination confirmed")
                except Exception as e:
                    self.note("error",end_message + "; cleanup not confirmed: "+str(e))
            else:
                self.note("error",end_message)

    def release(self):
        with self.lock:
            rec = self.record
            if self.thread and self.thread.is_alive():
                self.cancel.set()
                self.state = "releasing"
                return
            if not rec:
                return
            # Recovered session: do not terminate an active training job blindly.
            self.state, self.message = "releasing","Checking recovered runtime"
            self.thread = threading.Thread(target=self.release_recovered,args=(dict(rec),),daemon=True)
            self.thread.start()

    def release_recovered(self, rec):
        try:
            found = runtime_id(rec["name"], cli("sessions"))
            if found:
                state = owner_api(rec).request("GET","/status",attempts=1)
                j = state.get("job") or {}
                if j.get("state") in ("running","queued","uploading"):
                    owner_api(rec).request("POST","/release",{},attempts=1)
                    self.note("release_pending","Stop requested; retry Release GPU after the job finishes. No forced termination.")
                    return
            self.cleanup(rec)
            try: owner_api(rec).request("POST","/release",{},attempts=1)
            except Exception: pass
            self.note("released","Runtime termination confirmed")
        except Exception as e:
            self.note("error","Release not confirmed: "+str(e))

    def recover(self):
        if self.state != "recovered" or not self.record:
            return
        try:
            found = runtime_id(self.record["name"], cli("sessions"))
            if not found:
                self.note("released","Previously managed runtime no longer exists")
            elif self.record.get("runtime_id") and found != self.record["runtime_id"]:
                self.note("error","Saved runtime identity changed; refusing to control it")
            else:
                self.note("ready","Recovered managed runtime; gateway session can be restored")
        except Exception as e:
            self.note("error","Cannot verify recovered runtime: "+str(e))


def helper_origin_allowed(host, origin):
    return host == f"127.0.0.1:{PORT}" and origin in ALLOWED_ORIGINS


def serve():
    browser = secret("browser")
    secret("admin")  # fail closed before accepting commands
    manager = Manager()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def setup(self):
            super().setup()
            self.connection.settimeout(10)
        def allowed(self):
            return helper_origin_allowed(self.headers.get("Host"), self.headers.get("Origin"))
        def auth(self):
            supplied = self.headers.get("Authorization","")
            return len(supplied)<256 and hmac.compare_digest(supplied,"Bearer "+browser)
        def response(self, status, data=None):
            content = b"" if data is None else json.dumps(data).encode()
            self.send_response(status)
            if self.allowed():
                self.send_header("Access-Control-Allow-Origin",self.headers.get("Origin"))
                self.send_header("Access-Control-Allow-Methods","GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers","Authorization, Content-Type")
                self.send_header("Access-Control-Allow-Private-Network","true")
                self.send_header("Vary","Origin")
            self.send_header("Cache-Control","no-store")
            self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(content)))
            self.end_headers()
            try: self.wfile.write(content)
            except OSError: pass
        def do_OPTIONS(self):
            self.response(204 if self.allowed() else 403)
        def do_GET(self):
            if not self.allowed(): return self.response(403,{"error":"Origin or host not allowed"})
            if self.path == "/hello": return self.response(200,{"ok":True,"version":2})
            if not self.auth(): return self.response(401,{"error":"Local helper authorization required"})
            if self.path == "/state": return self.response(200,manager.snapshot())
            self.response(404,{"error":"Not found"})
        def do_POST(self):
            if not self.allowed(): return self.response(403,{"error":"Origin or host not allowed"})
            if not self.auth(): return self.response(401,{"error":"Local helper authorization required"})
            try:
                size=int(self.headers.get("Content-Length","0"))
                if not 0<=size<=1024: return self.response(413,{"error":"Request too large"})
                body=json.loads(self.rfile.read(size) or b"{}")
                if self.path=="/start": manager.start(body.get("gpu"))
                elif self.path=="/release": manager.release()
                else: return self.response(404,{"error":"Not found"})
                self.response(202,manager.snapshot())
            except (ValueError,TypeError,AttributeError) as e:
                self.response(400,{"error":str(e)})
            except RuntimeError as e:
                self.response(409,{"error":str(e)})
    server=ThreadingHTTPServer(("127.0.0.1",PORT),Handler)
    threading.Thread(target=manager.recover,daemon=True).start()
    print(f"HarvestHawk V2 helper on 127.0.0.1:{PORT}",flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally:
        server.server_close()
        # Do not forcibly terminate a live training runtime on helper shutdown.
        # The saved record permits explicit recovery/release after restart.


def install():
    if sys.platform!="darwin": raise RuntimeError("macOS only")
    secret("admin");secret("browser")
    path=os.pathsep.join(dict.fromkeys([str(Path.home()/".local/bin"),str(Path(sys.executable).parent),"/opt/homebrew/bin","/usr/local/bin","/usr/bin","/bin"]))
    log=Path.home()/"Library"/"Logs"/"harvesthawk-gateway-v2.log"
    log.parent.mkdir(parents=True,exist_ok=True)
    PLIST.parent.mkdir(parents=True,exist_ok=True)
    domain="gui/"+str(os.getuid())
    subprocess.run(["launchctl","bootout",domain,str(PLIST)],capture_output=True)
    config={"Label":"com.harvesthawk.gateway-v2","ProgramArguments":[sys.executable,str(Path(__file__).resolve()),"serve"],"EnvironmentVariables":{"PATH":path},"RunAtLoad":True,"StandardOutPath":str(log),"StandardErrorPath":str(log)}
    with PLIST.open("wb") as f: plistlib.dump(config,f)
    subprocess.run(["launchctl","bootstrap",domain,str(PLIST)],check=True)
    print("Login helper installed. If Keychain asks, allow access. Log:",log)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=["setup","copy-code","serve","install"])
    a=p.parse_args()
    {"setup":setup,"copy-code":copy_browser,"serve":serve,"install":install}[a.command]()
