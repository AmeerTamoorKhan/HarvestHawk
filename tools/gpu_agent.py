#!/usr/bin/env python3
"""HarvestHawk V2 agent: outbound authenticated HTTPS, no public tunnel.

Use only on a GPU/runtime that permits this remote training workflow. The agent
exits after a bounded idle period or an explicit stop; it does not evade quotas.
"""
import argparse
import getpass
import hashlib
import json
import math
import os
import shutil
from pathlib import Path
import random
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile

CHUNK = 4 * 1024 * 1024
TERMINAL = {"done", "stopped", "cancelled", "error"}
DEFAULT_GATEWAY = "https://harvesthawk-gpu-gateway-dev.drop-in-26c.workers.dev"


class APIError(RuntimeError):
    def __init__(self, status, message):
        super().__init__(f"HTTP {status}: {message}")
        self.status = status


class TransportError(RuntimeError):
    pass


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Gateway:
    def __init__(self, origin, token, session=None):
        u = urllib.parse.urlsplit(origin)
        if u.scheme != "https" or not u.hostname or u.username or u.password or u.query or u.fragment or u.path not in ("", "/"):
            raise ValueError("Gateway must be an HTTPS origin")
        if not isinstance(token, str) or len(token) < 32:
            raise ValueError("Invalid gateway credential")
        self.origin = origin.rstrip("/")
        self.token, self.session = token, session
        self.opener = urllib.request.build_opener(NoRedirect(), urllib.request.HTTPSHandler(context=ssl.create_default_context()))

    def request(self, method, path, body=None, raw=None, headers=None, binary=False, attempts=4):
        if self.session:
            path = "/v2/sessions/" + self.session + path
        h = {"Authorization": "Bearer " + self.token, "User-Agent": "HarvestHawk-GPU-Agent/2.0", "Accept": "application/json", "Cache-Control": "no-store"}
        if body is not None:
            data = json.dumps(body, allow_nan=False).encode()
            h["Content-Type"] = "application/json"
        else:
            data = raw
            if raw is not None:
                h["Content-Type"] = "application/octet-stream"
        h.update(headers or {})
        last = None
        for attempt in range(attempts):
            req = urllib.request.Request(self.origin + path, method=method, data=data, headers=h)
            try:
                with self.opener.open(req, timeout=30) as r:
                    limit = CHUNK if binary else 1024 * 1024
                    value = r.read(limit + 1)
                    if len(value) > limit:
                        raise ValueError("Gateway response exceeded limit")
                    return value if binary else json.loads(value)
            except urllib.error.HTTPError as e:
                try:
                    detail = json.loads(e.read(4096)).get("error", e.reason)
                except Exception:
                    detail = e.reason
                if e.code not in (408, 429, 500, 502, 503, 504):
                    raise APIError(e.code, detail) from None
                last = APIError(e.code, detail)
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                reason = getattr(e, "reason", e)
                if isinstance(reason, ssl.SSLCertVerificationError):
                    raise RuntimeError(f"TLS verification failed: {reason}") from None
                last = reason
            if attempt + 1 < attempts:
                time.sleep(min(8, 2 ** attempt) + random.random())
        raise TransportError(f"{method} {path}: {type(last).__name__}: {last}") from None


def sha(data):
    return hashlib.sha256(data).hexdigest()


def gpu_info(allow_cpu=False):
    import torch
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        return {"device": "cuda", "name": p.name, "memory_gb": round(p.total_memory / 2**30, 2)}
    if not allow_cpu:
        raise RuntimeError("No CUDA GPU detected. Select a GPU runtime or explicitly use --allow-cpu for a small test.")
    return {"device": "cpu", "name": "CPU test", "memory_gb": 0}


def verify_dataset(path):
    # Trainers read ZIP members directly; reject unsafe paths, duplicates and oversized archives.
    with zipfile.ZipFile(path) as z:
        names = set()
        total = 0
        for f in z.infolist():
            name = f.filename
            p = Path(name)
            if p.is_absolute() or ".." in p.parts or "\\" in name or name in names:
                raise ValueError("Unsafe or duplicate ZIP member")
            names.add(name)
            total += f.file_size
            if f.file_size > 128 * 1024**2 or total > 12 * 1024**3 or len(names) > 50000:
                raise ValueError("Dataset exceeds archive limits (128 MiB per member, 12 GiB expanded, 50,000 members)")
        pairs = [n for n in names if n.startswith("images/") and n.endswith(".png") and "instances/" + n[len("images/"):] in names]
        if not pairs:
            raise ValueError("No images/ and instances/ PNG pairs found")


class Runner:
    def __init__(self, api, gpu, root):
        self.api, self.gpu, self.root = api, gpu, Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.instance = str(uuid.uuid4())
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.exit_event = threading.Event()
        self.job = None
        self.thread = None
        self.history = []
        self.message = "Ready"

    def note(self, message):
        with self.lock:
            self.message = str(message)[-500:]
        print(message, flush=True)

    def epoch(self, values):
        clean = {}
        for k, v in values.items():
            try:
                n = float(v)
                clean[k] = n if math.isfinite(n) else None
            except (ValueError, TypeError):
                clean[k] = None
        with self.lock:
            if clean.get("epoch") == 1:
                self.history = []
            self.history.append(clean)
            self.history = self.history[-300:]

    def payload(self):
        with self.lock:
            return {"instance": self.instance, "gpu": self.gpu, "job": self.job, "history": list(self.history), "message": self.message}

    def heartbeat(self):
        return self.api.request("POST", "/heartbeat", self.payload())

    def headers(self, job):
        return {"X-HH-Job": job, "X-HH-Instance": self.instance}

    def keep_trying(self, fn, max_seconds=1200):
        """Bounded recovery during real transfers, not artificial Colab keep-alives."""
        end = time.monotonic() + max_seconds
        delay = 1
        while not self.exit_event.is_set():
            try:
                return fn()
            except TransportError as e:
                if time.monotonic() >= end:
                    raise
                self.note(f"Temporary connection interruption: {e}; retrying")
                self.exit_event.wait(delay + random.random())
                delay = min(30, delay * 2)
        raise RuntimeError("Agent stopped")

    def download(self, j, path):
        a = j["dataset"]
        if not a["complete"] or len(a["parts"]) != math.ceil(a["size"] / CHUNK):
            raise ValueError("Incomplete dataset manifest")
        if not 0 < a["size"] <= 8 * 1024**3:
            raise ValueError("Dataset exceeds 8 GiB transfer limit")
        temp = path.with_suffix(".part")
        # A previous partial download is replaced, not appended.
        if temp.exists():
            temp.unlink()
        free = shutil.disk_usage(path.parent).free
        if free < a["size"] + 2 * 1024**3:
            raise ValueError("Insufficient Colab disk space: need dataset size plus at least 2 GiB of scratch space; model preprocessing may require more")
        with temp.open("wb") as f:
            for i, expected in enumerate(a["parts"]):
                if self.stop_event.is_set():
                    raise InterruptedError("Cancelled while downloading")
                b = self.keep_trying(lambda: self.api.request("GET", f"/dataset/{i}", headers=self.headers(j["id"]), binary=True))
                if len(b) != min(CHUNK, a["size"] - i * CHUNK) or sha(b) != expected:
                    raise ValueError(f"Dataset chunk {i} failed verification")
                f.write(b)
                self.note(f"Dataset download {i+1}/{len(a['parts'])}")
        if temp.stat().st_size != a["size"]:
            raise ValueError("Dataset size mismatch")
        os.replace(temp, path)
        verify_dataset(path)

    def upload(self, j, path):
        ident = {"job": j["id"], "instance": self.instance}
        size = path.stat().st_size
        a = self.keep_trying(lambda: self.api.request("POST", "/model/begin", {**ident, "size": size}))
        count = math.ceil(size / CHUNK)
        with path.open("rb") as f:
            for i in range(count):
                data = f.read(CHUNK)
                h = sha(data)
                if i < len(a["parts"]):
                    if a["parts"][i] != h:
                        raise ValueError("Stored model chunk differs from local result")
                else:
                    self.keep_trying(lambda: self.api.request("PUT", f"/model/{i}", raw=data, headers={**self.headers(j["id"]), "X-HH-SHA256": h}))
                self.note(f"Persisting model {i+1}/{count}")
        self.keep_trying(lambda: self.api.request("POST", "/model/commit", ident))

    def train(self, j, dataset, output):
        import torch
        import train_torch
        import train_yolo
        settings = j["settings"]
        kind = settings["model"]
        trainer = train_torch if kind == "unet" else train_yolo
        args = trainer.build_parser().parse_args([str(dataset), "--out", str(output)])
        allowed = ("epochs", "batch", "width", "steps", "crop", "lr", "aug", "scale_jit", "ear_bias", "val", "seed", "scale", "label", "size")
        for key in allowed:
            if hasattr(args, key) and key in settings:
                setattr(args, key, settings[key])
        args.workers = min(4, os.cpu_count() or 2)
        if kind == "unet":
            args.device = "cuda" if self.gpu["device"] == "cuda" else "cpu"
        if kind == "heads":
            from gpu_server import fetch_site_heads
            args.init = fetch_site_heads("https://harvest-hawk.atkhan.info")
            if not args.init:
                raise RuntimeError("Could not retrieve published HarvestHawk starting weights")
        if self.gpu["device"] == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU disappeared")
        if self.stop_event.is_set():
            raise InterruptedError("Cancelled before training")
        return Path(trainer.run(args, log=self.note, stop=self.stop_event.is_set, on_epoch=self.epoch))

    def execute(self, j):
        work = self.root / j["id"]
        work.mkdir(parents=True, exist_ok=True)
        ident = {"job": j["id"], "instance": self.instance}
        final = None
        try:
            dataset = work / "dataset.zip"
            self.download(j, dataset)
            self.note("Dataset verified; training on " + self.gpu["name"])
            model = self.train(j, dataset, work / "out")
            self.note("Training returned; saving result to R2")
            self.upload(j, model)
            final = {"state": "stopped" if self.stop_event.is_set() else "done", "message": "Model verified and persisted in R2"}
        except InterruptedError:
            final = {"state": "cancelled", "message": "Cancelled before a model was produced"}
        except Exception as e:
            self.note(f"Training/transfer failed: {type(e).__name__}: {e}")
            final = {"state": "error", "error": f"{type(e).__name__}: {str(e)[:350]}", "message": "Training or transfer failed"}
        try:
            self.keep_trying(self.heartbeat)
            self.keep_trying(lambda: self.api.request("POST", "/finish", {**ident, **final}))
            self.note(final["message"])
        except Exception as e:
            self.note(f"Could not publish final state: {e}; local files remain in {work}")

    def loop(self, idle_seconds=600):
        last_activity = time.monotonic()
        last_started = None
        delay = 1
        try:
            while not self.exit_event.is_set():
                try:
                    state = self.heartbeat()
                    delay = 1
                    j = state.get("job")
                    if state.get("released") or (j and j.get("stop")):
                        self.stop_event.set()
                    if self.thread and self.thread.is_alive():
                        last_activity = time.monotonic()
                    elif state.get("released"):
                        self.note("Session released; agent exiting. Stop the Colab runtime separately.")
                        break
                    elif j and j["state"] in ("queued", "running") and j["id"] != last_started:
                        claimed = self.api.request("POST", "/claim", {"job": j["id"], "instance": self.instance})
                        self.stop_event.clear()
                        if claimed.get("stop"):
                            self.stop_event.set()
                        with self.lock:
                            self.job, self.history = j["id"], []
                            self.message = "Job claimed"
                        last_started = j["id"]
                        self.thread = threading.Thread(target=self.execute, args=(claimed,), daemon=True)
                        self.thread.start()
                        last_activity = time.monotonic()
                    elif j and j["state"] == "uploading":
                        # Only a genuinely progressing upload extends the idle deadline.
                        marker = (j["id"], len(j["dataset"]["parts"]))
                        if marker != getattr(self, "_upload_marker", None):
                            self._upload_marker = marker
                            last_activity = time.monotonic()
                    if not (self.thread and self.thread.is_alive()) and time.monotonic() - last_activity > idle_seconds:
                        self.note("No active work; idle deadline reached. Agent exiting.")
                        break
                    self.exit_event.wait(5)
                except TransportError as e:
                    self.note(f"Gateway disconnected: {e}; reconnecting")
                    self.exit_event.wait(delay + random.random())
                    delay = min(30, delay * 2)
                    if not (self.thread and self.thread.is_alive()) and time.monotonic() - last_activity > idle_seconds:
                        break
        except KeyboardInterrupt:
            self.note("Notebook interrupted; requesting cooperative training stop.")
        finally:
            self.stop_event.set()
            self.exit_event.set()
            if self.thread and self.thread.is_alive():
                self.thread.join(timeout=30)


def run_registered(origin, session_id, agent_token, root="/tmp/hh_gateway_v2", idle_seconds=600):
    """Run an already paired, scoped agent supplied through the official CLI."""
    if not 30 <= idle_seconds <= 1800:
        raise ValueError("Invalid idle deadline")
    uuid.UUID(session_id)
    gpu = gpu_info(False)
    api = Gateway(origin, agent_token, session_id)
    runner = Runner(api, gpu, Path(root) / session_id)
    runner.heartbeat()
    print("HarvestHawk GPU registered:", gpu["name"], flush=True)
    runner.loop(idle_seconds=idle_seconds)


def run(origin=DEFAULT_GATEWAY, admin_token=None, root="/tmp/hh_gateway_v2", allow_cpu=False, idle_seconds=600):
    if not 30 <= idle_seconds <= 1800:
        raise ValueError("Idle deadline must be between 30 and 1800 seconds")
    gpu = gpu_info(allow_cpu)
    admin = Gateway(origin, admin_token or getpass.getpass("Session provisioning token: "))
    # Creation is not automatically retried: a lost response must not allocate multiple sessions.
    session = admin.request("POST", "/v2/sessions", {}, attempts=1)
    del admin
    api = Gateway(origin, session["agent"], session["id"])
    runner = Runner(api, gpu, Path(root) / session["id"])
    runner.heartbeat()
    print("GPU:", gpu["name"], flush=True)
    print("Open the preview and enter this ONE-TIME pairing code (expires in 15 minutes):", flush=True)
    print(origin.rstrip("/") + "/#train", flush=True)
    print(session["id"] + "." + session["pair"], flush=True)
    print("Keep this notebook cell running during the actual training job.", flush=True)
    runner.loop(idle_seconds=idle_seconds)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default=DEFAULT_GATEWAY)
    p.add_argument("--root", default="/tmp/hh_gateway_v2")
    p.add_argument("--allow-cpu", action="store_true")
    p.add_argument("--idle-seconds", type=int, default=600)
    a = p.parse_args()
    run(a.url, root=a.root, allow_cpu=a.allow_cpu, idle_seconds=a.idle_seconds)
