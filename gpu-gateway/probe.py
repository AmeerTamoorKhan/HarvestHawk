"""Finite, authenticated HTTPS connectivity test. No tunnels or keep-alive tricks."""
import argparse
import getpass
import json
import random
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


OPENER = urllib.request.build_opener(NoRedirect())


def call(base, token, path, body=None, attempts=4):
    data = None if body is None else json.dumps(body).encode()
    for attempt in range(attempts):
        start = time.monotonic()
        req = urllib.request.Request(base + path, data=data, headers={
            "Authorization": "Bearer " + token, "Content-Type": "application/json",
            "Accept": "application/json", "Cache-Control": "no-store",
            "User-Agent": "HarvestHawk-GPU/2.0",
        })
        try:
            with OPENER.open(req, timeout=10) as response:
                result = json.loads(response.read(65536))
                return result, round((time.monotonic() - start) * 1000)
        except urllib.error.HTTPError as exc:
            if exc.code not in (408, 429, 500, 502, 503, 504) or attempt == attempts - 1:
                raise RuntimeError(f"Gateway returned HTTP {exc.code} ({exc.reason}) for {path}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            reason = getattr(exc, "reason", exc)
            if isinstance(reason, ssl.SSLCertVerificationError):
                raise RuntimeError(f"TLS certificate verification failed: {reason}") from exc
            if attempt == attempts - 1:
                raise RuntimeError(f"Gateway unreachable after {attempts} attempts: {type(reason).__name__}: {reason}") from exc
        time.sleep(min(8, 2 ** attempt) + random.random() * 0.5)
    raise RuntimeError("Request failed")


def run(base, token, count=6, interval=5):
    u = urllib.parse.urlsplit(base)
    if u.scheme != "https" or not u.hostname or u.username or u.password or u.query or u.fragment or u.path not in ("", "/"):
        raise ValueError("Provide the HTTPS origin of the isolated gateway")
    if len(token) < 32 or not 1 <= count <= 30 or not 2 <= interval <= 15:
        raise ValueError("Invalid token length, count or interval")
    base = base.rstrip("/")
    probe_id = str(uuid.uuid4())
    print("Probe:", probe_id, flush=True)
    storage, ms = call(base, token, "/v1/storage-check", {})
    if not storage.get("verified"):
        raise RuntimeError("R2 verification failed")
    print(f"Private R2 write/read/delete: PASS ({ms} ms)", flush=True)
    for seq in range(1, count + 1):
        ack, ms = call(base, token, "/v1/heartbeat", {"id": probe_id, "seq": seq, "protocol": 1})
        if ack.get("protocol") != 1 or ack.get("id") != probe_id or ack.get("accepted_seq") != seq:
            raise RuntimeError("Heartbeat acknowledgement mismatch")
        print(f"Heartbeat {seq}/{count}: PASS ({ms} ms)", flush=True)
        if seq < count:
            time.sleep(interval)
    # A replay must not advance or refresh the persisted state.
    replay, _ = call(base, token, "/v1/heartbeat", {"id": probe_id, "seq": count, "protocol": 1})
    if replay.get("last_seen") != ack.get("last_seen"):
        raise RuntimeError("Duplicate heartbeat unexpectedly refreshed state")
    status, _ = call(base, token, "/v1/status/" + probe_id)
    if status.get("seq") != count or status.get("status") != "online":
        raise RuntimeError("Persisted session status mismatch")
    print("Duplicate request and persisted status: PASS", flush=True)
    print("Connectivity probe complete. No training job was started.", flush=True)
    return probe_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--interval", type=float, default=5)
    args = parser.parse_args()
    run(args.url, getpass.getpass("Gateway probe token: "), args.count, args.interval)
