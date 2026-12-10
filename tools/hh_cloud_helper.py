#!/usr/bin/env python3
"""Invite-only outbound GPU control. No listener or administrator secret."""
import argparse
import contextlib
import getpass
import os
from pathlib import Path
import plistlib
import random
import re
import secrets
import subprocess
import sys
import time

import hh_gateway_helper as legacy
from gpu_agent import Gateway, DEFAULT_GATEWAY, APIError

SERVICE = "HarvestHawk-Gateway-V3"
CODE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\.[0-9a-f]{64}")
ROOT = Path.home()/".config"/"harvesthawk-v3"
PLIST = Path.home()/"Library"/"LaunchAgents"/"com.harvesthawk.gateway-v3.plist"


def keyring():
    import keyring as kr
    return kr


def get_device():
    value=keyring().get_password(SERVICE,"device")
    if not value or not CODE.fullmatch(value):
        raise RuntimeError("Run hh_cloud_helper.py setup first")
    return value


def setup():
    code=getpass.getpass("One-time HarvestHawk device code: ").strip()
    if not CODE.fullmatch(code):
        raise ValueError("Invalid device code")
    ident=code.split(".")[0]
    kr=keyring()
    saved=kr.get_password(SERVICE,"device")
    if saved and saved.split(".")[0]!=ident:
        raise RuntimeError("This OS user already has a different HarvestHawk device.")
    device=saved or ident+"."+secrets.token_hex(32)
    legacy.cli("sessions")
    kr.set_password(SERVICE,"device",device)
    api=Gateway(DEFAULT_GATEWAY,device)
    api.request("POST","/v3/enroll",{"code":code,"device":device.split(".")[1]})
    print("Device enrolled. Google CLI authenticated. Run serve; no browser localhost access required.",flush=True)


@contextlib.contextmanager
def process_lock(root):
    root.mkdir(mode=0o700,parents=True,exist_ok=True)
    file=open(root/"helper.lock","a+b")
    try:
        if os.name=="nt":
            import msvcrt
            file.seek(0,2)
            if file.tell()==0:file.write(b"0");file.flush()
            file.seek(0)
            try:msvcrt.locking(file.fileno(),msvcrt.LK_NBLCK,1)
            except OSError:raise RuntimeError("Another V3 helper is running")
        else:
            import fcntl
            try:fcntl.flock(file.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            except OSError:raise RuntimeError("Another V3 helper is running")
        yield
    finally:
        file.close()


class CloudManager(legacy.Manager):
    def __init__(self,api):
        self.api=api
        self.command_id=None
        super().__init__()

    def start_command(self,command):
        with self.lock:
            if self.thread and self.thread.is_alive():
                raise RuntimeError("Managed GPU operation already running")
            if self.state not in ("off","released"):
                raise RuntimeError("Release existing runtime first")
            self.command_id=command["id"]
            self.start(command["gpu"])

    def provision(self):
        if not self.command_id:raise RuntimeError("No authorized start command")
        return self.api.request("POST","/v3/provision",{"command":self.command_id})

    def worker(self,gpu):
        before=self.record["id"] if self.record else None
        super().worker(gpu)
        # Provisioning failures before persisting a new record cannot have
        # allocated a new runtime. Permit a fresh authorized attempt.
        after=self.record["id"] if self.record else None
        if self.state=="error" and before==after:
            self.note("released" if self.record else "off",self.message+" — no new runtime allocated")

    def cloud_snapshot(self):
        s=self.snapshot()
        return {k:s[k] for k in ("state","message","runtime","gpu")} | {"sessionId":s["session"]["id"] if s["session"] else None}

    def recover(self):
        super().recover()
        if self.state=="ready" and self.record:
            try:
                state=legacy.owner_api(self.record).request("GET","/status",attempts=1)
                if state.get("released") or not state.get("online"):
                    self.note("error","Managed runtime found but agent is offline. Release before starting a new GPU.")
            except Exception:
                self.note("error","Cannot verify gateway session. Release or inspect the managed runtime.")


def serve():
    device=get_device()
    account=device.split(".")[0]
    root=ROOT/account
    with process_lock(root):
        legacy.ROOT=root
        legacy.RECORD=root/"session.json"
        api=Gateway(DEFAULT_GATEWAY,device)
        manager=CloudManager(api)
        manager.recover()
        print("HarvestHawk outbound helper connected via HTTPS; no local port required.",flush=True)
        delay=2
        ack=None
        while True:
            try:
                if ack:
                    api.request("POST","/v3/ack",ack,attempts=1)
                    ack=None
                reply=api.request("POST","/v3/poll",{"snapshot":manager.cloud_snapshot()},attempts=1)
                command=reply.get("command")
                if command:
                    accepted=False
                    try:
                        if command["deadline"]<time.time()*1000:raise ValueError("Command expired")
                        if command["type"]=="start":
                            if reply.get("disabled"):raise ValueError("Account disabled")
                            manager.start_command(command)
                        elif command["type"]=="release":manager.release()
                        else:raise ValueError("Unknown command")
                        accepted=True
                    except Exception as e:
                        manager.note("error","Command rejected: "+type(e).__name__)
                    ack={"id":command["id"],"accepted":accepted}
                delay=2
                time.sleep((10 if manager.state in ("off","released") else 4)+random.random())
            except APIError as e:
                if e.status in (401,403):
                    print("Device authorization rejected; contact administrator.",flush=True)
                    return
                print("Control API temporarily unavailable (HTTP "+str(e.status)+")",flush=True)
                time.sleep(delay);delay=min(30,delay*2)
            except Exception as e:
                print("Cloud control temporarily disconnected: "+type(e).__name__,flush=True)
                time.sleep(delay+random.random());delay=min(30,delay*2)


def install():
    if sys.platform!="darwin":raise RuntimeError("Use serve on Windows/Linux; automatic startup currently macOS only")
    get_device()
    path=os.pathsep.join(dict.fromkeys([str(Path.home()/".local/bin"),str(Path(sys.executable).parent),"/opt/homebrew/bin","/usr/local/bin","/usr/bin","/bin"]))
    log=Path.home()/"Library"/"Logs"/"harvesthawk-gateway-v3.log"
    log.parent.mkdir(parents=True,exist_ok=True);PLIST.parent.mkdir(parents=True,exist_ok=True)
    domain="gui/"+str(os.getuid())
    subprocess.run(["launchctl","bootout",domain,str(PLIST)],capture_output=True)
    cfg={"Label":"com.harvesthawk.gateway-v3","ProgramArguments":[sys.executable,str(Path(__file__).resolve()),"serve"],"EnvironmentVariables":{"PATH":path},"RunAtLoad":True,"StandardOutPath":str(log),"StandardErrorPath":str(log)}
    with PLIST.open("wb") as f:plistlib.dump(cfg,f)
    subprocess.run(["launchctl","bootstrap",domain,str(PLIST)],check=True)
    print("V3 login service installed. Log:",log)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=["setup","serve","install"])
    a=p.parse_args()
    try:{"setup":setup,"serve":serve,"install":install}[a.command]()
    except KeyboardInterrupt:pass
