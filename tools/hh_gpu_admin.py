#!/usr/bin/env python3
"""Administrator-only invitation management."""
import argparse
import getpass
import json
from gpu_agent import Gateway, DEFAULT_GATEWAY

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    sub.add_parser("list")
    c=sub.add_parser("invite");c.add_argument("label")
    d=sub.add_parser("disable");d.add_argument("id")
    r=sub.add_parser("reset-access",help="Replace researcher access code; preserve enrolled device");r.add_argument("id")
    a=p.parse_args()
    api=Gateway(DEFAULT_GATEWAY,getpass.getpass("GPU_V3_ADMIN_TOKEN: ").strip())
    if a.command=="invite":
        result=api.request("POST","/v3/admin/accounts",{"label":a.label},attempts=1)
        print("Share the individual access code privately, not the admin token.")
    elif a.command=="disable":
        result=api.request("POST","/v3/admin/disable",{"id":a.id})
    elif a.command=="reset-access":
        result=api.request("POST","/v3/admin/reset-access",{"id":a.id},attempts=1)
        print("Previous researcher code revoked. Save the new access code privately. Enrolled device unchanged.")
    else:result=api.request("GET","/v3/admin/accounts")
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
