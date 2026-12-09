# HarvestHawk GPU Gateway — Phase 1 connectivity experiment

This is a deliberately isolated test Worker, not a production training backend.
It does not change the existing website, local helper, GPU server or trainers.
It proves outbound HTTPS from a permitted compute environment, authenticated
heartbeats with persisted sequence numbers, bounded retry, and a private R2
write/read/delete round trip. It creates no permanent dataset or model.

## Deploy from a terminal authenticated to your Cloudflare account

From the repository root on the gpu-connectivity-v2 branch:

    npx wrangler login
    npx wrangler deploy --config gpu-gateway/wrangler.jsonc
    npx wrangler secret put GPU_PROBE_TOKEN --config gpu-gateway/wrangler.jsonc

Generate a unique 32-byte random secret locally (for example
`openssl rand -hex 32`) and paste it at the Wrangler prompt. Keep it in a
password manager. Do not commit it, share it in chat, or put it in JavaScript.
Deployment before setting the secret is fail-closed. Use the dev Worker HTTPS
URL printed by Wrangler, not the existing HarvestHawk domain.

## Test

    python3 gpu-gateway/probe.py --url https://YOUR-DEV-WORKER.workers.dev

Repeat from a permitted Colab environment: open a notebook, clone this branch,
then run the following in a cell, substituting the actual dev Worker origin.

    import sys, getpass
    sys.path.insert(0, "/content/HarvestHawk/gpu-gateway")
    from probe import run
    run("https://YOUR-DEV-WORKER.workers.dev", getpass.getpass("Gateway probe token: "))

Use a Colab plan/runtime that permits the intended remote GPU use. See
https://research.google.com/colaboratory/faq.html. This finite diagnostic does
not attempt to keep an idle runtime alive or evade quotas. A CPU runtime is
sufficient to test networking; reserve a GPU for genuine training tests.

Expected: R2 PASS, six heartbeat PASS lines, replay and persisted status PASS.
Without the token the authenticated endpoints must return 401 (503 until a
valid secret is configured). The last heartbeat becomes stale after 30 seconds.
Records expire after approximately 24 hours. R2 diagnostic objects are deleted.

## Not implemented yet

Browser pairing, per-user authentication, automatic GPU provisioning, training,
job leases, multipart transfer, checkpoint recovery and production deployment.
The single shared probe token is for one trusted operator only, not for browser
or multi-user access. No Cloudflare access tokens are required by the probe.
Delete the dev Worker when the experiment is no longer needed; keep the R2 bucket
private. No changes should be merged to main until the live tests pass.
