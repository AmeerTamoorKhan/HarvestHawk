# HarvestHawk GPU Gateway V2 — isolated integration preview

The verified Phase 1 probe remains available at /health and /v1/*. This branch
adds a real browser-to-GPU training workflow on the existing dev Worker,
without changing the production Worker or its main branch. The preview
contains the existing HarvestHawk frontend and its new Remote GPU panel.

## Deploy and test
From the repository root, on gpu-connectivity-v2:

    git pull --ff-only origin gpu-connectivity-v2
    python3 build.py
    node --test gpu-gateway/tests/session.test.mjs
    python3 -m unittest discover -s gpu-gateway/tests -p 'test_*.py'
    npx wrangler deploy --config gpu-gateway/wrangler.jsonc

The tests use mock Cloudflare storage; they do not prove live GPU training.
The migration adds a separate SQLite Durable Object class GPUSession. The
existing ConnectivityProbe and private harvesthawk-gpu R2 bucket remain.

Create a separate provisioning secret (not the probe token):

    SESSION_TOKEN=$(openssl rand -hex 32)
    printf '%s' "$SESSION_TOKEN" | npx wrangler secret put GPU_SESSION_ADMIN_TOKEN --config gpu-gateway/wrangler.jsonc
    printf '%s' "$SESSION_TOKEN" | pbcopy

Save this secret securely. Never put it in website code, GitHub, or chat.
The existing GPU_PROBE_TOKEN is unchanged.

1. Open https://harvesthawk-gpu-gateway-dev.drop-in-26c.workers.dev/#train
2. Open the V2 Colab notebook linked from the Remote GPU panel. Use a runtime
   and plan that permit this remote training workflow; select a CUDA GPU.
   Alternatively run tools/gpu_agent.py on a GPU you control after installing
   the same dependencies as the existing trainers.
3. Run the notebook setup and agent cells. Enter the new session provisioning
   secret in the hidden prompt. The agent prints a one-time pairing code.
4. Paste only that code in the preview site and click Pair GPU.
5. Export/select a small HarvestHawk dataset ZIP or use simulator captures.
   Select U-Net or YOLO and a short run (e.g. 1–2 epochs) for validation.
   Click Train on GPU (gateway). The browser chunks the dataset into private
   R2, the agent claims the job, downloads and verifies every chunk and invokes
   the existing trainer. The chart receives epoch metrics.
6. When the model is persisted, click Load saved model; browser inference
   works for U-Net and YOLO if the latter exports ONNX successfully. Download
   the ZIP before starting another job or the session expires.
7. Click Stop agent and separately disconnect/delete the Colab runtime to
   release compute. Stop training is cooperative; no epoch can be interrupted
   instantly by the gateway.

## Preview boundaries
- Pairing code expires after 15 minutes; the scoped browser/agent tokens and
  artifacts expire after 24 hours. No anonymous GPU allocation. The browser
  defaults to sessionStorage; opt-in remembers its session in localStorage on
  a trusted device. Production will need stronger user authentication,
  access controls and CSP/supply-chain review.
- Single active job, up to three jobs per session, 8 GiB dataset, 512 MiB model.
  The most recent job is visible; old artifacts expire with the session.
  Captures are emitted as deterministic ZIP64 streams in 4 MiB chunks without
  constructing a complete in-memory ZIP. ZIPs from disk are sliced directly.
  A partially uploaded dataset can resume with identical content/order; older
  interrupted capture ZIP jobs must be cancelled before using the new format.
  Colab disk space is checked before download; expanded ZIP size is limited
  to 12 GiB. U-Net still decodes images into RAM, so successful upload does not
  guarantee a large training job fits. Large datasets need live stress testing.
- Gateway connection retries use deadlines and jitter. Running training
  proceeds independently of browser connection, while the agent is alive.
  A Colab runtime that is destroyed cannot yet resume the optimizer or job.
  Full checkpoint persistence, automatic replacement, live validation previews,
  remote inference for models lacking ONNX and one-click Colab CLI provisioning
  are not implemented. Do not promise unlimited Colab sessions.
- R2 objects are session-scoped, private, and cleaned by a DO alarm. Usage is
  billed according to the Cloudflare plan; verify cleanup and set an R2
  lifecycle rule for the gateway-v2/ prefix as a safety net if desired.
- Test network interruption, upload retry, browser refresh, stop and
  cross-session isolation on the deployed preview before production.

## Notebook-free provisioning (Mac preview)

Requires official Colab CLI and permitted GPU usage, plus Python keyring.
The V2 helper uses port 8768, exact preview Origin/Host checks and a separate
browser authorization code. Google credentials stay in the CLI's own storage.
Only the scoped agent token is transmitted to the runtime via CLI stdin.

    python3 -m pip install keyring
    python3 tools/hh_gateway_helper.py setup
    python3 tools/hh_gateway_helper.py serve

Enter your existing GPU_SESSION_ADMIN_TOKEN in the hidden setup prompt.
The helper copies a separate local browser access code to the clipboard.
In the preview expand One-time local helper setup, paste that code, and
Authorize helper. Allow local network access in the browser if prompted.
Click Start Colab GPU. The helper allocates a unique hh-v2-* runtime and
pairs automatically. No notebook required. Click Release GPU to request a
cooperative stop; the helper verifies CLI termination. Idle agents exit
after ten minutes without work; the helper releases their runtime.
For testing keep the helper Terminal open. Once verified, stop it while
idle and run python3 tools/hh_gateway_helper.py install for login startup.
If Keychain/CLI access requires interaction use the foreground helper.
The helper never stops pre-existing sessions. On helper restart use
Reconnect managed GPU or Release GPU; it does not allocate another runtime
until the recorded one is released. If the gateway is unavailable and
release cannot be verified, inspect colab sessions and stop ONLY the
specific managed runtime if willing to lose unsaved progress.
The manual notebook remains a fallback. No checkpoint recovery yet.

The helper passes `colab exec --timeout 0` to prevent the CLI's output-silence
limit from aborting a legitimate training execution. This does not disable
Colab runtime limits or the agent's bounded idle exit. Diagnostic output is
classified rather than logged verbatim to protect credentials. If exec exits
unexpectedly while the remote agent/job may be active, the helper preserves
that runtime for explicit recovery/release rather than destroying it.

## Custom-domain cutover
The frontend and local helper accept the exact HTTPS preview origin and
https://harvest-hawk.atkhan.info. Keep the existing gateway Worker and its
workers.dev endpoint, bindings, secrets and Durable Object identities.
Deploy this branch to that Worker before moving the custom domain from the
old static Worker. Do not delete the old Worker; it provides a rollback.
The helper and GPU agent continue using the existing canonical gateway URL.
Browser storage is origin-scoped: authorize the helper once on the new domain
using the existing local access code (copy-code), then reconnect a managed
session if needed. Export browser-only datasets and models before switching.
The domain move itself is a Cloudflare dashboard operation; this commit does
not change DNS or routes. Do not enable the new frontend on the old static
Worker, which does not implement /v2 APIs.

## V3 invite-only cloud control beta
No browser-to-localhost traffic in Cloud control mode. The helper uses outbound
HTTPS to a Durable Object, while training uses the existing V2 data plane. It
does not bypass Google limits. One enrolled device per invitation; Windows/Linux
foreground helper is provisional and requires a working official CLI and secure
OS keyring. macOS automatic login supported after live testing.

Administrator: deploy the branch, then configure a NEW dedicated secret named
GPU_V3_ADMIN_TOKEN (keep GPU_SESSION_ADMIN_TOKEN and GPU_PROBE_TOKEN unchanged).
Use python3 tools/hh_gpu_admin.py invite "Researcher label" to create an individual
access code; enter the administrator secret only in the terminal prompt. Share the
individual code privately. List or disable accounts via the same script. Disabling
blocks new allocations, not existing V2 artifact access; release active GPUs first.
No Google sign-in to HarvestHawk yet; invite bearer credentials are the account
authentication. No daily GPU-start limit. Limits: 20 invitations,
3 jobs per session, 8 GiB dataset, 512 MiB model, 24-hour session artifact TTL.
These limits are not a hard billing cap. R2 usage is paid by the site owner.

Researcher: install the official Colab CLI, authenticate your own Google account
and verify colab sessions. Clone this branch; install keyring with Python. In
HarvestHawk select Cloud control, sign in with your individual access code and
generate a short-lived device code. Run python3 tools/hh_cloud_helper.py setup
and enter only that device code. Then run python3 tools/hh_cloud_helper.py serve.
The helper stores its device token in the system keyring. Start/Release GPU from
the site. Do not run legacy and V3 provisioning helpers simultaneously. Release
any old runtime before migrating; V3 uses a separate local session record.
After successful foreground validation, macOS users can install the login agent:
python3 tools/hh_cloud_helper.py install (stop the foreground helper while idle first).
Browser credentials remain scoped to the origin and trusted browser. A Mac/PC
must be online for new allocations and verified release. If a command response
is lost, it expires rather than allocating twice. Existing training can continue
during a browser/helper control outage while its Colab runtime survives. No
checkpoint resume, device replacement UI or public self-service registration yet.

### Recover a researcher access code
Run `python3 tools/hh_gpu_admin.py list` to identify the existing account, then
`python3 tools/hh_gpu_admin.py reset-access ACCOUNT_ID` with the V3 administrator
secret. Save the new code privately. This replaces the researcher credential,
invalidates outstanding device enrollment codes, and preserves the account ID,
enrolled helper, and existing session. Sign in again in each browser. It does
not revoke previously issued V2 session capabilities; they expire separately.
If the account is absent, resetting cannot recreate its registration.
