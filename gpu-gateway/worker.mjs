import { DurableObject } from "cloudflare:workers";
import { dispatchV2 } from "./session.mjs";
import { dispatchV3 } from "./control.mjs";
export { GPUControl } from "./control.mjs";
export { GPUSession } from "./session.mjs";

// Phase 1 only: isolated, authenticated connectivity and R2 probes.
const VERSION = 1;
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;
const json = (data, status = 200) => Response.json(data, { status, headers: { "Cache-Control": "no-store" } });
const error = (message, status) => json({ error: message }, status);

async function authenticated(request, secret) {
  if (typeof secret !== "string" || secret.length < 32) return false;
  const header = request.headers.get("Authorization") || "";
  if (!header.startsWith("Bearer ") || header.length > 512) return false;
  const enc = new TextEncoder();
  const [a, b] = await Promise.all([
    crypto.subtle.digest("SHA-256", enc.encode(header.slice(7))),
    crypto.subtle.digest("SHA-256", enc.encode(secret)),
  ]);
  const x = new Uint8Array(a), y = new Uint8Array(b);
  let diff = 0;
  for (let i = 0; i < x.length; i++) diff |= x[i] ^ y[i];
  return diff === 0;
}

async function smallJson(request) {
  if (!request.body) throw new Error("Missing body");
  const reader = request.body.getReader();
  const decoder = new TextDecoder("utf-8", { fatal: true });
  let size = 0, text = "";
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      size += value.byteLength;
      if (size > 2048) { await reader.cancel(); throw new Error("Body too large"); }
      text += decoder.decode(value, { stream: true });
    }
    text += decoder.decode();
    return JSON.parse(text);
  } finally { reader.releaseLock(); }
}

export class ConnectivityProbe extends DurableObject {
  async fetch(request) {
    if (request.method === "GET") {
      const state = await this.ctx.storage.get("last");
      if (!state) return error("Unknown probe", 404);
      const age_ms = Math.max(0, Date.now() - state.last_seen);
      return json({ ...state, age_ms, status: age_ms <= 30000 ? "online" : "stale" });
    }
    const { id, seq } = await request.json();
    const result = await this.ctx.storage.transaction(async txn => {
      const previous = await txn.get("last");
      if (previous && seq <= previous.seq) return previous;
      const next = { id, seq, last_seen: Date.now(), first_seen: previous?.first_seen ?? Date.now() };
      await txn.put("last", next);
      return next;
    });
    // Retain a small diagnostic record for 24 hours after activity.
    await this.ctx.storage.setAlarm(Date.now() + 86400000);
    return json({ protocol: VERSION, id, accepted_seq: result.seq, last_seen: result.last_seen });
  }
  async alarm() { await this.ctx.storage.deleteAll(); }
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname.startsWith("/v3/")) return dispatchV3(request, env);
    if (url.pathname.startsWith("/v2/")) return dispatchV2(request, env);
    if (url.pathname !== "/health" && !url.pathname.startsWith("/v1/")) {
      if (env.ASSETS) return env.ASSETS.fetch(request);
      return error("Not found", 404);
    }
    if (url.pathname === "/health" && request.method === "GET")
      return json({ service: "harvesthawk-gpu-gateway-dev", protocol: VERSION });
    if (!env.GPU_PROBE_TOKEN || env.GPU_PROBE_TOKEN.length < 32)
      return error("Probe authentication not configured", 503);
    if (!(await authenticated(request, env.GPU_PROBE_TOKEN))) return error("Unauthorized", 401);
    try {
      if (url.pathname === "/v1/heartbeat" && request.method === "POST") {
        let data;
        try { data = await smallJson(request); } catch { return error("Invalid JSON body", 400); }
        if (!data || !UUID.test(data.id || "") || !Number.isSafeInteger(data.seq) || data.seq < 1 || data.protocol !== VERSION)
          return error("Invalid probe id, sequence or protocol", 400);
        const id = data.id.toLowerCase();
        return await env.PROBES.get(env.PROBES.idFromName(id)).fetch("https://internal/heartbeat", {
          method: "POST", body: JSON.stringify({ id, seq: data.seq }), headers: { "Content-Type": "application/json" }
        });
      }
      const match = url.pathname.match(/^\/v1\/status\/([^/]+)$/);
      if (match && request.method === "GET" && UUID.test(match[1])) {
        return await env.PROBES.get(env.PROBES.idFromName(match[1].toLowerCase())).fetch("https://internal/status");
      }
      if (url.pathname === "/v1/storage-check" && request.method === "POST") {
        const key = "connectivity-probe/" + crypto.randomUUID();
        const value = crypto.randomUUID();
        try {
          await env.GPU_BUCKET.put(key, value);
          const object = await env.GPU_BUCKET.get(key);
          if (!object || await object.text() !== value) return error("R2 integrity check failed", 502);
        } finally { await env.GPU_BUCKET.delete(key); }
        return json({ ok: true, storage: "R2", verified: true });
      }
      return error("Not found", 404);
    } catch (e) {
      console.error("Probe request failed", e?.name || "Error");
      return error("Gateway operation failed", 500);
    }
  }
};
