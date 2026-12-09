import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { webcrypto, randomUUID, createHash } from "node:crypto";
globalThis.crypto ??= webcrypto;

// A fast, dependency-free behavioral test. The actual Cloudflare runtime,
// migrations, network faults and R2 must still be tested in the preview.
const original=await readFile(new URL("../session.mjs",import.meta.url),"utf8");
const source=original.replace('import { DurableObject } from "cloudflare:workers";','class DurableObject { constructor(ctx, env){this.ctx=ctx;this.env=env;} }');
const {dispatchV2,GPUSession}=await import("data:text/javascript;base64,"+Buffer.from(source).toString("base64"));
class Store {
  constructor(){this.values=new Map();}
  async get(k){return structuredClone(this.values.get(k));}
  async put(k,v){this.values.set(k,structuredClone(v));}
  async transaction(fn){return await fn(this);}
  async setAlarm(t){this.alarm=t;}
  async deleteAll(){this.values.clear();}
}
class Bucket {
  constructor(){this.objects=new Map();}
  async put(key,value){this.objects.set(key,new Uint8Array(value));}
  async get(key){const b=this.objects.get(key);return b?{size:b.byteLength,body:new Response(b).body}:null;}
  async list({prefix}){return {objects:[...this.objects.keys()].filter(k=>k.startsWith(prefix)).map(key=>({key})),truncated:false};}
  async delete(keys){for(const k of Array.isArray(keys)?keys:[keys])this.objects.delete(k);}
}
function fixture(){
  const env={GPU_SESSION_ADMIN_TOKEN:"a".repeat(64),GPU_BUCKET:new Bucket()};
  const objects=new Map();
  env.SESSIONS={idFromName:x=>x,get(id){
    if(!objects.has(id)){
      const ctx={storage:new Store()};
      const obj=new GPUSession(ctx,env);
      objects.set(id,obj);
    }
    const obj=objects.get(id);
    return {fetch:(req,init)=>obj.fetch(req instanceof Request?req:new Request(req,init))};
  }};
  async function req(path,method="GET",token,body,headers={}){
    const raw=body instanceof Uint8Array;
    const h={...headers,...(token?{Authorization:"Bearer "+token}:{}),...(body===undefined?{}:{"Content-Type":raw?"application/octet-stream":"application/json"})};
    return await dispatchV2(new Request("https://test.example"+path,{method,headers:h,body:body===undefined?undefined:raw?body:JSON.stringify(body)}),env);
  }
  return {env,req,objects};
}
const hash=x=>createHash("sha256").update(x).digest("hex");
const settings={model:"unet",label:"wheat",size:"s",width:16,epochs:1,batch:2,steps:5,crop:128,lr:0.002,aug:0.2,scale_jit:0.5,ear_bias:0.7,val:0.15,seed:1,scale:0};
test("isolated pairing, integrity, idempotency, job and model lifecycle",async()=>{
  const {env,req}=fixture();
  assert.equal((await req("/v2/sessions","POST",undefined,{})).status,401);
  const c=await req("/v2/sessions","POST",env.GPU_SESSION_ADMIN_TOKEN,{});
  assert.equal(c.status,201);
  const s=await c.json(), p="/v2/sessions/"+s.id;
  const owner="b".repeat(64), other="c".repeat(64), instance=randomUUID(), job=randomUUID();
  assert.equal((await req(p+"/status")).status,401);
  assert.equal((await req(p+"/pair","POST",undefined,{pair:s.pair,owner})).status,200);
  assert.equal((await req(p+"/pair","POST",undefined,{pair:s.pair,owner})).status,200);
  assert.equal((await req(p+"/pair","POST",undefined,{pair:s.pair,owner:other})).status,403);
  assert.equal((await req(p+"/status","GET",s.agent)).status,404);
  assert.equal((await req(p+"/heartbeat","POST",s.agent,{instance,gpu:{name:"Test GPU",device:"cuda",memory_gb:24}})).status,200);
  assert.equal((await req(p+"/heartbeat","POST",s.agent,{instance:randomUUID()})).status,409);
  const st=await (await req(p+"/status","GET",owner)).json();
  assert.equal(st.online,true);assert.equal(st.agent.gpu.name,"Test GPU");
  assert.equal("agent_hash" in st,false);
  const dataset=new Uint8Array([1,2,3,4]), model=new Uint8Array([5,6,7]);
  const start={id:job,size:dataset.length,settings};
  assert.equal((await req(p+"/job","POST",owner,start)).status,200);
  assert.equal((await req(p+"/job","POST",owner,start)).status,200);
  assert.equal((await req(p+"/job","POST",owner,{...start,id:randomUUID()})).status,409);
  assert.equal((await req(p+"/dataset/commit","POST",owner,{job})).status,409);
  const dh={"X-HH-Job":job,"X-HH-SHA256":hash(dataset)};
  assert.equal((await req(p+"/dataset/0","PUT",owner,new Uint8Array([1,2,3,8]),dh)).status,422);
  assert.equal((await req(p+"/dataset/0","PUT",owner,dataset,dh)).status,200);
  assert.equal((await (await req(p+"/dataset/0","PUT",owner,dataset,dh)).json()).duplicate,true);
  assert.equal((await req(p+"/dataset/commit","POST",owner,{job})).status,200);
  assert.equal((await req(p+"/claim","POST",s.agent,{job,instance})).status,200);
  assert.equal((await req(p+"/claim","POST",s.agent,{job,instance})).status,200);
  const ah={"X-HH-Job":job,"X-HH-Instance":instance};
  const got=await req(p+"/dataset/0","GET",s.agent,undefined,ah);
  assert.deepEqual(new Uint8Array(await got.arrayBuffer()),dataset);
  assert.equal((await req(p+"/dataset/0","GET",other,undefined,ah)).status,401);
  assert.equal((await req(p+"/finish","POST",s.agent,{job,instance,state:"done"})).status,409);
  assert.equal((await req(p+"/model/begin","POST",s.agent,{job,instance,size:model.length})).status,200);
  assert.equal((await req(p+"/model/0","PUT",s.agent,model,{...ah,"X-HH-SHA256":hash(model)})).status,200);
  assert.equal((await req(p+"/model/commit","POST",s.agent,{job,instance})).status,200);
  assert.equal((await req(p+"/finish","POST",s.agent,{job,instance,state:"done"})).status,200);
  const result=await req(p+"/model/0","GET",owner,undefined,{"X-HH-Job":job});
  assert.deepEqual(new Uint8Array(await result.arrayBuffer()),model);
  assert.equal((await (await req(p+"/status","GET",owner)).json()).job.state,"done");
  assert.equal((await req(p+"/release","POST",owner,{})).status,200);
  assert.equal((await req(p+"/job","POST",owner,{...start,id:randomUUID()})).status,409);
  assert.equal(env.GPU_BUCKET.objects.size,2);
});
test("cancel before claim, session isolation and expiration cleanup",async()=>{
  const {env,req,objects}=fixture();
  const a=await (await req("/v2/sessions","POST",env.GPU_SESSION_ADMIN_TOKEN,{})).json();
  const b=await (await req("/v2/sessions","POST",env.GPU_SESSION_ADMIN_TOKEN,{})).json();
  const p="/v2/sessions/"+a.id, q="/v2/sessions/"+b.id, owner="d".repeat(64), other="e".repeat(64), id=randomUUID();
  await req(p+"/pair","POST",undefined,{pair:a.pair,owner});
  await req(q+"/pair","POST",undefined,{pair:b.pair,owner:other});
  assert.equal((await req(q+"/status","GET",owner)).status,401);
  await req(p+"/job","POST",owner,{id,size:1,settings});
  assert.equal((await req(p+"/stop","POST",owner,{job:id})).status,200);
  assert.equal((await (await req(p+"/status","GET",owner)).json()).job.state,"cancelled");
  const o=objects.get(a.id), state=await o.ctx.storage.get("session");
  state.expires=Date.now()-1;await o.ctx.storage.put("session",state);
  const key="gateway-v2/"+a.id+"/test";await env.GPU_BUCKET.put(key,new Uint8Array([1]));
  assert.equal((await req(p+"/status","GET",owner)).status,410);
  await o.alarm();
  assert.equal(env.GPU_BUCKET.objects.has(key),false);
  assert.equal((await req(p+"/status","GET",owner)).status,404);
});
