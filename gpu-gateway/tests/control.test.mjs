import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { webcrypto, randomUUID } from "node:crypto";
globalThis.crypto ??= webcrypto;
const source=(await readFile(new URL("../control.mjs",import.meta.url),"utf8")).replace('import { DurableObject } from "cloudflare:workers";','class DurableObject {constructor(ctx,env){this.ctx=ctx;this.env=env;}}');
const {GPUControl,dispatchV3}=await import("data:text/javascript;base64,"+Buffer.from(source).toString("base64"));
class Store{
  constructor(){this.values=new Map();}
  async get(k){return structuredClone(this.values.get(k));}
  async put(k,v){this.values.set(k,structuredClone(v));}
  async transaction(fn){return fn(this);}
}
const ADMIN="a".repeat(64), OFF={state:"off",message:"ready",runtime:null,gpu:null,sessionId:null};
function fixture(){
  const storage=new Store(),sessions=new Map();
  const env={GPU_V3_ADMIN_TOKEN:ADMIN,SESSIONS:{idFromName:x=>x,get(id){return {async fetch(url,init){
    if(sessions.has(id))return new Response(null,{status:409});
    sessions.set(id,JSON.parse(init.body));return new Response(null,{status:200});
  }};}}};
  const obj=new GPUControl({storage},env);
  env.CONTROL={idFromName:x=>x,get:()=>({fetch:r=>obj.fetch(r)})};
  const req=(path,method="GET",token,body)=>dispatchV3(new Request("https://site.test/v3"+path,{method,headers:{...(token?{Authorization:"Bearer "+token}:{}),...(body===undefined?{}:{"Content-Type":"application/json"})},body:body===undefined?undefined:JSON.stringify(body)}),env);
  async function data(path,method,token,body,status=200){
    const r=await req(path,method,token,body);const j=await r.json();assert.equal(r.status,status,JSON.stringify(j));return j;
  }
  async function invite(label,key){
    const a=await data("/admin/accounts","POST",ADMIN,{label},201);
    const code=(await data("/device-code","POST",a.accessCode,{})).code;
    await data("/enroll","POST",undefined,{code,device:key});
    return {...a,code,device:a.id+"."+key};
  }
  return {storage,sessions,env,req,data,invite};
}
test("roles, enrollment, session isolation and duplicate GPU commands",async()=>{
  const {storage,sessions,req,data,invite}=fixture();
  assert.equal((await req("/admin/accounts","POST",undefined,{label:"anonymous"})).status,401);
  const a=await invite("A","b".repeat(64)),b=await invite("B","c".repeat(64));
  assert.equal((await req("/state","GET",a.device)).status,401);
  assert.equal((await req("/poll","POST",a.accessCode,{snapshot:OFF})).status,401);
  assert.equal((await req("/state","GET",a.id+"."+"c".repeat(64))).status,401);
  assert.equal((await req("/enroll","POST",undefined,{code:a.code,device:"d".repeat(64)})).status,409);
  await data("/enroll","POST",undefined,{code:a.code,device:"b".repeat(64)});
  assert.equal((await req("/device-code","POST",a.accessCode,{})).status,409);
  const cmd={id:randomUUID(),type:"start",gpu:"L4"};
  assert.equal((await req("/command","POST",a.accessCode,cmd)).status,409);
  await data("/poll","POST",a.device,{snapshot:OFF});
  await data("/poll","POST",b.device,{snapshot:OFF});
  await data("/command","POST",a.accessCode,cmd,202);
  await data("/command","POST",a.accessCode,cmd,202);
  assert.equal((await req("/command","POST",a.accessCode,{...cmd,id:randomUUID()})).status,409);
  assert.equal((await data("/poll","POST",b.device,{snapshot:OFF})).command,null);
  assert.equal((await data("/poll","POST",a.device,{snapshot:OFF})).command.id,cmd.id);
  assert.equal((await data("/poll","POST",a.device,{snapshot:OFF})).command,null);
  assert.equal((await req("/provision","POST",b.device,{command:cmd.id})).status,409);
  await data("/ack","POST",a.device,{id:cmd.id,accepted:true});
  const first=await data("/provision","POST",a.device,{command:cmd.id});
  const again=await data("/provision","POST",a.device,{command:cmd.id});
  assert.deepEqual(first,again);assert.equal(sessions.size,1);
  assert.equal(sessions.get(first.id).owner.length,64);
  assert.notEqual(sessions.get(first.id).owner,first.owner);
  const ready={...OFF,state:"ready",runtime:"hh-v2-123456abcdef",gpu:"L4",sessionId:first.id};
  assert.equal((await req("/poll","POST",b.device,{snapshot:ready})).status,409);
  await data("/poll","POST",a.device,{snapshot:ready});
  const s=await data("/state","GET",a.accessCode);
  assert.equal(s.session.owner,first.owner);assert.equal(s.quota,undefined);
  assert.equal("agent" in s.session,false);
  assert.equal((await data("/state","GET",b.accessCode)).session,null);
  const list=await data("/admin/accounts","GET",ADMIN);
  assert.equal(list.accounts.length,2);assert.equal(JSON.stringify(list).includes(first.owner),false);
  await data("/admin/disable","POST",ADMIN,{id:a.id});
  await data("/poll","POST",a.device,{snapshot:{...ready,state:"released"}});
  assert.equal((await req("/command","POST",a.accessCode,{...cmd,id:randomUUID()})).status,403);
});
test("expired commands are rejected but sequential starts have no daily cap",async()=>{
  const {storage,req,data,invite}=fixture(),a=await invite("quota","e".repeat(64));
  await data("/poll","POST",a.device,{snapshot:OFF});
  const expired={id:randomUUID(),type:"start",gpu:"T4"};
  await data("/command","POST",a.accessCode,expired,202);
  await data("/poll","POST",a.device,{snapshot:OFF});
  let record=await storage.get("account:"+a.id);record.command.deadline=Date.now()-1;await storage.put("account:"+a.id,record);
  assert.equal((await req("/provision","POST",a.device,{command:expired.id})).status,409);
  assert.equal((await data("/poll","POST",a.device,{snapshot:OFF})).command,null);
  let snapshot=OFF;
  for(let i=0;i<25;i++){
    const c={id:randomUUID(),type:"start",gpu:"L4"};
    await data("/command","POST",a.accessCode,c,202);
    await data("/poll","POST",a.device,{snapshot});
    await data("/ack","POST",a.device,{id:c.id,accepted:true});
    const p=await data("/provision","POST",a.device,{command:c.id});
    snapshot={...OFF,state:"released",sessionId:p.id};
    await data("/poll","POST",a.device,{snapshot});
  }
  await data("/command","POST",a.accessCode,{id:randomUUID(),type:"start",gpu:"L4"},202);
});
test("V3 disabled by default",async()=>{
  const {env,req}=fixture();delete env.GPU_V3_ADMIN_TOKEN;
  assert.equal((await (await req("/health")).json()).enabled,false);
  assert.equal((await req("/state")).status,503);
});

test("old exhausted accounts immediately regain access without re-enrollment",async()=>{
  const {storage,req,data,invite}=fixture(),a=await invite("owner","1".repeat(64)),b=await invite("other","2".repeat(64));
  let rec=await storage.get("account:"+a.id);rec.starts=Array.from({length:20},()=>Date.now()-10000);rec.startLimit=2;await storage.put("account:"+a.id,rec);
  const old=await data("/state","GET",a.accessCode);
  assert.equal(old.quota,undefined);assert.equal(old.limits.maxDatasetGiB,8);
  await data("/poll","POST",a.device,{snapshot:OFF});
  await data("/command","POST",a.accessCode,{id:randomUUID(),type:"start",gpu:"T4"},202);
  rec=await storage.get("account:"+a.id);assert.equal(rec.starts,undefined);assert.equal(rec.startLimit,undefined);
  assert.equal((await data("/state","GET",b.accessCode)).command,null);
  assert.equal((await req("/command","POST",a.accessCode,{id:randomUUID(),type:"start",gpu:"T4"})).status,409);
});

test("admin access reset preserves the enrolled device and current session",async()=>{
  const {storage,req,data,invite}=fixture(),a=await invite("owner","1".repeat(64)),b=await invite("other","2".repeat(64));
  await data("/poll","POST",a.device,{snapshot:OFF});
  const cmd={id:randomUUID(),type:"start",gpu:"L4"};
  await data("/command","POST",a.accessCode,cmd,202);
  await data("/poll","POST",a.device,{snapshot:OFF});
  await data("/ack","POST",a.device,{id:cmd.id,accepted:true});
  const p=await data("/provision","POST",a.device,{command:cmd.id});
  const ready={...OFF,state:"ready",sessionId:p.id,runtime:"hh-v2-123456abcdef",gpu:"L4"};
  await data("/poll","POST",a.device,{snapshot:ready});
  assert.equal((await req("/admin/reset-access","POST",a.accessCode,{id:a.id})).status,401);
  assert.equal((await req("/admin/reset-access","POST",ADMIN,{id:"invalid"})).status,400);
  const old=await storage.get("account:"+a.id);
  const reset=await data("/admin/reset-access","POST",ADMIN,{id:a.id});
  assert.equal(reset.id,a.id);assert.notEqual(reset.accessCode,a.accessCode);assert.equal(reset.deviceRegistered,true);
  assert.equal((await req("/state","GET",a.accessCode)).status,401);
  const after=await data("/state","GET",reset.accessCode);
  assert.equal(after.session.id,p.id);assert.equal(after.session.owner,p.owner);assert.equal(after.helperOnline,true);
  await data("/poll","POST",a.device,{snapshot:ready});
  const saved=await storage.get("account:"+a.id);
  assert.equal(saved.deviceHash,old.deviceHash);assert.equal(saved.pairHash,null);assert.notEqual(saved.userHash,old.userHash);
  assert.equal((await data("/state","GET",b.accessCode)).account,b.id);
  assert.equal((await req("/state","GET",a.device)).status,401);
});
test("reset invalidates outstanding enrollment code and does not enable disabled accounts",async()=>{
  const {req,data}=fixture();
  const a=await data("/admin/accounts","POST",ADMIN,{label:"new"},201);
  const code=(await data("/device-code","POST",a.accessCode,{})).code;
  const reset=await data("/admin/reset-access","POST",ADMIN,{id:a.id});
  assert.equal((await req("/enroll","POST",undefined,{code,device:"3".repeat(64)})).status,403);
  const replacement=(await data("/device-code","POST",reset.accessCode,{})).code;
  await data("/enroll","POST",undefined,{code:replacement,device:"3".repeat(64)});
  await data("/admin/disable","POST",ADMIN,{id:a.id});
  const disabled=await data("/admin/reset-access","POST",ADMIN,{id:a.id});
  assert.equal(disabled.disabled,true);
});
