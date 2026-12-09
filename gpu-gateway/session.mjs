import { DurableObject } from "cloudflare:workers";

const CHUNK = 4 * 1024 * 1024;
const MAX_DATASET = 2 * 1024 * 1024 * 1024;
const MAX_MODEL = 512 * 1024 * 1024;
const TTL = 24 * 60 * 60 * 1000;
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/;
const HEX = /^[0-9a-f]{64}$/;
const TERMINAL = new Set(["done", "stopped", "cancelled", "error"]);
const json = (v, status=200) => Response.json(v,{status,headers:{"Cache-Control":"no-store"}});
class HttpError extends Error { constructor(status,message){super(message);this.status=status;} }
const fail = (status,message) => { throw new HttpError(status,message); };
const hex = b => Array.from(new Uint8Array(b),v=>v.toString(16).padStart(2,"0")).join("");
const token = () => hex(crypto.getRandomValues(new Uint8Array(32)));
async function digest(v) { return hex(await crypto.subtle.digest("SHA-256",typeof v==="string"?new TextEncoder().encode(v):v)); }
function equal(a,b) { if(typeof a!=="string"||typeof b!=="string"||a.length!==b.length)return false; let x=0; for(let i=0;i<a.length;i++)x|=a.charCodeAt(i)^b.charCodeAt(i);return x===0; }
function bearer(req){return (req.headers.get("Authorization")||"").match(/^Bearer ([A-Za-z0-9_-]{32,128})$/)?.[1]||"";}
async function bytes(req, limit) {
  if(!req.body) fail(400,"Missing request body");
  const declared=req.headers.get("Content-Length");
  if(declared!==null && (!/^\d+$/.test(declared)||Number(declared)>limit))fail(413,"Request too large");
  const reader=req.body.getReader(), out=new Uint8Array(limit); let n=0;
  try { for(;;){const {done,value}=await reader.read();if(done)break;if(n+value.byteLength>limit){await reader.cancel();fail(413,"Request too large");}out.set(value,n);n+=value.byteLength;} }
  finally {reader.releaseLock();}
  return out.subarray(0,n);
}
async function body(req){try{return JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(await bytes(req,65536)));}catch(e){if(e instanceof HttpError)throw e;fail(400,"Invalid JSON");}}
function validSettings(x){
  if(!x||!["unet","yolo","heads"].includes(x.model)||!["wheat","barley","rye","triticale"].includes(x.label))fail(400,"Invalid model or label");
  const y={model:x.model,label:x.label};
  const ranges={epochs:[1,300,true],batch:[1,64,true],width:[4,128,true],steps:[1,2000,true],crop:[32,1024,true],lr:[0.000001,0.1],aug:[0,1],scale_jit:[0,1],ear_bias:[0,1],val:[0.01,0.5],seed:[0,2147483647,true],scale:[0,4]};
  for(const [k,[a,b,i]] of Object.entries(ranges)){const n=x[k];if(typeof n!=="number"||!Number.isFinite(n)||n<a||n>b||(i&&!Number.isInteger(n)))fail(400,"Invalid setting: "+k);y[k]=n;}
  if(!["n","s","m","l","x"].includes(x.size))fail(400,"Invalid YOLO size");y.size=x.size;
  if(y.model==="unet"&&(y.crop%8!==0||y.width%4!==0))fail(400,"U-Net crop/width not aligned");
  return y;
}
const partCount = a=>Math.ceil(a.size/CHUNK);
const partSize = (a,i)=>Math.min(CHUNK,a.size-i*CHUNK);
const manifest = size=>({size,parts:[],complete:false});
function cleanState(s){return {id:s.id,expires:s.expires,paired:!!s.owner,online:!!s.agent&&Date.now()-s.agent.last_seen<30000&&!s.released,agent:s.agent,released:s.released,job:s.job,chunkSize:CHUNK};}
function needJob(s,id){if(!s.job||s.job.id!==id)fail(409,"Job changed; refresh session");return s.job;}
function needAgent(s,instance){if(!s.agent||s.agent.instance!==instance)fail(409,"Agent instance is not registered");}
function prefix(s){return "gateway-v2/"+s.id+"/";}
function objectKey(s,j,kind,i,hash){return prefix(s)+j.id+"/"+kind+"/"+i+"-"+hash;}
const isActive = j=>j&&!TERMINAL.has(j.state);
const sizeOK = (n,max)=>Number.isSafeInteger(n)&&n>0&&n<=max;

export class GPUSession extends DurableObject {
  async state(){const s=await this.ctx.storage.get("session");if(!s)fail(404,"Unknown session");if(Date.now()>=s.expires)fail(410,"Session expired");return s;}
  async change(fn){return await this.ctx.storage.transaction(async tx=>{const s=await tx.get("session");if(!s)fail(404,"Unknown session");if(Date.now()>=s.expires)fail(410,"Session expired");const v=fn(s);await tx.put("session",s);return v;});}
  async fetch(req){
    try {
      const path=new URL(req.url).pathname, method=req.method;
      if(path==="/init"&&method==="POST"){
        const s=await body(req);
        if(await this.ctx.storage.get("session"))fail(409,"Session already exists");
        await this.ctx.storage.put("session",s);await this.ctx.storage.setAlarm(s.expires);return json({ok:true});
      }
      const s=await this.state();
      if(path==="/pair"&&method==="POST"){
        const b=await body(req);
        if(!HEX.test(b?.pair||"")||!HEX.test(b?.owner||""))fail(400,"Invalid pairing credential");
        const [p,o]=await Promise.all([digest(b.pair),digest(b.owner)]);
        await this.change(t=>{
          if(t.owner&&equal(t.owner,o))return; // retry after lost acknowledgement
          if(t.owner||Date.now()>t.pair_until||!equal(t.pair,p))fail(403,"Pairing code expired or already used");
          t.owner=o;t.pair=null;
        });
        return json({ok:true});
      }
      const btoken=bearer(req);if(!btoken)fail(401,"Unauthorized");
      const h=await digest(btoken), owner=equal(s.owner,h), agent=equal(s.agent_hash,h);
      if(!owner&&!agent)fail(401,"Unauthorized");
      if(path==="/status"&&method==="GET"&&owner)return json(cleanState(s));
      if(path==="/heartbeat"&&method==="POST"&&agent){
        const b=await body(req);
        if(!UUID.test(b?.instance||""))fail(400,"Invalid agent instance");
        const g=b.gpu||{}, gpu={name:String(g.name||"unknown").slice(0,100),device:g.device==="cuda"?"cuda":"cpu",memory_gb:Number.isFinite(g.memory_gb)?Math.max(0,Math.min(4096,g.memory_gb)):0};
        const v=await this.change(t=>{
          if(t.agent&&t.agent.instance!==b.instance)fail(409,"Another agent owns this session");
          t.agent={instance:b.instance,last_seen:Date.now(),gpu};
          const j=t.job;
          if(j&&j.id===b.job&&j.state==="running"&&Array.isArray(b.history)){
            const hist=b.history.slice(0,300).map(x=>Object.fromEntries(["epoch","epochs","loss","iou","F1","PQ","mae","minutes","left"].map(k=>[k,typeof x?.[k]==="number"&&Number.isFinite(x[k])?x[k]:null])));
            if(hist.length>=j.history.length)j.history=hist;
            j.message=String(b.message||"").slice(0,500);
          }
          return cleanState(t);
        });
        return json(v);
      }
      if(path==="/job"&&method==="POST"&&owner){
        const b=await body(req);if(!UUID.test(b?.id||"")||!sizeOK(b.size,MAX_DATASET))fail(400,"Invalid job ID or dataset size (maximum 2 GiB)");
        const settings=validSettings(b.settings);
        return json(await this.change(t=>{
          if(t.released)fail(409,"Session released");
          if(t.job?.id===b.id){if(t.job.dataset.size!==b.size||JSON.stringify(t.job.settings)!==JSON.stringify(settings))fail(409,"Job ID reused with different dataset/settings");return t.job;}
          if(isActive(t.job))fail(409,"A job is already active");
          if((t.job_count||0)>=3)fail(409,"Preview permits three jobs per session; create another session");
          t.job_count=(t.job_count||0)+1;
          return t.job={id:b.id,state:"uploading",settings,dataset:manifest(b.size),model:null,history:[],message:"Waiting for dataset",stop:false,created:Date.now(),error:null};
        }));
      }
      if(path==="/dataset/commit"&&method==="POST"&&owner){
        const b=await body(req);
        return json(await this.change(t=>{
          const j=needJob(t,b.job);
          if(j.dataset.complete)return j;
          if(t.released||j.state!=="uploading")fail(409,"Dataset is not accepting uploads");
          if(j.dataset.parts.length!==partCount(j.dataset))fail(409,"Dataset incomplete");
          j.dataset.complete=true;j.state="queued";j.message="Dataset verified; waiting for GPU";return j;
        }));
      }
      if(path==="/claim"&&method==="POST"&&agent){
        const b=await body(req);
        return json(await this.change(t=>{
          needAgent(t,b.instance);const j=needJob(t,b.job);
          if(j.state==="running"&&j.claimed===b.instance)return j;
          if(t.released||j.state!=="queued"||!j.dataset.complete)fail(409,"Job not claimable");
          j.state="running";j.claimed=b.instance;j.message="GPU claimed job";return j;
        }));
      }
      if(path==="/stop"&&method==="POST"&&owner){
        const b=await body(req);return json(await this.change(t=>{
          const j=needJob(t,b.job);if(TERMINAL.has(j.state))return j;
          j.stop=true;if(j.state!=="running")j.state="cancelled";j.message="Stop requested";return j;
        }));
      }
      if(path==="/release"&&method==="POST"&&owner){
        return json(await this.change(t=>{t.released=true;if(isActive(t.job)){t.job.stop=true;if(t.job.state!=="running")t.job.state="cancelled";}return {ok:true};}));
      }
      if(path==="/model/begin"&&method==="POST"&&agent){
        const b=await body(req);if(!sizeOK(b?.size,MAX_MODEL))fail(400,"Invalid model size (maximum 512 MiB)");
        return json(await this.change(t=>{
          needAgent(t,b.instance);const j=needJob(t,b.job);
          if(j.claimed!==b.instance||j.state!=="running")fail(409,"Job not running");
          if(j.model&&j.model.size!==b.size)fail(409,"Model size changed");
          j.model??=manifest(b.size);return j.model;
        }));
      }
      if(path==="/model/commit"&&method==="POST"&&agent){
        const b=await body(req);return json(await this.change(t=>{
          needAgent(t,b.instance);const j=needJob(t,b.job);
          if(j.claimed!==b.instance||!j.model||j.model.parts.length!==partCount(j.model))fail(409,"Model incomplete");
          if(j.state!=="running"&&!j.model.complete)fail(409,"Job not running");
          j.model.complete=true;return j.model;
        }));
      }
      if(path==="/finish"&&method==="POST"&&agent){
        const b=await body(req);
        if(!["done","stopped","error","cancelled"].includes(b?.state))fail(400,"Invalid final state");
        return json(await this.change(t=>{
          needAgent(t,b.instance);const j=needJob(t,b.job);
          if(j.claimed!==b.instance)fail(409,"Job not claimed by agent");
          if(TERMINAL.has(j.state)){if(j.state===b.state)return j;fail(409,"Job already finished");}
          if(j.state!=="running")fail(409,"Job not running");
          if(["done","stopped"].includes(b.state)&&!j.model?.complete)fail(409,"Model not persisted");
          j.state=b.state;j.error=b.state==="error"?String(b.error||"Training failed").slice(0,500):null;j.message=String(b.message||b.state).slice(0,500);j.finished=Date.now();return j;
        }));
      }
      const m=path.match(/^\/(dataset|model)\/(0|[1-9]\d{0,3})$/);
      if(m){
        const kind=m[1], i=Number(m[2]), jid=req.headers.get("X-HH-Job"), instance=req.headers.get("X-HH-Instance");
        const j=needJob(s,jid), a=j[kind];if(!a||i>=partCount(a))fail(400,"Invalid part index");
        if(method==="PUT"&&((kind==="dataset"&&owner)||(kind==="model"&&agent))){
          if(kind==="model"){needAgent(s,instance);if(j.claimed!==instance)fail(403,"Agent does not own job");}
          const expectedState=kind==="dataset"?"uploading":"running";
          const hash=req.headers.get("X-HH-SHA256")||"";
          if(!HEX.test(hash))fail(400,"Missing SHA-256");
          const data=await bytes(req,partSize(a,i));
          if(data.byteLength!==partSize(a,i)||!equal(await digest(data),hash))fail(422,"Chunk integrity mismatch");
          if(a.parts[i]===hash)return json({ok:true,index:i,duplicate:true});
          if(j.state!==expectedState||a.complete||(kind==="dataset"&&s.released)||i!==a.parts.length)fail(409,"Chunk offset or job state changed");
          await this.env.GPU_BUCKET.put(objectKey(s,j,kind,i,hash),data);
          return json(await this.change(t=>{
            const current=needJob(t,jid), target=current[kind];
            if(target?.parts[i]===hash)return {ok:true,index:i,duplicate:true};
            if(!target||target.complete||current.state!==expectedState||i!==target.parts.length||(kind==="dataset"&&t.released))fail(409,"Chunk conflict; resume from manifest");
            if(kind==="model"){needAgent(t,instance);if(current.claimed!==instance)fail(403,"Agent does not own job");}
            target.parts.push(hash);return {ok:true,index:i};
          }));
        }
        if(method==="GET"&&((kind==="dataset"&&agent)||(kind==="model"&&owner))){
          if(kind==="dataset"){needAgent(s,instance);if(j.claimed!==instance)fail(403,"Agent does not own job");}
          if(!a.complete||!a.parts[i])fail(409,"Artifact incomplete");
          const obj=await this.env.GPU_BUCKET.get(objectKey(s,j,kind,i,a.parts[i]));
          if(!obj)fail(503,"Stored part unavailable");
          return new Response(obj.body,{headers:{"Content-Type":"application/octet-stream","Content-Length":String(obj.size),"X-HH-SHA256":a.parts[i],"Cache-Control":"no-store"}});
        }
      }
      fail(404,"Unknown or forbidden operation");
    }catch(e){if(e instanceof HttpError)return json({error:e.message},e.status);console.error("Session operation failed",e?.name||"Error");return json({error:"Session operation failed"},500);}
  }
  async alarm(){
    try{
      const s=await this.ctx.storage.get("session");if(!s)return;
      if(Date.now()<s.expires){await this.ctx.storage.setAlarm(s.expires);return;}
      const page=await this.env.GPU_BUCKET.list({prefix:prefix(s),limit:1000});
      if(page.objects.length)await this.env.GPU_BUCKET.delete(page.objects.map(x=>x.key));
      if(page.truncated){await this.ctx.storage.setAlarm(Date.now()+1000);return;}
      await this.ctx.storage.deleteAll();
    }catch(e){console.error("Session cleanup failed",e?.name||"Error");await this.ctx.storage.setAlarm(Date.now()+3600000);}
  }
}

export async function dispatchV2(req,env){
  try{
    const p=new URL(req.url).pathname;
    if(p==="/v2/health"&&req.method==="GET")return json({service:"harvesthawk-gateway-v2",protocol:2,chunkSize:CHUNK,maxDataset:MAX_DATASET,maxModel:MAX_MODEL});
    if(p==="/v2/sessions"&&req.method==="POST"){
      const secret=env.GPU_SESSION_ADMIN_TOKEN;
      if(typeof secret!=="string"||secret.length<32)fail(503,"Session provisioning not configured");
      if(!bearer(req)||!equal(await digest(bearer(req)),await digest(secret)))fail(401,"Unauthorized");
      const id=crypto.randomUUID(), pair=token(), agent=token(), now=Date.now();
      const state={id,created:now,expires:now+TTL,pair_until:now+15*60*1000,pair:await digest(pair),agent_hash:await digest(agent),owner:null,agent:null,released:false,job:null,job_count:0};
      const response=await env.SESSIONS.get(env.SESSIONS.idFromName(id)).fetch("https://internal/init",{method:"POST",body:JSON.stringify(state)});
      if(!response.ok)fail(502,"Session creation failed");
      return json({id,pair,agent,expires:state.expires,chunkSize:CHUNK},201);
    }
    const m=p.match(/^\/v2\/sessions\/([0-9a-f-]{36})(\/(?:pair|status|heartbeat|job|claim|stop|release|finish|dataset\/(?:commit|\d{1,4})|model\/(?:begin|commit|\d{1,4})))$/);
    if(!m||!UUID.test(m[1]))fail(404,"Unknown API path");
    return await env.SESSIONS.get(env.SESSIONS.idFromName(m[1])).fetch(new Request("https://internal"+m[2],req));
  }catch(e){if(e instanceof HttpError)return json({error:e.message},e.status);console.error("V2 request failed",e?.name||"Error");return json({error:"Gateway request failed"},500);}
}
