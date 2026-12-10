import { DurableObject } from "cloudflare:workers";

const UUID=/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/;
const HEX=/^[0-9a-f]{64}$/;
const DAY=86400000, DEVICE_TTL=40000, COMMAND_TTL=120000;
const MAX_ACCOUNTS=20, STARTS_PER_DAY=2, MAX_STARTS_PER_DAY=20;
const startLimit=a=>Number.isInteger(a.startLimit)&&a.startLimit>=1&&a.startLimit<=MAX_STARTS_PER_DAY?a.startLimit:STARTS_PER_DAY;
const GPU_TYPES=new Set(["T4","L4","A100","H100"]);
const STATES=new Set(["off","released","starting","ready","recovered","releasing","release_pending","error"]);
const ACTIVE_CMD=new Set(["queued","claimed","accepted"]);
const json=(v,status=200)=>Response.json(v,{status,headers:{"Cache-Control":"no-store"}});
class HttpError extends Error{constructor(status,message){super(message);this.status=status;}}
const fail=(s,m)=>{throw new HttpError(s,m);};
const hex=b=>Array.from(new Uint8Array(b),v=>v.toString(16).padStart(2,"0")).join("");
const token=()=>hex(crypto.getRandomValues(new Uint8Array(32)));
const digest=async s=>hex(await crypto.subtle.digest("SHA-256",new TextEncoder().encode(s)));
function equal(a,b){if(typeof a!=="string"||typeof b!=="string"||a.length!==b.length)return false;let d=0;for(let i=0;i<a.length;i++)d|=a.charCodeAt(i)^b.charCodeAt(i);return d===0;}
const credential=req=>(req.headers.get("Authorization")||"").match(/^Bearer ([A-Za-z0-9._-]{32,160})$/)?.[1]||"";
function parseCode(s){if(typeof s!=="string")fail(401,"Unauthorized");const [id,key,...rest]=s.split(".");if(rest.length||!UUID.test(id||"")||!HEX.test(key||""))fail(401,"Unauthorized");return {id,key};}
async function smallBody(req){
  if(!req.body)fail(400,"Missing body");
  const reader=req.body.getReader(), chunks=[];let n=0;
  try{for(;;){const {done,value}=await reader.read();if(done)break;n+=value.length;if(n>8192){await reader.cancel();fail(413,"Request too large");}chunks.push(value);}}
  finally{reader.releaseLock();}
  const all=new Uint8Array(n);let p=0;for(const c of chunks){all.set(c,p);p+=c.length;}
  try{const b=JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(all));if(!b||typeof b!=="object"||Array.isArray(b))fail(400,"Invalid body");return b;}catch{fail(400,"Invalid JSON");}
}
function safeSnapshot(b){
  if(!STATES.has(b?.state))fail(400,"Invalid helper state");
  const runtime=b.runtime==null?null:String(b.runtime);
  if(runtime&&!/^hh-v2-[0-9a-f]{12}$/.test(runtime))fail(400,"Invalid runtime name");
  const sessionId=b.sessionId==null?null:b.sessionId;
  if(sessionId&&!UUID.test(sessionId))fail(400,"Invalid session ID");
  return {state:b.state,message:String(b.message||"").slice(0,400),runtime,gpu:GPU_TYPES.has(b.gpu)?b.gpu:null,sessionId};
}
const recent=a=>!!a.deviceHash&&Date.now()-(a.lastSeen||0)<DEVICE_TTL;
function expire(a){
  const c=a.command;
  if(c&&["queued","claimed","accepted"].includes(c.status)&&Date.now()>c.deadline)c.status="expired";
  a.starts=(a.starts||[]).filter(t=>t>Date.now()-DAY);
}
function publicState(a){
  const snap=a.snapshot||{state:"off",message:"Connect your GPU helper",runtime:null,gpu:null,sessionId:null};
  const online=recent(a),c=a.command;
  let state=online?snap.state:"offline",message=online?snap.message:a.deviceHash?"GPU helper offline; start the helper on your computer.":"No GPU helper connected. Generate a device code to set it up.";
  if(online&&c&&ACTIVE_CMD.has(c.status)){state=c.type==="start"?"starting":"releasing";message=(c.type==="start"?"Start GPU":"Release GPU")+" command "+c.status;}
  const session=a.session&&a.session.id===snap.sessionId&&a.session.expires>Date.now()?{id:a.session.id,owner:a.session.owner,expires:a.session.expires}:null;
  return {account:a.id,label:a.label,disabled:!!a.disabled,deviceRegistered:!!a.deviceHash,helperOnline:online,lastSeen:a.lastSeen||null,state,message,runtime:snap.runtime,gpu:snap.gpu,session,command:c?{id:c.id,type:c.type,status:c.status}:null,quota:{startsUsed:a.starts.length,startsLimit:startLimit(a),nextStartAt:a.starts.length>=startLimit(a)?a.starts.slice().sort((x,y)=>x-y)[a.starts.length-startLimit(a)]+DAY:null,windowHours:24,maxDatasetGiB:2,maxJobs:3}};
}

export class GPUControl extends DurableObject {
  async account(id,fn){
    return this.ctx.storage.transaction(async tx=>{
      const a=await tx.get("account:"+id);if(!a)fail(401,"Unauthorized");
      expire(a);const result=fn(a);await tx.put("account:"+id,a);return result;
    });
  }
  async auth(req,role){
    const {id,key}=parseCode(credential(req)),h=await digest(key);
    const a=await this.ctx.storage.get("account:"+id);
    if(!a||!equal(role==="device"?a.deviceHash:a.userHash,h))fail(401,"Unauthorized");
    return {id,h};
  }
  async fetch(req){
    try{
      const p=new URL(req.url).pathname,m=req.method;
      if(p.startsWith("/admin/")){
        const secret=this.env.GPU_V3_ADMIN_TOKEN,supplied=credential(req);
        if(typeof secret!=="string"||secret.length<32||!supplied||!equal(await digest(secret),await digest(supplied)))fail(401,"Unauthorized");
        if(p==="/admin/accounts"&&m==="POST"){
          const b=await smallBody(req),label=String(b.label||"").trim().slice(0,80);
          if(!label)fail(400,"Researcher label required");
          const id=crypto.randomUUID(),key=token(),userHash=await digest(key);
          await this.ctx.storage.transaction(async tx=>{
            const ids=await tx.get("accounts")||[];
            if(ids.length>=MAX_ACCOUNTS)fail(409,"Invite capacity reached");
            ids.push(id);await tx.put("accounts",ids);
            await tx.put("account:"+id,{id,label,userHash,created:Date.now(),deviceHash:null,starts:[],disabled:false,command:null,recentCommands:[],snapshot:null,session:null});
          });
          return json({id,label,accessCode:id+"."+key},201);
        }
        if(p==="/admin/accounts"&&m==="GET"){
          const ids=await this.ctx.storage.get("accounts")||[];
          const rows=[];
          for(const id of ids){const a=await this.ctx.storage.get("account:"+id);if(!a)continue;expire(a);const s=publicState(a);rows.push({id,label:a.label,disabled:a.disabled,created:a.created,helperOnline:s.helperOnline,state:s.state,quota:s.quota});}
          return json({accounts:rows,maxAccounts:MAX_ACCOUNTS});
        }
        if(p==="/admin/quota"&&m==="POST"){
          const b=await smallBody(req);
          if(!UUID.test(b.id||"")||!Number.isInteger(b.limit)||b.limit<1||b.limit>MAX_STARTS_PER_DAY)fail(400,"Expected account ID and daily limit from 1 to 20");
          return json(await this.account(b.id,a=>{a.startLimit=b.limit;return {id:a.id,label:a.label,quota:publicState(a).quota};}));
        }
        if(p==="/admin/disable"&&m==="POST"){
          const b=await smallBody(req);if(!UUID.test(b.id||""))fail(400,"Invalid account");
          return json(await this.account(b.id,a=>{a.disabled=true;if(a.command?.type==="start"&&a.command.status==="queued")a.command.status="expired";return {ok:true};}));
        }
        fail(404,"Unknown admin operation");
      }
      if(p==="/enroll"&&m==="POST"){
        const b=await smallBody(req),{id,key}=parseCode(b.code),device=b.device;
        if(!HEX.test(device||""))fail(400,"Invalid device credential");
        const [h,dh]=await Promise.all([digest(key),digest(device)]);
        return json(await this.account(id,a=>{
          if(a.disabled)fail(403,"Account disabled");
          if(a.deviceHash){if(equal(a.deviceHash,dh))return {ok:true};fail(409,"A helper is already enrolled");}
          if(Date.now()>a.pairUntil||!equal(a.pairHash,h))fail(403,"Device code expired or invalid");
          a.deviceHash=dh;a.pairHash=null;a.pairUntil=0;return {ok:true};
        }));
      }
      if(p==="/state"&&m==="GET"){
        const {id}=await this.auth(req,"user");const a=await this.ctx.storage.get("account:"+id);expire(a);return json(publicState(a));
      }
      if(p==="/device-code"&&m==="POST"){
        const {id}=await this.auth(req,"user"),key=token(),h=await digest(key);
        return json(await this.account(id,a=>{
          if(a.disabled)fail(403,"Account disabled");
          if(a.deviceHash)fail(409,"A device is already enrolled. Ask the administrator before replacing it.");
          a.pairHash=h;a.pairUntil=Date.now()+900000;return {code:id+"."+key,expires:a.pairUntil};
        }));
      }
      if(p==="/command"&&m==="POST"){
        const {id}=await this.auth(req,"user"),b=await smallBody(req);
        if(!UUID.test(b.id||"")||!["start","release"].includes(b.type)||(b.type==="start"&&!GPU_TYPES.has(b.gpu)))fail(400,"Invalid GPU command");
        return json(await this.account(id,a=>{
          if(a.recentCommands.includes(b.id))return publicState(a);
          if(!recent(a))fail(409,"GPU helper is offline");
          const c=a.command,s=a.snapshot||{state:"off"};
          if(c&&ACTIVE_CMD.has(c.status)){
            if(c.type==="start"&&c.status==="queued"&&b.type==="release"){c.status="expired";a.recentCommands=[...a.recentCommands,b.id].slice(-64);return publicState(a);}
            fail(409,"Another GPU command is pending");
          }
          if(b.type==="start"){
            if(a.disabled)fail(403,"Account disabled");
            if(!["off","released"].includes(s.state))fail(409,"Release the existing managed runtime first");
            if(a.starts.length>=startLimit(a))fail(429,"GPU session quota reached ("+startLimit(a)+" per rolling 24 hours)");
          }else if(!["starting","ready","recovered","releasing","release_pending","error"].includes(s.state))fail(409,"No managed GPU to release");
          a.command={id:b.id,type:b.type,gpu:b.type==="start"?b.gpu:null,status:"queued",deadline:Date.now()+COMMAND_TTL};
          a.recentCommands=[...a.recentCommands,b.id].slice(-64);return publicState(a);
        }),202);
      }
      if(p==="/poll"&&m==="POST"){
        const {id}=await this.auth(req,"device"),b=await smallBody(req),snap=safeSnapshot(b.snapshot);
        return json(await this.account(id,a=>{
          if(snap.sessionId&&snap.sessionId!==a.session?.id&&snap.sessionId!==a.previousId)fail(409,"Helper session does not match registered account");
          a.snapshot=snap;a.lastSeen=Date.now();
          if(a.command?.status==="accepted"&&(a.command.type==="start"?["starting","ready","error","released"].includes(snap.state):["releasing","release_pending","released","error"].includes(snap.state)))a.command.status="done";
          let deliver=null;
          if(a.command?.status==="queued"){
            if(a.disabled&&a.command.type==="start")a.command.status="expired";
            else{
              a.command.status="claimed";
              // Never redeliver a claimed start after a lost response or restart.
              // It may be retried by the user after expiry, not executed twice.
              deliver={id:a.command.id,type:a.command.type,gpu:a.command.gpu,deadline:a.command.deadline};
              if(deliver.type==="start")a.lastStart={id:deliver.id,deadline:Date.now()+15*60000};
            }
          }
          return {command:deliver,disabled:!!a.disabled};
        }));
      }
      if(p==="/ack"&&m==="POST"){
        const {id}=await this.auth(req,"device"),b=await smallBody(req);
        return json(await this.account(id,a=>{
          if(a.command?.id!==b.id)return {ok:false};
          if(a.command.status==="claimed")a.command.status=b.accepted===true?"accepted":"failed";
          if(b.accepted!==true&&a.lastStart?.id===b.id)a.lastStart=null;
          return {ok:true};
        }));
      }
      if(p==="/provision"&&m==="POST"){
        const {id}=await this.auth(req,"device"),b=await smallBody(req);
        if(!UUID.test(b.command||""))fail(400,"Invalid start command");
        const candidate={id:crypto.randomUUID(),owner:token(),agent:token(),expires:Date.now()+DAY,command:b.command};
        const provision=await this.account(id,a=>{
          if(a.session?.command===b.command&&a.session.expires>Date.now())return a.session;
          if(a.disabled)fail(403,"Account disabled");
          if(a.lastStart?.id!==b.command||a.lastStart.deadline<Date.now()||a.command?.id!==b.command||!["claimed","accepted","done"].includes(a.command.status))fail(409,"Start command expired");
          if(a.starts.length>=startLimit(a))fail(429,"GPU session quota reached");
          a.starts.push(Date.now());a.previousId=a.session?.id||null;a.session=candidate;return candidate;
        });
        // Reserve once before cross-object I/O. A retry initializes the exact same
        // session; it does not allocate another quota unit or another runtime.
        const now=provision.expires-DAY;
        const s={id:provision.id,created:now,expires:provision.expires,pair_until:0,pair:null,owner:await digest(provision.owner),agent_hash:await digest(provision.agent),agent:null,released:false,job:null,job_count:0};
        const r=await this.env.SESSIONS.get(this.env.SESSIONS.idFromName(s.id)).fetch("https://internal/init",{method:"POST",body:JSON.stringify(s)});
        if(!r.ok&&r.status!==409)fail(503,"Session initialization failed; retry the same command");
        return json({id:s.id,owner:provision.owner,agent:provision.agent,expires:s.expires,chunkSize:4*1024*1024});
      }
      fail(404,"Unknown control operation");
    }catch(e){if(e instanceof HttpError)return json({error:e.message},e.status);console.error("GPU control failed",e?.name||"Error");return json({error:"GPU control unavailable"},500);}
  }
}
export async function dispatchV3(req,env){
  const path=new URL(req.url).pathname;
  const enabled=typeof env.GPU_V3_ADMIN_TOKEN==="string"&&env.GPU_V3_ADMIN_TOKEN.length>=32;
  if(path==="/v3/health"&&req.method==="GET")return json({protocol:3,enabled});
  if(!enabled)return json({error:"Invite-only GPU control not configured"},503);
  if(!/^\/v3\/(?:admin\/(?:accounts|disable|quota)|state|device-code|enroll|command|poll|ack|provision)$/.test(path))return json({error:"Unknown control path"},404);
  try{return await env.CONTROL.get(env.CONTROL.idFromName("invite-beta")).fetch(new Request("https://internal"+path.slice(3),req));}
  catch(e){console.error("GPU control transport failed",e?.name||"Error");return json({error:"GPU control unavailable"},503);}
}
