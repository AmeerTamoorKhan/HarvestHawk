// Gateway V2 preview: same-origin API, scoped browser capability, no tunnel.
const GW_ENABLED = ["https://harvest-hawk.atkhan.info","https://harvesthawk-gpu-gateway-dev.drop-in-26c.workers.dev"].includes(location.origin);
const GW_STORE = "harvesthawk.gateway.v2.session";
const GW = {session:null,state:null,localBusy:false,ownsBusy:false,polling:false,epoch:0,cancel:false,modelPromise:null,autoAttempt:null,modelError:null};
const gwHex = data => Array.from(new Uint8Array(data), b=>b.toString(16).padStart(2,"0")).join("");
const gwToken = () => gwHex(crypto.getRandomValues(new Uint8Array(32)));
const gwHash = async b => gwHex(await crypto.subtle.digest("SHA-256",b));
const gwTerminal = j => !!j && ["done","stopped","error","cancelled"].includes(j.state);
const gwActive = j => !!j && !gwTerminal(j);
const gwModelReady = j => gwTerminal(j) && !!j?.model?.complete;
const gwModelKey = (s,j) => s && j ? s.id+"/"+j.id : null;
const gwLoaded = (s,j) => !!(S_.hasModel && S_.gatewayModelKey && S_.gatewayModelKey===gwModelKey(s,j));
const gwCanTest = () => S_.hasModel && (S_.cfg?.kind!=="yolo" || !!S_.yoloOnnx);
const gwPart = 4*1024*1024;
function gwReadSession(){
  for(const storage of [sessionStorage,localStorage]){
    try{const x=JSON.parse(storage.getItem(GW_STORE)||"null");if(x&&typeof x.id==="string"&&/^[0-9a-f-]{36}$/.test(x.id)&&/^[0-9a-f]{64}$/.test(x.owner)&&x.expires>Date.now())return x;}catch{}
  }
  return null;
}
function gwSaveSession(x){
  try{sessionStorage.removeItem(GW_STORE);localStorage.removeItem(GW_STORE);if(x){sessionStorage.setItem(GW_STORE,JSON.stringify(x));if($("gwRemember").checked)localStorage.setItem(GW_STORE,JSON.stringify(x));}}catch{}
}
async function gwRequest(path, {method="GET",json,raw,headers={},binary=false,session=GW.session,retries=3}={}){
  if(!session)throw new Error("Pair a GPU session first");
  const url="/v2/sessions/"+session.id+path;
  const h={Authorization:"Bearer "+session.owner,...headers};
  let body=raw;
  if(json!==undefined){h["Content-Type"]="application/json";body=JSON.stringify(json);}
  else if(raw!==undefined)h["Content-Type"]="application/octet-stream";
  let last;
  for(let i=0;i<=retries;i++){
    const ctl=new AbortController(), timer=setTimeout(()=>ctl.abort(),30000);
    try{
      const r=await fetch(url,{method,headers:h,body,signal:ctl.signal,cache:"no-store",redirect:"error",credentials:"omit"});
      if(!r.ok){
        let msg="HTTP "+r.status;try{msg=(await r.json()).error||msg;}catch{}
        const e=new Error(msg);e.status=r.status;throw e;
      }
      return binary?await r.arrayBuffer():await r.json();
    }catch(e){
      last=e;
      if(e.status&&![408,429,500,502,503,504].includes(e.status))throw e;
      if(i===retries)throw last;
    }finally{clearTimeout(timer);}
    await sleep(Math.min(8000,1000*2**i)+Math.random()*500);
  }
  throw last;
}
function gwPaint(){
  const s=GW.state,j=s?.job, paired=!!GW.session, active=gwActive(j);
  $("gwPairBtn").disabled=GW.localBusy||active;
  $("gwForget").disabled=!paired||GW.localBusy;
  $("gwTrain").disabled=!paired||GW.localBusy||!!s?.released||!s||(!s.online&&j?.state!=="uploading")||(active&&j.state!=="uploading")||(!GW.ownsBusy&&S_.busy);
  $("gwTrain").textContent=j?.state==="uploading"?"Resume dataset upload":"Train on GPU (gateway)";
  $("gwStop").disabled=!paired||!active;
  $("gwRelease").disabled=!paired||!s||!!s.released;
  $("gwLoad").disabled=!paired||GW.localBusy||S_.testing||(!GW.ownsBusy&&S_.busy)||!gwModelReady(j);
  if(GW_ENABLED)ghPaint();
  $("gwLoad").textContent=GW.modelPromise?"Loading saved model…":gwLoaded(GW.session,j)?"Reload saved model":"Load saved model";
  if((active||GW.localBusy)&&(!S_.busy||GW.ownsBusy)){
    GW.ownsBusy=true;S_.busy=true;setBusyUI(true);$("trStop").disabled=true;
  }else if(!active&&!GW.localBusy&&GW.ownsBusy){
    GW.ownsBusy=false;S_.busy=false;setBusyUI(false);
  }
  if(!paired){status("gwInfo",GH.state?.state==="starting"?"GPU provisioning in progress — awaiting Colab agent.":"No GPU connected. Start a Colab GPU, or use the manual fallback.");return;}
  if(!s)return;
  const gpu=s.agent?.gpu;
  const age=s.agent?Math.max(0,Math.round((Date.now()-s.agent.last_seen)/1000)):null;
  const managedReleased=s.released&&GH.state?.state==="released"&&GH.state?.session?.id===GW.session?.id;
  status("gwInfo",(managedReleased?"GPU released — start a new GPU when ready":s.released?"Agent stop requested":s.online?"GPU online":"GPU offline / awaiting heartbeat")+
    (gpu?" · "+gpu.name+(gpu.memory_gb?" · "+gpu.memory_gb+" GB":""):"")+
    (age!==null?" · heartbeat "+age+" s ago":"")+(j?" · job "+j.state:""));
  if(j){
    status("gwJob",j.error?j.error:(j.message||j.state));
    if(j.history?.length&&!(!GW.ownsBusy&&S_.busy)){
      S_.hist=j.history.map(h=>({loss:h.loss,iou:h.iou,F1:h.F1,PQ:h.PQ}));
      drawTrainChart();
      const last=j.history.at(-1), fmt=v=>v==null?"–":(100*v).toFixed(1)+" %";
      const table=$("valTable");table.replaceChildren();
      const tr=document.createElement("tr"),vr=document.createElement("tr");
      const vals=[["Epoch",String(last.epoch||j.history.length)],[j.settings.model==="unet"?"Pixel IoU":"Mask mAP50",fmt(last.iou)],[j.settings.model==="unet"?"Count MAE":"Mask mAP50–95",j.settings.model==="unet"?(last.mae==null?"–":last.mae.toFixed(1)):fmt(last.PQ)]];
      for(const [k,v] of vals){const th=document.createElement("th"),td=document.createElement("td");th.textContent=k;td.textContent=v;tr.append(th);vr.append(td);}table.append(tr,vr);
      status("trStatus","Gateway · "+j.state+" · epoch "+(j.history.at(-1).epoch||j.history.length));
    }else if(GW.ownsBusy&&!j.history?.length){S_.hist=[];drawTrainChart();}
    if(j.state==="uploading"&&!GW.localBusy)status("gwTransfer","Stored "+j.dataset.parts.length+" / "+Math.ceil(j.dataset.size/gwPart)+" dataset chunks. Select the same ZIP or captures to resume.");
    if(gwModelReady(j)&&!GW.localBusy){
      const key=gwModelKey(GW.session,j);
      if(GW.modelError?.key===key)status("gwTransfer",GW.modelError.message);
      else if(gwLoaded(GW.session,j))status("gwTransfer",gwCanTest()?"Model verified and loaded — ready for testing.":"Model loaded, but no ONNX export; download the ZIP for external inference.");
      else status("gwTransfer","Model persisted in private R2; preparing automatic loading…");
    }
  }else status("gwJob","No job submitted.");
}
async function gwRefresh(){
  const current=GW.session;
  if(!current)return null;
  const s=await gwRequest("/status",{session:current,retries:1});
  if(GW.session?.id!==current.id)return null;
  GW.state=s;gwPaint();gwAutoLoad();return s;
}
async function gwPoll(){
  if(GW.polling)return;GW.polling=true;
  try{
    while(GW_ENABLED&&GW.session){
      const current=GW.session;
      try{await gwRefresh();}
      catch(e){
        if(GW.session?.id!==current.id)continue;
        if(e.status===401||e.status===403||e.status===404||e.status===410){
          GW.session=null;GW.state=null;gwSaveSession(null);gwPaint();status("gwInfo","Session expired or revoked. Pair a new agent.");break;
        }
        status("gwInfo","Gateway temporarily unavailable; retrying. A running job may continue independently.");
      }
      await sleep(5000);
    }
  }finally{GW.polling=false;}
}
async function gwPair(){
  if(GW.localBusy)return;
  const code=$("gwCode").value.trim();
  const match=code.match(/^([0-9a-f-]{36})\.([0-9a-f]{64})$/);
  if(!match){status("gwInfo","Enter the complete one-time pairing code printed by the notebook.");return;}
  GW.localBusy=true;gwPaint();
  try{
    const previous=gwReadSession();
    const next={id:match[1],owner:previous?.id===match[1]?previous.owner:gwToken(),expires:Date.now()+24*3600000};
    // Keep only the scoped owner capability so a lost pair acknowledgement can be retried.
    gwSaveSession(next);
    await gwRequest("/pair",{method:"POST",json:{pair:match[2],owner:next.owner},session:next});
    GW.session=next;GW.state=null;$("gwCode").value="";
    const s=await gwRefresh();
    if(s){next.expires=s.expires;gwSaveSession(next);}
    gwPoll();
  }catch(e){status("gwTransfer","Pairing failed: "+e.message);}
  finally{GW.localBusy=false;gwPaint();}
}
function gwSettings(){
  const y=isYolo();
  return {model:T.model,label:S_.cls,size:T.yoloSize,width:+T.width,epochs:+T.epochs,batch:+T.batch,steps:Math.max(+T.maxSteps,300),crop:+T.crop,lr:+T.lr,aug:+T.aug,scale_jit:+T.scaleJit,ear_bias:+T.earBias,val:+T.valFrac,seed:+T.seed,scale:y?(+T.yoloScale||0):T.autoScale?0:+T.scale};
}
async function gwDataset(){
  if(S_.zipFile)return S_.zipFile;
  if(!HH.dataset.length)throw new Error("Load a dataset ZIP or create simulator captures first.");
  if(HH.storeReady&&HH.storeReady())await HH.storeReady();
  if(!window.JSZip)throw new Error("ZIP library not loaded");
  const zip=new window.JSZip(),names=new Set(),records=HH.dataset.slice();
  let n=0,total=0;
  for(const r of records){
    if(GW.cancel)throw new Error("Upload cancelled");
    const p=await HH.recParts(r);if(!p)throw new Error("A capture is missing its data. Export a complete dataset ZIP or regenerate it.");
    let base=String(r.name||"capture").replace(/[^A-Za-z0-9_.-]/g,"_"),name=base;
    for(let k=2;names.has(name);k++)name=base+"_"+k;
    names.add(name);
    const opts={date:new Date(2000,0,1,0,0,0),createFolders:false};zip.file("images/"+name+".png",p.rgb,opts);zip.file("instances/"+name+".png",p.ins,opts);zip.file("meta/"+name+".json",JSON.stringify(r.meta||{}),opts);
    total+=p.rgb.size+p.ins.size;
    if(total>512*1024*1024)throw new Error("Capture set exceeds the 512 MiB browser packaging limit. Export the dataset as a ZIP and select it instead.");
    status("gwTransfer","Packing captures "+(++n)+"/"+records.length);
  }
  return await zip.generateAsync({type:"blob",compression:"STORE"});
}
async function gwTrain(){
  if(GW.localBusy||!GW.session||(!GW.ownsBusy&&S_.busy))return;
  GW.localBusy=true;GW.cancel=false;gwPaint();
  try{
    const sess=GW.session, settings=gwSettings();
    const s=await gwRefresh();if(!s||s.released)throw new Error("Session is unavailable");
    if(gwActive(s.job)&&s.job.state!=="uploading")throw new Error("A job is already active");
    if(s.job?.model?.complete&&!(await hhConfirm({title:"Start a new training job?",message:"Download the previous model first if you need it. Starting a new job replaces the model shown for this session.",action:"Start training"})))return;
    if(GW.cancel||GW.session?.id!==sess.id) return;
    const blob=await gwDataset();
    if(GW.cancel)throw new Error("Upload cancelled");
    if(!blob.size||blob.size>2*1024**3)throw new Error("Dataset must be between 1 byte and 2 GiB");
    let job=s.job?.state==="uploading"?s.job:null;
    if(job&&job.dataset.size!==blob.size)throw new Error("The selected dataset differs from the interrupted upload. Stop the old job before creating another.");
    if(!job)job=await gwRequest("/job",{method:"POST",json:{id:crypto.randomUUID(),size:blob.size,settings},session:sess});
    const chunks=Math.ceil(blob.size/gwPart);
    for(let i=0;i<chunks;i++){
      if(GW.cancel)throw new Error("Upload cancelled");
      const data=await blob.slice(i*gwPart,Math.min(blob.size,(i+1)*gwPart)).arrayBuffer(),hash=await gwHash(data);
      if(i<job.dataset.parts.length){
        if(job.dataset.parts[i]!==hash)throw new Error("Dataset content changed at chunk "+i+". Stop this job and start again with the correct file.");
      }else{
        await gwRequest("/dataset/"+i,{method:"PUT",raw:data,headers:{"X-HH-Job":job.id,"X-HH-SHA256":hash},session:sess});
      }
      status("gwTransfer","Verified dataset "+(i+1)+"/"+chunks+" chunks · "+Math.round(Math.min(blob.size,(i+1)*gwPart)/1048576)+" MiB");
    }
    if(GW.cancel)throw new Error("Upload cancelled");
    await gwRequest("/dataset/commit",{method:"POST",json:{job:job.id},session:sess});
    await gwRefresh();status("gwTransfer","Dataset committed. GPU agent will claim the training job.");
  }catch(e){status("gwTransfer","Upload or job submission: "+e.message+" — resume with the same dataset if the job is still uploading.");}
  finally{GW.localBusy=false;try{await gwRefresh();}catch{}gwPaint();}
}
async function gwStop(release=false){
  if(!GW.session)return;
  const sessionId=GW.session.id;
  if(release&&!(await hhConfirm({title:"Stop GPU agent?",message:"Running training will receive a cooperative stop request. Release the Colab runtime separately.",action:"Stop agent",danger:true})))return;
  if(GW.session?.id!==sessionId)return;
  GW.cancel=true;
  try{
    if(release)await gwRequest("/release",{method:"POST",json:{}});
    else if(GW.state?.job)await gwRequest("/stop",{method:"POST",json:{job:GW.state.job.id}});
    await gwRefresh();status("gwTransfer",release?"Agent stop requested. Use Colab Runtime → Disconnect and delete runtime to release compute.":"Stop requested; waiting for the agent to finish or cancel.");
  }catch(e){status("gwTransfer","Stop failed: "+e.message);}
}
function gwAutoLoad(){
  const job=GW.state?.job,sess=GW.session,key=gwModelKey(sess,job);
  if(!gwModelReady(job)||!key||GW.localBusy||S_.testing||S_.busy||S_.modelLoading||gwLoaded(sess,job)||GW.autoAttempt===key)return;
  GW.autoAttempt=key;
  void gwLoadModel({automatic:true}).catch(()=>{});
}
function gwLoadModel({automatic=false,forTest=false}={}){
  if(GW.modelPromise)return GW.modelPromise;
  const job=GW.state?.job,sess=GW.session,model=job?.model,key=gwModelKey(sess,job);
  if(!key||!gwModelReady(job))return Promise.reject(new Error("No completed gateway model is available"));
  if(GW.localBusy||S_.modelLoading||(!GW.ownsBusy&&S_.busy)||(S_.testing&&!forTest))return Promise.reject(new Error("Another operation is in progress"));
  GW.autoAttempt=key;GW.modelError=null;GW.localBusy=true;
  const load=async()=>{
    status("gwTransfer","Downloading and verifying the trained model…");
    if(model.size>512*1024**2)throw new Error("Model exceeds browser transfer limit");
    if(model.parts.length!==Math.ceil(model.size/gwPart))throw new Error("Model manifest incomplete");
    const data=[];
    for(let i=0;i<model.parts.length;i++){
      const b=await gwRequest("/model/"+i,{binary:true,headers:{"X-HH-Job":job.id},session:sess});
      if(b.byteLength!==Math.min(gwPart,model.size-i*gwPart)||await gwHash(b)!==model.parts[i])throw new Error("Model chunk "+i+" failed integrity verification");
      data.push(b);status("gwTransfer","Verified model "+(i+1)+"/"+model.parts.length+" chunks");
    }
    const filename=job.settings.model==="unet"?"harvesthawk_model_torch.zip":"harvesthawk_model_yolo.zip";
    const file=new File(data,filename,{type:"application/zip"});
    if(file.size!==model.size)throw new Error("Model size mismatch");
    if(gwModelKey(GW.session,GW.state?.job)!==key)throw new Error("Gateway session or job changed");
    try{await loadModel(file,{gatewayModelKey:key});}
    catch(e){
      if(!automatic&&!forTest){await HH.saveFile(filename,file);throw new Error("Verified model ZIP saved, but browser loading failed: "+e.message);}
      throw new Error("Browser loading failed: "+e.message);
    }
    S_.modelId=job.id;
    if(!gwCanTest()){
      const message="Trained YOLO weights loaded, but the ZIP has no ONNX export. Download model for external inference; gateway GPU inference is not implemented yet.";
      GW.modelError={key,message};status("gwTransfer",message);
      return false;
    }
    status("gwTransfer","Model verified and loaded — ready for testing.");
    return true;
  };
  GW.modelPromise=Promise.resolve().then(load).catch(e=>{
    GW.modelError={key,message:"Model retrieval/loading failed: "+e.message+" — click Load saved model to retry."};
    status("gwTransfer",GW.modelError.message);throw e;
  }).finally(()=>{GW.modelPromise=null;GW.localBusy=false;gwPaint();setBusyUI(S_.busy);});
  gwPaint();setBusyUI(S_.busy);
  return GW.modelPromise;
}
async function gwModelForTest(){
  if(!GW_ENABLED||!GW.session)return null;
  if(GW.modelPromise)await GW.modelPromise;
  const s=GW.state||await gwRefresh(),j=s?.job;
  if(!gwModelReady(j)){
    if(gwActive(j)&&!S_.hasModel)throw new Error("GPU training is still running; wait for its saved model.");
    return null;
  }
  if(!gwLoaded(GW.session,j)){
    status("teStatus","Loading the completed GPU model from R2…");
    await gwLoadModel({forTest:true});
  }
  if(!gwCanTest())throw new Error("The trained YOLO model has no ONNX export. Download the ZIP; gateway GPU inference is not yet available.");
  return "trained gateway model (job "+j.id.slice(0,8)+")";
}

const GH = {key:null,state:null,polling:false,busy:false,adopt:false,mode:"cloud"};
const GH_KEY="harvesthawk.gateway.v2.localhelper";
const GH_CLOUD_KEY="harvesthawk.gateway.v3.account";
const GH_MODE_KEY="harvesthawk.gateway.control.mode";
const ghStorage=()=>GH.mode==="cloud"?GH_CLOUD_KEY:GH_KEY;
async function ghRequest(path,method="GET",body){
  const ctl=new AbortController(),timer=setTimeout(()=>ctl.abort(),7000);
  try{
    const headers={};
    if(GH.key)headers.Authorization="Bearer "+GH.key;
    if(body!==undefined)headers["Content-Type"]="application/json";
    let url="http://127.0.0.1:8768"+path;
    if(GH.mode==="cloud"){
      url="/v3"+path;
      if(path==="/start"||path==="/release"){url="/v3/command";body={id:crypto.randomUUID(),type:path.slice(1),...(body||{})};headers["Content-Type"]="application/json";}
    }
    const r=await fetch(url,{method,headers,body:body===undefined?undefined:JSON.stringify(body),cache:"no-store",credentials:"omit",redirect:"error",signal:ctl.signal});
    const v=await r.json();if(!r.ok){const e=new Error(v.error||"HTTP "+r.status);e.status=r.status;throw e;}return v;
  }finally{clearTimeout(timer);}
}
function ghPaint(){
  const s=GH.state, active=gwActive(GW.state?.job), owned=s?.session?.id===GW.session?.id;
  $("ghStart").disabled=!GH.key||!s||GH.busy||GW.localBusy||active||s.disabled||!["off","released"].includes(s.state)||(GH.mode==="cloud"&&!s.helperOnline);
  $("ghRelease").disabled=!GH.key||!s||GH.busy||!["starting","ready","recovered","releasing","release_pending","error"].includes(s.state)||(!s.runtime&&s.state!=="starting");
  const stopped=s?.state==="released";
  $("ghConnect").textContent=stopped?"Open previous session results":"Reconnect managed GPU";
  $("ghConnect").disabled=!GH.key||!s?.session||GH.busy||GW.localBusy||(!owned&&active)||s.session.expires<=Date.now()||(stopped&&owned)||(!stopped&&!["ready","recovered","offline","error"].includes(s.state));
  $("ghDevice").hidden=GH.mode!=="cloud";$("ghDevice").disabled=!GH.key||!s||s.disabled||s.deviceRegistered||GH.busy;
  $("ghMode").disabled=GH.busy||GW.localBusy||active;
  $("ghAuth").disabled=GH.busy||!!GH.key;
  if(s)status("ghInfo",s.message+(s.runtime&&s.state!=="released"?" · "+s.runtime:"")+(s.state==="released"?" · Ready for a new allocation.":""));
}
async function ghAdopt(s){
  if(!s?.session||s.session.expires<=Date.now()||GW.localBusy||S_.testing||S_.modelLoading||(!GW.ownsBusy&&S_.busy))return false;
  if(GW.session?.id===s.session.id)return true;
  if(gwActive(GW.state?.job))return false;
  GW.session=s.session;GW.state=null;GW.autoAttempt=null;GW.modelError=null;
  $("gwRemember").checked=true;gwSaveSession(GW.session);
  await gwRefresh();gwPoll();return true;
}
async function ghPoll(){
  if(GH.polling)return;GH.polling=true;
  try{
    while(GH.key&&GW_ENABLED){
      try{
        const key=GH.key,mode=GH.mode;
        const s=await ghRequest("/state");if(key!==GH.key||mode!==GH.mode)continue;GH.state=s;
        if(GH.mode==="cloud"&&!GW.session&&s.session&&!s.disabled)GH.adopt=true;
        if(GH.adopt&&s.session&&s.state==="ready"){if(await ghAdopt(s))GH.adopt=false;}
        if(["released","error"].includes(s.state))GH.adopt=false;
        gwPaint();
      }catch(e){GH.state=null;ghPaint();status("ghInfo",e.status===401?"Access code rejected. Sign out and sign in again.":GH.mode==="cloud"?"Cloud control temporarily unavailable: "+e.message:"Local helper unavailable. Start it on your computer and allow local-network access if prompted.");}
      await sleep(3500);
    }
  }finally{GH.polling=false;}
}
async function ghAuthorize(){
  const value=$("ghCode").value.trim();
  if(GH.key||GH.busy)return;
  const valid=GH.mode==="cloud"?/^[0-9a-f-]{36}\.[a-f0-9]{64}$/.test(value):/^[a-f0-9]{64}$/.test(value);
  if(!valid){status("ghInfo",GH.mode==="cloud"?"Enter your individual researcher access code.":"Enter the legacy local helper access code, not the administrator secret.");return;}
  GH.key=value;GH.busy=true;ghPaint();
  try{GH.state=await ghRequest("/state");try{localStorage.setItem(ghStorage(),value);}catch{}$("ghCode").value="";ghPoll();}
  catch(e){GH.key=null;GH.state=null;status("ghInfo","Could not authorize GPU control: "+e.message);}
  finally{GH.busy=false;ghPaint();}
}
async function ghStart(){
  if(GH.busy||GW.localBusy||gwActive(GW.state?.job))return;
  const priorSession=GW.session?.id, priorJob=GW.state?.job?.id, gpu=$("ghGpu").value;
  if(GW.state?.job?.model?.complete&&!(await hhConfirm({title:"Start a new GPU session?",message:"Download the previous model first if you need it. A new GPU session will replace the active connection.",action:"Start "+gpu+" GPU"})))return;
  if(!GH.key||!GH.state||!["off","released"].includes(GH.state.state)||GH.busy||GW.localBusy||gwActive(GW.state?.job)||GW.session?.id!==priorSession||GW.state?.job?.id!==priorJob)return;
  GH.busy=true;GH.adopt=true;ghPaint();
  try{GH.state=await ghRequest("/start","POST",{gpu});ghPaint();ghPoll();}
  catch(e){GH.adopt=false;status("ghInfo","Start failed: "+e.message);}
  finally{GH.busy=false;ghPaint();}
}
async function ghRelease(){
  if(GH.busy||!GH.key||!GH.state)return;
  const runtime=GH.state.runtime, sessionId=GH.state.session?.id;
  if(!(await hhConfirm({title:"Release Colab GPU?",message:"Any active training job receives a cooperative stop request before the managed runtime is released.",action:"Release GPU",danger:true})))return;
  if(GH.busy||!GH.key||!GH.state||GH.state.runtime!==runtime||GH.state.session?.id!==sessionId||!["starting","ready","recovered","releasing","release_pending","error"].includes(GH.state.state))return;
  GH.busy=true;ghPaint();
  try{GH.state=await ghRequest("/release","POST",{});ghPaint();}
  catch(e){status("ghInfo","Release request failed: "+e.message);}
  finally{GH.busy=false;ghPaint();}
}
function ghBind(){
  $("ghAuth").onclick=ghAuthorize;
  $("ghDevice").onclick=async()=>{
    if(GH.busy||GH.mode!=="cloud"||!GH.key)return;
    GH.busy=true;ghPaint();
    try{const r=await ghRequest("/device-code","POST",{});$("ghDeviceCode").value=r.code;$("ghDeviceCode").hidden=false;status("ghInfo","Device code created. Use it in the helper setup within 15 minutes.");}
    catch(e){status("ghInfo","Device enrollment: "+e.message);}
    finally{GH.busy=false;ghPaint();}
  };
  $("ghMode").onchange=async()=>{
    const mode=$("ghMode").value;
    if(GH.busy||GW.localBusy||gwActive(GW.state?.job)||S_.testing){$("ghMode").value=GH.mode;return;}
    if(GW.session&&!(await hhConfirm({title:"Switch GPU connection mode?",message:"Download your previous model first. This changes browser credentials; release any old GPU before switching.",action:"Switch mode"}))){$("ghMode").value=GH.mode;return;}
    if(GH.busy||GW.localBusy||gwActive(GW.state?.job)||S_.testing){$("ghMode").value=GH.mode;return;}
    GH.mode=mode;GH.key=null;GH.state=null;GH.adopt=false;$("ghDeviceCode").hidden=true;$("ghDeviceCode").value="";
    GW.session=null;GW.state=null;gwSaveSession(null);
    try{localStorage.setItem(GH_MODE_KEY,GH.mode);GH.key=localStorage.getItem(ghStorage());}catch{}
    status("ghInfo",GH.mode==="cloud"?"Sign in with your researcher access code.":"Authorize the old local helper.");
    $("ghCodeLabel").textContent=GH.mode==="cloud"?"Researcher access code":"Legacy helper access code";
    gwPaint();if(GH.key)ghPoll();
  };
  $("ghStart").onclick=ghStart;$("ghRelease").onclick=ghRelease;
  $("ghConnect").onclick=async()=>{
    const target=GH.state?.session?.id, prior=GW.session?.id, job=GW.state?.job?.id;
    if(!target||$("ghConnect").disabled)return;
    if(prior!==target&&GW.state?.job?.model?.complete&&!(await hhConfirm({title:"Switch GPU session?",message:"Download the previous model first if you need it. HarvestHawk will reconnect to the managed GPU.",action:"Switch session"})))return;
    if(GH.state?.session?.id!==target||GW.session?.id!==prior||GW.state?.job?.id!==job||GH.busy||$("ghConnect").disabled)return;
    try{await ghAdopt(GH.state);ghPaint();}catch(e){status("ghInfo","Reconnect failed: "+e.message);}
  };
  $("ghForget").onclick=async()=>{
    if(gwActive(GW.state?.job)||GW.localBusy||GH.busy||S_.testing){status("ghInfo","Finish or stop the active operation before signing out.");return;}
    if(!(await hhConfirm({title:"Sign out of GPU control?",message:"This removes browser credentials but does not stop any allocated GPU. Release it first if you are finished.",action:"Sign out"})))return;
    if(gwActive(GW.state?.job)||GW.localBusy||GH.busy||S_.testing)return;
    GH.key=null;GH.state=null;GH.adopt=false;try{localStorage.removeItem(ghStorage());}catch{}
    GW.session=null;GW.state=null;gwSaveSession(null);$("ghDeviceCode").hidden=true;$("ghDeviceCode").value="";
    gwPaint();status("ghInfo","Signed out of GPU control.");
  };
  try{GH.mode=localStorage.getItem(GH_MODE_KEY)||(localStorage.getItem(GH_KEY)?"local":"cloud");if(!["local","cloud"].includes(GH.mode))GH.mode="cloud";GH.key=localStorage.getItem(ghStorage());}catch{}
  $("ghMode").value=GH.mode;$("ghCodeLabel").textContent=GH.mode==="cloud"?"Researcher access code":"Legacy helper access code";
  ghPaint();if(GH.key)ghPoll();
}

function gwBind(){
  if(!GW_ENABLED)return;
  $("gwPanel").hidden=false;$("legacyGpu").hidden=true;ghBind();
  $("gwPairBtn").onclick=gwPair;$("gwCode").onkeydown=e=>{if(e.key==="Enter")gwPair();};
  $("gwRemember").onchange=()=>{if(GW.session)gwSaveSession(GW.session);};
  $("gwTrain").onclick=gwTrain;$("gwStop").onclick=()=>gwStop(false);$("gwRelease").onclick=()=>GH.state?.session?.id===GW.session?.id&&GH.state?.runtime?ghRelease():gwStop(true);
  $("gwLoad").onclick=()=>gwLoadModel().catch(()=>{});
  $("gwForget").onclick=async()=>{
    const sessionId=GW.session?.id, job=GW.state?.job?.id;
    if(gwActive(GW.state?.job)&&!(await hhConfirm({title:"Forget GPU connection?",message:"Training may continue on the GPU. Forgetting this connection does not release the runtime.",action:"Forget connection",danger:true})))return;
    if(GW.localBusy||GW.session?.id!==sessionId||GW.state?.job?.id!==job)return;
    GW.session=null;GW.state=null;gwSaveSession(null);gwPaint();status("gwTransfer","");
  };
  GW.session=gwReadSession();
  if(GW.session){try{$("gwRemember").checked=!!localStorage.getItem(GW_STORE);}catch{}gwPoll();}
  gwPaint();
}
