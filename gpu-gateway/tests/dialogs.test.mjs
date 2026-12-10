import test from 'node:test';
import assert from 'node:assert/strict';
import vm from 'node:vm';
import {readFileSync} from 'node:fs';
const read=p=>readFileSync(new URL('../../src/'+p,import.meta.url),'utf8');
test('no native alert, prompt or confirm calls in first-party UI',()=>{
  for(const name of ['app.js','train.js','gpu_gateway.js','heads.js','docs.js','sim.js','worker.js','index.template.html']){
    assert.doesNotMatch(read(name),/\b(?:alert|confirm|prompt)\s*\(/,name);
  }
});
test('confirmation resolves only on explicit accept; duplicate and cancel are safe',async()=>{
  const train=read('train.js'),start=train.indexOf('let hhConfirmPending ='),end=train.indexOf('async function agStop()',start);
  assert.ok(start>=0&&end>start);
  const listeners=new Set();
  const dialog={returnValue:'',showModal(){this.open=true;},addEventListener(k,f){listeners.add(f);},removeEventListener(k,f){listeners.delete(f);},close(v){if(v!==undefined)this.returnValue=v;this.open=false;for(const f of [...listeners])f();}};
  const focus={isConnected:true,focus(){this.focused=true;}};
  const cancel={focus(){this.focused=true;}};
  const accept={classList:{toggle(){}}};
  const elements={hhConfirmDialog:dialog,hhConfirmTitle:{},hhConfirmMessage:{},hhConfirmAccept:accept,hhConfirmCancel:cancel};
  const ctx=vm.createContext({document:{activeElement:focus,getElementById:id=>elements[id]},console});
  vm.runInContext(train.slice(start,end),ctx);
  const ask=()=>vm.runInContext('hhConfirm({title:"Release GPU?",message:"Save first",action:"Release GPU",danger:true})',ctx);
  let p=ask();assert.equal(dialog.open,true);assert.equal(cancel.focused,true);
  assert.equal(await ask(),false);assert.equal(accept.textContent,'Release GPU');
  dialog.close('accept');assert.equal(await p,true);assert.equal(focus.focused,true);
  p=ask();dialog.close();assert.equal(await p,false);
  p=ask();dialog.close('cancel');assert.equal(await p,false);assert.equal(listeners.size,0);
});
