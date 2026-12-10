import test from 'node:test';
import assert from 'node:assert/strict';
import vm from 'node:vm';
import {readFileSync} from 'node:fs';
const read=p=>readFileSync(new URL('../../src/'+p,import.meta.url),'utf8');
test('gateway links to current researcher setup rather than legacy tunnel instructions',()=>{
  const tpl=read('index.template.html'),docs=read('docs.js');
  const panel=tpl.slice(tpl.indexOf('id="gwPanel"'),tpl.indexOf('id="legacyGpu"'));
  assert.match(panel,/href="#doc-gpu" id="gwGuide"/);
  const guide=docs.slice(docs.indexOf("{ id: 'gpu',"),docs.indexOf("{ id: 'gpu-legacy',"));
  for(const s of ['hh_cloud_helper.py setup','hh_cloud_helper.py serve','researcher access code','Generate one-time device code','gpu-connectivity-v2','Release GPU'])assert.ok(guide.includes(s),s);
  assert.doesNotMatch(guide,/tools\/hh_gpu\.py install|GPU_SESSION_ADMIN_TOKEN/);
});
test('deep link opens documentation, resets search, scrolls and preserves hash',()=>{
  const app=read('app.js'),block=app.slice(app.indexOf('function setTab(t, docId'),app.indexOf('window.__sceneReady'));
  const location={hash:'#doc-gpu',pathname:'/',search:''},callbacks={},scrolls=[];
  const body={dataset:{}},search={value:'old filter',dispatchEvent(){this.cleared=true;}};
  const section={scrollIntoView:opts=>scrolls.push(opts.block)};
  const document={body,querySelectorAll:()=>[],getElementById:id=>id==='doc-gpu'?section:id==='docSearch'?search:null};
  const window={HH:{},addEventListener:(k,fn)=>callbacks[k]=fn};
  const context=vm.createContext({document,window,location,history:{replaceState(a,b,url){location.hash=url.startsWith('#')?url:'';}},requestAnimationFrame:fn=>fn(),Event:class{},resize(){},clock:{getDelta(){}}});
  vm.runInContext(block,context);
  assert.equal(body.dataset.tab,'docs');assert.equal(location.hash,'#doc-gpu');assert.equal(search.value,'');assert.equal(search.cleared,true);assert.deepEqual(scrolls,['start']);
  location.hash='#train';callbacks.hashchange();assert.equal(body.dataset.tab,'train');
  location.hash='#doc-gpu';callbacks.hashchange();assert.equal(body.dataset.tab,'docs');assert.deepEqual(scrolls,['start','start']);
});
