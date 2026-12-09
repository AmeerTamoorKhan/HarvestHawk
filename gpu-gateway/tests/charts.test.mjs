import test from 'node:test';
import assert from 'node:assert/strict';
import vm from 'node:vm';
import {readFileSync} from 'node:fs';
const app=readFileSync(new URL('../../src/app.js',import.meta.url),'utf8');
const block=app.slice(app.indexOf("const chartC ="),app.indexOf("// ================================================================ controls",app.indexOf("const chartC =")));
function fixture(width,height){
  const clips=[],labels=[],rects=[],calls=[],events={};
  let rect;
  const g={measureText:s=>({width:s.length*6}),setTransform(){},clearRect(){},save(){},restore(){},beginPath(){rect=null;},rect(...v){rect=v;},clip(){clips.push(rect);},fillRect(){},strokeRect(...v){rects.push(v);},moveTo(){},lineTo(){},stroke(){},fill(){},setLineDash(){},fillText(s,x,y,max){labels.push({s,x,y,max,align:this.textAlign});}};
  const canvas={clientWidth:width,clientHeight:height,getContext:()=>g,addEventListener:(k,fn)=>events[k]=fn,getBoundingClientRect:()=>({left:20,width:width*1.5})};
  const W=Array.from({length:365},(_,i)=>({date:new Date(Date.UTC(2025,7,1+i)),T:15,rain:5,bbch:50,ksS:1,nni:.8,sev:.04,yield:6}));
  const ctx=vm.createContext({$:()=>canvas,window:{devicePixelRatio:2},W,plots:[{sim:{startGi:2,days:W.slice(2,300),events:[]}}],sel:0,gIdx:40,dataset:[],plotDay:()=>W[40],fmt:(v,n)=>v.toFixed(n),clamp:(v,a,b)=>Math.max(a,Math.min(b,v)),setDay:i=>calls.push(i)});
  vm.runInContext(block,ctx);vm.runInContext('drawCharts()',ctx);
  const layout=vm.runInContext('chartLayout(chartC.clientWidth,chartC.clientHeight,chartC.getContext("2d"))',ctx);
  return {layout,clips,labels,rects,calls,events};
}
for(const [width,height] of [[1440,218],[320,198],[180,198]]){
  test('track bounds and click alignment at '+width+'px',()=>{
    const {layout:L,clips,labels,rects,calls,events}=fixture(width,height);
    assert.ok(L.left>0&&L.right<width&&L.width>0);
    assert.equal(clips.length,7);assert.equal(rects.length,6);
    for(const [x,y,w,h] of clips){assert.equal(x,L.left);assert.equal(w,L.width);assert.ok(y>=0&&y+h<=height);}
    for(const [x,y,w,h] of rects){assert.ok(x>=L.left&&x+w<=L.right&&y>=L.top&&y+h<=L.bottom+1e-8);}
    for(const l of labels.filter(l=>l.max!==undefined)){
      if(l.align==='left')assert.ok(l.x+l.max<=L.left);
      else assert.ok(l.x-l.max>=L.right);
    }
    events.pointerdown({clientX:20+(L.left-2)*1.5});assert.equal(calls.length,0);
    events.pointerdown({clientX:20+(L.left+.00001)*1.5});
    events.pointerdown({clientX:20+(L.left+L.width/2)*1.5});
    events.pointerdown({clientX:20+(L.right-.00001)*1.5});
    assert.deepEqual(calls,[0,182,364]);
  });
}
