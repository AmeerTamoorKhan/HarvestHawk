import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync,mkdtempSync,writeFileSync,rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {spawnSync} from 'node:child_process';
const src=readFileSync(new URL('../../src/gpu_gateway.js',import.meta.url),'utf8');
const code=src.slice(src.indexOf('const gwMaxDataset='),src.indexOf('async function gwDataset(){'));
const {gwZipPlan,gwZipPieces,gwChunks}=new Function('const gwPart=4*1024*1024;'+code+';return {gwZipPlan,gwZipPieces,gwChunks};')();
test('ZIP64 stream reads correctly in Python, exact size, deterministic bytes',async()=>{
  const entries=[{name:'images/a.png',blob:new Blob([Uint8Array.from([1,2,3])])},{name:'instances/a.png',blob:new Blob(['mask'])},{name:'meta/a.json',blob:new Blob(['{}'])}];
  const plan=gwZipPlan(entries);
  async function collect(){const parts=[];for await(const b of gwChunks(gwZipPieces(plan),31))parts.push(Buffer.from(b));assert.ok(parts.slice(0,-1).every(b=>b.length===31));return Buffer.concat(parts);}
  const bytes=await collect();assert.equal(bytes.length,plan.size);assert.deepEqual(bytes,await collect());
  const dir=mkdtempSync(join(tmpdir(),'hhzip-')),file=join(dir,'data.zip');
  try{writeFileSync(file,bytes);const p=spawnSync('python3',['-c',"import sys,zipfile; z=zipfile.ZipFile(sys.argv[1]); assert z.testzip() is None; assert z.read('images/a.png')==bytes([1,2,3]); assert z.read('instances/a.png')==b'mask'; assert z.read('meta/a.json')==b'{}'",file],{encoding:'utf8'});assert.equal(p.status,0,p.stderr);}finally{rmSync(dir,{recursive:true,force:true});}
});
test('large plan uses 64-bit offsets without loading data, enforces 8 GiB and member cap',()=>{
  const entries=Array.from({length:34},(_,i)=>({name:'images/'+i+'.png',blob:{size:128*1024**2}}));
  const plan=gwZipPlan(entries);
  assert.ok(plan.size>2**32);
  assert.equal(plan.files[0].largeOffset,false);
  assert.equal(plan.files.at(-1).largeOffset,true);
  assert.throws(()=>gwZipPlan(Array.from({length:65},(_,i)=>({name:'a'+i,blob:{size:128*1024**2}}))),/8 GiB/);
  assert.throws(()=>gwZipPlan([{name:'x',blob:{size:128*1024**2+1}}]),/oversized/);
});
test('stream can cancel without allocating a full archive',async()=>{
  const plan=gwZipPlan([{name:'a',blob:new Blob(['x'])}]);
  await assert.rejects(async()=>{for await(const b of gwZipPieces(plan,()=>true)){}},/cancelled/);
});
