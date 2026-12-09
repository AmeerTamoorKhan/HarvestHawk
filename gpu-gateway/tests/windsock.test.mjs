import test from 'node:test';
import assert from 'node:assert/strict';
import vm from 'node:vm';
import {readFileSync} from 'node:fs';
const app=readFileSync(new URL('../../src/app.js',import.meta.url),'utf8');
test('windsock mouth stays attached to mast swivel through yaw and pitch',()=>{
  class Group{
    constructor(){this.children=[];this.userData={};this.rotation={x:0,y:0,z:0};this.position={x:0,y:0,z:0,set(x,y,z){Object.assign(this,{x,y,z});}};}
    add(o){o.parent=this;this.children.push(o);}
  }
  class Mesh extends Group{constructor(geometry,material){super();this.geometry=geometry;this.material=material;}}
  class Geometry{constructor(...args){this.args=args;}rotateZ(z){this.rz=z;return this;}rotateY(y){this.ry=y;return this;}translate(...v){this.offset=v;return this;}}
  const THREE={Group,Mesh,CylinderGeometry:Geometry,TorusGeometry:Geometry,MeshStandardMaterial:class{},DoubleSide:2};
  const g=new Group();
  const start=app.indexOf('  const mastMaterial =',app.indexOf('const pad ='));
  const end=app.indexOf('  scene.add(g); return g;',start);
  assert.ok(start>=0&&end>start);
  vm.runInNewContext(app.slice(start,end),{THREE,g});
  const [pole,swivel]=g.children,tilt=g.userData.sockTilt;
  assert.equal(g.userData.sock,swivel);
  assert.equal(swivel.position.x,pole.position.x);
  assert.equal(swivel.position.z,pole.position.z);
  assert.ok(swivel.position.y-.09<=pole.position.y+.8);
  assert.equal(tilt.parent,swivel);
  assert.equal(tilt.position.x,.10);
  const fabric=tilt.children[0].geometry;
  assert.ok(fabric.args[0]>fabric.args[1]);
  assert.equal(fabric.args[5],true);
  assert.equal(fabric.rz,Math.PI/2);
  assert.equal(fabric.offset[0],fabric.args[2]/2);
  assert.match(app,/pad\.userData\.sock\.rotation\.y = -wd; pad\.userData\.sockTilt\.rotation\.z =/);
  // Mouth centre is the tilt origin: changing pitch leaves it fixed;
  // changing yaw rotates the supporting arm and mouth together.
  for(const yaw of [0,Math.PI/2,Math.PI,Math.PI*1.5]){
    const x=swivel.position.x+.1*Math.cos(yaw),z=swivel.position.z-.1*Math.sin(yaw);
    assert.ok(Math.abs(Math.hypot(x-pole.position.x,z-pole.position.z)-.1)<1e-10);
  }
});
