import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { Sky } from 'three/addons/objects/Sky.js';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

const S = window.CropSim;
const $ = (id) => document.getElementById(id);
const clamp = S.clamp, lerp = S.lerp, sstep = S.sstep;
const TAU = Math.PI * 2, DEG = Math.PI / 180;

// ================================================================ labels (match label_classes.json)
const LABELS = {
  wheat: { id: 1, name: 'wheat', rgb: [247, 199, 3] },
  barley: { id: 2, name: 'barley', rgb: [236, 113, 114] },
  rye: { id: 3, name: 'rye', rgb: [224, 67, 217] },
  triticale: { id: 4, name: 'triticale', rgb: [8, 239, 59] }
};
const CROP_KEYS = Object.keys(S.CROPS);
const SHORT = { winter_wheat: 'W-wheat', spring_wheat: 'S-wheat', winter_barley: 'W-barley', spring_barley: 'S-barley', winter_rye: 'W-rye', winter_triticale: 'W-triticale' };

// ================================================================ state
const gcfg = S.deepMerge(S.DEFAULTS, {}); // global (weather, site) config
const view = {
  rows: 4, cols: 5, plotX: 3, plotZ: 1.5, pathX: 0.5, pathZ: 1.0, design: 'diverse', designSeed: 11,
  hour: 12.5, windScale: 1, lean: 1, matchCrop: 'winter_wheat', matchSpread: 6, matchGsd: 1.5, matchGsdMode: 'auto', matchCam: 'mavic3', matchAlt: 4, matchAltRef: 'auto', realGsd: null, realAlt: null, simGsd: null, headUse: true, earScale: [1, 1], earModel: 'florets', canopyAO: 0.55, groundAO: 0.4, ambient: 0.8, pathWeeds: 0.35, weedPatch: 0.6, moss: 0.35, edgeFrac: 0.4, headGlow: 0.25, messy: true, rgbSS: 2, exMinVis: 0.6, headMatch: null, cloudOverride: null, expoGain: 1, headTint: [1, 1, 1], plantTint: [1, 1, 1], soilTint: [1, 1, 1], precip: true, shadows: true, quality: 'bal', lod0: 5, lod1: 80, dynRes: true,
  camMode: 'orbit', pip: true,
  // drone & camera
  hfov: 60, gimbal: -90, capW: 1920, capH: 1440, tile: 640, alt: 3.5, speed: 2.5, overlapF: 0.7, overlapS: 0.6, area: 'all', fast: false, exAwns: false, exMinPx: 15, maskSS: 2, maskCloseMM: 6, frameW: 0, frameH: 0, winPerShot: 2, q: { blur: 0, noise: 0, jpeg: 0, sharp: 0 }, altGroups: [], realCanopyH: null, randHour: false,
  campFrom: 0, campTo: 0, campEvery: 7, campTarget: 400
};
let W = null; // season weather
let gIdx = 0; let playing = false;
const plots = []; let sel = 0;

// ================================================================ utils
function hash2(i, j, s) { let h = (i * 374761393 + j * 668265263 + s * 1274126177) | 0; h = Math.imul(h ^ (h >>> 13), 1274126177); return ((h ^ (h >>> 16)) >>> 0) / 4294967296; }
function vnoise(x, y, s) { const i = Math.floor(x), j = Math.floor(y), fx = x - i, fy = y - j; const u = fx * fx * (3 - 2 * fx), v = fy * fy * (3 - 2 * fy); return lerp(lerp(hash2(i, j, s), hash2(i + 1, j, s), u), lerp(hash2(i, j + 1, s), hash2(i + 1, j + 1, s), u), v); }
function fbm(x, y, s) { return 0.55 * vnoise(x, y, s) + 0.3 * vnoise(x * 2.1, y * 2.1, s + 7) + 0.15 * vnoise(x * 4.3, y * 4.3, s + 13); }
const lin = (a) => new THREE.Color().setRGB(a[0] / 255, a[1] / 255, a[2] / 255, THREE.SRGBColorSpace);
const _c1 = new THREE.Color(), _c2 = new THREE.Color();
function mixC(out, a, b, t) { out.copy(a).lerp(b, clamp(t, 0, 1)); return out; }
const fmt = (x, n = 0) => (x == null || isNaN(x)) ? '–' : x.toFixed(n);
const dateStr = (dt) => dt.toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' });
const ymd = (dt) => dt.toISOString().slice(0, 10);

// ================================================================ renderer / scene
const canvas = $('view');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true, powerPreference: 'high-performance' });
const PR_MAX = Math.min(window.devicePixelRatio || 1, 1.5); let prNow = PR_MAX; renderer.setPixelRatio(prNow);
renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap; renderer.shadowMap.autoUpdate = false;
const shadowDirty = () => { renderer.shadowMap.needsUpdate = true; };
renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.outputColorSpace = THREE.SRGBColorSpace;
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(50, 1, 0.02, 6000);
camera.position.set(-6, 9, 14);
const controls = new OrbitControls(camera, canvas);
controls.target.set(0, 0.3, 0); controls.maxPolarAngle = Math.PI * 0.495; controls.minDistance = 0.3; controls.maxDistance = 150; controls.enableDamping = true;

const DEFAULT_ATLAS = (() => { const t = new THREE.DataTexture(new Uint8Array([128, 128, 128, 255]), 1, 1, THREE.RGBAFormat); t.needsUpdate = true; return t; })();
const U = { uTime: { value: 0 }, uWind: { value: 3 }, uWindDir: { value: new THREE.Vector2(1, 0.25).normalize() },
  uHeadAtlas: { value: DEFAULT_ATLAS }, uAtlasOn: { value: 0 }, uAtlasN: { value: 1 }, uAtlasGrid: { value: new THREE.Vector2(1, 1) },
  uCanH: { value: 0.8 }, uCanAO: { value: 1 }, uHeadGlow: { value: 0 } };
const GLSL_NOISE = `
float h21(vec2 p){ p = fract(p*vec2(123.34,456.21)); p += dot(p,p+45.32); return fract(p.x*p.y); }
float vn(vec2 p){ vec2 i=floor(p), f=fract(p); f=f*f*(3.0-2.0*f); return mix(mix(h21(i),h21(i+vec2(1,0)),f.x),mix(h21(i+vec2(0,1)),h21(i+vec2(1,1)),f.x),f.y); }`;
const WIND_FN = `
uniform float uTime; uniform float uWind; uniform vec2 uWindDir; varying float vWY;
vec3 windOffset(vec3 wp){
  float h = max(wp.y, 0.0);
  float bend = h*h*1.6 + h*0.12;
  float ph = dot(wp.xz, uWindDir)*0.85 - uTime*1.55;
  float gust = 0.55 + 0.45*sin(ph) + 0.22*sin(ph*2.3+1.7);
  float flut = sin(uTime*4.3 + wp.x*11.0 + wp.z*7.0)*0.2 + sin(uTime*2.7 + wp.z*5.0 - wp.x*3.0)*0.12;
  float a = uWind*0.011*(gust + flut);
  vec2 d = uWindDir*a*bend + vec2(-uWindDir.y, uWindDir.x)*flut*uWind*0.004*bend;
  return vec3(d.x, -0.3*dot(d,d)/max(h,0.05), d.y);
}`;
const PROJ = `
vec4 mvPosition = vec4( transformed, 1.0 );
#ifdef USE_INSTANCING
  mvPosition = instanceMatrix * mvPosition;
#endif
mvPosition = modelMatrix * mvPosition;
mvPosition.xyz += windOffset(mvPosition.xyz);
vWY = mvPosition.y;
mvPosition = viewMatrix * mvPosition;
gl_Position = projectionMatrix * mvPosition;`;
const WORLDPOS = `
#if defined( USE_ENVMAP ) || defined( DISTANCE ) || defined ( USE_SHADOWMAP ) || defined ( USE_TRANSMISSION ) || NUM_SPOT_LIGHT_COORDS > 0
  vec4 worldPosition = vec4( transformed, 1.0 );
  #ifdef USE_INSTANCING
    worldPosition = instanceMatrix * worldPosition;
  #endif
  worldPosition = modelMatrix * worldPosition;
  worldPosition.xyz += windOffset(worldPosition.xyz);
#endif`;
function patchWind(shader, extra, decl = '') {
  Object.assign(shader.uniforms, U);
  shader.vertexShader = shader.vertexShader
    .replace('#include <common>', '#include <common>\n' + WIND_FN + '\nattribute vec4 aInfo; varying vec4 vInfo; varying vec2 vLUv; varying vec3 vLoc;')
    .replace('#include <begin_vertex>', '#include <begin_vertex>\n vInfo = aInfo; vLUv = uv; vLoc = position;')
    .replace('#include <project_vertex>', PROJ)
    .replace('#include <worldpos_vertex>', WORLDPOS);
  if (extra) shader.fragmentShader = shader.fragmentShader
    .replace('#include <common>', '#include <common>\n' + GLSL_NOISE + '\nvarying vec4 vInfo; varying vec2 vLUv; varying vec3 vLoc; varying float vWY; uniform float uCanH, uCanAO;\n' + decl)
    .replace('#include <color_fragment>', '#include <color_fragment>\n' + extra + CANOPY_AO);
}
// Light extinction inside the canopy: foliage deep in a closed stand receives a fraction of the sky light and of the
// sun (Beer–Lambert with LAI), so gaps between the top leaves and ears read nearly black from above, as in drone
// photos. uCanH = canopy height of the stand in view, uCanAO = relative light at the soil surface (1 = off).
const CANOPY_AO = `
{ float hN = clamp(vWY / max(uCanH, 0.05), 0.0, 1.0);
  float ao = mix(uCanAO, 1.0, smoothstep(0.0, 0.92, hN)); ao = vInfo.w > 0.5 ? sqrt(ao) : ao;
  diffuseColor.rgb *= ao * mix(vec3(1.0), vec3(0.8, 1.06, 0.86), 1.0 - ao); }`;
const LEAF_FRAG = `
{ float u = vLUv.x, v = vLUv.y, sd = vInfo.z*91.7;
  float n1 = vn(vec2(u*7.0+sd, v*2.5));
  float edge = 1.0 - vInfo.x*1.12 + (n1-0.5)*0.2;
  float dead = smoothstep(edge-0.07, edge+0.05, u);
  vec3 senC = mix(vec3(0.46,0.38,0.10), vec3(0.27,0.22,0.12), clamp(vInfo.x*1.6-0.6,0.0,1.0));
  diffuseColor.rgb = mix(diffuseColor.rgb, senC, dead);
  float ln = vn(vec2(u*24.0+sd*1.3, v*4.0+sd))*0.62 + vn(vec2(u*58.0+sd, v*9.0))*0.38;
  float thr = 1.02 - vInfo.y*0.78;
  float halo = smoothstep(thr-0.09, thr, ln) * step(0.002, vInfo.y);
  float nec = smoothstep(thr, thr+0.035, ln);
  diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.40,0.36,0.07), halo*0.55);
  diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.13,0.09,0.045), nec*0.9);
  float rib = 1.0 - smoothstep(0.0, 0.09, abs(v-0.5));
  diffuseColor.rgb *= 0.9 + 0.16*rib + 0.05*sin(v*60.0);
  diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.34,0.40,0.38), vInfo.w*0.22*(1.0-dead));
}`;
const HEAD_DECL = 'uniform sampler2D uHeadAtlas; uniform float uAtlasOn; uniform float uAtlasN; uniform vec2 uAtlasGrid; uniform float uHeadGlow;';
// vInfo.w = 1 marks crop heads; with an atlas of real head crops (from your head model) each head shows one of them,
// as a colour ratio on top of the simulated head colour (so ripening still changes the colour)
const HEAD_FRAG = `
{ float sd = vInfo.z*53.1; bool atl = uAtlasOn > 0.5 && vInfo.w > 0.5;
  if (atl) {
    float tI = floor(fract(vInfo.z * 13.37) * uAtlasN); vec2 tc = vec2(mod(tI, uAtlasGrid.x), floor(tI / uAtlasGrid.x));
    float across = 0.5 + 0.5 * vLoc.x / max(1e-5, length(vLoc.xz));
    vec2 auv = (tc + vec2(clamp(vLUv.y, 0.02, 0.98), clamp(across, 0.04, 0.96))) / uAtlasGrid;
    // only the colour of your heads (mip-blurred): its pixel detail stretched over the ear read as mottled blotches
    diffuseColor.rgb *= mix(vec3(1.0), texture2D(uHeadAtlas, auv, 3.5).rgb * 2.0, 0.85);
  }
  float bl = smoothstep(1.0 - vInfo.x - 0.03, 1.0 - vInfo.x + 0.03, vLUv.y) * step(0.001, vInfo.x);
  diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.66,0.53,0.42), bl*0.9);
  float sp = vn(vec2(vLUv.y*70.0 + sd, vLoc.x*900.0 + vLoc.z*700.0));
  diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.92,0.88,0.58), smoothstep(0.55, 0.78, sp) * vInfo.y * 0.55);
  if (vInfo.w > 0.5) totalEmissiveRadiance += diffuseColor.rgb * uHeadGlow; // light transmitted / scattered by the glumes
  {
    diffuseColor.rgb *= 0.88 + 0.2*vn(vec2(vLUv.y*40.0+sd, vLoc.x*400.0));
    float knob = vn(vec2(vLUv.y*95.0 + sd, (vLoc.x + vLoc.z)*1500.0));
    diffuseColor.rgb *= (0.58 + 0.5*smoothstep(0.05, 0.85, vLUv.x)) * (0.9 + 0.18*knob); // dark seams between florets (occlusion)
  }
}`;
function plantMat(opts = {}) {
  const m = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: opts.rough ?? 0.68, metalness: 0, side: THREE.DoubleSide });
  m.onBeforeCompile = (sh) => patchWind(sh, opts.frag || '{}', opts.decl || '');
  m.customProgramCacheKey = () => 'plant2' + (opts.key || '');
  const dm = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking, side: THREE.DoubleSide });
  dm.onBeforeCompile = (sh) => patchWind(sh, null);
  m.userData.depth = dm; return m;
}
const MAT = { leaf: plantMat({ frag: LEAF_FRAG, key: 'leaf', rough: 0.6 }), head: plantMat({ frag: HEAD_FRAG, decl: HEAD_DECL, key: 'head', rough: 0.45 }), stem: plantMat({ key: 'stem', rough: 0.5 }), awn: plantMat({ key: 'awn', rough: 0.5 }) };
const MASK_INST = (() => { const m = new THREE.MeshBasicMaterial({ color: 0xffffff, side: THREE.DoubleSide, toneMapped: false, fog: false }); m.onBeforeCompile = (sh) => patchWind(sh, null); m.customProgramCacheKey = () => 'maskI'; return m; })();
const MASK_FLAT = new THREE.MeshBasicMaterial({ color: 0x000000, toneMapped: false, fog: false, side: THREE.DoubleSide });

// ================================================================ geometry
function leafGeo(alphaDeg, droopDeg, segs = 8, twist = 0.5) {
  const pos = [], uv = [], idx = []; let x = 0, y = 0; const a0 = alphaDeg * DEG, g = droopDeg * DEG;
  for (let s = 0; s <= segs; s++) {
    const t = s / segs;
    if (s > 0) { const th = a0 - g * (t - 0.5 / segs); x += Math.cos(th) / segs; y += Math.sin(th) / segs; }
    const w = (1 - Math.pow(t, 2.4)) * Math.min(1, 0.45 + t * 5) * 0.5; const tw = twist * t; const fold = 0.018 * (1 - t);
    for (let k = 0; k < 3; k++) { const vv = k / 2; const zz = (vv - 0.5) * 2 * w; pos.push(x, y + (k === 1 ? fold : 0) + Math.sin(tw) * zz * 0.04, zz * Math.cos(tw)); uv.push(t, vv); }
    if (s < segs) { const b = s * 3; idx.push(b, b + 3, b + 1, b + 1, b + 3, b + 4, b + 1, b + 4, b + 2, b + 2, b + 4, b + 5); }
  }
  const geo = new THREE.BufferGeometry(); geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2)); geo.setIndex(idx); geo.computeVertexNormals(); return geo;
}
function spindle(radial = 5) {
  const pos = [0, 1, 0, 0, -1, 0], uv = [1, 1, 0, 0], idx = [];
  for (let k = 0; k < radial; k++) { const a = k / radial * TAU; pos.push(Math.cos(a), -0.2, Math.sin(a)); uv.push(0.4, 0.5); }
  for (let k = 0; k < radial; k++) { const a = 2 + k, b = 2 + ((k + 1) % radial); idx.push(0, b, a, 1, a, b); }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2)); g.setIndex(idx); g.computeVertexNormals(); return g;
}
function quad(w) { const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute([-w / 2, 0, 0, w / 2, 0, 0, w / 4, 1, 0, -w / 4, 1, 0], 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute([0, 0, 1, 0, 1, 1, 0, 1], 2)); g.setIndex([0, 1, 2, 0, 2, 3]); g.computeVertexNormals(); return g; }
function setUvY(geo, len) { const p = geo.attributes.position, uv = geo.attributes.uv; for (let i = 0; i < p.count; i++) uv.setXY(i, uv.getX(i), clamp(p.getY(i) / len, 0, 1)); return geo; }
// Ear body as seen from a drone: a plump, closed spindle whose surface carries the alternating spikelet rows as
// rounded ridges (real ears at 0.8–2 mm/px read as smooth, glossy bodies with a bright lit side, a shaded side and a
// ridged edge — not as separate spikelet slivers). Cross-section is the crop's face width × thickness; the long
// profile is crop specific (wheat blunt and club-like, rye slender and tapered, triticale broad, barley flattened).
// uv.x carries the ridge phase (valleys darker in HEAD_FRAG), uv.y the position along the ear.
function earProfile(cls, t) {
  const base = sstep(0.0, 0.16, t), tipT = 1 - t;
  if (cls === 'wheat') return Math.pow(base, 0.55) * (0.86 + 0.14 * sstep(0.15, 0.7, t)) * (1 - 0.22 * sstep(0.8, 1, t)) * Math.pow(clamp(tipT * 9, 0, 1), 0.45);
  if (cls === 'rye') return Math.pow(Math.sin(Math.PI * clamp(t * 0.96 + 0.02, 0, 1)), 0.42) * (0.92 + 0.08 * sstep(0.2, 0.5, t));
  if (cls === 'triticale') return Math.pow(base, 0.5) * (0.9 + 0.1 * sstep(0.1, 0.55, t)) * (1 - 0.3 * sstep(0.72, 1, t)) * Math.pow(clamp(tipT * 7, 0, 1), 0.5);
  return Math.pow(Math.sin(Math.PI * clamp(t * 0.97 + 0.02, 0, 1)), 0.5); // barley
}
function earBody(crop, seed) {
  const sp = crop.spike, len = sp.len, cls = crop.cls, r = S.mulberry32(seed * 3 + 1);
  const RINGS = 30, RAD = 14, nSide = Math.max(4, Math.round(sp.n / 2)), pos = [], uv = [], idx = [];
  const a0 = sp.w * 0.5 * (cls === 'rye' ? 0.95 : 1.0), b0 = sp.th * 0.5 * (cls === 'barley' && !sp.sixRow ? 0.8 : 1.0);
  const ridge = cls === 'rye' ? 0.2 : cls === 'barley' ? 0.24 : 0.24, curve = (r() - 0.5) * 0.06 * len;
  for (let i = 0; i <= RINGS; i++) {
    const t = i / RINGS, y = 0.02 * len + t * len * 0.96, R = Math.max(0.02, earProfile(cls, t));
    const bendX = curve * Math.sin(Math.PI * t) ** 2;
    for (let k = 0; k < RAD; k++) {
      const th = k / RAD * TAU, c = Math.cos(th), s = Math.sin(th), side = c >= 0 ? 0 : 0.5;
      // alternating spikelets: each side's ridges are offset by half a spikelet; on the faces both rows show
      const ph = t * nSide + side, bump = 0.5 - 0.5 * Math.cos(TAU * ph), edge = 0.55 + 0.45 * Math.abs(c);
      const rr = R * (1 + ridge * edge * (bump - 0.45));
      const se = (v) => Math.sign(v) * Math.pow(Math.abs(v), 0.8); // slightly boxy (4-sided) cross-section
      pos.push(bendX + a0 * rr * se(c), y, b0 * rr * se(s)); uv.push(clamp(0.25 + 0.75 * bump * edge + 0.25 * (1 - edge), 0, 1), t);
    }
  }
  for (let i = 0; i < RINGS; i++) for (let k = 0; k < RAD; k++) { const a = i * RAD + k, b = i * RAD + (k + 1) % RAD; idx.push(a, a + RAD, b, b, a + RAD, b + RAD); }
  const nV = pos.length / 3; pos.push(0, 0.015 * len, 0, curve * 0, len * 0.995, 0); uv.push(0.3, 0, 0.3, 1);
  for (let k = 0; k < RAD; k++) { idx.push(nV, k, (k + 1) % RAD); const tt = RINGS * RAD; idx.push(nV + 1, tt + (k + 1) % RAD, tt + k); }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2)); g.setIndex(idx); g.computeVertexNormals();
  return g;
}
// Ear built from its spikelets, for close-range photos (≈ 0.2–0.6 mm/px at the ears), where real ears show separate,
// overlapping spikelets and a serrated outline rather than a smooth body. Spikelets alternate left/right of the rachis
// along the broad face (distichous), each angled outwards and upwards; every spikelet is a small fan of florets
// (wheat and triticale 3, rye 2, two-row barley 1, six-row barley 3 around the rachis), each floret a keeled, pointed
// lens that overlaps the one above like a scale. uv.x carries the floret's own shading (dark seams between florets),
// uv.y the position along the ear (set from height).
function floretLens(lon = 6, lat = 4) {
  const pos = [], uv = [], idx = [];
  for (let i = 0; i <= lat; i++) {
    const ph = i / lat * Math.PI, yy = -Math.cos(ph), rr = Math.pow(Math.sin(ph), 0.8) * (1 - 0.35 * Math.max(0, yy)); // pointed tip
    for (let k = 0; k < lon; k++) { const th = k / lon * TAU, c = Math.cos(th), sn = Math.sin(th);
      pos.push(rr * c, yy, rr * sn * (sn > 0 ? 0.85 : 0.65) + 0.15 * rr * (1 - Math.abs(c)) * (sn > 0 ? 1 : 0)); // keeled back, rounder belly
      uv.push(clamp(0.15 + 0.85 * Math.sin(ph) * (0.55 + 0.45 * Math.max(0, sn)), 0, 1), 0); }
  }
  for (let i = 0; i < lat; i++) for (let k = 0; k < lon; k++) { const a = i * lon + k, b = i * lon + (k + 1) % lon; idx.push(a, a + lon, b, b, a + lon, b + lon); }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2)); g.setIndex(idx); return g;
}
function earFlorets(crop, seed) {
  const sp = crop.spike, len = sp.len, cls = crop.cls, r = S.mulberry32(seed * 7 + 3), nSide = Math.max(4, Math.round(sp.n / 2));
  const per = cls === 'rye' ? 2 : cls === 'barley' ? (sp.sixRow ? 3 : 1) : 3, step = len * 0.94 / nSide;
  const base = floretLens(), parts = [], m = new THREE.Matrix4(), q = new THREE.Quaternion(), e = new THREE.Euler();
  const curve = (r() - 0.5) * 0.06 * len;
  for (let i = 0; i < nSide * 2; i++) {
    const sd = i % 2 ? 1 : -1, t = (Math.floor(i / 2) + (sd > 0 ? 0.5 : 0) + 0.5) / nSide; if (t > 1) continue;
    const R = Math.max(0.35, earProfile(cls, t)), y = 0.02 * len + t * len * 0.96, bx = curve * Math.sin(Math.PI * t) ** 2;
    const tilt = (cls === 'barley' ? 0.12 : 0.24) * (0.85 + 0.3 * r()) * (1 - 0.4 * sstep(0.85, 1, t));  // spikelets open outwards
    for (let k = 0; k < per; k++) {
      const u = per === 1 ? 0 : k / (per - 1) - 0.5;                 // floret position across the spikelet fan
      const around = sp.sixRow ? (k - 1) * 1.1 : 0;                   // six-row barley: florets round the rachis
      const fl = step * (cls === 'barley' ? 2.0 : 2.3) * (0.9 + 0.2 * r()) * (0.75 + 0.25 * R);
      const fw = sp.w * (per === 1 ? 0.45 : 0.34) * R * (1 - 0.2 * Math.abs(u)) * (0.9 + 0.2 * r()), ft = sp.th * 0.78 * R;
      const ox = bx + sd * sp.w * (0.12 + 0.2 * (u + 0.5)) * R * Math.cos(around), oz = sd * sp.th * 0.12 * Math.sin(around) * R + (sp.sixRow ? 0 : (i % 4 < 2 ? 1 : -1) * (0.5 - Math.abs(u)) * sp.th * 0.3 * R) + (r() - 0.5) * sp.th * 0.08;
      e.set(around * 0.6 * sd, around * sd, -sd * (tilt + 0.16 * (u + 0.5))); q.setFromEuler(e);
      m.compose(new THREE.Vector3(ox, y + fl * 0.35, oz), q, new THREE.Vector3(fw, fl / 2, ft)); parts.push(base.clone().applyMatrix4(m));
    }
  }
  const rach = new THREE.CylinderGeometry(sp.w * 0.07, sp.w * 0.09, len, 4, 1, true).translate(0, len / 2, 0);
  { const ru = rach.attributes.uv; for (let i = 0; i < ru.count; i++) ru.setX(i, 0.2); } rach.deleteAttribute('normal');
  const g = setUvY(mergeGeometries([...parts, rach]), len); g.computeVertexNormals(); return g;
}
function headGeos(crop, seed, low) {
  if (!low && view.earModel !== 'spikelets') {
    const sp = crop.spike, r = S.mulberry32(seed), len = sp.len, body = view.earModel === 'florets' ? earFlorets(crop, seed) : earBody(crop, seed); const awns = [];
    if (sp.awn > 0) {
      const nSide = Math.max(4, Math.round(sp.n / 2)), m = new THREE.Matrix4();
      for (let i = 0; i < nSide * 2; i++) {
        const sd = i % 2 ? 1 : -1, t = (Math.floor(i / 2) + (sd > 0 ? 0.5 : 0) + 0.5) / nSide; if (t > 0.98) continue;
        const R = earProfile(crop.cls, t), ox = sd * sp.w * 0.42 * R, y = 0.02 * len + t * len * 0.96;
        const reps = sp.sixRow ? 3 : 1;
        for (let k = 0; k < reps; k++) {
          const oz = (k - (reps - 1) / 2) * sp.th * 0.35 * R;
          const al = sp.awn * (0.75 + 0.35 * t) * (0.85 + 0.3 * r());
          const dir = new THREE.Vector3(sd * sp.awnSpread * (0.5 + 0.5 * r()) + ox * 4, 1, (r() - 0.5) * sp.awnSpread + oz * 4).normalize();
          const qa = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir).multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), r() * Math.PI));
          m.compose(new THREE.Vector3(ox, y + len / nSide * 0.3, oz), qa, new THREE.Vector3(1, al, 1)); awns.push(quad(0.0009).applyMatrix4(m));
        }
      }
    }
    return { head: body, awn: awns.length ? setUvY(mergeGeometries(awns), len + sp.awn) : null };
  }
  const sp = crop.spike, r = S.mulberry32(seed), len = sp.len; const n = low ? Math.ceil(sp.n / 2) : sp.n; const base = spindle(low ? 3 : 4);
  const parts = [], awns = []; const m = new THREE.Matrix4(), q = new THREE.Quaternion(), e = new THREE.Euler();
  for (let i = 0; i < n; i++) {
    const t = (i + 0.5) / n; const side = i % 2 ? 1 : -1;
    let taper = 0.55 + 0.45 * Math.sin(Math.PI * Math.min(1, t * 1.05 + 0.1));
    if (crop.cls === 'wheat') taper = 0.6 + 0.4 * Math.min(1, t * 1.4 + 0.25) - 0.25 * Math.max(0, t - 0.85) * 4;
    const y = 0.03 * len + t * len * 0.94; const jit = 0.9 + 0.2 * r();
    const sl = len / n * 3.1 * jit, sw = sp.w * 0.34 * taper * jit * (low ? 1.15 : 1), st = sp.th * 0.46 * taper;
    const spread = crop.cls === 'barley' ? 0.22 : 0.42;
    const items = [[side * sp.w * 0.2 * taper, 0, side]];
    if (sp.sixRow && !low) items.push([-side * sp.w * 0.08, sp.th * 0.3, side], [-side * sp.w * 0.08, -sp.th * 0.3, side]);
    for (const [ox, oz, sd] of items) {
      e.set(oz * 8, 0, -sd * spread); q.setFromEuler(e);
      m.compose(new THREE.Vector3(ox, y, oz), q, new THREE.Vector3(sw, sl / 2, st)); const g = base.clone().applyMatrix4(m); g.deleteAttribute('normal'); parts.push(g);
      if (sp.awn > 0 && !low) {
        const al = sp.awn * (0.75 + 0.35 * t) * (0.85 + 0.3 * r());
        const dir = new THREE.Vector3(sd * sp.awnSpread * (0.5 + 0.5 * r()) + ox * 4, 1, (r() - 0.5) * sp.awnSpread + oz * 4).normalize();
        const qa = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir).multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), r() * Math.PI));
        const tip = new THREE.Vector3(0, sl * 0.45, 0).applyQuaternion(q).add(new THREE.Vector3(ox, y, oz));
        m.compose(tip, qa, new THREE.Vector3(1, al, 1)); awns.push(quad(0.0008).applyMatrix4(m));
      }
    }
  }
  const rach = new THREE.CylinderGeometry(0.0009, 0.0011, len, low ? 3 : 4, 1, true).translate(0, len / 2, 0); { const ru = rach.attributes.uv; for (let i = 0; i < ru.count; i++) ru.setX(i, 0.3); } rach.deleteAttribute('normal');
  const head = setUvY(mergeGeometries([...parts, rach]), len); head.computeVertexNormals();
  let awn = null; if (awns.length) { awn = mergeGeometries(awns); setUvY(awn, len + sp.awn); }
  return { head, awn };
}
function broadleafGeo() {
  const pos = [], uv = [], idx = []; const seg = 6;
  for (let s = 0; s <= seg; s++) { const t = s / seg; const w = Math.sin(Math.PI * Math.min(1, t * 0.95 + 0.05)) * 0.32; const y = 0.18 * t - 0.12 * t * t; for (let k = 0; k < 3; k++) { pos.push(t, y + (k === 1 ? 0.03 : 0), (k - 1) * w); uv.push(t, k / 2); } if (s < seg) { const b = s * 3; idx.push(b, b + 3, b + 1, b + 1, b + 3, b + 4, b + 1, b + 4, b + 2, b + 2, b + 4, b + 5); } }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2)); g.setIndex(idx); g.computeVertexNormals(); return g;
}
// weed geometry: lobed rosette leaf (dandelion / sow-thistle type), flower head parts, wild-oat panicle
function lobedLeafGeo() {
  const pos = [], uv = [], idx = []; const seg = 14;
  for (let s = 0; s <= seg; s++) { const t = s / seg; const lobe = 0.5 + 0.5 * Math.abs(Math.sin(t * Math.PI * 4.5)); const w = Math.sin(Math.PI * Math.min(1, t * 0.92 + 0.08)) * 0.2 * (0.45 + 0.55 * lobe) * (1 - 0.3 * t); const y = 0.06 * t - 0.05 * t * t;
    for (let k = 0; k < 3; k++) { pos.push(t, y + (k === 1 ? 0.012 : 0), (k - 1) * w); uv.push(t, k / 2); } if (s < seg) { const b = s * 3; idx.push(b, b + 3, b + 1, b + 1, b + 3, b + 4, b + 1, b + 4, b + 2, b + 2, b + 4, b + 5); } }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2)); g.setIndex(idx); g.computeVertexNormals(); return g;
}
function rayGeo() { // daisy ray florets: a star-shaped disc facing up, unit radius
  const n = 14, pos = [0, 0, 0], uv = [0.5, 0], idx = [];
  for (let k = 0; k <= n * 2; k++) { const a = k / (n * 2) * TAU, r = k % 2 ? 1 : 0.62; pos.push(Math.cos(a) * r, -0.08 * r * r, Math.sin(a) * r); uv.push(0.5, r); if (k > 0) idx.push(0, k + 1, k); }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2)); g.setIndex(idx); g.computeVertexNormals(); return g;
}
function panicleGeo() { // wild oat: a nodding open panicle of pendulous spikelets on fine branches, unit height
  const r = S.mulberry32(91), parts = []; const m = new THREE.Matrix4(), q = new THREE.Quaternion();
  parts.push(new THREE.CylinderGeometry(0.0012, 0.0016, 1, 3, 1, true).translate(0, 0.5, 0));
  for (let i = 0; i < 11; i++) { const y = 0.25 + 0.72 * i / 10, a = i * 2.4, L = 0.12 * (1.1 - 0.6 * i / 10);
    const br = new THREE.CylinderGeometry(0.0007, 0.0007, L, 3, 1, true).translate(0, L / 2, 0); q.setFromEuler(new THREE.Euler(Math.cos(a) * 1.1, 0, Math.sin(a) * 1.1)); m.compose(new THREE.Vector3(0, y, 0), q, new THREE.Vector3(1, 1, 1)); parts.push(br.applyMatrix4(m));
    const tip = new THREE.Vector3(0, L, 0).applyQuaternion(q).add(new THREE.Vector3(0, y, 0)); const sp = spindle(4); sp.deleteAttribute('normal');
    m.compose(tip.add(new THREE.Vector3(0, -0.012, 0)), new THREE.Quaternion().setFromEuler(new THREE.Euler((r() - 0.5) * 0.5, 0, (r() - 0.5) * 0.5)), new THREE.Vector3(0.0045, 0.012, 0.0035)); parts.push(sp.applyMatrix4(m)); }
  for (const g of parts) { if (g.attributes.normal) g.deleteAttribute('normal'); }
  const g = mergeGeometries(parts.map(g => g.index ? g.toNonIndexed() : g)); g.computeVertexNormals(); return g;
}
const LEAF_VARIANTS = [[72, 55], [80, 70], [55, 115], [44, 170], [72, 62]];
const BASEGEO = {
  leaf: [LEAF_VARIANTS.map(([a, d]) => leafGeo(a, d, 6, 0.25)), LEAF_VARIANTS.map(([a, d]) => leafGeo(a, d, 3, 0.25))],
  stem: [new THREE.CylinderGeometry(1, 1, 1, 5, 1, true).translate(0, 0.5, 0), new THREE.CylinderGeometry(1, 1, 1, 3, 1, true).translate(0, 0.5, 0)],
  // flag-leaf sheath around the emerging ear: spindle-shaped and open (no flat end cap that reads as a disc from above)
  boot: [7, 4].map(seg => new THREE.LatheGeometry([[0.5, 0], [0.85, 0.18], [1, 0.4], [0.88, 0.66], [0.5, 0.88], [0.12, 1]].map(([x, y]) => new THREE.Vector2(x, y)), seg)),
  wleaf: broadleafGeo(), wgrass: leafGeo(70, 110, 6, 0.3), wspike: new THREE.CylinderGeometry(0.0022, 0.003, 1, 6, 1, false).translate(0, 0.5, 0),
  wlobe: lobedLeafGeo(), wray: rayGeo(), wdisk: new THREE.SphereGeometry(1, 8, 4, 0, TAU, 0, Math.PI / 2), wpan: panicleGeo(), wblade: leafGeo(40, 60, 5, 0.15)
};
const CROPGEO = {};
function headLow(crop) {
  const sp = crop.spike; const g = new THREE.CylinderGeometry(0.5, 0.5, 1, 6, 4, false);
  const p = g.attributes.position; for (let i = 0; i < p.count; i++) { const t = p.getY(i) + 0.5; const tap = crop.cls === 'wheat' ? 0.75 + 0.3 * Math.min(1, t * 1.4) - 0.5 * Math.max(0, t - 0.85) * 4 : 0.45 + 0.6 * Math.sin(Math.PI * Math.min(1, t * 1.02 + 0.05)); p.setXYZ(i, p.getX(i) * sp.w * tap, t * sp.len, p.getZ(i) * sp.th * tap); }
  g.computeVertexNormals(); return setUvY(g, sp.len);
}
function awnLow(crop) { const sp = crop.spike; const qs = []; const m = new THREE.Matrix4(); for (let k = 0; k < 4; k++) { const a = k / 4 * Math.PI; const q = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), a).multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), (k % 2 ? 1 : -1) * sp.awnSpread * 0.4)); m.compose(new THREE.Vector3(0, sp.len * 0.35, 0), q, new THREE.Vector3(1, sp.awn + sp.len * 0.6, 1)); qs.push(quad(sp.w * 0.9).applyMatrix4(m)); } return setUvY(mergeGeometries(qs), sp.len + sp.awn); }
function resetEarGeometry() { // after switching the ear model: drop cached head geometry and the plots' head/awn meshes
  for (const k in CROPGEO) delete CROPGEO[k]; for (const k in ENVGEO) delete ENVGEO[k];
  for (const p of plots) for (const part of ['head', 'awn']) { const e = p.mesh[part]; if (!e) continue; p.group.remove(e.im0); e.im1 && p.group.remove(e.im1); e.im0.dispose(); e.im1 && e.im1.dispose(); delete p.mesh[part]; }
  markAllDirty();
}
function cropGeo(key) { if (!CROPGEO[key]) { const c = S.CROPS[key]; const g0 = headGeos(c, 17, false); CROPGEO[key] = { head: [g0.head, headLow(c)], awn: g0.awn, awnL: g0.awn ? awnLow(c) : null }; } return CROPGEO[key]; }
// Label geometry: a smooth closed hull around the rendered spikelets (per-height extents of the real head mesh,
// smoothed along the ear, superellipse cross-section). Rendering this in the mask pass gives the compact ear outline
// an annotator would draw instead of the saw-tooth of individual spikelets and the gaps between them.
const ENVGEO = {};
function earEnvelope(key) {
  if (ENVGEO[key]) return ENVGEO[key];
  const c = S.CROPS[key], sp = c.spike, len = sp.len, src = cropGeo(key).head[0].attributes.position;
  const NB = 24, lo = new Float32Array(NB * 2).fill(1), hi = new Float32Array(NB * 2).fill(-1), seen = new Uint8Array(NB);
  for (let i = 0; i < src.count; i++) {
    const x = src.getX(i), y = src.getY(i), z = src.getZ(i); if (Math.hypot(x, z) < 0.0013) continue; // rachis
    const b = clamp(Math.floor(y / len * NB), 0, NB - 1); seen[b] = 1;
    lo[b * 2] = Math.min(lo[b * 2], x); hi[b * 2] = Math.max(hi[b * 2], x); lo[b * 2 + 1] = Math.min(lo[b * 2 + 1], z); hi[b * 2 + 1] = Math.max(hi[b * 2 + 1], z);
  }
  let y0 = 0, y1 = len; { let a = 0; while (a < NB && !seen[a]) a++; let z = NB - 1; while (z > 0 && !seen[z]) z--; y0 = a / NB * len; y1 = (z + 1) / NB * len; }
  for (let b = 0; b < NB; b++) if (!seen[b]) { lo[b * 2] = lo[b * 2 + 1] = 0; hi[b * 2] = hi[b * 2 + 1] = 0; }
  const sm = (arr) => { const o = arr.slice(); for (let b = 0; b < NB; b++) for (let k = 0; k < 2; k++) { let s = 0, n = 0; for (let d = -1; d <= 1; d++) { const q = b + d; if (q >= 0 && q < NB && seen[q]) { s += arr[q * 2 + k]; n++; } } if (n) o[b * 2 + k] = s / n; } return o; };
  const L = sm(lo), H = sm(hi); const RAD = 16, RINGS = NB + 1, pos = [], uv = [], idx = [], pe = 3.0; // superellipse exponent
  const ext = (t, k, arr) => { const f = clamp(t * NB - 0.5, 0, NB - 1); const a = Math.floor(f), b = Math.min(NB - 1, a + 1); return lerp(arr[a * 2 + k], arr[b * 2 + k], f - a); };
  for (let r = 0; r < RINGS; r++) {
    const t = r / (RINGS - 1), y = lerp(y0, y1, t), tb = y / len; const pinch = Math.pow(Math.sin(Math.PI * clamp(t, 0, 1)), 0.35);
    const cx = (ext(tb, 0, L) + ext(tb, 0, H)) / 2, cz = (ext(tb, 1, L) + ext(tb, 1, H)) / 2;
    const ax = Math.max(0.0006, (ext(tb, 0, H) - ext(tb, 0, L)) / 2) * pinch, az = Math.max(0.0006, (ext(tb, 1, H) - ext(tb, 1, L)) / 2) * pinch;
    for (let k = 0; k < RAD; k++) { const a = k / RAD * TAU, ca = Math.cos(a), sa = Math.sin(a); pos.push(cx + ax * Math.sign(ca) * Math.pow(Math.abs(ca), 2 / pe), y, cz + az * Math.sign(sa) * Math.pow(Math.abs(sa), 2 / pe)); uv.push(k / RAD, tb); }
  }
  for (let r = 0; r < RINGS - 1; r++) for (let k = 0; k < RAD; k++) { const a = r * RAD + k, b = r * RAD + (k + 1) % RAD; idx.push(a, b, a + RAD, b, b + RAD, a + RAD); }
  const nV = pos.length / 3; pos.push(0, y0, 0, 0, y1, 0); uv.push(0.5, 0, 0.5, 1);
  for (let k = 0; k < RAD; k++) { idx.push(nV, (k + 1) % RAD, k); const t0 = (RINGS - 1) * RAD; idx.push(nV + 1, t0 + k, t0 + (k + 1) % RAD); }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2)); g.setIndex(idx);
  return (ENVGEO[key] = g);
}
const PARTS = ['leaf0', 'leaf1', 'leaf2', 'leaf3', 'leaf4', 'stem', 'boot', 'head', 'awn', 'wleaf', 'wgrass', 'wspike', 'wlobe', 'wray', 'wdisk', 'wpan', 'wblade'];
function partSpec(part, cropKey) {
  const cg = cropGeo(cropKey);
  if (part.startsWith('leaf')) { const k = +part[4]; return { g0: BASEGEO.leaf[0][k], g1: k === 3 ? null : BASEGEO.leaf[1][k], mat: MAT.leaf, role: 'occ', cast: true }; }
  switch (part) {
    case 'stem': return { g0: BASEGEO.stem[0], g1: BASEGEO.stem[1], mat: MAT.stem, role: 'occ', cast: true };
    case 'boot': return { g0: BASEGEO.boot[0], g1: BASEGEO.boot[1], mat: MAT.stem, role: 'occ', cast: true };
    case 'head': return { g0: cg.head[0], g1: cg.head[1], mat: MAT.head, role: 'head', cast: true };
    case 'awn': return cg.awn ? { g0: cg.awn, g1: S.CROPS[cropKey].spike.awn >= 0.05 ? cg.awnL : null, mat: MAT.awn, role: 'awn', cast: false } : null;
    case 'wleaf': return { g0: BASEGEO.wleaf, g1: BASEGEO.wleaf, mat: MAT.leaf, role: 'occ', cast: true };
    case 'wgrass': return { g0: BASEGEO.wgrass, g1: BASEGEO.wgrass, mat: MAT.leaf, role: 'occ', cast: false };
    case 'wspike': return { g0: BASEGEO.wspike, g1: BASEGEO.wspike, mat: MAT.stem, role: 'occ', cast: false };
    case 'wlobe': return { g0: BASEGEO.wlobe, g1: BASEGEO.wlobe, mat: MAT.leaf, role: 'occ', cast: false };
    case 'wblade': return { g0: BASEGEO.wblade, g1: BASEGEO.wblade, mat: MAT.leaf, role: 'occ', cast: false };
    case 'wray': return { g0: BASEGEO.wray, g1: BASEGEO.wray, mat: MAT.stem, role: 'occ', cast: false };
    case 'wdisk': return { g0: BASEGEO.wdisk, g1: BASEGEO.wdisk, mat: MAT.stem, role: 'occ', cast: false };
    case 'wpan': return { g0: BASEGEO.wpan, g1: BASEGEO.wpan, mat: MAT.stem, role: 'occ', cast: true };
  }
}
function shareGeo(base, info) { const g = new THREE.BufferGeometry(); g.index = base.index; for (const k in base.attributes) g.setAttribute(k, base.attributes[k]); g.setAttribute('aInfo', info); g.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 1e4); return g; }

// ================================================================ scratch buffers (shared, growable)
const SCR = {};
for (const p of PARTS) SCR[p] = { m: new Float32Array(16 * 1024), c: new Float32Array(3 * 1024), i: new Float32Array(4 * 1024), d: new Float32Array(3 * 1024), n: 0, cap: 1024 };
function grow(s, n) { if (n <= s.cap) return; let c = s.cap; while (c < n) c = Math.ceil(c * 1.6); const nm = new Float32Array(16 * c); nm.set(s.m); s.m = nm; const nc = new Float32Array(3 * c); nc.set(s.c); s.c = nc; const ni = new Float32Array(4 * c); ni.set(s.i); s.i = ni; const nd = new Float32Array(3 * c); nd.set(s.d); s.d = nd; s.cap = c; }

// ================================================================ environment
const sky = new Sky(); sky.scale.setScalar(5000); scene.add(sky);
const sunDir = new THREE.Vector3();
const sun = new THREE.DirectionalLight(0xffffff, 3); sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048); sun.shadow.bias = -0.0004; sun.shadow.normalBias = 0.015; scene.add(sun); scene.add(sun.target);
const hemi = new THREE.HemisphereLight(0xbfd4ff, 0x3c4636, 0.8); scene.add(hemi);
scene.fog = new THREE.FogExp2(0xc8d2dc, 0.0022);
const cloudMat = new THREE.ShaderMaterial({
  side: THREE.BackSide, transparent: true, depthWrite: false, fog: false,
  uniforms: { uTime: U.uTime, uCover: { value: 0.3 }, uSun: { value: new THREE.Vector3(0, 1, 0) }, uLight: { value: 1 }, uWindDir: U.uWindDir },
  vertexShader: `varying vec3 vDir; void main(){ vDir = normalize(position); gl_Position = projectionMatrix*modelViewMatrix*vec4(position,1.0); }`,
  fragmentShader: GLSL_NOISE + `
    uniform float uTime, uCover, uLight; uniform vec3 uSun; uniform vec2 uWindDir; varying vec3 vDir;
    float fbm(vec2 p){ float s=0.0,a=0.5; for(int i=0;i<5;i++){ s+=a*vn(p); p*=2.03; a*=0.5;} return s; }
    void main(){
      if (vDir.y < 0.0) discard;
      vec2 p = vDir.xz/(vDir.y+0.08)*1.2 + uWindDir*uTime*0.004;
      float d = fbm(p*1.4);
      float c = smoothstep(1.0-uCover*1.05-0.12, 1.0-uCover*1.05+0.25, d) * smoothstep(0.0, 0.12, vDir.y);
      float lit = 0.55 + 0.45*pow(max(dot(vDir,uSun),0.0), 4.0);
      vec3 col = mix(vec3(0.97), vec3(0.62,0.65,0.70), smoothstep(0.4,1.0,d)*uCover) * lit * uLight;
      gl_FragColor = vec4(col, c*0.96);
      #include <colorspace_fragment>
    }` });
const clouds = new THREE.Mesh(new THREE.SphereGeometry(3000, 16, 8), cloudMat); clouds.visible = false; // cloud cover still drives lighting; dome not drawn

// ---- realistic, tileable procedural soil (colour + height), 2.5 m per tile
function phash(i, j, p, s) { return hash2(((i % p) + p) % p, ((j % p) + p) % p, s); }
function pnoise(x, y, p, s) { const i = Math.floor(x), j = Math.floor(y), fx = x - i, fy = y - j; const u = fx * fx * (3 - 2 * fx), v = fy * fy * (3 - 2 * fy); return lerp(lerp(phash(i, j, p, s), phash(i + 1, j, p, s), u), lerp(phash(i, j + 1, p, s), phash(i + 1, j + 1, p, s), u), v); }
function pfbm(x, y, p, s, oct = 4) { let a = 0.5, t = 0, n = 0; for (let k = 0; k < oct; k++) { t += a * pnoise(x, y, p, s + k * 17); n += a; x *= 2; y *= 2; p *= 2; a *= 0.5; } return t / n; }
function worley(x, y, p, s) { // returns [F1, F2, cell hash]
  const i = Math.floor(x), j = Math.floor(y); let f1 = 9, f2 = 9, h = 0;
  for (let dj = -1; dj <= 1; dj++) for (let di = -1; di <= 1; di++) { const ci = i + di, cj = j + dj; const px = ci + phash(ci, cj, p, s), py = cj + phash(ci, cj, p, s + 1); const d = Math.hypot(x - px, y - py); if (d < f1) { f2 = f1; f1 = d; h = phash(ci, cj, p, s + 2); } else if (d < f2) f2 = d; }
  return [f1, f2, h];
}
const SOIL_CACHE = new Map();
function soilTextures(soilKey, dry) {
  const key = soilKey + (dry ? 'd' : 'w'); if (SOIL_CACHE.has(key)) return SOIL_CACHE.get(key);
  const N = 1024, base = S.SOILS[soilKey].colour; const sandy = soilKey === 'sand' ? 1 : 0, clay = soilKey === 'clay' ? 1 : 0;
  const col = document.createElement('canvas'), hc = document.createElement('canvas'); col.width = col.height = hc.width = hc.height = N;
  const cg = col.getContext('2d'), hg = hc.getContext('2d'); const ci = cg.createImageData(N, N), hi = hg.createImageData(N, N);
  const r = S.mulberry32(77 + (dry ? 1 : 0));
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const u = x / N, v = y / N;
    const big = pfbm(u * 4, v * 4, 4, 11, 3);                      // ~60 cm patches
    const wu = u + (pfbm(u * 6, v * 6, 6, 51, 2) - 0.5) * 0.035, wv = v + (pfbm(u * 6, v * 6, 6, 57, 2) - 0.5) * 0.035;
    const [c1, c2, ch] = worley(wu * 70, wv * 70, 70, 23);            // clods ~3.5 cm
    const [k1, , kh] = worley(u * 260, v * 260, 260, 31);           // crumbs ~1 cm
    const fine = pfbm(u * 300, v * 300, 300, 41, 2);
    const clodR = 0.35 + 0.45 * ch, clodOn = ch > (sandy ? 0.8 : 0.5) ? 1 : 0.15;
    const clodH = clodOn * Math.max(0, 1 - c1 / clodR) ** 0.6;
    const crumbH = Math.max(0, 1 - k1 / (0.45 + 0.3 * kh)) ** 0.8 * (kh > 0.25 ? 1 : 0.3);
    let h = 0.18 + 0.42 * clodH + 0.25 * crumbH + 0.15 * fine + 0.12 * big;
    // dry shrink cracks along clod borders (more in clay)
    const crack = dry ? (1 - sstep(0.0, 0.035 + 0.03 * clay, c2 - c1)) * (0.4 + 0.6 * clay) * (big > 0.45 ? 1 : 0.4) : 0;
    h -= 0.45 * crack;
    // colour: crevices dark & moist, aggregate tops lighter and drier
    let k = 0.62 + 0.62 * h + (big - 0.5) * 0.28 + (fine - 0.5) * 0.12;
    let cr = base[0] * k, cgc = base[1] * k, cb = base[2] * k;
    if (dry) { const g_ = (cr + cgc + cb) / 3; cr = lerp(cr, g_ * 1.05, 0.18) * 1.12; cgc = lerp(cgc, g_, 0.18) * 1.12; cb = lerp(cb, g_ * 0.95, 0.18) * 1.1; }
    const grain = hash2(x, y, 5); // mineral glints / organic specks
    if (grain > 0.985) { cr += 38; cgc += 34; cb += 28; } else if (grain < 0.02) { cr *= 0.6; cgc *= 0.6; cb *= 0.62; }
    if (sandy && grain > 0.93) { cr += 20; cgc += 16; cb += 10; }
    const i = (y * N + x) * 4;
    ci.data[i] = clamp(cr, 0, 255); ci.data[i + 1] = clamp(cgc, 0, 255); ci.data[i + 2] = clamp(cb, 0, 255); ci.data[i + 3] = 255;
    const hv = clamp(h, 0, 1) * 255; hi.data[i] = hi.data[i + 1] = hi.data[i + 2] = hv; hi.data[i + 3] = 255;
  }
  cg.putImageData(ci, 0, 0); hg.putImageData(hi, 0, 0);
  // stones (with matching height) and a few weathered residue fragments, wrapped at tile edges
  const wrapDraw = (fn) => { for (const ox of [-N, 0, N]) for (const oy of [-N, 0, N]) fn(ox, oy); };
  for (let s = 0; s < 160; s++) {
    const x = r() * N, y = r() * N, rx = 1.5 + r() * r() * 9, ry = rx * (0.6 + 0.4 * r()), rot = r() * 3, g = 95 + r() * 90, warm = r() * 18;
    wrapDraw((ox, oy) => {
      cg.save(); cg.translate(x + ox, y + oy); cg.rotate(rot); const grd = cg.createRadialGradient(-rx * 0.3, -ry * 0.3, 0, 0, 0, rx); grd.addColorStop(0, `rgb(${g + 30 + warm},${g + 26},${g + 20})`); grd.addColorStop(1, `rgb(${g * 0.7 + warm},${g * 0.68},${g * 0.64})`); cg.fillStyle = grd; cg.beginPath(); cg.ellipse(0, 0, rx, ry, 0, 0, TAU); cg.fill(); cg.restore();
      hg.save(); hg.translate(x + ox, y + oy); hg.rotate(rot); const hgd = hg.createRadialGradient(0, 0, 0, 0, 0, rx); hgd.addColorStop(0, '#fff'); hgd.addColorStop(1, '#999'); hg.fillStyle = hgd; hg.beginPath(); hg.ellipse(0, 0, rx, ry, 0, 0, TAU); hg.fill(); hg.restore();
    });
  }
  for (let s = 0; s < 70; s++) { const x = r() * N, y = r() * N, L = 8 + r() * 26, rot = r() * TAU, w = 0.8 + r() * 1.2, v = 120 + r() * 60, al = 0.25 + r() * 0.35; wrapDraw((ox, oy) => { cg.save(); cg.translate(x + ox, y + oy); cg.rotate(rot); cg.fillStyle = `rgba(${v + 30},${v + 15},${v - 20},${al})`; cg.fillRect(0, 0, L, w); cg.restore(); }); }
  const mk = (c, srgb) => { const t = new THREE.CanvasTexture(c); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.anisotropy = 8; if (srgb) t.colorSpace = THREE.SRGBColorSpace; return t; };
  const out = { map: mk(col, true), bump: mk(hc, false) }; SOIL_CACHE.set(key, out); return out;
}
const groundMat = new THREE.MeshStandardMaterial({ roughness: 0.97, metalness: 0 });
groundMat.onBeforeCompile = (sh) => {
  sh.vertexShader = sh.vertexShader.replace('#include <common>', '#include <common>\nvarying vec3 vGW;').replace('#include <worldpos_vertex>', '#include <worldpos_vertex>\nvGW = (modelMatrix * vec4(transformed, 1.0)).xyz;');
  sh.fragmentShader = sh.fragmentShader.replace('#include <common>', '#include <common>\nvarying vec3 vGW;' + GLSL_NOISE)
    .replace('#include <map_fragment>', `#include <map_fragment>
    { // break up tiling: second rotated sample + large-scale moisture / organic-matter variation
      vec2 q = mat2(0.8, -0.6, 0.6, 0.8) * vGW.xz / 7.3 + 0.37;
      vec3 t2 = texture2D(map, q).rgb;
      float l1 = dot(diffuseColor.rgb, vec3(0.333)), l2 = dot(t2, vec3(0.333));
      diffuseColor.rgb *= mix(1.0, l2 / max(l1, 0.02), 0.22);
      float m = vn(vGW.xz * 0.11) * 0.6 + vn(vGW.xz * 0.37 + 4.0) * 0.4;
      diffuseColor.rgb *= 0.8 + 0.38 * m;
      diffuseColor.rgb = mix(diffuseColor.rgb, diffuseColor.rgb * vec3(0.92, 0.95, 1.0), smoothstep(0.55, 0.8, vn(vGW.xz * 0.05 + 9.0)));
      // soil under a closed canopy gets little sky light (see CANOPY_AO)
      vec2 cu = (vGW.xz - uCovRect.xy) / uCovRect.zw;
      float cov = (cu.x > 0.0 && cu.y > 0.0 && cu.x < 1.0 && cu.y < 1.0) ? texture2D(uCovTex, cu).r : 0.0;
      diffuseColor.rgb *= mix(vec3(1.0), uGroundAO * vec3(0.78, 1.0, 0.8), cov); // shaded, green-lit soil under the stand
      // moss / algae crusts on compacted, moist path soil (patchy, dark olive)
      float mo = smoothstep(0.52, 0.72, vn(vGW.xz * 2.3 + 3.0) * 0.65 + vn(vGW.xz * 9.0) * 0.35) * uMoss * (1.0 - 0.7 * cov);
      diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.16, 0.2, 0.07) * (0.7 + 0.6 * vn(vGW.xz * 40.0)), mo * 0.75);
    }`);
  sh.fragmentShader = sh.fragmentShader.replace('#include <common>', '#include <common>\nuniform sampler2D uCovTex; uniform vec4 uCovRect; uniform float uGroundAO, uMoss;');
  Object.assign(sh.uniforms, GCOV.u);
};
// canopy cover of every plot, painted in world space for the ground shader
const GCOV = (() => { const c = document.createElement('canvas'); c.width = c.height = 256; const t = new THREE.CanvasTexture(c); t.minFilter = t.magFilter = THREE.LinearFilter; t.generateMipmaps = false;
  return { c, t, u: { uCovTex: { value: t }, uCovRect: { value: new THREE.Vector4(-1, -1, 2, 2) }, uGroundAO: { value: 1 }, uMoss: { value: 0 } } }; })();
const canopyCover = (b) => b == null ? 0 : sstep(21, 45, b) * (1 - 0.45 * sstep(84, 95, b));
// Light extinction in the stand: uCanH follows the plots in view (or the given plot), uCanAO the stand's cover.
function updateCanopyLight(focus) {
  const list = focus ? [focus] : plots; let hs = 0, cs = 0, n = 0;
  for (const p of list) { const d = plotDay(p); if (!d || d.bbch < 10) continue; hs += d.height; cs += canopyCover(d.bbch); n++; }
  const cov = n ? cs / n : 0; U.uCanH.value = n ? Math.max(0.05, hs / n) : 0.5; U.uCanAO.value = lerp(1, view.canopyAO, cov);
  GCOV.u.uGroundAO.value = view.groundAO; GCOV.u.uMoss.value = view.moss;
  const fw = fieldW() + 2, fd = fieldD() + 2; GCOV.u.uCovRect.value.set(-fw / 2, -fd / 2, fw, fd);
  const g = GCOV.c.getContext('2d'); const W = GCOV.c.width, H = GCOV.c.height; g.filter = 'none'; g.fillStyle = '#000'; g.fillRect(0, 0, W, H);
  g.filter = `blur(${Math.max(1, Math.round(0.06 / fw * W))}px)`;
  for (const p of plots) { const d = plotDay(p); const c = canopyCover(d ? d.bbch : null); if (c <= 0) continue; const v = Math.round(255 * c);
    g.fillStyle = `rgb(${v},${v},${v})`; g.fillRect((p.cx - p.Lx / 2 + fw / 2) / fw * W, (p.cz - p.Lz / 2 + fd / 2) / fd * H, p.Lx / fw * W, p.Lz / fd * H); }
  g.filter = 'none'; GCOV.t.needsUpdate = true;
}
const ground = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), groundMat); ground.rotation.x = -Math.PI / 2; ground.receiveShadow = true; scene.add(ground);
let soilTexKey = '';
function updateSoilTexture(dry) { const d = dry > 0.45; const key = gcfg.soil + (d ? 'd' : 'w'); if (key === soilTexKey) return; soilTexKey = key; const t = soilTextures(gcfg.soil, d); groundMat.map = t.map; groundMat.bumpMap = t.bump; groundMat.bumpScale = 2.2; groundMat.needsUpdate = true; fitGroundUV(); }
function fitGroundUV() { const sx = ground.scale.x / 2.5, sz = ground.scale.y / 2.5; for (const tx of [groundMat.map, groundMat.bumpMap]) if (tx) tx.repeat.set(sx, sz); }
// (no tree line / background scenery: the trial is the only thing rendered)
const RAIN_N = 7000; const rainGeo = new THREE.BufferGeometry(); const rainPos = new Float32Array(RAIN_N * 6); { const rr = S.mulberry32(3); for (let i = 0; i < RAIN_N; i++) { const x = (rr() - 0.5) * 40, y = rr() * 20, z = (rr() - 0.5) * 40; rainPos.set([x, y, z, x + 0.02, y + 0.35, z], i * 6); } }
rainGeo.setAttribute('position', new THREE.BufferAttribute(rainPos, 3));
const rain = new THREE.LineSegments(rainGeo, new THREE.LineBasicMaterial({ color: 0xaab4c0, transparent: true, opacity: 0.35 })); rain.frustumCulled = false; scene.add(rain);

// ================================================================ drone pad + drone model
const pad = (() => {
  const g = new THREE.Group(); const c = document.createElement('canvas'); c.width = c.height = 512; const x = c.getContext('2d');
  x.fillStyle = '#2b2d2f'; x.fillRect(0, 0, 512, 512); x.strokeStyle = '#f2c230'; x.lineWidth = 26; x.beginPath(); x.arc(256, 256, 200, 0, TAU); x.stroke();
  x.fillStyle = '#f4f1e8'; x.font = 'bold 260px Inter, Arial, sans-serif'; x.textAlign = 'center'; x.textBaseline = 'middle'; x.fillText('H', 256, 270);
  x.fillStyle = '#f2c230'; for (let i = 0; i < 4; i++) { x.save(); x.translate(256, 256); x.rotate(i * Math.PI / 2); x.fillRect(-14, -250, 28, 40); x.restore(); }
  const tex = new THREE.CanvasTexture(c); tex.colorSpace = THREE.SRGBColorSpace; tex.anisotropy = 8;
  const top = new THREE.Mesh(new THREE.BoxGeometry(1.6, 0.04, 1.6), [new THREE.MeshStandardMaterial({ color: 0x222426 }), new THREE.MeshStandardMaterial({ color: 0x222426 }), new THREE.MeshStandardMaterial({ map: tex, roughness: 0.8 }), new THREE.MeshStandardMaterial({ color: 0x222426 }), new THREE.MeshStandardMaterial({ color: 0x222426 }), new THREE.MeshStandardMaterial({ color: 0x222426 })]);
  top.position.y = 0.02; top.receiveShadow = true; g.add(top);
  const caseM = new THREE.MeshStandardMaterial({ color: 0x3d4246, roughness: 0.6 }); const box = new THREE.Mesh(new THREE.BoxGeometry(0.5, 0.35, 0.35), caseM); box.position.set(1.15, 0.175, 0.4); box.castShadow = true; g.add(box);
  const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.02, 0.02, 1.6, 6), new THREE.MeshStandardMaterial({ color: 0x888888 })); pole.position.set(1.15, 0.8, -0.6); g.add(pole);
  const sock = new THREE.Mesh(new THREE.ConeGeometry(0.09, 0.45, 10, 1, true).rotateZ(Math.PI / 2), new THREE.MeshStandardMaterial({ color: 0xff6a1a, side: THREE.DoubleSide })); sock.position.set(1.15 + 0.24, 1.52, -0.6); g.add(sock); g.userData.sock = sock;
  scene.add(g); return g;
})();
const drone = (() => {
  const g = new THREE.Group(); const body = new THREE.Group(); g.add(body);
  const grey = new THREE.MeshStandardMaterial({ color: 0x55595d, roughness: 0.45, metalness: 0.2 }), dark = new THREE.MeshStandardMaterial({ color: 0x202224, roughness: 0.6 }), acc = new THREE.MeshStandardMaterial({ color: 0xf2c230, roughness: 0.4 });
  const hull = new THREE.Mesh(new THREE.BoxGeometry(0.2, 0.07, 0.11), grey); body.add(hull);
  const top = new THREE.Mesh(new THREE.SphereGeometry(0.06, 16, 8, 0, TAU, 0, Math.PI / 2), grey); top.scale.set(1.5, 0.6, 1); top.position.y = 0.03; body.add(top);
  const rotors = [];
  for (const [sx, sz] of [[1, 1], [1, -1], [-1, 1], [-1, -1]]) {
    const arm = new THREE.Mesh(new THREE.BoxGeometry(0.17, 0.018, 0.022), dark); arm.position.set(sx * 0.1, 0.005, sz * 0.085); arm.rotation.y = -sx * sz * 0.65; body.add(arm);
    const mot = new THREE.Mesh(new THREE.CylinderGeometry(0.016, 0.016, 0.03, 10), dark); mot.position.set(sx * 0.17, 0.02, sz * 0.14); body.add(mot);
    const rot = new THREE.Group(); rot.position.set(sx * 0.17, 0.04, sz * 0.14); body.add(rot);
    const blade = new THREE.Mesh(new THREE.BoxGeometry(0.2, 0.003, 0.018), dark); rot.add(blade); const b2 = blade.clone(); b2.rotation.y = Math.PI / 2; rot.add(b2);
    const disc = new THREE.Mesh(new THREE.CircleGeometry(0.1, 24).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial({ color: 0x222222, transparent: true, opacity: 0.0, depthWrite: false })); rot.add(disc); rot.userData.disc = disc;
    rotors.push(rot);
    const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.005, 0.005, 0.07, 5), dark); leg.position.set(sx * 0.07, -0.06, sz * 0.05); body.add(leg);
  }
  const led = new THREE.Mesh(new THREE.SphereGeometry(0.008, 8, 6), new THREE.MeshBasicMaterial({ color: 0x33ff66 })); led.position.set(-0.1, 0, 0); body.add(led);
  const gimbal = new THREE.Group(); gimbal.position.set(0.1, -0.045, 0); body.add(gimbal);
  const camBox = new THREE.Mesh(new THREE.BoxGeometry(0.04, 0.035, 0.045), dark); gimbal.add(camBox);
  const lens = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.012, 0.01, 12).rotateZ(Math.PI / 2), acc); lens.position.x = 0.024; gimbal.add(lens);
  g.traverse(o => { if (o.isMesh) o.castShadow = true; });
  scene.add(g); return { g, body, rotors, gimbal, led };
})();
const dcam = new THREE.PerspectiveCamera(57, 4 / 3, 0.02, 6000);
const D = { pos: new THREE.Vector3(), vel: new THREE.Vector3(), yaw: 0, mode: 'landed', spin: 0, battery: 100, target: null, hoverT: 0, abort: false, flightT: 0, log: [] };
const padPos = new THREE.Vector3();
function placePad() { const fw = fieldW(); padPos.set(-fw / 2 - 3.2, 0, 0); pad.position.copy(padPos); if (D.mode === 'landed') { D.pos.set(padPos.x, 0.11, padPos.z); D.vel.set(0, 0, 0); } }

// mission path display + footprint
const pathLine = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0xf2c230, transparent: true, opacity: 0.9, depthTest: false })); pathLine.renderOrder = 10; pathLine.frustumCulled = false; scene.add(pathLine);
const wpPts = new THREE.Points(new THREE.BufferGeometry(), new THREE.PointsMaterial({ color: 0xffffff, size: 6, sizeAttenuation: false, depthTest: false })); wpPts.renderOrder = 11; wpPts.frustumCulled = false; scene.add(wpPts);
const footLine = new THREE.LineLoop(new THREE.BufferGeometry().setAttribute('position', new THREE.BufferAttribute(new Float32Array(12), 3)), new THREE.LineBasicMaterial({ color: 0x7fe0ff, depthTest: false, transparent: true, opacity: 0.85 })); footLine.renderOrder = 12; footLine.frustumCulled = false; scene.add(footLine);
const OVERLAYS = [pathLine, wpPts, footLine];

// ================================================================ field / plots
const fieldGroup = new THREE.Group(); scene.add(fieldGroup);
const fieldW = () => view.cols * view.plotX + (view.cols - 1) * view.pathX;
const fieldD = () => view.rows * view.plotZ + (view.rows - 1) * view.pathZ;
const N_SPLIT = { tiller: 0.25, gs31: 0.5, flag: 0.25 };
function nOver(total, soil = 45) { return { soil, sowing: 0, tiller: Math.round(total * N_SPLIT.tiller), gs31: Math.round(total * N_SPLIT.gs31), flag: Math.round(total * N_SPLIT.flag) }; }
const FUNG = [{ t0: false, t1: false, t2: false, t3: false }, { t0: false, t1: false, t2: true, t3: false }, { t0: false, t1: true, t2: true, t3: false }, { t0: true, t1: true, t2: true, t3: true }];
function designTrial() {
  const n = view.rows * view.cols, r = S.mulberry32(view.designSeed * 7 + 3); const out = [];
  if (view.design === 'diverse') {
    const crops = []; for (let i = 0; i < n; i++) crops.push(CROP_KEYS[i % CROP_KEYS.length]);
    for (let i = n - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [crops[i], crops[j]] = [crops[j], crops[i]]; }
    for (let i = 0; i < n; i++) {
      const crop = crops[i]; const c = S.CROPS[crop]; const nScale = c.Ntot / 250;
      const Nt = Math.round([0, 60, 120, 180, 240][Math.floor(r() * 5)] * nScale / 10) * 10;
      out.push({ crop, seedRate: Math.round(c.seedRate * [0.6, 0.85, 1, 1.2, 1.45][Math.floor(r() * 5)] / 10) * 10, sowDOYshift: Math.round((r() - 0.4) * 24),
        variety: { height: +(0.85 + r() * 0.3).toFixed(2), resistance: +(0.15 + r() * 0.75).toFixed(2), lodging: +(0.2 + r() * 0.7).toFixed(2), earliness: Math.round((r() - 0.5) * 4) / 2 },
        N: nOver(Nt, 30 + Math.round(r() * 40)), fung: Object.assign({}, FUNG[Math.floor(r() * 4)]), herb: { autumn: r() < 0.8, spring: r() < 0.3 }, weedSeedbank: Math.round(40 + r() * 220),
        insecticide: r() < 0.5, pgr: { gs31: r() < 0.6, gs37: r() < 0.25 }, irrigation: { mode: r() < 0.25 ? 'auto' : 'none', trigger: 0.55, amount: 25, from: 30, to: 85 }, tawMul: +(0.8 + r() * 0.4).toFixed(2), initMoist: +(r() * 0.4).toFixed(2) });
    }
  } else if (view.design === 'matched') {
    // all plots = the crop of the user's images; treatments randomised around the matched condition so the model sees natural variation
    const crop = view.matchCrop; const c = S.CROPS[crop]; const nScale = c.Ntot / 250; const spread = view.matchSpread;
    for (let i = 0; i < n; i++) {
      const Nt = Math.round([90, 140, 180, 220, 160][Math.floor(r() * 5)] * nScale / 10) * 10;
      // deliberately messy, like real plots: uneven stands (gaps, bare soil), weedy plots with grass and broadleaf weeds,
      // varieties that lodge, so heads cross and overlap
      out.push({ crop, seedRate: Math.round(c.seedRate * (0.65 + r() * 0.7) / 10) * 10, sowDOYshift: Math.round((r() - 0.5) * 2 * spread),
        variety: { height: +(0.85 + r() * 0.3).toFixed(2), resistance: +(0.3 + r() * 0.6).toFixed(2), lodging: +(0.3 + r() * 0.7).toFixed(2), earliness: Math.round((r() - 0.5) * 2) / 2 },
        N: nOver(Nt, 30 + Math.round(r() * 40)), fung: Object.assign({}, FUNG[1 + Math.floor(r() * 3)]), herb: { autumn: r() < 0.45, spring: r() < 0.15 }, weedSeedbank: Math.round(60 + r() * 340),
        insecticide: r() < 0.6, pgr: { gs31: r() < 0.6, gs37: r() < 0.2 }, irrigation: { mode: 'none', trigger: 0.55, amount: 25, from: 30, to: 85 }, tawMul: +(0.85 + r() * 0.3).toFixed(2), initMoist: +(r() * 0.3).toFixed(2) });
    }
  } else {
    const crop = view.design; const c = S.CROPS[crop];
    for (let i = 0; i < n; i++) { const Nt = [0, 60, 120, 180, 240][i % 5] * c.Ntot / 250; out.push({ crop, seedRate: c.seedRate, sowDOYshift: 0, variety: { height: 1, resistance: 0.5, lodging: 0.5, earliness: 0 }, N: nOver(Math.round(Nt / 10) * 10), fung: Object.assign({}, FUNG[Math.floor(i / 5) % 4]), herb: { autumn: true, spring: false }, weedSeedbank: 120, insecticide: true, pgr: { gs31: true, gs37: false }, irrigation: { mode: 'none', trigger: 0.55, amount: 25, from: 30, to: 85 }, tawMul: +(0.9 + r() * 0.2).toFixed(2), initMoist: 0.15 }); }
  }
  return out;
}
function Ntotal(o) { return (o.N.sowing || 0) + o.N.tiller + o.N.gs31 + o.N.flag; }
function fungCode(f) { return (f.t0 ? 1 : 0) + (f.t1 ? 1 : 0) + (f.t2 ? 1 : 0) + (f.t3 ? 1 : 0); }
function plotLabel(p) { const o = p.over; return `${SHORT[o.crop]} · N${Ntotal(o)} · F${fungCode(o.fung)}${o.irrigation.mode === 'auto' ? ' · irr' : ''}`; }

function makeSign(text) {
  const c = document.createElement('canvas'); c.width = 128; c.height = 64; const g = c.getContext('2d'); g.fillStyle = '#f4f1e8'; g.fillRect(0, 0, 128, 64); g.fillStyle = '#1b1610'; g.font = 'bold 40px Inter, Arial, sans-serif'; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(text, 64, 34);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace;
  const grp = new THREE.Group(); const board = new THREE.Mesh(new THREE.PlaneGeometry(0.16, 0.08), new THREE.MeshStandardMaterial({ map: t, side: THREE.DoubleSide })); board.position.y = 0.32; grp.add(board);
  const stake = new THREE.Mesh(new THREE.BoxGeometry(0.015, 0.3, 0.015), new THREE.MeshStandardMaterial({ color: 0xd9d2c0 })); stake.position.y = 0.15; grp.add(stake); grp.traverse(o => { if (o.isMesh) o.castShadow = true; }); return grp;
}
const IMP_VS = `varying vec2 vUv; varying vec3 vWP;
#include <fog_pars_vertex>
void main(){ vUv = uv; vec4 wp = modelMatrix * vec4(position,1.0); vWP = wp.xyz; vec4 mvPosition = viewMatrix * wp; gl_Position = projectionMatrix * mvPosition;
#include <fog_vertex>
}`;
const IMP_FS = `uniform sampler2D map; uniform vec3 uSide; varying vec2 vUv; varying vec3 vWP;
#include <fog_pars_fragment>
void main(){ vec3 c = texture2D(map, vUv).rgb; vec3 v = normalize(cameraPosition - vWP); float g = pow(1.0 - abs(v.y), 2.0); c = mix(c, uSide*1.2, g*0.35);
 gl_FragColor = vec4(c, 1.0);
#include <tonemapping_fragment>
#include <colorspace_fragment>
#include <fog_fragment>
}`;
const boxGeo = new THREE.BoxGeometry(1, 1, 1).translate(0, 0.5, 0);
function buildField() {
  for (const p of plots) disposePlot(p); plots.length = 0; fieldGroup.clear();
  const design = designTrial(); const fw = fieldW(), fd = fieldD();
  for (let rI = 0; rI < view.rows; rI++) for (let cI = 0; cI < view.cols; cI++) {
    const idx = rI * view.cols + cI;
    const cx = -fw / 2 + view.plotX / 2 + cI * (view.plotX + view.pathX), cz = -fd / 2 + view.plotZ / 2 + rI * (view.plotZ + view.pathZ);
    const p = { idx, name: 'P' + String(idx + 1).padStart(2, '0'), row: rI + 1, col: cI + 1, cx, cz, Lx: view.plotX, Lz: view.plotZ, over: design[idx], sim: null, layout: null, group: new THREE.Group(), mesh: {}, lod: -1, dirty: true, ver: 0, impVer: -1, built: { ears: 0, day: null } };
    p.rt = new THREE.WebGLRenderTarget(1024, Math.max(128, Math.round(1024 * p.Lz / p.Lx)), { samples: 4, type: THREE.HalfFloatType, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter });
    p.boxMats = [new THREE.MeshLambertMaterial({ color: 0x445533 }), new THREE.ShaderMaterial({ uniforms: THREE.UniformsUtils.merge([THREE.UniformsLib.fog, { map: { value: null }, uSide: { value: new THREE.Color(0.1, 0.15, 0.06) } }]), vertexShader: IMP_VS, fragmentShader: IMP_FS, fog: true })];
    p.boxMats[1].uniforms.map.value = p.rt.texture;
    p.box = new THREE.Mesh(boxGeo, [p.boxMats[0], p.boxMats[0], p.boxMats[1], p.boxMats[0], p.boxMats[0], p.boxMats[0]]); p.box.position.set(cx, 0, cz); p.box.scale.set(p.Lx, 0.01, p.Lz); p.box.visible = false; p.box.userData.role = 'box';
    p.group.add(p.box);
    p.sign = makeSign(p.name); p.sign.position.set(cx - p.Lx / 2 - 0.12, 0, cz + p.Lz / 2 + 0.12); p.sign.rotation.y = -0.4; p.group.add(p.sign);
    p.pick = new THREE.Mesh(boxGeo, MASK_FLAT); p.pick.position.set(cx, 0, cz); p.pick.scale.set(p.Lx, 0.8, p.Lz); p.pick.visible = false; p.pick.userData.plot = idx; p.group.add(p.pick);
    fieldGroup.add(p.group); plots.push(p);
    p.layout = buildLayout(p);
  }
  ground.scale.set(fw + 12, fd + 8, 1); ground.position.set(-1.5, 0, 0); fitGroundUV();
  placePad(); simAll(); sel = Math.min(sel, plots.length - 1);
  buildPlotList(); markAllDirty();
}
function disposePlot(p) { for (const k in p.mesh) { const e = p.mesh[k]; e.im0 && e.im0.dispose(); e.im1 && e.im1.dispose(); } p.rt.dispose(); }
function buildLayout(p) {
  const o = p.over, crop = S.CROPS[o.crop]; const rs = crop.rowSp; const r = S.mulberry32((gcfg.seed * 31 + 5) ^ (p.idx * 7919));
  const seedRate = o.seedRate || crop.seedRate; const Lx = p.Lx, Lz = p.Lz;
  const nRows = Math.max(1, Math.floor(Lz / rs)); const z0 = -nRows * rs / 2 + rs / 2; const plants = [];
  for (let j = 0; j < nRows; j++) {
    const z = z0 + j * rs; const n = Math.round(seedRate * rs * Lx * (0.9 + 0.2 * r()));
    for (let k = 0; k < n; k++) { const x = -Lx / 2 + 0.05 + r() * (Lx - 0.1), zz = z + (r() - 0.5) * 0.03; const wx = x + p.cx, wz = zz + p.cz;
      plants.push({ x, z: zz, est: r(), vig: 0.86 + 0.28 * fbm(wx * 0.45, wz * 0.45, gcfg.seed + 1) + (r() - 0.5) * 0.08, az0: r() * TAU, tr: r(), bOff: (r() - 0.5) * 2.2, lean: r(), leanAz: r() * TAU, s: r(), s2: r(), bydvN: fbm(wx * 0.7 + 30, wz * 0.7, gcfg.seed + 3) + r() * 0.06, lodN: fbm(wx * 0.35 + 10, wz * 0.35, gcfg.seed + 4) + r() * 0.05, fhbR: r() }); }
  }
  // Weeds come in patches (seed shadow of earlier years, wet spots, sprayer misses), so positions are drawn from a
  // clustered field; species mix covers grass weeds (blackgrass, ryegrass, wild oat — their seed heads are hard
  // negatives that look like ears), rosettes, upright broadleaves (fat hen), mayweed in flower and chickweed mats.
  // The band of path around the plot (half the path width) gets turf patches and path weeds (view.pathWeeds).
  const weeds = [], pathWeeds = []; const nW = Math.round(400 * Lx * Lz / 10 + 60); const ws = gcfg.seed * 13 + p.idx * 7 + 9;
  const pick = (tab) => { let u = r(), k = 0; for (; k < tab.length - 1; k++) { if (u < tab[k][1]) break; u -= tab[k][1]; } return tab[k][0]; };
  const IN = [['grass', 0.26], ['bgrass', 0.13], ['oat', 0.05], ['rosette', 0.18], ['fathen', 0.12], ['mayweed', 0.11], ['chick', 0.15]];
  const OUT = [['patch', 0.38], ['grass', 0.22], ['rosette', 0.14], ['chick', 0.14], ['mayweed', 0.08], ['bgrass', 0.04]];
  for (let t = 0; weeds.length < nW && t < nW * 12; t++) { const x = (r() - 0.5) * Lx, z = (r() - 0.5) * Lz;
    const c = sstep(0.42, 0.68, fbm((x + p.cx) * 1.1, (z + p.cz) * 1.1, ws)); if (r() > lerp(1, 0.06 + 0.94 * c, view.weedPatch)) continue;
    weeds.push({ x, z, type: pick(IN), grass: false, s: r(), az: r() * TAU, k: r() }); }
  const mxw = Math.min(0.6, view.pathX / 2), mzw = Math.min(0.6, view.pathZ / 2), band = (Lx + 2 * mxw) * (Lz + 2 * mzw) - Lx * Lz;
  const nP = Math.round(band * 26 * view.pathWeeds);
  for (let t = 0; pathWeeds.length < nP && t < nP * 30; t++) { const x = (r() - 0.5) * (Lx + 2 * mxw), z = (r() - 0.5) * (Lz + 2 * mzw); if (Math.abs(x) < Lx / 2 + 0.02 && Math.abs(z) < Lz / 2 + 0.02) continue;
    const c = sstep(0.38, 0.66, fbm((x + p.cx) * 0.9 + 17, (z + p.cz) * 0.9, ws + 3)); if (r() > lerp(1, 0.04 + 0.96 * c, view.weedPatch)) continue;
    pathWeeds.push({ x, z, type: pick(OUT), s: r(), az: r() * TAU, k: r() }); }
  const q = (k) => plants.map(pl => pl[k]).sort((a, b) => a - b);
  return { plants, weeds, pathWeeds, qBydv: q('bydvN'), qLod: q('lodN'), seedRate };
}
function plotCfg(p) { const c = S.deepMerge(gcfg, p.over); c.seedRate = p.over.seedRate; return c; }
function simPlot(p) { p.sim = S.simulate(plotCfg(p), W); p.dirty = true; }
function simAll() { W = S.seasonWeather(gcfg); for (const p of plots) simPlot(p); $('day').max = W.length - 1; }
function plotDay(p, g = gIdx) { if (!p.sim) return null; const i = g - p.sim.startGi; if (i < 0) return null; return p.sim.days[Math.min(i, p.sim.days.length - 1)]; }
function markAllDirty() { for (const p of plots) p.dirty = true; }

// ================================================================ per-plot instance build
const M = new THREE.Matrix4(), Q = new THREE.Quaternion(), Q2 = new THREE.Quaternion(), Q3 = new THREE.Quaternion(), P = new THREE.Vector3(), SC = new THREE.Vector3(), UP = new THREE.Vector3(0, 1, 0), DIR = new THREE.Vector3(), AX = new THREE.Vector3();
const E = new THREE.Euler();
function ensurePart(p, part, n) {
  let e = p.mesh[part];
  const spec = partSpec(part, p.over.crop); if (!spec) return null;
  if (e && e.crop !== p.over.crop) { p.group.remove(e.im0); e.im1 && p.group.remove(e.im1); e.im0.dispose(); e.im1 && e.im1.dispose(); e = null; }
  if (!e || n > e.cap) {
    if (e) { p.group.remove(e.im0); e.im1 && p.group.remove(e.im1); e.im0.dispose(); e.im1 && e.im1.dispose(); }
    const cap = Math.max(32, Math.ceil(n * 1.3));
    const info = new THREE.InstancedBufferAttribute(new Float32Array(cap * 4), 4); info.setUsage(THREE.DynamicDrawUsage);
    const im0 = new THREE.InstancedMesh(shareGeo(spec.g0, info), spec.mat, cap);
    im0.instanceMatrix.setUsage(THREE.DynamicDrawUsage); im0.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(cap * 3), 3); im0.instanceColor.setUsage(THREE.DynamicDrawUsage);
    const bs = new THREE.Sphere(new THREE.Vector3(p.cx, 0.8, p.cz), Math.hypot(p.Lx / 2, p.Lz / 2, 0.9) + 0.7); im0.boundingSphere = bs;
    im0.frustumCulled = true; im0.customDepthMaterial = spec.mat.userData.depth; im0.receiveShadow = true;
    let im1 = null;
    if (spec.g1) { im1 = new THREE.InstancedMesh(shareGeo(spec.g1, info), spec.mat, cap); im1.instanceMatrix = im0.instanceMatrix; im1.instanceColor = im0.instanceColor; im1.boundingSphere = bs; im1.frustumCulled = true; im1.customDepthMaterial = spec.mat.userData.depth; im1.receiveShadow = true; }
    e = { im0, im1, info, ids: new Float32Array(cap * 3), cap, crop: p.over.crop, role: spec.role, cast: spec.cast };
    for (const im of [im0, im1]) if (im) { im.userData.role = spec.role; im.userData.part = e; p.group.add(im); }
    p.mesh[part] = e;
  }
  return e;
}
function buildPlot(p) {
  const d = plotDay(p); const o = p.over, crop = S.CROPS[o.crop], col = crop.col, L = p.layout;
  for (const k of PARTS) SCR[k].n = 0;
  let earsVisible = 0;
  if (d && d.bbch >= 10) {
    const leafBase = lin(col.leaf), headG = lin(col.head), ripeC = lin(col.ripe), stemR = lin(col.stemRipe), chlor = lin([150, 160, 72]), droughtC = lin([92, 108, 102]), bydvC = crop.cls === 'barley' ? lin([196, 186, 64]) : lin([170, 120, 70]), midRipe = lin([188, 182, 98]);
    const nni = d.nni, wS = 1 - d.ksS, b0 = d.bbch, sev = d.sev, Hf = d.Hfinal;
    const plantsFrac = d.plants / L.seedRate;
    const peakPP = Math.max(1, d.shoots / Math.max(1, d.plants)), finalPP = Math.max(1, d.spikesFinal / Math.max(1, d.plants));
    const quant = (arr, f) => arr.length ? arr[Math.min(arr.length - 1, Math.max(0, Math.floor(f * arr.length)))] : 0;
    const bydvT = quant(L.qBydv, d.bydv), lodT = quant(L.qLod, 1 - d.lodged);
    const windLean = Math.min(14, d.wind * 0.9) * DEG; const wdir = Math.atan2(U.uWindDir.value.y, U.uWindDir.value.x);
    const nStress = clamp((1 - Math.min(nni, 1)) * 1.4, 0, 0.75), leafScaleN = 0.72 + 0.28 * Math.min(1, nni), roll = 1 - 0.45 * clamp(wS * 1.4, 0, 1);
    const gpsScale = clamp(Math.pow(d.gps / crop.gpsPot, 0.5), 0.72, 1.08);
    const put = (name, pos, quat, scl, c, info) => {
      const s = SCR[name]; if (s.n >= s.cap) grow(s, s.n + 1); const i = s.n++;
      M.compose(pos, quat, scl); M.toArray(s.m, i * 16); s.c[i * 3] = c.r; s.c[i * 3 + 1] = c.g; s.c[i * 3 + 2] = c.b;
      if (info) { s.i[i * 4] = info[0]; s.i[i * 4 + 1] = info[1]; s.i[i * 4 + 2] = info[2]; s.i[i * 4 + 3] = info[3]; } else { s.i[i * 4] = s.i[i * 4 + 1] = s.i[i * 4 + 2] = s.i[i * 4 + 3] = 0; }
      return i;
    };
    const lc = new THREE.Color(), hc = new THREE.Color(), sc = new THREE.Color();
    const sp = crop.spike; const LL = crop.leaf.len, LW = crop.leaf.w; const hasAwn = sp.awn > 0;
    const anthersOn = crop.cls !== 'barley' ? sstep(60, 62, b0) * (1 - sstep(67, 71, b0)) : 0;
    const ox = p.cx, oz = p.cz; const idBase = (p.idx + 1) << 18;
    for (const pl of L.plants) {
      if (pl.est > plantsFrac) continue;
      const bp = b0 + pl.bOff * (b0 < 30 ? 1.2 : 0.6); if (bp < 10) continue;
      const infected = pl.bydvN < bydvT && d.bydv > 0.002; const lodgedP = pl.lodN > lodT && d.lodged > 0.003;
      const vig = pl.vig * (infected ? 0.62 : 1); const stressLocal = clamp(wS * (1.35 - pl.vig), 0, 1);
      const nPeak = clamp(Math.round(peakPP * pl.vig + (pl.tr - 0.5)), 1, 8); const nFinal = clamp(Math.round(finalPP * pl.vig + (pl.tr - 0.5)), 1, nPeak);
      for (let k = 0; k < nPeak; k++) {
        const appear = k === 0 ? 10 : 20.5 + (k - 1) * (8 / Math.max(1, nPeak - 1)); if (b0 < appear) break;
        let abort = 0; if (k >= nFinal) { abort = sstep(31 + (k - nFinal) * 2, 42, b0); if (abort > 0.97) continue; }
        const lag = k === 0 ? 0 : (1 + k * 0.7) * (b0 < 59 ? 1 : 0.45); const b = Math.max(10, bp - lag);
        const seed = (pl.s * 997 + k * 131.7) % 1;
        const hMul = vig * Math.pow(0.975, k) * (0.94 + 0.12 * ((seed * 7.3) % 1)) * (1 - 0.6 * abort);
        const hFrac = b < 30 ? lerp(0.04, 0.12, sstep(10, 29, b)) : b < 39 ? lerp(0.12, 0.62, (b - 30) / 9) : b < 51 ? lerp(0.62, 0.84, (b - 39) / 12) : lerp(0.84, 1, sstep(51, 65, b));
        const Htot = Hf * hFrac * hMul;
        const Lh = sp.len * gpsScale * (0.93 + 0.14 * ((seed * 3.1) % 1)) * Math.pow(0.97, k);
        const off = k === 0 ? 0 : 0.006 + 0.004 * ((seed * 5.7) % 1); const az = pl.az0 + k * 2.39996;
        const bx = ox + pl.x + Math.cos(az) * off, bz = oz + pl.z + Math.sin(az) * off;
        let lean = (3 + 9 * pl.lean * pl.lean + (k ? 5 + k * 2 : 0) + 6 * ((seed * 19.7) % 1)) * DEG;
        if (b < 31 && k > 0) lean += (crop.winter ? 30 : 16) * DEG * (1 - sstep(28, 33, b));
        let leanAz = k === 0 ? pl.leanAz : az;
        // From heading on, real culms lean under the ear's weight and wind: most 10–35° from vertical, a fair share
        // 40–75°, and border rows bend out over the path — so from above many ears are seen side-on, not tip-first.
        if (b >= 45 && view.lean > 0) {
          const hk = sstep(45, 65, b) * view.lean, u = (seed * 61.7 + pl.s2 * 0.37) % 1;
          let zen = (10 + 28 * u * u + (u > 0.7 ? 38 * (u - 0.7) / 0.3 : 0)) * DEG;
          const dx = p.Lx / 2 - Math.abs(pl.x), dz = p.Lz / 2 - Math.abs(pl.z), edgeK = 1 - sstep(0.02, 0.35, Math.min(dx, dz));
          if (edgeK > 0) { const out = dz < dx ? (pl.z > 0 ? Math.PI / 2 : -Math.PI / 2) : (pl.x > 0 ? 0 : Math.PI); leanAz = Math.atan2(lerp(Math.sin(leanAz), Math.sin(out), edgeK), lerp(Math.cos(leanAz), Math.cos(out), edgeK)); zen += 28 * DEG * edgeK; }
          lean = Math.min(78 * DEG, lerp(lean, Math.max(lean, zen), Math.min(1, hk)) + Math.max(0, hk - 1) * 12 * DEG);
        }
        let lx = Math.sin(lean) * Math.cos(leanAz) + Math.sin(windLean * Math.min(1, Htot)) * Math.cos(wdir);
        let lz = Math.sin(lean) * Math.sin(leanAz) + Math.sin(windLean * Math.min(1, Htot)) * Math.sin(wdir);
        if (lodgedP && b >= 45) { const la = d.lodgeDir + (pl.lodN - 0.5) * 0.9; const ang = (62 + 22 * pl.s2) * DEG; lx = Math.sin(ang) * Math.cos(la); lz = Math.sin(ang) * Math.sin(la); }
        DIR.set(lx, Math.sqrt(Math.max(0.02, 1 - lx * lx - lz * lz)), lz).normalize(); Q.setFromUnitVectors(UP, DIR);
        mixC(lc, leafBase, chlor, nStress); mixC(lc, lc, droughtC, stressLocal * 0.55); if (infected) mixC(lc, lc, bydvC, 0.45);
        lc.multiplyScalar(0.9 + 0.2 * ((seed * 11.3) % 1)); if (abort > 0) mixC(lc, lc, midRipe, abort);
        const isEar = b >= 41; const e = clamp((b - 51) / 8, 0, 1);
        const Hc = isEar ? Math.max(0.03, Htot - Lh * (1 + 1.05 * e)) : Math.max(0.01, Htot * (b < 30 ? 0.25 : 0.78));
        const stemTop = isEar && b >= 51 ? Hc + 1.05 * Lh * e : Hc;
        mixC(sc, lc, stemR, sstep(76, 92, b)); sc.multiplyScalar(b < 30 ? 0.85 : 0.82);
        const sr = crop.stemR * (0.7 + 0.35 * vig) * (b < 30 ? 1.4 : 1);
        put('stem', P.set(bx, 0, bz), Q, SC.set(sr, stemTop, sr), sc);
        if (isEar && b < 60) { const bootR = Math.max(sp.w, sp.th) * 0.48; const bt = Math.min(1, (b - 41) / 4); P.set(bx, 0, bz).addScaledVector(DIR, Hc); put('boot', P, Q, SC.set(bootR * bt, Lh * (0.9 + 0.1 * bt), bootR * bt), lc); }
        if (isEar && (b >= 49.5 || (crop.cls === 'barley' && b >= 47))) {
          const hb = b >= 51 ? stemTop : Hc; P.set(bx, 0, bz).addScaledVector(DIR, hb);
          const nodBase = crop.cls === 'barley' ? 25 * sstep(55, 65, b) + 85 * sstep(72, 89, b) : crop.cls === 'rye' ? 12 + 28 * sstep(70, 89, b) : crop.cls === 'triticale' ? 8 + 25 * sstep(70, 89, b) : 6 + 10 * ((seed * 7.7) % 1) + 14 * sstep(75, 90, b);
          const nod = (nodBase * sp.nod * (0.7 + 0.6 * ((seed * 13.1) % 1)) * DEG + 0.35 * lean * Math.min(1.5, view.lean) * sstep(55, 70, b)) * (b >= 51 ? 1 : 0.2);
          const nodAz = Math.atan2(DIR.z, DIR.x) + ((seed * 17.3) % 1 - 0.5) * 1.6; AX.set(-Math.sin(nodAz), 0, Math.cos(nodAz)); Q2.setFromAxisAngle(AX, -nod); Q3.setFromAxisAngle(UP, (seed * 29.1) % 1 * TAU);
          const qh = Q2.clone().multiply(Q).multiply(Q3);
          mixC(hc, headG, midRipe, sstep(73, 82, b)); mixC(hc, hc, ripeC, sstep(80, 89, b) * (1 + 0.2 * stressLocal)); if (nStress > 0.3) mixC(hc, hc, chlor, (nStress - 0.3) * 0.5); if (infected) mixC(hc, hc, midRipe, 0.25); hc.multiplyScalar(0.92 + 0.16 * ((seed * 23.7) % 1));
          const fhbFrac = (d.fhb > 0 && pl.fhbR * 1.6 < d.fhb && b > 66) ? 0.3 + 0.6 * ((seed * 41.3) % 1) : 0;
          const hs = Lh / sp.len, hw = hs * view.earScale[0], hl = hs * view.earScale[1]; // earScale: width, length (matched to your photos)
          const id = put('head', P, qh, SC.set(hw, hl, hw), hc, [fhbFrac * sstep(66, 72, b), anthersOn, seed, 1]);
          const idc = idBase | (id + 1); const sd = SCR.head.d; sd[id * 3] = (idc & 255) / 255; sd[id * 3 + 1] = ((idc >> 8) & 255) / 255; sd[id * 3 + 2] = ((idc >> 16) & 255) / 255;
          if (hasAwn) { const ai = put('awn', P, qh, SC.set(hw, hl, hw), _c1.copy(hc).multiplyScalar(0.82).lerp(_c2.setRGB(0.62, 0.56, 0.36), 0.1 + 0.3 * sstep(72, 86, b)), [0, 0, seed, 0]); const ad = SCR.awn.d; ad[ai * 3] = sd[id * 3]; ad[ai * 3 + 1] = sd[id * 3 + 1]; ad[ai * 3 + 2] = sd[id * 3 + 2]; }
          if (b >= 51) earsVisible++;
        }
        const nLeafScale = leafScaleN * (0.8 + 0.2 * (1 - stressLocal)) * (0.9 + 0.2 * vig) * (1 - 0.4 * abort);
        if (b < 30.5) {
          const nl = k === 0 ? clamp(b - 9, 1, 5.5) : clamp((b0 - appear) * 0.9 + 1, 1, 4); const full = Math.floor(nl), frac = nl - full; const nShow = Math.min(5, Math.ceil(nl));
          for (let j = 0; j < nShow; j++) {
            const grow_ = j < full ? 1 : frac; if (grow_ < 0.08) continue; const rankFromTop = nShow - 1 - j;
            const Ll = LL * (0.28 + 0.13 * (j + (k ? 1 : 0))) * Math.min(1.6, 0.5 + b0 / 40) * grow_ * nLeafScale * (k ? 0.85 : 1);
            const Wl = LW * (0.55 + 0.1 * j) * roll * nLeafScale;
            const variant = rankFromTop === 0 ? 1 : (rankFromTop === 1 ? 0 : (crop.winter && b0 < 30 ? 3 : 2));
            const laz = az + j * Math.PI + (((seed + j * 0.37) * 9.1) % 1 - 0.5) * 0.8;
            const sen = clamp((rankFromTop >= 3 ? 0.35 * (rankFromTop - 2) : 0) + nStress * 0.6 * (rankFromTop >= 2 ? 1 : 0.2) + stressLocal * 0.3 + (infected ? 0.35 : 0) + abort, 0, 1);
            Q2.setFromEuler(E.set(0, -laz, (((seed * 3 + j) * 7.7) % 1 - 0.5) * 0.25)); P.set(bx, 0.004 + Math.min(Hc, 0.02) * (j / 5), bz);
            put('leaf' + variant, P, Q2, SC.set(Ll, Ll, Wl), lc, [sen, clamp(sev * (rankFromTop >= 2 ? 1.6 : 0.6), 0, 1), (seed + j * 0.173) % 1, crop.col.glauc]);
          }
        } else {
          const slots = [0.12, 0.34, 0.58, 1.0]; const flagG = sstep(36.5, 39.5, b);
          for (let j = 0; j < 4; j++) {
            if (j === 3 && flagG < 0.05) continue;
            const hIns = Hc * (j === 3 ? 1 : slots[j] * (b < 37 ? 0.85 : 0.95));
            const sizeK = j === 3 ? (crop.cls === 'barley' ? 0.5 : crop.cls === 'wheat' ? 0.72 : 0.68) * flagG : [0.85, 1.0, 0.98][j];
            const Ll = LL * sizeK * nLeafScale * (0.9 + 0.2 * ((seed * (5 + j)) % 1)); if (Ll < 0.01) continue;
            const Wl = LW * (j === 3 ? 1.05 : 0.9) * roll * nLeafScale;
            const senStart = ([46, 60, 70, 77][j]) - (crop.cls === 'barley' ? 4 : 0);
            const sen = clamp(sstep(senStart, senStart + 13, b) + nStress * (j < 2 ? 0.7 : 0.25) + sev * (j < 2 ? 0.9 : j === 2 ? 0.5 : 0.25) + d.leafSenExtra * (j < 3 ? 1.2 : 0.8) + stressLocal * (j < 2 ? 0.4 : 0.15) + (infected ? 0.4 : 0) + abort, 0, 1);
            if (j < 2 && b > 45 && sen > 0.9 && ((seed * 3.3 + j * 0.41) % 1) < 0.7) continue;
            const variant = j === 3 ? (crop.cls === 'barley' ? 2 : 4) : (sen > 0.7 ? 3 : j === 0 ? 3 : 2);
            const laz = az + j * Math.PI + (((seed + j * 0.31) * 13.7) % 1 - 0.5) * 0.9;
            P.set(bx, 0, bz).addScaledVector(DIR, hIns); Q3.setFromEuler(E.set(0, -laz, (((seed * 5 + j) * 7.1) % 1 - 0.5) * 0.3)); Q2.copy(Q).multiply(Q3);
            put('leaf' + variant, P, Q2, SC.set(Ll * (1 - 0.25 * sen * sen), Ll, Wl * (1 - 0.55 * sen * sen)), lc, [sen, clamp(sev * [1.8, 1.4, 1.0, 0.65][j], 0, 1), (seed + j * 0.211) % 1, crop.col.glauc]);
          }
        }
      }
    }
    // weeds (in-plot, clustered) and path flora
    const wsz = sstep(10, 45, b0); const wN = Math.min(L.weeds.length, Math.round(d.weeds * p.Lx * p.Lz));
    const WC = { grass: lin([92, 124, 66]), bgrass: lin([84, 110, 70]), turf: lin([88, 126, 62]), ros: lin([66, 112, 50]), fat: lin([108, 128, 106]), may: lin([78, 116, 58]), chick: lin([82, 136, 58]),
      spike: lin([112, 120, 82]), ray: lin([238, 238, 228]), disk: lin([222, 186, 40]), oat: lin([150, 158, 104]), dry: lin([170, 150, 96]) };
    const wc_ = new THREE.Color(), WQ = new THREE.Quaternion(), WQ2 = new THREE.Quaternion(), WE = new THREE.Euler(), WP = new THREE.Vector3(), WD = new THREE.Vector3();
    const jit = (c, sd, k = 0.18) => wc_.copy(c).multiplyScalar(1 - k / 2 + k * sd);
    const sen0 = sstep(80, 95, b0) * 0.8;
    const drawWeed = (w, inPlot) => {
      const wx = ox + w.x, wz = oz + w.z, h = (i) => hash2(Math.floor(w.s * 1e6), i, 77);
      const gz = inPlot ? wsz : Math.max(wsz, 0.6); // path flora is established all season
      switch (w.type) {
        case 'patch': { // dense turf mat (annual meadow-grass / couch): many short blades
          const R = (0.07 + 0.22 * w.s) * (0.6 + 0.4 * gz), nb = Math.min(320, Math.round(40 + 2600 * R * R));
          for (let j = 0; j < nb; j++) { const a = h(j) * TAU, rr = Math.sqrt(h(j + 500)) * R, Ll = (0.035 + 0.07 * gz) * (0.6 + 0.8 * h(j + 900));
            WE.set((h(j + 1300) - 0.5) * 0.5, -(h(j + 1700) * TAU), 0); WQ.setFromEuler(WE);
            put('wgrass', WP.set(wx + Math.cos(a) * rr, 0.002, wz + Math.sin(a) * rr), WQ, SC.set(Ll, Ll * (0.5 + 0.5 * h(j + 2100)), 0.0035), jit(WC.turf, h(j + 2500), 0.3), [sen0 + 0.25 * h(j + 2900) * h(j + 2900), 0, h(j + 3300), 0.05]); }
          break; }
        case 'grass': case 'bgrass': { // tufts; blackgrass / ryegrass culms with slender spikes from mid season
          const nb = 7 + Math.floor(w.s * 12), Ll0 = (0.07 + 0.2 * gz) * (0.7 + 0.6 * w.s); const base = w.type === 'bgrass' ? WC.bgrass : WC.grass;
          for (let j = 0; j < nb; j++) { const Ll = Ll0 * (0.6 + 0.6 * h(j)); WE.set((h(j + 40) - 0.5) * 0.6, -(w.az + j * 2.4), 0); WQ.setFromEuler(WE);
            put('wgrass', WP.set(wx + (h(j + 80) - 0.5) * 0.02, 0.003, wz + (h(j + 120) - 0.5) * 0.02), WQ, SC.set(Ll, Ll, 0.004 + 0.003 * h(j + 160)), jit(base, h(j + 200)), [sen0, 0, h(j + 240), 0.08]); }
          if (b0 >= 47 && (w.type === 'bgrass' || w.k < 0.35)) { const nc = 2 + Math.floor(w.k * 5), Hh = (inPlot ? Hf * (0.75 + 0.3 * w.s) : 0.25 + 0.35 * w.s) * sstep(45, 60, b0);
            for (let j = 0; j < nc; j++) { WD.set(Math.cos(w.az + j * 1.9) * (0.15 + 0.25 * h(j + 300)), 1, Math.sin(w.az + j * 1.9) * (0.15 + 0.25 * h(j + 300))).normalize(); WQ.setFromUnitVectors(UP, WD);
              const hh = Hh * (0.8 + 0.3 * h(j + 340)); put('wspike', WP.set(wx, 0, wz), WQ, SC.set(0.7, hh, 0.7), _c1.copy(base).lerp(WC.dry, sstep(70, 88, b0)), null);
              const sl = w.type === 'bgrass' ? 0.07 + 0.05 * h(j + 380) : 0.1 + 0.08 * h(j + 380); const tp = WP.clone().addScaledVector(WD, hh);
              put('wspike', tp, WQ, SC.set(w.type === 'bgrass' ? 1.5 : 2.2, sl, w.type === 'bgrass' ? 1.5 : 0.9), _c2.copy(WC.spike).lerp(WC.dry, sstep(68, 86, b0)), null); } }
          break; }
        case 'oat': { // wild oat: taller than the crop, broad leaves, nodding panicle
          const nc = 2 + Math.floor(w.k * 3), Hh = Hf * (1.02 + 0.25 * w.s) * sstep(30, 62, b0);
          for (let j = 0; j < nc; j++) { WD.set(Math.cos(w.az + j * 2.2) * 0.2, 1, Math.sin(w.az + j * 2.2) * 0.2).normalize(); WQ.setFromUnitVectors(UP, WD);
            put('stem', WP.set(wx, 0, wz), WQ, SC.set(0.0022, Hh, 0.0022), _c1.copy(WC.grass).lerp(WC.dry, sstep(72, 90, b0)), null);
            for (let l = 0; l < 3; l++) { WE.set(0, -(w.az + j * 2.2 + l * 2.1), 0); WQ2.setFromEuler(WE); put('wblade', WP.set(wx, 0, wz).addScaledVector(WD, Hh * (0.3 + 0.22 * l)), WQ2, SC.set(0.2, 0.2, 0.012), jit(WC.grass, h(j * 7 + l)), [sen0 + 0.3 * sstep(60, 85, b0) * (l === 0 ? 1 : 0.4), 0, h(j * 3 + l), 0.15]); }
            if (b0 >= 50) { const pw = 0.17 + 0.08 * h(j + 50); WQ2.setFromAxisAngle(AX.set(-WD.z, 0, WD.x).normalize(), 0.35); put('wpan', WP.set(wx, 0, wz).addScaledVector(WD, Hh), WQ2.multiply(WQ), SC.set(pw, pw, pw), _c2.copy(WC.oat).lerp(WC.dry, sstep(70, 88, b0)), null); } }
          break; }
        case 'rosette': { // dandelion / sow-thistle rosettes, lobed leaves flat on the soil
          const nl = 8 + Math.floor(w.k * 6), Ll = (0.03 + 0.11 * gz) * (0.6 + 0.8 * w.s);
          for (let j = 0; j < nl; j++) { WE.set(0, -(w.az + j * 2.4), (h(j) - 0.5) * 0.3); WQ.setFromEuler(WE); put(j % 2 ? 'wlobe' : 'wleaf', WP.set(wx, 0.004 + j * 0.0015, wz), WQ, SC.set(Ll * (0.7 + 0.4 * h(j + 20)), Ll * 0.6, Ll * (j % 2 ? 1 : 0.55)), jit(WC.ros, h(j + 40)), [sen0, 0, h(j + 60), 0]); }
          if (b0 >= 50 && w.k > 0.5) for (let j = 0; j < 2; j++) { const hh = 0.12 + 0.15 * h(j + 90); WD.set((h(j + 91) - 0.5) * 0.5, 1, (h(j + 92) - 0.5) * 0.5).normalize(); WQ.setFromUnitVectors(UP, WD); put('wspike', WP.set(wx, 0, wz), WQ, SC.set(0.5, hh, 0.5), WC.ros, null); const tp = WP.clone().addScaledVector(WD, hh); const fr = 0.014 + 0.006 * h(j + 93); put('wray', tp, WQ.identity(), SC.set(fr, fr, fr), WC.disk, null); }
          break; }
        case 'fathen': { // upright, mealy grey-green broadleaf that can reach through the canopy
          const Hh = (0.12 + (inPlot ? Hf * 0.9 : 0.5) * sstep(20, 66, b0)) * (0.55 + 0.6 * w.s), nn = 6 + Math.floor(w.k * 5);
          put('stem', WP.set(wx, 0, wz), WQ.identity(), SC.set(0.003, Hh, 0.003), WC.fat, null);
          for (let j = 0; j < nn; j++) { const t = (j + 0.5) / nn, Ll = (0.03 + 0.05 * gz) * (1.15 - 0.6 * t); WE.set(0, -(w.az + j * 2.4), -0.35 - 0.3 * h(j)); WQ.setFromEuler(WE);
            put('wleaf', WP.set(wx, Hh * t, wz), WQ, SC.set(Ll, Ll * 0.4, Ll * 0.85), jit(WC.fat, h(j + 30), 0.12), [sen0 * (1 - t), 0, h(j + 50), 0.55]); }
          if (b0 >= 55) for (let j = 0; j < 9; j++) { const t = 0.75 + 0.25 * h(j + 70), a = h(j + 80) * TAU, rr = 0.012 + 0.02 * h(j + 85); const fr = 0.005 + 0.004 * h(j + 87); put('wdisk', WP.set(wx + Math.cos(a) * rr, Hh * t, wz + Math.sin(a) * rr), WQ.identity(), SC.set(fr, fr * 1.6, fr), _c1.copy(WC.fat).multiplyScalar(0.92), null); }
          break; }
        case 'mayweed': { // finely divided leaves and white daisy heads (bright hard negatives)
          const Hh = (0.06 + (inPlot ? 0.45 : 0.3) * sstep(25, 60, b0)) * (0.6 + 0.6 * w.s), nb = 10 + Math.floor(w.k * 10);
          for (let j = 0; j < nb; j++) { const t = h(j) * 0.8, Ll = 0.03 + 0.05 * gz * h(j + 20); WE.set((h(j + 40) - 0.5) * 0.8, -(w.az + j * 2.4), 0); WQ.setFromEuler(WE); put('wgrass', WP.set(wx + (h(j + 60) - 0.5) * 0.03, Hh * t + 0.003, wz + (h(j + 61) - 0.5) * 0.03), WQ, SC.set(Ll, Ll * 0.6, 0.0022), jit(WC.may, h(j + 80)), [sen0, 0, h(j + 90), 0.1]); }
          if (b0 >= 52) { const nf = 1 + Math.floor(w.k * 5); for (let j = 0; j < nf; j++) { const a = h(j + 200) * TAU, rr = 0.01 + 0.05 * h(j + 210), fh = Hh * (0.8 + 0.25 * h(j + 220)), fr = 0.006 + 0.004 * h(j + 230);
            WD.set(Math.cos(a) * rr, fh, Math.sin(a) * rr); const len_ = WD.length(); WD.normalize(); WQ.setFromUnitVectors(UP, WD); put('wspike', WP.set(wx, 0, wz), WQ, SC.set(0.35, len_, 0.35), WC.may, null);
            const tp = WP.clone().addScaledVector(WD, len_); WE.set((h(j + 240) - 0.5) * 0.7, 0, (h(j + 250) - 0.5) * 0.7); WQ2.setFromEuler(WE);
            const fade = sstep(80, 92, b0); put('wray', tp, WQ2, SC.set(fr, fr, fr), _c1.copy(WC.ray).lerp(WC.dry, fade), null); put('wdisk', tp, WQ2, SC.set(fr * 0.42, fr * 0.35, fr * 0.42), WC.disk, null); } }
          break; }
        case 'chick': { // chickweed / speedwell mats: many small bright leaves sprawling over the soil
          const R = (0.04 + 0.13 * w.s) * (0.5 + 0.5 * gz), nl = Math.round(25 + 1400 * R * R);
          for (let j = 0; j < Math.min(nl, 140); j++) { const a = h(j) * TAU, rr = Math.sqrt(h(j + 300)) * R, Ll = 0.008 + 0.01 * h(j + 600); WE.set(0, -(h(j + 900) * TAU), (h(j + 1200) - 0.5) * 0.4); WQ.setFromEuler(WE);
            put('wleaf', WP.set(wx + Math.cos(a) * rr, 0.004 + 0.02 * h(j + 1500) * gz, wz + Math.sin(a) * rr), WQ, SC.set(Ll, Ll * 0.5, Ll * 1.1), jit(WC.chick, h(j + 1800), 0.2), [sen0, 0, h(j + 2100), 0]); }
          if (b0 >= 40) for (let j = 0; j < 4 + Math.floor(w.k * 8); j++) { const a = h(j + 3000) * TAU, rr = Math.sqrt(h(j + 3100)) * R, fr = 0.0035; put('wray', WP.set(wx + Math.cos(a) * rr, 0.02 + 0.02 * gz, wz + Math.sin(a) * rr), WQ.identity(), SC.set(fr, fr, fr), WC.ray, null); }
          break; }
      }
    };
    if (wsz > 0.02) for (let i = 0; i < wN; i++) drawWeed(L.weeds[i], true);
    if (L.pathWeeds) for (const w of L.pathWeeds) drawWeed(w, false);
  }
  // commit scratch -> plot meshes
  for (const part of PARTS) {
    const s = SCR[part]; const n = s.n; const e = (n > 0 || p.mesh[part]) ? ensurePart(p, part, n) : null; if (!e) continue;
    e.im0.instanceMatrix.array.set(s.m.subarray(0, n * 16)); e.im0.instanceColor.array.set(s.c.subarray(0, n * 3)); e.info.array.set(s.i.subarray(0, n * 4)); e.ids.set(s.d.subarray(0, n * 3));
    e.im0.count = n; if (e.im1) e.im1.count = n;
    e.im0.instanceMatrix.needsUpdate = true; e.im0.instanceColor.needsUpdate = true; e.info.needsUpdate = true;
  }
  // block (L2) height & side colour
  const Hc = d ? d.Hfinal * (d.bbch < 30 ? 0.06 : d.hFrac) * 0.92 : 0.001;
  p.box.scale.y = Math.max(0.004, d && d.bbch >= 10 ? Hc : 0.002);
  p.built = { ears: earsVisible, earsM2: earsVisible / (p.Lx * p.Lz), g: gIdx };
  p.dirty = false; p.ver++; applyLOD(p, p.lod, true); shadowDirty();
}
function applyLOD(p, lod, force) {
  if (p.lod === lod && !force) return; p.lod = lod; shadowDirty();
  const sh = view.shadows;
  for (const k in p.mesh) { const e = p.mesh[k]; e.im0.visible = lod === 0; e.im0.castShadow = sh && e.cast; if (e.im1) { e.im1.visible = lod === 1; e.im1.castShadow = false; } }
  p.box.visible = lod === 2;
}
const impCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 30);
function captureImpostor(p) {
  impCam.left = -p.Lx / 2; impCam.right = p.Lx / 2; impCam.top = p.Lz / 2; impCam.bottom = -p.Lz / 2; impCam.position.set(p.cx, 10, p.cz); impCam.up.set(0, 0, -1); impCam.lookAt(p.cx, 0, p.cz); impCam.updateProjectionMatrix();
  const vis = new Map(); const keep = new Set([fieldGroup, p.group, ground]);
  scene.children.forEach(o => { vis.set(o, o.visible); if (!keep.has(o) && !o.isLight) o.visible = false; });
  const gv = fieldGroup.children.map(o => o.visible); fieldGroup.children.forEach(o => o.visible = o === p.group);
  const lodWas = p.lod; applyLOD(p, 1, true); p.sign.visible = false;
  const fog = scene.fog; scene.fog = null; renderer.setRenderTarget(p.rt); renderer.render(scene, impCam); renderer.setRenderTarget(null); scene.fog = fog;
  p.sign.visible = true; applyLOD(p, lodWas, true);
  fieldGroup.children.forEach((o, i) => o.visible = gv[i]); for (const [o, v] of vis) o.visible = v;
  const d = plotDay(p); const tint = d ? lin(S.CROPS[p.over.crop].col.leaf).lerp(lin(S.CROPS[p.over.crop].col.ripe), sstep(75, 90, d.bbch)).multiplyScalar(0.55) : lin(S.SOILS[gcfg.soil].colour);
  p.boxMats[0].color.copy(tint); p.boxMats[1].uniforms.uSide.value.copy(tint); p.impVer = p.ver;
}

// ================================================================ LOD scheduling
// LOD: full detail only for plots that are both close and inside the view frustum;
// plots behind the camera drop to the cheap proxy (or medium detail if close, so shadows stay plausible).
const _fr = new THREE.Frustum(), _fr2 = new THREE.Frustum(), _pm = new THREE.Matrix4(), _sph = new THREE.Sphere();
let droneRef = false;
function plotDist(p, r) { const dx = Math.max(0, Math.abs(r.x - p.cx) - p.Lx / 2), dz = Math.max(0, Math.abs(r.z - p.cz) - p.Lz / 2); return Math.hypot(dx, dz, Math.max(0, r.y - 0.5) * 0.7); }
function lodFor(p) {
  if (!p.bb) p.bb = new THREE.Box3(new THREE.Vector3(p.cx - p.Lx / 2 - 0.25, 0, p.cz - p.Lz / 2 - 0.25), new THREE.Vector3(p.cx + p.Lx / 2 + 0.25, 1.6, p.cz + p.Lz / 2 + 0.25));
  const d = plotDist(p, camera.position); const vis = _fr.intersectsBox(p.bb);
  let l = vis ? (d < view.lod0 ? 0 : d < view.lod1 ? 1 : 2) : (d < view.lod0 ? 1 : 2);
  if (droneRef && _fr2.intersectsBox(p.bb)) l = Math.min(l, droneNear.has(p) ? 0 : 1);
  return l;
}
let busyMs = 0; const droneNear = new Set();
function scheduler(budgetMs = 14) {
  camera.updateMatrixWorld(); _fr.setFromProjectionMatrix(_pm.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse));
  droneRef = view.pip && D.mode !== 'landed' && view.camMode !== 'drone';
  droneNear.clear();
  if (droneRef) { const c = dcamPose(); _fr2.setFromProjectionMatrix(_pm.multiplyMatrices(c.projectionMatrix, c.matrixWorldInverse));
    // the drone feed shows full-detail plants on the (at most 2) plots right below it, like the photos it takes
    for (const p of plots.filter(q => q.bb && _fr2.intersectsBox(q.bb)).sort((a, b) => plotDist(a, D.pos) - plotDist(b, D.pos)).slice(0, 2)) droneNear.add(p); }
  const t0 = performance.now();
  for (const p of plots) { const l = lodFor(p); if (!p.dirty) applyLOD(p, l); else p.wantLod = l; }
  const dirty = plots.filter(p => p.dirty).sort((a, b) => a.wantLod - b.wantLod);
  for (const p of dirty) { if (performance.now() - t0 > budgetMs) break; p.lod = p.wantLod; buildPlot(p); }
  for (const p of plots) { if (performance.now() - t0 > budgetMs) break; if (p.lod === 2 && p.impVer !== p.ver && !p.dirty) captureImpostor(p); }
  busyMs = performance.now() - t0;
  const pending = plots.filter(p => p.dirty).length; $('busy').textContent = pending ? `Growing ${plots.length - pending}/${plots.length} plots…` : '';
}
function flushAll() { for (const p of plots) { p.lod = lodFor(p); if (p.dirty) buildPlot(p); } }

// ================================================================ environment per day
function solar(lat, doy, hour) { const decl = 23.44 * DEG * Math.sin(TAU * (284 + doy) / 365); const phi = lat * DEG; const h = (hour - 12) * 15 * DEG; const el = Math.asin(Math.sin(phi) * Math.sin(decl) + Math.cos(phi) * Math.cos(decl) * Math.cos(h)); const az = Math.atan2(Math.sin(h), Math.cos(h) * Math.sin(phi) - Math.tan(decl) * Math.cos(phi)); return { el, az }; }
function wday() { return W[gIdx]; }
function updateEnvironment() {
  const w = wday(); const C = S.CLIMATES[gcfg.climate]; const { el, az } = solar(C.lat, w.doy, view.hour);
  sunDir.set(-Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el));
  const cloud = view.cloudOverride ?? w.cloud; const su = sky.material.uniforms;
  su.sunPosition.value.copy(sunDir); su.turbidity.value = 2 + 8 * cloud; su.rayleigh.value = 1.2 + 1.6 * cloud; su.mieCoefficient.value = 0.004 + 0.01 * cloud; su.mieDirectionalG.value = 0.8;
  cloudMat.uniforms.uCover.value = clamp(cloud * 1.05, 0, 1); cloudMat.uniforms.uSun.value.copy(sunDir); cloudMat.uniforms.uLight.value = clamp(0.25 + Math.sin(Math.max(el, 0)) * 1.3, 0.15, 1.05) * (1 - 0.35 * cloud);
  const day = sstep(-0.05, 0.25, Math.sin(el));
  sun.intensity = 3.4 * day * (1 - 0.88 * Math.pow(cloud, 1.4)); sun.color.setHSL(0.09, 0.6 * (1 - sstep(0.1, 0.5, Math.sin(el))), 0.5 + 0.45 * sstep(0, 0.5, Math.sin(el)));
  hemi.intensity = ((0.55 + 1.5 * cloud) * (0.15 + 0.85 * day) + 0.05) * view.ambient; hemi.color.setRGB(0.72 + 0.2 * cloud, 0.8 + 0.12 * cloud, 0.95);
  const fogC = new THREE.Color().setRGB(0.7 + 0.08 * cloud, 0.76 + 0.04 * cloud, 0.84 - 0.02 * cloud).multiplyScalar(0.25 + 0.75 * day);
  scene.fog.color.copy(fogC); scene.fog.density = 0.0018 + 0.004 * cloud + (w.rain > 1 ? 0.006 : 0);
  renderer.toneMappingExposure = clamp(1.15 / (0.22 + 0.2 * sun.intensity / 3.4 + 0.5 * hemi.intensity / 2.0), 0.6, 3.2) * view.expoGain;
  for (const k of ['leaf', 'stem']) MAT[k].color.setRGB(...view.plantTint); for (const k of ['head', 'awn']) MAT[k].color.setRGB(...view.plantTint.map((x, i) => x * view.headTint[i]));
  const wd = (w.doy * 0.37 + w.wind) % TAU; U.uWindDir.value.set(Math.cos(wd), Math.sin(wd)); U.uWind.value = w.wind * view.windScale;
  pad.userData.sock.rotation.y = -wd; pad.userData.sock.rotation.z = -0.5 + Math.min(0.5, w.wind / 16);
  const sp = plots[sel] && plotDay(plots[sel]); updateSoilTexture(sp ? sp.Dr / sp.TAW : 0.2);
  const wet = w.rain > 2 ? 1 : sp ? clamp(sp.soilWet, 0, 1) : 0.3; groundMat.color.setRGB(...view.soilTint).multiplyScalar(1 - 0.35 * wet); groundMat.roughness = 0.95 - 0.35 * (w.rain > 2 ? 1 : 0);
  rain.visible = view.precip && w.rain > 1.5; rain.material.opacity = clamp(0.15 + w.rain / 40, 0.15, 0.55);
  MAT.leaf.roughness = w.rain > 2 ? 0.35 : 0.7; sun.castShadow = view.shadows; shadowDirty();
  U.uHeadGlow.value = view.headGlow * (0.05 * sun.intensity + 0.12 * hemi.intensity);
  if (plots.length) updateCanopyLight();
}
const _lastSh = new THREE.Vector3(1e9, 0, 0);
function updateShadowCam() { const f = view.camMode === 'orbit' ? controls.target : dcamFocus(); if (Math.hypot(f.x - _lastSh.x, f.z - _lastSh.z) < 0.6) return; _lastSh.set(f.x, 0, f.z); shadowDirty(); const half = 7; Object.assign(sun.shadow.camera, { left: -half, right: half, top: half, bottom: -half, near: 0.1, far: 80 }); sun.shadow.camera.updateProjectionMatrix(); sun.target.position.set(f.x, 0, f.z); sun.position.copy(sunDir).multiplyScalar(30).add(sun.target.position); }

function setDay(i) { gIdx = clamp(i | 0, 0, W.length - 1); $('day').value = gIdx; markAllDirty(); updateEnvironment(); updateHUD(); drawCharts(); refreshPlotList(); }
function resimAll(keep = true) { simAll(); markAllDirty(); updateEnvironment(); updateHUD(); drawCharts(); refreshPlotList(); renderEvents(); }
let simTimer = 0; function scheduleGlobal() { clearTimeout(simTimer); simTimer = setTimeout(() => resimAll(), 160); }
let pTimer = 0; function schedulePlot() { clearTimeout(pTimer); pTimer = setTimeout(() => { const p = plots[sel]; p.layout = buildLayout(p); simPlot(p); updateHUD(); drawCharts(); refreshPlotList(); renderEvents(); }, 140); }

// ================================================================ drone flight
function dcamPose(cam = dcam) {
  const qy = new THREE.Quaternion().setFromAxisAngle(UP, D.yaw);
  cam.position.copy(D.pos).add(new THREE.Vector3(0.1, -0.06, 0).applyQuaternion(qy));
  cam.quaternion.setFromEuler(new THREE.Euler(view.gimbal * DEG, D.yaw - Math.PI / 2, 0, 'YXZ'));
  cam.clearViewOffset(); cam.fov = vfov(); cam.aspect = camW() / camH(); cam.updateProjectionMatrix(); cam.updateMatrixWorld();
  return cam;
}
// The drone camera is either the capture size itself, or — when matched to real photos — the full real sensor frame
// (view.frameW × frameH px, real FOV), of which each capture renders capW × capH windows at native resolution.
function camW() { return view.frameW > 0 ? view.frameW : view.capW; }
function camH() { return view.frameW > 0 ? view.frameH : view.capH; }
function vfov() { return 2 * Math.atan(Math.tan(view.hfov * DEG / 2) * camH() / camW()) / DEG; }
function footprint(alt) { const w = 2 * alt * Math.tan(view.hfov * DEG / 2); return { w, h: w * camH() / camW() }; }
function dcamFocus() { const p = D.pos.clone(); if (view.gimbal < -60) { p.y = D.pos.y; return p; } const f = new THREE.Vector3(0, 0, -1).applyQuaternion(dcam.quaternion); const t = D.pos.y / Math.max(0.2, -f.y); return D.pos.clone().addScaledVector(f, Math.min(t, 15)).setY(D.pos.y); }
function minAltAt(x, z) { let h = 0.11; for (const p of plots) if (Math.abs(x - p.cx) < p.Lx / 2 + 0.3 && Math.abs(z - p.cz) < p.Lz / 2 + 0.3) { const d = plotDay(p); if (d) h = Math.max(h, d.height + 0.45); } return h; }
const keys = {};
addEventListener('keydown', (e) => { if (/INPUT|SELECT|TEXTAREA/.test(e.target.tagName)) return; keys[e.key.toLowerCase()] = true; if (e.key === ' ' && view.camMode === 'orbit') { togglePlay(); e.preventDefault(); } });
addEventListener('keyup', (e) => { keys[e.key.toLowerCase()] = false; });
function droneStep(dt) {
  const flying = D.mode !== 'landed';
  D.spin = lerp(D.spin, flying ? 1 : 0, Math.min(1, dt * 2));
  for (const r of drone.rotors) { r.rotation.y += D.spin * dt * 90 * (r.position.x * r.position.z > 0 ? 1 : -1); r.userData.disc.material.opacity = 0.35 * D.spin; }
  if (!flying) { drone.g.position.copy(D.pos); drone.g.rotation.set(0, D.yaw, 0); return; }
  D.flightT += dt; D.battery = Math.max(0, D.battery - dt * (100 / (30 * 60)));
  let tv = new THREE.Vector3(); let yawRate = 0;
  if (D.target) {
    const to = D.target.p.clone().sub(D.pos); const dist = to.length();
    const vmax = D.target.speed; const v = Math.min(vmax, Math.sqrt(2 * 1.6 * dist)); tv = dist > 1e-4 ? to.normalize().multiplyScalar(v) : tv;
    if (D.target.yaw != null) { let dy = ((D.target.yaw - D.yaw + Math.PI) % TAU + TAU) % TAU - Math.PI; yawRate = clamp(dy * 2.5, -1.2, 1.2); }
    if (dist < 0.03 && D.vel.length() < 0.08) { const r = D.target.res; D.target = null; D.vel.set(0, 0, 0); r && r(); }
  } else if (D.mode === 'manual') {
    const f = (keys.w ? 1 : 0) - (keys.s ? 1 : 0), s = (keys.d ? 1 : 0) - (keys.a ? 1 : 0), u = (keys.r || keys.arrowup ? 1 : 0) - (keys.f || keys.arrowdown ? 1 : 0); yawRate = ((keys.q || keys.arrowleft ? 1 : 0) - (keys.e || keys.arrowright ? 1 : 0)) * 1.1;
    const sp = (keys.shift ? 2 : 1) * Math.max(0.8, view.speed);
    const fw = new THREE.Vector3(Math.cos(D.yaw), 0, -Math.sin(D.yaw)), rt = new THREE.Vector3(Math.sin(D.yaw), 0, Math.cos(D.yaw));
    tv.addScaledVector(fw, f * sp).addScaledVector(rt, s * sp); tv.y = u * 1.5;
  }
  D.vel.lerp(tv, Math.min(1, dt * 3)); D.yaw += yawRate * dt;
  D.pos.addScaledVector(D.vel, dt);
  const minA = minAltAt(D.pos.x, D.pos.z); if (D.pos.y < minA && !(D.target && D.target.landing)) { D.pos.y = minA; D.vel.y = Math.max(0, D.vel.y); }
  D.pos.y = Math.min(D.pos.y, 60);
  drone.g.position.copy(D.pos);
  const lv = D.vel.clone().applyAxisAngle(UP, -D.yaw);
  drone.g.rotation.set(0, D.yaw, 0); drone.body.rotation.set(clamp(lv.z * 0.06, -0.3, 0.3), 0, clamp(-lv.x * 0.06, -0.3, 0.3));
  drone.gimbal.rotation.set(0, 0, view.gimbal * DEG); drone.gimbal.rotation.x = -drone.body.rotation.x;
  drone.led.material.color.set(Math.sin(D.flightT * 6) > 0 ? 0x33ff66 : 0x113311);
}
const flyTo = (p, speed, extra = {}) => new Promise(res => { D.target = Object.assign({ p: p.clone(), speed, res }, extra); });
const wait = (ms) => new Promise(res => setTimeout(res, ms));
async function takeoff() { if (D.mode !== 'landed') return; D.mode = 'takeoff'; D.flightT = 0; setDroneUI(); await flyTo(new THREE.Vector3(D.pos.x, 2, D.pos.z), 1.5); if (D.mode === 'takeoff') D.mode = 'manual'; setDroneUI(); }
async function land() { if (D.mode === 'landed') return; D.mode = 'landing'; setDroneUI(); const onPad = Math.hypot(D.pos.x - padPos.x, D.pos.z - padPos.z) < 1; await flyTo(new THREE.Vector3(D.pos.x, onPad ? 0.11 : minAltAt(D.pos.x, D.pos.z) > 0.2 ? D.pos.y : 0.11, D.pos.z), 0.8, { landing: true }); D.mode = 'landed'; D.vel.set(0, 0, 0); setDroneUI(); }
async function returnHome() { if (D.mode === 'landed') return; D.mode = 'rth'; setDroneUI(); const alt = Math.max(D.pos.y, 3); await flyTo(new THREE.Vector3(D.pos.x, alt, D.pos.z), 1.5); await flyTo(new THREE.Vector3(padPos.x, alt, padPos.z), Math.max(2, view.speed * 1.5), { yaw: Math.PI }); D.mode = 'landing'; await flyTo(new THREE.Vector3(padPos.x, 0.11, padPos.z), 0.8, { landing: true }); D.mode = 'landed'; setDroneUI(); }

// mission planning: lawnmower over the trial (rows along x)
function missionArea() { if (view.area === 'sel') { const p = plots[sel]; return { x0: p.cx - p.Lx / 2, x1: p.cx + p.Lx / 2, z0: p.cz - p.Lz / 2, z1: p.cz + p.Lz / 2 }; } const fw = fieldW(), fd = fieldD(); return { x0: -fw / 2, x1: fw / 2, z0: -fd / 2, z1: fd / 2 }; }
function planMission() {
  const a = missionArea(); const fp = footprint(view.alt); // image width across-track (z), height along-track (x) with yaw = 0 (drone heads +x)
  const across = fp.w, along = fp.h; const lineSp = Math.max(0.1, across * (1 - view.overlapS)), shotSp = Math.max(0.1, along * (1 - view.overlapF));
  const zLen = a.z1 - a.z0, xLen = a.x1 - a.x0; const nL = Math.max(1, Math.ceil((zLen - across * 0.6) / lineSp) + 1); const nS = Math.max(1, Math.ceil((xLen - along * 0.6) / shotSp) + 1);
  const zc = (a.z0 + a.z1) / 2, xc = (a.x0 + a.x1) / 2; const wps = [];
  for (let i = 0; i < nL; i++) { const z = zc + (i - (nL - 1) / 2) * lineSp; const row = []; for (let j = 0; j < nS; j++) row.push(new THREE.Vector3(xc + (j - (nS - 1) / 2) * shotSp, view.alt, z)); if (i % 2) row.reverse(); wps.push(...row.map((p, k) => ({ p, yaw: i % 2 ? Math.PI : 0, line: i, shot: k }))); }
  return { wps, lineSp, shotSp, fp, nL, nS };
}
function showMission() {
  const m = planMission(); const pts = [padPos.clone().setY(0.15), padPos.clone().setY(view.alt), ...m.wps.map(w => w.p), padPos.clone().setY(view.alt)];
  pathLine.geometry.dispose(); pathLine.geometry = new THREE.BufferGeometry().setFromPoints(pts);
  wpPts.geometry.dispose(); wpPts.geometry = new THREE.BufferGeometry().setFromPoints(m.wps.map(w => w.p));
  const gsd = m.fp.w / camW() * 1000;
  const fr = view.frameW > 0 ? ` · real-camera frame ${view.frameW}×${view.frameH}, ${view.winPerShot} window${view.winPerShot > 1 ? 's' : ''} of ${view.capW}×${view.capH} per photo` : '';
  const q = view.q.blur || view.q.noise || view.q.jpeg ? ` · blur ${view.q.blur} px${view.q.sharp ? `, sharpening ${view.q.sharp}` : ''}, noise ${view.q.noise}, JPEG ${view.q.jpeg || 'none'}` : '';
  $('misInfo').textContent = `${m.wps.length} photos · ${m.nL} lines · footprint ${fmt(m.fp.w, 2)} × ${fmt(m.fp.h, 2)} m · GSD ${fmt(gsd, 2)} mm/px · line spacing ${fmt(m.lineSp, 2)} m${fr}${q}`;
  return m;
}
async function runMission(opts = {}) {
  if (D.busy) return; D.busy = true; if (!D.campaign) D.abort = false; setDroneUI();   // a campaign clears Abort once, at its start
  const m = showMission(); const fast = view.fast || opts.fast; const t0 = dataset.length;
  if (opts.maxShots && opts.maxShots < m.wps.length) { const k = opts.maxShots, n = m.wps.length, off = Math.random(); m.wps = Array.from({ length: k }, (_, i) => m.wps[Math.min(n - 1, Math.floor((i + off) * n / k))]); }   // evenly spread over the field
  try {
    if (fast) { D.mode = 'mission'; }
    else { if (D.mode === 'landed') { D.mode = 'takeoff'; await flyTo(new THREE.Vector3(D.pos.x, view.alt, D.pos.z), 1.5); } D.mode = 'mission'; setDroneUI(); }
    for (let k = 0; k < m.wps.length; k++) {
      if (D.abort) break; const w = m.wps[k];
      if (fast) { D.pos.copy(w.p); D.yaw = w.yaw; D.vel.set(0, 0, 0); drone.g.position.copy(D.pos); }
      else { await flyTo(w.p, view.speed, { yaw: w.yaw }); await wait(250); }
      if (D.abort) break;
      $('misProg').textContent = `Photo ${k + 1} / ${m.wps.length}${opts.label ? ' · ' + opts.label : ''}`;
      await capture({ wp: k, line: w.line, shot: w.shot, mission: missionNo, group: view.curGroup || null });
      if (fast) await wait(0);
    }
  } catch (e) { console.error(e); setStatus('Mission error: ' + e.message); }
  missionNo++;
  if (fast) { D.pos.set(padPos.x, 0.11, padPos.z); D.mode = 'landed'; D.vel.set(0, 0, 0); D.yaw = 0; }
  else await returnHome();
  D.busy = false; setDroneUI(); $('misProg').textContent = `${D.abort ? 'Aborted' : 'Done'} · ${dataset.length - t0} images added (${dataset.length} total)`;
}
let missionNo = 1;
function campDates() { const out = []; for (let g = view.campFrom; g <= view.campTo; g += Math.max(1, view.campEvery)) out.push(g); return out; }
function imagesPerShot() { const T = view.tile, w = view.capW, h = view.capH; return Math.max(1, view.frameW > 0 ? view.winPerShot : 1) * (T && T < w ? Math.floor(w / T) * Math.floor(h / T) : 1); }
async function runCampaign(opts = {}) {
  if (D.busy) return; if (!opts.nested) { D.abort = false; D.campaign = true; }
  const g0 = gIdx;
  for (const g of campDates()) { if (D.abort) break; setDay(g); flushAll(); await runMission({ fast: true, maxShots: opts.maxShots, label: (D.campLabel ? D.campLabel + ' · ' : '') + dateStr(W[g].date) }); }
  if (!opts.nested) D.campaign = false; setDay(g0);
}

// ================================================================ capture (RGB + masks + COCO)
const dataset = []; // {name, rgb, sem, ins, meta, anns|null, nAnn, key}
// Captures are written to the browser's private disk storage (OPFS) as they are taken; the dataset keeps
// disk-backed File handles plus small metadata, so large surveys do not exhaust the tab's memory and
// survive a page reload.
const STORE = { dir: null, seq: 0 };
async function storeInit() {
  try {
    if (!navigator.storage || !navigator.storage.getDirectory) return;
    try { await navigator.storage.persist(); } catch { }
    STORE.dir = await (await navigator.storage.getDirectory()).getDirectoryHandle('hh_captures', { create: true });
  } catch (e) { console.warn('disk storage unavailable, captures stay in memory', e); STORE.dir = null; }
}
async function storeWrite(name, data) { const fh = await STORE.dir.getFileHandle(name, { create: true }); const w = await fh.createWritable(); await w.write(data); await w.close(); return fh.getFile(); }
async function persist(rec) {
  if (!STORE.dir) return { ...rec, nAnn: rec.anns.length };
  try {
    // time-ordered unique key: two open tabs (or a reload) can never overwrite each other's captures
    const key = String(Date.now()).padStart(14, '0') + Math.random().toString(36).slice(2, 6) + '_' + rec.name; STORE.seq++;
    const rgb = await storeWrite(key + '.rgb.png', rec.rgb), sem = await storeWrite(key + '.sem.png', rec.sem), ins = await storeWrite(key + '.ins.png', rec.ins);
    await storeWrite(key + '.json', JSON.stringify({ name: rec.name, meta: rec.meta, anns: rec.anns, g: rec.g }));
    return { name: rec.name, rgb, sem, ins, meta: rec.meta, anns: null, nAnn: rec.anns.length, g: rec.g, key };
  } catch (e) { console.warn('could not store capture on disk, keeping it in memory', e); return { ...rec, nAnn: rec.anns.length }; }
}
// A capture's files, robustly: the File snapshot taken at capture time stops being readable if the file was replaced or
// removed (another tab, Clear elsewhere, browser storage cleanup); then the file is re-opened by key, and a capture whose
// files are really gone is reported (null) instead of breaking the whole export or training.
async function recPart(r, k) {
  const b = r[k]; if (!b) return null;
  try { await b.slice(0, 1).arrayBuffer(); return b; } catch (e) {
    if (!r.key || !STORE.dir) return null;
    try { const f = await (await STORE.dir.getFileHandle(r.key + '.' + k + '.png')).getFile(); r[k] = f; return f; } catch { return null; }
  }
}
async function recParts(r) { const [rgb, sem, ins] = await Promise.all(['rgb', 'sem', 'ins'].map(k => recPart(r, k))); return rgb && sem && ins ? { rgb, sem, ins } : null; }
function dropLost(lost) { if (!lost.length) return; const set = new Set(lost); for (let i = dataset.length - 1; i >= 0; i--) if (set.has(dataset[i])) dataset.splice(i, 1); updateDatasetUI(); }
async function annsOf(r) { if (r.anns) return r.anns; try { const f = await (await STORE.dir.getFileHandle(r.key + '.json')).getFile(); return JSON.parse(await f.text()).anns; } catch { return []; } }
async function storeClear() { if (!STORE.dir) return; try { const root = await navigator.storage.getDirectory(); await root.removeEntry('hh_captures', { recursive: true }); STORE.dir = await root.getDirectoryHandle('hh_captures', { create: true }); STORE.seq = 0; } catch (e) { console.warn(e); } }
async function storeRestore() {
  if (!STORE.dir) return 0;
  const keys = []; for await (const [n] of STORE.dir.entries()) if (n.endsWith('.json') && !n.startsWith('_')) keys.push(n.slice(0, -5));
  keys.sort(); let ok = 0;
  for (const key of keys) {
    try {
      const j = JSON.parse(await (await (await STORE.dir.getFileHandle(key + '.json')).getFile()).text());
      const f = async (x) => (await STORE.dir.getFileHandle(key + x)).getFile();
      dataset.push({ name: j.name, rgb: await f('.rgb.png'), sem: await f('.sem.png'), ins: await f('.ins.png'), meta: j.meta, anns: null, nAnn: j.anns.length, g: j.g, key }); ok++;
      STORE.seq = Math.max(STORE.seq, parseInt(key, 10) || 0);
    } catch { }
  }
  try { const t = JSON.parse(await (await (await STORE.dir.getFileHandle('_truth.json')).getFile()).text()); for (const [k, v] of t) truth.set(k, v); } catch { }
  return ok;
}
const maskRT = new THREE.WebGLRenderTarget(64, 64, { samples: 0, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter, generateMipmaps: false });
function prepareCapture(cam) {
  // full detail for every plot the camera can see
  const fr = new THREE.Frustum().setFromProjectionMatrix(new THREE.Matrix4().multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse));
  const bb = new THREE.Box3();
  for (const p of plots) { const d = plotDay(p); bb.min.set(p.cx - p.Lx / 2 - 0.3, 0, p.cz - p.Lz / 2 - 0.3); bb.max.set(p.cx + p.Lx / 2 + 0.3, (d ? d.height : 0) + 0.3, p.cz + p.Lz / 2 + 0.3); if (fr.intersectsBox(bb)) { if (p.dirty) { p.lod = 0; buildPlot(p); } applyLOD(p, 0, true); } else if (p.dirty) { p.lod = 1; buildPlot(p); } }
}
function hideForCapture() { const hidden = [drone.g, ...OVERLAYS]; const v = hidden.map(o => o.visible); hidden.forEach(o => o.visible = false); for (const p of plots) p.pick.visible = false; return () => hidden.forEach((o, i) => o.visible = v[i]); }
const CAPC = document.createElement('canvas');
// Captures are rendered at view.rgbSS× and area-averaged down, like a camera's optical low-pass + demosaic: thin awns,
// blade edges and specular glints then integrate over the pixel instead of aliasing into speckle.
const SSC = document.createElement('canvas');
function renderRGB(cam, Wd, Hd) {
  const old = new THREE.Vector2(); renderer.getSize(old); const pr = renderer.getPixelRatio();
  const ss = clamp(Math.round(view.rgbSS || 1), 1, Math.max(1, Math.floor(Math.min(renderer.capabilities.maxTextureSize, 8192) / Math.max(Wd, Hd))));
  updateShadowCamAt(cam); renderer.setPixelRatio(1); renderer.setSize(Wd * ss, Hd * ss, false); renderer.render(scene, cam);
  const c = CAPC; if (c.width !== Wd || c.height !== Hd) { c.width = Wd; c.height = Hd; } const g2 = c.getContext('2d', { willReadFrequently: true }); g2.clearRect(0, 0, Wd, Hd);
  if (ss > 1) { // exact box filter: halve with smoothing until the target size is reached
    let src = renderer.domElement, w = Wd * ss, h = Hd * ss;
    while (w > Wd) { const nw = Math.max(Wd, w >> 1), nh = Math.max(Hd, h >> 1); if (nw === Wd) break; SSC.width = nw; SSC.height = nh; const gs = SSC.getContext('2d'); gs.imageSmoothingEnabled = true; gs.imageSmoothingQuality = 'high'; gs.drawImage(src, 0, 0, w, h, 0, 0, nw, nh); src = SSC; w = nw; h = nh; }
    g2.imageSmoothingEnabled = true; g2.imageSmoothingQuality = 'high'; g2.drawImage(src, 0, 0, w, h, 0, 0, Wd, Hd);
  } else g2.drawImage(renderer.domElement, 0, 0, Wd, Hd);
  renderer.setPixelRatio(pr); renderer.setSize(old.x, old.y, false); return c;
}
function updateShadowCamAt(cam) { shadowDirty(); _lastSh.set(1e9, 0, 0); const c0 = groundHit(cam, 0, 0); const f = c0 || cam.position; let half = Math.max(4, footprint(Math.max(1, cam.position.y)).w * 0.75); if (c0) { const ds = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([x, y]) => groundHit(cam, x, y)).filter(Boolean).map(g => Math.hypot(g.x - f.x, g.z - f.z)); if (ds.length === 4) half = clamp(Math.max(...ds) * 1.15, 4, 40); } Object.assign(sun.shadow.camera, { left: -half, right: half, top: half, bottom: -half }); sun.shadow.camera.updateProjectionMatrix(); sun.target.position.set(f.x, 0, f.z); sun.position.copy(sunDir).multiplyScalar(30).add(sun.target.position); }
// Ear labels. Three steps give clean, annotator-style instance masks that line up with the anti-aliased RGB:
// 1. heads are drawn as their smooth envelope (earEnvelope), not as individual spikelets;
// 2. the ID buffer is rendered at view.maskSS× and reduced by per-pixel majority vote (no MSAA blending of IDs);
// 3. a second, occluder-free pass gives each ear's full (amodal) outline; thin occluders that cut a visible ear
//    (a leaf blade or culm a few pixels wide) are closed within that outline, and specks below 4 px are dropped.
function renderIdPass(cam, Ws, Hs, headsOnly) {
  const saved = [], colBackup = [], geoBackup = [], vis = []; const hidden = [sky, clouds, rain, drone.g, ...OVERLAYS]; const hv = hidden.map(o => o.visible);
  scene.traverse(o => { if (!(o.isMesh || o.isInstancedMesh || o.isLine || o.isPoints)) return; saved.push([o, o.material]);
    if (o.isInstancedMesh && o.userData.part) {
      const e = o.userData.part; const lab = e.role === 'head' || (e.role === 'awn' && view.exAwns); o.material = MASK_INST;
      if (e.role === 'head') { if (!e.envGeo) e.envGeo = shareGeo(earEnvelope(e.crop), e.info); geoBackup.push([o, o.geometry]); o.geometry = e.envGeo; }
      if (headsOnly && !lab) { vis.push([o, o.visible]); o.visible = false; }
      const ic = o.instanceColor; if (!colBackup.find(x => x[0] === ic)) { colBackup.push([ic, ic.array.slice()]); if (lab) ic.array.set(e.ids.subarray(0, ic.array.length)); else ic.array.fill(0); ic.needsUpdate = true; }
    } else { o.material = MASK_FLAT; if (headsOnly) { vis.push([o, o.visible]); o.visible = false; } } });
  hidden.forEach(o => o.visible = false);
  const bg = scene.background, fog = scene.fog; scene.background = new THREE.Color(0, 0, 0); scene.fog = null; const sh = renderer.shadowMap.enabled; renderer.shadowMap.enabled = false;
  const px = new Uint8Array(Ws * Hs * 4);
  try { maskRT.setSize(Ws, Hs); renderer.setRenderTarget(maskRT); renderer.setClearColor(0x000000, 1); for (let pass = 0; pass < 2; pass++) { renderer.clear(); renderer.render(scene, cam); } renderer.setRenderTarget(null);
    renderer.readRenderTargetPixels(maskRT, 0, 0, Ws, Hs, px); }
  finally { // always put the scene back, even if a render or read failed
    renderer.setRenderTarget(null); renderer.shadowMap.enabled = sh; scene.background = bg; scene.fog = fog;
    for (const [o, m] of saved) o.material = m; for (const [o, g] of geoBackup) o.geometry = g; for (const [o, v] of vis) o.visible = v;
    for (const [ic, arr] of colBackup) { ic.array.set(arr); ic.needsUpdate = true; } hidden.forEach((o, i) => o.visible = hv[i]); }
  const out = new Uint32Array(Ws * Hs); for (let y = 0; y < Hs; y++) { const sy = Hs - 1 - y; for (let x = 0; x < Ws; x++) { const i = (sy * Ws + x) * 4; out[y * Ws + x] = px[i] | (px[i + 1] << 8) | (px[i + 2] << 16); } }
  return out;
}
function downsampleIds(src, Ws, Wd, Hd, ss) { // per-pixel majority over ss×ss samples; a tie with background goes to the ear
  if (ss === 1) return src; const out = new Uint32Array(Wd * Hd), v = new Uint32Array(ss * ss), c = new Uint8Array(ss * ss);
  for (let y = 0; y < Hd; y++) for (let x = 0; x < Wd; x++) {
    let n = 0; for (let j = 0; j < ss; j++) for (let i = 0; i < ss; i++) { const id = src[(y * ss + j) * Ws + x * ss + i]; let k = 0; while (k < n && v[k] !== id) k++; if (k === n) { v[n] = id; c[n++] = 0; } c[k]++; }
    let best = 0, bc = -1; for (let k = 0; k < n; k++) if (c[k] > bc || (c[k] === bc && v[k] !== 0)) { best = v[k]; bc = c[k]; }
    out[y * Wd + x] = best;
  }
  return out;
}
// Annotators label an ear when enough of it is visible; ears hidden for the most part behind leaves or other ears
// are left out. view.exMinVis: minimum visible fraction of the ear's full (amodal) outline to keep its label.
function dropHidden(vis, amo, minVis) {
  if (!(minVis > 0)) return vis; const nv = new Map(), na = new Map();
  for (let q = 0; q < vis.length; q++) { const v = vis[q], a = amo[q]; if (v) nv.set(v, (nv.get(v) || 0) + 1); if (a) na.set(a, (na.get(a) || 0) + 1); }
  const drop = new Set(); for (const [id, n] of nv) { const a = na.get(id) || n; if (n < minVis * a) drop.add(id); }
  if (!drop.size) return vis; const out = vis.slice(); for (let q = 0; q < out.length; q++) if (drop.has(out[q])) out[q] = 0; return out;
}
function refineIds(vis, amo, Wd, Hd, r) {
  const box = new Map(); for (let q = 0; q < Wd * Hd; q++) { const v = vis[q]; if (!v) continue; const x = q % Wd, y = (q / Wd) | 0; let b = box.get(v); if (!b) box.set(v, b = [x, y, x, y]); else { if (x < b[0]) b[0] = x; if (x > b[2]) b[2] = x; if (y < b[1]) b[1] = y; if (y > b[3]) b[3] = y; } }
  const out = vis.slice();
  const maxF = (a, w, h, rr, horiz) => { const o = new Uint8Array(w * h); for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { let m = 0; for (let d = -rr; d <= rr && !m; d++) { const xx = horiz ? x + d : x, yy = horiz ? y : y + d; if (xx >= 0 && yy >= 0 && xx < w && yy < h) m = a[yy * w + xx]; } o[y * w + x] = m; } return o; };
  for (const [id, b] of box) {
    if (r > 0) { // morphological closing of the visible mask, limited to the ear's own amodal outline
      const x0 = Math.max(0, b[0] - r), y0 = Math.max(0, b[1] - r), x1 = Math.min(Wd - 1, b[2] + r), y1 = Math.min(Hd - 1, b[3] + r), w = x1 - x0 + 1, h = y1 - y0 + 1;
      const m = new Uint8Array(w * h); for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) m[y * w + x] = vis[(y0 + y) * Wd + x0 + x] === id ? 1 : 0;
      const dil = maxF(maxF(m, w, h, r, true), w, h, r, false); const inv = dil.map(v => 1 - v); const ero = maxF(maxF(inv, w, h, r, true), w, h, r, false);
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const q = (y0 + y) * Wd + x0 + x; if (!ero[y * w + x] && out[q] === 0 && amo[q] === id) out[q] = id; }
    }
  }
  // drop specks: connected pieces of an ear smaller than 4 px
  const seen = new Uint8Array(Wd * Hd), stack = [], comp = [];
  for (let q0 = 0; q0 < Wd * Hd; q0++) { const id = out[q0]; if (!id || seen[q0]) continue; comp.length = 0; stack.push(q0); seen[q0] = 1;
    while (stack.length) { const q = stack.pop(); comp.push(q); const x = q % Wd; for (const nq of [q - 1, q + 1, q - Wd, q + Wd]) { if (nq < 0 || nq >= Wd * Hd || seen[nq] || out[nq] !== id) continue; if ((nq === q - 1 && x === 0) || (nq === q + 1 && x === Wd - 1)) continue; seen[nq] = 1; stack.push(nq); } }
    if (comp.length < 4) for (const q of comp) out[q] = 0; }
  return out;
}
function renderMaskPixels(cam, Wd, Hd, gsdMM) {
  const maxS = Math.floor(Math.min(renderer.capabilities.maxTextureSize, 8192) / Math.max(Wd, Hd)); const ss = clamp(Math.round(view.maskSS || 1), 1, Math.max(1, maxS));
  const Ws = Wd * ss, Hs = Hd * ss;
  const vis = downsampleIds(renderIdPass(cam, Ws, Hs, false), Ws, Wd, Hd, ss);
  const r = gsdMM > 0 ? clamp(Math.round(view.maskCloseMM / (2 * gsdMM)), 0, 12) : 0; // closes gaps up to maskCloseMM wide
  if (!r) return refineIds(vis, vis, Wd, Hd, 0);
  const amo = downsampleIds(renderIdPass(cam, Ws, Hs, true), Ws, Wd, Hd, ss);
  return dropHidden(refineIds(vis, amo, Wd, Hd, r), amo, view.exMinVis);
}
function analyseIds(ids, Wd, Hd, minPx) {
  const inst = new Map();
  for (let y = 0; y < Hd; y++) for (let x = 0; x < Wd; x++) { const v = ids[y * Wd + x]; if (!v) continue; let s = inst.get(v); if (!s) { s = { id: v, x0: x, y0: y, x1: x, y1: y, area: 0 }; inst.set(v, s); } s.area++; if (x < s.x0) s.x0 = x; if (x > s.x1) s.x1 = x; if (y < s.y0) s.y0 = y; if (y > s.y1) s.y1 = y; }
  const keep = new Map(); for (const [k, s] of inst) if (s.area >= minPx) keep.set(k, s);
  for (const s of keep.values()) { s.runs = []; s.open = -1; } let prev = 0;
  for (let x = 0; x < Wd; x++) for (let y = 0; y < Hd; y++) { const k = x * Hd + y; let v = ids[y * Wd + x]; if (!keep.has(v)) v = 0; if (v !== prev) { if (prev) { const s = keep.get(prev); s.runs.push([s.open, k]); } if (v) keep.get(v).open = k; prev = v; } }
  if (prev) { const s = keep.get(prev); s.runs.push([s.open, Wd * Hd]); }
  for (const s of keep.values()) { const counts = []; let last = 0; for (const [a, b] of s.runs) { counts.push(a - last, b - a); last = b; } counts.push(Wd * Hd - last); s.rle = counts; delete s.runs; delete s.open; }
  return keep;
}
const plotOfId = (v) => (v >> 18) - 1;
const CRC_T = (() => { const t = new Uint32Array(256); for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; } return t; })();
function crc32(buf) { let c = 0xffffffff; for (let i = 0; i < buf.length; i++) c = CRC_T[(c ^ buf[i]) & 255] ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0; }
async function pngRGB(Wd, Hd, rgb) {
  const raw = new Uint8Array((Wd * 3 + 1) * Hd); for (let y = 0; y < Hd; y++) raw.set(rgb.subarray(y * Wd * 3, (y + 1) * Wd * 3), y * (Wd * 3 + 1) + 1);
  let z; if (typeof CompressionStream !== 'undefined') z = new Uint8Array(await new Response(new Blob([raw]).stream().pipeThrough(new CompressionStream('deflate'))).arrayBuffer()); else return null;
  const chunk = (type, data) => { const b = new Uint8Array(12 + data.length); const dv = new DataView(b.buffer); dv.setUint32(0, data.length); for (let i = 0; i < 4; i++) b[4 + i] = type.charCodeAt(i); b.set(data, 8); dv.setUint32(8 + data.length, crc32(b.subarray(4, 8 + data.length))); return b; };
  const ihdr = new Uint8Array(13); const dv = new DataView(ihdr.buffer); dv.setUint32(0, Wd); dv.setUint32(4, Hd); ihdr.set([8, 2, 0, 0, 0], 8);
  return new Blob([new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', ihdr), chunk('IDAT', z), chunk('IEND', new Uint8Array(0))], { type: 'image/png' });
}
const canvasPng = (c) => new Promise(res => c.toBlob(res, 'image/png'));
async function encodeRGB(img, x0, y0, Wd, Hd, fullW) { const rgb = new Uint8Array(Wd * Hd * 3); for (let y = 0; y < Hd; y++) for (let x = 0; x < Wd; x++) { const s = ((y0 + y) * fullW + x0 + x) * 4, t = (y * Wd + x) * 3; rgb[t] = img[s]; rgb[t + 1] = img[s + 1]; rgb[t + 2] = img[s + 2]; } return pngRGB(Wd, Hd, rgb); }
const MEM_LIMIT = 1.2e9; // bytes of captures kept in memory when disk storage is unavailable
function memBytes() { let b = 0; for (const r of dataset) if (!r.key) b += r.rgb.size + r.sem.size + r.ins.size; return b; }
function canopyAt(x, z) { for (const p of plots) if (Math.abs(x - p.cx) <= p.Lx / 2 && Math.abs(z - p.cz) <= p.Lz / 2) { const d = plotDay(p); return d && d.bbch >= 10 ? d.height : 0; } return 0; }
function groundHit(cam, ndcX, ndcY) { const v = new THREE.Vector3(ndcX, ndcY, 0.5).unproject(cam).sub(cam.position).normalize(); if (v.y > -1e-3) return null; const t = -cam.position.y / v.y; return cam.position.clone().addScaledVector(v, t); }
// random capW × capH windows of the full frame whose centre looks at the trial (real photos are cut the same way)
function pickWindows(cam, n) {
  const fw = view.frameW, fh = view.frameH, cw = Math.min(view.capW, fw), ch = Math.min(view.capH, fh); const a = missionArea(), out = [];
  for (let k = 0; k < n; k++) { let best = null;
    for (let t = 0; t < 24; t++) { const x = Math.round(Math.random() * (fw - cw)), y = Math.round(Math.random() * (fh - ch)); const g = groundHit(cam, (x + cw / 2) / fw * 2 - 1, 1 - (y + ch / 2) / fh * 2); best = { x, y, w: cw, h: ch }; if (g && g.x > a.x0 && g.x < a.x1 && g.z > a.z0 && g.z < a.z1) break; }
    out.push(best); }
  return out;
}
// Photographic degradation measured on the user's photos (view.q): Gaussian blur (σ px), sensor noise (σ in 8-bit
// levels) and a JPEG round-trip at the same quality, so simulated pixels carry the same softness and artefacts.
const QCAN = document.createElement('canvas');
// Real drone photos vary from frame to frame: the drone moves and shakes during the exposure (motion blur), focus and
// exposure drift, the lens darkens the corners and fringes colours. Each training photo gets its own random draw around
// the matched camera (view.q), so the model meets that mess in training. Geometry stays exact: the masks are the
// unblurred ears, as an annotator would draw them.
const U_ = (a, b) => a + Math.random() * (b - a);
function messyQ(q) {
  return Object.assign({}, q, {
    blur: Math.max(0, (q.blur || 0) * U_(0.6, 1.8) + (Math.random() < 0.25 ? U_(0.3, 1.2) : 0)),
    noise: Math.max(0, (q.noise || 2) * U_(0.7, 1.6)),
    jpeg: q.jpeg > 0 ? Math.round(clamp(q.jpeg + U_(-12, 8), 50, 97)) : (Math.random() < 0.5 ? Math.round(U_(75, 95)) : 0),
    motion: Math.random() < 0.45 ? { len: U_(1, Math.random() < 0.2 ? 9 : 4), ang: U_(0, Math.PI) } : null,
    gain: U_(0.8, 1.2), gamma: U_(0.9, 1.1), wb: [U_(0.95, 1.05), U_(0.97, 1.03), U_(0.93, 1.07)],
    vig: Math.random() < 0.7 ? U_(0.05, 0.35) : 0, ca: Math.random() < 0.5 ? U_(0.3, 1.5) : 0,
  });
}
async function degrade(d, W, H, q) {
  if (q.motion && q.motion.len > 0.6) {   // linear motion blur along a random direction (box kernel, bilinear taps)
    const src = Uint8ClampedArray.from(d), n = Math.max(2, Math.ceil(q.motion.len)), cx = Math.cos(q.motion.ang), cy = Math.sin(q.motion.ang);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { let a0 = 0, a1 = 0, a2 = 0;
      for (let k = 0; k < n; k++) { const t = (k / (n - 1) - 0.5) * q.motion.len, sx = clamp(Math.round(x + cx * t), 0, W - 1), sy = clamp(Math.round(y + cy * t), 0, H - 1), j = (sy * W + sx) * 4; a0 += src[j]; a1 += src[j + 1]; a2 += src[j + 2]; }
      const o = (y * W + x) * 4; d[o] = a0 / n; d[o + 1] = a1 / n; d[o + 2] = a2 / n; } }
  if (q.blur > 0.05) { const r = Math.ceil(q.blur * 3), k = []; let ks = 0; for (let i = -r; i <= r; i++) { const v = Math.exp(-0.5 * (i / q.blur) ** 2); k.push(v); ks += v; } for (let i = 0; i < k.length; i++) k[i] /= ks;
    const tmp = new Float32Array(W * H * 3);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) for (let c = 0; c < 3; c++) { let a = 0; for (let i = -r; i <= r; i++) a += k[i + r] * d[(y * W + clamp(x + i, 0, W - 1)) * 4 + c]; tmp[(y * W + x) * 3 + c] = a; }
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) for (let c = 0; c < 3; c++) { let a = 0; for (let i = -r; i <= r; i++) a += k[i + r] * tmp[(clamp(y + i, 0, H - 1) * W + x) * 3 + c]; d[(y * W + x) * 4 + c] = a; } }
  if (q.ca > 0.1 || q.vig > 0.01 || (q.gain && Math.abs(q.gain - 1) > 0.01) || q.wb) {   // colour fringing, vignetting, exposure, white balance
    const src = q.ca > 0.1 ? Uint8ClampedArray.from(d) : null, mx = W / 2, my = H / 2, r2 = mx * mx + my * my, g = q.gain || 1, wb = q.wb || [1, 1, 1], gm = q.gamma || 1;
    const lut = new Uint8ClampedArray(256 * 3); for (let c = 0; c < 3; c++) for (let v = 0; v < 256; v++) lut[c * 256 + v] = 255 * Math.pow(Math.min(1, v / 255 * g * wb[c]), gm);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const o = (y * W + x) * 4, dx = x - mx, dy = y - my, rr = (dx * dx + dy * dy) / r2;
      if (src) { const s = q.ca * Math.sqrt(rr), ux = dx / (Math.hypot(dx, dy) || 1), uy = dy / (Math.hypot(dx, dy) || 1);   // red outwards, blue inwards (lateral CA)
        const jr = (clamp(Math.round(y + uy * s), 0, H - 1) * W + clamp(Math.round(x + ux * s), 0, W - 1)) * 4, jb = (clamp(Math.round(y - uy * s), 0, H - 1) * W + clamp(Math.round(x - ux * s), 0, W - 1)) * 4;
        d[o] = src[jr]; d[o + 2] = src[jb + 2]; }
      const v = 1 - (q.vig || 0) * rr * rr * 1.6;
      for (let c = 0; c < 3; c++) d[o + c] = lut[c * 256 + d[o + c]] * v; } }
  if (q.sharp > 0.02) { const src = Float32Array.from(d), k = [0.27, 0.46, 0.27], tmp = new Float32Array(W * H * 3);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) for (let c = 0; c < 3; c++) { let a = 0; for (let i = -1; i <= 1; i++) a += k[i + 1] * src[(y * W + clamp(x + i, 0, W - 1)) * 4 + c]; tmp[(y * W + x) * 3 + c] = a; }
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) for (let c = 0; c < 3; c++) { let a = 0; for (let i = -1; i <= 1; i++) a += k[i + 1] * tmp[(clamp(y + i, 0, H - 1) * W + x) * 3 + c]; const j = (y * W + x) * 4 + c; d[j] = clamp(src[j] + q.sharp * (src[j] - a), 0, 255); } }
  if (q.noise > 0.05) for (let i = 0; i < W * H; i++) { const n = gaussR() * q.noise; for (let c = 0; c < 3; c++) d[i * 4 + c] = clamp(d[i * 4 + c] + n * 0.6 + gaussR() * q.noise * 0.55, 0, 255); }
  if (q.jpeg > 0 && q.jpeg < 100) { QCAN.width = W; QCAN.height = H; const g = QCAN.getContext('2d', { willReadFrequently: true }); g.putImageData(new ImageData(d, W, H), 0, 0);
    const b = await new Promise(res => QCAN.toBlob(res, 'image/jpeg', q.jpeg / 100)); if (b) { const bm = await createImageBitmap(b); g.drawImage(bm, 0, 0); bm.close && bm.close(); d.set(g.getImageData(0, 0, W, H).data); } }
}
function gaussR() { let u = 0; while (!u) u = Math.random(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(TAU * Math.random()); }
async function capture(extra = {}) {
  const t0 = performance.now();
  if (!STORE.dir && memBytes() > MEM_LIMIT) throw new Error(`memory full (${(memBytes() / 1e9).toFixed(1)} GB of captures held in this tab because this page cannot use disk storage). Download the dataset or train now, then Clear — or use https://harvest-hawk.atkhan.info in Chrome, where captures go to disk`);
  if (view.randHour) { view.hour = 8 + Math.random() * 9; updateEnvironment(); }
  const cam = dcamPose(new THREE.PerspectiveCamera());
  if (view.messy) { cam.rotateX((Math.random() - 0.5) * 6 * DEG); cam.rotateY((Math.random() - 0.5) * 6 * DEG); cam.rotateZ((Math.random() - 0.5) * 8 * DEG); cam.updateMatrixWorld(); }
  const wins = view.frameW > 0 ? pickWindows(cam, Math.max(1, view.winPerShot)) : [null];
  for (let wi = 0; wi < wins.length; wi++) {
    const win = wins[wi];
    if (win) cam.setViewOffset(view.frameW, view.frameH, win.x, win.y, win.w, win.h); else cam.clearViewOffset();
    cam.updateProjectionMatrix(); cam.updateMatrixWorld();
    await captureView(cam, extra, win, wins.length > 1 ? wi : -1);
  }
  snapPlotTruth(); if (STORE.dir) storeWrite('_truth.json', JSON.stringify([...truth])).catch(() => { });
  flash(); updateDatasetUI(); D.lastCapMs = performance.now() - t0;
}
async function captureView(cam, extra, win, wi) {
  const Wd = win ? win.w : view.capW, Hd = win ? win.h : view.capH;
  U.uTime.value += 0.3 + Math.random();
  prepareCapture(cam); const restore = hideForCapture();
  const gsd = footprint(Math.max(0.05, cam.position.y)).w / camW() * 1000;
  const gc = groundHit(cam, 0, 0) || cam.position; const hC = canopyAt(gc.x, gc.z); const gsdC = gsd * Math.max(0.05, cam.position.y - hC) / Math.max(0.05, cam.position.y);
  // gusts: each photo catches the canopy at its own wind strength, so heads lean and cross each other differently
  const wind0 = U.uWind.value, wdir0 = U.uWindDir.value.clone();
  if (view.messy) { U.uWind.value = wind0 * U_(0.5, 1.6) + U_(0, 0.6); const a = U_(0, TAU); U.uWindDir.value.set(Math.cos(a), Math.sin(a)); }
  const rgbC = renderRGB(cam, Wd, Hd); const ids = renderMaskPixels(cam, Wd, Hd, gsdC); restore(); U.uWind.value = wind0; U.uWindDir.value.copy(wdir0);
  const img = rgbC.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, Wd, Hd).data;
  const qx = view.messy ? messyQ(view.q) : view.q; await degrade(img, Wd, Hd, qx);
  const w = wday(); const grp = extra.group ? `_a${extra.group.alt.toFixed(1).replace('.', 'p')}` : '';
  const base = `${ymd(w.date)}${grp}_m${String(extra.mission ?? 0).padStart(2, '0')}_wp${String(extra.wp ?? dataset.length).padStart(3, '0')}${wi >= 0 ? '_w' + wi : ''}`;
  const tiles = []; const T = view.tile;
  if (T && T < Wd) { for (let ty = 0; ty + T <= Hd; ty += T) for (let tx = 0; tx + T <= Wd; tx += T) tiles.push([tx, ty, T, T, `${base}_patch_${ty / T}_${tx / T}`]); }
  else tiles.push([0, 0, Wd, Hd, base]);
  const vf = vfov(); const fy = camH() / 2 / Math.tan(vf / 2 * DEG); const ox = win ? win.x : 0, oy = win ? win.y : 0;
  for (const [tx, ty, tw, th, name] of tiles) {
    const sub = new Uint32Array(tw * th); for (let y = 0; y < th; y++) sub.set(ids.subarray((ty + y) * Wd + tx, (ty + y) * Wd + tx + tw), y * tw);
    const keep = analyseIds(sub, tw, th, view.exMinPx);
    const sem = new Uint8Array(tw * th * 3), ins = new Uint8Array(tw * th * 3);
    for (let q = 0; q < tw * th; q++) { const v = sub[q]; if (v && keep.has(v)) { const pi = plotOfId(v); const cls = LABELS[S.CROPS[plots[pi].over.crop].cls].rgb; sem[q * 3] = cls[0]; sem[q * 3 + 1] = cls[1]; sem[q * 3 + 2] = cls[2]; ins[q * 3] = v & 255; ins[q * 3 + 1] = (v >> 8) & 255; ins[q * 3 + 2] = (v >> 16) & 255; } }
    const anns = [...keep.values()].map(s => { const pi = plotOfId(s.id); const cls = LABELS[S.CROPS[plots[pi].over.crop].cls]; return { category_id: cls.id, plot: plots[pi].name, instance_color: s.id, bbox: [s.x0, s.y0, s.x1 - s.x0 + 1, s.y1 - s.y0 + 1], area: s.area, iscrowd: 0, segmentation: { size: [th, tw], counts: s.rle } }; });
    const plotsIn = [...new Set(anns.map(a => a.plot))];
    const meta = { file: name + '.png', width: tw, height: th, tile: tiles.length > 1 ? { x: tx, y: ty, full_width: Wd, full_height: Hd } : null, date: ymd(w.date), hour: +view.hour.toFixed(2), mission: extra.mission ?? null, waypoint: extra.wp ?? null,
      frame: win ? { width: view.frameW, height: view.frameH, x: win.x, y: win.y } : null,
      flight_group: extra.group ? { altitude_m: extra.group.alt, real_gsd_ground_mm: +extra.group.gsd.toFixed(3), real_images: extra.group.n } : null,
      quality: { blur_px: +qx.blur.toFixed(2), sharpen: qx.sharp || 0, noise: +qx.noise.toFixed(2), jpeg: qx.jpeg, motion_blur_px: qx.motion ? +qx.motion.len.toFixed(2) : 0, exposure_gain: qx.gain ? +qx.gain.toFixed(3) : 1, vignetting: qx.vig ? +qx.vig.toFixed(3) : 0, colour_fringe_px: qx.ca ? +qx.ca.toFixed(2) : 0 },
      drone: { position: D.pos.toArray().map(v => +v.toFixed(3)), yaw_deg: +(D.yaw / DEG).toFixed(2), gimbal_pitch_deg: view.gimbal, altitude_agl_m: +D.pos.y.toFixed(3) },
      camera: { hfov_deg: view.hfov, vfov_deg: +vf.toFixed(3), fx: +fy.toFixed(3), fy: +fy.toFixed(3), cx: camW() / 2 - ox - tx, cy: camH() / 2 - oy - ty, gsd_ground_mm: +gsd.toFixed(3), gsd_canopy_mm: +gsdC.toFixed(3), canopy_height_m: +hC.toFixed(3), position: cam.position.toArray().map(v => +v.toFixed(4)), quaternion: cam.quaternion.toArray().map(v => +v.toFixed(5)) },
      weather: { T: +w.T.toFixed(1), rain_mm: +w.rain.toFixed(1), wind_ms: +w.wind.toFixed(1), cloud: +w.cloud.toFixed(2) }, ears_in_image: anns.length, plots_in_view: plotsIn };
    dataset.push(await persist({ name, rgb: await encodeRGB(img, tx, ty, tw, th, Wd) || await canvasPng(rgbC), sem: await pngRGB(tw, th, sem), ins: await pngRGB(tw, th, ins), meta, anns, g: gIdx }));
  }
}
const truth = new Map(); // key date|plot -> row
function snapPlotTruth() {
  for (const p of plots) { const d = plotDay(p); const key = gIdx + '|' + p.name; if (truth.has(key)) continue; const o = p.over;
    truth.set(key, { date: ymd(W[gIdx].date), plot: p.name, row: p.row, col: p.col, crop: o.crop, label: S.CROPS[o.crop].cls, x_m: +p.cx.toFixed(2), z_m: +p.cz.toFixed(2), len_m: p.Lx, width_m: p.Lz, seed_rate: o.seedRate, N_total: Ntotal(o), fungicide_sprays: fungCode(o.fung), irrigated: o.irrigation.mode === 'auto' ? 1 : 0, pgr: (o.pgr.gs31 ? 1 : 0) + (o.pgr.gs37 ? 1 : 0), herbicide: (o.herb.autumn ? 1 : 0) + (o.herb.spring ? 1 : 0), insecticide: o.insecticide ? 1 : 0, var_height: o.variety.height, var_resist: o.variety.resistance,
      bbch: d ? +d.bbch.toFixed(1) : '', height_m: d ? +d.height.toFixed(3) : '', plants_m2: d ? +d.plants.toFixed(1) : '', ears_m2: d && d.bbch >= 51 ? +d.spikes.toFixed(1) : '', grains_per_ear: d ? +d.gps.toFixed(1) : '', tgw_g: d ? +d.tgw.toFixed(1) : '', nni: d ? +d.nni.toFixed(3) : '', water_ks: d ? +d.ksS.toFixed(3) : '', disease_sev: d ? +d.sev.toFixed(3) : '', fhb: d ? +d.fhb.toFixed(3) : '', lodged: d ? +d.lodged.toFixed(3) : '', weeds_m2: d ? +d.weeds.toFixed(1) : '',
      yield_t_ha_proj: d ? +d.yield.toFixed(2) : '', yield_t_ha_final: p.sim ? +p.sim.days[p.sim.days.length - 1].yield.toFixed(2) : '' }); }
}
function csv(rows) { if (!rows.length) return ''; const h = Object.keys(rows[0]); return h.join(',') + '\n' + rows.map(r => h.map(k => { const v = r[k]; return typeof v === 'string' && /[,"]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v; }).join(',')).join('\n') + '\n'; }
let downloads = null;
(async () => { try { if (window.claude && window.claude.use) downloads = await window.claude.use('downloads'); } catch { downloads = null; } })();
async function saveFile(name, blob) {
  if (downloads) { try { await downloads.save({ filename: name, data: blob }); return true; } catch (e) { setStatus(e && e.code === 'declined' ? 'Download declined.' : 'Download failed: ' + (e && (e.message || e.code))); return false; } }
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = name; document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 4000); return true;
}
function setStatus(t) { $('exStatus').textContent = t; }
// Streams the dataset into a stored (uncompressed) Zip64 file on disk instead of building it in memory,
// so multi-GB surveys can be downloaded. PNGs are already compressed, so storing them costs almost nothing.
class ZipStream {
  constructor(w) { this.w = w; this.off = 0; this.cd = []; }
  async add(path, data) {
    const name = new TextEncoder().encode(path); const buf = data instanceof Uint8Array ? data : new Uint8Array(await data.arrayBuffer());
    const crc = crc32(buf); const h = new Uint8Array(30 + name.length); const v = new DataView(h.buffer);
    v.setUint32(0, 0x04034b50, true); v.setUint16(4, 45, true); v.setUint16(6, 0x0800, true); v.setUint16(12, 0x21, true);
    v.setUint32(14, crc, true); v.setUint32(18, buf.length, true); v.setUint32(22, buf.length, true); v.setUint16(26, name.length, true); h.set(name, 30);
    this.cd.push({ name, crc, size: buf.length, off: this.off }); await this.w.write(h); await this.w.write(buf); this.off += h.length + buf.length;
  }
  async finish() {
    const cdStart = this.off; const parts = []; let cdLen = 0;
    for (const e of this.cd) {
      const big = e.off > 0xfffffffe; const ex = big ? 12 : 0; const h = new Uint8Array(46 + e.name.length + ex); const v = new DataView(h.buffer);
      v.setUint32(0, 0x02014b50, true); v.setUint16(4, 45, true); v.setUint16(6, 45, true); v.setUint16(8, 0x0800, true); v.setUint16(14, 0x21, true);
      v.setUint32(16, e.crc, true); v.setUint32(20, e.size, true); v.setUint32(24, e.size, true); v.setUint16(28, e.name.length, true); v.setUint16(30, ex, true);
      v.setUint32(42, big ? 0xffffffff : e.off, true); h.set(e.name, 46);
      if (big) { v.setUint16(46 + e.name.length, 1, true); v.setUint16(48 + e.name.length, 8, true); v.setBigUint64(50 + e.name.length, BigInt(e.off), true); }
      parts.push(h); cdLen += h.length;
      if (parts.length >= 512) { await this.w.write(new Blob(parts)); parts.length = 0; }
    }
    if (parts.length) await this.w.write(new Blob(parts));
    const n = this.cd.length, z64 = n > 65534 || cdStart > 0xfffffffe || cdLen > 0xfffffffe; const end = cdStart + cdLen;
    if (z64) {
      const r = new Uint8Array(76); const v = new DataView(r.buffer);
      v.setUint32(0, 0x06064b50, true); v.setBigUint64(4, 44n, true); v.setUint16(12, 45, true); v.setUint16(14, 45, true); v.setBigUint64(24, BigInt(n), true); v.setBigUint64(32, BigInt(n), true); v.setBigUint64(40, BigInt(cdLen), true); v.setBigUint64(48, BigInt(cdStart), true);
      v.setUint32(56, 0x07064b50, true); v.setBigUint64(64, BigInt(end), true); v.setUint32(72, 1, true); await this.w.write(r);
    }
    const e = new Uint8Array(22); const v = new DataView(e.buffer); v.setUint32(0, 0x06054b50, true);
    v.setUint16(8, z64 ? 0xffff : n, true); v.setUint16(10, z64 ? 0xffff : n, true); v.setUint32(12, z64 ? 0xffffffff : cdLen, true); v.setUint32(16, z64 ? 0xffffffff : cdStart, true);
    await this.w.write(e); await this.w.close();
  }
}
async function downloadDataset() {
  if (!(navigator.storage && navigator.storage.getDirectory)) return downloadDatasetMem();
  $('dlBtn').disabled = true; if (STORE.ready) { setStatus('Loading saved captures…'); await STORE.ready; }
  if (!dataset.length) { $('dlBtn').disabled = false; setStatus('No images yet — fly a mission or press Capture.'); return; }
  setStatus('Packing…');
  try {
    const root = await navigator.storage.getDirectory(); const fh = await root.getFileHandle('hh_export.zip', { create: true }); const zw = new ZipStream(await fh.createWritable());
    const Q = []; const zip = { file: (n, d) => Q.push([n, d]) };
    const flushQ = async () => { while (Q.length) { const [n, d] = Q.shift(); await zw.add(n, typeof d === 'string' ? new TextEncoder().encode(d) : d); } };
    const coco = { info: { description: 'HarvestHawk — synthetic cereal trial drone survey', date_created: new Date().toISOString() }, categories: Object.values(LABELS).map(l => ({ id: l.id, name: l.name, supercategory: 'ear', color: l.rgb })), images: [], annotations: [] };
    let aid = 1; const lost = [], names = new Set(); const recs = dataset.slice(); let packed = 0;
    for (let i = 0; i < recs.length; i++) { const r = recs[i]; const P = await recParts(r); if (!P) { lost.push(r); continue; } packed++; if (i % 25 === 0) setStatus(`Packing ${i + 1} / ${recs.length}…`);
      let nm = r.name; for (let k = 2; names.has(nm); k++) nm = `${r.name}_${k}`; names.add(nm);   // never two zip entries with one name
      zip.file(`images/${nm}.png`, P.rgb); zip.file(`masks/${nm}.png`, P.sem); zip.file(`instances/${nm}.png`, P.ins); zip.file(`meta/${nm}.json`, JSON.stringify(Object.assign({}, r.meta, { file: nm + '.png' }), null, 1)); coco.images.push({ id: i + 1, file_name: `images/${nm}.png`, width: r.meta.width, height: r.meta.height, date: r.meta.date }); for (const a of await annsOf(r)) coco.annotations.push(Object.assign({ id: aid++, image_id: i + 1 }, a));  await flushQ(); if (i % 50 === 49) setStatus(`Packing ${i + 1} / ${dataset.length}…`); }
    zip.file('annotations_coco.json', JSON.stringify(coco));
    zip.file('plots.csv', csv([...truth.values()]));
    zip.file('images.csv', csv(recs.filter(r => !lost.includes(r)).map(r => ({ file: r.meta.file, date: r.meta.date, mission: r.meta.mission, waypoint: r.meta.waypoint, x: r.meta.drone.position[0], y_alt: r.meta.drone.position[1], z: r.meta.drone.position[2], yaw_deg: r.meta.drone.yaw_deg, gsd_mm: r.meta.camera.gsd_ground_mm, ears: r.meta.ears_in_image, plots: r.meta.plots_in_view.join(' ') }))));
    zip.file('label_classes.json', JSON.stringify(Object.values(LABELS).map(l => ({ name: l.name, png_index: l.rgb })), null, 1));
    zip.file('trial_design.json', JSON.stringify({ global: gcfg, field: { rows: view.rows, cols: view.cols, plot_len_m: view.plotX, plot_width_m: view.plotZ, path_x_m: view.pathX, path_z_m: view.pathZ }, plots: plots.map(p => ({ plot: p.name, row: p.row, col: p.col, x: p.cx, z: p.cz, ...p.over })) }, null, 1));
    zip.file('README.txt', 'HarvestHawk drone survey of a synthetic cereal trial.\nimages/     RGB (PNG)\nmasks/      semantic: ear pixels in class colour on black (wheat F7C703, barley EC7172, rye E043D9, triticale 08EF3B)\ninstances/  24-bit id = R + 256 G + 65536 B; plot index = (id >> 18) - 1\nmeta/       per-image drone pose, camera intrinsics, GSD, weather, plots in view\nannotations_coco.json  boxes + uncompressed column-major RLE, each with its plot\nplots.csv   per-plot ground truth per survey date (BBCH, ears/m2, height, stresses, projected and final yield)\nimages.csv  flight log\nCoordinates: metres, x east, y up, z south; field centred at origin.\nAwns ' + (view.exAwns ? 'included in' : 'excluded from') + ' ear masks. Masks follow the smooth ear outline (envelope of the spikelets), rendered at ' + view.maskSS + 'x supersampling with per-pixel majority vote. Occluded ear parts are not labelled, except gaps under occluders narrower than ' + view.maskCloseMM + ' mm (culms, awns, leaf edges), closed within the ear outline. meta/ camera.gsd_ground_mm is the ground resolution at ground level.\n');
    await flushQ(); await zw.finish(); const blob = await fh.getFile(); const n = packed;
    const fname = `harvesthawk_${n}img.zip`; setStatus(`Ready (${(blob.size / 1e6).toFixed(1)} MB) — saving…`);
    if (await saveFile(fname, blob)) setStatus(`Saved ${fname}${lost.length ? ` — ${lost.length} capture(s) whose files were no longer in browser storage were left out and removed from the list` : ''}`);
    dropLost(lost);
  } catch (e) { console.error(e); setStatus('Packing failed: ' + e.message); }
  $('dlBtn').disabled = false;
}
async function downloadDatasetMem() {
  if (!dataset.length) { setStatus('No images yet — fly a mission or press Capture.'); return; }
  $('dlBtn').disabled = true; setStatus('Packing…');
  try {
    const zip = new window.JSZip();
    const coco = { info: { description: 'HarvestHawk — synthetic cereal trial drone survey', date_created: new Date().toISOString() }, categories: Object.values(LABELS).map(l => ({ id: l.id, name: l.name, supercategory: 'ear', color: l.rgb })), images: [], annotations: [] };
    let aid = 1;
    dataset.forEach((r, i) => { zip.file(`images/${r.name}.png`, r.rgb); zip.file(`masks/${r.name}.png`, r.sem); zip.file(`instances/${r.name}.png`, r.ins); zip.file(`meta/${r.name}.json`, JSON.stringify(r.meta, null, 1)); coco.images.push({ id: i + 1, file_name: `images/${r.name}.png`, width: r.meta.width, height: r.meta.height, date: r.meta.date }); for (const a of (r.anns || [])) coco.annotations.push(Object.assign({ id: aid++, image_id: i + 1 }, a)); });
    zip.file('annotations_coco.json', JSON.stringify(coco));
    zip.file('plots.csv', csv([...truth.values()]));
    zip.file('images.csv', csv(dataset.map(r => ({ file: r.meta.file, date: r.meta.date, mission: r.meta.mission, waypoint: r.meta.waypoint, x: r.meta.drone.position[0], y_alt: r.meta.drone.position[1], z: r.meta.drone.position[2], yaw_deg: r.meta.drone.yaw_deg, gsd_mm: r.meta.camera.gsd_ground_mm, ears: r.meta.ears_in_image, plots: r.meta.plots_in_view.join(' ') }))));
    zip.file('label_classes.json', JSON.stringify(Object.values(LABELS).map(l => ({ name: l.name, png_index: l.rgb })), null, 1));
    zip.file('trial_design.json', JSON.stringify({ global: gcfg, field: { rows: view.rows, cols: view.cols, plot_len_m: view.plotX, plot_width_m: view.plotZ, path_x_m: view.pathX, path_z_m: view.pathZ }, plots: plots.map(p => ({ plot: p.name, row: p.row, col: p.col, x: p.cx, z: p.cz, ...p.over })) }, null, 1));
    zip.file('README.txt', 'HarvestHawk drone survey of a synthetic cereal trial.\nimages/     RGB (PNG)\nmasks/      semantic: ear pixels in class colour on black (wheat F7C703, barley EC7172, rye E043D9, triticale 08EF3B)\ninstances/  24-bit id = R + 256 G + 65536 B; plot index = (id >> 18) - 1\nmeta/       per-image drone pose, camera intrinsics, GSD, weather, plots in view\nannotations_coco.json  boxes + uncompressed column-major RLE, each with its plot\nplots.csv   per-plot ground truth per survey date (BBCH, ears/m2, height, stresses, projected and final yield)\nimages.csv  flight log\nCoordinates: metres, x east, y up, z south; field centred at origin.\nAwns ' + (view.exAwns ? 'included in' : 'excluded from') + ' ear masks. Masks follow the smooth ear outline (envelope of the spikelets), rendered at ' + view.maskSS + 'x supersampling with per-pixel majority vote. Occluded ear parts are not labelled, except gaps under occluders narrower than ' + view.maskCloseMM + ' mm (culms, awns, leaf edges), closed within the ear outline. meta/ camera.gsd_ground_mm is the ground resolution at ground level.\n');
    const blob = await zip.generateAsync({ type: 'blob', compression: 'DEFLATE', compressionOptions: { level: 3 } });
    const fname = `harvesthawk_${dataset.length}img.zip`; setStatus(`Ready (${(blob.size / 1e6).toFixed(1)} MB) — saving…`);
    if (await saveFile(fname, blob)) setStatus(`Saved ${fname}`);
  } catch (e) { console.error(e); setStatus('Packing failed: ' + e.message); }
  $('dlBtn').disabled = false;
}
function updateDatasetUI() { const n = dataset.length, a = dataset.reduce((s, r) => s + (r.nAnn ?? r.anns.length), 0); const mb = dataset.reduce((s, r) => s + r.rgb.size + r.sem.size + r.ins.size, 0) / 1e6; $('dsInfo').textContent = (STORE.dir ? '' : '⚠ Captures are held in memory (this page cannot use disk storage; large surveys may stop at ~1.2 GB). ') + (n ? `${n} images · ${a.toLocaleString()} ear instances · ${mb.toFixed(1)} MB` : 'No images captured yet'); $('tDs').textContent = n; }
function flash() { const f = $('flash'); f.classList.remove('on'); void f.offsetWidth; f.classList.add('on'); }

// ================================================================ HUD, plot list, charts
function meter(id, v, txt, bad) { const el = $(id); el.querySelector('i').style.width = (clamp(v, 0, 1) * 100).toFixed(0) + '%'; el.querySelector('i').style.background = bad ? 'var(--warn)' : 'var(--ok)'; el.querySelector('b').textContent = txt; }
function updateHUD() {
  const w = wday(); const p = plots[sel]; const d = plotDay(p);
  $('hDate').textContent = dateStr(w.date); $('dayLbl').textContent = dateStr(w.date);
  $('hCrop').textContent = `${p.name} · ${S.CROPS[p.over.crop].name}`; $('hTreat').textContent = plotLabel(p);
  if (!d) { $('hBbch').textContent = 'not sown'; $('hStage').textContent = 'Sowing ' + dateStr(p.sim.sowDate); $('hDas').textContent = ''; ['mH', 'mPl', 'mSh', 'mG', 'mT', 'mY'].forEach(k => $(k).textContent = '–'); }
  else {
    $('hBbch').textContent = 'BBCH ' + Math.floor(d.bbch); $('hStage').textContent = d.stage; $('hDas').textContent = `${d.das} days after sowing · ${fmt(d.tu)} °Cd`;
    $('mH').textContent = fmt(d.height * 100) + ' cm'; $('mPl').textContent = fmt(d.plants); $('mSh').textContent = fmt(d.bbch < 45 ? d.shoots : d.spikes); $('mShL').textContent = d.bbch < 45 ? 'shoots / m²' : 'ears / m²';
    $('mG').textContent = fmt(d.gps, 1); $('mT').textContent = fmt(d.tgw, 1); $('mY').textContent = fmt(d.yield, 1);
    meter('sW', d.ksS, fmt(d.ksS * 100) + '%', d.ksS < 0.7); meter('sN', clamp(d.nni / 1.2, 0, 1), fmt(d.nni, 2), d.nni < 0.85 || d.nni > 1.15); meter('sD', d.sev, fmt(d.sev * 100) + '%', d.sev > 0.1); meter('sL', d.lodged, fmt(d.lodged * 100) + '%', d.lodged > 0.05); meter('sWe', clamp(d.weeds / 150, 0, 1), fmt(d.weeds) + '/m²', d.weeds > 20);
  }
  $('wT').textContent = `${fmt(w.T, 1)} °C (${fmt(w.Tmin)}…${fmt(w.Tmax)})`; $('wR').textContent = `${fmt(w.rain, 1)} mm`; $('wW').textContent = `${fmt(w.wind, 1)} m/s, gust ${fmt(w.gust)}`; $('wC').textContent = `${fmt(w.cloud * 100)}%`;
  const flags = []; if (w.heat) flags.push('heat wave'); if (w.drought) flags.push('drought spell'); if (w.gust > 18) flags.push('storm'); $('wF').textContent = flags.join(' · ');
}
const CLS_HEX = { wheat: '#F7C703', barley: '#EC7172', rye: '#E043D9', triticale: '#08EF3B' };
function buildPlotList() {
  const ul = $('plotList'); ul.innerHTML = '';
  plots.forEach((p, i) => { const li = document.createElement('li'); li.tabIndex = 0; li.dataset.i = i; li.innerHTML = '<i></i><b></b><span></span><em></em>'; li.querySelector('i').style.background = CLS_HEX[S.CROPS[p.over.crop].cls]; li.querySelector('b').textContent = p.name; li.querySelector('span').textContent = plotLabel(p); li.onclick = () => selectPlot(i, true); li.onkeydown = (e) => { if (e.key === 'Enter') selectPlot(i, true); }; ul.appendChild(li); });
  refreshPlotList();
}
function refreshPlotList() { document.querySelectorAll('#plotList li').forEach(li => { const p = plots[+li.dataset.i]; if (!p) return; const d = plotDay(p); li.querySelector('em').textContent = d ? 'BBCH ' + Math.floor(d.bbch) : '—'; li.classList.toggle('on', +li.dataset.i === sel); li.querySelector('i').style.background = CLS_HEX[S.CROPS[p.over.crop].cls]; li.querySelector('span').textContent = plotLabel(p); }); }
function selectPlot(i, focus) {
  sel = clamp(i, 0, plots.length - 1); ctrlRefresh.forEach(f => f()); refreshPlotList(); updateHUD(); drawCharts(); renderEvents(); updateEnvironment();
  $('selTitle').textContent = `Selected plot — ${plots[sel].name}`;
  if (focus && view.camMode === 'orbit') { const p = plots[sel]; const d = new THREE.Vector3().subVectors(camera.position, controls.target); controls.target.set(p.cx, 0.4, p.cz); const len = Math.min(d.length(), 5); camera.position.copy(controls.target).add(d.setLength(len)); }
  if (view.area === 'sel') showMission();
}
function renderEvents() { const ul = $('events'); ul.innerHTML = ''; const p = plots[sel]; if (!p || !p.sim) return; const seen = new Set(); for (const e of p.sim.events) { const key = e.type + e.label; if (['irr', 'storm', 'lodge'].includes(e.type) && seen.has(e.type + e.i)) continue; seen.add(key); const li = document.createElement('li'); li.className = 'ev ' + e.type; const d = p.sim.days[Math.min(e.i, p.sim.days.length - 1)]; li.innerHTML = '<span></span><time></time>'; li.querySelector('span').textContent = e.label; li.querySelector('time').textContent = d ? dateStr(d.date) : ''; li.onclick = () => setDay(p.sim.startGi + e.i); ul.appendChild(li); } }
const chartC = $('charts');
const TRACKS = [
  { key: 'bbch', label: 'BBCH (selected plot)', min: 0, max: 100, col: '#e2c46b' },
  { key: 'T', label: 'T mean °C · rain mm', min: -10, max: 30, col: '#ef8a5a', bars: 'rain', barMax: 30, barCol: '#6aa5e0', weather: true },
  { key: 'ksS', label: 'Water (Ks)', min: 0, max: 1, col: '#6aa5e0' },
  { key: 'nni', label: 'N index', min: 0, max: 1.4, col: '#9fcf6a', ref: 1 },
  { key: 'sev', label: 'Leaf disease', min: 0, max: 1, col: '#d9764a' },
  { key: 'yield', label: 'Projected yield t/ha', min: 0, max: 14, col: '#f2e7c4' }
];
function drawCharts() {
  if (!W) return; const dpr = Math.min(2, window.devicePixelRatio || 1); const Wc = chartC.clientWidth, Hc = chartC.clientHeight; if (!Wc || !Hc) return;
  chartC.width = Wc * dpr; chartC.height = Hc * dpr; const g = chartC.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, Wc, Hc);
  const n = W.length; const left = 8, right = 8, th = (Hc - 16) / TRACKS.length; const xs = (i) => left + (Wc - left - right) * i / (n - 1);
  const p = plots[sel]; const sd = p && p.sim; g.font = '11px Inter, system-ui, sans-serif';
  g.strokeStyle = 'rgba(255,255,255,0.06)'; g.fillStyle = 'rgba(232,234,223,0.45)';
  W.forEach((d, i) => { if (d.date.getUTCDate() === 1) { g.beginPath(); g.moveTo(xs(i), 0); g.lineTo(xs(i), Hc - 14); g.stroke(); g.fillText(d.date.toLocaleDateString('en-GB', { month: 'short', timeZone: 'UTC' }), xs(i) + 3, Hc - 3); } });
  if (sd) { g.fillStyle = 'rgba(226,196,107,0.06)'; g.fillRect(xs(sd.startGi), 0, xs(sd.startGi + sd.days.length - 1) - xs(sd.startGi), Hc - 14); }
  TRACKS.forEach((t, k) => {
    const y0 = 2 + k * th, y1 = y0 + th - 4; const ys = (v) => y1 - (y1 - y0) * clamp((v - t.min) / (t.max - t.min), 0, 1);
    const series = t.weather ? W.map((d, i) => [i, d]) : sd ? sd.days.map((d, i) => [sd.startGi + i, d]) : [];
    if (t.bars) { g.fillStyle = t.barCol; for (const [i, d] of series) { const v = d[t.bars] + (d.irr || 0); if (v > 0.5) { const h = (y1 - y0) * clamp(v / t.barMax, 0, 1); g.fillRect(xs(i), y1 - h, Math.max(1, xs(1) - xs(0) - 0.3), h); } } }
    if (t.ref != null) { g.strokeStyle = 'rgba(255,255,255,0.18)'; g.setLineDash([3, 3]); g.beginPath(); g.moveTo(left, ys(t.ref)); g.lineTo(Wc - right, ys(t.ref)); g.stroke(); g.setLineDash([]); }
    g.strokeStyle = t.col; g.lineWidth = 1.4; g.beginPath(); series.forEach(([i, d], j) => { const v = d[t.key]; j ? g.lineTo(xs(i), ys(v)) : g.moveTo(xs(i), ys(v)); }); g.stroke();
    g.fillStyle = 'rgba(232,234,223,0.7)'; g.fillText(t.label, left + 2, y0 + 10);
    const cd = t.weather ? W[gIdx] : plotDay(p); if (cd) { g.fillStyle = t.col; g.textAlign = 'right'; g.fillText(fmt(cd[t.key], t.key === 'bbch' || t.key === 'T' ? 0 : t.key === 'yield' ? 1 : 2), Wc - right - 2, y0 + 10); g.textAlign = 'left'; }
  });
  if (sd) for (const e of sd.events) { if (!['N', 'fung', 'herb', 'pgr', 'ins'].includes(e.type)) continue; const x = xs(sd.startGi + e.i); g.fillStyle = { N: '#9fcf6a', fung: '#d9764a', herb: '#b58fd6', pgr: '#e2c46b', ins: '#6ad6c4' }[e.type]; g.beginPath(); g.moveTo(x, 0); g.lineTo(x + 4, 6); g.lineTo(x - 4, 6); g.fill(); }
  for (const r of dataset) { if (r.g == null) continue; g.fillStyle = '#7fe0ff'; g.fillRect(xs(r.g) - 1, Hc - 18, 2, 4); }
  const x = xs(gIdx); g.strokeStyle = '#fff'; g.lineWidth = 1; g.beginPath(); g.moveTo(x, 0); g.lineTo(x, Hc - 14); g.stroke();
}
chartC.addEventListener('pointerdown', (ev) => { const r = chartC.getBoundingClientRect(); setDay(Math.round((ev.clientX - r.left - 8) / (r.width - 16) * (W.length - 1))); });

// ================================================================ controls
const MD = (doy) => { const d = new Date(Date.UTC(2025, 0, doy)); return String(d.getUTCMonth() + 1).padStart(2, '0') + '-' + String(d.getUTCDate()).padStart(2, '0'); };
const MDinv = (md) => { const [m, d] = md.split('-').map(Number); return Math.round((Date.UTC(2025, m - 1, d) - Date.UTC(2025, 0, 1)) / 864e5) + 1; };
const mdLabel = (md) => new Date(Date.UTC(2025, +md.slice(0, 2) - 1, +md.slice(3))).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', timeZone: 'UTC' });
const G = 'g', PL = 'p', V = 'v';
const SCHEMA = [
  ['selPlot', 'Selected plot', [
    { o: PL, k: 'crop', t: 'select', l: 'Crop', opts: () => Object.entries(S.CROPS).map(([k, v]) => [k, v.name]) },
    { o: PL, k: 'seedRate', t: 'range', l: 'Seed rate', min: 120, max: 600, step: 10, u: 'seeds/m²' },
    { o: PL, k: 'sowDOYshift', t: 'range', l: 'Sowing date shift', min: -30, max: 30, step: 1, u: 'd' },
    { o: PL, k: 'variety.height', t: 'range', l: 'Variety height', min: 0.75, max: 1.25, step: 0.01, u: '×' },
    { o: PL, k: 'variety.resistance', t: 'range', l: 'Disease resistance', min: 0, max: 1, step: 0.05 },
    { o: PL, k: 'variety.lodging', t: 'range', l: 'Lodging resistance', min: 0, max: 1, step: 0.05 },
    { o: PL, k: 'variety.earliness', t: 'range', l: 'Earliness', min: -2, max: 2, step: 0.5 },
    { o: PL, k: 'N.soil', t: 'range', l: 'Soil mineral N', min: 0, max: 150, step: 5, u: 'kg/ha' },
    { o: PL, k: 'N.tiller', t: 'range', l: 'N at tillering', min: 0, max: 150, step: 5, u: 'kg/ha' },
    { o: PL, k: 'N.gs31', t: 'range', l: 'N at stem elongation', min: 0, max: 150, step: 5, u: 'kg/ha' },
    { o: PL, k: 'N.flag', t: 'range', l: 'N at flag leaf', min: 0, max: 120, step: 5, u: 'kg/ha' },
    { o: PL, k: 'fung.t1', t: 'check', l: 'Fungicide T1 (BBCH 32)' }, { o: PL, k: 'fung.t2', t: 'check', l: 'Fungicide T2 (BBCH 39)' }, { o: PL, k: 'fung.t3', t: 'check', l: 'Fungicide T3 ear (BBCH 63)' },
    { o: PL, k: 'herb.autumn', t: 'check', l: 'Herbicide early' }, { o: PL, k: 'herb.spring', t: 'check', l: 'Herbicide spring' },
    { o: PL, k: 'weedSeedbank', t: 'range', l: 'Weed pressure', min: 0, max: 400, step: 10, u: '/m²' },
    { o: PL, k: 'insecticide', t: 'check', l: 'Aphid insecticide' }, { o: PL, k: 'pgr.gs31', t: 'check', l: 'Growth regulator BBCH 31' },
    { o: PL, k: 'irrigation.mode', t: 'select', l: 'Irrigation', opts: () => [['none', 'Rain-fed'], ['auto', 'Automatic']] },
    { o: PL, k: 'tawMul', t: 'range', l: 'Soil water capacity', min: 0.5, max: 1.5, step: 0.05, u: '×' }]],
  ['weather', 'Season & weather (whole field)', [
    { o: G, k: 'climate', t: 'select', l: 'Climate', opts: () => Object.entries(S.CLIMATES).map(([k, v]) => [k, v.name]) },
    { o: G, k: 'year', t: 'range', l: 'Harvest year', min: 2018, max: 2032, step: 1 },
    { o: G, k: 'seed', t: 'range', l: 'Weather & field seed', min: 1, max: 99, step: 1 },
    { o: G, k: 'soil', t: 'select', l: 'Soil', opts: () => Object.entries(S.SOILS).map(([k, v]) => [k, v.name]) },
    { o: G, k: 'tempOffset', t: 'range', l: 'Temperature offset', min: -4, max: 5, step: 0.25, u: '°C' },
    { o: G, k: 'rainFactor', t: 'range', l: 'Rainfall', min: 0, max: 2, step: 0.05, u: '×' },
    { o: G, k: 'windMean', t: 'range', l: 'Mean wind', min: 0.5, max: 12, step: 0.5, u: 'm/s', dflt: () => S.CLIMATES[gcfg.climate].wind },
    { o: G, k: 'cloudBias', t: 'range', l: 'Cloudiness bias', min: -0.5, max: 0.5, step: 0.05 },
    { o: G, k: 'heatwave.on', t: 'check', l: 'Heat wave' }, { o: G, k: 'heatwave.start', t: 'md', l: '· starts', show: 'heatwave.on' }, { o: G, k: 'heatwave.days', t: 'range', l: '· duration', min: 2, max: 14, step: 1, u: 'd', show: 'heatwave.on' }, { o: G, k: 'heatwave.dT', t: 'range', l: '· intensity', min: 3, max: 14, step: 0.5, u: '°C', show: 'heatwave.on' },
    { o: G, k: 'drought.on', t: 'check', l: 'Drought spell' }, { o: G, k: 'drought.start', t: 'md', l: '· from', show: 'drought.on' }, { o: G, k: 'drought.end', t: 'md', l: '· to', show: 'drought.on' },
    { o: G, k: 'storm.on', t: 'check', l: 'Storm event' }, { o: G, k: 'storm.date', t: 'md', l: '· date', show: 'storm.on' }, { o: G, k: 'storm.gust', t: 'range', l: '· gusts', min: 12, max: 34, step: 1, u: 'm/s', show: 'storm.on' }]],
  ['scene', 'Scene', [
    { o: V, k: 'hour', t: 'range', l: 'Time of day', min: 4, max: 21, step: 0.25, u: 'h', live: 'env' },
    { o: V, k: 'windScale', t: 'range', l: 'Wind motion', min: 0, max: 2.5, step: 0.05, u: '×', live: 'env' },
    { o: V, k: 'lean', t: 'range', l: 'Culm & ear lean (from heading)', min: 0, max: 2, step: 0.05, u: '×', live: 'geo' },
    { o: V, k: 'precip', t: 'check', l: 'Show rain', live: 'env' }, { o: V, k: 'shadows', t: 'check', l: 'Shadows', live: 'lod' }, { o: V, k: 'dynRes', t: 'check', l: 'Adaptive resolution (keeps it smooth)' },
    { o: V, k: 'quality', t: 'select', l: 'Render quality', opts: () => [['perf', 'Performance'], ['bal', 'Balanced'], ['max', 'Maximum']], live: 'q' },
    { o: V, k: 'lod0', t: 'range', l: 'Full-detail radius', min: 2, max: 30, step: 1, u: 'm', live: 'lod' },
    { o: V, k: 'lod1', t: 'range', l: 'Medium-detail radius', min: 5, max: 60, step: 1, u: 'm', live: 'lod' }]]
];
const getO = (o) => o === G ? gcfg : o === PL ? (plots[sel] ? plots[sel].over : null) : view;
const getP = (o, path) => path.split('.').reduce((a, k) => a == null ? a : a[k], getO(o));
const setP = (o, path, v) => { const ks = path.split('.'); let a = getO(o); for (let i = 0; i < ks.length - 1; i++) a = a[ks[i]]; a[ks[ks.length - 1]] = v; };
const ctrlRefresh = [];
function buildControls() {
  for (const [hostId, title, items] of SCHEMA) {
    const host = $(hostId);
    for (const it of items) {
      const row = document.createElement('label'); row.className = 'row ' + it.t; const name = document.createElement('span'); name.textContent = it.l; const val = document.createElement('output'); let inp;
      if (it.t === 'select') { inp = document.createElement('select'); for (const [v, n] of it.opts()) { const o = document.createElement('option'); o.value = v; o.textContent = n; inp.appendChild(o); } }
      else if (it.t === 'check') { inp = document.createElement('input'); inp.type = 'checkbox'; }
      else { inp = document.createElement('input'); inp.type = 'range'; if (it.t === 'md') { inp.min = 1; inp.max = 365; inp.step = 1; } else { inp.min = it.min; inp.max = it.max; inp.step = it.step; } }
      inp.id = 'c_' + it.o + '_' + it.k.replace(/\./g, '_');
      const refresh = () => { if (!getO(it.o)) return; let v = getP(it.o, it.k); if (v == null && it.dflt) v = it.dflt(); if (it.t === 'check') inp.checked = !!v; else if (it.t === 'md') { inp.value = MDinv(v); val.textContent = mdLabel(v); } else { inp.value = v; if (it.t === 'range') val.textContent = (+v).toFixed(it.step < 0.1 ? 2 : it.step < 1 ? 1 : 0).replace(/\.00?$/, '') + (it.u ? ' ' + it.u : ''); } if (it.show) { const [pk, pv] = it.show.split('='); const sv = getP(it.o, pk); row.hidden = pv ? sv !== pv : !sv; } };
      const onChange = () => {
        const v = it.t === 'check' ? inp.checked : it.t === 'select' ? inp.value : it.t === 'md' ? MD(+inp.value) : +inp.value; setP(it.o, it.k, v);
        if (it.o === PL && it.k === 'crop') { const c = S.CROPS[v]; plots[sel].over.seedRate = c.seedRate; }
        if (it.o === G && it.k === 'climate') gcfg.windMean = null;
        ctrlRefresh.forEach(f => f());
        if (it.o === G) { if (it.k === 'seed') for (const p of plots) p.layout = buildLayout(p); if (it.k === 'soil') soilTexKey = ''; scheduleGlobal(); }
        else if (it.o === PL) { if (it.k === 'crop') { buildPlotList(); } schedulePlot(); }
        else if (it.live === 'q') { const Qs = { perf: [3, 80], bal: [5, 80], max: [12, 80] }[v]; view.lod0 = Qs[0]; view.lod1 = Qs[1]; ctrlRefresh.forEach(f => f()); }
        else if (it.live === 'geo') markAllDirty(); else if (it.live === 'env') updateEnvironment(); else if (it.live === 'lod') { for (const p of plots) applyLOD(p, p.lod, true); updateEnvironment(); }
      };
      inp.addEventListener(it.t === 'range' || it.t === 'md' ? 'input' : 'change', onChange);
      if (it.t === 'check') { row.classList.add('chk'); row.append(name, inp); } else if (it.t === 'select') row.append(name, inp); else row.append(name, val, inp);
      host.appendChild(row); ctrlRefresh.push(refresh); refresh();
    }
  }
}
// What each upload expects, shown before the file picker opens (once per button unless the user ticks "don't show")
const FMT = {
  mFiles: ['Your real crop photos', `<p>The drone photos you want segmented (and that the simulation is matched to).</p><ul>
    <li><b>Formats:</b> JPEG, PNG (TIFF/HEIC: convert first). Any size; tiles of 640–2048 px work well.</li>
    <li><b>One crop and one growth stage</b> per run (pick the crop above). Several flights/altitudes are fine.</li>
    <li><b>Keep the camera metadata</b> (DJI EXIF / XMP) if you can: altitude and focal length give the exact ground resolution. Without it, enter the camera and altitude, or it is estimated from the images.</li>
    <li>Use the plain photos, not images with drawn annotations or overlays.</li></ul>`],
  dataZip: ['Training dataset (.zip)', `<p>A labelled dataset in HarvestHawk's layout, e.g. one downloaded from <i>Simulator → Dataset → Download</i>:</p>
    <pre>dataset.zip
├─ images/      name.png        RGB photos (PNG or JPEG)
├─ instances/   name.png        instance masks, same base name and size
├─ masks/       name.png        (optional) semantic masks
└─ meta/        name.json       (optional) {"camera": {"gsd_canopy_mm": 0.8}}</pre>
    <ul><li>The folders can sit at the top of the zip or inside one folder.</li><li><b>Instance masks</b> are required: 24-bit id = R + 256·G + 65536·B per pixel, 0 = background, one id per ear.</li>
    <li>Semantic masks alone are not enough (touching ears could not be separated).</li>
    <li><code>meta/*.json</code> with the ground resolution lets training put every image at one ear-plane resolution.</li></ul>`],
  teImgs: ['Images to segment', `<ul><li>JPEG or PNG, any size. Your matched photos are added automatically by Auto-segment.</li>
    <li>The ground resolution is taken from the metadata, else from the match in the Simulator — same as in training.</li>
    <li>File names are kept: masks and labels in the download use the same base names.</li></ul>`],
  teMasks: ['Ground-truth masks (optional)', `<p>Only needed for accuracy scores (IoU, F1, count error). One PNG per image:</p><ul>
    <li><b>Same base name</b> as its image (<code>plot12.jpg</code> ↔ <code>plot12.png</code>) and the same size (other sizes are rescaled).</li>
    <li><b>Instance mask</b> (best): id = R + 256·G + 65536·B, 0 = background, one id per ear; <i>or</i></li>
    <li><b>Semantic mask</b>: ear pixels in the class colour on black — wheat <code>#F7C703</code>, barley <code>#EC7172</code>, rye <code>#E043D9</code>, triticale <code>#08EF3B</code> (or any non-black colour; touching ears then count as one).</li></ul>`],
  mdLoad: ['Trained model (.zip)', `<p>A model zip downloaded from <i>step 5 → Download model</i>:</p>
    <pre>YOLO:    best.onnx (runs in this browser), best.pt (GPU), harvesthawk_model.json
U-Net:   model.json + weights.bin (TensorFlow.js), harvesthawk_model.json</pre>
    <ul><li><code>harvesthawk_model.json</code> holds the working scale, ear-plane resolution and thresholds; without it defaults are used and results can be off.</li>
    <li>A bare Ultralytics <code>best.pt</code> is not enough on its own: export ONNX (<code>yolo export model=best.pt format=onnx dynamic=True</code>) and zip it as <code>best.onnx</code>.</li></ul>`],
};
let fmtBypass = false;
function bindFormatInfo() {
  for (const [id, [title, html]] of Object.entries(FMT)) {
    const inp = $(id); if (!inp) continue;
    inp.addEventListener('click', (e) => {
      if (fmtBypass) return; let skip = false; try { skip = localStorage.getItem('hh_fmt_' + id) === '1'; } catch { }
      if (skip) return; e.preventDefault();
      const dlg = $('fmtDlg'); $('fmtDlgT').textContent = title; $('fmtDlgBody').innerHTML = html; $('fmtDlgSkip').checked = false;
      dlg.onclose = () => { if ($('fmtDlgSkip').checked) { try { localStorage.setItem('hh_fmt_' + id, '1'); } catch { } }
        if (dlg.returnValue === 'go') { fmtBypass = true; try { inp.click(); } finally { fmtBypass = false; } } };
      dlg.returnValue = ''; dlg.showModal();
    });
  }
}
async function clearDataset() { view.dataSig = null; dataset.length = 0; truth.clear(); await storeClear(); updateDatasetUI(); drawCharts(); }
function bindR(id, key, after, lbl) { const el = $(id); const o = el.parentElement.querySelector('output'); const upd = () => { if (o) o.textContent = lbl ? lbl(view[key]) : view[key]; }; if (el.type === 'checkbox') el.checked = view[key]; else el.value = view[key]; upd(); el.addEventListener(el.tagName === 'SELECT' || el.type === 'checkbox' ? 'change' : 'input', () => { view[key] = el.type === 'checkbox' ? el.checked : el.tagName === 'SELECT' ? (isNaN(+el.value) ? el.value : +el.value) : +el.value; upd(); after && after(); }); }
function setCamMode(m) {
  view.camMode = m; controls.enabled = m === 'orbit'; document.querySelectorAll('[data-cam]').forEach(b => b.setAttribute('aria-pressed', b.dataset.cam === m));
  if (m === 'orbit') { camera.fov = 50; camera.up.set(0, 1, 0); camera.updateProjectionMatrix(); }
}
function setDroneUI() {
  const m = D.mode; $('tMode').textContent = { landed: 'On pad', takeoff: 'Taking off', manual: 'Manual', mission: 'Mission', rth: 'Returning home', landing: 'Landing' }[m] || m;
  $('btTake').disabled = m !== 'landed' || D.busy; $('btLand').disabled = m === 'landed' || D.busy; $('btHome').disabled = m === 'landed' || D.busy;
  $('btMis').disabled = D.busy; $('btCamp').disabled = D.busy; $('btAbort').disabled = !D.busy; $('btShot').disabled = m === 'landed' && !view.fast ? false : false;
}
function togglePlay() { playing = !playing; $('play').setAttribute('aria-pressed', playing); $('play').textContent = playing ? 'Pause' : 'Play'; }
function bindUI() {
  buildControls();
  $('day').addEventListener('input', (e) => setDay(+e.target.value)); $('play').onclick = togglePlay; $('prev').onclick = () => setDay(gIdx - 1); $('next').onclick = () => setDay(gIdx + 1);
  document.querySelectorAll('[data-jump]').forEach(b => b.onclick = () => { const p = plots[sel]; const t = +b.dataset.jump; const i = p.sim.days.findIndex(d => d.bbch >= t); if (i >= 0) setDay(p.sim.startGi + i); });
  document.querySelectorAll('[data-cam]').forEach(b => b.onclick = () => setCamMode(b.dataset.cam));
  const rebuild = () => { buildField(); showMission(); };
  bindR('fRows', 'rows', rebuild); bindR('fCols', 'cols', rebuild, v => v + ` (${view.rows * view.cols} plots)`); bindR('fLx', 'plotX', rebuild, v => v + ' m'); bindR('fLz', 'plotZ', rebuild, v => v + ' m');
  $('fRows').addEventListener('input', () => { $('fCols').dispatchEvent(new Event('input')); });
  bindR('fDesign', 'design', rebuild); bindR('fSeed', 'designSeed', rebuild);
  $('btShuffle').onclick = () => { view.designSeed = 1 + Math.floor(Math.random() * 999); $('fSeed').value = view.designSeed; $('fSeed').dispatchEvent(new Event('input')); };
  const mis = () => showMission();
  bindR('dAlt', 'alt', mis, v => v.toFixed(1) + ' m'); bindR('dSpeed', 'speed', mis, v => v.toFixed(1) + ' m/s'); bindR('dOvF', 'overlapF', mis, v => Math.round(v * 100) + '%'); bindR('dOvS', 'overlapS', mis, v => Math.round(v * 100) + '%');
  bindR('dFov', 'hfov', mis, v => v + '°'); bindR('dGim', 'gimbal', null, v => v + '°'); bindR('dArea', 'area', mis); bindR('dFast', 'fast'); bindR('dMessy', 'messy'); bindR('dRandH', 'randHour'); bindR('dAwn', 'exAwns'); bindR('dMaskSS', 'maskSS', null, v => v + '×'); bindR('dMaskClose', 'maskCloseMM', null, v => v ? v + ' mm' : 'off'); bindR('dMinPx', 'exMinPx', null, v => v + ' px');
  const pct = v => Math.round(v * 100) + '%', relayout = () => { for (const p of plots) p.layout = buildLayout(p); markAllDirty(); };
  bindR('dMinVis', 'exMinVis', null, v => v ? pct(v) : 'any'); bindR('dRgbSS', 'rgbSS', null, v => v + '×'); bindR('rEar', 'earModel', resetEarGeometry);
  bindR('rCanAO', 'canopyAO', updateEnvironment, pct); bindR('rMoss', 'moss', updateEnvironment, pct); bindR('rPathW', 'pathWeeds', relayout, pct); bindR('rPatch', 'weedPatch', relayout, pct); bindR('rEdge', 'edgeFrac', null, pct);
  bindR('dRes', 'capW', () => { view.capH = Math.round(view.capW * 0.75); showMission(); }, v => `${v} × ${Math.round(v * 0.75)}`);
  bindR('dTile', 'tile', null, v => v ? `${v} px patches` : 'full frames');
  bindR('dPip', 'pip', () => setCamMode(view.camMode));
  const dl = (v) => W ? dateStr(W[clamp(v, 0, W.length - 1)].date) : '';
  bindR('cFrom', 'campFrom', null, dl); bindR('cTo', 'campTo', null, dl); bindR('cEvery', 'campEvery', null, v => `every ${v} d`);
  $('btTake').onclick = takeoff; $('btLand').onclick = land; $('btHome').onclick = returnHome;
  $('btMis').onclick = () => runMission(); $('btCamp').onclick = () => runCampaign(); $('btAbort').onclick = () => { D.abort = true; };
  $('btShot').onclick = () => capture({ mission: 0 }); $('dlBtn').onclick = downloadDataset; $('clrBtn').onclick = async () => { await clearDataset(); setStatus('Cleared.'); };
  $('panelBtn').onclick = () => document.body.classList.toggle('panel-open');
  $('hudBtn').onclick = () => { const c = document.querySelector('.hud.a').classList.toggle('mini'); $('hudBtn').textContent = c ? 'More' : 'Less'; };
  canvas.addEventListener('pointerdown', (e) => { canvas._pd = [e.clientX, e.clientY]; });
  canvas.addEventListener('pointerup', (e) => { if (!canvas._pd || Math.hypot(e.clientX - canvas._pd[0], e.clientY - canvas._pd[1]) > 4 || view.camMode !== 'orbit') return; const r = canvas.getBoundingClientRect(); const ray = new THREE.Raycaster(); ray.setFromCamera(new THREE.Vector2((e.clientX - r.left) / r.width * 2 - 1, -(e.clientY - r.top) / r.height * 2 + 1), camera); const hits = ray.intersectObjects(plots.map(p => p.pick)); if (hits.length) selectPlot(hits[0].object.userData.plot, false); });
}

// ================================================================ PiP (drone camera feed)
const pipRT = new THREE.WebGLRenderTarget(384, 288, { type: THREE.HalfFloatType, samples: 2 });
const pipScene = new THREE.Scene(), pipCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
pipScene.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.MeshBasicMaterial({ map: pipRT.texture, depthTest: false, depthWrite: false })));
let pipN = 0;
function renderPip() {
  // drone feed: re-rendered into a small target every 4th frame, blitted to the corner every frame
  const r = canvas.getBoundingClientRect(); const pw = Math.min(340, r.width * 0.32), ph = pw * camH() / camW(); const pad_ = 12, yb = pad_ + 22;
  if (pipN++ % 4 === 0) { const cam = dcamPose(); const restore = hideForCapture(); renderer.setRenderTarget(pipRT); renderer.render(scene, cam); renderer.setRenderTarget(null); restore(); }
  renderer.autoClear = false; renderer.setScissorTest(true); const x = r.width - pw - pad_; renderer.setScissor(x, yb, pw, ph); renderer.setViewport(x, yb, pw, ph); renderer.render(pipScene, pipCam);
  renderer.setScissorTest(false); renderer.setViewport(0, 0, r.width, r.height); renderer.autoClear = true;
  const wrap = $('pipWrap'); wrap.style.width = pw + 'px'; wrap.style.height = ph + 'px'; wrap.style.bottom = yb + 'px';
}

// ================================================================ main loop
const clock = new THREE.Clock(); let fastSkip = 0, fpsAcc = 0, fpsN = 0, playAcc = 0;
function resize() { const r = canvas.parentElement.getBoundingClientRect(); renderer.setSize(r.width, r.height, false); camera.aspect = r.width / Math.max(1, r.height); camera.updateProjectionMatrix(); drawCharts(); }
new ResizeObserver(resize).observe(canvas.parentElement);
function updateTelemetry() { const fp = footprint(Math.max(0.1, D.pos.y)); $('tAlt').textContent = fmt(D.pos.y, 1) + ' m'; $('tSpd').textContent = fmt(D.vel.length(), 1) + ' m/s'; $('tBat').textContent = fmt(D.battery) + '%'; $('tGsd').textContent = fmt(fp.w / camW() * 1000, 2) + ' mm/px'; }
function updateFootprint() { const cam = dcamPose(); const ndc = [[-1, -1], [1, -1], [1, 1], [-1, 1]]; const a = footLine.geometry.attributes.position.array; const ray = new THREE.Ray(); ndc.forEach(([x, y], i) => { const v = new THREE.Vector3(x, y, 0.5).unproject(cam); ray.set(cam.position, v.sub(cam.position).normalize()); const t = ray.direction.y < -1e-3 ? (0.02 - ray.origin.y) / ray.direction.y : 30; const pt = ray.at(Math.min(t, 40), new THREE.Vector3()); a.set([pt.x, 0.03, pt.z], i * 3); }); footLine.geometry.attributes.position.needsUpdate = true; footLine.visible = D.mode !== 'landed'; }
function loop() {
  const dt = Math.min(0.1, clock.getDelta());
  if (!window.__pause && document.body.dataset.tab === 'sim') frame(dt);
  requestAnimationFrame(loop);
}
function frame(dt) {
  {
    U.uTime.value += dt; droneStep(dt); updateFootprint();
    if (view.camMode === 'drone') { dcamPose(camera); camera.aspect = canvas.clientWidth / Math.max(1, canvas.clientHeight); camera.fov = vfov(); camera.updateProjectionMatrix(); }
    else if (view.camMode === 'chase') { const back = new THREE.Vector3(-Math.cos(D.yaw), 0, Math.sin(D.yaw)); const want = D.pos.clone().addScaledVector(back, 2.2).add(new THREE.Vector3(0, 1.1, 0)); camera.position.lerp(want, Math.min(1, dt * 3)); camera.up.set(0, 1, 0); camera.lookAt(D.pos); camera.fov = 55; camera.updateProjectionMatrix(); }
    else controls.update();
    if (playing && !D.busy) { playAcc += dt; if (playAcc > 0.25 && !plots.some(p => p.dirty && p.lod < 2)) { playAcc = 0; if (gIdx >= W.length - 1) togglePlay(); else setDay(gIdx + 1); } }
    scheduler(D.busy ? 4 : 8); updateShadowCam();
    if (rain.visible) { const a = rain.geometry.attributes.position.array; for (let i = 0; i < RAIN_N; i++) { let y = a[i * 6 + 1] - dt * 9; if (y < 0) y += 20; a[i * 6 + 1] = y; a[i * 6 + 4] = y + 0.35; } rain.geometry.attributes.position.needsUpdate = true; rain.position.set(camera.position.x, 0, camera.position.z); }
    drone.g.visible = view.camMode !== 'drone';
    if (D.busy && view.fast && (fastSkip++ % 8)) return;   // fast capture: the photos render off-screen; redraw the view rarely
    renderer.render(scene, camera);
    const tris = renderer.info.render.triangles;
    const pipOn = view.pip && view.camMode !== 'drone' && D.mode !== 'landed'; $('pipWrap').hidden = !pipOn; if (pipOn) renderPip();
    fpsAcc += dt; fpsN++;
    if (fpsAcc > 1) {
      const fps = fpsN / fpsAcc; updateTelemetry();
      // dynamic resolution: keep the view smooth on weaker GPUs
      if (view.dynRes) { const target = fps < 35 ? prNow * 0.85 : fps > 55 ? prNow * 1.1 : prNow; const nr = clamp(target, PR_MAX * 0.5, PR_MAX); if (Math.abs(nr - prNow) > 0.02) { prNow = nr; renderer.setPixelRatio(prNow); resize(); } }
      $('fps').textContent = `${Math.round(fps)} fps · ${(tris / 1e6).toFixed(1)} M tris · ${Math.round(prNow * 100)}% res`; fpsAcc = 0; fpsN = 0;
    }
  }
}

// ================================================================ boot

// ================================================================ flight altitude / ground resolution of real images
// One source of truth for both the Simulator (matching) and Train & segment (testing):
//   1. photo metadata — DJI XMP RelativeAltitude + focal length (CalibratedFocalLength in px, else EXIF 35 mm
//      equivalent, else a known camera preset);
//   2. what the user tells us (camera + altitude, or mm/px);
//   3. otherwise an estimate from the image content, calibrated against renders of the matched crop and stage:
//      ear width (distance transform of ear-like pixels) and the radial power spectrum of the canopy texture.
// GSD is ground sampling distance at ground level (mm/px), as in the dataset meta.
const CAMS = { mavic3: ['DJI Mavic 3', 0.2666], p4rtk: ['DJI Phantom 4 RTK', 0.274], m3t: ['DJI Mavic 3T', 0.36], m30: ['DJI M30', 0.36], p1_35: ['DJI P1 35 mm', 0.125], p1_24: ['DJI P1 24 mm', 0.182], mini: ['DJI Mini 3/4 Pro', 0.37] };
const CAM_MODELS = [[/\bM3E\b|\bM3M\b|Mavic ?3 ?E|Mavic ?3 ?M|\bL2\b/i, 'mavic3'], [/FC6310|FC6360|Phantom ?4/i, 'p4rtk'], [/\bM3T\b|Mavic ?3 ?T/i, 'm3t'], [/\bM30T?\b/i, 'm30'], [/ZenmuseP1|Zenmuse ?P1/i, 'p1_35'], [/FC3582|FC8482|Mini ?[34]/i, 'mini']];
function exifTags(buf) { // minimal JPEG/EXIF reader: Model, FocalLength, FocalLengthIn35mmFilm, PixelX/YDimension
  const dv = new DataView(buf), out = {}; if (dv.byteLength < 4 || dv.getUint16(0) !== 0xFFD8) return out;
  let o = 2; while (o + 4 < dv.byteLength) { const mk = dv.getUint16(o), len = dv.getUint16(o + 2); if (mk === 0xFFE1 && dv.getUint32(o + 4) === 0x45786966) { const t = o + 10; try { readIfd(dv, t, out); } catch { } break; } if ((mk & 0xFF00) !== 0xFF00 || mk === 0xFFDA) break; o += 2 + len; }
  return out;
}
function readIfd(dv, t, out) {
  const le = dv.getUint16(t) === 0x4949, u16 = (q) => dv.getUint16(q, le), u32 = (q) => dv.getUint32(q, le);
  const walk = (ifd) => { const n = u16(t + ifd); for (let i = 0; i < n; i++) { const e = t + ifd + 2 + i * 12, tag = u16(e), type = u16(e + 2), cnt = u32(e + 4), vo = cnt * ([0, 1, 1, 2, 4, 8, 1, 1, 2, 4, 8, 4, 8][type] || 1) > 4 ? t + u32(e + 8) : e + 8;
      const val = () => type === 3 ? u16(vo) : type === 4 ? u32(vo) : type === 5 ? u32(vo) / Math.max(1, u32(vo + 4)) : type === 2 ? String.fromCharCode(...new Uint8Array(dv.buffer, vo, Math.max(0, cnt - 1))) : null;
      if (tag === 0x8769) walk(u32(e + 8)); else if (tag === 0x0110) out.model = val(); else if (tag === 0x920A) out.focal = val(); else if (tag === 0xA405) out.f35 = val(); else if (tag === 0xA002) out.pxW = val(); else if (tag === 0xA003) out.pxH = val(); } };
  walk(u32(t + 4));
}
async function imageMeta(file, w, h) { // -> { alt, gsd, src } or null
  try {
    const buf = await file.slice(0, 524288).arrayBuffer(); const txt = new TextDecoder('latin1').decode(buf); const ex = exifTags(buf);
    const num = (k) => { const m = new RegExp('drone-dji:' + k + '="?\\+?(-?[\\d.]+)').exec(txt) || new RegExp('<drone-dji:' + k + '>\\+?(-?[\\d.]+)').exec(txt); return m ? +m[1] : null; };
    const alt = num('RelativeAltitude'), pitch = num('GimbalPitchDegree'); if (!(alt > 0.5)) return { alt: null, model: ex.model || null, pitch };
    const fullW = ex.pxW || w, fpx = num('CalibratedFocalLength'); let gsd = null, how = '';
    if (fpx > 100) { gsd = alt * 1000 / (fpx * w / fullW); how = 'calibrated focal length'; }
    else if (ex.f35 > 5) { gsd = alt * 1000 * 43.27 / Math.hypot(w, h) / ex.f35; how = `${ex.f35} mm (35 mm eq.)`; }
    else { const c = CAM_MODELS.find(([re]) => re.test(txt)); if (c) { gsd = CAMS[c[1]][1] * alt * (fullW / w) * (w >= 3000 ? 1 : 1); how = CAMS[c[1]][0].split(' (')[0]; } }
    return gsd ? { alt, gsd, pitch, model: ex.model || null, src: `metadata: ${alt.toFixed(1)} m, ${how}` } : { alt, gsd: null, pitch, model: ex.model || null };
  } catch { return null; }
}
// --- content-based scale cues
function fft1(re, im, n) { for (let i = 1, j = 0; i < n; i++) { let b = n >> 1; for (; j & b; b >>= 1) j ^= b; j ^= b; if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; } }
  for (let len = 2; len <= n; len <<= 1) { const a = -2 * Math.PI / len, wr = Math.cos(a), wi = Math.sin(a); for (let i = 0; i < n; i += len) { let cr = 1, ci = 0; for (let k = 0; k < len / 2; k++) { const p = i + k, q = p + len / 2, tr = re[q] * cr - im[q] * ci, ti = re[q] * ci + im[q] * cr; re[q] = re[p] - tr; im[q] = im[p] - ti; re[p] += tr; im[p] += ti; const nr = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = nr; } } } }
const SPEC_N = 256, SPEC_BINS = 14, SPEC_F0 = 1 / 96, SPEC_F1 = 1 / 4.5; // top octave left out (JPEG, motion blur)
function spectrumShape(lum, N = SPEC_N, F0 = SPEC_F0, F1 = SPEC_F1, NB = SPEC_BINS) {
  let mean = 0; for (let i = 0; i < N * N; i++) mean += lum[i]; mean /= N * N;
  const re = new Float64Array(N * N), im = new Float64Array(N * N); for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) { const wv = (0.5 - 0.5 * Math.cos(TAU * x / (N - 1))) * (0.5 - 0.5 * Math.cos(TAU * y / (N - 1))); re[y * N + x] = (lum[y * N + x] - mean) * wv; }
  const rr = new Float64Array(N), ri = new Float64Array(N);
  for (let y = 0; y < N; y++) { for (let x = 0; x < N; x++) { rr[x] = re[y * N + x]; ri[x] = im[y * N + x]; } fft1(rr, ri, N); for (let x = 0; x < N; x++) { re[y * N + x] = rr[x]; im[y * N + x] = ri[x]; } }
  for (let x = 0; x < N; x++) { for (let y = 0; y < N; y++) { rr[y] = re[y * N + x]; ri[y] = im[y * N + x]; } fft1(rr, ri, N); for (let y = 0; y < N; y++) { re[y * N + x] = rr[y]; im[y * N + x] = ri[y]; } }
  const acc = new Float64Array(NB), cnt = new Float64Array(NB), l0 = Math.log(F0), l1 = Math.log(F1);
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) { const fx = (x < N / 2 ? x : x - N) / N, fy = (y < N / 2 ? y : y - N) / N, f = Math.hypot(fx, fy); if (f < F0 || f >= F1) continue; const b = Math.floor((Math.log(f) - l0) / (l1 - l0) * NB); const pw = re[y * N + x] ** 2 + im[y * N + x] ** 2; acc[b] += pw; cnt[b]++; }
  const v = []; for (let b = 0; b < NB; b++) v.push(Math.log10(acc[b] / Math.max(1, cnt[b]) + 1e-9)); const m = v.reduce((s, x) => s + x, 0) / v.length; return v.map(x => x - m);
}
function fft2(re, im, N, inv) { // in place; inverse via conjugation, scaled by 1/N²
  if (inv) for (let i = 0; i < N * N; i++) im[i] = -im[i];
  const rr = new Float64Array(N), ri = new Float64Array(N);
  for (let y = 0; y < N; y++) { for (let x = 0; x < N; x++) { rr[x] = re[y * N + x]; ri[x] = im[y * N + x]; } fft1(rr, ri, N); for (let x = 0; x < N; x++) { re[y * N + x] = rr[x]; im[y * N + x] = ri[x]; } }
  for (let x = 0; x < N; x++) { for (let y = 0; y < N; y++) { rr[y] = re[y * N + x]; ri[y] = im[y * N + x]; } fft1(rr, ri, N); for (let y = 0; y < N; y++) { re[y * N + x] = rr[y]; im[y * N + x] = ri[y]; } }
  if (inv) { const k = 1 / (N * N); for (let i = 0; i < N * N; i++) { re[i] *= k; im[i] = -im[i] * k; } }
}
// Bright-ridge strength of the "ear-likeness" channel (bright and less green than the canopy) across 16 scales,
// scale-normalised (σ²·|λ_min| of the Hessian, 95th percentile). The curve shifts along log σ with ground resolution.
const RIDGE_SIG = Array.from({ length: 16 }, (_, k) => 0.7 * Math.pow(24 / 0.7, k / 15));
function ridgeCurve(d, N) {
  const lum = new Float64Array(N * N), exg = new Float64Array(N * N);
  for (let i = 0; i < N * N; i++) { const r = d[i * 4] / 255, g = d[i * 4 + 1] / 255, b = d[i * 4 + 2] / 255; lum[i] = 0.299 * r + 0.587 * g + 0.114 * b; exg[i] = (2 * g - r - b) / (r + g + b + 1e-6); }
  const lm = Float64Array.from(lum).sort()[N * N >> 1], em = Float64Array.from(exg).sort()[N * N >> 1];
  const re = new Float64Array(N * N), im = new Float64Array(N * N);
  for (let i = 0; i < N * N; i++) re[i] = 1 / (1 + Math.exp(-(lum[i] / Math.max(1e-3, lm) - 1.15) * 12)) / (1 + Math.exp(-(em - exg[i]) * 40));
  fft2(re, im, N, false);
  const out = [], a = new Float64Array(N * N), b = new Float64Array(N * N), c = new Float64Array(N * N), ai = new Float64Array(N * N), bi = new Float64Array(N * N), ci = new Float64Array(N * N), R = new Float64Array(N * N);
  for (const sg of RIDGE_SIG) {
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) { const fx = TAU * (x < N / 2 ? x : x - N) / N, fy = TAU * (y < N / 2 ? y : y - N) / N, G = Math.exp(-0.5 * sg * sg * (fx * fx + fy * fy)), i = y * N + x;
      a[i] = -fx * fx * G * re[i]; ai[i] = -fx * fx * G * im[i]; b[i] = -fy * fy * G * re[i]; bi[i] = -fy * fy * G * im[i]; c[i] = -fx * fy * G * re[i]; ci[i] = -fx * fy * G * im[i]; }
    fft2(a, ai, N, true); fft2(b, bi, N, true); fft2(c, ci, N, true);
    for (let i = 0; i < N * N; i++) { const lmin = (a[i] + b[i]) / 2 - Math.sqrt(((a[i] - b[i]) / 2) ** 2 + c[i] * c[i]); R[i] = sg * sg * Math.max(0, -lmin); }
    R.sort(); out.push(Math.log10(R[Math.floor(0.95 * (N * N - 1))] + 1e-9));
  }
  const m = out.reduce((s, x) => s + x, 0) / out.length; return out.map(x => x - m);
}
function scaleFeatures(src, sx, sy, N = SPEC_N) { // native-resolution patch, no resampling
  const c = document.createElement('canvas'); c.width = c.height = N; const g = c.getContext('2d', { willReadFrequently: true }); g.drawImage(src, sx, sy, N, N, 0, 0, N, N);
  const d = g.getImageData(0, 0, N, N).data; const lum = new Float32Array(N * N); for (let i = 0; i < N * N; i++) lum[i] = 0.299 * d[i * 4] + 0.587 * d[i * 4 + 1] + 0.114 * d[i * 4 + 2];
  return { spec: spectrumShape(lum, N), ridge: ridgeCurve(d, N) };
}
function realScaleFeatures(r) { // up to 6 patches from the central 80 % of the photo
  const N = Math.min(SPEC_N, 1 << Math.floor(Math.log2(Math.min(r.w, r.h)))); if (N < 64) return null; const out = [];
  const xs = [0.3, 0.7, 0.5, 0.3, 0.7, 0.5], ys = [0.3, 0.3, 0.5, 0.7, 0.7, 0.4];
  for (let k = 0; k < 6; k++) { const sx = Math.round(clamp(xs[k] * r.w - N / 2, 0, r.w - N)), sy = Math.round(clamp(ys[k] * r.h - N / 2, 0, r.h - N)); out.push(scaleFeatures(r.img, sx, sy, N)); if (r.w < 2 * N && r.h < 2 * N) break; }
  const spec = out[0].spec.map((_, b) => out.reduce((s, f) => s + f.spec[b], 0) / out.length);
  const ridge = out[0].ridge.map((_, b) => out.reduce((s, f) => s + f.ridge[b], 0) / out.length);
  return { spec, ridge };
}
// Calibration: render the matched plot at a ladder of ground resolutions with a near-nadir camera at CAL_ALT.
const CAL_ALT = 6;
function scaleLadder(ref, g) {
  const gsds = []; for (let v = 0.25; v <= 8.01; v *= 1.3) gsds.push(+v.toFixed(3));
  const d = plotDay(ref, g); const hc = d ? d.height : 0;
  return { hc, rows: gsds.map(gs => { const fs = [0, 1].map(k => { const c = renderPlotAt(ref, g, gs, k); return scaleFeatures(c, 0, 0, 256); });
    return { gsd: gs, canopy: gs * (CAL_ALT - hc) / CAL_ALT, spec: fs[0].spec.map((v, b) => (v + fs[1].spec[b]) / 2), ridge: fs[0].ridge.map((v, b) => (v + fs[1].ridge[b]) / 2) }; }) };
}
// -> canopy-level mm/px. Tested on simulated photos of known resolution: typically within ±25 %, worst seen ×/÷1.4,
// so the result is reported with that uncertainty and the user is asked for altitude/camera when they have it.
function estimateCanopyGsd(rf, lad) {
  if (!rf) return null; const R = lad.rows; const sq = (a, b) => a.reduce((s, v, k) => s + (v - b[k]) ** 2, 0);
  const dist = R.map(r => sq(r.spec, rf.spec) + sq(r.ridge, rf.ridge)); const i = dist.indexOf(Math.min(...dist));
  let li = Math.log(R[i].canopy); if (i > 0 && i < R.length - 1) { const a = dist[i - 1], b = dist[i], c = dist[i + 1], den = a - 2 * b + c; if (den > 1e-9) li += clamp(0.5 * (a - c) / den, -0.5, 0.5) * Math.log(R[i + 1].canopy / R[i].canopy); }
  const edge = i === 0 || i === R.length - 1;
  return { canopy: Math.exp(li), unc: edge ? 2 : 1.4, cues: [`texture + ear-ridge scale ${Math.exp(li).toFixed(2)}${edge ? ' (at the edge of the 0.25–8 mm/px search range)' : ''}`] };
}
// --- photographic quality of the real photos (matched per altitude group in the simulator's captures)
const IJG_LUM = [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99];
function jpegQuality(buf) { // IJG-equivalent quality from the luminance quantisation table; null if not a JPEG
  const d = new Uint8Array(buf); if (d[0] !== 0xFF || d[1] !== 0xD8) return null; let o = 2;
  while (o + 4 < d.length) { if (d[o] !== 0xFF) return null; const mk = d[o + 1], len = (d[o + 2] << 8) | d[o + 3];
    if (mk === 0xDB) { let p = o + 4; while (p < o + 2 + len) { const pq = d[p] >> 4, id = d[p] & 15; p++; const n = 64 * (pq ? 2 : 1); if (id === 0) { let sum = 0; for (let k = 0; k < 64; k++) sum += pq ? (d[p + 2 * k] << 8) | d[p + 2 * k + 1] : d[p + k]; const S_ = 100 * sum / IJG_LUM.reduce((a, b) => a + b, 0); return Math.round(clamp(S_ <= 100 ? (200 - S_) / 2 : 5000 / S_, 1, 100)); } p += n; } }
    if (mk === 0xDA) break; o += 2 + len; }
  return null;
}
function noiseSigma(lum, N) { // Immerkær (1996) fast noise estimate, 8-bit levels
  let s = 0; for (let y = 1; y < N - 1; y++) for (let x = 1; x < N - 1; x++) { const i = y * N + x; s += Math.abs(lum[i - N - 1] - 2 * lum[i - N] + lum[i - N + 1] - 2 * lum[i - 1] + 4 * lum[i] - 2 * lum[i + 1] + lum[i + N - 1] - 2 * lum[i + N] + lum[i + N + 1]); }
  return s * Math.sqrt(Math.PI / 2) / (6 * (N - 2) * (N - 2));
}
const QB_F0 = 0.04, QB_F1 = 0.33, QB_N = 12; // band used to compare sharpness (stops below JPEG's strongest losses)
function qualityStats(data, N) { const lum = new Float32Array(N * N); for (let i = 0; i < N * N; i++) lum[i] = 0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2]; return { noise: noiseSigma(lum, N), spec: spectrumShape(lum, N, QB_F0, QB_F1, QB_N) }; }
function patchData(src, sx, sy, N) { const c = document.createElement('canvas'); c.width = c.height = N; const g = c.getContext('2d', { willReadFrequently: true }); g.drawImage(src, sx, sy, N, N, 0, 0, N, N); return g.getImageData(0, 0, N, N).data; }
function realQuality(r) { const N = Math.min(256, 1 << Math.floor(Math.log2(Math.min(r.w, r.h)))); if (N < 64) return null; const st = [];
  for (const [fx, fy] of [[0.5, 0.5], [0.35, 0.4], [0.65, 0.6], [0.4, 0.65]]) st.push(qualityStats(patchData(r.img, Math.round(clamp(fx * r.w - N / 2, 0, r.w - N)), Math.round(clamp(fy * r.h - N / 2, 0, r.h - N)), N), N));
  const nz = st.map(x => x.noise).sort((a, b) => a - b); return { N, noise: nz[nz.length >> 1], spec: st[0].spec.map((_, b) => st.reduce((a, x) => a + x.spec[b], 0) / st.length) }; }
// Fit by running the simulator's own degradation chain on renders at the same resolution: blur σ so the spectrum
// falls off like the real one (with the real JPEG quality applied), then noise σ so the measured noise floor matches.
async function fitQuality(realQ, simImgs, N, jpeg) {
  const stats = async (q) => { const r = []; for (const d of simImgs) { const c = Uint8ClampedArray.from(d); await degrade(c, N, N, q); r.push(qualityStats(c, N)); } return { noise: r.reduce((a, x) => a + x.noise, 0) / r.length, spec: r[0].spec.map((_, b) => r.reduce((a, x) => a + x.spec[b], 0) / r.length) }; };
  // blur and in-camera sharpening together: drone JPEGs are optically soft but sharpened, which lifts mid frequencies
  let blur = 0, sharp = 0, bd = Infinity;
  for (const sh of [0, 0.5, 1, 1.5, 2]) for (let sg = 0; sg <= 3.001; sg += 0.2) { if (sh > 0 && sg < 0.39) continue; const st = await stats({ blur: sg, noise: 0, jpeg, sharp: sh }); const d = st.spec.reduce((a, x, b) => a + (x - realQ.spec[b]) ** 2, 0); if (d < bd) { bd = d; blur = sg; sharp = sh; } }
  let noise = 0, nd = Infinity; for (let nz = 0; nz <= 14.001; nz += 1) { const st = await stats({ blur, noise: nz, jpeg, sharp }); const d = Math.abs(st.noise - realQ.noise); if (d < nd) { nd = d; noise = nz; } else if (st.noise > realQ.noise) break; }
  if (noise > 0) { let lo = Math.max(0, noise - 1), hi = noise + 1; for (let k = 0; k < 4; k++) { const m = (lo + hi) / 2; const st = await stats({ blur, noise: m, jpeg, sharp }); if (st.noise < realQ.noise) lo = m; else hi = m; } noise = (lo + hi) / 2; }
  return { blur: +blur.toFixed(1), noise: +noise.toFixed(1), sharp };
}
const REAL_GSD = new Map(); // file name -> { gsd, alt, src } decided at matching time, reused in Train & segment

/*HEADS*/
// ================================================================ match the simulation to the user's real images
// Analysis-by-synthesis: image statistics of the uploaded photos are compared with renders of the selected crop
// across the season; the closest growth stage, lighting, colour balance and ground resolution are then applied.
const realImgs = []; // {name, url, feat, w, h}
function rgb2hsv(r, g, b) { const mx = Math.max(r, g, b), mn = Math.min(r, g, b), d = mx - mn; let h = 0; if (d > 1e-6) { if (mx === r) h = ((g - b) / d) % 6; else if (mx === g) h = (b - r) / d + 2; else h = (r - g) / d + 4; h *= 60; if (h < 0) h += 360; } return [h, mx ? d / mx : 0, mx]; }
function imgFeatures(src) {
  const N = 192; const c = document.createElement('canvas'); c.width = c.height = N; const g = c.getContext('2d', { willReadFrequently: true }); g.drawImage(src, 0, 0, N, N);
  const d = g.getImageData(0, 0, N, N).data; let n = 0, veg = 0, yel = 0, pale = 0, soil = 0, dark = 0, exgS = 0; const lum = [];
  const vegC = [0, 0, 0], soilC = [0, 0, 0], palC = [0, 0, 0], canC = [0, 0, 0]; let nv = 0, ns = 0, np = 0, nc = 0;
  for (let i = 0; i < d.length; i += 4) {
    const r = d[i] / 255, gg = d[i + 1] / 255, b = d[i + 2] / 255, s = r + gg + b + 1e-6; const exg = (2 * gg - r - b) / s; const [h, sa, v] = rgb2hsv(r, gg, b); n++; exgS += exg; lum.push(0.299 * r + 0.587 * gg + 0.114 * b);
    const isVeg = exg > 0.06 && v > 0.08, isPale = sa < 0.25 && v > 0.55, isYel = h >= 30 && h < 68 && sa > 0.25 && v > 0.35 && !isVeg, isDark = v < 0.12;
    const isSoil = !isVeg && !isYel && !isPale && !isDark && (h < 40 || h > 300 || sa < 0.25) && v < 0.62;
    if (isVeg) { veg++; vegC[0] += r; vegC[1] += gg; vegC[2] += b; nv++; } if (isYel) yel++; if (isPale) { pale++; palC[0] += r; palC[1] += gg; palC[2] += b; np++; } if (isDark) dark++;
    if (isSoil) { soil++; soilC[0] += r; soilC[1] += gg; soilC[2] += b; ns++; } else if (!isDark) { canC[0] += r; canC[1] += gg; canC[2] += b; nc++; }
  }
  const lumU = lum.slice(); lum.sort((x, y) => x - y); const q = (f) => lum[Math.floor(f * (lum.length - 1))];
  const exgA = []; for (let i = 0; i < d.length; i += 4) { const r = d[i] / 255, gg = d[i + 1] / 255, b = d[i + 2] / 255; exgA.push((2 * gg - r - b) / (r + gg + b + 1e-6)); }
  const exgSorted = exgA.slice().sort((x, y) => x - y); const exgMed = exgSorted[exgSorted.length >> 1], lumMed = q(0.5);
  let ear = 0; const earC = [0, 0, 0]; for (let k = 0; k < exgA.length; k++) if (lumU[k] > lumMed * 1.3 && exgA[k] < exgMed - 0.04) { ear++; earC[0] += d[k * 4] / 255; earC[1] += d[k * 4 + 1] / 255; earC[2] += d[k * 4 + 2] / 255; }
  const avg = (a, k) => k ? a.map(x => x / k) : null; const chroma = (a) => { if (!a) return [0.333, 0.333]; const s = a[0] + a[1] + a[2] + 1e-6; return [a[0] / s, a[1] / s]; };
  const can = avg(canC, nc);
  return { ear: ear / n, earRGB: ear > 20 ? earC.map(x => x / ear) : null, exgMed, cover: veg / n, yellow: yel / n, pale: pale / n, soil: soil / n, dark: dark / n, exg: exgS / n, lumMean: lum.reduce((s, x) => s + x, 0) / n, p5: q(0.05), p95: q(0.95), veg: avg(vegC, nv), soilRGB: avg(soilC, ns), paleRGB: avg(palC, np), can, canChroma: chroma(can) };
}
function featDist(a, b) {
  const w = { ear: 5, cover: 1.2, yellow: 2.6, pale: 0.8, soil: 2.0, exg: 3, exgMed: 3 }; let s = 0; for (const k in w) s += w[k] * (a[k] - b[k]) ** 2;
  s += 6 * ((a.canChroma[0] - b.canChroma[0]) ** 2 + (a.canChroma[1] - b.canChroma[1]) ** 2) * 25; return Math.sqrt(s);
}
async function loadReal(files) {
  for (const f of files) { if (!f.type.startsWith('image/')) continue; const url = URL.createObjectURL(f); const im = new Image(); im.src = url; await im.decode(); const w = im.naturalWidth, h = im.naturalHeight; realImgs.push({ name: f.name, url, img: im, w, h, feat: imgFeatures(im), meta: await imageMeta(f, w, h), jpegQ: jpegQuality(await f.slice(0, 131072).arrayBuffer()) }); }
  renderThumbs(); gsdNote();
}
// Tells the user what is known about flight altitude before matching, and asks for it when the photos don't carry it.
function gsdNote() {
  const el = $('mGsdNote'); if (!el) return; $('mCamBox').hidden = view.matchGsdMode !== 'camera'; $('mValBox').hidden = view.matchGsdMode !== 'value';
  if (!realImgs.length) { el.textContent = ''; return; }
  const withMd = realImgs.filter(r => r.meta && r.meta.gsd), n = realImgs.length;
  if (view.matchGsdMode === 'camera') { const g = CAMS[view.matchCam][1] * view.matchAlt; el.textContent = `${g.toFixed(2)} mm/px at ${view.matchAlt} m from the camera. ${view.matchAltRef === 'crop' ? 'Measured from the top of the crop: this is the resolution at the ears.' : view.matchAltRef === 'ground' ? 'Measured from the ground: the ears are closer, so they are seen at a finer resolution (worked out from the matched crop height).' : 'Auto: whether this altitude is above the ground or above the crop is checked against the photos when matching (it matters at low altitude).'}`; return; }
  if (view.matchGsdMode === 'value') { el.textContent = `${view.matchGsd.toFixed(2)} mm/px for every image.`; return; }
  const gs = withMd.map(r => r.meta.gsd).sort((a, b) => a - b);
  el.textContent = withMd.length === n ? `All ${n} image${n > 1 ? 's carry' : ' carries'} flight altitude in metadata: ${gs[0].toFixed(2)}${gs.length > 1 && gs.at(-1) - gs[0] > 0.01 ? '–' + gs.at(-1).toFixed(2) : ''} mm/px (${withMd[0].meta.alt.toFixed(1)} m).`
    : `${withMd.length ? `${withMd.length} of ${n} images carry flight altitude; ` : ''}${n - withMd.length} ${n - withMd.length > 1 ? 'have' : 'has'} no altitude in metadata. Do you know the flight altitude and camera, or the ground resolution? Choose it above — otherwise it is estimated from the images (canopy texture and ear-ridge scale, calibrated on renders of this crop; typically within ±25 %).`;
}
function renderThumbs() {
  const host = $('mThumbs'); host.innerHTML = '';
  realImgs.forEach((r, i) => { const fig = document.createElement('figure'); const im = document.createElement('img'); im.src = r.url; im.alt = r.name; const cap = document.createElement('figcaption'); cap.textContent = (r.bbch != null ? `BBCH ≈ ${Math.round(r.bbch)}` : `${r.w}×${r.h}`) + (r.gsd ? ` · ${r.gsd.gsd.toFixed(2)} mm/px${r.gsd.est ? ' (est.)' : ''}` : r.meta && r.meta.alt ? ` · ${r.meta.alt.toFixed(0)} m` : ''); const x = document.createElement('button'); x.textContent = '×'; x.setAttribute('aria-label', 'Remove ' + r.name); x.onclick = () => { URL.revokeObjectURL(r.url); realImgs.splice(i, 1); renderThumbs(); gsdNote(); }; fig.append(im, cap, x); host.appendChild(fig); });
  $('mRun').disabled = !realImgs.length; $('mAuto').disabled = !realImgs.length || !!window.HH.autoBusy; $('mCount').textContent = realImgs.length ? `${realImgs.length} image${realImgs.length > 1 ? 's' : ''}` : 'No images yet';
}
function calibCamera(p, gsdMM, px, k = 0) { // near-orthographic nadir view inside the plot, at the requested ground resolution
  const foot = px * gsdMM / 1000; const alt = 6; const cam = new THREE.PerspectiveCamera(2 * Math.atan(foot / 2 / alt) / DEG, 1, 0.05, 50);
  const ox = [0, -0.6, 0.6][k % 3] * Math.max(0, p.Lx / 2 - foot / 2 - 0.1); cam.position.set(p.cx + ox, alt, p.cz); cam.up.set(0, 0, -1); cam.lookAt(p.cx + ox, 0, p.cz); cam.updateProjectionMatrix(); cam.updateMatrixWorld(); return cam;
}
function renderPlotAt(p, g, gsdMM, k) {
  if (gIdx !== g || p.dirty || !p.built || p.built.g !== g) { gIdx = g; p.dirty = true; p.lod = 0; buildPlot(p); } applyLOD(p, 0, true);
  const cam = calibCamera(p, gsdMM, 256, k); const restore = hideForCapture(); const c = renderRGB(cam, 256, 256); restore(); return c;
}
// Existing training images: before matching, ask whether to start fresh or add the new images to them. The choice is
// remembered for this match (Auto-segment does not ask again) and applied once matching has succeeded.
function askDataMode(sig) {
  return new Promise((res) => {
    const dlg = $('dataDlg'), n = dataset.length, same = view.dataSig && view.dataSig === sig;
    $('dataDlgMsg').innerHTML = `You already have <b>${n.toLocaleString()} training image${n === 1 ? '' : 's'}</b> in this browser${same ? ', generated for these same photos' : view.dataSig ? ', generated for a different match' : ''}.` +
      `<br><br><b>Start fresh</b> deletes them and generates new images for this match. <b>Add to existing</b> keeps them and adds the new images${same ? '' : ' (mixing matches trains on different conditions — fine on purpose, e.g. several fields or dates)'}.`;
    dlg.onclose = () => res(['fresh', 'append'].includes(dlg.returnValue) ? dlg.returnValue : null);
    dlg.returnValue = ''; dlg.showModal();
  });
}
async function runMatch() {
  if (!realImgs.length || D.busy) return;
  const sig = realImgs.map(r => r.name).join('|') + '|' + view.matchCrop; let dataMode = 'fresh';
  if (dataset.length) { dataMode = await askDataMode(sig); if (!dataMode) { $('mStatus').textContent = 'Cancelled — nothing changed.'; return; } }
  D.busy = true; $('mRun').disabled = true; const status = (t) => { $('mStatus').textContent = t; };
  try {
    const crop = view.matchCrop;
    // provisional ground resolution for the stage search: known values first, the estimate comes after the stage
    // an entered altitude can be meant above the ground (take-off point, as DJI records it) or above the crop; at low
    // altitude the two give very different ear-plane resolutions, so 'auto' checks both against the image content below
    let altRef = view.matchAltRef === 'crop' ? 'crop' : 'ground', hRef = 0, altCheck = '';
    const camName = () => CAMS[view.matchCam][0].split(' (')[0];
    const known = (r) => view.matchGsdMode === 'camera' ? (altRef === 'crop'
        ? { gsd: CAMS[view.matchCam][1] * (view.matchAlt + hRef), alt: view.matchAlt + hRef, canopy: CAMS[view.matchCam][1] * view.matchAlt, src: `entered: ${camName()} at ${view.matchAlt} m above the crop` }
        : { gsd: CAMS[view.matchCam][1] * view.matchAlt, alt: view.matchAlt, src: `entered: ${camName()} at ${view.matchAlt} m above ground` })
      : view.matchGsdMode === 'value' ? { gsd: view.matchGsd, alt: null, src: 'entered' } : (r.meta && r.meta.gsd ? { gsd: r.meta.gsd, alt: r.meta.alt, src: r.meta.src } : null);
    const kn = realImgs.map(known).filter(Boolean).map(k => k.gsd).sort((a, b) => a - b);
    let gsd = kn.length ? kn[kn.length >> 1] : (view.realGsd || 1.5);
    // 1. analyse real images
    const real = realImgs.map(r => r.feat); const med = (k) => { const v = real.map(f => f[k]).sort((x, y) => x - y); return v[Math.floor(v.length / 2)]; };
    // 2. lighting from the photos: hard shadows + high contrast = sun, otherwise overcast
    const contrast = med('p95') - med('p5'), darkF = med('dark'); const sunny = darkF > 0.07 || contrast > 0.55;
    // 3. switch the trial to the selected crop with standard management and simulate
    status('Setting up a trial of ' + S.CROPS[crop].name + '…');
    // 8 plots (2 × 4) give enough treatment and sowing-date variety for training data; 20 made the 3D view slow
    view.design = 'matched'; view.matchCrop = crop; $('fDesign').value = 'matched'; view.rows = 2; view.cols = 4; for (const [id, v] of [['fRows', 2], ['fCols', 4]]) { const el = $(id); el.value = v; el.parentElement.querySelector('output').textContent = id === 'fCols' ? v + ' (8 plots)' : v; } view.headTint = [1, 1, 1]; view.plantTint = [1, 1, 1]; view.soilTint = [1, 1, 1]; view.expoGain = 1;
    view.cloudOverride = sunny ? 0.15 : 0.85; view.hour = sunny ? 12.5 : 12; buildField(); await wait(0);
    const ref = plots.reduce((b, p) => Math.abs(p.over.sowDOYshift) < Math.abs(b.over.sowDOYshift) ? p : b, plots[0]);
    // 4. render the reference plot across the season and compare
    const targets = [11, 13, 16, 21, 25, 29, 31, 34, 37, 41, 47, 53, 59, 63, 67, 71, 75, 79, 83, 87, 90, 93];
    const cands = []; const prevG = gIdx;
    for (const t of targets) {
      const i = ref.sim.days.findIndex(d => d.bbch >= t); if (i < 0) continue; const g = ref.sim.startGi + i; status(`Rendering reference stages… BBCH ${t}`); await wait(0);
      updateEnvironment(); const fs = [0, 1].map(k => imgFeatures(renderPlotAt(ref, g, gsd, k)));
      const f = {}; for (const key of ['ear', 'exgMed', 'cover', 'yellow', 'pale', 'soil', 'dark', 'exg', 'lumMean', 'p5', 'p95']) f[key] = (fs[0][key] + fs[1][key]) / 2;
      f.canChroma = [(fs[0].canChroma[0] + fs[1].canChroma[0]) / 2, (fs[0].canChroma[1] + fs[1].canChroma[1]) / 2]; f.veg = fs[0].veg || fs[1].veg; f.earRGB = fs[0].earRGB || fs[1].earRGB; f.soilRGB = fs[0].soilRGB || fs[1].soilRGB; f.can = fs[0].can;
      cands.push({ bbch: ref.sim.days[i].bbch, g, f });
    }
    window.__cands = cands.map(c => ({ b: Math.round(c.bbch), ear: +c.f.ear.toFixed(3), cov: +c.f.cover.toFixed(2), yel: +c.f.yellow.toFixed(2), soil: +c.f.soil.toFixed(2), exg: +c.f.exg.toFixed(3), em: +c.f.exgMed.toFixed(3) }));
    // 5. per-image stage estimate (inverse-distance blend of the two nearest renders)
    // robust cues gate the search: visible ears -> heading or later; strong yellowing -> ripening; bare soil -> early
    const windowFor = (f) => f.yellow > 0.18 || (f.yellow > 0.08 && f.exg < 0.1) ? [78, 95] : f.ear > 0.09 && f.cover > 0.6 ? [50, 80] : f.cover < 0.55 ? [10, 30] : [10, 79];
    for (const r of realImgs) { const [lo, hi] = windowFor(r.feat); const pool = cands.filter(c => c.bbch >= lo && c.bbch <= hi); const ds = (pool.length ? pool : cands).map(c => ({ c, d: featDist(r.feat, c.f) })).sort((x, y) => x.d - y.d); const [a, b] = ds; const wa = 1 / (a.d + 1e-3), wb = b ? 1 / (b.d + 1e-3) : 0; r.bbch = (a.c.bbch * wa + (b ? b.c.bbch * wb : 0)) / (wa + wb); r.best = a.c; }
    const bb = realImgs.map(r => r.bbch).sort((x, y) => x - y); const bMed = bb[Math.floor(bb.length / 2)], bMin = bb[0], bMax = bb[bb.length - 1];
    const best = cands.reduce((m, c) => Math.abs(c.bbch - bMed) < Math.abs(m.bbch - bMed) ? c : m, cands[0]);
    // 5b. ground resolution per image: metadata / entered, else estimated against a render ladder at the matched stage
    const hBest = (plotDay(ref, best.g) || { height: 0 }).height; let lad = null;
    hRef = hBest;
    if (view.matchGsdMode === 'camera' && view.matchAltRef === 'auto') {
      const k = CAMS[view.matchCam][1], A = view.matchAlt, cG = k * Math.max(0.05, A - hBest), cT = k * A;
      if (cT / cG > 1.25) { // e.g. 1.5 m over a 0.7 m crop: ×1.9 apart — far more than the ±25 % of the image estimate
        status('Checking whether the altitude is above the ground or above the crop…'); await wait(0); lad = scaleLadder(ref, best.g);
        const es = realImgs.slice(0, 8).map(r => estimateCanopyGsd(realScaleFeatures(r), lad)).filter(e => e && e.unc < 2).map(e => e.canopy);
        if (es.length) { const e = median(es); altRef = Math.abs(Math.log(e / cT)) < Math.abs(Math.log(e / cG)) ? 'crop' : 'ground';
          altCheck = ` Altitude read as above the ${altRef}: the image content gives ${e.toFixed(2)} mm/px at the ears (above ground → ${cG.toFixed(2)}, above the crop → ${cT.toFixed(2)}); set it explicitly above if this is wrong.`; }
      }
    }
    view.matchAltUsed = view.matchGsdMode === 'camera' ? altRef : null;
    const mdAlts = realImgs.map(r => known(r)).filter(k => k && k.alt > 0).map(k => k.alt).sort((a, b) => a - b);
    const mdAlt = mdAlts.length ? mdAlts[mdAlts.length >> 1] : null; // altitude of the photos that have it
    const assumedAlt = mdAlt || 10;
    for (const r of realImgs) {
      const k = known(r); if (k) { r.gsd = k; continue; }
      if (!lad) { status('Estimating ground resolution from image content…'); await wait(0); lad = scaleLadder(ref, best.g); }
      const e = estimateCanopyGsd(realScaleFeatures(r), lad);
      if (!e) { r.gsd = { gsd, alt: null, src: 'image too small to estimate; assumed' }; continue; }
      r.gsd = { canopy: e.canopy, alt: null, est: true, unc: e.unc, src: `estimated from image (${e.cues.join(', ')} mm/px at canopy; ×/÷${e.unc.toFixed(2)})` };
    }
    // Estimates scatter by about ±25 % from photo to photo; that is noise, not different flights (real altitude steps are
    // ×1.5 or more). Cluster them in log space and give each cluster its median, so one flight is not split into several.
    // Without a known altitude, the flight altitude follows from the resolution with a typical drone camera (DJI Mavic 3
    // class, 0.267 mm/px per metre) instead of a fixed 10 m: at 0.5 mm/px that is about 2.5 m, which gives the simulated
    // photos the real close-range perspective (ears seen from the side towards the frame edges, not straight from above).
    { const est = realImgs.filter(r => r.gsd.est).sort((a, b) => a.gsd.canopy - b.gsd.canopy); const cl = [];
      for (const r of est) { const c = cl.at(-1); if (c && r.gsd.canopy / c[c.length - 1].gsd.canopy < 1.5 && r.w === c[0].w && r.h === c[0].h) c.push(r); else cl.push([r]); }
      const K = CAMS.mavic3[1];
      for (const c of cl) { const m = median(c.map(r => r.gsd.canopy)); const alt = mdAlt || +clamp(m / K + hBest, hBest + 0.8, 15).toFixed(2);
        for (const r of c) { r.gsd.canopy = m; r.gsd.gsd = m * alt / Math.max(0.05, alt - hBest); r.assumedAlt = alt; if (c.length > 1) r.gsd.src += ` · flight median of ${c.length} photos`; } }
    }
    // ear-plane resolution: what sets the pixel size of an ear (the canopy is much closer to a low drone than the ground)
    for (const r of realImgs) { const a = r.gsd.alt || r.assumedAlt || assumedAlt; r.flyAlt = a; if (!r.gsd.canopy) r.gsd.canopy = r.gsd.gsd * Math.max(0.05, a - hBest) / a; }
    { const v = realImgs.map(r => r.gsd.gsd).sort((a, b) => a - b); gsd = +v[v.length >> 1].toFixed(3); }
    const alts = realImgs.map(r => r.gsd.alt).filter(a => a > 0).sort((a, b) => a - b); const realAlt = alts.length ? alts[alts.length >> 1] : null;
    // 4b. The resolution estimated from image content is only good to ±25–40 %. Ear size is a much sharper ruler: if the
    // head model sees your ears uniformly larger or smaller than the simulated ones at the same ear-plane resolution, with
    // the same shape, the difference is scale, not plant geometry, so the estimate is corrected. Either way this gives the
    // simulated ears the size in pixels that your ears have, which is what the segmentation model learns.
    let gsdFix = '';
    if (realImgs.some(r => r.gsd.est) && HEADM.session && view.headUse && best.bbch >= 49) {
      try {
        status('Checking the estimated resolution against the size of your ears…'); await wait(0);
        const cg0 = median(realImgs.map(r => r.gsd.canopy));
        const Rr = await analyseRealHeads(realImgs, status), Ss = await analyseSimHeads(ref, best.g, cg0, hBest, true);
        if (Rr.sum.nSized >= 15 && Ss.sum.nSized >= 10 && (Ss.recall || 0) >= 0.35) {
          const sc = Math.sqrt((Rr.sum.W / Ss.sum.W) * (Rr.sum.L / Ss.sum.L)), ar = Rr.sum.AR / Ss.sum.AR;
          if (ar > 0.75 && ar < 1.33 && (sc > 1.15 || sc < 0.87)) {
            const f = clamp(sc, 0.4, 2.5), K = CAMS.mavic3[1];
            for (const r of realImgs) if (r.gsd.est) {
              r.gsd.canopy /= f; const alt = mdAlt || +clamp(r.gsd.canopy / K + hBest, hBest + 0.8, 15).toFixed(2);
              r.assumedAlt = alt; r.flyAlt = alt; r.gsd.gsd = r.gsd.canopy * alt / Math.max(0.05, alt - hBest);
              r.gsd.src += ` · corrected ×${(1 / f).toFixed(2)} by ear size`;
            }
            gsdFix = ` Resolution corrected from ${cg0.toFixed(2)} to ${(cg0 / f).toFixed(2)} mm/px at the ears: with that estimate your ears measured ×${sc.toFixed(2)} the simulated ones (same length/width), so the estimate was off by that factor.`;
          }
        }
      } catch (e) { console.error(e); }
    }
    const anyEst = realImgs.some(r => r.gsd.est);
    for (const r of realImgs) REAL_GSD.set(r.name, { gsd: r.gsd.gsd, canopy: r.gsd.canopy, alt: r.gsd.alt, src: r.gsd.src });
    view.realGsd = gsd; view.realAlt = realAlt; view.realCanopyH = hBest; view.realGsdSrc = anyEst ? 'estimated' : view.matchGsdMode === 'auto' ? 'metadata' : 'entered';
    // 6. colour balance: canopy and soil chroma gains, exposure from mean luminance
    const gain = (realC, simC) => { if (!realC || !simC) return [1, 1, 1]; const lr = (realC[0] + realC[1] + realC[2]) / 3, ls = (simC[0] + simC[1] + simC[2]) / 3; return [0, 1, 2].map(k => clamp((realC[k] / lr) / (simC[k] / ls), 0.75, 1.3)); };
    const realCan = (() => { const a = [0, 0, 0]; let n = 0; for (const f of real) if (f.can) { for (let k = 0; k < 3; k++) a[k] += f.can[k]; n++; } return n ? a.map(x => x / n) : null; })();
    const realSoil = (() => { const a = [0, 0, 0]; let n = 0; for (const f of real) if (f.soilRGB) { for (let k = 0; k < 3; k++) a[k] += f.soilRGB[k]; n++; } return n ? a.map(x => x / n) : null; })();
    view.plantTint = gain(realCan, best.f.can); view.soilTint = gain(realSoil, best.f.soilRGB);
    const realEar = (() => { const a = [0, 0, 0]; let n = 0; for (const f of real) if (f.earRGB) { for (let k = 0; k < 3; k++) a[k] += f.earRGB[k]; n++; } return n ? a.map(x => x / n) : null; })();
    if (realEar && best.f.earRGB && best.bbch >= 50) { const lr = realEar.reduce((s, x) => s + x, 0), ls = best.f.earRGB.reduce((s, x) => s + x, 0); view.headTint = gain(realEar, best.f.earRGB).map((x, k) => clamp(x * clamp(lr / ls, 0.8, 1.45) / view.plantTint[k], 0.75, 1.6)); } else view.headTint = [1, 1, 1];
    if (realSoil && best.f.soilRGB) { const lr = realSoil.reduce((s, x) => s + x, 0), ls = best.f.soilRGB.reduce((s, x) => s + x, 0); view.soilTint = view.soilTint.map(x => clamp(x * Math.sqrt(lr / ls), 0.6, 1.5)); }
    view.expoGain = clamp(med('lumMean') / Math.max(0.05, best.f.lumMean), 0.65, 1.6);
    // 7. date window covering the stage range of the photos (+ margin), camera matched to their ground resolution
    const gAt = (t) => { const i = ref.sim.days.findIndex(d => d.bbch >= t); return ref.sim.startGi + (i < 0 ? ref.sim.days.length - 1 : i); };
    view.campFrom = Math.max(0, gAt(Math.max(10, bMin - 4))); view.campTo = Math.min(W.length - 1, Math.max(gAt(Math.min(93, bMax + 4)), view.campFrom + 2)); view.campEvery = Math.max(1, Math.round((view.campTo - view.campFrom) / 6));
    const r0 = realImgs[0]; const T = (r0.w === r0.h && [512, 640].includes(r0.w)) ? r0.w : 0; view.tile = T;
    const hMax = Math.max(...plots.map(p => { const d = p.sim.days[Math.min(p.sim.days.length - 1, best.g - p.sim.startGi)]; return d ? d.height : 0; }));
    // 7b. one simulated flight per real altitude: photos are grouped by flight altitude (and frame size); each group
    // gets the real sensor frame and FOV, the altitude (1.5–15 m in the simulator) and the same ear-plane resolution,
    // plus the blur, noise and JPEG quality measured on its photos.
    const groups = []; for (const r of [...realImgs].sort((a, b) => a.flyAlt - b.flyAlt || a.gsd.canopy - b.gsd.canopy)) {
      const g = groups.find(q => q.W === r.w && q.H === r.h && Math.abs(r.flyAlt / q.alt0 - 1) < 0.12 && Math.abs(r.gsd.canopy / q.can0 - 1) < 0.15);
      if (g) g.imgs.push(r); else groups.push({ W: r.w, H: r.h, alt0: r.flyAlt, can0: r.gsd.canopy, imgs: [r] }); }
    const medOf = (a) => { const v = [...a].sort((x, y) => x - y); return v[v.length >> 1]; };
    for (const [gi, gp] of groups.entries()) {
      status(`Matching flight ${gi + 1} / ${groups.length}: resolution and image quality…`); await wait(0);
      gp.n = gp.imgs.length; gp.names = gp.imgs.map(r => r.name); gp.alt = +medOf(gp.imgs.map(r => r.flyAlt)).toFixed(2); gp.altKnown = gp.imgs.every(r => r.gsd.alt > 0);
      gp.canopy = medOf(gp.imgs.map(r => r.gsd.canopy)); gp.gsd = medOf(gp.imgs.map(r => r.gsd.gsd));
      gp.simAlt = +clamp(gp.alt, hMax + 0.6, 15).toFixed(1); const gsdSim = gp.canopy * gp.simAlt / Math.max(0.05, gp.simAlt - hBest);
      const frame = gp.W > view.capW && gp.H > view.capH; gp.frame = frame ? [gp.W, gp.H] : [0, 0]; gp.cap = frame ? [view.capW, view.capH] : [gp.W - (gp.W % 2), gp.H - (gp.H % 2)];
      const fw = frame ? gp.W : gp.cap[0]; gp.hfov = +clamp(2 * Math.atan(fw * gsdSim / 1000 / 2 / gp.simAlt) / DEG, 3, 120).toFixed(2);
      gp.simGsd = 2 * gp.simAlt * Math.tan(gp.hfov * DEG / 2) / fw * 1000;
      // quality: compare with renders at the group's ear-plane resolution (calibration camera at CAL_ALT)
      const qs = gp.imgs.map(realQuality).filter(Boolean); const jq = gp.imgs.map(r => r.jpegQ).filter(x => x);
      gp.q = { blur: 0, noise: 0, sharp: 0, jpeg: jq.length ? Math.round(medOf(jq)) : 0 };
      if (qs.length && qs[0].N === 256) {
        const rq = { noise: medOf(qs.map(q => q.noise)), spec: qs[0].spec.map((_, b) => qs.reduce((a, q) => a + q.spec[b], 0) / qs.length) };
        const gCal = gp.canopy * CAL_ALT / Math.max(0.5, CAL_ALT - hBest);
        const sims = [0, 1].map(k => renderPlotAt(ref, best.g, gCal, k).getContext('2d', { willReadFrequently: true }).getImageData(0, 0, 256, 256).data.slice());
        Object.assign(gp.q, await fitQuality(rq, sims, 256, gp.q.jpeg));
      }
      delete gp.imgs;
    }
    view.altGroups = groups; applyGroup(groups[0], false);
    // 7c. your head model: measure the real heads and match the simulated ones to them (size, shape, colour, texture,
    // density), comparing like with like — the simulator's own ear masks in renders at the same ear-plane resolution
    view.earScale = [1, 1]; view.headMatch = null; setHeadAtlas(null);
    if (HEADM.session && view.headUse && best.bbch >= 49) {
      try {
        const R = await analyseRealHeads(realImgs, status);
        if (R.sum.nSized >= 5) {
          setHeadAtlas(R.atlas); const cg = median(realImgs.map(r => r.gsd.canopy)); let Sm = null;
          // bounded corrections: a model that misreads the photos (fragments, merged heads) must not drive the simulator to
          // implausible crops — head size ×0.6–1.6, lean ×0.6–1.6 and seed rate ×0.5–2 of the values before matching
          const lean0 = view.lean, seed0 = new Map(plots.map(p => [p, p.over.seedRate || S.CROPS[p.over.crop].seedRate])), seedOrig = new Map(plots.map(p => [p, p.over.seedRate])); const limits = [];
          const lim = (v, lo, hi, what) => { if (v < lo || v > hi) limits.push(what); return clamp(v, lo, hi); };
          for (let pass = 0; pass < 3; pass++) {
            status(`Matching simulated heads to yours (${pass + 1} / 3)…`); await wait(0);
            Sm = await analyseSimHeads(ref, best.g, cg, hBest, pass === 2); if (pass === 2 || Sm.sum.nSized < 10) break;
            view.earScale[0] = lim(view.earScale[0] * R.sum.W / Sm.sum.W, 0.6, 1.6, 'width');
            if (pass === 0) view.lean = +lim(view.lean * clamp(Math.pow(R.sum.AR / Sm.sum.AR, 1.5), 0.75, 1.33), lean0 * 0.6, Math.min(2, lean0 * 1.6), 'lean').toFixed(2);
            else view.earScale[1] = lim(view.earScale[1] * R.sum.L / Sm.sum.L, 0.6, 1.6, 'length');
            const dr = clamp(R.sum.density / Math.max(1, Sm.sum.density), 0.6, 1.6);
            if (R.tiles >= 2 && Math.abs(dr - 1) > 0.05) for (const p of plots) { const b0 = seed0.get(p); p.over.seedRate = Math.round(lim((p.over.seedRate || b0) * Math.pow(dr, 1.3), b0 * 0.5, b0 * 2, 'density')); p.layout = buildLayout(p); simPlot(p); p.dirty = true; }
            view.headTint = view.headTint.map((x, k) => clamp(x * srgb2lin(R.sum.rgb[k]) / Math.max(1e-3, srgb2lin(Sm.sum.rgb[k])), 0.4, 2.5)); updateEnvironment();
          }
          R.limits = [...new Set(limits)];
          // corrections the bounds had to clip, or a model that hardly recognises the simulated heads, mean the head model
          // misreads these photos (fragments or merged heads): its sizes and counts would distort the simulation, so the
          // crop's own head geometry and density are kept and only the colour and texture of your heads are used
          // a clipped correction is untrusted; corrections that stayed within bounds (e.g. lean) are kept
          // (a correction that hit its bound is kept at the bound: it goes the right way, just not all of it)
          const lost = Sm.recall != null && Sm.recall < 0.35;
          const unreliable = lost;
          if (unreliable) {
            status('Head model hardly recognises the simulated heads — keeping the crop’s standard head size and density…'); await wait(0);
            view.earScale = [1, 1]; view.lean = lean0;
            for (const p of plots) { const o = seedOrig.get(p); if (o === undefined) delete p.over.seedRate; else p.over.seedRate = o; p.layout = buildLayout(p); simPlot(p); p.dirty = true; }
            Sm = await analyseSimHeads(ref, best.g, cg, hBest, true);
          }
          view.headMatch = { real: R.sum, sim: Sm.sum, recall: Sm.recall, precision: Sm.precision, atlas: R.atlas ? R.atlas.n : 0, tiles: R.tiles, limits: R.limits, unreliable };
          // the summary table shows the simulation after matching; if a bound was hit the remaining gap is visible there
        } else status('Head model found too few complete heads in your photos to measure them — using colour statistics only.');
      } catch (e) { console.error(e); view.earScale = [1, 1]; setHeadAtlas(null); status('Head analysis failed (' + e.message + ') — continuing without it.'); await wait(600); }
    }
    view.randHour = true;
    gIdx = prevG; markAllDirty(); setDay(best.g); updateEnvironment();
    applyGroup(groups[0]); refreshPlotList(); ctrlRefresh.forEach(f => f());
    // 8. report + side-by-side comparison at the user's ground resolution
    const cmp = $('mCmp'); const side = 220; cmp.width = side * 2; cmp.height = side; const cg = cmp.getContext('2d'); 
    const gp0 = groups.find(g => g.names.includes(r0.name)) || groups[0];
    // comparison render: the plot object as it is now (by name), rebuilt for this exact stage; re-rendered once if it shows no plants
    const refNow = plots.find(p => p.name === ref.name) || ref; const gCmp = gp0.canopy * CAL_ALT / Math.max(0.5, CAL_ALT - hBest);
    let simC = null; for (let tr = 0; tr < 2; tr++) { refNow.dirty = true; simC = renderPlotAt(refNow, best.g, gCmp, 0); if (imgFeatures(simC).cover > 0.02 || (plotDay(refNow, best.g) || { bbch: 0 }).bbch < 12) break; await wait(60); } { const g2 = simC.getContext('2d', { willReadFrequently: true }); const id = g2.getImageData(0, 0, 256, 256); await degrade(id.data, 256, 256, gp0.q); g2.putImageData(id, 0, 0); }
    markAllDirty(); const sq = Math.min(r0.w, r0.h, 256); cg.drawImage(r0.img, (r0.w - sq) / 2, (r0.h - sq) / 2, sq, sq, 0, 0, side, side); cg.drawImage(simC, 0, 0, sq, sq, side, 0, side, side);
    const simF = imgFeatures(simC);
    const pct = (x) => Math.round(x * 100) + '%'; const rows = [['Ear-like bright spots', pct(med('ear')), pct(simF.ear)], ['Green cover', pct(med('cover')), pct(simF.cover)], ['Yellow / ripe', pct(med('yellow')), pct(simF.yellow)], ['Pale (ears, awns)', pct(med('pale')), pct(simF.pale)], ['Bare soil', pct(med('soil')), pct(simF.soil)], ['Deep shadow', pct(med('dark')), pct(simF.dark)]];
    const hm = view.headMatch; if (hm) { const f1 = (v, u) => isFinite(v) ? v.toFixed(1) + u : '–'; rows.unshift(['Heads / m² (visible)', f1(hm.real.density, ''), f1(hm.sim.density, '')], ['Head length', f1(hm.real.L, ' mm'), f1(hm.sim.L, ' mm')], ['Head width', f1(hm.real.W, ' mm'), f1(hm.sim.W, ' mm')], ['Length / width (lean)', f1(hm.real.AR, ''), f1(hm.sim.AR, '')], ['Head texture contrast', pct(hm.real.tex), pct(hm.sim.tex)]); if (hm.recall != null) rows.push(['Your head model finds', '', `${pct(hm.recall)} of simulated heads (precision ${pct(hm.precision)})`]); }
    $('mTable').innerHTML = '<thead><tr><th></th><th>Your images</th><th>Simulation</th></tr></thead><tbody>' + rows.map(r => `<tr><td>${r[0]}</td><td>${r[1]}</td><td>${r[2]}</td></tr>`).join('') + '</tbody>';
    $('mOut').hidden = false;
    $('mSum').textContent = `${S.CROPS[crop].name}: growth stage BBCH ≈ ${Math.round(bMed)} (${S.bbchText(bMed).toLowerCase()})${realImgs.length > 1 ? `, range ${Math.round(bMin)}–${Math.round(bMax)}` : ''}. Lighting: ${sunny ? 'sunny, hard shadows' : 'overcast, soft light'}. ${groups.length} flight altitude${groups.length > 1 ? 's' : ''}: ${groups.map(g => `${g.alt.toFixed(1)} m${g.altKnown ? '' : ' (assumed)'} · ${g.n} photo${g.n > 1 ? 's' : ''} · ${g.gsd.toFixed(2)} mm/px ground, ${g.canopy.toFixed(2)} at the ears${g.simAlt !== g.alt ? ` · simulated at ${g.simAlt} m` : ''} · ${g.frame[0] ? `${g.frame[0]}×${g.frame[1]} frame, ${g.hfov}° FOV` : `${g.cap[0]}×${g.cap[1]} px, ${g.hfov}° FOV`} · blur ${g.q.blur} px${g.q.sharp ? `, sharpening ${g.q.sharp}` : ''}, noise ${g.q.noise}, JPEG ${g.q.jpeg || 'none'}`).join('; ')}.${anyEst ? ' Resolution estimated from the images — if you know the flight altitude or mm/px, enter it above and re-run.' : ''} ${view.headMatch ? (view.headMatch.unreliable
      ? ` Head model: ${view.headMatch.real.n} heads measured in ${view.headMatch.tiles} photo tiles, but it finds only ${Math.round(view.headMatch.recall * 100)} % of simulated heads, so its sizes and counts are not trusted here — kept the crop's standard head size, lean and density; colour and texture from ${view.headMatch.atlas} of your heads.`
      : ` Head model: ${view.headMatch.real.n} heads measured in ${view.headMatch.tiles} photo tiles; simulated heads ×${view.earScale[0].toFixed(2)} wide, ×${view.earScale[1].toFixed(2)} long, lean ×${view.lean}, seed rate set for ${view.headMatch.real.density.toFixed(0)} visible heads/m², painted with ${view.headMatch.atlas} of your real heads.${view.headMatch.limits.length ? ` Corrections for ${view.headMatch.limits.join(', ')} stopped at their bounds (head size ×0.6–1.6, density ×0.5–2); the table shows the gap left.` : ''}`) : ''}${gsdFix}${altCheck} Each altitude is flown separately with these settings; Train & segment scales every photo by the same ear-plane resolution. Campaign ${dateStr(W[view.campFrom].date)} – ${dateStr(W[view.campTo].date)}.`;
    view.campTarget = autoImageTarget(groups.length); view.matchSig = realImgs.map(r => r.name).join('|') + '|' + crop;
    if (dataMode === 'fresh' && dataset.length) { await clearDataset(); view.dataSig = null; }
    view.dataChoice = { sig: view.matchSig, mode: dataMode };
    renderThumbs(); status('Matched.');
    $('mCamp').disabled = false; campNote();
  } catch (e) { console.error(e); $('mStatus').textContent = 'Matching failed: ' + e.message; }
  D.busy = false; $('mRun').disabled = !realImgs.length; setDroneUI();
}
// training images to generate: enough variety for a large YOLO on a GPU; the in-browser trainer decodes at most 600
function autoImageTarget(nGroups) { const gpu = !!(window.HH.gpuLikely && window.HH.gpuLikely()); return gpu ? clamp(1500 * nGroups, 2000, 4000) : 600; }
function applyGroup(gp, sync = true) {
  if (!gp) return; view.alt = gp.simAlt; view.hfov = gp.hfov; view.frameW = gp.frame[0]; view.frameH = gp.frame[1]; view.capW = gp.cap[0]; view.capH = gp.cap[1];
  view.q = Object.assign({}, gp.q); view.curGroup = gp; view.simGsd = +gp.simGsd.toFixed(3); if (sync) { syncDroneUI(); showMission(); }
}
// fly the matched season campaign once per real flight altitude
// matched campaign: one flight per real altitude and date, photos spread evenly over the trial, scaled so the whole
// campaign produces about view.campTarget training images (patches/windows included)
function matchedPlan() {
  const gs = view.altGroups.length ? view.altGroups : [null]; const dates = campDates().length; const save = gs[0] ? snapshotCam() : null; const per = [];
  for (const gp of gs) { if (gp) applyGroup(gp, false); per.push({ wps: planMission().wps.length, img: imagesPerShot() }); }
  if (save) restoreCam(save);
  const full = per.reduce((a, p) => a + p.wps * p.img * dates, 0); const f = Math.min(1, view.campTarget / Math.max(1, full));
  const shots = per.map(p => Math.max(1, Math.round(p.wps * f)));
  return { gs, dates, shots, total: per.reduce((a, p, i) => a + shots[i] * p.img * dates, 0), full };
}
function snapshotCam() { return { alt: view.alt, hfov: view.hfov, frameW: view.frameW, frameH: view.frameH, capW: view.capW, capH: view.capH, q: Object.assign({}, view.q), cur: view.curGroup, simGsd: view.simGsd }; }
function restoreCam(c) { Object.assign(view, { alt: c.alt, hfov: c.hfov, frameW: c.frameW, frameH: c.frameH, capW: c.capW, capH: c.capH, q: c.q, curGroup: c.cur, simGsd: c.simGsd }); }
function campNote() { const el = $('mCampNote'); if (!el) return; if (!view.altGroups.length) { el.textContent = ''; return; } const p = matchedPlan(); el.textContent = `≈ ${p.total.toLocaleString()} images: ${p.gs.length} flight${p.gs.length > 1 ? 's' : ''} × ${p.dates} date${p.dates > 1 ? 's' : ''} × ${p.shots.join(' / ')} photo${p.shots.length > 1 || p.shots[0] > 1 ? 's' : ''}, spread over the trial${p.full > p.total ? ` (a full overlapping survey would be ${p.full.toLocaleString()})` : ''}.`; }
async function runMatchedCampaign() {
  if (D.busy) return; D.abort = false; D.campaign = true; const p = matchedPlan(); const t0 = dataset.length;
  try {
    for (let i = 0; i < p.gs.length; i++) { if (D.abort) break; if (p.gs[i]) applyGroup(p.gs[i]); D.campLabel = p.gs[i] ? `flight ${i + 1}/${p.gs.length} · ${p.gs[i].alt.toFixed(1)} m` : ''; await runCampaign({ nested: true, maxShots: p.shots[i] }); }
  } finally { D.campLabel = ''; D.campaign = false; $('misProg').textContent = `${D.abort ? 'Aborted' : 'Done'} · ${dataset.length - t0} images added (${dataset.length} total)`; D.abort = false; setDroneUI(); }
}
function syncDroneUI() {
  const set = (id, v) => { const el = $(id); if (!el) return; if (el.type === 'checkbox') el.checked = v; else el.value = v; el.dispatchEvent(new Event(el.type === 'checkbox' || el.tagName === 'SELECT' ? 'change' : 'input')); };
  set('dAlt', view.alt); set('dFov', view.hfov); set('cFrom', view.campFrom); set('cTo', view.campTo); set('cEvery', view.campEvery); set('dRandH', view.randHour); set('dTile', view.tile); $('fDesign').value = 'matched';
}
function bindMatch() {
  const sel_ = $('mCrop'); for (const [k, v] of Object.entries(S.CROPS)) { const o = document.createElement('option'); o.value = k; o.textContent = v.name; sel_.appendChild(o); } sel_.value = view.matchCrop; sel_.onchange = () => { view.matchCrop = sel_.value; };
  bindFormatInfo();
  $('mFiles').onchange = (e) => { loadReal([...e.target.files]); e.target.value = ''; };
  const dz = $('mDrop'); dz.ondragover = (e) => { e.preventDefault(); dz.classList.add('over'); }; dz.ondragleave = () => dz.classList.remove('over'); dz.ondrop = (e) => { e.preventDefault(); dz.classList.remove('over'); loadReal([...e.dataTransfer.files]); };
  bindR('mGsd', 'matchGsd', gsdNote, v => v.toFixed(2) + ' mm/px'); bindR('mGsdMode', 'matchGsdMode', gsdNote); bindR('mAlt', 'matchAlt', gsdNote, v => v + ' m'); bindR('mAltRef', 'matchAltRef', gsdNote);
  { const cs = $('mCam'); for (const [k, [name]] of Object.entries(CAMS)) { const o = document.createElement('option'); o.value = k; o.textContent = name; cs.appendChild(o); } bindR('mCam', 'matchCam', gsdNote); } gsdNote(); bindR('mSpread', 'matchSpread', null, v => '±' + v + ' d');
  $('mRun').onclick = runMatch; $('mAuto').onclick = () => window.HH.autoRun && window.HH.autoRun(); $('mCamp').onclick = () => { view.fast = true; $('dFast').checked = true; runMatchedCampaign(); };
  $('mReset').onclick = () => { view.headTint = [1, 1, 1]; view.plantTint = [1, 1, 1]; view.soilTint = [1, 1, 1]; view.expoGain = 1; view.cloudOverride = null; view.frameW = view.frameH = 0; view.q = { blur: 0, noise: 0, jpeg: 0, sharp: 0 }; view.altGroups = []; view.curGroup = null; view.earScale = [1, 1]; view.headMatch = null; setHeadAtlas(null); markAllDirty(); view.capH = Math.round(view.capW * 0.75); updateEnvironment(); showMission(); $('mOut').hidden = true; view.matchSig = null; $('mStatus').textContent = 'Colour, light, exposure, real-camera frame and image-quality calibration removed.'; };
  renderThumbs();
}

bindUI(); bindMatch(); bindHeads();
buildField();
{ const i = W.findIndex(d => d.date.getUTCMonth() === 5 && d.date.getUTCDate() === 20); gIdx = i > 0 ? i : 300; view.campFrom = W.findIndex(d => d.date.getUTCMonth() === 4 && d.date.getUTCDate() === 25); view.campTo = W.findIndex(d => d.date.getUTCMonth() === 7 && d.date.getUTCDate() === 5); ['cFrom', 'cTo'].forEach(id => { $(id).max = W.length - 1; }); $('cFrom').value = view.campFrom; $('cTo').value = view.campTo; $('cFrom').dispatchEvent(new Event('input')); $('cTo').dispatchEvent(new Event('input')); }
if (innerWidth < 600) { document.querySelector('.hud.a').classList.add('mini'); $('hudBtn').textContent = 'More'; }
selectPlot(7, false); setDay(gIdx); renderEvents(); setCamMode('orbit'); setDroneUI(); showMission(); updateDatasetUI(); resize(); loop();
STORE.ready = (async () => { await storeInit(); updateDatasetUI(); const n = await storeRestore(); if (n) { updateDatasetUI(); try { drawCharts(); } catch { } setStatus(`Restored ${n} captures from your last session (kept on this computer). Clear starts fresh.`); } })().catch(e => console.error(e));
window.HH = Object.assign(window.HH || {}, { storeReady: () => STORE.ready, recParts, dropLost, dataset, saveFile, LABELS, view, S, setTab, CAMS, CAM_MODELS, imageMeta, REAL_GSD, clearDataset, askDataMode, runMatch, runMatchedCampaign, matchedPlan, realImgs, D });
function setTab(t) {
  document.body.dataset.tab = t; document.querySelectorAll('[data-tab-btn]').forEach(b => b.setAttribute('aria-selected', b.dataset.tabBtn === t));
  if (t === 'sim') { resize(); clock.getDelta(); } if (window.HH.onTab) window.HH.onTab(t);
  try { history.replaceState(null, '', t === 'sim' ? location.pathname + location.search : '#' + t); } catch { }
}
document.querySelectorAll('[data-tab-btn]').forEach(b => b.onclick = () => setTab(b.dataset.tabBtn));
window.addEventListener('hashchange', () => { const h = location.hash.slice(1); if (['train', 'docs'].includes(h)) setTab(h); });
{ const h = location.hash.slice(1); if (/^gpu=/.test(h)) window.__hhGpu = h; setTab(['train', 'docs'].includes(h) ? h : /^gpu=/.test(h) ? 'train' : 'sim'); }
// Test/benchmark hook: one nadir sample of plot p on day g from altitude alt (m) at gsdMM mm/px at the canopy, px × px,
// with the same degradation and ear labels as a survey capture. Returns PNG data URLs (RGB, 24-bit instance IDs).
async function renderSample(p, g, gsdMM, px, alt = 4, seed = 0) {
  if (gIdx !== g || p.dirty || !p.built || p.built.g !== g) { gIdx = g; updateEnvironment(); p.dirty = true; p.lod = 0; buildPlot(p); } applyLOD(p, 0, true); updateCanopyLight(p);
  const d = plotDay(p, g); const hC = d ? d.height : 0; const r = S.mulberry32(seed * 7919 + 3);
  const foot = px * gsdMM / 1000, dist = Math.max(0.5, alt - hC), fov = 2 * Math.atan(foot / 2 / dist) / DEG;
  const cam = new THREE.PerspectiveCamera(fov, 1, 0.05, 80);
  const mx = Math.max(0, p.Lx / 2 - foot / 2 - 0.05), mz = Math.max(0, p.Lz / 2 - foot / 2 - 0.05);
  let x = p.cx + (r() * 2 - 1) * mx, z = p.cz + (r() * 2 - 1) * mz;
  if (r() < view.edgeFrac) { // real survey tiles often take in a plot edge and the path beside it
    if (r() < 0.5) x = p.cx + Math.sign(r() - 0.5) * (p.Lx / 2 - foot * (0.1 + 0.45 * r())); else z = p.cz + Math.sign(r() - 0.5) * (p.Lz / 2 - foot * (0.1 + 0.45 * r())); }
  cam.position.set(x, alt, z); cam.up.set(Math.cos(r() * TAU), 0, Math.sin(r() * TAU)); cam.lookAt(x, 0, z); cam.updateProjectionMatrix(); cam.updateMatrixWorld();
  U.uTime.value += 0.3 + r(); const restore = hideForCapture();
  const rgbC = renderRGB(cam, px, px); const ids = renderMaskPixels(cam, px, px, gsdMM); restore();
  const g2 = rgbC.getContext('2d', { willReadFrequently: true }); const id = g2.getImageData(0, 0, px, px); await degrade(id.data, px, px, view.q); g2.putImageData(id, 0, 0);
  const keep = analyseIds(ids, px, px, view.exMinPx); const ins = new Uint8Array(px * px * 3);
  for (let q = 0; q < px * px; q++) { const v = ids[q]; if (v && keep.has(v)) { ins[q * 3] = v & 255; ins[q * 3 + 1] = (v >> 8) & 255; ins[q * 3 + 2] = (v >> 16) & 255; } }
  const toUrl = (b) => new Promise(res => { const fr = new FileReader(); fr.onload = () => res(fr.result); fr.readAsDataURL(b); });
  return { rgb: rgbC.toDataURL('image/png'), ins: await toUrl(await pngRGB(px, px, ins)), bbch: d ? d.bbch : 0, height: hC, fov };
}
window.__sceneReady = true; try { readyUI(); } catch { }
window.__fs = { renderSample, updateEnvironment, buildLayout, simPlot, runMatchedCampaign, matchedPlan, loadHeadModel, HEADM, headsInTile, __renderPlotAt: renderPlotAt, scaleLadder, estimateCanopyGsd, realScaleFeatures, getW: () => W, markAllDirty, plotDay, setTab, loadReal, runMatch, realImgs, captureImpostor, frame, dcamPose, showMission, view, gcfg, plots, D, camera, renderer, scene, setDay, setCamMode, selectPlot, runMission, capture, flushAll, buildField, dataset, takeoff, downloadDataset, renderOnce: () => { scheduler(1e9); updateShadowCam(); renderer.render(scene, camera); }, get gIdx() { return gIdx; }, controls };
